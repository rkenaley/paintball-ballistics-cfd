"""NVIDIA Warp (RTX 3060) D3Q27 Recursive-Regularized Smagorinsky LBM-LES Solver
with Bouzidi 2nd-order curved walls, Ladd moving-wall spin, and momentum-exchange forces.
"""
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import psutil
from scipy.signal import welch
import warp as wp

from campaign_config import D_68, MAX_VRAM_GB, RUNS_GPU_DIR
from geom_paintballoids import eval_paintballoid_sdf

wp.init()

# Canonical D3Q27 velocity set
_C_LIST = []
_W_LIST = []
for _cx in (-1, 0, 1):
    for _cy in (-1, 0, 1):
        for _cz in (-1, 0, 1):
            _C_LIST.append((_cx, _cy, _cz))
            _n = abs(_cx) + abs(_cy) + abs(_cz)
            if _n == 0:
                _W_LIST.append(8.0 / 27.0)
            elif _n == 1:
                _W_LIST.append(2.0 / 27.0)
            elif _n == 2:
                _W_LIST.append(1.0 / 54.0)
            else:
                _W_LIST.append(1.0 / 216.0)

C_NP = np.array(_C_LIST, dtype=np.int32)
W_NP = np.array(_W_LIST, dtype=np.float32)
OPP_NP = np.array([_C_LIST.index((-c[0], -c[1], -c[2])) for c in _C_LIST], dtype=np.int32)

assert abs(np.sum(W_NP) - 1.0) < 1e-6


@wp.func
def _feq_d3q27(w: float, cx: float, cy: float, cz: float, rho: float, ux: float, uy: float, uz: float) -> float:
    cu = cx * ux + cy * uy + cz * uz
    u2 = ux * ux + uy * uy + uz * uz
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


@wp.kernel
def init_channel_fp32(
    f: wp.array2d(dtype=wp.float32),
    solid: wp.array1d(dtype=wp.uint8),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    u0: float,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    ux = u0
    uy = 0.0
    uz = 0.0
    if solid[idx] != wp.uint8(0):
        ux = 0.0
    for q in range(27):
        f[q, idx] = _feq_d3q27(w_arr[q], float(c_x[q]), float(c_y[q]), float(c_z[q]), 1.0, ux, uy, uz)


@wp.kernel
def init_channel_fp16s(
    f: wp.array2d(dtype=wp.float16),
    solid: wp.array1d(dtype=wp.uint8),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    u0: float,
):
    idx = wp.tid()
    if idx >= nx * ny * nz:
        return
    ux = u0
    if solid[idx] != wp.uint8(0):
        ux = 0.0
    for q in range(27):
        feq = _feq_d3q27(w_arr[q], float(c_x[q]), float(c_y[q]), float(c_z[q]), 1.0, ux, 0.0, 0.0)
        f[q, idx] = wp.float16(feq - w_arr[q])


@wp.kernel
def collide_stream_rr_fp32(
    f_src: wp.array2d(dtype=wp.float32),
    f_dst: wp.array2d(dtype=wp.float32),
    solid: wp.array1d(dtype=wp.uint8),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    tau_0: float,
    smag_const: float,
    u_in: float,
    pert_y: float,
    pert_z: float,
    sponge_start: int,
):
    idx = wp.tid()
    stride_x = ny * nz
    ix = idx // stride_x
    rem = idx - ix * stride_x
    iy = rem // nz
    iz = rem - iy * nz

    if solid[idx] != wp.uint8(0):
        return

    # Inlet boundary (ix == 0): equilibrium velocity inlet
    if ix == 0:
        ux = u_in
        uy = pert_y
        uz = pert_z
        rho = 1.0
        for q in range(27):
            cxi = c_x[q]
            cyi = c_y[q]
            czi = c_z[q]
            feq = _feq_d3q27(w_arr[q], float(cxi), float(cyi), float(czi), rho, ux, uy, uz)
            nx_i = ix + cxi
            ny_i = iy + cyi
            nz_i = iz + czi
            if nx_i >= 0 and nx_i < nx:
                if ny_i < 0:
                    ny_i = 0
                elif ny_i >= ny:
                    ny_i = ny - 1
                if nz_i < 0:
                    nz_i = 0
                elif nz_i >= nz:
                    nz_i = nz - 1
                dst_idx = nx_i * stride_x + ny_i * nz + nz_i
                f_dst[q, dst_idx] = feq
        return

    # Load populations ONCE & compute macroscopic moments + 2nd-order raw moments
    rho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    mxx = float(0.0)
    myy = float(0.0)
    mzz = float(0.0)
    mxy = float(0.0)
    mxz = float(0.0)
    myz = float(0.0)
    for q in range(27):
        fq = f_src[q, idx]
        cxf = float(c_x[q])
        cyf = float(c_y[q])
        czf = float(c_z[q])
        rho += fq
        jx += fq * cxf
        jy += fq * cyf
        jz += fq * czf
        mxx += fq * cxf * cxf
        myy += fq * cyf * cyf
        mzz += fq * czf * czf
        mxy += fq * cxf * cyf
        mxz += fq * cxf * czf
        myz += fq * cyf * czf

    inv_rho = 1.0 / wp.max(rho, 1e-4)
    ux = jx * inv_rho
    uy = jy * inv_rho
    uz = jz * inv_rho

    # Exact non-equilibrium stress tensor: Pi_ab = sum(f_q c_a c_b) - rho*(u_a u_b + cs^2 delta_ab)
    pxx = mxx - rho * (ux * ux + 1.0 / 3.0)
    pyy = myy - rho * (uy * uy + 1.0 / 3.0)
    pzz = mzz - rho * (uz * uz + 1.0 / 3.0)
    pxy = mxy - rho * (ux * uy)
    pxz = mxz - rho * (ux * uz)
    pyz = myz - rho * (uy * uz)

    pi_norm = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz) + 1e-24)

    # Sponge layer near outlet to damp outgoing reflections
    tau_loc = tau_0
    if ix >= sponge_start:
        s = float(ix - sponge_start) / float(wp.max(1, nx - 1 - sponge_start))
        tau_loc = tau_0 + 0.25 * s * s

    # Analytical Smagorinsky SGS relaxation time (smag_const = 18*sqrt(2)*Cs^2 already includes 1/cs^2)
    tau_eff = 0.5 * (tau_loc + wp.sqrt(tau_loc * tau_loc + smag_const * pi_norm * inv_rho))
    omega_eff = 1.0 / tau_eff
    one_minus_omega = 1.0 - omega_eff

    # Collide (Recursive Regularized 2nd-order projection) & push-stream
    for q in range(27):
        cx_i = c_x[q]
        cy_i = c_y[q]
        cz_i = c_z[q]
        cxf = float(cx_i)
        cyf = float(cy_i)
        czf = float(cz_i)
        feq = _feq_d3q27(w_arr[q], cxf, cyf, czf, rho, ux, uy, uz)
        # H^(2)_ab : Pi_ab * w_q * 4.5
        h_dot_pi = (
            (cxf * cxf - 1.0 / 3.0) * pxx
            + (cyf * cyf - 1.0 / 3.0) * pyy
            + (czf * czf - 1.0 / 3.0) * pzz
            + 2.0 * (cxf * cyf * pxy + cxf * czf * pxz + cyf * czf * pyz)
        )
        fneq_reg = 4.5 * w_arr[q] * h_dot_pi
        f_post = feq + one_minus_omega * fneq_reg

        nx_i = ix + cx_i
        ny_i = iy + cy_i
        nz_i = iz + cz_i

        # Free-slip y/z outer boundaries (reflect normal component)
        q_dst = q
        if ny_i < 0:
            ny_i = 0
            # flip cy_i -> -cy_i via index arithmetic: c index = (cx+1)*9 + (cy+1)*3 + (cz+1)
            q_dst = (cx_i + 1) * 9 + (-cy_i + 1) * 3 + (cz_i + 1)
        elif ny_i >= ny:
            ny_i = ny - 1
            q_dst = (cx_i + 1) * 9 + (-cy_i + 1) * 3 + (cz_i + 1)

        if nz_i < 0:
            nz_i = 0
            cy_cur = (q_dst % 9) // 3 - 1
            q_dst = (cx_i + 1) * 9 + (cy_cur + 1) * 3 + (-cz_i + 1)
        elif nz_i >= nz:
            nz_i = nz - 1
            cy_cur = (q_dst % 9) // 3 - 1
            q_dst = (cx_i + 1) * 9 + (cy_cur + 1) * 3 + (-cz_i + 1)

        if nx_i >= 0 and nx_i < nx:
            dst_idx = nx_i * stride_x + ny_i * nz + nz_i
            f_dst[q_dst, dst_idx] = f_post


@wp.kernel
def collide_stream_rr_fp16s(
    f_src: wp.array2d(dtype=wp.float16),
    f_dst: wp.array2d(dtype=wp.float16),
    solid: wp.array1d(dtype=wp.uint8),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    tau_0: float,
    smag_const: float,
    u_in: float,
    pert_y: float,
    pert_z: float,
    sponge_start: int,
):
    idx = wp.tid()
    stride_x = ny * nz
    ix = idx // stride_x
    rem = idx - ix * stride_x
    iy = rem // nz
    iz = rem - iy * nz

    if solid[idx] != wp.uint8(0):
        return

    if ix == 0:
        for q in range(27):
            cxi = c_x[q]
            cyi = c_y[q]
            czi = c_z[q]
            feq = _feq_d3q27(w_arr[q], float(cxi), float(cyi), float(czi), 1.0, u_in, pert_y, pert_z)
            nx_i = ix + cxi
            ny_i = iy + cyi
            nz_i = iz + czi
            if nx_i >= 0 and nx_i < nx:
                if ny_i < 0:
                    ny_i = 0
                elif ny_i >= ny:
                    ny_i = ny - 1
                if nz_i < 0:
                    nz_i = 0
                elif nz_i >= nz:
                    nz_i = nz - 1
                dst_idx = nx_i * stride_x + ny_i * nz + nz_i
                f_dst[q, dst_idx] = wp.float16(feq - w_arr[q])
        return

    rho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    mxx = float(0.0)
    myy = float(0.0)
    mzz = float(0.0)
    mxy = float(0.0)
    mxz = float(0.0)
    myz = float(0.0)
    for q in range(27):
        fq = float(f_src[q, idx]) + w_arr[q]
        cxf = float(c_x[q])
        cyf = float(c_y[q])
        czf = float(c_z[q])
        rho += fq
        jx += fq * cxf
        jy += fq * cyf
        jz += fq * czf
        mxx += fq * cxf * cxf
        myy += fq * cyf * cyf
        mzz += fq * czf * czf
        mxy += fq * cxf * cyf
        mxz += fq * cxf * czf
        myz += fq * cyf * czf

    inv_rho = 1.0 / wp.max(rho, 1e-4)
    ux = jx * inv_rho
    uy = jy * inv_rho
    uz = jz * inv_rho

    pxx = mxx - rho * (ux * ux + 1.0 / 3.0)
    pyy = myy - rho * (uy * uy + 1.0 / 3.0)
    pzz = mzz - rho * (uz * uz + 1.0 / 3.0)
    pxy = mxy - rho * (ux * uy)
    pxz = mxz - rho * (ux * uz)
    pyz = myz - rho * (uy * uz)

    pi_norm = wp.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz) + 1e-24)

    tau_loc = tau_0
    if ix >= sponge_start:
        s = float(ix - sponge_start) / float(wp.max(1, nx - 1 - sponge_start))
        tau_loc = tau_0 + 0.25 * s * s

    tau_eff = 0.5 * (tau_loc + wp.sqrt(tau_loc * tau_loc + smag_const * pi_norm * inv_rho))
    one_minus_omega = 1.0 - (1.0 / tau_eff)

    for q in range(27):
        cx_i = c_x[q]
        cy_i = c_y[q]
        cz_i = c_z[q]
        cxf = float(cx_i)
        cyf = float(cy_i)
        czf = float(cz_i)
        feq = _feq_d3q27(w_arr[q], cxf, cyf, czf, rho, ux, uy, uz)
        h_dot_pi = (
            (cxf * cxf - 1.0 / 3.0) * pxx
            + (cyf * cyf - 1.0 / 3.0) * pyy
            + (czf * czf - 1.0 / 3.0) * pzz
            + 2.0 * (cxf * cyf * pxy + cxf * czf * pxz + cyf * czf * pyz)
        )
        f_post = feq + one_minus_omega * (4.5 * w_arr[q] * h_dot_pi)

        nx_i = ix + cx_i
        ny_i = iy + cy_i
        nz_i = iz + cz_i
        q_dst = q
        if ny_i < 0:
            ny_i = 0
            q_dst = (cx_i + 1) * 9 + (-cy_i + 1) * 3 + (cz_i + 1)
        elif ny_i >= ny:
            ny_i = ny - 1
            q_dst = (cx_i + 1) * 9 + (-cy_i + 1) * 3 + (cz_i + 1)
        if nz_i < 0:
            nz_i = 0
            cy_cur = (q_dst % 9) // 3 - 1
            q_dst = (cx_i + 1) * 9 + (cy_cur + 1) * 3 + (-cz_i + 1)
        elif nz_i >= nz:
            nz_i = nz - 1
            cy_cur = (q_dst % 9) // 3 - 1
            q_dst = (cx_i + 1) * 9 + (cy_cur + 1) * 3 + (-cz_i + 1)

        if nx_i >= 0 and nx_i < nx:
            dst_idx = nx_i * stride_x + ny_i * nz + nz_i
            f_dst[q_dst, dst_idx] = wp.float16(f_post - w_arr[q_dst])


@wp.kernel
def outlet_convective_fp32(f_dst: wp.array2d(dtype=wp.float32), nx: int, ny: int, nz: int):
    tid = wp.tid()
    iy = tid // nz
    iz = tid - iy * nz
    stride_x = ny * nz
    dst_idx = (nx - 1) * stride_x + iy * nz + iz
    src_idx = (nx - 2) * stride_x + iy * nz + iz
    for q in range(27):
        f_dst[q, dst_idx] = f_dst[q, src_idx]


@wp.kernel
def outlet_convective_fp16s(f_dst: wp.array2d(dtype=wp.float16), nx: int, ny: int, nz: int):
    tid = wp.tid()
    iy = tid // nz
    iz = tid - iy * nz
    stride_x = ny * nz
    dst_idx = (nx - 1) * stride_x + iy * nz + iz
    src_idx = (nx - 2) * stride_x + iy * nz + iz
    for q in range(27):
        f_dst[q, dst_idx] = f_dst[q, src_idx]


@wp.kernel
def bouzidi_forces_fp32(
    f_dst: wp.array2d(dtype=wp.float32),
    b_fluid_idx: wp.array1d(dtype=wp.int32),
    b_solid_idx: wp.array1d(dtype=wp.int32),
    b_back_idx: wp.array1d(dtype=wp.int32),
    b_dir: wp.array1d(dtype=wp.int32),
    b_opp: wp.array1d(dtype=wp.int32),
    b_qdist: wp.array1d(dtype=wp.float32),
    b_rx: wp.array1d(dtype=wp.float32),
    b_ry: wp.array1d(dtype=wp.float32),
    b_rz: wp.array1d(dtype=wp.float32),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    om_x: float,
    om_y: float,
    om_z: float,
    force_acc: wp.array1d(dtype=wp.float32),
    n_links: int,
):
    k = wp.tid()
    if k >= n_links:
        return
    fl_idx = b_fluid_idx[k]
    so_idx = b_solid_idx[k]
    bk_idx = b_back_idx[k]
    q_dir = b_dir[k]
    q_opp = b_opp[k]
    qd = b_qdist[k]

    # f_star(x, dir) pushed to f_dst[q_dir, so_idx]
    f_star_dir = f_dst[q_dir, so_idx]
    # f_star(x - c_dir, dir) pushed to f_dst[q_dir, fl_idx]
    f_star_back = f_dst[q_dir, fl_idx]
    # f_star(x, opp) pushed to f_dst[q_opp, bk_idx]
    f_star_opp = f_dst[q_opp, bk_idx]

    # Wall velocity u_w = omega x r_rel
    rx = b_rx[k]
    ry = b_ry[k]
    rz = b_rz[k]
    uwx = om_y * rz - om_z * ry
    uwy = om_z * rx - om_x * rz
    uwz = om_x * ry - om_y * rx

    cx = float(c_x[q_dir])
    cy = float(c_y[q_dir])
    cz = float(c_z[q_dir])
    c_dot_uw = cx * uwx + cy * uwy + cz * uwz
    # Moving-wall Ladd correction (rho_w ~ 1.0)
    ladd = 6.0 * w_arr[q_dir] * c_dot_uw

    if qd < 0.5:
        f_new = 2.0 * qd * f_star_dir + (1.0 - 2.0 * qd) * f_star_back - ladd
    else:
        inv_2q = 1.0 / (2.0 * qd)
        f_new = inv_2q * f_star_dir + ((2.0 * qd - 1.0) * inv_2q) * f_star_opp - inv_2q * ladd

    f_dst[q_opp, fl_idx] = f_new

    # Momentum exchange on solid across this link: dF = (f_star_dir + f_new) * c_dir
    mom = f_star_dir + f_new
    fx = mom * cx
    fy = mom * cy
    fz = mom * cz
    wp.atomic_add(force_acc, 0, fx)
    wp.atomic_add(force_acc, 1, fy)
    wp.atomic_add(force_acc, 2, fz)
    wp.atomic_add(force_acc, 3, ry * fz - rz * fy)
    wp.atomic_add(force_acc, 4, rz * fx - rx * fz)
    wp.atomic_add(force_acc, 5, rx * fy - ry * fx)


@wp.kernel
def bouzidi_forces_fp16s(
    f_dst: wp.array2d(dtype=wp.float16),
    b_fluid_idx: wp.array1d(dtype=wp.int32),
    b_solid_idx: wp.array1d(dtype=wp.int32),
    b_back_idx: wp.array1d(dtype=wp.int32),
    b_dir: wp.array1d(dtype=wp.int32),
    b_opp: wp.array1d(dtype=wp.int32),
    b_qdist: wp.array1d(dtype=wp.float32),
    b_rx: wp.array1d(dtype=wp.float32),
    b_ry: wp.array1d(dtype=wp.float32),
    b_rz: wp.array1d(dtype=wp.float32),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    om_x: float,
    om_y: float,
    om_z: float,
    force_acc: wp.array1d(dtype=wp.float32),
    n_links: int,
):
    k = wp.tid()
    if k >= n_links:
        return
    fl_idx = b_fluid_idx[k]
    so_idx = b_solid_idx[k]
    bk_idx = b_back_idx[k]
    q_dir = b_dir[k]
    q_opp = b_opp[k]
    qd = b_qdist[k]

    w_dir = w_arr[q_dir]
    w_opp = w_arr[q_opp]
    f_star_dir = float(f_dst[q_dir, so_idx]) + w_dir
    f_star_back = float(f_dst[q_dir, fl_idx]) + w_dir
    f_star_opp = float(f_dst[q_opp, bk_idx]) + w_opp

    rx = b_rx[k]
    ry = b_ry[k]
    rz = b_rz[k]
    uwx = om_y * rz - om_z * ry
    uwy = om_z * rx - om_x * rz
    uwz = om_x * ry - om_y * rx

    cx = float(c_x[q_dir])
    cy = float(c_y[q_dir])
    cz = float(c_z[q_dir])
    c_dot_uw = cx * uwx + cy * uwy + cz * uwz
    ladd = 6.0 * w_dir * c_dot_uw

    if qd < 0.5:
        f_new = 2.0 * qd * f_star_dir + (1.0 - 2.0 * qd) * f_star_back - ladd
    else:
        inv_2q = 1.0 / (2.0 * qd)
        f_new = inv_2q * f_star_dir + ((2.0 * qd - 1.0) * inv_2q) * f_star_opp - inv_2q * ladd

    f_dst[q_opp, fl_idx] = wp.float16(f_new - w_opp)

    mom = f_star_dir + f_new
    fx = mom * cx
    fy = mom * cy
    fz = mom * cz
    wp.atomic_add(force_acc, 0, fx)
    wp.atomic_add(force_acc, 1, fy)
    wp.atomic_add(force_acc, 2, fz)
    wp.atomic_add(force_acc, 3, ry * fz - rz * fy)
    wp.atomic_add(force_acc, 4, rz * fx - rx * fz)
    wp.atomic_add(force_acc, 5, rx * fy - ry * fx)


@wp.kernel
def extract_slice_z_fp32(
    f_src: wp.array2d(dtype=wp.float32),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    nx: int,
    ny: int,
    nz: int,
    iz_slice: int,
    out_ux: wp.array2d(dtype=wp.float32),
    out_uy: wp.array2d(dtype=wp.float32),
    out_uz: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()
    ix = tid // ny
    iy = tid - ix * ny
    idx = ix * (ny * nz) + iy * nz + iz_slice
    rho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(27):
        fq = f_src[q, idx]
        rho += fq
        jx += fq * float(c_x[q])
        jy += fq * float(c_y[q])
        jz += fq * float(c_z[q])
    inv_r = 1.0 / wp.max(rho, 1e-4)
    out_ux[ix, iy] = jx * inv_r
    out_uy[ix, iy] = jy * inv_r
    out_uz[ix, iy] = jz * inv_r


@wp.kernel
def extract_slice_z_fp16s(
    f_src: wp.array2d(dtype=wp.float16),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    w_arr: wp.array1d(dtype=wp.float32),
    nx: int,
    ny: int,
    nz: int,
    iz_slice: int,
    out_ux: wp.array2d(dtype=wp.float32),
    out_uy: wp.array2d(dtype=wp.float32),
    out_uz: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()
    ix = tid // ny
    iy = tid - ix * ny
    idx = ix * (ny * nz) + iy * nz + iz_slice
    rho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(27):
        fq = float(f_src[q, idx]) + w_arr[q]
        rho += fq
        jx += fq * float(c_x[q])
        jy += fq * float(c_y[q])
        jz += fq * float(c_z[q])
    inv_r = 1.0 / wp.max(rho, 1e-4)
    out_ux[ix, iy] = jx * inv_r
    out_uy[ix, iy] = jy * inv_r
    out_uz[ix, iy] = jz * inv_r


@wp.kernel
def extract_slice_x_fp32(
    f_src: wp.array2d(dtype=wp.float32),
    c_x: wp.array1d(dtype=wp.int32),
    c_y: wp.array1d(dtype=wp.int32),
    c_z: wp.array1d(dtype=wp.int32),
    nx: int,
    ny: int,
    nz: int,
    ix_slice: int,
    out_ux: wp.array2d(dtype=wp.float32),
    out_uy: wp.array2d(dtype=wp.float32),
    out_uz: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()
    iy = tid // nz
    iz = tid - iy * nz
    idx = ix_slice * (ny * nz) + iy * nz + iz
    rho = float(0.0)
    jx = float(0.0)
    jy = float(0.0)
    jz = float(0.0)
    for q in range(27):
        fq = f_src[q, idx]
        rho += fq
        jx += fq * float(c_x[q])
        jy += fq * float(c_y[q])
        jz += fq * float(c_z[q])
    inv_r = 1.0 / wp.max(rho, 1e-4)
    out_ux[iy, iz] = jx * inv_r
    out_uy[iy, iz] = jy * inv_r
    out_uz[iy, iz] = jz * inv_r


def build_bouzidi_links(
    nx: int,
    ny: int,
    nz: int,
    D_vox: float,
    xc_vox: float,
    yc_vox: float,
    zc_vox: float,
    D_phys: float = D_68,
    shape_kwargs: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Construct solid mask & exact Bouzidi sub-voxel boundary links using paintballoid SDF."""
    kw = dict(shape_kwargs or {})
    vox_to_m = D_phys / D_vox

    # Evaluate SDF only inside bounding box around projectile to save RAM & time
    pad = int(math.ceil(D_vox * 0.75)) + 3
    x0 = max(1, int(xc_vox) - pad)
    x1 = min(nx - 2, int(xc_vox) + pad + 1)
    y0 = max(1, int(yc_vox) - pad)
    y1 = min(ny - 2, int(yc_vox) + pad + 1)
    z0 = max(1, int(zc_vox) - pad)
    z1 = min(nz - 2, int(zc_vox) + pad + 1)

    gx = (np.arange(x0, x1) - xc_vox) * vox_to_m
    gy = (np.arange(y0, y1) - yc_vox) * vox_to_m
    gz = (np.arange(z0, z1) - zc_vox) * vox_to_m
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1)
    sdf_sub = eval_paintballoid_sdf(pts, D=D_phys, **kw)

    solid = np.zeros((nx, ny, nz), dtype=np.uint8)
    solid[x0:x1, y0:y1, z0:z1] = (sdf_sub < 0.0).astype(np.uint8)

    # Identify boundary links: fluid node inside box (extended by 1) pointing into solid node
    fluid_idx_list = []
    solid_idx_list = []
    back_idx_list = []
    dir_list = []
    opp_list = []
    qdist_list = []
    rx_list, ry_list, rz_list = [], [], []

    stride_x = ny * nz
    box_xs, box_ys, box_zs = np.where(solid[x0 - 1:x1 + 1, y0 - 1:y1 + 1, z0 - 1:z1 + 1] == 0)
    fx_all = box_xs + (x0 - 1)
    fy_all = box_ys + (y0 - 1)
    fz_all = box_zs + (z0 - 1)

    for q in range(27):
        cx, cy, cz = int(C_NP[q, 0]), int(C_NP[q, 1]), int(C_NP[q, 2])
        if cx == 0 and cy == 0 and cz == 0:
            continue
        nx_a = fx_all + cx
        ny_a = fy_all + cy
        nz_a = fz_all + cz
        hit = solid[nx_a, ny_a, nz_a] == 1
        if not np.any(hit):
            continue

        hx = fx_all[hit]
        hy = fy_all[hit]
        hz = fz_all[hit]

        # 7-step bisection on SDF along [0, 1] from fluid point to solid point
        p0 = np.stack([(hx - xc_vox) * vox_to_m, (hy - yc_vox) * vox_to_m, (hz - zc_vox) * vox_to_m], axis=-1)
        dp = np.array([cx * vox_to_m, cy * vox_to_m, cz * vox_to_m])
        lo = np.zeros(len(hx), dtype=np.float64)
        hi = np.ones(len(hx), dtype=np.float64)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            s_mid = eval_paintballoid_sdf(p0 + mid[:, None] * dp[None, :], D=D_phys, **kw)
            lo = np.where(s_mid >= 0.0, mid, lo)
            hi = np.where(s_mid < 0.0, mid, hi)
        qd = np.clip(0.5 * (lo + hi), 0.02, 0.99).astype(np.float32)

        # Back node (hx - cx, hy - cy, hz - cz); if solid, fall back to self (fl_idx)
        bx = hx - cx
        by = hy - cy
        bz = hz - cz
        bk_is_solid = solid[bx, by, bz] == 1
        bx = np.where(bk_is_solid, hx, bx)
        by = np.where(bk_is_solid, hy, by)
        bz = np.where(bk_is_solid, hz, bz)

        fl_i = (hx * stride_x + hy * nz + hz).astype(np.int32)
        so_i = ((hx + cx) * stride_x + (hy + cy) * nz + (hz + cz)).astype(np.int32)
        bk_i = (bx * stride_x + by * nz + bz).astype(np.int32)

        fluid_idx_list.append(fl_i)
        solid_idx_list.append(so_i)
        back_idx_list.append(bk_i)
        dir_list.append(np.full(len(hx), q, dtype=np.int32))
        opp_list.append(np.full(len(hx), int(OPP_NP[q]), dtype=np.int32))
        qdist_list.append(qd)

        # Surface lever arm in voxel units relative to center
        rx_list.append(((hx - xc_vox) + qd * cx).astype(np.float32))
        ry_list.append(((hy - yc_vox) + qd * cy).astype(np.float32))
        rz_list.append(((hz - zc_vox) + qd * cz).astype(np.float32))

    links = {
        "fluid_idx": np.concatenate(fluid_idx_list),
        "solid_idx": np.concatenate(solid_idx_list),
        "back_idx": np.concatenate(back_idx_list),
        "dir": np.concatenate(dir_list),
        "opp": np.concatenate(opp_list),
        "qdist": np.concatenate(qdist_list),
        "rx": np.concatenate(rx_list),
        "ry": np.concatenate(ry_list),
        "rz": np.concatenate(rz_list),
    }
    return solid.ravel(), links


def estimate_vram_gb(nx: int, ny: int, nz: int, precision: str) -> float:
    n_cells = nx * ny * nz
    b_per_elem = 2 if precision == "fp16s" else 4
    # 2 ping-pong arrays of 27 pops + small overhead
    return (2.0 * 27.0 * n_cells * b_per_elem + n_cells) / 1e9


def _free_gpu_cache() -> None:
    gc.collect()
    wp.synchronize()


def run_gpu_lbm_case(
    case_name: str,
    Re: float = 1.0145e5,
    nx: int = 448,
    ny: int = 224,
    nz: int = 224,
    D_vox: float = 44.0,
    U_lb: float = 0.075,
    t_star_max: float = 200.0,
    t_star_avg_start: float = 40.0,
    precision: str = "fp32",
    omega_star: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shape_kwargs: dict | None = None,
    Cs_smag: float = 0.15,
    out_dir: Path | None = None,
    save_snapshots: bool = True,
    movie_dt_star: float | None = None,
    movie_start_tstar: float = 30.0,
    force_rerun: bool = False,
) -> dict:
    """Execute one 3D D3Q27 RR-LBM LES simulation on RTX 3060 with strict VRAM cap."""
    case_dir = (out_dir or RUNS_GPU_DIR) / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    summary_file = case_dir / "summary.json"
    if summary_file.exists() and not force_rerun:
        return json.loads(summary_file.read_text(encoding="utf-8"))

    est_gb = estimate_vram_gb(nx, ny, nz, precision)
    assert est_gb <= MAX_VRAM_GB, f"VRAM estimate {est_gb:.2f} GB exceeds {MAX_VRAM_GB} GB cap!"

    n_cells = nx * ny * nz
    xc = 2.5 * D_vox
    yc = 0.5 * ny
    zc = 0.5 * nz

    solid_np, links = build_bouzidi_links(
        nx, ny, nz, D_vox=D_vox, xc_vox=xc, yc_vox=yc, zc_vox=zc, shape_kwargs=shape_kwargs
    )
    n_links = len(links["fluid_idx"])

    nu_lb = U_lb * D_vox / Re
    tau_0 = 0.5 + 3.0 * nu_lb
    smag_const = 18.0 * math.sqrt(2.0) * (Cs_smag ** 2)
    sponge_start = nx - 16

    # omega_lb in rad/step from omega* = omega * D / (2 * U)
    om_lb = (
        2.0 * U_lb * omega_star[0] / D_vox,
        2.0 * U_lb * omega_star[1] / D_vox,
        2.0 * U_lb * omega_star[2] / D_vox,
    )

    n_steps = int(math.ceil(t_star_max * D_vox / U_lb))
    sample_every = max(1, int(round(0.10 * D_vox / U_lb)))  # sample every ~0.10 t*
    snap_every = max(1, int(round(20.0 * D_vox / U_lb)))
    movie_every = max(1, int(round(movie_dt_star * D_vox / U_lb))) if (movie_dt_star is not None and movie_dt_star > 0) else 0
    ix_wake = min(nx - 20, int(round(xc + 2.5 * D_vox)))

    A_ref_vox = math.pi * (D_vox ** 2) / 4.0
    q_dyn = 0.5 * 1.0 * (U_lb ** 2) * A_ref_vox

    _free_gpu_cache()
    dtype_pop = wp.float16 if precision == "fp16s" else wp.float32
    f0 = wp.zeros((27, n_cells), dtype=dtype_pop, device="cuda:0")
    f1 = wp.zeros((27, n_cells), dtype=dtype_pop, device="cuda:0")
    solid_wp = wp.array(solid_np, dtype=wp.uint8, device="cuda:0")
    c_x_wp = wp.array(C_NP[:, 0], dtype=wp.int32, device="cuda:0")
    c_y_wp = wp.array(C_NP[:, 1], dtype=wp.int32, device="cuda:0")
    c_z_wp = wp.array(C_NP[:, 2], dtype=wp.int32, device="cuda:0")
    w_wp = wp.array(W_NP, dtype=wp.float32, device="cuda:0")

    b_fl = wp.array(links["fluid_idx"], dtype=wp.int32, device="cuda:0")
    b_so = wp.array(links["solid_idx"], dtype=wp.int32, device="cuda:0")
    b_bk = wp.array(links["back_idx"], dtype=wp.int32, device="cuda:0")
    b_dir = wp.array(links["dir"], dtype=wp.int32, device="cuda:0")
    b_opp = wp.array(links["opp"], dtype=wp.int32, device="cuda:0")
    b_qd = wp.array(links["qdist"], dtype=wp.float32, device="cuda:0")
    b_rx = wp.array(links["rx"], dtype=wp.float32, device="cuda:0")
    b_ry = wp.array(links["ry"], dtype=wp.float32, device="cuda:0")
    b_rz = wp.array(links["rz"], dtype=wp.float32, device="cuda:0")
    force_acc = wp.zeros(6, dtype=wp.float32, device="cuda:0")

    out_ux = wp.zeros((nx, ny), dtype=wp.float32, device="cuda:0")
    out_uy = wp.zeros((nx, ny), dtype=wp.float32, device="cuda:0")
    out_uz = wp.zeros((nx, ny), dtype=wp.float32, device="cuda:0")
    wx_ux = wp.zeros((ny, nz), dtype=wp.float32, device="cuda:0") if movie_every > 0 else None
    wx_uy = wp.zeros((ny, nz), dtype=wp.float32, device="cuda:0") if movie_every > 0 else None
    wx_uz = wp.zeros((ny, nz), dtype=wp.float32, device="cuda:0") if movie_every > 0 else None

    if precision == "fp16s":
        wp.launch(init_channel_fp16s, dim=n_cells, inputs=[f0, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, U_lb], device="cuda:0")
    else:
        wp.launch(init_channel_fp32, dim=n_cells, inputs=[f0, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, U_lb], device="cuda:0")
    wp.synchronize()

    dev = wp.get_cuda_devices()[0]
    free_b, total_b = wp.get_cuda_memory_info(dev) if hasattr(wp, "get_cuda_memory_info") else (0, 0)
    used_gb = (total_b - free_b) / 1e9 if total_b > 0 else est_gb

    hist = []
    snaps = {}
    mv_times, mv_z, mv_x = [], [], []
    t0 = time.time()
    src, dst = f0, f1

    for step in range(1, n_steps + 1):
        t_star_cur = step * U_lb / D_vox
        # Tiny deterministic seed for t* < 1.5 to break exact numerical symmetry cleanly
        pert_y = 0.005 * U_lb * math.sin(2.0 * math.pi * t_star_cur) if t_star_cur < 1.5 else 0.0
        pert_z = 0.003 * U_lb * math.cos(2.0 * math.pi * t_star_cur) if t_star_cur < 1.5 else 0.0

        if precision == "fp16s":
            wp.launch(
                collide_stream_rr_fp16s,
                dim=n_cells,
                inputs=[src, dst, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, tau_0, smag_const, U_lb, pert_y, pert_z, sponge_start],
                device="cuda:0",
            )
            wp.launch(outlet_convective_fp16s, dim=ny * nz, inputs=[dst, nx, ny, nz], device="cuda:0")
            force_acc.zero_()
            wp.launch(
                bouzidi_forces_fp16s,
                dim=n_links,
                inputs=[dst, b_fl, b_so, b_bk, b_dir, b_opp, b_qd, b_rx, b_ry, b_rz, c_x_wp, c_y_wp, c_z_wp, w_wp, om_lb[0], om_lb[1], om_lb[2], force_acc, n_links],
                device="cuda:0",
            )
        else:
            wp.launch(
                collide_stream_rr_fp32,
                dim=n_cells,
                inputs=[src, dst, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, tau_0, smag_const, U_lb, pert_y, pert_z, sponge_start],
                device="cuda:0",
            )
            wp.launch(outlet_convective_fp32, dim=ny * nz, inputs=[dst, nx, ny, nz], device="cuda:0")
            force_acc.zero_()
            wp.launch(
                bouzidi_forces_fp32,
                dim=n_links,
                inputs=[dst, b_fl, b_so, b_bk, b_dir, b_opp, b_qd, b_rx, b_ry, b_rz, c_x_wp, c_y_wp, c_z_wp, w_wp, om_lb[0], om_lb[1], om_lb[2], force_acc, n_links],
                device="cuda:0",
            )

        if step % sample_every == 0 or step == n_steps:
            fm = force_acc.numpy()
            if not np.all(np.isfinite(fm)):
                raise FloatingPointError(f"GPU LBM NaN detected at step {step} (t*={t_star_cur:.2f})")
            cd, cy, cz = fm[0] / q_dyn, fm[1] / q_dyn, fm[2] / q_dyn
            cmx, cmy, cmz = fm[3] / (q_dyn * D_vox), fm[4] / (q_dyn * D_vox), fm[5] / (q_dyn * D_vox)
            hist.append([step, t_star_cur, cd, cy, cz, cmx, cmy, cmz])

        if save_snapshots and (step % snap_every == 0 or step == n_steps):
            if precision == "fp16s":
                wp.launch(extract_slice_z_fp16s, dim=nx * ny, inputs=[dst, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, int(zc), out_ux, out_uy, out_uz], device="cuda:0")
            else:
                wp.launch(extract_slice_z_fp32, dim=nx * ny, inputs=[dst, c_x_wp, c_y_wp, c_z_wp, nx, ny, nz, int(zc), out_ux, out_uy, out_uz], device="cuda:0")
            snaps[f"t_{t_star_cur:.1f}"] = np.stack([out_ux.numpy(), out_uy.numpy(), out_uz.numpy()], axis=0)

        if movie_every > 0 and precision == "fp32" and t_star_cur >= movie_start_tstar and (step % movie_every == 0):
            wp.launch(extract_slice_z_fp32, dim=nx * ny, inputs=[dst, c_x_wp, c_y_wp, c_z_wp, nx, ny, nz, int(zc), out_ux, out_uy, out_uz], device="cuda:0")
            wp.launch(extract_slice_x_fp32, dim=ny * nz, inputs=[dst, c_x_wp, c_y_wp, c_z_wp, nx, ny, nz, ix_wake, wx_ux, wx_uy, wx_uz], device="cuda:0")
            mv_times.append(t_star_cur)
            mv_z.append(np.stack([out_ux.numpy(), out_uy.numpy(), out_uz.numpy()], axis=0).astype(np.float16))
            mv_x.append(np.stack([wx_ux.numpy(), wx_uy.numpy(), wx_uz.numpy()], axis=0).astype(np.float16))

        src, dst = dst, src

    wp.synchronize()
    wall_s = time.time() - t0
    mlups = (n_cells * n_steps) / (wall_s * 1e6)

    arr = np.array(hist, dtype=np.float64)
    np.savetxt(
        case_dir / "force_history.csv",
        arr,
        delimiter=",",
        header="step,t_star,Cd,Cy,Cz,Cmx,Cmy,Cmz",
        comments="",
    )
    if snaps:
        np.savez_compressed(case_dir / "midplane_snapshots.npz", **snaps, solid_z=solid_np.reshape(nx, ny, nz)[:, :, int(zc)])
    if mv_times:
        np.savez_compressed(
            case_dir / "movie_frames.npz",
            t_star=np.array(mv_times, dtype=np.float32),
            z_frames=np.stack(mv_z, axis=0),
            x_frames=np.stack(mv_x, axis=0),
            solid_z=solid_np.reshape(nx, ny, nz)[:, :, int(zc)],
            xc_vox=np.float32(xc),
            yc_vox=np.float32(yc),
            zc_vox=np.float32(zc),
            D_vox=np.float32(D_vox),
            U_lb=np.float32(U_lb),
            ix_wake=np.int32(ix_wake),
        )

    t_s = arr[:, 1]
    mask = t_s >= t_star_avg_start if t_s[-1] > t_star_avg_start + 15.0 else (t_s >= 0.5 * t_s[-1])
    Cd_w, Cy_w, Cz_w = arr[mask, 2], arr[mask, 3], arr[mask, 4]
    Cd_mean = float(np.mean(Cd_w))
    Cy_mean = float(np.mean(Cy_w))
    Cz_mean = float(np.mean(Cz_w))
    Cy_rms = float(np.std(Cy_w))
    Cz_rms = float(np.std(Cz_w))

    half = len(Cd_w) // 2
    drift_pct = abs(float(np.mean(Cd_w[half:])) - float(np.mean(Cd_w[:half]))) / max(abs(Cd_mean), 1e-9) * 100.0

    dt_s = float(np.mean(np.diff(t_s[mask]))) if np.sum(mask) > 2 else 0.1
    fs = 1.0 / dt_s
    freqs, py = welch(Cy_w - Cy_mean, fs=fs, nperseg=min(len(Cy_w), 512))
    _, pz = welch(Cz_w - Cz_mean, fs=fs, nperseg=min(len(Cz_w), 512))
    psd = py + pz
    band = (freqs >= 0.08) & (freqs <= 0.40)
    St1 = float(freqs[band][int(np.argmax(psd[band]))]) if np.any(band) else 0.0
    low_band = (freqs > 0.0) & (freqs < 0.05)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    low_p = float(np.sum(psd[low_band]) * df) if np.any(low_band) else 0.0
    tot_p = float(np.sum(psd) * df) if len(psd) > 0 else 1.0

    summary = {
        "case": case_name,
        "Re": float(Re),
        "U_lb": float(U_lb),
        "grid": [nx, ny, nz],
        "D_vox": float(D_vox),
        "n_cells_M": round(n_cells / 1e6, 2),
        "n_links": int(n_links),
        "precision": precision,
        "omega_star": list(omega_star),
        "t_star_end": float(t_s[-1]),
        "n_steps": int(n_steps),
        "wall_min": round(wall_s / 60.0, 2),
        "mlups": round(mlups, 1),
        "est_vram_gb": round(est_gb, 2),
        "device_vram_used_gb": round(used_gb, 2),
        "Cd_mean": Cd_mean,
        "Cy_mean": Cy_mean,
        "Cz_mean": Cz_mean,
        "Cy_rms": Cy_rms,
        "Cz_rms": Cz_rms,
        "Clat_rms": float(math.hypot(Cy_rms, Cz_rms)),
        "St1": St1,
        "low_freq_power": low_p,
        "low_freq_frac": low_p / max(tot_p, 1e-12),
        "stationarity_drift_pct": drift_pct,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Release GPU memory cleanly
    del f0, f1, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, b_fl, b_so, b_bk, b_dir, b_opp, b_qd, b_rx, b_ry, b_rz, force_acc, out_ux, out_uy, out_uz
    _free_gpu_cache()

    print(
        f"[GPU OK ] {case_name:26s} | {mlups:6.1f} MLUPS | {wall_s/60.0:5.2f} min "
        f"| Cd={Cd_mean:.4f} Cy={Cy_mean:+.4f} Clat_rms={summary['Clat_rms']:.4f} St1={St1:.3f}",
        flush=True,
    )
    return summary


def run_gpu_unit_tests() -> dict:
    """Run mandatory Step 2.4 unit tests: empty-channel mass conservation + Re=100 Stokes/transition drag."""
    results = {}
    # 1. Empty channel mass conservation test (64x32x32, 1000 steps)
    nx, ny, nz = 64, 32, 32
    n_cells = nx * ny * nz
    f0 = wp.zeros((27, n_cells), dtype=wp.float32, device="cuda:0")
    f1 = wp.zeros((27, n_cells), dtype=wp.float32, device="cuda:0")
    solid_wp = wp.zeros(n_cells, dtype=wp.uint8, device="cuda:0")
    c_x_wp = wp.array(C_NP[:, 0], dtype=wp.int32, device="cuda:0")
    c_y_wp = wp.array(C_NP[:, 1], dtype=wp.int32, device="cuda:0")
    c_z_wp = wp.array(C_NP[:, 2], dtype=wp.int32, device="cuda:0")
    w_wp = wp.array(W_NP, dtype=wp.float32, device="cuda:0")
    wp.launch(init_channel_fp32, dim=n_cells, inputs=[f0, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, 0.05], device="cuda:0")
    wp.synchronize()
    m0 = float(np.sum(f0.numpy()))
    src, dst = f0, f1
    for _ in range(1000):
        wp.launch(collide_stream_rr_fp32, dim=n_cells, inputs=[src, dst, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp, nx, ny, nz, 0.65, 0.0, 0.05, 0.0, 0.0, nx - 8], device="cuda:0")
        wp.launch(outlet_convective_fp32, dim=ny * nz, inputs=[dst, nx, ny, nz], device="cuda:0")
        src, dst = dst, src
    wp.synchronize()
    m1 = float(np.sum(src.numpy()))
    mass_drift = abs(m1 - m0) / m0
    results["empty_channel_mass_drift"] = mass_drift
    del f0, f1, solid_wp, c_x_wp, c_y_wp, c_z_wp, w_wp
    _free_gpu_cache()

    # 2. Re = 100 sphere drag validation (Clift-Grace-Weber Cd(100) ~ 1.09)
    re100 = run_gpu_lbm_case(
        "unit_re100_sphere",
        Re=100.0,
        nx=224,
        ny=112,
        nz=112,
        D_vox=22.0,
        U_lb=0.06,
        t_star_max=40.0,
        t_star_avg_start=20.0,
        precision="fp32",
        Cs_smag=0.0,
        save_snapshots=False,
        force_rerun=True,
    )
    cd_100 = re100["Cd_mean"]
    err_100 = abs(cd_100 - 1.09) / 1.09 * 100.0
    results["re100_Cd"] = cd_100
    results["re100_err_vs_1.09_pct"] = err_100
    results["ram_gb"] = round(psutil.virtual_memory().used / 1e9, 2)
    return results


if __name__ == "__main__":
    print(json.dumps(run_gpu_unit_tests(), indent=2))
