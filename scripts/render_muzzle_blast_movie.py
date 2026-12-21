"""Audited Wave 5B v2 Synchronized 4-Way Compressible Muzzle-Blast Cinema Movie.

Runs the 4 matched 20 psig Wave 5B v2 rhoPimpleFoam cases (reusing their verified
audited snappyHexMesh grids from cases_of/wave5_v2/) with z=0 midplane cuttingPlane
exports every 2.0 us (0..550 us, 276 frames), then renders a TRUE 1:1 aspect="equal"
1920x1080 H.264 slow-motion movie comparing:
  A. Unported Smoothbore (20 psig)
  B. Standard Ported Barrel (20 psig, 25% open)
  C. Generic 3-Rail Open Cage (20 psig, 85% open)
  D. Rear Push-Cup Sabot (20 psig)
"""
import argparse
import re
import shutil
import subprocess
import time
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import numpy as np
from scipy.spatial import Delaunay
import trimesh

from campaign_config import (
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    CASES_OF_DIR,
    FIGURES_DIR,
    MAX_MPI_PROCS,
    MPIEXEC_MSYS,
    OF_BASHRC,
    OF_PREF,
    P_ATM,
    VIDEOS_DIR,
    to_msys_path,
)

SRC_ROOT = CASES_OF_DIR / "wave5_v2"
MOV_ROOT = CASES_OF_DIR / "wave5_v2_movie"
PSI_TO_PA = 6894.757

PANEL_SPECS = [
    ("w5bv2_smooth20_crown", "A. Unported Smoothbore (20 psig)", "#EF4444", "Fx pk 11.8 N | dv 0.031 fps"),
    ("w5bv2_ported20_crown", "B. Standard Ported Barrel (25% open)", "#38BDF8", "Fx pk 11.7 N | dv 0.010 fps (-68%)"),
    ("w5bv2_3rail20_crown",  "C. Generic 3-Rail Open Cage (85% open)", "#10B981", "Fx pk 1.14 N (-90%) | dv 0.000 fps"),
    ("w5bv2_sabot20_crown",  "D. Rear Push-Cup Sabot Shield", "#F59E0B", "Fx pk 1.75 N (-85%) | dv 0.012 fps"),
]


def _patch_control_dict(cd_path: Path, write_interval: float = 2.0e-6, end_time: float = 5.5e-4) -> None:
    txt = cd_path.read_text(encoding="utf-8")
    txt = re.sub(r"endTime\s+[^;]+;", f"endTime {end_time:.6e};", txt)
    txt = re.sub(r"writeInterval\s+[^;]+;", f"writeInterval {end_time:.6e};", txt, count=1)
    if "zSlice" not in txt:
        surf_block = f"""
    zSlice
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    adjustableRunTime;
        writeInterval   {write_interval:.6e};
        surfaceFormat   raw;
        fields          (p U rho);
        interpolationScheme cellPoint;
        surfaces
        {{
            z0
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   (0 0 0);
                    normal  (0 0 1);
                }}
                interpolate true;
            }}
        }}
    }}
}}
"""
        idx = txt.rfind("}")
        txt = txt[:idx] + surf_block
    cd_path.write_text(txt, encoding="utf-8")


def run_movie_cases(force: bool = False) -> None:
    MOV_ROOT.mkdir(parents=True, exist_ok=True)
    for cname, title, _, _ in PANEL_SPECS:
        src = SRC_ROOT / cname
        dst = MOV_ROOT / cname
        zdir = dst / "postProcessing/zSlice"
        if not force and zdir.exists() and len(list(zdir.glob("*/p_z0.raw"))) >= 270:
            print(f"[SKIP] {cname} already has {len(list(zdir.glob('*/p_z0.raw')))} slices.", flush=True)
            continue

        print(f"\n[RUN] {cname} ({title})", flush=True)
        t0 = time.time()
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for sub in ("0", "constant", "system"):
            shutil.copytree(src / sub, dst / sub)

        _patch_control_dict(dst / "system/controlDict", write_interval=2.0e-6, end_time=5.5e-4)

        msys = to_msys_path(dst)
        script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
postProcess -func zSlice -time 0 > log.pp0 2>&1 || true
decomposePar -force > log.decomp 2>&1 || exit 1
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} rhoPimpleFoam -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|Courant|ExecutionTime|FOAM FATAL|^End" > log.run
rc=$?
rm -rf processor* > /dev/null 2>&1 || true
exit $rc
"""
        p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
        dt_min = (time.time() - t0) / 60.0
        n_sl = len(list(zdir.glob("*/p_z0.raw"))) if zdir.exists() else 0
        print(f"[DONE] {cname}: rc={p.returncode}, {n_sl} slices, {dt_min:.2f} min", flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"OpenFOAM failed on {cname} (rc={p.returncode})")


def _load_stl_z0_polygons(stl_path: Path, z_plane: float = 0.0) -> list[np.ndarray]:
    """Extract exact 2D (x_mm, y_mm) closed cross-section polygons of an STL on z = z_plane (no networkx)."""
    if not stl_path.exists():
        return []
    mesh = trimesh.load(str(stl_path), force="mesh")
    segs = None
    for dz in (1e-5, -1e-5, 5e-5, 0.0):
        s = trimesh.intersections.mesh_plane(
            mesh, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, z_plane + dz]
        )
        if s is not None and len(s) >= 3:
            segs = s[:, :, :2] * 1000.0  # (N, 2, 2) in mm
            break
    if segs is None or len(segs) < 3:
        return []

    # Quantize endpoints to 1e-3 mm (1 um) and stitch into closed loops
    def key(pt):
        return (int(round(pt[0] * 1000.0)), int(round(pt[1] * 1000.0)))

    adj: dict[tuple[int, int], list[tuple[tuple[int, int], np.ndarray]]] = {}
    pts_map: dict[tuple[int, int], np.ndarray] = {}
    for a, b in segs:
        ka, kb = key(a), key(b)
        if ka == kb:
            continue
        pts_map[ka] = a
        pts_map[kb] = b
        adj.setdefault(ka, []).append((kb, b))
        adj.setdefault(kb, []).append((ka, a))

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polys = []
    for start in list(adj.keys()):
        for nxt, _ in adj[start]:
            edge = (start, nxt) if start < nxt else (nxt, start)
            if edge in visited_edges:
                continue
            loop = [pts_map[start]]
            prev, curr = start, nxt
            visited_edges.add(edge)
            while curr != start:
                loop.append(pts_map[curr])
                found = False
                for nb, _ in adj.get(curr, []):
                    e2 = (curr, nb) if curr < nb else (nb, curr)
                    if e2 not in visited_edges:
                        visited_edges.add(e2)
                        prev, curr = curr, nb
                        found = True
                        break
                if not found:
                    break
            if len(loop) >= 3:
                polys.append(np.array(loop, dtype=np.float64))
    return polys


def _parse_force_history(case_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ffiles = sorted((case_dir / "postProcessing/forces").glob("**/force*.dat"))
    if not ffiles:
        return np.array([0.0]), np.array([0.0]), np.array([0.0])
    rows = []
    for ln in ffiles[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
        if len(nums) >= 4:
            rows.append(nums[:4])
    arr = np.array(rows, dtype=np.float64)
    _, idx = np.unique(arr[:, 0], return_index=True)
    arr = arr[idx]
    order = np.argsort(arr[:, 0])
    arr = arr[order]
    return arr[:, 0] * 1e6, arr[:, 1], arr[:, 2]  # t_us, Fx, Fy


class StaticSliceInterpolator:
    """Fast precomputed barycentric interpolator from static OpenFOAM raw slice points onto a regular 2D grid."""

    def __init__(self, pts_xy_mm: np.ndarray, x_grid_mm: np.ndarray, y_grid_mm: np.ndarray, max_edge_mm: float = 6.5):
        self.nx = len(x_grid_mm)
        self.ny = len(y_grid_mm)
        XX, YY = np.meshgrid(x_grid_mm, y_grid_mm)
        qpts = np.column_stack([XX.ravel(), YY.ravel()])

        tri = Delaunay(pts_xy_mm)
        simp = tri.find_simplex(qpts)
        valid = simp >= 0

        # Reject huge triangles that bridge across solid walls/cavities (paintball or barrel interiors)
        s_verts = tri.simplices[simp[valid]]
        p0 = pts_xy_mm[s_verts[:, 0]]
        p1 = pts_xy_mm[s_verts[:, 1]]
        p2 = pts_xy_mm[s_verts[:, 2]]
        e01 = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
        e12 = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
        e20 = np.hypot(p0[:, 0] - p2[:, 0], p0[:, 1] - p2[:, 1])
        max_e = np.maximum(e01, np.maximum(e12, e20))
        ok_tri = max_e <= max_edge_mm

        valid_idx = np.where(valid)[0][ok_tri]
        simp_ok = simp[valid_idx]
        self.valid_idx = valid_idx
        self.vidx = tri.simplices[simp_ok]  # (M, 3)

        # Barycentric coordinates
        X_ok = qpts[valid_idx]
        T = tri.transform[simp_ok, :2, :]
        r = tri.transform[simp_ok, 2, :]
        b01 = np.einsum("ijk,ik->ij", T, X_ok - r)
        b2 = 1.0 - b01[:, 0] - b01[:, 1]
        self.w = np.column_stack([b01[:, 0], b01[:, 1], b2]).astype(np.float32)

    def eval(self, vals: np.ndarray) -> np.ndarray:
        out = np.full(self.ny * self.nx, np.nan, dtype=np.float32)
        v = vals[self.vidx]
        out[self.valid_idx] = (self.w[:, 0] * v[:, 0] + self.w[:, 1] * v[:, 1] + self.w[:, 2] * v[:, 2])
        return out.reshape(self.ny, self.nx)


def _read_raw_p(fp: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(fp, comments="#", dtype=np.float64)
    return data[:, :2] * 1000.0, (data[:, 3] - P_ATM) / PSI_TO_PA  # xy_mm, p_psig


def _read_raw_u(fp: Path) -> np.ndarray:
    data = np.loadtxt(fp, comments="#", dtype=np.float64)
    return np.sqrt(data[:, 3]**2 + data[:, 4]**2 + data[:, 5]**2)


def _point_in_polys_mask(XX: np.ndarray, YY: np.ndarray, polys: list[np.ndarray]) -> np.ndarray:
    from matplotlib.path import Path as MplPath
    mask = np.zeros(XX.shape, dtype=bool)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    for poly in polys:
        if len(poly) >= 3:
            p = MplPath(poly)
            mask |= p.contains_points(pts).reshape(XX.shape)
    return mask


def render_muzzle_blast_movie(out_mp4: Path, fps: int = 24) -> Path:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Physical 1:1 viewport in mm (exact equal aspect!)
    xlim_mm = (-55.0, 80.0)   # 135 mm wide
    ylim_mm = (-32.0, 32.0)   # 64 mm tall (ratio 2.11:1)
    nx_g, ny_g = 460, 218
    x_grid = np.linspace(xlim_mm[0], xlim_mm[1], nx_g)
    y_grid = np.linspace(ylim_mm[0], ylim_mm[1], ny_g)
    XX, YY = np.meshgrid(x_grid, y_grid)

    # Preload metadata, interpolators, solid masks, polygons, and force histories
    cases_data = []
    common_times = None
    for cname, title, color, subtitle in PANEL_SPECS:
        cdir = MOV_ROOT / cname
        zdir = cdir / "postProcessing/zSlice"
        tdirs = []
        for d in zdir.iterdir():
            if d.is_dir() and (d / "p_z0.raw").exists() and (d / "U_z0.raw").exists():
                try:
                    tdirs.append((float(d.name), d))
                except ValueError:
                    pass
        tdirs.sort(key=lambda x: x[0])
        t_map = {round(t * 1e6, 2): d for t, d in tdirs}
        if common_times is None:
            common_times = sorted(t_map.keys())
        else:
            common_times = sorted(set(common_times).intersection(t_map.keys()))

        # Build static interpolator from first available slice
        pts_xy, _ = _read_raw_p(tdirs[0][1] / "p_z0.raw")
        interp = StaticSliceInterpolator(pts_xy, x_grid, y_grid, max_edge_mm=7.5)

        ball_polys = _load_stl_z0_polygons(cdir / "constant/triSurface/paintball.stl")
        muzzle_polys = _load_stl_z0_polygons(cdir / "constant/triSurface/muzzle.stl")
        sabot_polys = _load_stl_z0_polygons(cdir / "constant/triSurface/sabot_cup.stl")
        solid_mask = (
            _point_in_polys_mask(XX, YY, ball_polys)
            | _point_in_polys_mask(XX, YY, muzzle_polys)
            | _point_in_polys_mask(XX, YY, sabot_polys)
        )
        ft_us, fx, fy = _parse_force_history(cdir)
        cases_data.append({
            "name": cname, "title": title, "color": color, "subtitle": subtitle,
            "t_map": t_map, "interp": interp,
            "ball_polys": ball_polys, "muzzle_polys": muzzle_polys, "sabot_polys": sabot_polys,
            "solid_mask": solid_mask, "ft_us": ft_us, "fx": fx, "fy": fy,
        })

    print(f"[RENDER] {len(common_times)} synchronized timesteps ({common_times[0]:.1f}..{common_times[-1]:.1f} us)", flush=True)

    # Pre-evaluate all frames into compact float32 arrays (4 cases x ~276 x 218 x 460 -> ~440 MB RAM)
    t_load0 = time.time()
    for cd in cases_data:
        U_frames = np.empty((len(common_times), ny_g, nx_g), dtype=np.float32)
        P_frames = np.empty((len(common_times), ny_g, nx_g), dtype=np.float32)
        sm = cd["solid_mask"]
        interp = cd["interp"]
        for i, tus in enumerate(common_times):
            d = cd["t_map"][tus]
            _, p_psig = _read_raw_p(d / "p_z0.raw")
            umag = _read_raw_u(d / "U_z0.raw")
            pg = interp.eval(p_psig)
            ug = interp.eval(umag)
            pg[sm] = np.nan
            ug[sm] = np.nan
            P_frames[i] = pg
            U_frames[i] = ug
        cd["U_frames"] = U_frames
        cd["P_frames"] = P_frames
        print(f"  Loaded {cd['name']}: max |U|={np.nanmax(U_frames):.1f} m/s, max P={np.nanmax(P_frames):.1f} psig", flush=True)
    print(f"[RENDER] Field preload done in {time.time() - t_load0:.1f} s", flush=True)

    # Setup 1920x1080 dark-mode cinema figure
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor="#090F1C")
    gs = GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.18, 1.18, 0.72],
        left=0.045, right=0.925, top=0.905, bottom=0.055,
        hspace=0.25, wspace=0.09,
    )

    axes_flow = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                 fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax_fx = fig.add_subplot(gs[2, 0])
    ax_fy = fig.add_subplot(gs[2, 1])

    suptitle = fig.suptitle(
        "Audited 3D Compressible Muzzle Blast (Wave 5B v2, 20 psig)  |  t = 0.0 us  (~20,800x Slow Motion)",
        fontsize=14.5, fontweight="bold", color="#F8FAFC", y=0.968,
    )
    fig.text(
        0.5, 0.933,
        "TRUE 1:1 Spatial Scale (mm)  |  Color: Blast Jet Speed |U| [m/s]  |  White Contours: Overpressure Wave (+1, +3, +6, +12, +17 psig)  |  Ball-Rest Frame",
        ha="center", va="center", fontsize=9.2, color="#94A3B8",
    )

    im_list = []
    hud_texts = []
    contour_sets = [None] * 4
    p_levels = [1.0, 3.0, 6.0, 12.0, 17.0]

    cmap_u = plt.get_cmap("inferno").copy()
    cmap_u.set_bad("#0D1526")

    for idx, (ax, cd) in enumerate(zip(axes_flow, cases_data)):
        ax.set_facecolor("#0D1526")
        im = ax.imshow(
            cd["U_frames"][0], origin="lower",
            extent=[xlim_mm[0], xlim_mm[1], ylim_mm[0], ylim_mm[1]],
            cmap=cmap_u, vmin=0.0, vmax=260.0, aspect="equal", interpolation="bilinear",
        )
        im_list.append(im)

        # Exact solid cross-sections (muzzle, sabot cup, paintball)
        for poly in cd["muzzle_polys"]:
            ax.add_patch(MplPolygon(poly, closed=True, facecolor="#475569", edgecolor="#CBD5E1", lw=0.9, zorder=5))
        for poly in cd["sabot_polys"]:
            ax.add_patch(MplPolygon(poly, closed=True, facecolor="#10B981", edgecolor="#A7F3D0", lw=1.0, zorder=6))
        for poly in cd["ball_polys"]:
            ax.add_patch(MplPolygon(poly, closed=True, facecolor="#E2E8F0", edgecolor="#FFFFFF", lw=1.1, zorder=7))

        # Reference crown line
        ax.axvline(0.0, color="#64748B", ls=":", lw=0.7, alpha=0.6, zorder=4)
        ax.set_xlim(xlim_mm)
        ax.set_ylim(ylim_mm)
        ax.set_title(f"{cd['title']}   —   {cd['subtitle']}", fontsize=9.8, fontweight="bold", color=cd["color"], pad=4)
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        if idx in (0, 2):
            ax.set_ylabel("y [mm]", fontsize=8.5, color="#CBD5E1")
        if idx in (2, 3):
            ax.set_xlabel("x from Muzzle Crown [mm]", fontsize=8.5, color="#CBD5E1")

        txt = ax.text(
            0.985, 0.94, "Fx = +0.00 N\nFy = +0.000 N",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.3, family="monospace", color="#F8FAFC",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0B1220", edgecolor=cd["color"], alpha=0.86, lw=0.9),
            zorder=10,
        )
        hud_texts.append(txt)

    # Shared colorbar on the right
    cax = fig.add_axes([0.938, 0.31, 0.014, 0.58])
    cb = fig.colorbar(im_list[0], cax=cax)
    cb.set_label("Relative Blast Jet Speed |U| [m/s]", fontsize=9.2, color="#E2E8F0", labelpad=8)
    cb.ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    cb.outline.set_edgecolor("#334155")

    # Bottom force-history panels
    for ax, title_b, ylab, ymax in [
        (ax_fx, "Axial Blast Force on Paintball Fx(t) [N]", "Fx [N]", 13.5),
        (ax_fy, "Asymmetric Lateral Blast Kick |Fy(t)| [N] (e = 0.15 mm)", "|Fy| [N]", 0.145),
    ]:
        ax.set_facecolor("#0F172A")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.set_title(title_b, fontsize=9.5, fontweight="bold", color="#F1F5F9", pad=3)
        ax.set_xlabel("Time After Muzzle Emergence [us]", fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_xlim(0.0, 550.0)
        ax.grid(alpha=0.18, color="#94A3B8")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    ax_fx.set_ylim(-2.5, 13.5)
    ax_fx.axhline(0.0, color="#64748B", lw=0.7, ls="--")
    ax_fy.set_ylim(0.0, 0.145)

    for cd in cases_data:
        short = cd["title"].split(".")[0] + ": " + cd["title"].split(". ")[1].split(" (")[0]
        ax_fx.plot(cd["ft_us"], cd["fx"], color=cd["color"], lw=1.45, alpha=0.92, label=short)
        ax_fy.plot(cd["ft_us"], np.abs(cd["fy"]), color=cd["color"], lw=1.45, alpha=0.92, label=short)
    ax_fx.legend(loc="upper right", fontsize=7.6, ncol=2, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    cur_fx = ax_fx.axvline(0.0, color="#FFFFFF", lw=1.3, alpha=0.9, zorder=10)
    cur_fy = ax_fy.axvline(0.0, color="#FFFFFF", lw=1.3, alpha=0.9, zorder=10)

    # Frame schedule: 12-frame hold at t=0, full linear sweep, 18-frame hold at end
    frame_indices = [0] * 12 + list(range(len(common_times))) + [len(common_times) - 1] * 18
    verify_t_target = 36.0  # us — crisp shock-impact + port-jet + sabot-umbrella frame!
    verify_idx = int(np.argmin(np.abs(np.array(common_times) - verify_t_target)))
    verify_png = FIGURES_DIR / "w5_muzzle_blast_movie_verify.png"

    writer = imageio.get_writer(
        str(out_mp4), fps=fps, codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=1,
    )
    t_ren0 = time.time()
    prev_ci = -1
    cached_rgb = None
    for fnum, ci in enumerate(frame_indices):
        if ci != prev_ci:
            tus = common_times[ci]
            suptitle.set_text(
                f"Audited 3D Compressible Muzzle Blast (Wave 5B v2, 20 psig)  |  t = {tus:5.1f} us  (~20,800x Slow Motion)"
            )
            cur_fx.set_xdata([tus, tus])
            cur_fy.set_xdata([tus, tus])
            for k, (ax, cd) in enumerate(zip(axes_flow, cases_data)):
                im_list[k].set_data(cd["U_frames"][ci])
                if contour_sets[k] is not None:
                    contour_sets[k].remove()
                    contour_sets[k] = None
                pf = cd["P_frames"][ci]
                if np.nanmax(pf) >= p_levels[0]:
                    contour_sets[k] = ax.contour(
                        x_grid, y_grid, pf, levels=p_levels,
                        colors="#E0F2FE", linewidths=0.75, alpha=0.72, zorder=4,
                    )
                fx_v = float(np.interp(tus, cd["ft_us"], cd["fx"]))
                fy_v = float(np.interp(tus, cd["ft_us"], cd["fy"]))
                hud_texts[k].set_text(f"Fx = {fx_v:+6.2f} N\nFy = {fy_v:+6.3f} N")

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            cached_rgb = buf[:, :, :3].copy()
            if ci == verify_idx and not verify_png.exists():
                fig.savefig(str(verify_png), dpi=130, facecolor=fig.get_facecolor())
            prev_ci = ci

        writer.append_data(cached_rgb)
        if (fnum + 1) % 50 == 0 or fnum == len(frame_indices) - 1:
            print(f"  Rendered frame {fnum + 1}/{len(frame_indices)} ({time.time() - t_ren0:.1f}s)", flush=True)

    writer.close()
    plt.close(fig)
    print(f"[SAVED] {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) + {verify_png}", flush=True)
    return out_mp4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="Run the 4 OpenFOAM cases with z=0 slice exports")
    ap.add_argument("--render", action="store_true", help="Render the 4-way H.264 MP4 movie")
    ap.add_argument("--force", action="store_true", help="Force re-run OpenFOAM even if slices exist")
    args = ap.parse_args()
    if not args.run and not args.render:
        args.run = True
        args.render = True
    if args.run:
        run_movie_cases(force=args.force)
    if args.render:
        render_muzzle_blast_movie(VIDEOS_DIR / "04_muzzle_blast_4way_20psig.mp4", fps=24)
