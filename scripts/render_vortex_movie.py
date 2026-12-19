"""Gate 0 Preview Screenshot Dashboard & Cinema-Grade 30 FPS Dual-Plane Vortex-Shedding Movie Renderer."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import imageio.v2 as imageio

from campaign_config import D_68, FIGURES_DIR, REPORT_DIR, RHO_AIR, RUNS_GPU_DIR, U_LAUNCH, VIDEOS_DIR
from gpu_lbm_solver import run_gpu_lbm_case


def _compute_vort_z(ux: np.ndarray, uy: np.ndarray, D_vox: float, U_lb: float, smooth_sigma: float = 0.0) -> np.ndarray:
    """Dimensionless spanwise vorticity omega_z * D / U_0 on (nx, ny) midplane."""
    if smooth_sigma > 0:
        ux = gaussian_filter(ux, sigma=smooth_sigma)
        uy = gaussian_filter(uy, sigma=smooth_sigma)
    duy_dx = np.gradient(uy, axis=0)
    dux_dy = np.gradient(ux, axis=1)
    return (duy_dx - dux_dy) * (D_vox / U_lb)


def _compute_vort_x(uy: np.ndarray, uz: np.ndarray, D_vox: float, U_lb: float, smooth_sigma: float = 0.0) -> np.ndarray:
    """Dimensionless streamwise vorticity omega_x * D / U_0 on (ny, nz) cross-wake plane."""
    if smooth_sigma > 0:
        uy = gaussian_filter(uy, sigma=smooth_sigma)
        uz = gaussian_filter(uz, sigma=smooth_sigma)
    duz_dy = np.gradient(uz, axis=0)
    duy_dz = np.gradient(uy, axis=1)
    return (duz_dy - duy_dz) * (D_vox / U_lb)


def render_gpu_preview_dashboard() -> Path:
    """Render immediate 4-panel Gate 0 GPU preview + fill-viscosity intuition dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    s_std = json.loads((RUNS_GPU_DIR / "w0_gpu_smooth_std/summary.json").read_text(encoding="utf-8"))
    s_hi = json.loads((RUNS_GPU_DIR / "w0_gpu_smooth_hires/summary.json").read_text(encoding="utf-8"))
    s_sp = json.loads((RUNS_GPU_DIR / "w0_gpu_spin025/summary.json").read_text(encoding="utf-8"))
    fill_path = REPORT_DIR / "gate0_fill_viscosity.json"
    fill = json.loads(fill_path.read_text(encoding="utf-8")) if fill_path.exists() else {}

    h_std = np.loadtxt(RUNS_GPU_DIR / "w0_gpu_smooth_std/force_history.csv", delimiter=",", skiprows=1)
    h_sp = np.loadtxt(RUNS_GPU_DIR / "w0_gpu_spin025/force_history.csv", delimiter=",", skiprows=1)

    sn_std = np.load(RUNS_GPU_DIR / "w0_gpu_smooth_std/midplane_snapshots.npz")
    sn_sp = np.load(RUNS_GPU_DIR / "w0_gpu_spin025/midplane_snapshots.npz")
    k_std = sorted([k for k in sn_std.files if k.startswith("t_")], key=lambda s: float(s[2:]))[-1]
    k_sp = sorted([k for k in sn_sp.files if k.startswith("t_")], key=lambda s: float(s[2:]))[-1]

    fig = plt.figure(figsize=(16.5, 9.8), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.22)

    def style_ax(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    # Panel A: Dual cutaway (Top = Smooth Re=1.01e5, Bottom = Magnus Spin Omega*=-0.25)
    gs_a = gs[0, 0].subgridspec(2, 1, hspace=0.40)
    for row_i, (lbl, sn, kk, s_inf) in enumerate([
        (f"Smooth Sphere ($Re=1.01\\times10^5$, $C_D={s_std['Cd_mean']:.4f}$, $C_y={s_std['Cy_mean']:+.4f}$)", sn_std, k_std, s_std),
        (f"Magnus Spin ($\\Omega^*_\\perp=0.25$, $C_D={s_sp['Cd_mean']:.4f}$, $C_L={s_sp['Cy_mean']:+.4f}$ ↑)", sn_sp, k_sp, s_sp),
    ]):
        ax = fig.add_subplot(gs_a[row_i])
        u = sn[kk]
        sol = sn["solid_z"]
        u_lb = float(s_inf.get("U_lb", 0.085))
        D_v = float(s_inf["D_vox"])
        xc_v = 2.5 * D_v
        yc_v = 0.5 * u.shape[2]
        umag = np.ma.array(np.sqrt(u[0]**2 + u[1]**2 + u[2]**2).T / u_lb, mask=(sol.T == 1))
        x_D = (np.arange(umag.shape[1]) - xc_v) / D_v
        y_D = (np.arange(umag.shape[0]) - yc_v) / D_v
        im = ax.imshow(umag, origin="lower", extent=[x_D[0], x_D[-1], y_D[0], y_D[-1]], cmap="turbo", vmin=0.0, vmax=1.40, aspect="equal")
        vz = _compute_vort_z(u[0], u[1], D_v, u_lb).T
        ax.contour(x_D, y_D, np.ma.array(vz, mask=(sol.T == 1)), levels=[-6, -3, 3, 6], colors="white", linewidths=0.45, alpha=0.55)
        ax.set_xlim(-1.2, 6.8)
        ax.set_ylim(-1.9, 1.9)
        ax.set_facecolor("#1E293B")
        ax.set_title(lbl, fontsize=9.2, fontweight="bold", color="#F8FAFC", pad=3)
        ax.set_ylabel("y / D", fontsize=8.5, color="#E2E8F0")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        if row_i == 1:
            ax.set_xlabel("x / D  (Flow →)", fontsize=8.5, color="#E2E8F0")
        cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
        cb.set_label("$|U|/U_0$", fontsize=7.5, color="#CBD5E1")
        cb.ax.tick_params(colors="#CBD5E1", labelsize=7)

    # Panel B: Unsteady Force History (Smooth vs Magnus)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    ax2.plot(h_std[:, 1], h_std[:, 3], lw=0.95, color="#38BDF8", alpha=0.9, label=f"Smooth $C_y$ ($St_1={s_std['St1']:.3f}$, rms={s_std['Cy_rms']:.3f})")
    ax2.plot(h_std[:, 1], h_std[:, 4], lw=0.80, color="#A78BFA", alpha=0.75, label=f"Smooth $C_z$ (rms={s_std['Cz_rms']:.3f})")
    ax2.plot(h_sp[:, 1], h_sp[:, 3], lw=1.10, color="#FB923C", alpha=0.95, label=f"Spin $\\Omega^*_\\perp=0.25$ $C_L$ (mean={s_sp['Cy_mean']:+.3f})")
    ax2.axhline(s_sp["Cy_mean"], color="#FB923C", ls="--", lw=1.0, alpha=0.7)
    ax2.axhline(0.0, color="#64748B", ls=":", lw=0.8)
    ax2.set_xlabel("Convective Time $t^* = t U_0 / D$", fontsize=9.5)
    ax2.set_ylabel("Lateral / Lift Coefficient", fontsize=9.5)
    ax2.set_title(f"B. Unsteady Shedding & Magnus Lift (RTX 3060 {s_std['mlups']:.0f}–{s_hi['mlups']:.0f} MLUPS)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel C: 360-deg Azimuthal Wake-Wandering Lissajous (Cy vs Cz)
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    m_std = h_std[:, 1] >= 40.0
    m_sp = h_sp[:, 1] >= 40.0
    sc = ax3.scatter(h_std[m_std, 4], h_std[m_std, 3], c=h_std[m_std, 1], cmap="cool", s=8, alpha=0.7, label="Smooth (0 rpm): 360° Random Walk")
    ax3.plot(h_std[m_std, 4], h_std[m_std, 3], lw=0.45, color="#38BDF8", alpha=0.28)
    ax3.scatter(h_sp[m_sp, 4], h_sp[m_sp, 3], color="#FB923C", s=8, alpha=0.55, label="Spin $\\Omega^*_\\perp=0.25$: Locked +Lift Band")
    ax3.axhline(0, color="#64748B", ls=":", lw=0.8)
    ax3.axvline(0, color="#64748B", ls=":", lw=0.8)
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.set_xlabel("Horizontal Side-Force $C_z$ (target left/right)", fontsize=9.5)
    ax3.set_ylabel("Vertical Lift-Force $C_y$ (target down/up)", fontsize=9.5)
    ax3.set_title("C. Chaotic Azimuthal Wake-Wandering Lissajous ($t^* \\geq 40$)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="lower right")
    cb3 = plt.colorbar(sc, ax=ax3, fraction=0.04, pad=0.02)
    cb3.set_label("$t^*$", color="#CBD5E1", fontsize=8)
    cb3.ax.tick_params(colors="#CBD5E1", labelsize=7.5)

    # Panel D: Internal Liquid-Fill Ekman Spin Coupling (Two Regimes!)
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    if fill:
        pal = ["#38BDF8", "#34D399", "#FBBF24", "#FB923C", "#F87171"]
        mus = sorted([int(k) for k in fill.keys() if k.isdigit()])
        barrel = fill.get("barrel_4ms", {})
        for col, mu in zip(pal, mus):
            err = fill[str(mu)].get("max_cons_err_pct", 0.0)
            if err > 5.0:
                continue
            h = np.array(fill[str(mu)]["history"])
            x_ft = 44.6 * np.log(1.0 + U_LAUNCH * h[:, 0] / 44.6) / 0.3048
            if str(mu) in barrel:
                hb = np.array(barrel[str(mu)]["history"])
                xb_ft = 44.6 * np.log(1.0 + U_LAUNCH * hb[:, 0] / 44.6) / 0.3048
                eq_pct = barrel[str(mu)]["omega_eq_ratio"] * 100.0
                ax4.plot(xb_ft, hb[:, 1] * 100.0, lw=2.3, color=col, label=f"{mu} cP (4ms barrel → {eq_pct:.0f}%)")
                ax4.plot(x_ft, h[:, 1] * 100.0, lw=1.2, ls=":", color=col, alpha=0.65)
            else:
                ax4.plot(x_ft, h[:, 1] * 100.0, lw=2.0, color=col, label=f"{mu} cP ($\\tau_E={fill[str(mu)]['tau_ekman_ms']:.1f}$ ms)")
        ax4.axhline(32.0, color="#F8FAFC", ls="--", lw=1.1, alpha=0.8, label="Impulsive kick limit (dotted → 32%)")
        ax4.set_xlim(0, 40)
        ax4.set_ylim(28, 102)
        ax4.set_xlabel("Downrange Distance [ft] (at 290 fps launch)", fontsize=9.5)
        ax4.set_ylabel("Retained Shell Spin $\\omega_{shell}/\\omega_0$ [%]", fontsize=9.5)
        ax4.set_title("D. Liquid-Fill Coupling: 4ms Barrel (Solid) vs. Tip Kick (Dotted)", fontsize=9.8, fontweight="bold")
        ax4.legend(fontsize=7.6, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="center right")

    fig.suptitle(
        f"Solving Paintball — Gate 0 RTX 3060 GPU Preview | Std $C_D={s_std['Cd_mean']:.4f}$ vs HiRes $C_D={s_hi['Cd_mean']:.4f}$ (0.64% Δ)",
        fontsize=13,
        fontweight="bold",
        color="#F8FAFC",
        y=0.97,
    )
    out_png = FIGURES_DIR / "w0_gpu_preview_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[PNG OK] {out_png} ({out_png.stat().st_size/1024:.0f} KB)", flush=True)
    return out_png


def run_and_render_cinema_vortex_movie(
    case_name: str = "w0_gpu_movie_smooth_re1e5",
    out_mp4: Path | None = None,
    fps: int = 30,
    render_only: bool = False,
) -> Path:
    """Run dense dual-plane RTX 3060 GPU simulation (600 frames) and render cinema 30 FPS H.264 MP4."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_mp4 or (VIDEOS_DIR / "00_gate0_random_vortex_shedding_preview.mp4")

    mv_path = RUNS_GPU_DIR / case_name / "movie_frames.npz"
    sum_path = RUNS_GPU_DIR / case_name / "summary.json"
    if render_only and mv_path.exists() and sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
    else:
        summary = run_gpu_lbm_case(
            case_name=case_name,
            Re=1.0145e5,
            nx=384,
            ny=192,
            nz=192,
            D_vox=38.0,
            U_lb=0.085,
            t_star_max=170.0,
            t_star_avg_start=35.0,
            precision="fp32",
            save_snapshots=True,
            movie_dt_star=0.25,
            movie_start_tstar=20.0,
            force_rerun=False,
        )
    d = np.load(mv_path)
    t_mv = d["t_star"].astype(np.float64)
    zf = d["z_frames"].astype(np.float32)  # (N, 3, nx, ny)
    xf = d["x_frames"].astype(np.float32)  # (N, 3, ny, nz)
    sol_z = d["solid_z"]
    D_v = float(d["D_vox"])
    U_lb = float(d["U_lb"])
    xc_v = float(d["xc_vox"])
    yc_v = float(d["yc_vox"])
    zc_v = float(d["zc_vox"])
    ix_w = int(d["ix_wake"])

    fh = np.loadtxt(RUNS_GPU_DIR / case_name / "force_history.csv", delimiter=",", skiprows=1)
    t_fh = fh[:, 1]
    Cy_mv = np.interp(t_mv, t_fh, fh[:, 3])
    Cz_mv = np.interp(t_mv, t_fh, fh[:, 4])

    # Convert side force to approximate target-plane lateral drift over 100 ft using ballistic impulse scale
    # a_lat = q * A * C_lat / m  =>  integrated cumulative wake-drift excursion proxy
    A_ref = math.pi * D_68**2 / 4.0
    a_scale = 0.5 * RHO_AIR * (U_LAUNCH**2) * A_ref / 0.0030  # m/s^2 per unit C_lat
    t_conv = D_68 / U_LAUNCH
    dt_phys = np.gradient(t_mv * t_conv)
    # Show running target-plane drift velocity & scaled displacement proxy over this t* window (inches)
    vy = np.cumsum(Cy_mv * a_scale * dt_phys)
    vz = np.cumsum(Cz_mv * a_scale * dt_phys)
    drift_y_in = np.cumsum(vy * dt_phys) * 39.3701
    drift_z_in = np.cumsum(vz * dt_phys) * 39.3701

    nx, ny = zf.shape[2], zf.shape[3]
    nz = xf.shape[3]
    x_D = (np.arange(nx) - xc_v) / D_v
    y_D = (np.arange(ny) - yc_v) / D_v
    z_D = (np.arange(nz) - zc_v) / D_v
    x_wake_D = (ix_w - xc_v) / D_v

    # Pre-crop streamwise region [-1.0D, 6.2D] x [-1.9D, 1.9D] for crisp TRUE 1:1 rendering
    mx = (x_D >= -1.0) & (x_D <= 6.2)
    my = (y_D >= -1.9) & (y_D <= 1.9)
    mz = (z_D >= -1.9) & (z_D <= 1.9)
    x_D_c, y_D_c, z_D_c = x_D[mx], y_D[my], z_D[mz]
    sol_c = sol_z[np.ix_(mx, my)].T

    # Cross-wake centroid trail (velocity deficit = max(0, 1 - ux/U_lb))
    cen_y = []
    cen_z = []
    YY, ZZ = np.meshgrid(z_D_c, y_D_c)
    for i in range(len(t_mv)):
        ux_c = xf[i, 0][np.ix_(my, mz)] / U_lb
        deficit = np.clip(1.0 - ux_c, 0.0, 1.2) ** 2
        wsum = float(np.sum(deficit))
        if wsum > 1e-4:
            cen_y.append(float(np.sum(deficit * YY) / wsum))
            cen_z.append(float(np.sum(deficit * ZZ) / wsum))
        else:
            cen_y.append(0.0)
            cen_z.append(0.0)
    cen_y = np.array(cen_y)
    cen_z = np.array(cen_z)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#070D19")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.55, 1.0], width_ratios=[1.85, 1.0], hspace=0.33, wspace=0.16, left=0.06, right=0.97, top=0.90, bottom=0.08)

    ax_z = fig.add_subplot(gs[0, 0])
    ax_x = fig.add_subplot(gs[0, 1])
    ax_f = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    for ax in (ax_z, ax_x, ax_f, ax_d):
        ax.set_facecolor("#0E1726")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    vz0 = _compute_vort_z(zf[0, 0], zf[0, 1], D_v, U_lb, smooth_sigma=1.15)[np.ix_(mx, my)].T
    vx0 = _compute_vort_x(xf[0, 1], xf[0, 2], D_v, U_lb, smooth_sigma=1.15)[np.ix_(my, mz)]

    # Use dark-centered diverging palette ('icefire' / custom dark-zero) or clean 'RdBu_r' with smoothed field
    im_z = ax_z.imshow(np.ma.array(vz0, mask=(sol_c == 1)), origin="lower", extent=[x_D_c[0], x_D_c[-1], y_D_c[0], y_D_c[-1]], cmap="RdBu_r", vmin=-8.0, vmax=8.0, aspect="equal", interpolation="bilinear")
    ax_z.set_xlim(-1.0, 6.2)
    ax_z.set_ylim(-1.9, 1.9)
    ax_z.axvline(x_wake_D, color="#FDE047", ls="--", lw=1.1, alpha=0.85)
    ax_z.set_xlabel("x / D   (dashed yellow = cross-wake slice)", fontsize=8.5)
    ax_z.set_ylabel("y / D", fontsize=8.5)
    ax_z.set_title("Mid-Plane (z = 0) Spanwise Vorticity $\\omega_z D / U_0$", fontsize=9.8, fontweight="bold", color="#F8FAFC")
    cb_z = plt.colorbar(im_z, ax=ax_z, fraction=0.025, pad=0.015)
    cb_z.ax.tick_params(colors="#CBD5E1", labelsize=7)

    im_x = ax_x.imshow(vx0, origin="lower", extent=[z_D_c[0], z_D_c[-1], y_D_c[0], y_D_c[-1]], cmap="PuOr_r", vmin=-6.5, vmax=6.5, aspect="equal", interpolation="bilinear")
    circle = plt.Circle((0, 0), 0.5, fill=False, edgecolor="#0F172A", ls="--", lw=1.2, alpha=0.75)
    ax_x.add_patch(circle)
    trail_x, = ax_x.plot([], [], color="#06B6D4", lw=1.7, alpha=0.9)
    dot_x, = ax_x.plot([], [], "o", color="#FDE047", markersize=6.5, markeredgecolor="#070D19", markeredgewidth=1.0)
    ax_x.set_xlim(-1.5, 1.5)
    ax_x.set_ylim(-1.5, 1.5)
    ax_x.set_xlabel("z / D", fontsize=8.5)
    ax_x.set_ylabel("y / D", fontsize=8.5)
    ax_x.set_title(f"Cross-Wake (x = +{x_wake_D:.1f} D) Streamwise Vorticity & Centroid", fontsize=9.5, fontweight="bold", color="#F8FAFC")

    ax_f.grid(alpha=0.16, color="#94A3B8")
    ln_cy, = ax_f.plot([], [], color="#38BDF8", lw=1.45, label="Vertical $C_y$")
    ln_cz, = ax_f.plot([], [], color="#F472B6", lw=1.30, label="Horizontal $C_z$")
    ax_f.axhline(0, color="#64748B", ls=":", lw=0.8)
    ax_f.set_ylim(-0.14, 0.14)
    ax_f.set_xlabel("Convective Time $t^* = t U_0 / D$", fontsize=8.5)
    ax_f.set_ylabel("Lateral Force Coeff.", fontsize=8.5)
    ax_f.set_title("Unsteady Side Forces Driving Knuckleball Random Walk", fontsize=9.5, fontweight="bold", color="#F8FAFC")
    ax_f.legend(fontsize=7.8, loc="upper right", facecolor="#070D19", edgecolor="#334155", labelcolor="#F1F5F9")

    # Bottom-Right: Live 360-deg Azimuthal Side-Force Vector & Lissajous Trail (Cz vs Cy)
    ax_d.grid(alpha=0.16, color="#94A3B8")
    for r_ring in (0.04, 0.08, 0.12):
        ax_d.add_patch(plt.Circle((0, 0), r_ring, fill=False, edgecolor="#334155", ls=":", lw=0.75))
    ln_dr, = ax_d.plot([], [], color="#34D399", lw=1.35, alpha=0.85)
    vec_dr, = ax_d.plot([], [], color="#FDE047", lw=2.0, alpha=0.95)
    dot_dr, = ax_d.plot([], [], "o", color="#FDE047", markersize=6.5, markeredgecolor="#070D19", markeredgewidth=0.9)
    ax_d.set_xlim(-0.135, 0.135)
    ax_d.set_ylim(-0.135, 0.135)
    ax_d.set_aspect("equal", adjustable="box")
    ax_d.axhline(0, color="#64748B", ls=":", lw=0.8)
    ax_d.axvline(0, color="#64748B", ls=":", lw=0.8)
    ax_d.set_xlabel("Horizontal Side-Force $C_z$", fontsize=8.5)
    ax_d.set_ylabel("Vertical Side-Force $C_y$", fontsize=8.5)
    ax_d.set_title("360° Chaotic Side-Force Vector & Trail", fontsize=9.5, fontweight="bold", color="#F8FAFC")

    title_txt = fig.suptitle("", fontsize=10.6, fontweight="bold", color="#F8FAFC", y=0.96)

    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=16)
    trail_len = 80
    for i in range(len(t_mv)):
        vz_i = _compute_vort_z(zf[i, 0], zf[i, 1], D_v, U_lb, smooth_sigma=1.15)[np.ix_(mx, my)].T
        vx_i = _compute_vort_x(xf[i, 1], xf[i, 2], D_v, U_lb, smooth_sigma=1.15)[np.ix_(my, mz)]
        im_z.set_data(np.ma.array(vz_i, mask=(sol_c == 1)))
        im_x.set_data(vx_i)

        i0 = max(0, i - trail_len)
        trail_x.set_data(cen_y[i0:i + 1], cen_z[i0:i + 1])
        dot_x.set_data([cen_y[i]], [cen_z[i]])

        w0 = max(0, i - 180)
        ax_f.set_xlim(t_mv[w0], max(t_mv[w0] + 45.0, t_mv[i] + 2.0))
        ln_cy.set_data(t_mv[w0:i + 1], Cy_mv[w0:i + 1])
        ln_cz.set_data(t_mv[w0:i + 1], Cz_mv[w0:i + 1])

        ln_dr.set_data(Cz_mv[i0:i + 1], Cy_mv[i0:i + 1])
        vec_dr.set_data([0.0, Cz_mv[i]], [0.0, Cy_mv[i]])
        dot_dr.set_data([Cz_mv[i]], [Cy_mv[i]])

        title_txt.set_text(
            f"Solving Paintball — 3D Random Vortex Shedding & Wake Wandering | "
            f".68\" Smooth Sphere (Re=1.01×10⁵, 0 rpm) | t* = {t_mv[i]:5.1f} | C_D = {summary['Cd_mean']:.3f}"
        )
        fig.canvas.draw()
        if i == len(t_mv) // 2:
            fig.savefig(FIGURES_DIR / "w0_movie_frame_verify.png", facecolor=fig.get_facecolor())
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.append_data(buf)

    writer.close()
    plt.close(fig)
    print(f"[MP4 OK] {out_mp4} ({len(t_mv)} frames @ {fps} FPS, {out_mp4.stat().st_size/1e6:.1f} MB)", flush=True)
    return out_mp4


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("png", "both"):
        render_gpu_preview_dashboard()
    if mode in ("mp4", "both"):
        run_and_render_cinema_vortex_movie(render_only=False)
    if mode == "render_only":
        run_and_render_cinema_vortex_movie(render_only=True)
