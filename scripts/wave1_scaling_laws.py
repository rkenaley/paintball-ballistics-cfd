"""Wave 1 (Pillar 1): Caliber, Weight, Density & Reynolds-Number Scaling / Disturbance-Damping Laws.

Supports modular execution:
  python wave1_scaling_laws.py --gpu-only   # 5 RTX 3060 Re-sweep cases (Re=2.5e4..2.2e5) + reuse w0_gpu_smooth_std
  python wave1_scaling_laws.py --cpu-only   # 8 OpenFOAM G2 WALE+vanDriest smooth vs 100um-seamed Re-sweep cases
  python wave1_scaling_laws.py --analyze    # Analytical + CFD-calibrated scaling laws & dashboard PNG
  python wave1_scaling_laws.py --all        # Full Wave 1 execution + analysis
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from campaign_config import (
    CALIBER_TABLE,
    CASES_OF_DIR,
    D_68,
    FIGURES_DIR,
    GEOMS_DIR,
    MAX_MPI_PROCS,
    NU_AIR,
    REPORT_DIR,
    RHO_AIR,
    RUNS_GPU_DIR,
    U_LAUNCH,
)
from geom_paintballoids import make_seamed_sphere_stl, make_sphere_stl
from gpu_lbm_solver import run_gpu_lbm_case
from of_runner import load_status, parse_checkmesh, run_of_case
from wave0_verify_and_fill import W0_OF_DIR, build_external_sphere_case

W1_OF_DIR = CASES_OF_DIR / "wave1"
W1_OF_STATUS = REPORT_DIR / "wave1_of_status.json"
W1_GPU_STATUS = REPORT_DIR / "wave1_gpu_status.json"
W1_SUMMARY_PATH = REPORT_DIR / "wave1_summary.json"

# Reynolds numbers spanning .43 downrange (2.5e4) through .68 downrange (5e4), .50 launch (7.5e4),
# .68 launch (1.0145e5), .75/hot launch (1.5e5), and pre-drag-crisis (2.2e5).
RE_GPU_LIST = [2.5e4, 5.0e4, 7.5e4, 1.0145e5, 1.50e5, 2.20e5]
RE_OF_LIST = [2.5e4, 5.0e4, 1.0145e5, 1.80e5]


def run_wave1_gpu() -> dict:
    """Run RTX 3060 D3Q27 RR-LBM Reynolds-number sweep (reusing w0_gpu_smooth_std at Re=1.0145e5)."""
    results = load_status(W1_GPU_STATUS)
    for Re in RE_GPU_LIST:
        tag = f"re_{int(round(Re / 1000.0))}k"
        if abs(Re - 1.0145e5) < 500.0:
            w0_sum = RUNS_GPU_DIR / "w0_gpu_smooth_std/summary.json"
            if w0_sum.exists():
                results[tag] = json.loads(w0_sum.read_text(encoding="utf-8"))
                W1_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(f"[W1 GPU REUSE] {tag} <- w0_gpu_smooth_std (Cd={results[tag]['Cd_mean']:.4f})", flush=True)
                continue
        cname = f"w1_gpu_smooth_{tag}"
        res = run_gpu_lbm_case(
            case_name=cname,
            Re=Re,
            nx=448,
            ny=224,
            nz=224,
            D_vox=44.0,
            U_lb=0.085,
            t_star_max=200.0,
            t_star_avg_start=40.0,
            precision="fp32",
            save_snapshots=True,
            force_rerun=False,
        )
        results[tag] = res
        W1_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_wave1_cpu() -> dict:
    """Run OpenFOAM G2 WALE+vanDriest smooth vs 100um equatorial-seam Reynolds-number sweep."""
    import shutil

    stl_smooth = GEOMS_DIR / "sphere_smooth.stl"
    if not stl_smooth.exists():
        make_sphere_stl(D_68, subdiv=5, out_path=stl_smooth)
    stl_seam100 = GEOMS_DIR / "sphere_seam_100um_phi45.stl"
    if not stl_seam100.exists():
        make_seamed_sphere_stl(D_68, seam_h=100e-6, seam_w=0.0006, phi_deg=45.0, subdiv=6, out_path=stl_seam100)

    g2_smooth_poly = W0_OF_DIR / "w0_of_g2_wale/constant/polyMesh"
    g2_seam_poly = None
    results = load_status(W1_OF_STATUS)

    # 1. Smooth sphere across Re (reuses verified 335k G2 polyMesh!)
    for Re in RE_OF_LIST:
        U_inf = Re * NU_AIR / D_68
        tag = f"w1_of_smooth_re{int(round(Re/1000.0))}k"
        if abs(Re - 1.0145e5) < 500.0:
            w0_st = load_status(REPORT_DIR / "gate0_of_status.json")
            if "w0_of_g2_wale" in w0_st and w0_st["w0_of_g2_wale"].get("status") == "done":
                results[tag] = w0_st["w0_of_g2_wale"]
                W1_OF_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
                continue
        if results.get(tag, {}).get("status") == "done":
            continue
        cdir = build_external_sphere_case(
            tag, stl_smooth, grid_level="G2", turb_model="WALE", compressible=False,
            D=D_68, U_inf=U_inf, t_star_end=35.0, base_dir=W1_OF_DIR,
        )
        reuse = g2_smooth_poly.exists() and parse_checkmesh(g2_smooth_poly.parent.parent / "log.cm").get("cells", 0) > 200000
        if reuse:
            shutil.copytree(g2_smooth_poly, cdir / "constant/polyMesh", dirs_exist_ok=True)
        results[tag] = run_of_case(
            cdir, solver="pimpleFoam", n_procs=MAX_MPI_PROCS,
            run_blockmesh=not reuse, run_snappy=not reuse, run_potential=True,
            D_ref=D_68, U_ref=U_inf, t_star_avg_start=15.0,
            status_path=W1_OF_STATUS, case_key=tag,
        )

    # 2. 100 um seamed sphere (phi=45 deg) across Re -> maps exact seam-tripped drag cliff & downrange un-tripping
    for Re in RE_OF_LIST:
        U_inf = Re * NU_AIR / D_68
        tag = f"w1_of_seam100_re{int(round(Re/1000.0))}k"
        if results.get(tag, {}).get("status") == "done":
            if g2_seam_poly is None and (W1_OF_DIR / tag / "constant/polyMesh").exists():
                g2_seam_poly = W1_OF_DIR / tag / "constant/polyMesh"
            continue
        cdir = build_external_sphere_case(
            tag, stl_seam100, grid_level="G2", turb_model="WALE", compressible=False,
            D=D_68, U_inf=U_inf, t_star_end=35.0, base_dir=W1_OF_DIR,
        )
        reuse = g2_seam_poly is not None and g2_seam_poly.exists()
        if reuse:
            shutil.copytree(g2_seam_poly, cdir / "constant/polyMesh", dirs_exist_ok=True)
        results[tag] = run_of_case(
            cdir, solver="pimpleFoam", n_procs=MAX_MPI_PROCS,
            run_blockmesh=not reuse, run_snappy=not reuse, run_potential=True,
            D_ref=D_68, U_ref=U_inf, t_star_avg_start=15.0,
            status_path=W1_OF_STATUS, case_key=tag,
        )
        if g2_seam_poly is None and results[tag].get("status") == "done":
            g2_seam_poly = cdir / "constant/polyMesh"

    return results


def compute_caliber_scaling_physics(cd_re_func) -> dict:
    """Compute exact physics-based ballistic, Reynolds, and accuracy-damping scaling across calibers & densities.

    Evaluates two physical launch constraints:
      (A) Fixed muzzle velocity U0 = 290 fps (88.392 m/s) — tournament chronograph rule
      (B) Fixed ASTM safety kinetic energy E0 = 12.5 J (equivalent to .68 3.0g @ 299 fps)
    """
    E_ASTM = 12.5  # Joules
    x_eval_ft = 100.0
    x_eval_m = x_eval_ft * 0.3048
    g = 9.80665

    def integrate_100ft(D: float, m: float, U0: float, s_perp_lo: float = 0.03025):
        """Integrate exact 3D quadratic-drag-coupled trajectory, drop, crosswind, steady-hook, & exact Welch PSD wake drift to 100 ft.

        Exact 3D drag-coupled lateral Green's function is G(s) = (X - x(s)) / u(s) (NOT T - s, which omitted lateral drag damping!).
        Substituting ds = dx/u(x), u(x) AND Cd cancel identically for constant-Cd quadratic drag:
            sigma_1D^2(X) = (1/4) * S_Cperp^(1)(0) * integral_0^X ((X-x)/u)^2 * (q(x)*A/m)^2 * (D/u) * (dx/u)
                          = (1/12) * S_Cperp^(1)(0) * (rho*A / (2*m))^2 * D * X^3
        Hence sigma_1D(X) = (sqrt(3)/8) * sqrt(S0) * (rho_air / rho_ball) * X^(3/2) / sqrt(D)
        — strictly invariant to U0 AND Cd, scaling as 1 / (rho_ball * sqrt(D))!
        S_Cperp^(1)(0) = 0.03025 +/- 0.00480 is the 7-run uniform D>=44 smooth-sphere ensemble mean (1,120 t* total).
        """
        dx = 0.10  # m
        x = 0.0
        u = U0
        vy = 0.0  # downward vertical speed [m/s] (coupled with vertical drag!)
        t = 0.0
        drop_m = 0.0
        A = math.pi * D * D / 4.0
        Re0 = U0 * D / NU_AIR
        steps = []
        while x < x_eval_m and u > 5.0:
            Re = u * D / NU_AIR
            Cd = float(cd_re_func(Re))
            v_tot = math.hypot(u, vy)
            k_drag = 0.5 * RHO_AIR * A * Cd / m
            dt = dx / u
            steps.append((t, x, u, Re, Cd, dt))
            ax = -k_drag * v_tot * u
            ay = g - k_drag * v_tot * vy
            u_next = max(5.0, u + ax * dt)
            vy_next = vy + ay * dt
            drop_m += 0.5 * (vy + vy_next) * dt
            u, vy = u_next, vy_next
            t += dt
            x += dx
        t_tot = t
        kernel_K = 0.0
        for (ti, xi, ui, Rei, Cdi, dti) in steps:
            qA_m = 0.5 * RHO_AIR * ui * ui * A / m
            # Exact 3D drag-coupled Green's function G(s) = (X - x(s)) / u(s)
            g_exact = max(0.0, x_eval_m - xi) / max(ui, 1.0)
            kernel_K += (g_exact ** 2) * (qA_m ** 2) * (D / ui) * dti
        # Isotropic 2D Gaussian radial CEP50 = 1.17741 * sigma_1D; R95 = 2.44775 * sigma_1D
        sigma_1d_m = math.sqrt(0.25 * s_perp_lo * kernel_K)
        cep50_in = 1.17741 * sigma_1d_m * 39.3701
        r95_in = 2.44775 * sigma_1d_m * 39.3701
        L_drag0 = (2.0 * m) / (RHO_AIR * A * float(cd_re_func(Re0)))
        bc_si = m / (float(cd_re_func(Re0)) * A)  # kg/m^2
        lat_accel_muzzle = 0.5 * RHO_AIR * U0 * U0 * A / m
        # Exact steady 0.010 C_lat deflection = (rho*A*0.010 / (4*m)) * X^2
        steady_010_in = (RHO_AIR * A * 0.010 * x_eval_m * x_eval_m / (4.0 * m)) * 39.3701
        # Exact 5 mph (2.2352 m/s) crosswind lag drift = W * (T - X/U0)
        wind_5mph_in = 2.2352 * max(0.0, t_tot - x_eval_m / U0) * 39.3701
        rho_b = m / ((math.pi / 6.0) * D ** 3)
        return {
            "U0_fps": round(U0 / 0.3048, 1),
            "E0_J": round(0.5 * m * U0 * U0, 2),
            "rho_ball_kg_m3": round(rho_b, 0),
            "Re0": round(Re0, 0),
            "Re_100ft": round(u * D / NU_AIR, 0),
            "U_100ft_fps": round(u / 0.3048, 1),
            "tof_100ft_ms": round(t_tot * 1000.0, 1),
            "drop_100ft_in": round(drop_m * 39.3701, 2),
            "wind_5mph_100ft_in": round(wind_5mph_in, 2),
            "steady_010_clat_100ft_in": round(steady_010_in, 2),
            "L_drag_m": round(L_drag0, 2),
            "BC_kg_m2": round(bc_si, 2),
            "lat_accel_per_Cl_m_s2": round(lat_accel_muzzle, 1),
            "wake_cep50_100ft_in": round(cep50_in, 2),
            "wake_r95_100ft_in": round(r95_in, 2),
            "psd0_used": s_perp_lo,
        }

    out = {"fixed_290fps": {}, "fixed_12p5J": {}, "density_sweep_68": {}}
    for ckey, spec in CALIBER_TABLE.items():
        cal = spec["caliber"].lstrip(".")
        D = spec["D"]
        m = spec["mass"]
        out["fixed_290fps"][cal] = integrate_100ft(D, m, U_LAUNCH)
        U_isoE = math.sqrt(2.0 * E_ASTM / m)
        out["fixed_12p5J"][cal] = integrate_100ft(D, m, U_isoE)

    # Density / mass sweep at fixed .68 caliber (2.4g light -> 3.0g std -> 3.6g heavy -> 4.5g ultra-dense)
    for m_g in (2.4, 2.7, 3.0, 3.3, 3.6, 4.2, 4.8):
        m = m_g * 1e-3
        out["density_sweep_68"][f"{m_g:.1f}g_290fps"] = integrate_100ft(D_68, m, U_LAUNCH)
        out["density_sweep_68"][f"{m_g:.1f}g_12p5J"] = integrate_100ft(D_68, m, math.sqrt(2.0 * E_ASTM / m))
    return out


def analyze_wave1() -> dict:
    """Compile Wave 1 CFD + analytical scaling summary and render publication dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    gpu = load_status(W1_GPU_STATUS)
    of = load_status(W1_OF_STATUS)

    # Build empirical Cd(Re) spline from completed GPU runs (fallback to 0.50 if sparse)
    re_pts, cd_pts, clat_pts, st_pts = [], [], [], []
    for Re in RE_GPU_LIST:
        tag = f"re_{int(round(Re / 1000.0))}k"
        if tag in gpu:
            re_pts.append(Re)
            cd_pts.append(float(gpu[tag]["Cd_mean"]))
            clat_pts.append(float(gpu[tag]["Clat_rms"]))
            st_pts.append(float(gpu[tag]["St1"]))

    def cd_re_interp(Re_val: float) -> float:
        if len(re_pts) >= 2:
            return float(np.interp(Re_val, re_pts, cd_pts))
        return 0.50

    scaling = compute_caliber_scaling_physics(cd_re_interp)
    summary = {
        "gpu_re_sweep": {k: {kk: v[kk] for kk in ("Re", "Cd_mean", "Clat_rms", "St1", "low_freq_frac", "mlups", "wall_min") if kk in v} for k, v in gpu.items()},
        "of_re_sweep": {k: {"cells": v.get("checkMesh", {}).get("cells"), "Cd_mean": v.get("aero", {}).get("Cd_mean"), "Cl_mean": v.get("aero", {}).get("Cl_mean"), "Clat_rms": v.get("aero", {}).get("Clat_rms"), "St1": v.get("aero", {}).get("St1")} for k, v in of.items()},
        "scaling_laws": scaling,
    }
    W1_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # --- Render Wave 1 4-Panel Dashboard ---
    fig = plt.figure(figsize=(15.5, 9.6), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)

    def style(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    # Panel A: Cd vs Re (GPU flat subcritical plateau + OpenFOAM smooth & Wave 2 100um seam points)
    ax1 = fig.add_subplot(gs[0, 0])
    style(ax1)
    if re_pts:
        ax1.semilogx(re_pts, cd_pts, "o-", lw=2.3, color="#38BDF8", label="GPU D3Q27 RR-LBM Smooth ($C_D = 0.500–0.507$)")
    ax1.axhline(0.47, color="#94A3B8", ls=":", lw=1.1, label="Textbook Subcritical Sphere (~0.47)")
    # Overlay Wave 0 & Wave 2 OpenFOAM G2 WALE points (honestly labeled!)
    w0_of = load_status(REPORT_DIR / "gate0_of_status.json")
    w2_of = load_status(REPORT_DIR / "wave2_of_status.json")
    if "w0_of_g2_wale" in w0_of:
        ax1.scatter([1.0145e5], [w0_of["w0_of_g2_wale"]["aero"]["Cd_mean"]], s=70, marker="s", color="#A78BFA", zorder=5,
                    label=f"OpenFOAM G2 WALE Smooth ($C_D={w0_of['w0_of_g2_wale']['aero']['Cd_mean']:.3f}$, pre-tripped)")
    if "w2_of_seam100_re55k" in w2_of and "w2_of_seam100_phi45" in w2_of:
        s_re = [5.5e4, 1.0145e5]
        s_cd = [w2_of["w2_of_seam100_re55k"]["aero"]["Cd_mean"], w2_of["w2_of_seam100_phi45"]["aero"]["Cd_mean"]]
        ax1.semilogx(s_re, s_cd, "^--", lw=2.0, color="#FB923C", markersize=7,
                     label="OpenFOAM G2 100 µm Seam ($y^+\\approx 6–9$ caveat)")
    ax1.axvspan(4.9e4, 1.015e5, color="#34D399", alpha=0.11, label=".68\" 0–100 ft Flight $Re$ Band")
    ax1.set_ylim(0.24, 0.58)
    ax1.set_xlabel("Reynolds Number $Re = U D / \\nu$", fontsize=9.5)
    ax1.set_ylabel("Drag Coefficient $C_D$", fontsize=9.5)
    ax1.set_title("A. Reynolds Sweep: Flat Subcritical GPU Plateau vs. OpenFOAM Transition", fontsize=9.6, fontweight="bold")
    ax1.legend(fontsize=7.3, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="lower left")

    # Panel B: Caliber Comparison — Irreducible 100-ft Wake CEP50 & Ballistic Length L_drag
    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2)
    cals = [spec["caliber"].lstrip(".") for spec in CALIBER_TABLE.values()]
    x = np.arange(len(cals))
    cep_290 = [scaling["fixed_290fps"][c]["wake_cep50_100ft_in"] for c in cals]
    cep_12j = [scaling["fixed_12p5J"][c]["wake_cep50_100ft_in"] for c in cals]
    w = 0.35
    b1 = ax2.bar(x - w / 2, cep_290, width=w, color="#38BDF8", label="Fixed 290 fps (Tournament Chrony)")
    b2 = ax2.bar(x + w / 2, cep_12j, width=w, color="#FB923C", label="Fixed 12.5 J ASTM Safety Ceiling")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}\"", ha="center", va="bottom", fontsize=7.8, color="#F8FAFC")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f".{c}\"" for c in cals], fontsize=9.5)
    ax2.set_ylabel("100-ft Irreducible Wake-Wandering CEP50 [in]", fontsize=9.2)
    ax2.set_title("B. Caliber Accuracy Scaling: Smaller Calibers Drift Faster!", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel C: Mass / Density Scaling at Fixed .68 Caliber (Priority #1 Accuracy vs Priority #2 Drop/BC)
    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3)
    ms = [2.4, 2.7, 3.0, 3.3, 3.6, 4.2, 4.8]
    c_290 = [scaling["density_sweep_68"][f"{m:.1f}g_290fps"]["wake_cep50_100ft_in"] for m in ms]
    c_12j = [scaling["density_sweep_68"][f"{m:.1f}g_12p5J"]["wake_cep50_100ft_in"] for m in ms]
    ax3.plot(ms, c_290, "o-", lw=2.3, color="#34D399", label="Fixed 290 fps (Heavier = Strictly Tighter CEP50!)")
    ax3.plot(ms, c_12j, "s--", lw=2.2, color="#FBBF24", label="Fixed 12.5 J (Exact $U_0$-invariance of wake drift!)")
    ax3.axvline(3.0, color="#F8FAFC", ls=":", lw=1.1, alpha=0.7, label=f"Standard .68\" (3.0 g → {scaling['fixed_290fps']['68']['wake_cep50_100ft_in']:.2f}\" CEP50)")
    ax3.set_xlabel("Paintball Mass at .68\" Caliber [g]", fontsize=9.5)
    ax3.set_ylabel("100-ft Wake-Wandering CEP50 [in]", fontsize=9.2)
    ax3.set_title("C. Exact 3D Drag-Coupled Scaling ($\\sigma_{\\perp} \\propto 1 / (\\rho_{\\text{ball}} \\sqrt{D})$, $U_0$- & $C_D$-Invariant!)", fontsize=9.1, fontweight="bold")
    ax3.legend(fontsize=7.6, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Ballistic Coefficient (BC) & Deceleration Length L_drag vs Caliber
    ax4 = fig.add_subplot(gs[1, 1])
    style(ax4)
    ld_vals = [scaling["fixed_290fps"][c]["L_drag_m"] * 3.28084 for c in cals]
    dr_290 = [scaling["fixed_290fps"][c]["drop_100ft_in"] for c in cals]
    dr_12j = [scaling["fixed_12p5J"][c]["drop_100ft_in"] for c in cals]
    ax4.plot(cals, ld_vals, "o-", lw=2.4, color="#38BDF8", label="Ballistic Length $L_{\\text{drag}}$ [ft] ($\\propto \\rho D / C_D$)")
    ax4_r = ax4.twinx()
    ax4_r.plot(cals, dr_290, "s--", lw=2.0, color="#A78BFA", label="100-ft Drop @ 290 fps [in]")
    ax4_r.plot(cals, dr_12j, "^:", lw=2.0, color="#F472B6", label="100-ft Drop @ 12.5 J [in]")
    ax4_r.tick_params(colors="#CBD5E1", labelsize=8.5)
    ax4_r.set_ylabel("100-ft Gravity Drop [in]", fontsize=9.2, color="#F472B6")
    ax4.set_xlabel("Caliber [in]", fontsize=9.5)
    ax4.set_ylabel("Ballistic Deceleration Length $L_{\\text{drag}}$ [ft]", fontsize=9.2)
    ax4.set_title("D. Secondary Metric: Ballistic Coefficient & Trajectory Flatness", fontsize=10, fontweight="bold")
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_r.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="upper center")
    ax4.set_ylim(95, 165)

    fig.suptitle("Wave 1 (Audited Rev 6) — Exact 3D Drag-Coupled Caliber, Mass & 7-Run Ensemble Wake-Wandering Scaling Laws", fontsize=11.8, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w1_scaling_laws_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[W1 ANALYZE OK] {out_png} & {W1_SUMMARY_PATH}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.gpu_only or args.all:
        run_wave1_gpu()
    if args.cpu_only or args.all:
        run_wave1_cpu()
    if args.analyze or args.all or args.gpu_only or args.cpu_only:
        analyze_wave1()
