"""Wave 3 (Pillar 4A): Smooth Sphere Spin Regularization of Chaotic Wake Shedding.
Sweeps Transverse (fastball), Longitudinal (rifled/axial), and Oblique spin axes on RTX 3060 GPU
to map wake-locking thresholds, low-frequency wandering suppression (St < 0.05), Magnus lift,
and Inverse-Magnus anchors (OpenFOAM CPU).

Supports modular execution:
  python wave3_spin_regularization.py --gpu-only
  python wave3_spin_regularization.py --cpu-only
  python wave3_spin_regularization.py --analyze
  python wave3_spin_regularization.py --all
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
    CASES_OF_DIR,
    D_68,
    FIGURES_DIR,
    GEOMS_DIR,
    MAX_MPI_PROCS,
    REPORT_DIR,
    RUNS_GPU_DIR,
    U_LAUNCH,
)
from gpu_lbm_solver import run_gpu_lbm_case
from of_runner import load_status, run_of_case
from wave0_verify_and_fill import build_external_sphere_case

W3_OF_DIR = CASES_OF_DIR / "wave3"
W3_OF_STATUS = REPORT_DIR / "wave3_of_status.json"
W3_GPU_STATUS = REPORT_DIR / "wave3_gpu_status.json"
W3_SUMMARY_PATH = REPORT_DIR / "wave3_summary.json"

# Transverse spin (omega around -z => +y lift in +x freestream)
OMEGA_PERP_GPU = [0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25, 0.40, 0.60]
# Longitudinal / axial spin (omega around +x => corkscrew/helical wake, zero net Magnus lift if aligned)
OMEGA_PAR_GPU = [0.0, 0.03, 0.06, 0.10, 0.15, 0.25, 0.40, 0.60, 0.85, 1.10]
# Oblique spin tilt at Omega* = 0.15 & 0.25 (angle from +x axis toward -z axis)
OBLIQUE_GPU = [
    ("w3_gpu_obl_o15_t15", 0.15, 15.0),
    ("w3_gpu_obl_o15_t30", 0.15, 30.0),
    ("w3_gpu_obl_o25_t15", 0.25, 15.0),
    ("w3_gpu_obl_o25_t30", 0.25, 30.0),
]


def run_wave3_gpu() -> dict:
    """Run RTX 3060 D3Q27 RR-LBM transverse, longitudinal, and oblique spin sweeps (reusing Gate 0 anchors)."""
    results = load_status(W3_GPU_STATUS)

    # 1. Transverse ("fastball") sweep
    for om in OMEGA_PERP_GPU:
        key = f"perp_{int(round(om * 100)):03d}"
        if om == 0.0:
            p = RUNS_GPU_DIR / "w0_gpu_smooth_std/summary.json"
            if p.exists():
                results[key] = json.loads(p.read_text(encoding="utf-8"))
                W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
                continue
        if abs(om - 0.25) < 1e-6:
            p = RUNS_GPU_DIR / "w0_gpu_spin025/summary.json"
            if p.exists():
                results[key] = json.loads(p.read_text(encoding="utf-8"))
                W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
                continue
        cname = f"w3_gpu_{key}"
        save_mv = abs(om - 0.15) < 1e-6
        res = run_gpu_lbm_case(
            case_name=cname,
            Re=1.0145e5,
            nx=448 if not save_mv else 384,
            ny=224 if not save_mv else 192,
            nz=224 if not save_mv else 192,
            D_vox=44.0 if not save_mv else 38.0,
            U_lb=0.085,
            t_star_max=200.0 if not save_mv else 170.0,
            t_star_avg_start=40.0 if not save_mv else 35.0,
            precision="fp32",
            omega_star=(0.0, 0.0, -om),
            save_snapshots=True,
            movie_dt_star=0.25 if save_mv else None,
            movie_start_tstar=20.0,
            force_rerun=False,
        )
        results[key] = res
        W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2. Longitudinal / axial ("rifled") sweep
    for om in OMEGA_PAR_GPU:
        key = f"par_{int(round(om * 100)):03d}"
        if om == 0.0:
            p = RUNS_GPU_DIR / "w0_gpu_smooth_std/summary.json"
            if p.exists():
                results[key] = json.loads(p.read_text(encoding="utf-8"))
                W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
                continue
        cname = f"w3_gpu_{key}"
        save_mv = abs(om - 0.40) < 1e-6
        res = run_gpu_lbm_case(
            case_name=cname,
            Re=1.0145e5,
            nx=448 if not save_mv else 384,
            ny=224 if not save_mv else 192,
            nz=224 if not save_mv else 192,
            D_vox=44.0 if not save_mv else 38.0,
            U_lb=0.085,
            t_star_max=200.0 if not save_mv else 170.0,
            t_star_avg_start=40.0 if not save_mv else 35.0,
            precision="fp32",
            omega_star=(om, 0.0, 0.0),
            save_snapshots=True,
            movie_dt_star=0.25 if save_mv else None,
            movie_start_tstar=20.0,
            force_rerun=False,
        )
        results[key] = res
        W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3. Oblique spin tilt sensitivity (parasitic Magnus from imperfectly aligned axial spin)
    for cname, om, tilt_deg in OBLIQUE_GPU:
        th = math.radians(tilt_deg)
        ox = om * math.cos(th)
        oz = -om * math.sin(th)
        res = run_gpu_lbm_case(
            case_name=cname,
            Re=1.0145e5,
            nx=448,
            ny=224,
            nz=224,
            D_vox=44.0,
            U_lb=0.085,
            t_star_max=200.0,
            t_star_avg_start=40.0,
            precision="fp32",
            omega_star=(ox, 0.0, oz),
            save_snapshots=True,
            force_rerun=False,
        )
        results[cname] = res
        W3_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def run_wave3_cpu() -> dict:
    """OpenFOAM G2 WALE+vanDriest rotating-wall anchors capturing Inverse Magnus Crisis & swirling BL."""
    import shutil

    stl_smooth = GEOMS_DIR / "sphere_smooth.stl"
    g2_poly = CASES_OF_DIR / "wave0/w0_of_g2_wale/constant/polyMesh"
    results = load_status(W3_OF_STATUS)
    # omega = 2 * U * Omega* / D  (at U=88.392, D=0.0174 => 10,160 rad/s per unit Omega*)
    om_unit = 2.0 * U_LAUNCH / D_68
    anchors = [
        ("w3_of_perp_006", (0.0, 0.0, -0.06 * om_unit)),
        ("w3_of_perp_012", (0.0, 0.0, -0.12 * om_unit)),
        ("w3_of_perp_040", (0.0, 0.0, -0.40 * om_unit)),
        ("w3_of_par_015",  (0.15 * om_unit, 0.0, 0.0)),
        ("w3_of_par_040",  (0.40 * om_unit, 0.0, 0.0)),
        ("w3_of_par_080",  (0.80 * om_unit, 0.0, 0.0)),
    ]
    for cname, om_vec in anchors:
        if results.get(cname, {}).get("status") == "done":
            continue
        cdir = build_external_sphere_case(
            cname, stl_smooth, grid_level="G2", turb_model="WALE", compressible=False,
            D=D_68, U_inf=U_LAUNCH, t_star_end=35.0, omega_vec=om_vec, base_dir=W3_OF_DIR,
        )
        reuse = g2_poly.exists()
        if reuse:
            shutil.copytree(g2_poly, cdir / "constant/polyMesh", dirs_exist_ok=True)
        results[cname] = run_of_case(
            cdir, solver="pimpleFoam", n_procs=MAX_MPI_PROCS,
            run_blockmesh=not reuse, run_snappy=not reuse, run_potential=True,
            D_ref=D_68, U_ref=U_LAUNCH, t_star_avg_start=15.0,
            status_path=W3_OF_STATUS, case_key=cname,
        )
    return results


def analyze_wave3() -> dict:
    """Compile Wave 3 Spin-Regularization Phase Diagram dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    gpu = load_status(W3_GPU_STATUS)
    of = load_status(W3_OF_STATUS)
    summary = {"gpu": gpu, "openfoam": of}
    W3_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.0, 9.6), dpi=160, facecolor="#0B1220")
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

    # Panel A: Transverse Magnus Lift & Inverse Magnus Crisis (GPU vs OpenFOAM)
    ax1 = fig.add_subplot(gs[0, 0])
    style(ax1)
    po, pcl, pcd, plf, prms = [], [], [], [], []
    for om in OMEGA_PERP_GPU:
        k = f"perp_{int(round(om * 100)):03d}"
        if k in gpu:
            po.append(om)
            pcl.append(gpu[k]["Cy_mean"])
            pcd.append(gpu[k]["Cd_mean"])
            plf.append(gpu[k].get("low_freq_frac", 0.0) * 100.0)
            prms.append(gpu[k]["Clat_rms"])
    if po:
        ax1.plot(po, pcl, "o-", lw=2.3, color="#FB923C", label="GPU D3Q27 LBM (Subcritical Magnus $C_L$)")
    of_po, of_pcl = [], []
    w0_st = load_status(REPORT_DIR / "gate0_of_status.json")
    if "w0_of_g2_spin025_wale" in w0_st and "aero" in w0_st["w0_of_g2_spin025_wale"]:
        of_po.append(0.25); of_pcl.append(w0_st["w0_of_g2_spin025_wale"]["aero"]["Cl_mean"])
    for om, k in [(0.06, "w3_of_perp_006"), (0.12, "w3_of_perp_012"), (0.40, "w3_of_perp_040")]:
        if k in of and "aero" in of[k]:
            of_po.append(om); of_pcl.append(of[k]["aero"]["Cl_mean"])
    if of_po:
        order = np.argsort(of_po)
        ax1.plot(np.array(of_po)[order], np.array(of_pcl)[order], "s--", lw=2.0, color="#38BDF8", label="OpenFOAM G2 WALE (Inverse Magnus Cliff!)")
    ax1.axhline(0, color="#64748B", ls=":", lw=1.0)
    ax1.axvspan(0.45, 0.65, color="#EF4444", alpha=0.13, label="Gelatin Shell Burst Risk")
    ax1.set_xlabel("Transverse Spin Ratio $\\Omega^*_\\perp = \\omega D / (2 U_0)$", fontsize=9.5)
    ax1.set_ylabel("Mean Lift Coefficient $C_L$", fontsize=9.5)
    ax1.set_title("A. Transverse Spin: Magnus Lift vs. Inverse Magnus Crisis", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B: Low-Frequency Chaotic Wake Wandering Suppression (St < 0.05) — PRIORITY #1!
    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2)
    ao, alfw, arms, acd = [], [], [], []
    for om in OMEGA_PAR_GPU:
        k = f"par_{int(round(om * 100)):03d}"
        if k in gpu:
            ao.append(om)
            alfw.append(gpu[k].get("low_freq_frac", 0.0) * 100.0)
            arms.append(gpu[k]["Clat_rms"])
            acd.append(gpu[k]["Cd_mean"])
    if po:
        ax2.plot(po, plf, "o-", lw=2.3, color="#FB923C", label="Transverse Spin $\\Omega^*_\\perp$ (Fastball)")
    if ao:
        ax2.plot(ao, alfw, "s-", lw=2.3, color="#34D399", label="Longitudinal Spin $\\Omega^*_\\parallel$ (Rifled/Axial)")
    ax2.set_xlabel("Spin Ratio $\\Omega^* = \\omega D / (2 U_0)$", fontsize=9.5)
    ax2.set_ylabel("Low-Freq Wandering Power Fraction ($St < 0.05$) [%]", fontsize=9.2)
    ax2.set_title("B. Chaotic Wake-Wandering Suppression (Lower = More Accurate!)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel C: Drag Coefficient & Unsteady RMS vs Spin Ratio
    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3)
    if po:
        ax3.plot(po, pcd, "o-", lw=2.1, color="#FB923C", label="Transverse $C_D(\\Omega^*_\\perp)$")
    if ao:
        ax3.plot(ao, acd, "s-", lw=2.1, color="#34D399", label="Longitudinal $C_D(\\Omega^*_\\parallel)$")
    ax3.set_xlabel("Spin Ratio $\\Omega^*$", fontsize=9.5)
    ax3.set_ylabel("Drag Coefficient $C_D$", fontsize=9.5)
    ax3.set_title("C. Drag Penalty of Transverse vs. Axial Spin", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Oblique Spin Tilt Parasitic Magnus Lift
    ax4 = fig.add_subplot(gs[1, 1])
    style(ax4)
    tilts = [0.0, 15.0, 30.0, 90.0]
    for om, col, tag in [(0.15, "#38BDF8", "o15"), (0.25, "#F472B6", "o25")]:
        t_ok, cl_ok = [], []
        k_par = f"par_{int(round(om * 100)):03d}"
        if k_par in gpu:
            t_ok.append(0.0); cl_ok.append(gpu[k_par]["Cy_mean"])
        for tdeg in (15, 30):
            ko = f"w3_gpu_obl_{tag}_t{tdeg}"
            if ko in gpu:
                t_ok.append(float(tdeg)); cl_ok.append(gpu[ko]["Cy_mean"])
        k_perp = f"perp_{int(round(om * 100)):03d}"
        if k_perp in gpu:
            t_ok.append(90.0); cl_ok.append(gpu[k_perp]["Cy_mean"])
        if t_ok:
            ax4.plot(t_ok, cl_ok, "o-", lw=2.2, color=col, label=f"$\\Omega^* = {om:.2f}$ Parasitic $C_L(\\theta_{{tilt}})$")
    ax4.set_xlabel("Spin Axis Tilt Off Flight Path $\\theta_{\\text{tilt}}$ [deg]", fontsize=9.5)
    ax4.set_ylabel("Parasitic Magnus Lift $C_L$", fontsize=9.5)
    ax4.set_title("D. Oblique Spin Alignment Error → Parasitic Drift", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.suptitle("Wave 3 (Pillar 4A) — Spin Regularization Phase Diagram (Transverse vs. Longitudinal vs. Oblique)", fontsize=12.5, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w3_spin_regularization_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Duplicate Spin Phase Diagram with Physical RPM on X-Axis (.68" @ 290 fps) ---
    rpm_per_omega = (2.0 * U_LAUNCH / D_68) * (60.0 / (2.0 * math.pi))  # ~97,021 rpm per unit Omega*
    fig_r = plt.figure(figsize=(16.0, 9.6), dpi=160, facecolor="#0B1220")
    gs_r = GridSpec(2, 2, figure=fig_r, hspace=0.33, wspace=0.25)

    # Panel A (RPM): Transverse Magnus Lift vs Inverse Magnus
    ax1r = fig_r.add_subplot(gs_r[0, 0]); style(ax1r)
    if po:
        ax1r.plot(np.array(po) * rpm_per_omega / 1000.0, pcl, "o-", lw=2.3, color="#FB923C", label="GPU D3Q27 LBM (Subcritical Magnus $C_L$)")
    if of_po:
        order = np.argsort(of_po)
        ax1r.plot(np.array(of_po)[order] * rpm_per_omega / 1000.0, np.array(of_pcl)[order], "s--", lw=2.0, color="#38BDF8", label="OpenFOAM G2 WALE (Inverse Magnus Cliff!)")
    ax1r.axhline(0, color="#64748B", ls=":", lw=1.0)
    ax1r.axvspan(0.45 * rpm_per_omega / 1000.0, 0.65 * rpm_per_omega / 1000.0, color="#EF4444", alpha=0.13, label="Gelatin Shell Burst Risk (~44–63k rpm)")
    ax1r.set_xlabel("Transverse Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.5)
    ax1r.set_ylabel("Mean Lift Coefficient $C_L$", fontsize=9.5)
    ax1r.set_title("A. Transverse Spin: Magnus Lift vs. Inverse Magnus Crisis", fontsize=10, fontweight="bold")
    ax1r.legend(fontsize=7.8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B (RPM): Low-Freq Wake Wandering Suppression (with 7-run 0-rpm ensemble ±1σ band!)
    ax2r = fig_r.add_subplot(gs_r[0, 1]); style(ax2r)
    if po:
        ax2r.plot(np.array(po) * rpm_per_omega / 1000.0, plf, "o-", lw=2.3, color="#FB923C", label="Transverse Spin (Fastball)")
    if ao:
        ax2r.plot(np.array(ao) * rpm_per_omega / 1000.0, alfw, "s-", lw=2.3, color="#34D399", label="Longitudinal Spin (Rifled/Axial)")
    ax2r.axhspan(16.6, 20.6, color="#94A3B8", alpha=0.16, label="7-Run 0-RPM Ensemble (18.6% ± 2.0%)")
    ax2r.axvspan(2.0, 10.0, color="#F59E0B", alpha=0.09, label="Slow-Spin Lock-In Band (~2–10k rpm)")
    ax2r.axvline(0.40 * rpm_per_omega / 1000.0, color="#34D399", ls="--", lw=1.1, alpha=0.75, label="Axial Sweet Spot (~38.8k rpm)")
    ax2r.set_xlabel("Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.5)
    ax2r.set_ylabel("Low-Freq Wandering Power Fraction ($St < 0.05$) [%]", fontsize=9.2)
    ax2r.set_title("B. Chaotic Wake-Wandering Suppression vs. 0-RPM Ensemble Band", fontsize=9.6, fontweight="bold")
    ax2r.legend(fontsize=7.3, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel C (RPM): Drag Penalty
    ax3r = fig_r.add_subplot(gs_r[1, 0]); style(ax3r)
    if po:
        ax3r.plot(np.array(po) * rpm_per_omega / 1000.0, pcd, "o-", lw=2.1, color="#FB923C", label="Transverse $C_D$ (Fastball)")
    if ao:
        ax3r.plot(np.array(ao) * rpm_per_omega / 1000.0, acd, "s-", lw=2.1, color="#34D399", label="Longitudinal $C_D$ (Rifled/Axial)")
    ax3r.set_xlabel("Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.5)
    ax3r.set_ylabel("Drag Coefficient $C_D$", fontsize=9.5)
    ax3r.set_title("C. Drag Penalty of Transverse vs. Axial Spin", fontsize=10, fontweight="bold")
    ax3r.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D (RPM): Oblique Spin Tilt Parasitic Magnus Lift (labeled in kRPM)
    ax4r = fig_r.add_subplot(gs_r[1, 1]); style(ax4r)
    for om, col, tag in [(0.15, "#38BDF8", "o15"), (0.25, "#F472B6", "o25")]:
        t_ok, cl_ok = [], []
        k_par = f"par_{int(round(om * 100)):03d}"
        if k_par in gpu:
            t_ok.append(0.0); cl_ok.append(gpu[k_par]["Cy_mean"])
        for tdeg in (15, 30):
            ko = f"w3_gpu_obl_{tag}_t{tdeg}"
            if ko in gpu:
                t_ok.append(float(tdeg)); cl_ok.append(gpu[ko]["Cy_mean"])
        k_perp = f"perp_{int(round(om * 100)):03d}"
        if k_perp in gpu:
            t_ok.append(90.0); cl_ok.append(gpu[k_perp]["Cy_mean"])
        if t_ok:
            krpm_lbl = om * rpm_per_omega / 1000.0
            ax4r.plot(t_ok, cl_ok, "o-", lw=2.2, color=col, label=f"{krpm_lbl:.1f} kRPM ($\\Omega^*={om:.2f}$) Parasitic $C_L$")
    ax4r.set_xlabel("Spin Axis Tilt Off Flight Path $\\theta_{\\text{tilt}}$ [deg]", fontsize=9.5)
    ax4r.set_ylabel("Parasitic Magnus Lift $C_L$", fontsize=9.5)
    ax4r.set_title("D. Oblique Spin Alignment Error → Parasitic Drift", fontsize=10, fontweight="bold")
    ax4r.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    fig_r.suptitle("Wave 3 (Pillar 4A) — Spin Regularization Phase Diagram in Physical RPM (.68\" Paintball @ 290 fps | 1 kRPM ≈ Ω* = 0.0103)", fontsize=11.8, fontweight="bold", color="#F8FAFC", y=0.97)
    out_rpm = FIGURES_DIR / "w3_spin_regularization_dashboard_rpm.png"
    fig_r.savefig(out_rpm, bbox_inches="tight", facecolor=fig_r.get_facecolor())
    plt.close(fig_r)
    print(f"[W3 ANALYZE OK] {out_png}, {out_rpm} & {W3_SUMMARY_PATH}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.gpu_only or args.all:
        run_wave3_gpu()
    if args.cpu_only or args.all:
        run_wave3_cpu()
    if args.analyze or args.all or args.gpu_only or args.cpu_only:
        analyze_wave3()
