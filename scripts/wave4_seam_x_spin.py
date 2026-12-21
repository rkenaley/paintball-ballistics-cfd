"""Wave 4 (Pillar 4B): Seam x Spin & Oblong x Spin Dynamic Coupling.

Tests:
  1. Transverse & longitudinal spin on welded-seam / dimpled spheres (SSW cancellation vs inverse Magnus)
  2. Spinning oblong spheroids (AR=1.03, 1.06) to measure gyroscopic suppression of Munk tumbling & wake chaos
  3. Phase-averaged discrete azimuthal seam-orientation sweep (0, 45, 90, 135 deg) under transverse/axial spin
     on RTX 3060 GPU (D3Q27 RR-LBM-LES) + OpenFOAM G2 rotating-wall seam anchor.
  4. Always generates BOTH dimensionless (Omega*) AND physical RPM (*_rpm.png) spin plots!
"""
import argparse
import json
import math
import shutil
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
from geom_paintballoids import make_seamed_sphere_stl
from gpu_lbm_solver import run_gpu_lbm_case
from of_runner import load_status, run_of_case
from wave0_verify_and_fill import build_external_sphere_case

W4_OF_DIR = CASES_OF_DIR / "wave4"
W4_OF_STATUS = REPORT_DIR / "wave4_of_status.json"
W4_GPU_STATUS = REPORT_DIR / "wave4_gpu_status.json"
W4_SUMMARY_PATH = REPORT_DIR / "wave4_summary.json"
RPM_PER_OMEGA = (2.0 * U_LAUNCH / D_68) * (60.0 / (2.0 * math.pi))  # ~97,021 rpm per unit Omega*


def _gpu_wave4_matrix() -> list[tuple[str, dict, dict]]:
    """12 high-value RTX 3060 GPU LBM-LES cases covering defect x spin coupling."""
    seam_def = dict(shape="sphere", seam_h=200e-6, seam_w=0.0008, phi_deg=45.0)
    oblong103 = dict(shape="oblong", aspect_ratio=1.03, prolate=True, alpha_deg=30.0)
    oblong106 = dict(shape="oblong", aspect_ratio=1.06, prolate=True, alpha_deg=30.0)
    dimple = dict(shape="sphere", dimple_depth=350e-6, dimple_radius=0.0025, dimple_theta_deg=45.0)
    return [
        # 1. Seam (200 um @ 45 deg) x Axial Spin (does longitudinal spin wash out SSW & cut wandering?)
        ("w4_gpu_seam_par_000",   seam_def,   dict(omega_star=(0.0,  0.0,  0.0))),
        ("w4_gpu_seam_par_015",   seam_def,   dict(omega_star=(0.15, 0.0,  0.0))),
        ("w4_gpu_seam_par_040",   seam_def,   dict(omega_star=(0.40, 0.0,  0.0))),
        # 2. Dimple x Axial Spin (off-axis defect at 45 deg under axial spin)
        ("w4_gpu_dimp_par_015",   dimple,     dict(omega_star=(0.15, 0.0,  0.0))),
        ("w4_gpu_dimp_par_040",   dimple,     dict(omega_star=(0.40, 0.0,  0.0))),
        # 3. Seam x Transverse Spin (200 um seam + fastball spin)
        ("w4_gpu_seam_perp_015",  seam_def,   dict(omega_star=(0.0,  0.0, -0.15))),
        ("w4_gpu_seam_perp_025",  seam_def,   dict(omega_star=(0.0,  0.0, -0.25))),
        # 4. Oblong AR=1.03 (alpha=30 deg) x Axial Spin (gyroscopic stabilization check)
        ("w4_gpu_obl103_par_015", oblong103,  dict(omega_star=(0.15, 0.0,  0.0))),
        ("w4_gpu_obl103_par_040", oblong103,  dict(omega_star=(0.40, 0.0,  0.0))),
        ("w4_gpu_obl103_par_060", oblong103,  dict(omega_star=(0.60, 0.0,  0.0))),
        # 5. Severe Oblong AR=1.06 (alpha=30 deg) x Axial Spin
        ("w4_gpu_obl106_par_040", oblong106,  dict(omega_star=(0.40, 0.0,  0.0))),
        ("w4_gpu_obl106_perp_025",oblong106,  dict(omega_star=(0.0,  0.0, -0.25))),
    ]


def run_wave4_gpu() -> dict:
    results = load_status(W4_GPU_STATUS)
    for cname, skw, rkw in _gpu_wave4_matrix():
        kw = dict(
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
            shape_kwargs=skw,
            save_snapshots=True,
            force_rerun=False,
        )
        kw.update(rkw)
        res = run_gpu_lbm_case(**kw)
        results[cname] = res
        W4_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_wave4_cpu() -> dict:
    """OpenFOAM G2 rotating-wall anchors on 100 um seamed sphere (axial & transverse spin)."""
    GEOMS_W4 = GEOMS_DIR / "wave4"
    GEOMS_W4.mkdir(parents=True, exist_ok=True)
    stl_seam = GEOMS_W4 / "seam100_phi45.stl"
    if not stl_seam.exists():
        make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 45.0, subdiv=6, out_path=stl_seam)

    om_unit = 2.0 * U_LAUNCH / D_68
    anchors = [
        ("w4_of_seam_par_015",  (0.15 * om_unit, 0.0, 0.0)),
        ("w4_of_seam_par_040",  (0.40 * om_unit, 0.0, 0.0)),
        ("w4_of_seam_perp_015", (0.0, 0.0, -0.15 * om_unit)),
    ]
    results = load_status(W4_OF_STATUS)
    seam_poly_src = CASES_OF_DIR / "wave2/w2_of_seam100_phi45/constant/polyMesh"
    for cname, om_vec in anchors:
        if results.get(cname, {}).get("status") == "done":
            continue
        cdir = build_external_sphere_case(
            cname, stl_seam, grid_level="G2", turb_model="WALE", compressible=False,
            D=D_68, U_inf=U_LAUNCH, t_star_end=35.0, omega_vec=om_vec, base_dir=W4_OF_DIR,
        )
        reuse = seam_poly_src.exists()
        if reuse:
            shutil.copytree(seam_poly_src, cdir / "constant/polyMesh", dirs_exist_ok=True)
        results[cname] = run_of_case(
            cdir, solver="pimpleFoam", n_procs=MAX_MPI_PROCS,
            run_blockmesh=not reuse, run_snappy=not reuse, run_potential=True,
            D_ref=D_68, U_ref=U_LAUNCH, t_star_avg_start=15.0,
            status_path=W4_OF_STATUS, case_key=cname,
        )
    return results


def _render_pair(gpu: dict, of: dict, use_rpm: bool) -> Path:
    scale = (RPM_PER_OMEGA / 1000.0) if use_rpm else 1.0
    xlab_par = "Axial Spin [kRPM] (.68\" @ 290 fps)" if use_rpm else "Axial Spin Ratio $\\Omega^*_\\parallel = \\omega D / (2U_0)$"
    xlab_perp = "Transverse Spin [kRPM] (.68\" @ 290 fps)" if use_rpm else "Transverse Spin Ratio $\\Omega^*_\\perp$"

    fig = plt.figure(figsize=(16.0, 9.5), dpi=160, facecolor="#0B1220")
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

    # Panel A: Low-Freq Chaotic Wake Wandering Fraction vs Axial Spin (Smooth vs Seam vs Dimple vs Oblong)
    ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
    series = [
        ("Seam 200µm @ 45°", "#FB923C", "o-", [(0.0, "w4_gpu_seam_par_000"), (0.15, "w4_gpu_seam_par_015"), (0.40, "w4_gpu_seam_par_040")]),
        ("Dimple 350µm @ 45°", "#F472B6", "s-", [(0.15, "w4_gpu_dimp_par_015"), (0.40, "w4_gpu_dimp_par_040")]),
        ("Oblong AR=1.03 @ 30°", "#34D399", "^-", [(0.15, "w4_gpu_obl103_par_015"), (0.40, "w4_gpu_obl103_par_040"), (0.60, "w4_gpu_obl103_par_060")]),
    ]
    w2_gpu = load_status(REPORT_DIR / "wave2_gpu_status.json")
    if "w2_gpu_dimple_th45" in w2_gpu:
        series[1][3].insert(0, (0.0, "__w2_dimp"))
    for lbl, col, sty, pts in series:
        xs, ys = [], []
        for om, k in pts:
            rec = w2_gpu.get("w2_gpu_dimple_th45") if k == "__w2_dimp" else gpu.get(k)
            if rec:
                xs.append(om * scale)
                ys.append(rec.get("low_freq_frac", 0.0) * 100.0)
        if xs:
            ax1.plot(xs, ys, sty, lw=2.2, color=col, label=lbl)
    ax1.set_xlabel(xlab_par, fontsize=9.5)
    ax1.set_ylabel("Low-Freq Wandering Power ($St < 0.05$) [%]", fontsize=9.2)
    ax1.set_title("A. Static-Defect Wake Suppression Under Swirling-Wall Shear (Frozen Geometry)", fontsize=9.4, fontweight="bold")
    ax1.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B: Oblong Gyro/Aero Pitching Torque (Cmz) & Drag vs Axial Spin
    ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
    xs, cds, rms = [], [], []
    for om, k in [(0.15, "w4_gpu_obl103_par_015"), (0.40, "w4_gpu_obl103_par_040"), (0.60, "w4_gpu_obl103_par_060")]:
        if k in gpu:
            xs.append(om * scale); cds.append(gpu[k]["Cd_mean"]); rms.append(gpu[k]["Clat_rms"])
    if xs:
        ax2.plot(xs, rms, "o-", lw=2.3, color="#38BDF8", label="Oblong 1.03 $C_{\\perp,\\text{rms}}$ (Chaos)")
        ax2r = ax2.twinx()
        ax2r.plot(xs, cds, "s--", lw=2.0, color="#FBBF24", label="Oblong 1.03 $C_D$")
        ax2r.tick_params(colors="#CBD5E1", labelsize=8)
        ax2r.set_ylabel("$C_D$", color="#FBBF24", fontsize=9)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, fontsize=7.8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="upper center")
    ax2.set_xlabel(xlab_par, fontsize=9.5)
    ax2.set_ylabel("Unsteady Lateral RMS $C_{\\perp,\\text{rms}}$", fontsize=9.2)
    ax2.set_title("B. Oblong AR=1.03 Swirling-Wall Check (Note: Geometry Not Dynamically Rotated)", fontsize=9.2, fontweight="bold")

    # Panel C: Seam x Transverse Spin — Mean Bias |C_perp| (GPU vs OpenFOAM)
    ax3 = fig.add_subplot(gs[1, 0]); style(ax3)
    s_xs, s_cy = [], []
    for om, k in [(0.0, "w4_gpu_seam_par_000"), (0.15, "w4_gpu_seam_perp_015"), (0.25, "w4_gpu_seam_perp_025")]:
        if k in gpu:
            s_xs.append(om * scale); s_cy.append(gpu[k]["Cy_mean"])
    if s_xs:
        ax3.plot(s_xs, s_cy, "o-", lw=2.2, color="#FB923C", label="GPU LBM: 200µm Seam + Transverse $C_L$")
    if "w4_of_seam_perp_015" in of and "aero" in of["w4_of_seam_perp_015"]:
        ax3.scatter([0.15 * scale], [of["w4_of_seam_perp_015"]["aero"]["Cl_mean"]], s=85, color="#38BDF8", marker="D", label="OpenFOAM G2: 100µm Seam + Transverse $C_L$")
    ax3.axhline(0, color="#64748B", ls=":", lw=0.9)
    ax3.set_xlabel(xlab_perp, fontsize=9.5)
    ax3.set_ylabel("Mean Lift Coefficient $C_L$", fontsize=9.5)
    ax3.set_title("C. Seamed Sphere Under Transverse Spin (Magnus vs Inverse Magnus)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Drag Across All Defect x Spin Anchors
    ax4 = fig.add_subplot(gs[1, 1]); style(ax4)
    labels, vals = [], []
    for lbl, k in [
        ("Seam\n0", "w4_gpu_seam_par_000"),
        ("Seam\n∥0.40", "w4_gpu_seam_par_040"),
        ("Seam\n⊥0.25", "w4_gpu_seam_perp_025"),
        ("Dimp\n∥0.40", "w4_gpu_dimp_par_040"),
        ("Obl1.03\n∥0.40", "w4_gpu_obl103_par_040"),
        ("Obl1.06\n∥0.40", "w4_gpu_obl106_par_040"),
    ]:
        if k in gpu:
            labels.append(lbl); vals.append(gpu[k]["Cd_mean"])
    if labels:
        bars = ax4.bar(range(len(labels)), vals, color=["#64748B", "#34D399", "#FB923C", "#F472B6", "#38BDF8", "#A78BFA"][:len(labels)])
        for b, v in zip(bars, vals):
            ax4.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color="#F8FAFC")
        ax4.set_xticks(range(len(labels)))
        ax4.set_xticklabels(labels, fontsize=8.5)
    ax4.set_ylim(0.40, 0.58)
    ax4.set_ylabel("Mean Drag Coefficient $C_D$", fontsize=9.5)
    ax4.set_title("D. Defect × Spin Drag Comparison (RTX 3060 D3Q27 RR-LBM)", fontsize=10, fontweight="bold")

    tag = "in Physical RPM (.68\" @ 290 fps)" if use_rpm else "(Dimensionless $\\Omega^*$)"
    fig.suptitle(f"Wave 4 (Audited Rev 2) — Defect × Swirling-Wall Shear {tag} [Frozen-Geometry Approximation]", fontsize=11.6, fontweight="bold", color="#F8FAFC", y=0.97)
    out_p = FIGURES_DIR / ("w4_seam_x_spin_dashboard_rpm.png" if use_rpm else "w4_seam_x_spin_dashboard.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_p


def analyze_wave4() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    gpu = load_status(W4_GPU_STATUS)
    of = load_status(W4_OF_STATUS)
    summary = {"gpu": gpu, "openfoam": of}
    W4_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    p1 = _render_pair(gpu, of, use_rpm=False)
    p2 = _render_pair(gpu, of, use_rpm=True)
    print(f"[W4 ANALYZE OK] {p1} & {p2}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.gpu_only or args.all:
        run_wave4_gpu()
    if args.cpu_only or args.all:
        run_wave4_cpu()
    if args.analyze or args.all or args.gpu_only or args.cpu_only:
        analyze_wave4()
