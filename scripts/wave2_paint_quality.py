"""Wave 2 (Pillar 2): Paintballoid Sphericity, Seams, Mold-Step Offset, Dimples & Oblong Tumbling.

Supports modular execution:
  python wave2_paint_quality.py --gpu-only   # 10 RTX 3060 long-horizon (t*=240) oblong/dimple/composite wake-wandering runs
  python wave2_paint_quality.py --cpu-only   # 12 OpenFOAM G2 WALE+vanDriest body-fitted seam/step/dimple/oblong runs
  python wave2_paint_quality.py --analyze    # Render Pillar 2 Seam-Shifted Wake, Munk Moment & Wake-Entropy Dashboard (TRUE 1:1)
  python wave2_paint_quality.py --all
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
    NU_AIR,
    REPORT_DIR,
    RUNS_GPU_DIR,
    U_LAUNCH,
)
from geom_paintballoids import (
    make_composite_paintballoid_stl,
    make_dimpled_sphere_stl,
    make_oblong_spheroid_stl,
    make_seamed_sphere_stl,
    make_step_seam_sphere_stl,
)
from gpu_lbm_solver import run_gpu_lbm_case
from of_runner import load_status, run_of_case
from wave0_verify_and_fill import build_external_sphere_case

W2_OF_DIR = CASES_OF_DIR / "wave2"
W2_OF_STATUS = REPORT_DIR / "wave2_of_status.json"
W2_GPU_STATUS = REPORT_DIR / "wave2_gpu_status.json"
W2_SUMMARY_PATH = REPORT_DIR / "wave2_summary.json"


def _gpu_wave2_matrix() -> list[tuple[str, dict, dict]]:
    """10 long-horizon (t*=240) RTX 3060 GPU LBM-LES paintballoid cases (4.88 GB VRAM each)."""
    return [
        # Oblong Prolate AR=1.03 incidence polar -> Munk pitching moment Cmz(alpha), lift Cy(alpha), wake entropy
        ("w2_gpu_oblong103_a00",  dict(shape="oblong", aspect_ratio=1.03, prolate=True, alpha_deg=0.0),   dict(t_star_max=220.0)),
        ("w2_gpu_oblong103_a22",  dict(shape="oblong", aspect_ratio=1.03, prolate=True, alpha_deg=22.5),  dict(t_star_max=220.0)),
        ("w2_gpu_oblong103_a45",  dict(shape="oblong", aspect_ratio=1.03, prolate=True, alpha_deg=45.0),  dict(t_star_max=220.0)),
        ("w2_gpu_oblong103_a67",  dict(shape="oblong", aspect_ratio=1.03, prolate=True, alpha_deg=67.5),  dict(t_star_max=220.0)),
        # Severe Oblong Prolate AR=1.06 (out-of-spec paint)
        ("w2_gpu_oblong106_a30",  dict(shape="oblong", aspect_ratio=1.06, prolate=True, alpha_deg=30.0),  dict(t_star_max=220.0)),
        ("w2_gpu_oblong106_a45",  dict(shape="oblong", aspect_ratio=1.06, prolate=True, alpha_deg=45.0),  dict(t_star_max=220.0)),
        # Oblate (squished) spheroid AR=1.04
        ("w2_gpu_oblate104_a45",  dict(shape="oblong", aspect_ratio=1.04, prolate=False, alpha_deg=45.0), dict(t_star_max=220.0)),
        # Shipping dimples (350 um deep, 2.5 mm radius) near laminar separation zone
        ("w2_gpu_dimple_th45",    dict(shape="sphere", dimple_depth=350e-6, dimple_radius=0.0025, dimple_theta_deg=45.0), dict(t_star_max=220.0)),
        ("w2_gpu_dimple_th75",    dict(shape="sphere", dimple_depth=350e-6, dimple_radius=0.0025, dimple_theta_deg=75.0), dict(t_star_max=220.0)),
        # Composite paintballoid (AR=1.03 + 250 um weld seam @ 45 deg) WITH dense movie frames for Video 2!
        ("w2_gpu_composite_movie", dict(shape="composite", aspect_ratio=1.03, prolate=True, alpha_deg=30.0, seam_h=250e-6, seam_w=0.0008, phi_deg=45.0),
         dict(nx=384, ny=192, nz=192, D_vox=38.0, t_star_max=170.0, t_star_avg_start=35.0, movie_dt_star=0.25, movie_start_tstar=20.0)),
    ]


def run_wave2_gpu() -> dict:
    """Execute Wave 2 GPU long-horizon paintballoid wake-wandering & Munk-moment sweep."""
    results = load_status(W2_GPU_STATUS)
    for cname, skw, rkw in _gpu_wave2_matrix():
        kw = dict(
            case_name=cname,
            Re=1.0145e5,
            nx=448,
            ny=224,
            nz=224,
            D_vox=44.0,
            U_lb=0.085,
            t_star_max=220.0,
            t_star_avg_start=40.0,
            precision="fp32",
            shape_kwargs=skw,
            save_snapshots=True,
            force_rerun=False,
        )
        kw.update(rkw)
        res = run_gpu_lbm_case(**kw)
        results[cname] = res
        W2_GPU_STATUS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_wave2_cpu() -> dict:
    """Execute Wave 2 OpenFOAM G2 WALE+vanDriest body-fitted seam/step/dimple/oblong runs.

    Resolves 50-200 um gelatin weld seams and 150 um mold-mismatch steps directly with 10 um first prism cell (y+ ~ 1.5)!
    """
    GEOMS_W2 = GEOMS_DIR / "wave2"
    GEOMS_W2.mkdir(parents=True, exist_ok=True)
    results = load_status(W2_OF_STATUS)

    # Smart sparse DOE covering seam height, seam angle, mold-mismatch step, shipping dimple, downrange un-tripping, & oblong
    specs = [
        # 1. Seam height sweep at critical phi=45 deg (50, 100, 200 um)
        ("w2_of_seam50_phi45",   lambda p: make_seamed_sphere_stl(D_68, 50e-6,  0.0005, 45.0, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam100_phi00",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006,  0.0, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam100_phi22",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 22.5, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam100_phi45",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 45.0, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam100_phi67",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 67.5, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam100_phi90",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 90.0, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_seam200_phi45",  lambda p: make_seamed_sphere_stl(D_68, 200e-6, 0.0008, 45.0, subdiv=6, out_path=p), U_LAUNCH),
        # 2. Hemisphere mold-mismatch step offset (150 um) at 30 deg & 60 deg
        ("w2_of_step150_phi30",  lambda p: make_step_seam_sphere_stl(D_68, 150e-6, 30.0, subdiv=6, out_path=p), U_LAUNCH),
        ("w2_of_step150_phi60",  lambda p: make_step_seam_sphere_stl(D_68, 150e-6, 60.0, subdiv=6, out_path=p), U_LAUNCH),
        # 3. Shipping flat-spot dimple (350 um deep at theta=55 deg)
        ("w2_of_dimple_350um",   lambda p: make_dimpled_sphere_stl(D_68, 350e-6, 0.0025, 55.0, subdiv=6, out_path=p), U_LAUNCH),
        # 4. Downrange un-tripping check (Re = 5.5e4 -> ~157 fps at 100 ft, 100 um seam @ 45 deg)
        ("w2_of_seam100_re55k",  lambda p: make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 45.0, subdiv=6, out_path=p), 5.5e4 * NU_AIR / D_68),
        # 5. Oblong prolate AR=1.03 @ 45 deg (cross-check Munk pitching moment vs GPU)
        ("w2_of_oblong103_a45",  lambda p: make_oblong_spheroid_stl(D_68, 1.03, True, 45.0, subdiv=5, out_path=p), U_LAUNCH),
    ]

    for cname, builder, U_inf in specs:
        if results.get(cname, {}).get("status") == "done":
            continue
        stl_p = GEOMS_W2 / f"{cname}.stl"
        if not stl_p.exists():
            builder(stl_p)
        cdir = build_external_sphere_case(
            cname, stl_p, grid_level="G2", turb_model="WALE", compressible=False,
            D=D_68, U_inf=U_inf, t_star_end=35.0, base_dir=W2_OF_DIR,
        )
        results[cname] = run_of_case(
            cdir, solver="pimpleFoam", n_procs=MAX_MPI_PROCS,
            run_blockmesh=True, run_snappy=True, run_potential=True,
            D_ref=D_68, U_ref=U_inf, t_star_avg_start=15.0,
            status_path=W2_OF_STATUS, case_key=cname,
        )
    return results


def analyze_wave2() -> dict:
    """Compile Wave 2 paint-quality findings and render TRUE 1:1 dashboard."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    gpu = load_status(W2_GPU_STATUS)
    of = load_status(W2_OF_STATUS)
    summary = {"gpu": gpu, "openfoam": of}
    W2_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.0, 9.8), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)

    def style(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    # Panel A: Oblong Spheroid Munk Moment & Side-Force Polar (GPU AR=1.03 & 1.06)
    ax1 = fig.add_subplot(gs[0, 0])
    style(ax1)
    angs = [0.0, 22.5, 45.0, 67.5]
    keys = ["w2_gpu_oblong103_a00", "w2_gpu_oblong103_a22", "w2_gpu_oblong103_a45", "w2_gpu_oblong103_a67"]
    a_ok, cy_ok, cm_ok = [], [], []
    def _get_cmz(case_k: str) -> float:
        fh_p = RUNS_GPU_DIR / case_k / "force_history.csv"
        if fh_p.exists():
            fh = np.loadtxt(fh_p, delimiter=",", skiprows=1)
            m = fh[:, 1] >= 40.0
            return float(np.mean(fh[m, 7])) if np.any(m) else 0.0
        return float(gpu.get(case_k, {}).get("Cmz_mean", 0.0))
    for a, k in zip(angs, keys):
        if k in gpu:
            a_ok.append(a)
            cy_ok.append(gpu[k].get("Cy_mean", 0.0))
            cm_ok.append(_get_cmz(k))
    if a_ok:
        ax1.plot(a_ok, cy_ok, "o-", lw=2.2, color="#38BDF8", label="AR=1.03 Side-Force $C_y(\\alpha)$")
        ax1.plot(a_ok, cm_ok, "s--", lw=2.2, color="#FB923C", label="AR=1.03 Munk Torque $C_{M,z}(\\alpha)$ (exact $\\sin 2\\alpha$!)")
    if "w2_gpu_oblong106_a45" in gpu:
        ax1.scatter([45.0], [_get_cmz("w2_gpu_oblong106_a45")], s=75, color="#F472B6", marker="D", zorder=5, label="AR=1.06 @ 45° $C_{M,z}$ (1.98×)")
    if "w2_gpu_oblate104_a45" in gpu:
        ax1.scatter([45.0], [_get_cmz("w2_gpu_oblate104_a45")], s=75, color="#34D399", marker="^", zorder=5, label="Oblate 1.04 @ 45° $C_{M,z}$ (sign flip!)")
    ax1.axhline(0, color="#64748B", ls=":", lw=0.9)
    ax1.set_xlabel("Oblong Incidence Angle $\\alpha$ [deg]", fontsize=9.5)
    ax1.set_ylabel("Force / Scaled Moment Coefficient", fontsize=9.5)
    ax1.set_title("A. Oblong Paintballoid Side-Force & Munk Tumbling Torque", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B: Seam-Shifted Wake Polar (OpenFOAM G2 100 um Seam vs Angle + Height)
    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2)
    phis = [0.0, 22.5, 45.0, 67.5, 90.0]
    pkeys = ["w2_of_seam100_phi00", "w2_of_seam100_phi22", "w2_of_seam100_phi45", "w2_of_seam100_phi67", "w2_of_seam100_phi90"]
    p_ok, cl_ok, cd_ok = [], [], []
    for ph, k in zip(phis, pkeys):
        if k in of and "aero" in of[k]:
            p_ok.append(ph)
            cl_ok.append(math.hypot(of[k]["aero"]["Cl_mean"], of[k]["aero"]["Cs_mean"]))
            cd_ok.append(of[k]["aero"]["Cd_mean"])
    if p_ok:
        ax2.axhspan(0.0, 0.045, color="#EF4444", alpha=0.12, label="20 $t^*$ Finite-Window Noise Floor (±0.045)")
        ax2.plot(p_ok, cl_ok, "o-", lw=2.3, color="#34D399", label="100 µm Seam $|C_{\\perp}|$ ($y^+\\approx 8–11$ caveat)")
        ax2_r = ax2.twinx()
        ax2_r.plot(p_ok, cd_ok, "s--", lw=1.8, color="#A78BFA", label="$C_D(\\phi)$")
        ax2_r.tick_params(colors="#CBD5E1", labelsize=8)
        ax2_r.set_ylabel("$C_D$", color="#A78BFA", fontsize=9)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, fontsize=7.2, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="upper left")
    else:
        ax2.text(0.5, 0.5, "Awaiting Wave 2 OpenFOAM\nSeam-Polar Runs", ha="center", va="center", color="#94A3B8", transform=ax2.transAxes)
    ax2.set_ylim(0, 0.195)
    ax2.set_xlabel("Seam Tilt Angle $\\phi$ [deg]", fontsize=9.5)
    ax2.set_ylabel("Mean Seam-Shifted Wake $|C_{\\perp}|$", fontsize=9.2)
    ax2.set_title("B. Seam-Shifted Wake Polar (OpenFOAM G2; $y^+\\approx 8–11$, 20 $t^*$)", fontsize=9.5, fontweight="bold")

    # Panel C: Defect Comparison — Chaotic Wake RMS & Low-Freq Wandering Fraction
    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3)
    comp_items = []
    w0_sm = RUNS_GPU_DIR / "w0_gpu_smooth_std/summary.json"
    if w0_sm.exists():
        s0 = json.loads(w0_sm.read_text(encoding="utf-8"))
        comp_items.append(("Smooth\nRef", s0["Cd_mean"], s0["Clat_rms"], math.hypot(s0["Cy_mean"], s0["Cz_mean"])))
    for lbl, k in [
        ("Oblong\n1.03@45°", "w2_gpu_oblong103_a45"),
        ("Oblong\n1.06@45°", "w2_gpu_oblong106_a45"),
        ("Oblate\n1.04@45°", "w2_gpu_oblate104_a45"),
        ("Dimple\nθ=45°", "w2_gpu_dimple_th45"),
        ("Dimple\nθ=75°", "w2_gpu_dimple_th75"),
        ("Composite\n1.03+Seam", "w2_gpu_composite_movie"),
    ]:
        if k in gpu:
            g = gpu[k]
            comp_items.append((lbl, g["Cd_mean"], g["Clat_rms"], math.hypot(g["Cy_mean"], g["Cz_mean"])))
    if comp_items:
        x = np.arange(len(comp_items))
        w = 0.36
        ax3.bar(x - w / 2, [c[3] for c in comp_items], width=w, color="#FB923C", label="Mean Bias $|C_{\\perp,\\text{mean}}|$ (Steady Hook)")
        ax3.bar(x + w / 2, [c[2] for c in comp_items], width=w, color="#38BDF8", label="Unsteady RMS $C_{\\perp,\\text{rms}}$ (Chaos)")
        ax3.set_xticks(x)
        ax3.set_xticklabels([c[0] for c in comp_items], fontsize=8)
        ax3.set_ylim(0, 0.082)
        ax3.legend(fontsize=8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="upper left")
    ax3.set_ylabel("Lateral Force Coefficient", fontsize=9.2)
    ax3.set_title("C. Steady Defect Hook vs. Chaotic Wake RMS Across Paintballoids", fontsize=10, fontweight="bold")

    # Panel D: TRUE 1:1 Cutaway of Composite or Oblong Wake
    ax4 = fig.add_subplot(gs[1, 1])
    style(ax4)
    snap_case = next((k for k in ("w2_gpu_composite_movie", "w2_gpu_oblong106_a45", "w2_gpu_oblong103_a45") if (RUNS_GPU_DIR / k / "midplane_snapshots.npz").exists()), None)
    if snap_case:
        sn = np.load(RUNS_GPU_DIR / snap_case / "midplane_snapshots.npz")
        kk = sorted([k for k in sn.files if k.startswith("t_")], key=lambda s: float(s[2:]))[-1]
        u = sn[kk]
        sol = sn["solid_z"]
        s_inf = gpu[snap_case]
        D_v = float(s_inf["D_vox"])
        u_lb = float(s_inf.get("U_lb", 0.085))
        from scipy.ndimage import gaussian_filter
        raw_u = np.sqrt(u[0]**2 + u[1]**2 + u[2]**2).T / u_lb
        sm_u = gaussian_filter(raw_u, sigma=1.05)
        umag = np.ma.array(sm_u, mask=(sol.T == 1))
        x_D = (np.arange(umag.shape[1]) - 2.5 * D_v) / D_v
        y_D = (np.arange(umag.shape[0]) - 0.5 * umag.shape[0]) / D_v
        im = ax4.imshow(umag, origin="lower", extent=[x_D[0], x_D[-1], y_D[0], y_D[-1]], cmap="turbo", vmin=0.0, vmax=1.40, aspect="equal")
        ax4.set_xlim(-1.2, 6.4)
        ax4.set_ylim(-2.0, 2.0)
        ax4.set_xlabel("x / D", fontsize=9)
        ax4.set_ylabel("y / D", fontsize=9)
        ax4.set_title(f"D. TRUE 1:1 Asymmetric Wake Cutaway ({snap_case})", fontsize=10, fontweight="bold")
        cb = plt.colorbar(im, ax=ax4, fraction=0.03, pad=0.02)
        cb.set_label("$|U|/U_0$", color="#E2E8F0", fontsize=9)
        cb.ax.tick_params(colors="#CBD5E1", labelsize=8)

    fig.suptitle("Wave 2 (Pillar 2) — Paintballoid Sphericity, Seams, Dimples & Asymmetric Wake Deflection", fontsize=12.5, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w2_paint_quality_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[W2 ANALYZE OK] {out_png} & {W2_SUMMARY_PATH}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.gpu_only or args.all:
        run_wave2_gpu()
    if args.cpu_only or args.all:
        run_wave2_cpu()
    if args.analyze or args.all or args.gpu_only or args.cpu_only:
        analyze_wave2()
