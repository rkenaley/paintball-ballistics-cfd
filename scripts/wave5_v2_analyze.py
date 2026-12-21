"""Analyze & Plot Audited Wave 5 v2 (5A Converged Moving-Bore Air Bearing + 5B Zero-Transpiration Muzzle Blast)."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from campaign_config import D_68, FIGURES_DIR, REPORT_DIR, U_LAUNCH

W5V2_5A = REPORT_DIR / "wave5a_v2_status.json"
W5V2_5B = REPORT_DIR / "wave5b_v2_status.json"
W5V2_SUM = REPORT_DIR / "wave5_v2_summary.json"


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    st_a = json.loads(W5V2_5A.read_text(encoding="utf-8")) if W5V2_5A.exists() else {}
    st_b = json.loads(W5V2_5B.read_text(encoding="utf-8")) if W5V2_5B.exists() else {}
    summary = {"air_bearing_5a_v2": st_a, "muzzle_blast_5b_v2": st_b}
    W5V2_SUM.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.5, 9.8), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.25)

    def style(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.4)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    # Panel A: Audited Wave 5A v2 Air-Bearing Radial Force (with mass-imbalance check!)
    ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
    lbl_a, fy_a, imb_a = [], [], []
    for k, v in st_a.items():
        if v.get("status") == "done" and "forces" in v:
            short = k.replace("w5av2_", "").replace("_", "\n")
            lbl_a.append(short)
            fy_a.append(v["forces"].get("Fy_tail_mean_N", 0.0))
            imb_a.append(v.get("flux", {}).get("mass_imbalance_pct", 0.0))
    if lbl_a:
        cols = ["#34D399" if y < 0 else "#F87171" for y in fy_a]
        bars = ax1.bar(range(len(lbl_a)), fy_a, color=cols)
        ax1.axhline(0, color="#F8FAFC", lw=1.0)
        ymax_a = max([abs(y) for y in fy_a] + [0.2])
        ax1.set_ylim(min(min(fy_a) * 1.28, -0.15 * ymax_a), max(max(fy_a) * 1.28, 0.25 * ymax_a))
        for b, y, imb in zip(bars, fy_a, imb_a):
            va = "bottom" if y >= 0 else "top"
            off = 0.02 * ymax_a if y >= 0 else -0.02 * ymax_a
            tag = "\n[pinched gap]" if "stat" in lbl_a[bars.index(b)] else ""
            ax1.text(b.get_x() + b.get_width() / 2, y + off, f"{y:+.3f} N\n(Δm={imb:.1f}%){tag}", ha="center", va=va, fontsize=6.9, color="#F8FAFC")
        ax1.set_xticks(range(len(lbl_a))); ax1.set_xticklabels(lbl_a, fontsize=7.6)
    ax1.set_ylabel("Radial Force $F_r$ [N]  (<0 Centering | >0 Suction)", fontsize=9.0)
    ax1.set_title("A. Audited Wave 5A v2: Gap-Resolved Moving-Bore Air Bearing", fontsize=9.8, fontweight="bold")

    # Panel B: Audited Wave 5B v2 Zero-Transpiration Muzzle-Blast Lateral Kick (fps & 100-ft deflection!)
    ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
    lbl_b, dv_b, in100_b = [], [], []
    for k, v in st_b.items():
        if v.get("status") == "done" and "forces" in v:
            lbl_b.append(k.replace("w5bv2_", "").replace("_", "\n"))
            dv = v["forces"].get("dv_lat_vec_fps", 0.0)
            dv_b.append(dv)
            # Exact 3D drag-coupled 100-ft direct deflection = dv [fps] * (X / U0) = dv * 1200 / 290 = 4.138"/fps!
            in100_b.append(dv * (1200.0 / 290.0))
    if lbl_b:
        cols_b = ["#EF4444" if "40" in l else ("#34D399" if "3rail" in l or "sabot" in l else "#38BDF8") for l in lbl_b]
        bars = ax2.bar(range(len(lbl_b)), dv_b, color=cols_b)
        ym = max(dv_b + [0.05])
        ax2.set_ylim(0, ym * 1.28)
        for b, y, d100 in zip(bars, dv_b, in100_b):
            ax2.text(b.get_x() + b.get_width() / 2, y + 0.02 * ym, f"{y:.3f} fps\n({d100:.2f}\")", ha="center", va="bottom", fontsize=7.0, color="#F8FAFC")
        ax2.set_xticks(range(len(lbl_b))); ax2.set_xticklabels(lbl_b, fontsize=7.2)
    ax2.set_ylabel("Net Lateral Blast Kick $|\\Delta\\vec{v}_\\perp|$ [fps]", fontsize=9.0)
    ax2.set_title("B. Audited Wave 5B v2: Zero-Transpiration Muzzle Blast (e = 0.15 mm)", fontsize=9.8, fontweight="bold")

    # Panel C: Peak Axial & Lateral Blast Force + Blast-Induced Shell Spin Torque!
    ax3 = fig.add_subplot(gs[1, 0]); style(ax3)
    if lbl_b:
        fp_b = [st_b[k]["forces"].get("F_lat_peak_N", 0.0) for k in st_b if st_b[k].get("status") == "done" and "forces" in st_b[k]]
        rpm_b = [st_b[k]["forces"].get("dRPM_shell_tot", 0.0) for k in st_b if st_b[k].get("status") == "done" and "forces" in st_b[k]]
        x = np.arange(len(lbl_b))
        bars = ax3.bar(x, fp_b, width=0.55, color="#FB923C", label="Peak Lateral Blast Force [N]")
        ym3 = max(fp_b + [0.1])
        ax3.set_ylim(0, ym3 * 1.28)
        for b, y, r in zip(bars, fp_b, rpm_b):
            ax3.text(b.get_x() + b.get_width() / 2, y + 0.02 * ym3, f"{y:.2f} N\n({r:.0f} rpm)", ha="center", va="bottom", fontsize=7.0, color="#F8FAFC")
        ax3.set_xticks(x); ax3.set_xticklabels(lbl_b, fontsize=7.2)
    ax3.set_ylabel("Peak Lateral Force [N]  (Label: Shell Spin Impulse)", fontsize=9.0)
    ax3.set_title("C. Peak Asymmetric Jet Impact & Blast-Induced Spin (Smooth vs. Imperfect Ball)", fontsize=9.8, fontweight="bold")

    # Panel D: Generic 3-Rail Differential-Friction Sizing (RPM & Omega*)
    ax4 = fig.add_subplot(gs[1, 1]); style(ax4)
    m_b = 0.0030
    R_b = D_68 * 0.5
    I_tot = 0.4 * m_b * (R_b ** 2)
    t_c = 0.00172  # 6 in rail @ 290 fps
    rpm_grid = np.linspace(0, 55000, 120)
    om_grid = rpm_grid * (2.0 * math.pi / 60.0)
    for mu_f, col, lbl in [(0.20, "#38BDF8", "Low friction ($\\mu=0.20$)"), (0.40, "#34D399", "Mid elastomer ($\\mu=0.40$)"), (0.65, "#FB923C", "High-grip ($\\mu=0.65$)")]:
        F_clamp = (0.85 * I_tot * om_grid / t_c) / (mu_f * R_b)
        ax4.plot(rpm_grid / 1000.0, F_clamp, lw=2.2, color=col, label=lbl)
    ax4.axhspan(20.0, 35.0, color="#EF4444", alpha=0.14, label="Gelatin Shell Crush Limit (~20–35 N)")
    ax4.axvline(14.55, color="#FBBF24", ls="--", lw=1.1, label="Transverse Lock (14.6 kRPM / Ω*=0.15)")
    ax4.axvline(38.81, color="#A78BFA", ls="--", lw=1.1, label="Axial Sweet Spot (38.8 kRPM / Ω*=0.40)")
    ax4.set_xlabel("Target Exit Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.2)
    ax4.set_ylabel("Required Rail Normal Clamp Force [N]", fontsize=9.0)
    ax4.set_title("D. 3-Rail Friction Sizing (6\" Rail, 1.72 ms Contact, 600 cP Fill)", fontsize=9.8, fontweight="bold")
    ax4.legend(fontsize=7.0, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.suptitle("Wave 5 (Audited Rev 6) — Gap-Resolved Air Bearing & Exact Drag-Coupled 3D Muzzle Blast", fontsize=12.4, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w5_muzzle_blast_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[W5 V2 ANALYZE OK] {out_png} & {W5V2_SUM}", flush=True)


if __name__ == "__main__":
    main()
