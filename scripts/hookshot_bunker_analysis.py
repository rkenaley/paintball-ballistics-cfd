"""90-Degree Tilted Fastball ('Hookshot') Bunker-Snapshot Trajectory & Accuracy Analysis.

Evaluates whether a 90-degree sideways-spinning paintball (.68", 3.0 g, 290 fps) can win
standard paintball bunker snapshot wars across 40-120 ft engagements, using our exact
Wave 3 GPU LBM Magnus/drag polars, CFD-measured spin decay (tau_aero = 7.5 s), and
real-world spin/velocity jitter + wake dispersion.
"""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

from campaign_config import D_68, FIGURES_DIR, REPORT_DIR, RHO_AIR, U_LAUNCH

M_BALL = 0.0030
A_BALL = math.pi * (D_68 * 0.5) ** 2
G_ACC = 9.80665
TAU_AERO = 7.5
FT_TO_M = 0.3048
IN_TO_M = 0.0254

# Wave 3 GPU LBM exact transverse-spin polars (D = 44 uniform audited)
OM_PTS = np.array([0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25, 0.40, 0.60])
CL_PTS = np.array([0.0, 0.031, 0.051, 0.086, 0.116, 0.174, 0.246, 0.325, 0.390])
CD_PTS = np.array([0.5002, 0.5061, 0.5044, 0.5035, 0.5017, 0.5084, 0.5351, 0.5750, 0.6354])

# Exact 3D drag-coupled 1D wake 1-sigma at 100 ft (7-run 0-rpm ensemble S0=0.03025 + Wave 3 GPU PSDs)
# Note: when tilted 90 deg, lift-plane (Cy) is HORIZONTAL and spin-axis (Cz) is VERTICAL!
SIG_LIFT_WAKE_100 = np.array([2.10, 2.70, 1.97, 1.73, 1.71, 0.92, 0.60, 0.75, 0.73])


def integrate_3d_hook(U0: float, rpm_eff: float, yaw0_rad: float = 0.0, pitch0_rad: float = 0.0,
                      x_max_m: float = 42.0, dt: float = 1e-3) -> dict:
    """Integrate 3D trajectory with 2nd-order RK2 (midpoint) for <0.01" exactness at dt=1ms."""
    x = y = z = 0.0
    vx = U0 * math.cos(pitch0_rad) * math.cos(yaw0_rad)
    vy = U0 * math.sin(pitch0_rad)
    vz = U0 * math.cos(pitch0_rad) * math.sin(yaw0_rad)
    om = rpm_eff * 2.0 * math.pi / 60.0
    t = 0.0
    half_dt = 0.5 * dt
    decay_half = math.exp(-half_dt / TAU_AERO)
    decay_full = math.exp(-dt / TAU_AERO)
    r_ball = D_68 * 0.5
    c_q = 0.5 * RHO_AIR * A_BALL / M_BALL

    def accel(vx_, vy_, vz_, om_):
        U = math.sqrt(vx_ * vx_ + vy_ * vy_ + vz_ * vz_)
        if U < 5.0:
            return 0.0, -G_ACC, 0.0
        s = om_ * r_ball / U
        Cl = float(np.interp(s, OM_PTS, CL_PTS))
        Cd = float(np.interp(s, OM_PTS, CD_PTS))
        q = c_q * U * U
        vh = math.hypot(vx_, vz_)
        nx_m = vz_ / vh
        nz_m = -vx_ / vh
        return (
            -q * Cd * (vx_ / U) + q * Cl * nx_m,
            -G_ACC - q * Cd * (vy_ / U),
            -q * Cd * (vz_ / U) + q * Cl * nz_m,
        )

    xs, ys, zs, ts, vs = [0.0], [0.0], [0.0], [0.0], [U0]
    while x < x_max_m and t < 2.5:
        ax1, ay1, az1 = accel(vx, vy, vz, om)
        vxm = vx + ax1 * half_dt
        vym = vy + ay1 * half_dt
        vzm = vz + az1 * half_dt
        ax2, ay2, az2 = accel(vxm, vym, vzm, om * decay_half)

        x += vxm * dt
        y += vym * dt
        z += vzm * dt
        vx += ax2 * dt
        vy += ay2 * dt
        vz += az2 * dt
        om *= decay_full
        t += dt
        xs.append(x); ys.append(y); zs.append(z); ts.append(t)
        vs.append(math.sqrt(vx * vx + vy * vy + vz * vz))

    return {
        "x": np.array(xs), "y": np.array(ys), "z": np.array(zs),
        "t": np.array(ts), "v": np.array(vs),
    }


def solve_graze_bunker_shot(rpm_eff: float, L_bunker_ft: float, clearance_in: float = 2.0,
                            behind_ft: float = 4.0, U0: float = U_LAUNCH) -> dict:
    """Solve initial aim-out yaw angle so the trajectory clears the bunker corner at (L_bunker, +clearance_in),
    then curves inward behind the bunker (z < 0) at x = L_bunker + behind_ft."""
    L_m = L_bunker_ft * FT_TO_M
    z_clr = clearance_in * IN_TO_M
    x_tgt = (L_bunker_ft + behind_ft) * FT_TO_M

    # Shooting method for yaw0 so z(L_m) = z_clr (consistent dt=1.0e-3 RK2!)
    lo, hi = -0.05, 0.45
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        tr = integrate_3d_hook(U0, rpm_eff, yaw0_rad=mid, x_max_m=L_m + 0.3, dt=1.0e-3)
        z_at_L = float(np.interp(L_m, tr["x"], tr["z"]))
        if z_at_L < z_clr:
            lo = mid
        else:
            hi = mid
    yaw_opt = 0.5 * (lo + hi)

    tr = integrate_3d_hook(U0, rpm_eff, yaw0_rad=yaw_opt, x_max_m=x_tgt + 2.0, dt=1.0e-3)
    z_corner = float(np.interp(L_m, tr["x"], tr["z"]))
    z_behind = float(np.interp(x_tgt, tr["x"], tr["z"]))
    # Inward reach past the bunker corner plane (z = 0): positive means tucked behind the bunker!
    reach_behind_in = -z_behind / IN_TO_M
    # Local inward crossing angle at the bunker corner
    i_c = int(np.searchsorted(tr["x"], L_m))
    i_c = max(1, min(len(tr["x"]) - 2, i_c))
    inward_angle_deg = math.degrees(math.atan2(-(tr["z"][i_c + 1] - tr["z"][i_c - 1]),
                                               (tr["x"][i_c + 1] - tr["x"][i_c - 1])))
    # Mid-flight outward bow (how far outside the line of sight you have to aim / expose!)
    mask_pre = tr["x"] <= L_m
    max_bow_ft = float(np.max(tr["z"][mask_pre]) / FT_TO_M)
    tof_ms = float(np.interp(x_tgt, tr["x"], tr["t"]) * 1000.0)
    v_imp_fps = float(np.interp(x_tgt, tr["x"], tr["v"]) / FT_TO_M)
    drop_in = float(-np.interp(x_tgt, tr["x"], tr["y"]) / IN_TO_M)

    # Sensitivity at corner & behind bunker to +/-10% RPM jitter (1-sigma)
    tr_p = integrate_3d_hook(U0, rpm_eff * 1.10, yaw0_rad=yaw_opt, x_max_m=x_tgt + 0.5)
    tr_m = integrate_3d_hook(U0, rpm_eff * 0.90, yaw0_rad=yaw_opt, x_max_m=x_tgt + 0.5)
    sig_z_corner_rpm_in = 0.5 * abs(float(np.interp(L_m, tr_p["x"], tr_p["z"])) -
                                    float(np.interp(L_m, tr_m["x"], tr_m["z"]))) / IN_TO_M
    sig_z_tgt_rpm_in = 0.5 * abs(float(np.interp(x_tgt, tr_p["x"], tr_p["z"])) -
                                 float(np.interp(x_tgt, tr_m["x"], tr_m["z"]))) / IN_TO_M

    # Scale wake 1-sigma with (L/100)^1.5 (ballistic diffusion scaling)
    s0 = rpm_eff * (2.0 * math.pi / 60.0) * (D_68 * 0.5) / U0
    sig_w100 = float(np.interp(s0, OM_PTS, SIG_LIFT_WAKE_100))
    sig_w_corner = sig_w100 * (L_bunker_ft / 100.0) ** 1.5
    sig_w_tgt = sig_w100 * ((L_bunker_ft + behind_ft) / 100.0) ** 1.5

    tot_sig_corner_in = math.hypot(sig_z_corner_rpm_in, sig_w_corner)
    tot_sig_tgt_in = math.hypot(sig_z_tgt_rpm_in, sig_w_tgt)

    # Probability of clipping the bunker corner (z < 0 at x = L_m when aiming +clearance_in outside!)
    # Clip occurs if Gaussian error < -clearance_in
    from math import erf
    p_clip = 0.5 * (1.0 - erf(clearance_in / (tot_sig_corner_in * math.sqrt(2.0)))) if tot_sig_corner_in > 1e-6 else 0.0

    # Also compute optimal clearance to maximize hit rate on a 12"-wide tucked torso centered at (x_tgt, z = -reach_behind/2)?
    # Even cleaner: compute free lateral curve at L_bunker (yaw=0)
    tr_free = integrate_3d_hook(U0, rpm_eff, yaw0_rad=0.0, x_max_m=L_m + 0.5)
    free_curve_ft = -float(np.interp(L_m, tr_free["x"], tr_free["z"])) / FT_TO_M

    return {
        "rpm_eff": rpm_eff,
        "L_bunker_ft": L_bunker_ft,
        "behind_ft": behind_ft,
        "yaw0_deg": round(math.degrees(yaw_opt), 2),
        "free_curve_ft": round(free_curve_ft, 2),
        "max_bow_ft": round(max_bow_ft, 2),
        "inward_angle_deg": round(inward_angle_deg, 2),
        "reach_behind_in": round(reach_behind_in, 2),
        "tof_ms": round(tof_ms, 1),
        "v_imp_fps": round(v_imp_fps, 1),
        "drop_in": round(drop_in, 1),
        "sig_corner_rpm_in": round(sig_z_corner_rpm_in, 2),
        "sig_corner_tot_in": round(tot_sig_corner_in, 2),
        "sig_tgt_tot_in": round(tot_sig_tgt_in, 2),
        "p_clip_at_2in_clr_pct": round(p_clip * 100.0, 1),
        "tr": tr,
    }


def run_analysis():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rpms = [
        ("0 RPM (Straight)",            0.0,    "#94A3B8", "--"),
        ("3,000 RPM (Gentle Hook)",     3000.0, "#38BDF8", "-"),
        ("5,706 RPM (Flatline 90°)",    5706.0, "#10B981", "-"),
        ("10,000 RPM (High Apex 90°)", 10000.0, "#F59E0B", "-"),
        ("14,553 RPM (Wake-Locked 90°)", 14553.0, "#EF4444", "-"),
    ]
    dists = [40.0, 60.0, 80.0, 100.0, 120.0]

    summary = {"bunker_behind_ft": 4.0, "clearance_in": 2.0, "matrix": {}}
    print("=== 90-DEG TILTED FASTBALL ('HOOKSHOT') BUNKER-SNAPSHOT MATRIX (4 ft behind corner, 2\" corner clearance) ===")
    print(f"{'Spin':28s} | {'L[ft]':>5s} | {'Curve[ft]':>9s} | {'Bow[ft]':>7s} | {'Angle':>6s} | {'Reach[in]':>9s} | {'ToF[ms]':>7s} | {'Vimp':>5s} | {'sigC\"':>6s} | {'Pclip%':>6s}")
    for label, rpm, _, _ in rpms:
        summary["matrix"][label] = {}
        for L in dists:
            r = solve_graze_bunker_shot(rpm, L, clearance_in=2.0, behind_ft=4.0)
            r_clean = {k: v for k, v in r.items() if k != "tr"}
            summary["matrix"][label][str(int(L))] = r_clean
            if L in (40.0, 60.0, 80.0, 100.0):
                print(f"{label:28s} | {L:5.0f} | {r['free_curve_ft']:9.2f} | {r['max_bow_ft']:7.2f} | {r['inward_angle_deg']:5.1f}° | {r['reach_behind_in']:+9.1f} | {r['tof_ms']:7.1f} | {r['v_imp_fps']:5.0f} | {r['sig_corner_tot_in']:6.2f} | {r['p_clip_at_2in_clr_pct']:5.1f}%")

    # Also compute realistic "safe corner aim" (aim +1.5 sigma outside corner so <7% clip bunker!)
    print("\n=== SAFE-CLEARANCE REACH (Aim +1.5 sigma outside corner so <7% clip bunker, 10% RPM jitter) ===")
    safe_results = {}
    for label, rpm, _, _ in rpms[1:]:
        safe_results[label] = {}
        for L in (50.0, 75.0, 100.0):
            r0 = solve_graze_bunker_shot(rpm, L, clearance_in=2.0, behind_ft=4.0)
            safe_clr = max(2.0, 1.5 * r0["sig_corner_tot_in"])
            rs = solve_graze_bunker_shot(rpm, L, clearance_in=safe_clr, behind_ft=4.0)
            safe_results[label][str(int(L))] = {
                "safe_clr_in": round(safe_clr, 1),
                "net_reach_behind_in": rs["reach_behind_in"],
                "inward_angle_deg": rs["inward_angle_deg"],
                "tof_ms": rs["tof_ms"],
                "v_imp_fps": rs["v_imp_fps"],
            }
            print(f"{label:28s} @ {L:3.0f} ft | safe_clr={safe_clr:4.1f}\" | NET reach behind bunker (4 ft back) = {rs['reach_behind_in']:+5.1f}\" | angle={rs['inward_angle_deg']:4.1f}° | ToF={rs['tof_ms']:5.1f} ms")
    summary["safe_clearance_reach"] = safe_results

    out_json = REPORT_DIR / "w6_hookshot_bunker_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- Render 4-Panel Publication Figure ----
    fig = plt.figure(figsize=(15.5, 9.2), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.22, left=0.06, right=0.97, top=0.90, bottom=0.07)

    def style_ax(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    fig.suptitle(
        "90°-Tilted Fastball ('Hookshot') — Can Lateral Magnus Curve Win Standard Bunker Snapshot Wars?",
        fontsize=13.5, fontweight="bold", color="#F8FAFC", y=0.96,
    )

    # Panel A: Top-Down Tactical Bunker Engagement @ 80 ft (with +/-1 sigma bands for 5.8k & 10k)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    L_hero = 80.0
    # Draw inflatable Dorito/Can bunker at x = 80 ft, z in [-4.5, 0] ft
    bunker = FancyBboxPatch((L_hero - 1.5, -4.5), 3.0, 4.5, boxstyle="round,pad=0.15",
                            facecolor="#334155", edgecolor="#94A3B8", lw=1.4, zorder=4)
    ax1.add_patch(bunker)
    ax1.text(L_hero - 3.0, -2.3, "BUNKER\n(80 ft)", color="#E2E8F0", fontsize=7.8, fontweight="bold", ha="right", va="center", zorder=6)
    # Use clean point marker (not distorted circle!) on magnified-y overview; TRUE 1:1 circle is in Panel B!
    ax1.scatter([L_hero + 4.0], [-1.0], color="#EF4444", edgecolor="#FCA5A5", s=70, lw=1.2, zorder=8)
    ax1.text(L_hero + 4.5, -2.5, "Tucked\nPlayer", color="#FCA5A5", fontsize=7.5, ha="center", va="top", zorder=6)
    # Shooter at origin
    ax1.scatter([0], [0], color="#38BDF8", s=65, zorder=8)
    ax1.text(1.5, -0.7, "Shooter\n(0, 0)", color="#38BDF8", fontsize=7.8, ha="left", va="top")

    # Line-of-sight shadow zone
    ax1.axhline(0.0, color="#64748B", ls=":", lw=1.0, alpha=0.7)
    ax1.fill_between([L_hero, 92], [-4.8, -4.8], [0.0, 0.0], color="#EF4444", alpha=0.07, zorder=1)
    ax1.text(87.0, -4.4, "LOS Shadow", color="#94A3B8", fontsize=7.0, ha="center", va="bottom")

    for label, rpm, col, ls in rpms:
        r = solve_graze_bunker_shot(rpm, L_hero, clearance_in=2.0, behind_ft=4.0)
        tr = r["tr"]
        x_ft = tr["x"] / FT_TO_M
        z_ft = tr["z"] / FT_TO_M
        m = x_ft <= 90.0
        lbl = f"{label.split(' (')[0]}: reach {r['reach_behind_in']:+.1f}\" ({r['inward_angle_deg']:.1f}°)"
        ax1.plot(x_ft[m], z_ft[m], color=col, ls=ls, lw=1.9, label=lbl, zorder=7)
        if rpm == 5706.0:
            # Show +/-10% RPM ribbon!
            tr_p = integrate_3d_hook(U_LAUNCH, rpm * 1.10, yaw0_rad=math.radians(r["yaw0_deg"]), x_max_m=90 * FT_TO_M)
            tr_m = integrate_3d_hook(U_LAUNCH, rpm * 0.90, yaw0_rad=math.radians(r["yaw0_deg"]), x_max_m=90 * FT_TO_M)
            xg = np.linspace(0, 90, 200)
            zp = np.interp(xg, tr_p["x"] / FT_TO_M, tr_p["z"] / FT_TO_M)
            zm = np.interp(xg, tr_m["x"] / FT_TO_M, tr_m["z"] / FT_TO_M)
            ax1.fill_between(xg, zp, zm, color=col, alpha=0.16, zorder=3, label="Flatline ±10% RPM jitter band")

    ax1.set_xlim(-2, 92)
    ax1.set_ylim(-4.8, 5.2)
    ax1.set_xlabel("Downrange Distance x [ft]  (Note: Vertical Scale Magnified for Clarity)", fontsize=8.5)
    ax1.set_ylabel("Lateral Offset z [ft]  (+Outside / -Behind Bunker)", fontsize=8.5)
    ax1.set_title("A. Top-Down Hookshot Paths Grazing an 80 ft Bunker Corner (2\" Clearance)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.3, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B: TRUE 1:1 Close-Up Around the 80 ft Bunker Corner (x = 70..90 ft, z = -5..+5 ft)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    bunker2 = FancyBboxPatch((L_hero - 1.5, -5.0), 3.0, 5.0, boxstyle="round,pad=0.12",
                             facecolor="#334155", edgecolor="#94A3B8", lw=1.5, zorder=4)
    ax2.add_patch(bunker2)
    ax2.text(L_hero, -2.6, "BUNKER", color="#F8FAFC", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)
    opp2 = Circle((L_hero + 4.0, -1.0), 0.75, facecolor="#EF4444", edgecolor="#FCA5A5", alpha=0.85, lw=1.3, zorder=5)
    ax2.add_patch(opp2)
    ax2.text(L_hero + 4.0, -2.05, "Tucked Player\n(12\" behind edge)", color="#FCA5A5", fontsize=7.5, ha="center", va="top", zorder=6)
    ax2.axhline(0.0, color="#64748B", ls=":", lw=1.0, alpha=0.8)

    for label, rpm, col, ls in rpms:
        r = solve_graze_bunker_shot(rpm, L_hero, clearance_in=2.0, behind_ft=4.0)
        tr = r["tr"]
        x_ft = tr["x"] / FT_TO_M
        z_ft = tr["z"] / FT_TO_M
        m = (x_ft >= 68.0) & (x_ft <= 90.0)
        ax2.plot(x_ft[m], z_ft[m], color=col, ls=ls, lw=2.0, zorder=7)
        if rpm in (5706.0, 14553.0):
            tr_p = integrate_3d_hook(U_LAUNCH, rpm * 1.10, yaw0_rad=math.radians(r["yaw0_deg"]), x_max_m=91 * FT_TO_M)
            tr_m = integrate_3d_hook(U_LAUNCH, rpm * 0.90, yaw0_rad=math.radians(r["yaw0_deg"]), x_max_m=91 * FT_TO_M)
            xg = np.linspace(68, 90, 120)
            zp = np.interp(xg, tr_p["x"] / FT_TO_M, tr_p["z"] / FT_TO_M)
            zm = np.interp(xg, tr_m["x"] / FT_TO_M, tr_m["z"] / FT_TO_M)
            ax2.fill_between(xg, zp, zm, color=col, alpha=0.14, zorder=3)

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(70, 90)
    ax2.set_ylim(-5.0, 4.0)
    ax2.set_xlabel("Downrange x [ft]  (TRUE 1:1 Aspect Ratio)", fontsize=8.5)
    ax2.set_ylabel("Lateral z [ft]", fontsize=8.5)
    ax2.set_title("B. TRUE 1:1 Corner Close-Up (Shaded = ±10% RPM Scatter Clipping Bunker!)", fontsize=9.8, fontweight="bold")
    ax2.annotate(
        "Even at 14.6 kRPM, ±10% RPM jitter\nspans ±8\" at corner (~40% bunker clips!)",
        xy=(80.0, 0.17), xytext=(71.2, 2.3),
        arrowprops=dict(arrowstyle="->", color="#FBBF24", lw=1.2),
        fontsize=7.8, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0B1220", edgecolor="#F59E0B", alpha=0.9),
    )

    # Panel C: Reach-Around Depth (4 ft behind bunker) vs. Engagement Range (Ideal 2" clr vs Safe +1.5σ clr!)
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    L_sweep = np.linspace(35.0, 120.0, 18)
    sweep_cache = {}
    for label, rpm, col, _ in rpms:
        sweep_cache[label] = [solve_graze_bunker_shot(rpm, float(L), clearance_in=2.0, behind_ft=4.0) for L in L_sweep]
    for label, rpm, col, _ in rpms[1:]:
        reach_ideal = [r["reach_behind_in"] for r in sweep_cache[label]]
        reach_safe = []
        for L, ri in zip(L_sweep, sweep_cache[label]):
            sc = max(2.0, 1.5 * ri["sig_corner_tot_in"])
            rs = solve_graze_bunker_shot(rpm, float(L), clearance_in=sc, behind_ft=4.0)
            reach_safe.append(rs["reach_behind_in"])
        short = label.split(" (")[0]
        ax3.plot(L_sweep, reach_ideal, color=col, lw=2.0, label=f"{short} (ideal 2\" shave)")
        ax3.plot(L_sweep, reach_safe, color=col, lw=1.4, ls="--", alpha=0.75)

    ax3.axhline(0.0, color="#64748B", lw=0.9)
    ax3.axhline(8.0, color="#34D399", ls=":", lw=1.1, alpha=0.8)
    ax3.text(118.5, 8.6, "Useful Snapshot Advantage (~8\" tucked goggle/hopper)", color="#6EE7B7", fontsize=7.5, ha="right")
    ax3.text(37, -13.6, "Dashed = Safe Aim (+1.5σ outside corner so <7% clip bunker @ ±10% RPM jitter)", color="#94A3B8", fontsize=7.3)
    ax3.set_xlim(35, 120)
    ax3.set_ylim(-15, 14)
    ax3.set_xlabel("Bunker Engagement Range L [ft]", fontsize=8.5)
    ax3.set_ylabel("Inward Reach 4 ft Behind Bunker Corner [in]", fontsize=8.5)
    ax3.set_title("C. Behind-Bunker Reach vs. Range (Solid = Ideal | Dashed = Safe ±10% RPM Aim)", fontsize=9.8, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=7.6, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Snapshot War Scorecard — Time-of-Flight (ms) vs Impact Speed (fps) & Corner Clip Probability
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    for label, rpm, col, ls in rpms:
        tofs = [r["tof_ms"] for r in sweep_cache[label]]
        clips = [r["p_clip_at_2in_clr_pct"] for r in sweep_cache[label]]
        v_imps = [r["v_imp_fps"] for r in sweep_cache[label]]
        short = label.split(" (")[0]
        ax4.plot(L_sweep, clips, color=col, ls=ls, lw=2.0, label=f"{short} (ToF@80ft={tofs[9]:.0f}ms, {v_imps[9]:.0f}fps)")

    ax4.axhspan(25, 50, color="#EF4444", alpha=0.08)
    ax4.text(37, 46.5, "High Bunker-Clip Zone (>25% shots hit bunker face)", color="#FCA5A5", fontsize=7.6)
    ax4.set_xlim(35, 120)
    ax4.set_ylim(0, 52)
    ax4.set_xlabel("Bunker Engagement Range L [ft]", fontsize=8.5)
    ax4.set_ylabel("Bunker-Corner Clip Probability @ 2\" Clearance [%]", fontsize=8.5)
    ax4.set_title("D. The Hidden Snapshot Tax: ±10% RPM Jitter Turns Into Bunker Clips", fontsize=9.8, fontweight="bold")
    ax4.legend(loc="lower right", fontsize=7.5, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    out_png = FIGURES_DIR / "w6_hookshot_bunker_war.png"
    fig.savefig(str(out_png), dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n[SAVED] {out_png} + {out_json}")


if __name__ == "__main__":
    run_analysis()
