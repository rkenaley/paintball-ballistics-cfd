"""2D Magnus + Drag Paintball Trajectory Modeller & Tippmann Flatline / Empire Apex RPM Benchmark.

Integrates 2D point-mass equations of motion (x downrange, y height) with:
  - CFD-anchored subcritical drag C_D(Omega*) & Magnus lift C_L(Omega*) from Wave 3 GPU D3Q27 RR-LBM
  - Contrast curve using OpenFOAM G2 WALE Inverse-Magnus C_L(Omega*) (tripped/rough BL bracket)
  - 2-regime internal liquid-fill Ekman spin retention (Gate 0 OpenFOAM 5-deg spherical cavity):
      * Tippmann Flatline (full-length ~4 ms curved barrel contact -> 84% retained at 600 cP)
      * Empire Apex / Apex2 (~0.15 ms muzzle-tip ramp -> 32% retained solid-body limit!)
  - Back-calculates exact exit & downrange RPM required to match classic 200-260 ft Flatline/Apex shots
    and overlays Wave 3's slow-rub knuckleball chaos zone (2-10 kRPM) vs longitudinal sweet spot (~39 kRPM).
"""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from campaign_config import A_68, D_68, FIGURES_DIR, M_68, NU_AIR, REPORT_DIR, RHO_AIR, U_LAUNCH

G = 9.80665
RPM_PER_OMEGA = (2.0 * U_LAUNCH / D_68) * (60.0 / (2.0 * math.pi))  # 97,020.9 rpm per unit Omega* at 290 fps
OUT_JSON = REPORT_DIR / "trajectory_2d_flatline_apex_benchmark.json"


def _load_wave3_curves():
    """Load exact measured Wave 3 GPU LBM and OpenFOAM WALE polar curves."""
    w3_gpu = json.loads((REPORT_DIR / "wave3_gpu_status.json").read_text(encoding="utf-8"))
    w3_of = json.loads((REPORT_DIR / "wave3_of_status.json").read_text(encoding="utf-8"))
    w0_of = json.loads((REPORT_DIR / "gate0_of_status.json").read_text(encoding="utf-8"))
    fill = json.loads((REPORT_DIR / "gate0_fill_viscosity.json").read_text(encoding="utf-8"))

    om_keys = sorted([(float(k.split("_")[1]) / 100.0, k) for k in w3_gpu if k.startswith("perp_")])
    om_gpu = np.array([x[0] for x in om_keys])
    cl_gpu = np.array([w3_gpu[x[1]]["Cy_mean"] for x in om_keys])
    # Force exact antisymmetry at zero spin (subtract tiny -0.0029 noise offset for smooth 2D model)
    cl_gpu[0] = 0.0
    cd_gpu = np.array([w3_gpu[x[1]]["Cd_mean"] for x in om_keys])
    lf_gpu = np.array([w3_gpu[x[1]].get("low_freq_frac", 0.0) * 100.0 for x in om_keys])

    # Longitudinal curve for reference overlay
    par_keys = sorted([(float(k.split("_")[1]) / 100.0, k) for k in w3_gpu if k.startswith("par_")])
    om_par = np.array([x[0] for x in par_keys])
    lf_par = np.array([w3_gpu[x[1]].get("low_freq_frac", 0.0) * 100.0 for x in par_keys])

    # OpenFOAM WALE Inverse-Magnus polar
    of_pts = [(0.0, 0.0, w0_of["w0_of_g2_wale"]["aero"]["Cd_mean"])]
    for om, k in [(0.06, "w3_of_perp_006"), (0.12, "w3_of_perp_012"), (0.40, "w3_of_perp_040")]:
        a = w3_of[k]["aero"]
        of_pts.append((om, a["Cl_mean"], a["Cd_mean"]))
    if "w0_of_g2_spin025_wale" in w0_of:
        a = w0_of["w0_of_g2_spin025_wale"]["aero"]
        of_pts.append((0.25, a["Cl_mean"], a["Cd_mean"]))
    of_pts.sort(key=lambda x: x[0])
    om_of = np.array([p[0] for p in of_pts])
    cl_of = np.array([p[1] for p in of_pts])
    cd_of = np.array([p[2] for p in of_pts])

    # 600 cP fill retention curves (typical paintball fill)
    ret_imp_600 = np.array(fill["600"]["history"])
    ret_bar_600 = np.array(fill["barrel_4ms"]["600"]["history"])
    return {
        "om_gpu": om_gpu, "cl_gpu": cl_gpu, "cd_gpu": cd_gpu, "lf_gpu": lf_gpu,
        "om_par": om_par, "lf_par": lf_par,
        "om_of": om_of, "cl_of": cl_of, "cd_of": cd_of,
        "ret_imp_600": ret_imp_600, "ret_bar_600": ret_bar_600,
    }


def simulate_2d_rk4(
    curves: dict,
    muzzle_rpm: float,
    launch_deg: float = 0.0,
    U0_fps: float = 290.0,
    y0_ft: float = 5.0,
    fill_mode: str = "solid",  # 'solid' | 'barrel_4ms' | 'impulsive'
    aero_mode: str = "lbm",    # 'lbm' (subcritical) | 'wale_inv' (Inverse Magnus)
    spin_aero_decay_tau: float = 7.5,  # s, CFD-measured OpenFOAM Wave 3 spin torque (6.4-9.4 s)
    dt: float = 0.001,
    t_max: float = 3.5,
) -> dict:
    """RK4 2D integrator: (x, y, vx, vy) with velocity-dependent Omega* and 2-regime liquid-fill coupling."""
    th = math.radians(launch_deg)
    u0 = U0_fps * 0.3048
    state = np.array([0.0, y0_ft * 0.3048, u0 * math.cos(th), u0 * math.sin(th)], dtype=np.float64)
    om0 = muzzle_rpm * (2.0 * math.pi / 60.0)

    def omega_at_t(t: float) -> float:
        if fill_mode == "barrel_4ms":
            h = curves["ret_bar_600"]
            frac = float(np.interp(t, h[:, 0], h[:, 1]))
        elif fill_mode == "impulsive":
            h = curves["ret_imp_600"]
            frac = float(np.interp(t, h[:, 0], h[:, 1]))
        else:
            frac = 1.0
        return om0 * frac * math.exp(-t / spin_aero_decay_tau)

    def deriv(s: np.ndarray, t: float) -> np.ndarray:
        _, _, vx, vy = s
        v = math.hypot(vx, vy)
        if v < 1e-6:
            return np.array([0.0, 0.0, 0.0, -G])
        om = omega_at_t(t)
        om_star = abs(om) * D_68 / (2.0 * v)
        sign_om = 1.0 if om >= 0.0 else -1.0
        if aero_mode == "wale_inv":
            cl = sign_om * float(np.interp(om_star, curves["om_of"], curves["cl_of"]))
            cd = float(np.interp(om_star, curves["om_of"], curves["cd_of"]))
        else:
            cl = sign_om * float(np.interp(om_star, curves["om_gpu"], curves["cl_gpu"]))
            cd = float(np.interp(om_star, curves["om_gpu"], curves["cd_gpu"]))
        qA_m = 0.5 * RHO_AIR * v * v * A_68 / M_68
        # Unit tangent t_hat = (vx/v, vy/v); upward normal n_hat = (-vy/v, vx/v)
        ax = qA_m * (-cd * (vx / v) - cl * (vy / v))
        ay = qA_m * (-cd * (vy / v) + cl * (vx / v)) - G
        return np.array([vx, vy, ax, ay])

    ts, xs, ys, vs, cl_ratios, om_stars = [], [], [], [], [], []
    t = 0.0
    while t <= t_max and state[1] >= 0.0:
        v_cur = math.hypot(state[2], state[3])
        om_cur = omega_at_t(t)
        om_st = om_cur * D_68 / (2.0 * max(v_cur, 1e-3))
        if aero_mode == "wale_inv":
            cl_c = float(np.interp(abs(om_st), curves["om_of"], curves["cl_of"]))
        else:
            cl_c = float(np.interp(abs(om_st), curves["om_gpu"], curves["cl_gpu"]))
        lift_over_mg = (0.5 * RHO_AIR * v_cur * v_cur * A_68 * cl_c) / (M_68 * G)
        ts.append(t)
        xs.append(state[0] / 0.3048)
        ys.append(state[1] / 0.3048)
        vs.append(v_cur / 0.3048)
        cl_ratios.append(lift_over_mg)
        om_stars.append(om_st)

        k1 = deriv(state, t)
        k2 = deriv(state + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = deriv(state + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = deriv(state + dt * k3, t + dt)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt

    xs_a, ys_a = np.array(xs), np.array(ys)
    # Continuous flat-shot corridor: distance until FIRST exit from [y0 - 1.5, y0 + 1.5] ft!
    in_corridor = (ys_a >= (y0_ft - 1.5)) & (ys_a <= (y0_ft + 1.5))
    outside_idx = np.where(~in_corridor)[0]
    if len(outside_idx) == 0:
        flat_range_ft = float(xs_a[-1])
    elif outside_idx[0] == 0:
        flat_range_ft = 0.0
    else:
        flat_range_ft = float(xs_a[outside_idx[0] - 1])
    return {
        "muzzle_rpm": muzzle_rpm,
        "fill_mode": fill_mode,
        "aero_mode": aero_mode,
        "range_ft": round(float(xs_a[-1]), 1),
        "flat_range_ft": round(flat_range_ft, 1),
        "max_height_ft": round(float(np.max(ys_a)), 2),
        "max_hop_ft": round(float(np.max(ys_a) - y0_ft), 2),
        "tof_s": round(float(ts[-1]), 3),
        "impact_fps": round(float(vs[-1]), 1),
        "t": ts, "x_ft": xs, "y_ft": ys, "v_fps": vs, "lift_mg": cl_ratios, "om_star": om_stars,
    }


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    curves = _load_wave3_curves()

    # Exact hover RPM at 290 fps (L = m*g)
    cl_hover = (M_68 * G) / (0.5 * RHO_AIR * (U_LAUNCH ** 2) * A_68)
    om_hover = float(np.interp(cl_hover, curves["cl_gpu"], curves["om_gpu"]))
    rpm_hover_solid = om_hover * RPM_PER_OMEGA

    # Benchmark matrix: exact RPM sweeps for both Flatline (4ms barrel) and Apex (impulsive tip ramp)
    rpm_sweep = np.linspace(0, 30000, 151)
    flat_bar = [simulate_2d_rk4(curves, r, fill_mode="barrel_4ms") for r in rpm_sweep]
    flat_imp = [simulate_2d_rk4(curves, r, fill_mode="impulsive") for r in rpm_sweep]

    def find_rpm_for_target(runs, key: str, target: float) -> float:
        vals = np.array([r[key] for r in runs])
        rpms = np.array([r["muzzle_rpm"] for r in runs])
        # First crossing upward
        idx = np.where(vals >= target)[0]
        if len(idx) == 0:
            return float("nan")
        i = int(idx[0])
        if i == 0:
            return float(rpms[0])
        return float(np.interp(target, [vals[i-1], vals[i]], [rpms[i-1], rpms[i]]))

    bench = {
        "hover_cl_at_290fps": round(cl_hover, 4),
        "hover_omega_star": round(om_hover, 4),
        "hover_rpm_solid_at_290fps": round(rpm_hover_solid, 0),
        "flatline_4ms_barrel_600cP": {
            "muzzle_rpm_for_200ft_range": round(find_rpm_for_target(flat_bar, "range_ft", 200.0), 0),
            "muzzle_rpm_for_230ft_range": round(find_rpm_for_target(flat_bar, "range_ft", 230.0), 0),
            "muzzle_rpm_for_250ft_range": round(find_rpm_for_target(flat_bar, "range_ft", 250.0), 0),
            "max_flat_corridor_ft": max(r["flat_range_ft"] for r in flat_bar),
            "opt_flat_muzzle_rpm": float(flat_bar[int(np.argmax([r["flat_range_ft"] for r in flat_bar]))]["muzzle_rpm"]),
            "downrange_retention_pct": 84.1,
        },
        "empire_apex_tip_ramp_600cP": {
            "muzzle_rpm_for_200ft_range": round(find_rpm_for_target(flat_imp, "range_ft", 200.0), 0),
            "muzzle_rpm_for_230ft_range": round(find_rpm_for_target(flat_imp, "range_ft", 230.0), 0),
            "muzzle_rpm_for_250ft_range": round(find_rpm_for_target(flat_imp, "range_ft", 250.0), 0),
            "max_flat_corridor_ft": max(r["flat_range_ft"] for r in flat_imp),
            "opt_flat_muzzle_rpm": float(flat_imp[int(np.argmax([r["flat_range_ft"] for r in flat_imp]))]["muzzle_rpm"]),
            "downrange_retention_pct": 32.0,
        },
        "pure_rolling_wall_limit_rpm": round(RPM_PER_OMEGA, 0),
    }

    # Hero trajectories for plotting
    sim_0rpm = simulate_2d_rk4(curves, 0.0, fill_mode="solid")
    sim_0rpm_3deg = simulate_2d_rk4(curves, 0.0, launch_deg=3.0, fill_mode="solid")
    rpm_fl_250 = bench["flatline_4ms_barrel_600cP"]["muzzle_rpm_for_250ft_range"]
    rpm_ap_250 = bench["empire_apex_tip_ramp_600cP"]["muzzle_rpm_for_250ft_range"]
    sim_fl_250 = simulate_2d_rk4(curves, rpm_fl_250, fill_mode="barrel_4ms")
    sim_ap_250 = simulate_2d_rk4(curves, rpm_ap_250, fill_mode="impulsive")
    sim_trans_lock = simulate_2d_rk4(curves, 14553.0, fill_mode="barrel_4ms")
    sim_inv_mag = simulate_2d_rk4(curves, rpm_fl_250, fill_mode="barrel_4ms", aero_mode="wale_inv")

    # Save concise JSON (no giant arrays)
    bench["hero_cases"] = {
        k: {kk: vv for kk, vv in s.items() if kk not in ("t", "x_ft", "y_ft", "v_fps", "lift_mg", "om_star")}
        for k, s in [
            ("smoothbore_0rpm_level", sim_0rpm),
            ("smoothbore_0rpm_3deg", sim_0rpm_3deg),
            ("flatline_250ft", sim_fl_250),
            ("apex_250ft", sim_ap_250),
            ("transverse_lock_14.6krpm", sim_trans_lock),
            ("inverse_magnus_dive", sim_inv_mag),
        ]
    }
    OUT_JSON.write_text(json.dumps(bench, indent=2), encoding="utf-8")

    # --- Render 4-Panel Dashboard (Physical RPM Axes!) ---
    fig = plt.figure(figsize=(16.0, 9.6), dpi=160, facecolor="#0B1220")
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

    # Panel A: 2D Side-View Trajectories (from 5 ft shoulder height)
    ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
    ax1.plot(sim_0rpm["x_ft"], sim_0rpm["y_ft"], color="#94A3B8", lw=2.0, ls="--", label=f"0 rpm level → {sim_0rpm['range_ft']:.0f} ft")
    ax1.plot(sim_0rpm_3deg["x_ft"], sim_0rpm_3deg["y_ft"], color="#38BDF8", lw=1.8, ls=":", label=f"0 rpm +3° loft → {sim_0rpm_3deg['range_ft']:.0f} ft")
    ax1.plot(sim_fl_250["x_ft"], sim_fl_250["y_ft"], color="#34D399", lw=2.5, label=f"Flatline (4ms): {rpm_fl_250/1000:.1f} kRPM → {sim_fl_250['range_ft']:.0f} ft")
    ax1.plot(sim_ap_250["x_ft"], sim_ap_250["y_ft"], color="#FB923C", lw=2.1, ls="-.", label=f"Apex tip ramp: {rpm_ap_250/1000:.1f} kRPM → {sim_ap_250['range_ft']:.0f} ft")
    ax1.plot(sim_trans_lock["x_ft"], sim_trans_lock["y_ft"], color="#F472B6", lw=1.8, label=f"Wave 3 Wake-Lock (14.6 kRPM) → {sim_trans_lock['max_hop_ft']:+.1f} ft hop!")
    ax1.plot(sim_inv_mag["x_ft"], sim_inv_mag["y_ft"], color="#EF4444", lw=1.8, ls="--", label=f"WALE Inverse-Magnus dive → {sim_inv_mag['range_ft']:.0f} ft")
    ax1.axhspan(3.5, 6.5, color="#34D399", alpha=0.07, label="±1.5 ft Flat Corridor")
    ax1.set_xlim(0, 275); ax1.set_ylim(0, 22)
    ax1.set_xlabel("Downrange Distance x [ft]", fontsize=9.5)
    ax1.set_ylabel("Height Above Ground y [ft]", fontsize=9.5)
    ax1.set_title("A. 2D Magnus + Drag Trajectories (.68\", 290 fps, 600 cP Fill)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.3, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="upper left")

    # Panel B: Range & Max Hop vs Muzzle RPM (Flatline 4ms vs Apex Impulsive Tip!)
    ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
    r_bar = [r["range_ft"] for r in flat_bar]
    r_imp = [r["range_ft"] for r in flat_imp]
    f_bar = [r["flat_range_ft"] for r in flat_bar]
    f_imp = [r["flat_range_ft"] for r in flat_imp]
    ax2.plot(rpm_sweep / 1000.0, r_bar, lw=2.3, color="#34D399", label="Flatline (4 ms contact): Total Range")
    ax2.plot(rpm_sweep / 1000.0, r_imp, lw=2.1, ls="--", color="#FB923C", label="Empire Apex (tip ramp): Total Range")
    ax2.plot(rpm_sweep / 1000.0, f_bar, lw=1.6, ls=":", color="#6EE7B7", label="Flatline: ±1.5 ft Flat Corridor")
    ax2.plot(rpm_sweep / 1000.0, f_imp, lw=1.6, ls=":", color="#FDBA74", label="Apex: ±1.5 ft Flat Corridor")
    opt_fl = bench["flatline_4ms_barrel_600cP"]
    opt_ap = bench["empire_apex_tip_ramp_600cP"]
    ax2.scatter([opt_fl["opt_flat_muzzle_rpm"] / 1000.0, opt_ap["opt_flat_muzzle_rpm"] / 1000.0],
                [opt_fl["max_flat_corridor_ft"], opt_ap["max_flat_corridor_ft"]],
                color=["#6EE7B7", "#FDBA74"], edgecolor="#0B1220", s=55, zorder=7)
    ax2.annotate(f"Flatline Peak\n{opt_fl['max_flat_corridor_ft']:.0f} ft @ {opt_fl['opt_flat_muzzle_rpm']/1000:.1f}k",
                 xy=(opt_fl["opt_flat_muzzle_rpm"] / 1000.0, opt_fl["max_flat_corridor_ft"]),
                 xytext=(1.1, 215), fontsize=7.3, color="#6EE7B7", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#6EE7B7", lw=1.0))
    ax2.annotate(f"Apex Peak\n{opt_ap['max_flat_corridor_ft']:.0f} ft @ {opt_ap['opt_flat_muzzle_rpm']/1000:.1f}k",
                 xy=(opt_ap["opt_flat_muzzle_rpm"] / 1000.0, opt_ap["max_flat_corridor_ft"]),
                 xytext=(13.6, 145), fontsize=7.3, color="#FDBA74", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#FDBA74", lw=1.0))
    ax2.axhline(250, color="#F8FAFC", ls=":", lw=0.9, alpha=0.6)
    ax2.set_xlim(0, 26); ax2.set_ylim(0, 320)
    ax2.set_xlabel("Muzzle Exit Outer-Shell Spin [kRPM]", fontsize=9.5)
    ax2.set_ylabel("Range / Flat Corridor [ft]", fontsize=9.5)
    ax2.set_title("B. Flatline vs. Apex Muzzle-RPM Requirement (2.6× Fill-Lag Penalty!)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.3, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9", loc="lower right")

    # Panel C: Lift-to-Weight Ratio (L / mg) Along Flight Path
    ax3 = fig.add_subplot(gs[1, 0]); style(ax3)
    ax3.plot(sim_fl_250["x_ft"], sim_fl_250["lift_mg"], lw=2.4, color="#34D399", label=f"Flatline {rpm_fl_250/1000:.1f} kRPM (holds L≈mg!)")
    ax3.plot(sim_ap_250["x_ft"], sim_ap_250["lift_mg"], lw=2.1, ls="--", color="#FB923C", label=f"Apex {rpm_ap_250/1000:.1f} kRPM (drops fast over 10 ft!)")
    ax3.plot(sim_trans_lock["x_ft"], sim_trans_lock["lift_mg"], lw=1.9, color="#F472B6", label="14.6 kRPM Lock (L ≈ 5–6× weight!)")
    ax3.axhline(1.0, color="#F8FAFC", ls="--", lw=1.0, label="Exact Gravity Balance (L = mg)")
    ax3.set_xlim(0, 250); ax3.set_ylim(0, 6.5)
    ax3.set_xlabel("Downrange Distance x [ft]", fontsize=9.5)
    ax3.set_ylabel("Magnus Lift / Ball Weight ($L / mg$)", fontsize=9.5)
    ax3.set_title("C. Why Apex Must Over-Spin the Shell (Ekman Core Drop in First 10 ft)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.8, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Downrange Effective Spin vs Wake Chaos (honestly comparing downrange RPM, not muzzle RPM!)
    ax4 = fig.add_subplot(gs[1, 1]); style(ax4)
    ax4.plot(curves["om_gpu"] * RPM_PER_OMEGA / 1000.0, curves["lf_gpu"], "o-", lw=2.2, color="#FB923C", label="Transverse / Backspin (Flatline/Apex)")
    ax4.plot(curves["om_par"] * RPM_PER_OMEGA / 1000.0, curves["lf_par"], "s-", lw=2.2, color="#34D399", label="Longitudinal / Axial (Rifled — 0 hop!)")
    ax4.axhspan(16.6, 20.6, color="#94A3B8", alpha=0.14, label="7-Run 0-RPM Ensemble Band (18.6% ± 2.0%)")
    dr_250 = (rpm_fl_250 * 0.841) / 1000.0
    ax4.axvspan(3.5, dr_250 + 0.4, color="#F59E0B", alpha=0.14, label=f"Flatline & Apex Downrange Spin (3.5–{dr_250:.1f} kRPM)")
    ax4.axvline(38.8, color="#38BDF8", ls="--", lw=1.2, label="Axial Sweet Spot (~38.8 kRPM, -74% LF!)")
    ax4.set_xlim(0, 65)
    ax4.set_xlabel("Downrange Effective Solid-Body Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.2)
    ax4.set_ylabel("Low-Freq Wake Wandering Power ($St < 0.05$) [%]", fontsize=9.2)
    ax4.set_title("D. Downrange Spin Regime: Backspin Sits Near 0-RPM Band (Jitter Drives Spread!)", fontsize=9.3, fontweight="bold")
    ax4.legend(fontsize=7.2, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.suptitle("2D Magnus Trajectory Modeller — Flatline vs. Apex RPM Benchmark (600 cP Newtonian Fill; CFD τ_aero = 7.5 s)", fontsize=11.8, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w6_2d_magnus_flatline_apex.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[TRAJ 2D OK] {out_png} & {OUT_JSON}", flush=True)
    print(json.dumps({k: v for k, v in bench.items() if k != "hero_cases"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
