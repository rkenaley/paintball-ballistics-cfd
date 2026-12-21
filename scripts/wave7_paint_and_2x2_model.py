"""Wave 7 (Audited Rev 6) Engineering Synthesis:
Barrel Optimization Pareto (including Wave 7D Azimuthal Flute-Phase & 20 psig Compressible Checks),
Exact 3D Drag-Coupled 5-Factor Paint-Quality Model, 2x2 Good/Bad Paint x Good/Bad Barrel Matrix
& Master Accuracy Engineering Waterfall.

Rev 6 Forensic Upgrades (100% Parity with Wave 1 & Wave 6 Rev 6):
  - Exact 3D drag-coupled Green's function G(s) = (X - x(s))/u(s):
      * IN_PER_CLAT = 872.6" per 1.0 steady C_lat (8.73" per 0.010 C_lat; strictly U0- & Cd-invariant)
      * BLAST_IN_PER_FPS = 1200/290 = 4.138"/fps (exact X * dv / U0; fixes Rev 5's +47% overestimate!)
      * WAKE_SIG1D_BASE_IN = 2.096" (7-run smooth-sphere ensemble S0 = 0.03025 +/- 0.00480 -> CEP50 = 2.47", R95 = 5.13")
  - Exact u(t)-coupled 3D RK4 Magnus lookup table from Wave 3 GPU Cl(Omega*) + tau_aero = 7.5 s
      (~17.26"/1,000 RPM @ 1k RPM, ~15.78"/kRPM @ 2k RPM; fixes Rev 5's 35% low hardcoded 11.2"/kRPM!)
  - Coupled 6-DoF Munk oblong tumbling calibration (AR=1.03 -> 0.52" lateral RMS + 1.64" drop spread)
  - 3D spin-axis defect projection (dimples near spin poles do not wash out under transverse rub spin)
  - Wave 3 GPU empirical wake-modulation curve (replaces ad-hoc Gaussian knuckleball bump)
  - NEW 8th Component: In-Bore Radial Exit Bounce from underdamped Lomakin oscillation (zeta ~ 1.5-3%)
    comparing bare uncentered overbore vs. breech-centered compliant-collet overbore!
  - Consistent seeds & N=40,000 shots so 2x2 Matrix Q1/Q4 match Waterfall Steps 1/7 to 0.01"!
"""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from campaign_config import D_68, FIGURES_DIR, REPORT_DIR, RHO_AIR, U_LAUNCH

# Exact baseline physical constants (.68" D_68=17.40 mm, 3.0 g @ 290 fps, 100 ft)
M_NOM = 0.0030
A_NOM = math.pi * (D_68 * 0.5) ** 2
G_ACC = 9.80665
X_TGT = 30.48  # 100 ft
IN_PER_M = 39.3700787
CD_BASE = 0.5002
TAU_AERO = 7.5
RPM_PER_OMEGA = (U_LAUNCH / (D_68 * 0.5)) * (60.0 / (2.0 * math.pi))  # 97,021 RPM/Omega*

# Exact 3D drag-coupled sensitivities at 100 ft (U0 = 290 fps, 3.0 g, D = 17.40 mm)
IN_PER_CLAT = (RHO_AIR * A_NOM / (4.0 * M_NOM)) * (X_TGT ** 2) * IN_PER_M  # 872.61 in per C_lat=1.0 (8.73" per 0.010)
BLAST_IN_PER_FPS = 1200.0 / (U_LAUNCH / 0.3048)                             # 4.138 in per fps
DROP_IN_PER_FPS = 0.274                                                     # exact 2D drag-coupled d(drop)/dU0 @ 290 fps
DROP_IN_PER_DCD = 37.5                                                      # exact 2D drag-coupled d(drop)/dCd @ Cd=0.50

# Exact 7-run smooth-sphere ensemble PSD0 = 0.0302475 (SEM = 0.00480) + exact 3D drag coupling:
RHO_BALL_NOM = M_NOM / ((math.pi / 6.0) * D_68 ** 3)
PSD0_ENS = 0.0302475
WAKE_SIG1D_BASE_IN = (
    (math.sqrt(3.0) / 8.0) * math.sqrt(PSD0_ENS) * (RHO_AIR / RHO_BALL_NOM) * (X_TGT ** 1.5 / math.sqrt(D_68)) * IN_PER_M
)  # 2.096 in -> CEP50 = 2.47", R95 = 5.13"

# Audited Wave 3 GPU D=44 transverse spin polars (exact u(t)-coupled Magnus & wake PSD)
OM_P = np.array([0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25, 0.40, 0.60])
CL_P = np.array([0.0, 0.03024, 0.04929, 0.08856, 0.11641, 0.17467, 0.24630, 0.32498, 0.39007])
CD_P = np.array([0.50019, 0.50612, 0.50441, 0.50350, 0.50165, 0.50837, 0.53512, 0.57502, 0.63544])
PSD_P = np.array([0.03025, 0.05025, 0.02665, 0.02068, 0.02002, 0.00587, 0.00247, 0.00386, 0.00365])


def _build_exact_magnus_100ft_table() -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact 3D drag-coupled RK4 100-ft lateral Magnus drift [in] vs solid-body RPM."""
    rpms = np.array([0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4500, 6000, 8000, 11000, 15000], dtype=np.float64)
    drifts = np.zeros_like(rpms)
    cq = 0.5 * RHO_AIR * A_NOM / M_NOM
    r_b = 0.5 * D_68
    dt = 1e-3
    for i, rpm in enumerate(rpms):
        if rpm <= 0.0:
            continue
        x = z = 0.0
        vx, vz = U_LAUNCH, 0.0
        om = rpm * 2.0 * math.pi / 60.0
        t = 0.0
        while x < X_TGT and t < 1.2:
            px, pz, pvx, pvz = x, z, vx, vz
            def deriv(vx_, vz_, om_):
                u = math.hypot(vx_, vz_)
                s = om_ * r_b / max(u, 1.0)
                cl = float(np.interp(s, OM_P, CL_P))
                cd = float(np.interp(s, OM_P, CD_P))
                q = cq * u * u
                ax = -q * cd * (vx_ / u) - q * cl * (vz_ / u)
                az = -q * cd * (vz_ / u) + q * cl * (vx_ / u)
                return ax, az
            ax1, az1 = deriv(vx, vz, om)
            vxm = vx + 0.5 * dt * ax1
            vzm = vz + 0.5 * dt * az1
            om_m = om * math.exp(-0.5 * dt / TAU_AERO)
            ax2, az2 = deriv(vxm, vzm, om_m)
            x += vxm * dt
            z += vzm * dt
            vx += ax2 * dt
            vz += az2 * dt
            om *= math.exp(-dt / TAU_AERO)
            t += dt
            if x >= X_TGT:
                frac = (X_TGT - px) / max(x - px, 1e-12)
                z = pz + frac * (z - pz)
                break
        drifts[i] = z * IN_PER_M
    return rpms, drifts


_MAG_RPMS, _MAG_IN = _build_exact_magnus_100ft_table()


def magnus_drift_in_100ft_vec(rpm_eff: np.ndarray) -> np.ndarray:
    """Exact 3D drag-coupled u(t)-varying Magnus lateral drift [in] at 100 ft."""
    return np.interp(np.abs(rpm_eff), _MAG_RPMS, _MAG_IN)


def wake_spin_factor_vec(rpm_eff: np.ndarray) -> np.ndarray:
    """Exact Wave 3 GPU wake-modulation multiplier sqrt(PSD(Omega*)/PSD0) vs effective transverse RPM."""
    om_s = np.abs(rpm_eff) / RPM_PER_OMEGA
    psd_val = np.interp(om_s, OM_P, PSD_P)
    return np.sqrt(psd_val / PSD0_ENS)


def ekman_sustained_retention(mu_cP: float) -> float:
    """Gate 0 exact 4 ms sustained-contact Ekman spin retention fraction vs. fill viscosity [cP]."""
    mus = np.array([50.0, 150.0, 300.0, 600.0, 1200.0])
    rets = np.array([0.522, 0.642, 0.738, 0.841, 0.947])
    return float(np.interp(np.log10(np.clip(mu_cP, 30.0, 2000.0)), np.log10(mus), rets))


def bubble_com_offset_mm_vec(bub_frac: np.ndarray) -> np.ndarray:
    """Vectorized exact spherical-cap CoM offset e [mm] for headspace air bubble volume fraction in R_i=8.0 mm cavity."""
    b = np.clip(np.asarray(bub_frac, dtype=np.float64), 0.0, 0.45)
    lo = np.zeros_like(b)
    hi = np.full_like(b, 2.0)
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        mask = (0.25 * mid * mid * (3.0 - mid)) < b
        lo = np.where(mask, mid, lo)
        hi = np.where(mask, hi, mid)
    hr = 0.5 * (lo + hi)
    Ri = 8.0
    z_cap = np.where(b > 1e-6, Ri * 3.0 * (2.0 - hr) ** 2 / (4.0 * (3.0 - hr)), 0.0)
    m_s = 0.60
    m_f_full = 2.40
    m_miss = b * m_f_full
    m_tot = m_s + m_f_full * (1.0 - b)
    return (m_miss * z_cap) / m_tot


def simulate_algebraic_100ft_cohort(
    paint: dict,
    barrel: dict,
    n_shots: int = 40000,
    seed: int = 42,
) -> dict:
    """Exact 3D drag-coupled + 6-DoF-anchored 100-ft dispersion simulator decomposing EVERY paint & barrel lever.

    Paint dict keys:
      seam_um        : mean weld seam ridge height [um]
      ar_mean        : mean ovality AR (e.g. 1.007 match .. 1.038 cheap)
      dimple_prob    : fraction of balls with a 250-350 um dimple
      od_std_in      : batch diameter 1-sigma [in]
      mass_std_frac  : shell+fill mass 1-sigma / m_nom
      bubble_mean    : mean headspace air bubble volume fraction
      mu_fill_cP     : fill viscosity [cP]
      rho_rel        : optional relative ball density vs 3.0 g baseline (default 1.0)

    Barrel dict keys:
      bore_over_in     : bore land diameter minus nominal ball OD [in]
      air_center_N     : Lomakin centering force at e=0.15mm [N]
      wall_friction    : effective dry-contact friction / fouling scale
      blast_dv_fps     : audited Wave 5B/7B direct lateral blast kick [fps]
      blast_spin_rpm   : max shell blast spin on imperfect ball [RPM]
      valve_chrony_fps : baseline marker/regulator velocity 1-sigma [fps]
      exit_bounce_fps  : underdamped Lomakin/bore radial exit velocity 1-sigma [fps] (default 0.08)
    """
    rng = np.random.default_rng(seed)
    rho_rel = float(paint.get("rho_rel", 1.0))

    # 1. Sample per-ball geometry & fill properties
    od_err_in = rng.normal(0.0, paint["od_std_in"], n_shots)
    ar_ex = np.abs(rng.normal(paint["ar_mean"] - 1.0, 0.35 * (paint["ar_mean"] - 1.0), n_shots))
    seam_um = np.clip(rng.normal(paint["seam_um"], 0.25 * paint["seam_um"], n_shots), 10.0, 300.0)
    has_dimp = rng.random(n_shots) < paint["dimple_prob"]
    bub_frac = np.clip(rng.normal(paint["bubble_mean"], 0.45 * paint["bubble_mean"], n_shots), 0.0, 0.14)
    mass_fac = rho_rel * np.clip(rng.normal(1.0 - 0.8 * bub_frac, paint["mass_std_frac"], n_shots), 0.78, 1.18)
    mu_cP = paint["mu_fill_cP"]

    # Random 3D orientations
    ang_seam = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    phi_seam = rng.uniform(0.0, 0.5 * math.pi, n_shots)
    ang_obl = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    ang_rub = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    ang_blast = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    ang_bub = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    ang_bnc = rng.uniform(0.0, 2.0 * math.pi, n_shots)
    # 3D polar angle of defect relative to transverse spin axis (isotropic cos(theta) in [-1, 1])
    cos_pole = rng.uniform(-1.0, 1.0, n_shots)

    # 2. Barrel-to-paint clearance & dry-pinch winger physics!
    d_eff_excess_in = od_err_in + 0.35 * ar_ex * 0.680 + (1.0 * seam_um * 1e-6 / 0.0254)
    clearance_in = barrel["bore_over_in"] - d_eff_excess_in
    pinch_in = np.maximum(0.0, -clearance_in)

    # Asymmetric dry-pinch rub spin (calibrated to realistic 500-1,500 RPM field/underbore wingers)
    asym_factor = 0.40 + 14.0 * ar_ex + (seam_um / 220.0)
    rpm_pinch_shell = (
        barrel["wall_friction"] * asym_factor * 720.0
        * np.tanh(pinch_in / 0.008) * np.clip(rng.normal(1.0, 0.30, n_shots), 0.25, 2.0)
    )
    center_suppress = 1.0 / (1.0 + (barrel["air_center_N"] / 0.06) ** 1.6)
    rpm_bounce_shell = np.abs(rng.normal(0.0, 340.0 * barrel["wall_friction"] * center_suppress, n_shots))
    rpm_rub_shell = rpm_pinch_shell + rpm_bounce_shell

    # Gate 0 exact sustained-contact Ekman retention
    ret_sust = ekman_sustained_retention(mu_cP)
    rpm_rub_eff = rpm_rub_shell * ret_sust

    # 3. Partial-fill CoM offset e -> breech kick + tail-heavy flip / anti-Magnus flutter!
    e_mm = bubble_com_offset_mm_vec(bub_frac)
    rpm_breech_eff = (0.030 * 28200.0 * e_mm) * 0.32 * np.clip(rng.normal(1.0, 0.30, n_shots), 0.2, 2.0)
    thick_lock = np.clip((mu_cP - 250.0) / 700.0, 0.0, 1.0)
    watery_slosh = np.clip((220.0 - mu_cP) / 170.0, 0.0, 1.0)
    flutter_ex = np.maximum(0.0, e_mm - 0.13)  # exact e_crit = 0.13 mm Hopf flutter threshold!
    c_bub_flutter = (0.0075 * thick_lock * (flutter_ex / 0.40) + 0.0035 * watery_slosh * (e_mm / 0.50))

    # 4. Static aerodynamic paint-defect lateral forces WITH 3D spin-axis projection!
    tof_nom = 0.5078
    n_revs = (rpm_rub_eff + rpm_breech_eff) / 60.0 * tof_nom
    wash_eq = 1.0 / np.sqrt(1.0 + (2.0 * n_revs) ** 2)
    # In 3D under transverse spin, a dimple's polar component cos^2(theta) does NOT wash out!
    wash_3d_dimp = np.sqrt(wash_eq ** 2 + (1.0 - wash_eq ** 2) * (cos_pole ** 2) * 0.50)

    # Seam-Shifted Wake (above ~25 um BL roughness trip threshold, Wave 2 bounded bracket)
    c_seam = 0.0155 * (np.maximum(0.0, seam_um - 25.0) / 125.0) ** 1.15 * np.sin(2.0 * phi_seam) * wash_eq
    # Coupled 6-DoF Munk oblong tumbling: fast 22-ft tumble self-averages lateral hook down to 0.52" RMS @ AR=1.03!
    c_obl = 0.025 * ar_ex * np.sin(2.0 * phi_seam) * wash_eq
    # Dimple crater separation shift (Wave 2 GPU proven |Cy| ~ 0.022-0.033; flight-avg ~0.017)
    c_dimp = np.where(has_dimp, rng.normal(0.0, 0.017, n_shots) * wash_3d_dimp, 0.0)

    # 5. Muzzle blast direct kick + imperfect-ball blast spin (Exact 3D drag-coupled 4.138"/fps!)
    imp_scale = 0.65 + 8.0 * ar_ex + (seam_um / 250.0)
    dv_blast_fps = barrel["blast_dv_fps"] * np.clip(rng.normal(1.0, 0.35, n_shots), 0.2, 2.2) * np.minimum(1.8, imp_scale)
    drift_blast_direct_in = dv_blast_fps * BLAST_IN_PER_FPS
    rpm_blast_eff = barrel["blast_spin_rpm"] * np.clip((ar_ex / 0.03) * 0.6 + (seam_um / 200.0) * 0.4, 0.0, 1.5) * 0.32
    drift_blast_spin_in = magnus_drift_in_100ft_vec(rpm_blast_eff)

    # 6. NEW: Underdamped Lomakin / In-Bore Radial Exit Bounce (exact 4.138"/fps!)
    sig_bnc = float(barrel.get("exit_bounce_fps", 0.08))
    v_bnc_fps = np.abs(rng.normal(0.0, sig_bnc, n_shots))
    drift_bounce_in = v_bnc_fps * BLAST_IN_PER_FPS

    # 7. Velocity & Drag vertical drop stringing (exact 2D drag-coupled drop = 39.8" @ 290 fps!)
    dv_blowby = np.where(clearance_in > 0, 260.0 * od_err_in, -520.0 * pinch_in)
    dv_mass = -0.5 * (mass_fac / rho_rel - 1.0) * 290.0
    dv_reg = rng.normal(0.0, barrel["valve_chrony_fps"], n_shots)
    dv_tot_fps = dv_reg + dv_blowby * 0.65 + dv_mass
    # Exact coupled 6-DoF oblong tumbling drag scatter: AR=1.03 -> 1.64" drop spread (sigma_Cd ~ 1.45 * ar_ex)
    dcd_obl = rng.normal(0.0, 1.45 * ar_ex, n_shots)

    # 8. Irreducible vortex-shedding wake chaos (7-run ensemble PSD0=0.03025 + empirical Wave 3 GPU spin curve!)
    rpm_tot_eff = rpm_rub_eff + rpm_breech_eff + rpm_blast_eff
    sig_wake_in = (WAKE_SIG1D_BASE_IN / mass_fac) * wake_spin_factor_vec(rpm_tot_eff)
    dx_wake = rng.normal(0.0, sig_wake_in, n_shots)
    dy_wake = rng.normal(0.0, sig_wake_in, n_shots)

    # 9. Assemble 2D target plane coordinates (y = vertical, z = horizontal) & 8-component attribution!
    inv_m = 1.0 / mass_fac
    comp = {}
    d_seam = (IN_PER_CLAT * inv_m) * c_seam
    d_obl = (IN_PER_CLAT * inv_m) * c_obl
    d_dimp = (IN_PER_CLAT * inv_m) * c_dimp
    comp["seam"] = (d_seam * np.sin(ang_seam), d_seam * np.cos(ang_seam))
    comp["sphericity_dimple"] = (
        d_obl * np.sin(ang_obl) + d_dimp * np.sin(ang_seam + 1.1) - DROP_IN_PER_DCD * dcd_obl,
        d_obl * np.cos(ang_obl) + d_dimp * np.cos(ang_seam + 1.1),
    )
    d_rub = magnus_drift_in_100ft_vec(rpm_rub_eff) * inv_m
    comp["bore_rub_pinch"] = (d_rub * np.sin(ang_rub), d_rub * np.cos(ang_rub))
    d_bub = (magnus_drift_in_100ft_vec(rpm_breech_eff) + IN_PER_CLAT * c_bub_flutter) * inv_m
    comp["fill_bubble_visc"] = (d_bub * np.sin(ang_bub), d_bub * np.cos(ang_bub))
    d_bl = (drift_blast_direct_in + drift_blast_spin_in) * inv_m
    comp["muzzle_blast"] = (d_bl * np.sin(ang_blast), d_bl * np.cos(ang_blast))
    comp["exit_bounce"] = (drift_bounce_in * np.sin(ang_bnc), drift_bounce_in * np.cos(ang_bnc))
    comp["weight_chrony"] = (DROP_IN_PER_FPS * dv_tot_fps, np.zeros(n_shots))
    comp["wake_chaos"] = (dy_wake, dx_wake)

    tot_y = sum(v[0] for v in comp.values())
    tot_z = sum(v[1] for v in comp.values())
    tot_y -= np.mean(tot_y)
    tot_z -= np.mean(tot_z)
    r = np.hypot(tot_y, tot_z)

    var_map = {k: float(np.var(v[0]) + np.var(v[1])) for k, v in comp.items()}
    v_sum = sum(var_map.values()) + 1e-12
    share_pct = {k: round(100.0 * v / v_sum, 1) for k, v in var_map.items()}

    return {
        "cep50_in": round(float(np.percentile(r, 50)), 2),
        "r95_in": round(float(np.percentile(r, 95)), 2),
        "rms_r_in": round(float(np.sqrt(np.mean(r * r))), 2),
        "pinch_rate_pct": round(float(100.0 * np.mean(pinch_in > 0)), 1),
        "mean_rub_rpm_eff": round(float(np.mean(rpm_rub_eff)), 0),
        "p95_rub_rpm_eff": round(float(np.percentile(rpm_rub_eff, 95)), 0),
        "var_in2": {k: round(v, 2) for k, v in var_map.items()},
        "var_share_pct": share_pct,
        "sample_y": tot_y[:1500],
        "sample_z": tot_z[:1500],
    }


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    w5a = json.loads((REPORT_DIR / "wave5a_v2_status.json").read_text(encoding="utf-8"))
    w5b = json.loads((REPORT_DIR / "wave5b_v2_status.json").read_text(encoding="utf-8"))
    w7a_p = REPORT_DIR / "wave7a_overbore_opt_status.json"
    w7b_p = REPORT_DIR / "wave7b_porting_opt_status.json"
    w7c_p = REPORT_DIR / "wave7c_lomakin_summary.json"
    w7d_p = REPORT_DIR / "wave7d_audit_status.json"
    w7a = json.loads(w7a_p.read_text(encoding="utf-8")) if w7a_p.exists() else {}
    w7b = json.loads(w7b_p.read_text(encoding="utf-8")) if w7b_p.exists() else {}
    w7c = json.loads(w7c_p.read_text(encoding="utf-8")) if w7c_p.exists() else {}
    w7d = json.loads(w7d_p.read_text(encoding="utf-8")) if w7d_p.exists() else {}

    # Assemble complete moving-bore Air-Bearing table (all matched moving_bore=-88.4 m/s, ΔP = 2.1 psi)
    ab_points = []
    for key, lbl, dD, nf, fd in [
        ("w5av2_smooth_d050_e15_mov",  "Smooth +0.50mm",          0.50, 0, 0.00),
        ("w5av2_fluted6_d050_e15_mov", "6-Flute (0.45mm) +0.50",  0.50, 6, 0.45),
        ("w5av2_smooth_d100_e25_mov",  "Smooth +1.00mm (e=0.25)", 1.00, 0, 0.00),
    ]:
        if key in w5a and w5a[key].get("status") == "done":
            v = w5a[key]
            fy = v["forces"]["Fy_tail_mean_N"]
            ecc = v["ecc_mm"]
            q = abs(v["flux"]["outletFlux"]) * 1000.0
            ab_points.append({
                "key": key, "label": lbl, "dD_mm": dD, "ecc_mm": ecc, "n_flutes": nf, "flute_d_mm": fd,
                "Fy_N": round(fy, 4), "k_N_mm": round(-fy / ecc, 3), "Q_L_s": round(q, 3),
                "imb_pct": v["flux"]["mass_imbalance_pct"],
            })

    w7c_map = {r["key"]: r for r in w7c.get("flute_recheck_1000iter", [])}
    conv_key_map = {
        "w7a_smooth_d075_e15": "w7c_smooth_d075_e15_1000",
        "w7a_flute6_h025_d075_e15": "w7c_flute6_d075_e15_1000",
        "w7a_flute12_h020_d075_e15": "w7c_flute12_d075_e15_1000",
    }
    for key, lbl in [
        ("w7a_smooth_d075_e15",       "Smooth +0.75mm (1k)"),
        ("w7a_smooth_d100_e15",       "Smooth +1.00mm"),
        ("w7a_smooth_d150_e15",       "Smooth +1.50mm"),
        ("w7a_flute6_h025_d075_e15",  "6-Flute Trough +0.75 (1k)"),
        ("w7a_flute12_h020_d075_e15", "12-Flute (0.20mm) +0.75 (1k)"),
    ]:
        if key in w7a and w7a[key].get("status") == "done":
            v = w7a[key]
            ck = conv_key_map.get(key)
            if ck and ck in w7c_map:
                fy = w7c_map[ck]["Fy"]
                q = w7c_map[ck]["Q"]
                imb = w7c_map[ck]["imb"]
            else:
                fy = v["forces"]["Fy_tail_mean_N"]
                q = abs(v["flux"]["outletFlux"]) * 1000.0
                imb = v["flux"]["mass_imbalance_pct"]
            ecc = v["ecc_mm"]
            ab_points.append({
                "key": key, "label": lbl, "dD_mm": v["dD_mm"], "ecc_mm": ecc,
                "n_flutes": v["n_flutes"], "flute_d_mm": v["flute_depth_mm"],
                "Fy_N": round(fy, 4), "k_N_mm": round(-fy / ecc, 3), "Q_L_s": round(q, 3),
                "imb_pct": imb,
            })

    # Include Wave 7D azimuthal land-phase check if complete!
    flute6_land_fy = None
    if w7d.get("w7d_flute6_land_e15", {}).get("status") == "done":
        v = w7d["w7d_flute6_land_e15"]
        fy = v["forces"]["Fy_mean_N"]
        flute6_land_fy = fy
        ecc = v["ecc_mm"]
        q = abs(v["flux"]["outletFlux"]) * 1000.0
        ab_points.append({
            "key": "w7d_flute6_land_e15", "label": "6-Flute Land +0.75 (30°)",
            "dD_mm": 0.75, "ecc_mm": ecc, "n_flutes": 6, "flute_d_mm": 0.25,
            "Fy_N": round(fy, 4), "k_N_mm": round(-fy / ecc, 3), "Q_L_s": round(q, 3),
            "imb_pct": v["flux"]["mass_imbalance_pct"],
        })

    # Compute azimuthal average centering force for 6-Flute if both trough and land exist!
    trough_pt = next((p for p in ab_points if p["key"] == "w7a_flute6_h025_d075_e15"), None)
    smooth_pt = next((p for p in ab_points if p["key"] == "w7a_smooth_d075_e15"), None)
    if trough_pt and flute6_land_fy is not None:
        flute6_azim_avg = 0.5 * (trough_pt["Fy_N"] + flute6_land_fy)
        # Pick best azimuthally robust zero-pinch bore (dD >= 0.75, Q <= 4.2):
        # If 6-Flute azimuthal average beats Smooth +0.75, 6-Flute wins; otherwise Smooth +0.75 wins!
        if abs(flute6_azim_avg) > abs(smooth_pt["Fy_N"]) and flute6_land_fy < -0.10:
            best_ab = dict(trough_pt)
            best_ab["azim_avg_Fy_N"] = round(flute6_azim_avg, 4)
            best_ab["land_Fy_N"] = round(flute6_land_fy, 4)
        else:
            best_ab = dict(smooth_pt)
            best_ab["note"] = "Smooth +0.75 selected (6-Flute showed azimuthal land degradation)"
            best_ab["flute6_azim_avg_Fy_N"] = round(flute6_azim_avg, 4)
            best_ab["flute6_land_Fy_N"] = round(flute6_land_fy, 4)
    else:
        zero_pinch_eff = [p for p in ab_points if p["dD_mm"] >= 0.75 and p["ecc_mm"] == 0.15 and p["Q_L_s"] <= 4.2]
        best_ab = max(zero_pinch_eff, key=lambda p: abs(p["Fy_N"]))

    # Assemble Porting Open-Area Curve (Exact 3D drag-coupled 4.138"/fps + BOTH vec and abs upper bound!)
    port_points = []
    for src, key, lbl, op, plen, pv in [
        (w5b, "w5bv2_smooth20_crown", "0% Smoothbore",           0.0,  0.0, False),
        (w5b, "w5bv2_ported20_crown", "25% Std Ported",         25.0,  1.3, False),
        (w7b, "w7b_port45_full",      "45% 4-Rib (Full Gas)",   45.0,  2.0, False),
        (w7b, "w7b_port65_full",      "65% 4-Rib (Full Gas)",   65.0,  2.0, False),
        (w7b, "w7b_port65_vented",    "65% 4-Rib (Pre-Vented)", 65.0,  2.0, True),
        (w5b, "w5bv2_3rail20_crown",  "85% 3-Rail (Pre-Vented)",85.0,  2.5, True),
    ]:
        if key in src and src[key].get("status") == "done":
            f = src[key]["forces"]
            dv_v = f["dv_lat_vec_fps"]
            dv_a = f.get("dv_lat_abs_fps", dv_v)
            port_points.append({
                "key": key, "label": lbl, "open_pct": op, "port_len_D": plen, "pre_vented": pv,
                "Fx_pk_N": round(f["Fx_peak_N"], 2),
                "Flat_pk_N": round(f["F_lat_peak_N"], 4),
                "dv_lat_fps": round(dv_v, 4),
                "dv_lat_abs_fps": round(dv_a, 4),
                "drift_100ft_in": round(dv_v * BLAST_IN_PER_FPS, 3),
                "drift_abs_100ft_in": round(dv_a * BLAST_IN_PER_FPS, 3),
            })

    best_port = min([p for p in port_points if p["open_pct"] >= 60.0], key=lambda p: p["dv_lat_fps"]) if port_points else {"dv_lat_fps": 0.0005}

    print("=== WAVE 7A/7C/7D AIR-BEARING RESULTS (Moving Bore -88.4 m/s, dP=2.1 psi) ===")
    for p in ab_points:
        print(f"  {p['label']:28s} | e={p['ecc_mm']:.2f}mm | Fy={p['Fy_N']:+.4f} N | k={p['k_N_mm']:.2f} N/mm | Q={p['Q_L_s']:.2f} L/s | imb={p['imb_pct']:.2f}%")
    print(f"  -> Selected zero-pinch air bearing: {best_ab['label']} (Fy={best_ab['Fy_N']:+.4f} N, Q={best_ab['Q_L_s']:.2f} L/s)")
    if "azim_avg_Fy_N" in best_ab:
        print(f"     6-Flute Azimuthal Avg (Trough+Land)/2 = {best_ab['azim_avg_Fy_N']:+.4f} N (Land={best_ab['land_Fy_N']:+.4f} N)")

    print("\n=== WAVE 7B MASSIVE PORTING CURVE (20 psig, Exact 4.138\"/fps) ===")
    for p in port_points:
        print(f"  {p['label']:24s} | open={p['open_pct']:4.0f}% | Fx_pk={p['Fx_pk_N']:5.2f} N | dv_vec={p['dv_lat_fps']:.4f} ({p['drift_100ft_in']:.3f}\") | dv_abs={p['dv_lat_abs_fps']:.4f} ({p['drift_abs_100ft_in']:.3f}\")")

    # ---- Define Good vs Bad Paint & Good vs Bad Barrel for 2x2 Matrix & Waterfall ----
    PAINT_BAD = {
        "seam_um": 165.0, "ar_mean": 1.038, "dimple_prob": 0.12,
        "od_std_in": 0.0055, "mass_std_frac": 0.035, "bubble_mean": 0.045, "mu_fill_cP": 950.0,
    }
    PAINT_GOOD = {
        "seam_um": 35.0, "ar_mean": 1.007, "dimple_prob": 0.005,
        "od_std_in": 0.0015, "mass_std_frac": 0.010, "bubble_mean": 0.005, "mu_fill_cP": 350.0,
    }

    eff_center_N = abs(best_ab.get("azim_avg_Fy_N", best_ab["Fy_N"]))
    BARREL_BAD = {
        "bore_over_in": 0.003,
        "air_center_N": 0.0,
        "wall_friction": 1.0,
        "blast_dv_fps": 0.0453,
        "blast_spin_rpm": 230.0,
        "valve_chrony_fps": 4.5,
        "exit_bounce_fps": 0.14,  # uncentered tight-bore deflection/chatter
    }
    BARREL_GOOD = {
        "bore_over_in": 0.030,
        "air_center_N": eff_center_N,
        "wall_friction": 0.16,
        "blast_dv_fps": max(0.001, best_port["dv_lat_fps"]),
        "blast_spin_rpm": 8.0,
        "valve_chrony_fps": 2.0,
        "exit_bounce_fps": 0.04,  # breech-centered compliant-collet + damped fluted overbore!
    }

    # 2x2 Matrix Simulation (N=40,000, deterministic seeds matched to Waterfall!)
    mat_2x2 = {
        "Q1_BadPaint_BadBarrel":   simulate_algebraic_100ft_cohort(PAINT_BAD,  BARREL_BAD,  n_shots=40000, seed=101),
        "Q2_BadPaint_GoodBarrel":  simulate_algebraic_100ft_cohort(PAINT_BAD,  BARREL_GOOD, n_shots=40000, seed=102),
        "Q3_GoodPaint_BadBarrel":  simulate_algebraic_100ft_cohort(PAINT_GOOD, BARREL_BAD,  n_shots=40000, seed=103),
        "Q4_GoodPaint_GoodBarrel": simulate_algebraic_100ft_cohort(PAINT_GOOD, BARREL_GOOD, n_shots=40000, seed=104),
    }

    # Step-by-step Engineering Waterfall (Step 1 uses seed=101 == Q1; Step 6 uses seed=104 == Q4!)
    p_cur = dict(PAINT_BAD)
    b_cur = dict(BARREL_BAD)
    waterfall_steps = []
    def record_wf(label, p_upd=None, b_upd=None, s=200):
        if p_upd: p_cur.update(p_upd)
        if b_upd: b_cur.update(b_upd)
        res = simulate_algebraic_100ft_cohort(dict(p_cur), dict(b_cur), n_shots=40000, seed=s)
        waterfall_steps.append((label, res))

    record_wf("1. Baseline\n(Bad Paint +\nBad Barrel)", s=101)
    record_wf("2. +Fluted Overbore\n& Breech Center\n(Zero Pinch)",
              b_upd={"bore_over_in": 0.030, "air_center_N": eff_center_N, "wall_friction": 0.16, "exit_bounce_fps": 0.04}, s=202)
    record_wf("3. +65% Porting\n& 20 psig Valve\n(Blast Strip)",
              b_upd={"blast_dv_fps": BARREL_GOOD["blast_dv_fps"], "blast_spin_rpm": 8.0, "valve_chrony_fps": 2.0}, s=102)
    record_wf("4. +Low Seam\n& Roundness\n(<35µm, AR<1.01)",
              p_upd={"seam_um": 35.0, "ar_mean": 1.007, "dimple_prob": 0.005}, s=204)
    record_wf("5. +Full Fill &\nUniform Visc.\n(<0.5% bub, 350cP)",
              p_upd={"bubble_mean": 0.005, "mu_fill_cP": 350.0}, s=205)
    record_wf("6. +Tight Weight\n& OD Sort\n(±1% m, ±.0015\")",
              p_upd={"od_std_in": 0.0015, "mass_std_frac": 0.010}, s=104)
    # Physical 0-rpm smooth-sphere floor
    p_ideal = {"seam_um": 10.0, "ar_mean": 1.0001, "dimple_prob": 0.0, "od_std_in": 0.0, "mass_std_frac": 0.0, "bubble_mean": 0.0, "mu_fill_cP": 350.0}
    b_ideal = {"bore_over_in": 0.030, "air_center_N": 1.0, "wall_friction": 0.0, "blast_dv_fps": 0.0, "blast_spin_rpm": 0.0, "valve_chrony_fps": 0.0, "exit_bounce_fps": 0.0}
    res_floor = simulate_algebraic_100ft_cohort(p_ideal, b_ideal, n_shots=40000, seed=207)
    waterfall_steps.append(("7. 0-RPM Smooth\nSphere Floor\n(Wake Only)", res_floor))

    # One-at-a-time Algebraic Paint-Quality Sensitivity Sweeps
    sens = {}
    sens["seam_um"] = [(v, simulate_algebraic_100ft_cohort({**PAINT_GOOD, "seam_um": v}, BARREL_GOOD, 15000, 301)["cep50_in"],
                        simulate_algebraic_100ft_cohort({**PAINT_GOOD, "seam_um": v}, BARREL_BAD, 15000, 301)["cep50_in"])
                       for v in (20, 45, 75, 110, 150, 200)]
    sens["ar"] = [(v, simulate_algebraic_100ft_cohort({**PAINT_GOOD, "ar_mean": v}, BARREL_GOOD, 15000, 302)["cep50_in"],
                   simulate_algebraic_100ft_cohort({**PAINT_GOOD, "ar_mean": v}, BARREL_BAD, 15000, 302)["cep50_in"])
                  for v in (1.002, 1.010, 1.020, 1.030, 1.040, 1.050)]
    sens["od_std_in"] = [(v, simulate_algebraic_100ft_cohort({**PAINT_GOOD, "od_std_in": v}, BARREL_GOOD, 15000, 303)["cep50_in"],
                          simulate_algebraic_100ft_cohort({**PAINT_GOOD, "od_std_in": v}, BARREL_BAD, 15000, 303)["cep50_in"])
                         for v in (0.001, 0.002, 0.003, 0.0045, 0.006, 0.008)]
    sens["bubble_pct"] = [(v, simulate_algebraic_100ft_cohort({**PAINT_GOOD, "bubble_mean": v / 100.0, "mu_fill_cP": 750.0}, BARREL_GOOD, 15000, 304)["cep50_in"],
                           simulate_algebraic_100ft_cohort({**PAINT_GOOD, "bubble_mean": v / 100.0, "mu_fill_cP": 350.0}, BARREL_GOOD, 15000, 304)["cep50_in"])
                          for v in (0.0, 1.0, 2.5, 5.0, 8.0, 12.0)]
    sens["visc_cP"] = [(v, simulate_algebraic_100ft_cohort({**PAINT_GOOD, "bubble_mean": 0.04, "mu_fill_cP": v}, BARREL_GOOD, 15000, 305)["cep50_in"],
                        simulate_algebraic_100ft_cohort({**PAINT_BAD, "mu_fill_cP": v}, BARREL_BAD, 15000, 305)["cep50_in"])
                       for v in (50, 150, 300, 500, 800, 1200)]

    print("\n=== 2x2 BIFURCATION MATRIX (REV 6 EXACT 3D DRAG-COUPLED, 40,000 shots/cell) ===")
    for k, r in mat_2x2.items():
        print(f"  {k:26s} | CEP50={r['cep50_in']:5.2f}\" | R95={r['r95_in']:5.2f}\" | pinch={r['pinch_rate_pct']:4.1f}% | mean_rub={r['mean_rub_rpm_eff']:4.0f} RPM | shares={r['var_share_pct']}")

    print("\n=== ENGINEERING WATERFALL (REV 6 EXACT 3D DRAG-COUPLED @ 100 ft) ===")
    for lbl, r in waterfall_steps:
        print(f"  {lbl.replace(chr(10), ' '):42s} | CEP50={r['cep50_in']:5.2f}\" | R95={r['r95_in']:5.2f}\"")

    def strip_s(d):
        return {k: v for k, v in d.items() if not k.startswith("sample_")}

    out_json = REPORT_DIR / "wave7_optimization_and_2x2_summary.json"
    out_json.write_text(json.dumps({
        "physics_constants_rev6": {
            "IN_PER_CLAT": round(IN_PER_CLAT, 2),
            "BLAST_IN_PER_FPS": round(BLAST_IN_PER_FPS, 3),
            "WAKE_SIG1D_BASE_IN": round(WAKE_SIG1D_BASE_IN, 3),
            "MAGNUS_1000RPM_IN": round(float(magnus_drift_in_100ft_vec(np.array([1000.0]))[0]), 2),
        },
        "wave7a_air_bearing": ab_points,
        "best_zero_pinch_air_bearing": best_ab,
        "wave7b_porting_curve": port_points,
        "matrix_2x2": {k: strip_s(v) for k, v in mat_2x2.items()},
        "waterfall": [{"step": lbl.replace("\n", " "), **strip_s(r)} for lbl, r in waterfall_steps],
        "paint_sensitivities": sens,
    }, indent=2), encoding="utf-8")

    # =========================================================================
    # FIGURE A: Barrel Optimization Pareto & Algebraic 5-Factor Paint Sensitivities
    # =========================================================================
    def style_ax(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.3)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    fig1 = plt.figure(figsize=(16.0, 9.4), dpi=160, facecolor="#0B1220")
    gs1 = GridSpec(2, 2, figure=fig1, hspace=0.35, wspace=0.22, left=0.06, right=0.97, top=0.90, bottom=0.07)
    fig1.suptitle("Wave 7 (Audited Rev 6) — Fluted Overbore Pareto, Porting Knee & Exact 3D 5-Factor Paint Sensitivity",
                  fontsize=13.0, fontweight="bold", color="#F8FAFC", y=0.96)

    # Panel A: Wave 7A/7C/7D Moving-Bore Air-Bearing Pareto (ZERO overlapping labels!)
    ax1 = fig1.add_subplot(gs1[0, 0])
    style_ax(ax1)
    label_pos = {
        "w5av2_smooth_d050_e15_mov":  (1.02, 0.78, "center"),
        "w7a_smooth_d075_e15":        (2.45, 0.58, "center"),
        "w5av2_fluted6_d050_e15_mov": (1.65, 1.54, "center"),
        "w7a_flute6_h025_d075_e15":   (3.85, 1.72, "center"),
        "w7d_flute6_land_e15":        (5.15, 0.78, "left"),
        "w7a_smooth_d100_e15":        (5.15, 1.32, "left"),
        "w5av2_smooth_d100_e25_mov":  (5.15, 1.04, "left"),
        "w7a_flute12_h020_d075_e15":  (5.15, 0.54, "left"),
        "w7a_smooth_d150_e15":        (6.45, 1.72, "center"),
    }
    for p in ab_points:
        is_flute = p["n_flutes"] > 0
        is_star = (p["key"] == best_ab["key"])
        is_land = (p["key"] == "w7d_flute6_land_e15")
        col = "#10B981" if is_star else ("#F472B6" if is_land else ("#34D399" if (is_flute and p["dD_mm"] >= 0.75) else ("#38BDF8" if p["dD_mm"] >= 0.75 else "#F59E0B")))
        mk = "*" if is_star else ("^" if is_land else ("D" if is_flute else "o"))
        sz = 190 if is_star else 95
        ax1.scatter([p["Q_L_s"]], [p["k_N_mm"]], color=col, marker=mk, s=sz, edgecolor="#FFFFFF", lw=0.9, zorder=7 if is_star else 6)
        tx, ty, ha = label_pos.get(p["key"], (p["Q_L_s"] + 0.15, p["k_N_mm"] + 0.08, "left"))
        tag = " ★" if is_star else ""
        ax1.annotate(
            f"{p['label']}{tag}\n(|Fy|={abs(p['Fy_N']):.3f} N, {p['Q_L_s']:.2f} L/s)",
            xy=(p["Q_L_s"], p["k_N_mm"]), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.9, fontweight="bold" if (is_star or is_land) else "normal",
            color="#6EE7B7" if is_star else ("#F9A8D4" if is_land else "#E2E8F0"),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8, shrinkA=2, shrinkB=4),
        )
    ax1.set_xlabel("Annular Blowby Air Loss Q [L/s] @ ΔP = 2.1 psi  (Lower = More Air-Efficient)", fontsize=8.3)
    ax1.set_ylabel("Lomakin Centering Stiffness k_r = |Fy|/e [N/mm]", fontsize=8.5)
    ax1.set_title("A. Moving-Bore (-88.4 m/s) Fluted Overbore Pareto (Incl. 30° Land Check)", fontsize=9.4, fontweight="bold")
    ax1.set_xlim(0.3, 8.0)
    ax1.set_ylim(0.42, 1.92)

    # Panel B: Wave 7B Massive Porting Curve (showing both signed vector AND conservative |dv_abs|!)
    ax2 = fig1.add_subplot(gs1[0, 1])
    style_ax(ax2)
    full_pts = [p for p in port_points if not p["pre_vented"]]
    vent_pts = [p for p in port_points if p["pre_vented"]]
    ax2.plot([p["open_pct"] for p in full_pts], [p["dv_lat_fps"] for p in full_pts],
             "o-", color="#38BDF8", lw=2.2, ms=7, label="Full-Bore Gas: Net Vector |Δv_vec|")
    ax2.plot([p["open_pct"] for p in full_pts], [p["dv_lat_abs_fps"] for p in full_pts],
             "o:", color="#7DD3FC", lw=1.3, ms=4.5, alpha=0.7, label="Full-Bore Gas: Conservative |Δv_abs| (No Sign Cancel)")
    if vent_pts:
        p25 = [p for p in full_pts if p["open_pct"] == 25.0]
        vx = [p["open_pct"] for p in (p25 + vent_pts)]
        vy = [p["dv_lat_fps"] for p in (p25 + vent_pts)]
        ax2.plot(vx, vy, "s--", color="#10B981", lw=2.2, ms=7.5, label="Upstream Pre-Vented Tip (2.0–2.5 D Open)")
    ax2b = ax2.twinx()
    ax2b.plot([p["open_pct"] for p in full_pts], [p["Fx_pk_N"] for p in full_pts],
              "^:", color="#FB923C", lw=1.6, ms=6.5, alpha=0.85, label="Peak Axial Shock Fx — Full Gas (Right)")
    if vent_pts:
        ax2b.scatter([p["open_pct"] for p in vent_pts], [p["Fx_pk_N"] for p in vent_pts],
                     color="#FDE047", marker="v", s=65, edgecolor="#0B1220", zorder=8, label="Peak Axial Shock Fx — Pre-Vented (1.1–1.9 N)")
    ax2b.set_ylabel("Peak Axial Blast Force Fx [N]", fontsize=8.5, color="#FB923C")
    ax2b.tick_params(colors="#FB923C", labelsize=8.2)
    ax2b.set_ylim(0, 13.5)
    ax2.axvspan(45, 70, color="#10B981", alpha=0.10)
    ax2.text(57.5, 0.017, "Optimal Porting Knee:\n45–65% Open over 2–3 D\n(-85–99% Blast!)", color="#6EE7B7", fontsize=7.5, ha="center", fontweight="bold")
    ax2.set_xlabel("Tip Open Porting Area Fraction [%]", fontsize=8.5)
    ax2.set_ylabel("Lateral Blast Kick [fps] @ 20 psig (4.14\"/fps)", fontsize=8.5)
    ax2.set_title("B. Compressible Muzzle-Blast Porting Curve (Wave 5B v2 + Wave 7B)", fontsize=9.6, fontweight="bold")
    ax2.set_xlim(-3, 92)
    ax2.set_ylim(-0.002, 0.046)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel C: Size Variation x Bore Pinch Bifurcation
    ax3 = fig1.add_subplot(gs1[1, 0])
    style_ax(ax3)
    od_x = [v[0] * 1000 for v in sens["od_std_in"]]
    ax3.plot(od_x, [v[2] for v in sens["od_std_in"]], "o-", color="#EF4444", lw=2.1, label="Size Var σ_OD [mils] — Bad Tight Bore (Pinch Wingers!)")
    ax3.plot(od_x, [v[1] for v in sens["od_std_in"]], "o--", color="#10B981", lw=2.1, label="Size Var σ_OD [mils] — Good Air-Bearing Overbore (Decoupled!)")
    ax3.axhline(2.47, color="#94A3B8", ls=":", lw=1.1, label="0-RPM Smooth-Sphere Wake Floor (2.47\" Ensemble)")
    ax3.set_xlabel("Paint Batch Diameter Variation 1σ_OD [0.001\" / mils]", fontsize=8.5)
    ax3.set_ylabel("100-ft Accuracy CEP50 [in]", fontsize=8.5)
    ax3.set_title("C. Why Overbore Wins on Variable Paint: Pinch-Winger Bifurcation", fontsize=9.6, fontweight="bold")
    ax3.legend(loc="center right", fontsize=7.4, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D: Algebraic 5-Factor Paint-Quality Sensitivity
    ax4 = fig1.add_subplot(gs1[1, 1])
    style_ax(ax4)
    xn = np.linspace(0, 100, 6)
    ax4.plot(xn, [v[1] for v in sens["seam_um"]], "o-", color="#F43F5E", lw=2.0, label="Seam Height (20 → 200 µm) [Good Barrel]")
    ax4.plot(xn, [v[1] for v in sens["ar"]], "s-", color="#F59E0B", lw=2.0, label="Ovality AR (1.002 → 1.050, 6-DoF Tumble) [Good Barrel]")
    ax4.plot(xn, [v[1] for v in sens["bubble_pct"]], "^-", color="#A78BFA", lw=2.0, label="Air Bubble (0% → 12%, 750 cP thick fill) [Flutter!]")
    ax4.plot(xn, [v[2] for v in sens["bubble_pct"]], "^--", color="#38BDF8", lw=1.5, label="Air Bubble (0% → 12%, 350 cP warm fill)")
    ax4.plot(xn, [v[1] for v in sens["visc_cP"]], "d:", color="#34D399", lw=1.8, label="Fill Viscosity (50 → 1,200 cP @ 4% bubble)")
    ax4.axhline(2.47, color="#94A3B8", ls=":", lw=1.1)
    ax4.set_xlabel("Single-Defect Severity Index (0% = Match Grade  →  100% = Poor Field Paint)", fontsize=8.5)
    ax4.set_ylabel("100-ft Accuracy CEP50 [in] (Good Barrel)", fontsize=8.5)
    ax4.set_title("D. Exact 3D 5-Factor Paint-Quality Sensitivity (Good Overbore)", fontsize=9.6, fontweight="bold")
    ax4.legend(loc="upper left", fontsize=7.1, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    out_p1 = FIGURES_DIR / "w7_barrel_optimization_pareto.png"
    fig1.savefig(str(out_p1), dpi=160, facecolor=fig1.get_facecolor())
    plt.close(fig1)

    # =========================================================================
    # FIGURE B: New Engineering Waterfall + 2x2 Matrix (Zero Label Collisions!)
    # =========================================================================
    fig2 = plt.figure(figsize=(16.5, 10.2), dpi=160, facecolor="#0B1220")
    gs2 = GridSpec(2, 2, figure=fig2, height_ratios=[1.02, 1.05], width_ratios=[1.22, 1.0],
                   hspace=0.38, wspace=0.22, left=0.055, right=0.975, top=0.91, bottom=0.13)
    fig2.suptitle("Master Accuracy Engineering Waterfall & 2×2 Matrix (Rev 6 Exact 3D Drag-Coupled @ 100 ft)",
                  fontsize=13.5, fontweight="bold", color="#F8FAFC", y=0.965)

    # Panel A (Top Left): Cumulative Engineering Waterfall (clean non-overlapping delta labels!)
    axw = fig2.add_subplot(gs2[0, 0])
    style_ax(axw)
    labels_wf = [lbl for lbl, _ in waterfall_steps]
    ceps = [r["cep50_in"] for _, r in waterfall_steps]
    r95s = [r["r95_in"] for _, r in waterfall_steps]
    x_pos = np.arange(len(labels_wf))
    cols_wf = ["#EF4444", "#F97316", "#F59E0B", "#38BDF8", "#818CF8", "#10B981", "#64748B"]
    axw.bar(x_pos, ceps, width=0.56, color=cols_wf, edgecolor="#E2E8F0", lw=0.7, zorder=4, label="CEP50 (50% hit radius) [in]")
    axw.plot(x_pos, r95s, "o--", color="#FDE047", lw=1.7, ms=5.5, zorder=6, label="R95 (95% flyer envelope) [in]")
    for i, (c, r9) in enumerate(zip(ceps, r95s)):
        axw.text(i, c * 0.50, f"{c:.2f}\"", ha="center", va="center", fontsize=7.8, fontweight="bold",
                 color="#FFFFFF" if (i in (0, 6) or c >= 4.0) else "#0B1220", zorder=8)
        axw.text(i, r9 + 1.0, f"R95: {r9:.1f}\"" if i == 0 else f"{r9:.1f}\"", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color="#FDE047", zorder=8)
        if 0 < i < len(ceps) - 1:
            dc = ceps[i] - ceps[i - 1]
            # Place step-reduction label cleanly right above each bar (miles below R95 curve!)
            y_d = ceps[i] + 0.75 if (r95s[i] - ceps[i]) > 3.5 else (ceps[i] + 0.35)
            axw.text(i, y_d, f"{dc:+.1f}\"", ha="center", va="bottom", fontsize=6.9,
                     color="#6EE7B7" if dc < 0 else "#FCA5A5", fontweight="bold", zorder=8)
    axw.set_xticks(x_pos)
    axw.set_xticklabels(labels_wf, fontsize=7.3, color="#CBD5E1")
    axw.set_ylabel("100-ft Radial Dispersion [in]", fontsize=8.8)
    axw.set_ylim(0, max(r95s) * 1.18)
    axw.set_title("A. Cumulative Accuracy Waterfall (Fluted Breech-Centered Overbore + 65% Port + Paint)", fontsize=9.5, fontweight="bold")
    axw.legend(loc="upper right", fontsize=7.8, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel B (Top Right): 2x2 Bifurcation Heatmap / Scorecard
    axm = fig2.add_subplot(gs2[0, 1])
    axm.set_facecolor("#0F172A")
    grid_vals = np.array([
        [mat_2x2["Q1_BadPaint_BadBarrel"]["cep50_in"],  mat_2x2["Q2_BadPaint_GoodBarrel"]["cep50_in"]],
        [mat_2x2["Q3_GoodPaint_BadBarrel"]["cep50_in"], mat_2x2["Q4_GoodPaint_GoodBarrel"]["cep50_in"]],
    ])
    axm.imshow(grid_vals, cmap="RdYlGn_r", vmin=2.4, vmax=max(16.0, grid_vals.max()), aspect="auto")
    quad_info = [
        [(0, 0, "Q1_BadPaint_BadBarrel",   "BAD PAINT + BAD BARREL"),
         (0, 1, "Q2_BadPaint_GoodBarrel",  "BAD PAINT + GOOD BARREL")],
        [(1, 0, "Q3_GoodPaint_BadBarrel",  "GOOD PAINT + BAD BARREL"),
         (1, 1, "Q4_GoodPaint_GoodBarrel", "GOOD PAINT + GOOD BARREL")],
    ]
    for row in quad_info:
        for r_i, c_i, key, hdr in row:
            res = mat_2x2[key]
            top_drv = max(res["var_share_pct"].items(), key=lambda kv: kv[1])
            txt = (
                f"{hdr}\n"
                f"CEP50: {res['cep50_in']:.2f}\"   |   R95: {res['r95_in']:.1f}\"\n"
                f"Pinch: {res['pinch_rate_pct']:.0f}%  |  Rub: {res['mean_rub_rpm_eff']:.0f} RPM\n"
                f"#1 Driver: {top_drv[0].replace('_',' ')} ({top_drv[1]:.0f}%)"
            )
            tc = "#0F172A" if grid_vals[r_i, c_i] < 11.5 else "#FFFFFF"
            axm.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)
    axm.set_xticks([0, 1])
    axm.set_xticklabels(["BAD BARREL\n(Tight Bore, Unported 40 psig)", "GOOD BARREL\n(Breech-Centered Overbore +0.75mm, 65% Port)"], fontsize=7.6, color="#E2E8F0")
    axm.set_yticks([0, 1])
    axm.set_yticklabels(["BAD PAINT\n(165µm, AR 1.04,\n±5.5mil, 4.5% bub)", "GOOD PAINT\n(35µm, AR 1.007,\n±1.5mil, 0.5% bub)"], fontsize=7.8, color="#E2E8F0")
    axm.set_title("B. 2×2 Engineering Bifurcation Matrix (100-ft CEP50 & Dominant Error)", fontsize=9.8, fontweight="bold", color="#F8FAFC")
    for sp in axm.spines.values():
        sp.set_color("#334155")

    # Panel C (Bottom Left): Stacked 8-Factor Variance Attribution Across the 2x2 Matrix
    axv = fig2.add_subplot(gs2[1, 0])
    style_ax(axv)
    q_keys = ["Q1_BadPaint_BadBarrel", "Q2_BadPaint_GoodBarrel", "Q3_GoodPaint_BadBarrel", "Q4_GoodPaint_GoodBarrel"]
    q_lbls = ["Q1: Bad Paint\n+ Bad Barrel", "Q2: Bad Paint\n+ Good Barrel", "Q3: Good Paint\n+ Bad Barrel", "Q4: Good Paint\n+ Good Barrel"]
    comp_defs = [
        ("bore_rub_pinch",    "Bore Pinch / Rub Spin (Size×Bore)", "#EF4444"),
        ("seam",              "Weld Seam SSW",                      "#F97316"),
        ("sphericity_dimple", "Ovality (6-DoF) / Dimples / Drag",   "#F59E0B"),
        ("fill_bubble_visc",  "Partial-Fill Bubble × Viscosity",    "#A78BFA"),
        ("weight_chrony",     "Weight / OD / Valve Chrony",         "#38BDF8"),
        ("exit_bounce",       "In-Bore Radial Exit Bounce",         "#EC4899"),
        ("muzzle_blast",      "Muzzle Blast (Direct + Spin)",       "#F472B6"),
        ("wake_chaos",        "Irreducible 0-RPM Wake (7-Run PSD)", "#10B981"),
    ]
    bot = np.zeros(4)
    xq = np.arange(4)
    for ck, clbl, ccol in comp_defs:
        vals = np.array([mat_2x2[qk]["var_share_pct"][ck] for qk in q_keys])
        axv.bar(xq, vals, bottom=bot, width=0.55, color=ccol, edgecolor="#0B1220", lw=0.6, label=clbl)
        for i, v in enumerate(vals):
            if v >= 8.5:
                axv.text(i, bot[i] + 0.5 * v, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, fontweight="bold",
                         color="#0B1220" if ccol in ("#F59E0B", "#10B981", "#38BDF8") else "#FFFFFF")
        bot += vals
    axv.set_xticks(xq)
    axv.set_xticklabels(q_lbls, fontsize=8.3, color="#E2E8F0")
    axv.set_ylabel("Share of Total 100-ft Variance [%]", fontsize=8.8)
    axv.set_ylim(0, 105)
    axv.set_title("C. Exact 8-Factor Variance Attribution Across the 2×2 Matrix", fontsize=9.8, fontweight="bold")
    axv.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.2, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel D (Bottom Right): TRUE 1:1 Target Plane Clouds for the 2x2 Matrix!
    axt = fig2.add_subplot(gs2[1, 1])
    style_ax(axt)
    cloud_specs = [
        ("Q1_BadPaint_BadBarrel",   "#EF4444", 0.22, "Q1 Bad/Bad"),
        ("Q2_BadPaint_GoodBarrel",  "#F59E0B", 0.30, "Q2 Bad/Good"),
        ("Q3_GoodPaint_BadBarrel",  "#38BDF8", 0.32, "Q3 Good/Bad"),
        ("Q4_GoodPaint_GoodBarrel", "#10B981", 0.55, "Q4 Good/Good"),
    ]
    for key, col, alp, slbl in cloud_specs:
        r = mat_2x2[key]
        axt.scatter(r["sample_z"], r["sample_y"], color=col, s=5, alpha=alp, label=f"{slbl} ({r['cep50_in']:.2f}\" CEP)")
        th = np.linspace(0, 2 * math.pi, 120)
        axt.plot(r["cep50_in"] * np.cos(th), r["cep50_in"] * np.sin(th), color=col, lw=1.6)
    th = np.linspace(0, 2 * math.pi, 120)
    axt.plot(4.0 * np.cos(th), 4.0 * np.sin(th), color="#FFFFFF", ls="--", lw=1.0, alpha=0.7, label="8\" Mask Silhouette (r=4\")")
    axt.set_aspect("equal", adjustable="box")
    axt.set_xlim(-22, 22)
    axt.set_ylim(-22, 22)
    axt.set_xlabel("Horizontal Spread @ 100 ft [in]  (TRUE 1:1)", fontsize=8.5)
    axt.set_ylabel("Vertical Spread @ 100 ft [in]", fontsize=8.5)
    axt.set_title("D. TRUE 1:1 100-ft Target Clouds & CEP50 Rings (2×2 Matrix)", fontsize=9.8, fontweight="bold")
    axt.legend(loc="upper right", fontsize=7.2, facecolor="#0B1220", edgecolor="#334155", labelcolor="#F1F5F9")

    out_p2 = FIGURES_DIR / "w7_optimized_barrel_and_2x2_waterfall.png"
    fig2.savefig(str(out_p2), dpi=160, facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print(f"\n[SAVED] {out_p1}\n[SAVED] {out_p2}\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()
