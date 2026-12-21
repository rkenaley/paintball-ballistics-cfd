# paintball-ballistics-cfd

Critically audited 3D CFD & 6-DoF paintball ballistics campaign extending the classic *Have Blue / Automag* technical archive with dual-engine **OpenFOAM v2606** (`64` cases) and **NVIDIA Warp RTX 3060 D3Q27 RR-LBM-LES** (`55` long-horizon cases). Companion internal-ballistics repo: [`rkenaley/paragon-dls-cfd`](https://github.com/rkenaley/paragon-dls-cfd).

> **Status: Complete — Rev 5 (Final Open-Gap Audited Edition).** Full 19-page monograph: [`report/Solving_Paintball_CFD_Monograph.pdf`](report/Solving_Paintball_CFD_Monograph.pdf).

---

## Executive Verdict (Rev 5 — Final Open-Gap Audited Edition)

A forensic audit of Rev 1 exposed **seven numerical and modeling defects** (a porous-ball boundary condition in Wave 5B muzzle blast, unconverged stationary-bore runs in Wave 5A air bearing, a **4.2×** wake-wandering inflation in Wave 1/6, invented `4,000 RPM` random rub inputs in Wave 6, a `D = 38` vs. `D = 44` blockage kink on two Wave 3 points, `y+ = 8–11` prism collapse on Wave 2 seams, and frozen-geometry rotation in Wave 4). After repairing the broken physics via **15 Rev 2 re-runs**, the physically grounded 100-ft accuracy hierarchy is crystal clear:

1. **Paint quality (roundness, low seam, full fill) & zero-pinch launch consistency truly are #1 — with an overbore/sabot nuance:** Every `0.010` of steady lateral coefficient $C_\perp$ deflects a `3.0 g` sphere `~10.4"` at `100 ft`. Realistic tournament play (`9.17"` CEP50, `21.1"` R95) is ~89% driven by **paint geometry defects (`18.5%`) + random bore-contact Magnus spin (`70.8%`)**. Crucially, real paint OD variance (`±0.004–0.008"`) turns tight bore-matching/underboring or static clamping into asymmetric wall-pinch friction ("wingers") that swamp muzzle blast — reconciling RNTLEE's empirical overbore & tissue-paper sabot results with our **Wave 5A v2 self-centering overbore air bearing** (`+1.00 mm` overbore = `-0.262 N`, `8.9×` ball weight, zero dry pinch!) paired with generous porting.
2. **Muzzle blast is real but secondary (`0.3–0.5%` of field/tournament variance):** Zero-transpiration 3D compressible blast runs (`Wave 5B v2`, `Fx(t0) = 0.000 N` at crown emergence `x = +0.60 D, e = 0.15 mm`) prove unported `40 psig` smoothbore blast imparts `0.0453 fps` (`0.27"` direct at 100 ft) and `0 RPM` spin on a smooth sphere — rising to `0.0651 fps` (`0.39"`) and `230 RPM` shell spin (`~1.0"` extra Magnus drift, `~1.1–1.4"` total) on a severe `200 µm`-seamed `AR = 1.03` oblong ball. Conventional 25% porting cuts 20 psig blast kick `-68%` (`0.0312 → 0.0100 fps`), a separated push-cup sabot cuts axial blast `6.7×` (`0.0123 fps`), and an 85%-open 3-rail cage eliminates blast to `0.0000 fps` (`10.4×` lower axial force).
3. **In-bore air bearing (`Wave 5A v2` + `Wave 7C` Open-Gap Audit, `0.001–0.018%` mass balance):** Inspecting raw `U_z0` gap points caught a `0.10 mm` cell pinch on `ΔD = +0.50 mm, e = +0.15 mm` (which had inflated the stationary control to `-1.021 N` / `6.5×`). Fully resolved open-gap runs at `ΔD = +0.75 mm` (`30–43` points/gap, `1,000` iters) establish the **true `2.20×` Couette-shear ratio** (`-0.148 ± 0.003 N` moving vs. `-0.326 ± 0.025 N` stationary) and **flip the flute optimum** to **`6-Flute (0.25 mm deep) on +0.75 mm` (`-0.194 ± 0.008 N`, `6.6 g`, `+30.8%` over smooth!)** vs. `12-Flute` (`-0.088 ± 0.013 N`, `-40.6%` vs. smooth).
4. **Irreducible smooth-sphere wake wandering is only `2.23"–2.34"` CEP50 (`R95 = 4.8"`) at 100 ft — NOT `9.6"`:** Correcting Wave 1/6 to exact Welch zero-frequency PSD $S_{C_\perp}^{(1)}(St \to 0) = 0.01441$ proves that while `38.8 kRPM` axial spin (`Ω*_∥ = 0.40`, uniform `D = 44`: `Cd = 0.4792 [-4.2%]`, `LF = 4.8% [-70.6%]`) genuinely halves wake chaos to `~1.12"` CEP50, its maximum possible gain (`~1.1"`) is **wiped out if spin-axis tilt exceeds `~0.35°`** (`2.0°` tilt jumps CEP50 from `3.20" → 13.48"`!).
5. **Two-regime internal liquid-fill Ekman coupling (`0.000%` conservation error, `50–1,200 cP`):** At `600 cP` and CFD-measured aerodynamic spin-down $\tau_{\text{aero}} = 7.5\text{ s}$, a `4 ms` curved Tippmann Flatline requires `6,844 RPM` (`84.1%` retained) for a 250-ft flat trajectory, whereas an impulsive Empire Apex tip ramp must spin `2.62×` faster at `17,960 RPM` (`32.0%` retained) — both operating downrange inside the `2–10 kRPM` knuckleball chaos spike.
6. **Rev 3–5 Extensions (Sections 8–9):** Quantifies (a) **partially filled / off-center CoM paintballs** (`2%–25%` air bubble → `20 g` Rayleigh–Taylor inversion, `~1,450 RPM` centrifugal crossover, and **Anti-Magnus Negative-Damping Hopf Flutter** above `e > 0.13 mm` / `~2.5%` stuck bubble); (b) **90°-tilted fastball ("hookshot") bunker-snapshot war trajectories** (`40–120 ft`); (c) **Wave 7A/7B/7C 3D Barrel Optimization & 2×2 Engineering Matrix**: converged **`6 × 0.25 mm` fluted `+0.75 mm` (`+0.030"`) zero-pinch overbore** (`-0.194 ± 0.008 N`, `6.6 g`, `Q = 3.83 L/s`) + `45–65%` open 4-rib porting over the final `2–3 D` (`-97–99%` lateral blast kick, `-84%` axial shock) collapses 100-ft CEP50 across the 2×2 matrix from **`20.4"`** (Bad Paint + Bad Barrel) → **`8.9"`** (Bad Paint + Good Barrel) / **`4.6"`** (Good Paint + Bad Barrel) → **`2.56"`** (Good Paint + Good Barrel, within `0.23"` of the `2.33"` smooth-sphere 0-rpm wake floor); and (d) **Wave 7C Lomakin cutaway diagnostic, nonlinear spring curve `Fy(e)`, and self-centering barrel video**.

---

## Forensic Audit & Two-Tier Verification Ledger

| # | Module | Rev 1 Defect Caught in Audit | Rev 2 Status & Confidence Tier |
| :-: | :--- | :--- | :--- |
| 1 | **Wave 0 OpenFOAM GCI** | Non-monotonic `G1→G2→G3` (`0.358 → 0.378 → 0.245`, `GCI_23 = 28.4%` FAILED); premature WALE transition verified via surface $C_p(\theta)$. | **Tier-2 Bracket:** OpenFOAM WALE retained strictly as a tripped/Inverse-Magnus diagnostic; GPU LBM (`0.64%` GCI) anchors subcritical physics. |
| 2 | **Wave 2 & 4 OF Seams** | Prism layers collapsed `60–74%` on sharp seam ridges (`y+ = 8–11, max 48` with `nut = 0`) + `±0.045` noise floor over `20 t*`. | **Tier-2 Bounded:** SSW peak direction (`+Cs` at `φ = 45–67.5°`) exceeds noise (`~3σ`), but amplitude is wall-unresolved; conservative brackets used in Wave 6 v2. |
| 3 | **Wave 3 GPU (`perp_015`, `par_040`)** | Ran on coarser `D = 38, t* = 170` instead of `D = 44, t* = 200` (`+0.008–0.016 Cd` kink). | **FIXED (Tier-1):** Both re-run on uniform `D = 44, t* = 200` (`perp_015`: `Cd = 0.5084, LF = 6.2%`; `par_040`: `Cd = 0.4792, LF = 4.8%`). |
| 4 | **Wave 4 Defect × Spin** | Static Bouzidi / `rotatingWallVelocity` held seams, dimples & oblongs geometrically frozen. | **Tier-2 Caveat:** Honestly reclassified as a *Frozen-Geometry Swirling-Wall Shear* study; analytical phase-averaging used in Wave 6 v2. |
| 5 | **Wave 5A Air Bearing** | Unconverged `simpleFoam` (`glob cont = 0.22–1.61, cum = -214`), stationary bore, `0–1` gap cells. | **FIXED (Tier-1):** Re-run (`wave5a_v2_status.json`) on `363–414k` 3-prism-layer meshes, `0.00–1.20%` mass balance, moving `-88.4 m/s` bore + stationary control. |
| 6 | **Wave 5B Muzzle Blast** | Catastrophic porous-ball BC (`fixedValue (88.392 0 0)` on static mesh → `Fx(t0) = -3` to `-11.6 N`), merged sabot cup, 3-rail open-air gas init. | **FIXED (Tier-1):** Re-run (`wave5b_v2_status.json`) with rigid `noSlip` ball (`Fx(t0) = 0.000 N`), separate `sabot_cup` patch, crown emergence `+0.60 D`, and `40 psig` oblong+seam blast-spin test. |
| 7 | **Wave 1 & 6 Wake PSD / MC** | `4.2×` wake-drift inflation (`9.60"` vs. `2.23"`), invented `4,000 RPM` rub (`58–73"` CEP50!). | **FIXED (Tier-1):** Exact Welch zero-freq PSD + realistic bore-rub/defect/blast variance attribution (`3.2–16.3"` CEP50 @ 100 ft). |

---

## Repository Layout & Key Artifacts

```text
report/   Solving_Paintball_CFD_Monograph.pdf (19-page Final Open-Gap Audited Rev 5 Monograph)
data/     All audited Rev 2–5 JSON datasets (Waves 0–7C, wave7a/7b/7c optimization, 2×2 matrix & hookshot)
figures/  Publication dashboards (1:1 aspect ratio on spatial plots; Omega* & physical RPM duplicates)
videos/   6 cinema TRUE 1:1 H.264 flow-field renders (vortex/spin + 4-way muzzle blast + Lomakin air bearing)
scripts/  Complete reproducible OpenFOAM v2606, NVIDIA Warp GPU LBM, 2D/6-DoF, hookshot & PDF build pipeline
```

### Cinema TRUE 1:1 Flow Videos (`videos/`)
- [`00_gate0_random_vortex_shedding_preview.mp4`](videos/00_gate0_random_vortex_shedding_preview.mp4) — 0 rpm smooth sphere chaotic wake wandering
- [`01_transverse_spin_lock_o015.mp4`](videos/01_transverse_spin_lock_o015.mp4) — Transverse fastball wake lock (`Ω*_⊥ = 0.15`, `14.6 kRPM`)
- [`02_longitudinal_helix_o040.mp4`](videos/02_longitudinal_helix_o040.mp4) — Axial sweet-spot helical wake stabilization (`Ω*_∥ = 0.40`, `38.8 kRPM`)
- [`03_composite_paintballoid_ar103_seam.mp4`](videos/03_composite_paintballoid_ar103_seam.mp4) — Composite oblong (`AR = 1.03`) + `200 µm` seam asymmetric wake
- [`04_muzzle_blast_4way_20psig.mp4`](videos/04_muzzle_blast_4way_20psig.mp4) — Synchronized 4-way 20 psig compressible muzzle blast (`Smoothbore` vs. `Ported` vs. `3-Rail Open Cage` vs. `Rear Push-Cup Sabot`, `~20,800×` slow motion)
- [`05_lomakin_air_bearing_centering.mp4`](videos/05_lomakin_air_bearing_centering.mp4) — Ball-in-barrel Lomakin self-centering inside a `+0.75 mm` moving-bore overbore (live CFD-interpolated pressure cushion vs. no-cushion wall-slam ghost)
