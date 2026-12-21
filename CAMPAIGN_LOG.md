# Solving Paintball CFD — Chronological Lab Notebook

## 2026-12-18 — Gate 0 Setup, GPU LBM Optimization & Turbulence Model Discovery

### 1. Environment & Dual-Engine Verification
- Created isolated Python 3.12 environment with **NVIDIA Warp 1.20.1** targeting the **RTX 3060 12 GB** (`sm_86`, CUDA Toolkit 13.4 / Driver 13.5).
- Verified all 6 watertight parametric paintballoid STLs (`sphere_smooth`, `seam_100um_phi45`, `step_150um_phi45`, `sphere_dimple`, `oblong_prolate_103`, `composite_paintballoid`) with equivalent-diameter error `<= 0.067%`, plus idealized 3-rail cage and rear push-cup muzzle primitives.

### 2. GPU D3Q27 RR-LBM-LES Solver Breakthrough (`1,112 MLUPS` in `fp32`)
- Removed a spurious `3.0 ×` factor in the Smagorinsky eddy-viscosity relaxation term (`smag_const = 18√2 C_s²` already includes `1/c_s² = 3`).
- Refactored `collide_stream_rr_*` to compute raw 2nd-order moments `m_ab = ∑ f_q c_a c_b` inside the **single** `f_src` global-memory read pass, using the exact identity `Π_ab = m_ab - ρ(u_a u_b + c_s² δ_ab)`.
- Speed jumped from `774.8 MLUPS` → **`1,112.2 MLUPS`** on `448×224×224` (`22.5M` cells, `4.88 GB` VRAM, `fp32`).
- Shifted `fp16s` vs `fp32` parity test agreed to **`0.456%`** on `C_D` (`0.5058` vs `0.5081`), but `fp32` is faster on Ampere (`1,111` vs `1,022 MLUPS`) with zero quantization noise and comfortably fits inside our `7.5 GB` VRAM cap.
- First full `t* = 200` smooth-sphere production calibration (`w0_gpu_smooth_std`):
  - **`C_D = 0.5002`**, `C_y = -0.0029`, `C_z = +0.0009`, **`C_lat,rms = 0.0615`**, **`St_1 = 0.156`**, low-frequency azimuthal wandering fraction (`St < 0.05`) **`= 16.3%`**, stationarity drift **`= 0.39%`**.

### 3. Critical OpenFOAM Finding: `kOmegaSSTDDES` Premature Tripping at `Re = 1.01×10^5`
- First OpenFOAM `G1` run (`w0_of_g1_ddes`, `107,672` cells, `y+_mean = 5.89`, `18.26 min`) returned **`C_D = 0.3604`** — well below the subcritical band (`0.45–0.50`).
- **Root cause:** Standard `kOmegaSSTDDES` treats the attached front boundary layer (`θ = 0–82°`) as fully turbulent even at `Re = 1.01×10^5`, delaying separation and artificially entering a pseudo-supercritical drag dip!
- **Engineering fix:** Upgraded Gate 0's primary OpenFOAM GCI (`G1 → G2 → G3`), compressible `M = 0.258`, and `Ω* = 0.25` Magnus anchor cases to **`WALE` LES** (exact `ν_sgs ∝ y³ → 0` in laminar boundary layers, preserving laminar separation + turbulent wake shedding while solving 2 fewer PDEs!), retaining `w0_of_g1_ddes` and adding `w0_of_g2_sstlm` (`kOmegaSSTLM` transition model) for a textbook 3-way methodology comparison.

### 4. Internal Liquid-Fill Coupling Lesson (`dt_seg` Stability)
- Initial `50 ms` explicit-Euler coupling windows between OpenFOAM's `5°` spherical cavity wedge and the shell inertia oscillated once `dt_seg > τ_E` (`I_fill / I_shell = 2.125`).
- Early segment data (`t = 0.05–50 ms`) was textbook monotonic exponential-Ekman spin-down (`1.000 → 0.330` with `0.000%` angular momentum error!). Capping CFD segments at `dt_seg ≤ 2.5 ms` through `60 ms` with analytical Ekman relaxation beyond `60 ms` guarantees strictly monotonic convergence across `50–1200 cP`.

### 5. OpenFOAM `maxCo = 4.0` Timestep Calibration
- On `G2` (`279k` cells, `maxNonOrtho = 40.8°`, `avgNonOrtho = 6.2°`), switching from `maxCo = 0.85, nNonOrthogonalCorrectors = 1` (`~11 hr` projected) to `maxCo = 4.0, nNonOrthogonalCorrectors = 0` kept cumulative continuity error at `1.15×10^-9` and cut runtime by **`~10×`** (`~85 s/t*` on DDES; even faster on `WALE` LES).

### 6. Permanent Visualization Standard (Locked)
- **All spatial CFD flowfield images & videos MUST use `aspect='equal'` (TRUE 1:1 geometry — never distend axes).** Spheres and paintballoids always render at true physical proportions in every dashboard and movie frame.


---

## 2026-12-21 — Rev 6 Exhaustive Forensic Audit, Wave 7D OpenFOAM Checks & Product-Design Synthesis

### 1. Exact 3D Drag-Coupled Green's Function & 7-Run Wake Ensemble Correction
- Forensic code audit of Waves 1, 5B, 6, and 7 exposed an uncoupled-drag approximation (`G(s) = T - s` instead of exact linearized 3D quadratic-drag `G(s) = (X - x(s))/u(s)`) plus single-run wake sampling bias (`w0_gpu_smooth_std` was the lowest of 7 smooth-sphere GPU runs).
- **Exact closed-form results (verified against 20k-shot 3D RK4 to `<0.3%`):**
  - Direct muzzle/exit kick: `X · (Δv_⊥ / U_0) = 4.138"/fps` at 100 ft, 290 fps (vs. `6.09"` uncoupled).
  - Steady bias (`0.010 C_lat`): `8.726"` (strictly invariant to both `U_0` and `C_D`; scaling `1/(ρ_ball D)`).
  - Gravity drop (`.68"` @ 290 fps): `39.77"` (vs. `49.8"` uncoupled).
  - 7-run smooth-sphere ensemble (`1,120 t*`): `S_0 = 0.03025 ± 0.00480`, `LF = 18.6% ± 2.0%` → unified `.68"` 0-RPM physical floor = **`2.47"` CEP50 (`95% CI: 2.07–2.81"`, `R95 = 5.13"`)**, scaling strictly as **`1/(ρ_ball √D)`**.
- Exact $u(t)$-coupled 3D RK4 Magnus drift (`τ_aero = 7.5 s`) = **`17.26"` per 1,000 RPM** (vs. `11.2"` hardcoded in Rev 5 Wave 7), tightening the `38.8 kRPM` axial break-even tilt wall to **`0.41°`** vs. zero-rub match paint (`3.06"`).
- Coupled 6-DoF oblong tumbling integration of Wave 2 GPU `C_Mz(α)`/`C_D(α)` proved unspun `AR = 1.03` oblongs self-average free-flight lateral hook down to **`0.52"` RMS** while adding `1.64"` drop spread — proving oblongs primarily hurt accuracy via dry-pinch rub spin inside tight bores.

### 2. Wave 7D OpenFOAM v2606 Forensic Verification Suite (3 Targeted 3D Runs)
- **`w7d_stat_d075_1000` (`simpleFoam`, 1,000 iters, `imb = 0.001%`):** Converged open-gap stationary control on `+0.75 mm, e = 0.15 mm` to **`Fy = -0.2586 ± 0.0023 N`**, establishing the true pinch-free Couette-shear damping ratio of **`1.74×`** vs. moving `-88.4 m/s` bore (`-0.1482 N`).
- **`w7d_flute6_land_e15` (`simpleFoam`, 408,060 cells, 1,000 iters, `imb = 0.004%`):** Rotated 6-flute (`0.25 mm`) bore 30° so eccentric ball approaches a **land** (`0.225 mm` gap). Centering persisted across every iteration (`Fy = -0.1383 ± 0.0141 N`, `Q = 3.88 L/s`), yielding a 360° azimuthal average of **`-0.1660 N` (`+12.1%` over smooth `+0.75 mm`)**.
- **`w7d_comp_lomakin_20psig` (`rhoSimpleFoam`, `transonic yes`, 399k cells, `imb = 0.053%`):** Verified real-pressure choked compressible moving-bore Lomakin centering at **20 psig** (`Fx = +33.94 N`, **`Fy = -0.700 ± 0.014 N` = `23.8 g`**, `k_r = 4,666 N/m`, choked blow-by **`11.81 g/s = 9.81 SL/s`** → `~10–14%` tank air cost).
- **Underdamped Radial Oscillator Discovery:** Real-pressure radial stiffness (`k ≈ 988–4,666 N/m`, `f_n ≈ 91–199 Hz`, `ζ ≈ 1.5–3%`) causes bare uncentered overbores to oscillate radially and emit `0.5–1.9"` exit-angle bounce — motivating a compliant breech-centering elastomeric ring (`e_0 < 0.04 mm`).

### 3. Wave 8 Upstreamable Product Design & Deliverables
- Quantified five unbuilt product architectures in `wave8_synthesis_and_design_roadmap.py`, notably the **Fixed 12.5 J High-Density Paint Free Lunch** (`4.2 g / 1.52 g/cm³` @ `253 fps` arrives faster at 100 ft [`150` vs `144 fps`], cuts 5 mph crosswind `-22%`, cuts breech G-load `-29%`, and reaches **`1.84"` CEP50 / `3.85"` R95** — breaking below today's `2.47"` smooth-sphere floor!).
- Built and visually inspected every page of the upgraded 16-page Rev 6 Monograph (`report/Solving_Paintball_CFD_Monograph.pdf`) and the new 3-page General-Audience Executive Summary (`report/Solving_Paintball_Executive_Summary.pdf`).
