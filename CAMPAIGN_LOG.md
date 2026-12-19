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
