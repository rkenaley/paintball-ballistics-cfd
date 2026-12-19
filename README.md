# paintball-ballistics-cfd

Raw simulation data, solver scripts, verification outputs, figures, and video renders for a 3D CFD & 6-DoF paintball ballistics study. Companion internal-ballistics repo: [`rkenaley/paragon-dls-cfd`](https://github.com/rkenaley/paragon-dls-cfd).

> Status: **Active / raw outputs only.** Minimal commentary until sweeps complete.

---

## Goals

1. **Size, weight, and Reynolds scaling:** Quantify ballistic coefficient, deceleration length, $Re(x)$ evolution, and lateral wake-wandering dispersion across calibers (`.43`–`.75`) and masses at fixed muzzle velocity (`290 fps`) and fixed kinetic energy (`12.5 J`).
2. **Sphericity, seams, and tumbling:** Resolve weld seams (`50–200 µm`), mold-mismatch steps (`150 µm`), dimples, and prolate/oblate spheroids (`AR = 1.03–1.06`) for Seam-Shifted Wake (SSW) forces, seam torque, and Munk pitching moments.
3. **Spin regularization:** Sweep transverse, longitudinal/axial, and oblique spin ratios $\Omega^* = \omega D / (2U)$ to measure low-frequency wake-wandering suppression (`St < 0.05`), Magnus / Inverse-Magnus behavior, and drag penalty; include a 5-viscosity internal liquid-fill Ekman spin-coupling sweep (`50–1200 cP`).
4. **Muzzle blast & barrel concepts (upcoming):** 3D compressible evaluation of smoothbore, ported, generic 3-rail clamped open-ported muzzle, air-bearing/fluted bore, coaxial air-stripper, and discarding push-cup/sabot.

Primary metric: target-plane stochastic drift (`CEP50` / `R95` at `50–150 ft`). Secondary: ballistic coefficient and repeatable lift.

---

## Simulation Details

### Solvers & Hardware
| Engine | Hardware | Setup |
| :--- | :--- | :--- |
| **OpenFOAM v2606** (`pimpleFoam` / `rhoPimpleFoam`, MS-MPI `-n 4`) | i7-4820K (4c/8t, 32 GB RAM) | Body-fitted `snappyHexMesh` with prism layers, `WALE + vanDriest` LES, `kOmegaSSTLM` transition contrast, `GAMG / DICGaussSeidel` (`PCG / DIC` for compressible), `maxCo` `1.5–4.0` |
| **NVIDIA Warp D3Q27 RR-LBM-LES** (`scripts/gpu_lbm_solver.py`) | RTX 3060 12 GB (`sm_86`) | `fp32`, Smagorinsky SGS ($C_s = 0.15$), 2nd-order Bouzidi curved walls, Ladd rotating-wall spin, 16-cell outlet sponge, momentum-exchange forces/torques; `1,112–1,172 MLUPS`, `4.88–6.40 GB` VRAM |

### Baseline Reference Case (`.68` caliber)
- `D = 17.40 mm`, `m = 3.00 g`, `U0 = 88.392 m/s` (`290 fps`)
- Air: `ρ = 1.204 kg/m³`, `μ = 1.825e-5 Pa·s`, `ν = 1.5158e-5 m²/s`, `c = 343.2 m/s`
- `Re = 1.0145 × 10⁵`, `M = 0.2576`
- Internal fill wedge: `R_i = 8.0 mm`, `ρ_fill = 1120 kg/m³`, `I_shell / I_tot = 0.32`, `ω0 = 1500 rad/s`, `μ = 50, 150, 300, 600, 1200 cP`

### GPU LBM Domains
- Production: `448 × 224 × 224` (`22.48M` cells, `D = 44` vox, `U_lb = 0.085`, `t* = 200–220`, `4.88 GB` VRAM)
- Hi-res check: `512 × 240 × 240` (`29.49M` cells, `D = 50` vox, `t* = 200`, `6.40 GB` VRAM)
- Movie dumps: `384 × 192 × 192` (`D = 38` vox, `t* = 170`, `Δt* = 0.25` dual-plane snapshots)

---

## Verification & Mesh Study Approach

Every OpenFOAM case enforces `checkMesh` (zero negative volumes, `0` failed checks, `maxNonOrtho < 68°`), `y+` auditing, and sliding-window stationarity tracking.

### 1. OpenFOAM Mesh Study (`G1 → G2 → G3`, `WALE + vanDriest`, `Re = 1.0145 × 10⁵`)
Domain `[-6D, +18D] × [-6D, +6D]²` (blockage `< 0.55%`), prism layers with level-4 near-sphere halo:

| Mesh | Cells | Layers / First Cell | Max Non-Ortho | Mean `y+` | `C_D` | `St_1` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G1` | `129,032` | `8` / `20 µm` | `36.4°` | `3.27` | `0.3579` | `0.100` |
| `G2` | `334,648` | `10` / `10 µm` | `40.4°` | `1.59` | `0.3775` | `0.177` |
| `G3` | `832,134` | `12` / `8 µm` | `39.4°` | `1.35` | `0.2455` | `0.154` |

Refinement ratios: `r21 = 1.374`, `r32 = 1.355` (Celik et al. 2008 ASME GCI computed in `data/gate0_summary.json`). `GCI_23 = 28.39%` (non-monotonic drop at `G3` due to boundary-layer transition sensitivity on `snappyHexMesh` prisms at `Re = 10⁵`).

### 2. Model, Compressibility & Spin Checks (`G2`, `334,648` cells unless noted)
- `kOmegaSSTDDES` (`G1`, `107,672` cells): `C_D = 0.3604`, `St_1 = 0.117`
- `kOmegaSSTLM` (`G2`, `y+ = 1.53`): `C_D = 0.2806`, `St_1 = 0.182`
- `rhoPimpleFoam` (`G2`, `M = 0.258`, `WALE`): `C_D = 0.3946` (`+4.52%` vs. incompressible `G2` `0.3775`)
- Rotating sphere (`G2`, `Ω*_⊥ = 0.25`): `C_D = 0.4027`, **`C_L = -0.1367`** (Inverse Magnus) vs. GPU LBM **`C_L = +0.2463`** (subcritical)

### 3. GPU LBM Grid & Precision Checks (`Re = 1.0145 × 10⁵`)
- Precision parity (`384×192×192`, `t* = 40`): `fp32` (`1,111 MLUPS`, `C_D = 0.5081`) vs. `fp16s` (`1,022 MLUPS`, `C_D = 0.5058`, **`0.456%` Δ**). `fp32` selected.
- Grid check (`fp32`, `t* = 200`): `std` (`448×224×224`, `D = 44`) `C_D = 0.5002` vs. `hires` (`512×240×240`, `D = 50`) `C_D = 0.4970` (**`0.64%` Δ**). Stationarity drift: `0.39%`.

### 4. Internal Liquid-Fill Verification (`5°` axisymmetric cavity wedge, `3,150` cells)
- All 5 impulsive spin-down cases (`50–1200 cP`): `0.000%` max angular-momentum conservation error (`data/gate0_fill_viscosity.json`).
- Paired `4.0 ms` constant-wall-spin cases (`1500 rad/s`): stored under `barrel_4ms` in `data/gate0_fill_viscosity.json`.

---

## Completed Raw Outputs

- **Gate 0:** `data/gate0_summary.json`, `data/gate0_raw.json`, `data/gate0_of_status.json`, `data/gate0_fill_viscosity.json`, `data/gate0_geom_audit.json`
- **Wave 1 GPU (`Re = 25k–220k`, 6 cases):** `data/wave1_gpu_status.json`, `data/wave1_summary.json`
- **Wave 2 GPU (oblong/oblate/dimple/composite, 10 cases):** `data/wave2_gpu_status.json`, `data/wave2_summary.json`
- **Per-run GPU summaries:** `data/gpu_summaries/`
- **Movies (`videos/`):**
  - [`00_gate0_random_vortex_shedding_preview.mp4`](videos/00_gate0_random_vortex_shedding_preview.mp4) (`4.8 MB`, 599 frames @ 30 FPS, `1:1` aspect ratio)
- **Figures (`figures/`):**
  - `w0_gate0_verification_dashboard.png`
  - `w0_liquid_fill_viscosity_curve.png`
  - `w0_gpu_preview_dashboard.png`
  - `w0_movie_frame_verify.png`
  - `w1_scaling_laws_dashboard.png`
  - `w2_paint_quality_dashboard.png`

---

## Current Running Sweeps

- CPU (OpenFOAM `G2`): Wave 2 body-fitted seam/step/dimple/oblong cases (`12` cases).
- GPU (RTX 3060 LBM): Wave 3 transverse, longitudinal, and oblique spin-regularization sweep (`20` cases).

---

## Layout

```text
data/     # JSON summaries & status checkpoints
figures/  # PNG dashboards (1:1 aspect ratio on spatial plots)
videos/   # H.264 MP4 renders
scripts/  # OpenFOAM, Warp GPU LBM, geometry & analysis scripts
report/   # Reserved for final PDF
```
