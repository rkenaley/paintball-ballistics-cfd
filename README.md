# Solving Paintball: Multi-Day 3D CFD & 6-DoF Ballistics Campaign

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU Engine: OpenFOAM v2606](https://img.shields.io/badge/CPU-OpenFOAM%20v2606%20%2B%20MS--MPI-0F2942.svg)]()
[![GPU Engine: RTX 3060 Warp LBM](https://img.shields.io/badge/GPU-NVIDIA%20Warp%20D3Q27%20RR--LBM--LES-76B900.svg)]()
[![Status: Gate 0 In Progress](https://img.shields.io/badge/Status-Gate%200%20In%20Progress-D35400.svg)]()

> **Living engineering repository** extending the legendary *Have Blue / Automag* technical archive into full 3D scale-resolving external, rotational, and transitional paintball ballistics — combining **body-fitted prism-layer OpenFOAM v2606** with an **NVIDIA RTX 3060 D3Q27 RR-LBM-LES GPU solver (`1,112 MLUPS`)** and a **100,000-shot 6-DoF Monte Carlo dispersion engine**.

Companion internal-ballistics study: [`rkenaley/paragon-dls-cfd`](https://github.com/rkenaley/paragon-dls-cfd).

---

## Optimization Hierarchy (Locked)

- **Priority #1 — Maximize Accuracy (Minimize Target-Plane Stochastic Drift):** Minimize `CEP50` / `R95` at `50–150 ft` by optimizing **both** paintball-side levers (caliber/mass damping, seam/step/oblong tolerances, boundary-layer transition) and barrel/launcher-side levers (muzzle-blast elimination, idealized 3-rail/air-bearing/sabot, and controlled spin wake-regularization).
- **Priority #2 — Secondary Gains:** Ballistic coefficient ($BC$) improvements and slight, repeatable aerodynamic lift (flatter trajectory without triggering Inverse Magnus or horizontal spread).
- **Cinema-Grade Vortex-Shedding Movies:** Dense `Δt* = 0.25` (`~600–800` frames @ 30 FPS) dual-plane renders syncing the streamwise `z = 0` vorticity/velocity plane, cross-wake `x = x_c + 2.5 D` azimuthal wake-centroid wandering, and live target-plane drift Lissajous traces.

---

## The Four Research Pillars

1. **Size, Weight & Scaling/Damping Laws:** Physics-based scaling of $BC$, $L_{\text{drag}}$, $Re(x)$, and disturbance damping across `.43`, `.50`, `.60`, `.68`, and `.75` calibers at both fixed muzzle velocity (`290 fps`) and fixed kinetic energy (`12.5 J` ASTM ceiling).
2. **Paintballoid Sphericity, Seams, Seam-Induced Spin & Tumbling:** Seam-Shifted Wake (SSW) separation asymmetry, mold-mismatch steps, shipping dimples, self-induced seam torque, and Munk pitching / 6-DoF oblong tumbling ($AR = 1.015\text{–}1.06$).
3. **Intermediate Ballistics & Muzzle Blast Management:** 3D compressible moving-mesh comparison and in-flight optimization of unported smoothbore, conventional ported, **generic idealized 3-rail clamped open-ported muzzle**, **air-bearing overbore / 6-flute bore** (*Lomakin vs. Bernoulli*), coaxial air-stripper, and **discarding push-cup / 3-petal sabot**.
4. **Chaotic Wake Shedding & Spin Regularization:** Mapping transverse (*fastball*), longitudinal (*rifled*), and oblique spin across smooth, seamed, and oblong projectiles to find the exact wake-locking / regularization threshold before Magnus or Inverse-Magnus instabilities dominate — paired with a compact **5-viscosity internal liquid-fill Ekman spin-up intuition curve** (`50–1200 cP`).

---

## 5-Gate Campaign Progress Tracker

| Gate | Waves | Scope | Status | Key Headline Metric |
| :---: | :---: | :--- | :---: | :--- |
| **Gate 0** | Wave 0 | Verification, GCI, GPU LBM calibration & Fill-Viscosity Curve | **In Progress** | GPU `w0_gpu_smooth_std`: **`Cd = 0.5002`**, **`1,112.2 MLUPS`**, **`4.88 GB` VRAM** (`drift = 0.39%`) |
| **Gate 1** | Waves 1–2 | Caliber/Weight Scaling + Paint Quality, Seams & Tumbling | Pending | — |
| **Gate 2** | Waves 3–4 | Transverse vs. Longitudinal Spin Regularization + Seam × Spin | Pending | — |
| **Gate 3** | Wave 5 | 3D Compressible Muzzle Blast, Air Bearing, 3-Rail & Sabot Optimization | Pending | — |
| **Gate 4** | Wave 6 | GPU 100k-Shot 6-DoF Monte Carlo, Accuracy Waterfall & PhD Monograph | Pending | — |

---

## Dual-Engine Compute & Resource Guardrails

| Engine | Hardware | Hard Cap | Role |
| :--- | :--- | :---: | :--- |
| **OpenFOAM v2606 + MS-MPI** | i7-4820K (4 cores / 8 threads, 32 GB RAM) | `≤ 20 GB` RAM, `4` ranks (`BELOW_NORMAL`) | Body-fitted prism layers (`WALE` LES & `kOmegaSSTLM` transition), `cyclicAMI` rotating seams, compressible `rhoPimpleFoam` muzzle blast, internal Ekman fill wedge |
| **NVIDIA Warp D3Q27 RR-LBM-LES** | **RTX 3060 12 GB** (`sm_86`, CUDA 13.4/13.5) | `1` GPU job at a time (`≤ 7.5 GB` VRAM, `fp32`; single job saturates `98%` / `169.8 W` TDP) | Long-horizon 3D unsteady wake chaos (`t* = 200–300`, `1,112 MLUPS`), dense spin & seam phase maps, `100k`-shot GPU 6-DoF Monte Carlo |

---

## Live Gate 0 Checkpoints (Auto-Updated)

<!-- GATE0_RESULTS_START -->
| Case | Engine / Model | Grid / Cells | Wall Time | `Cd` | `Clat_rms` | `St1` | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `w0_gpu_bench_fp32` | Warp D3Q27 `fp32` | `384×192×192` (`14.2M`) | `4.30 min` | `0.5081` | `0.0530` | `0.100*` | Done (`1,111.4 MLUPS`) |
| `w0_gpu_bench_fp16s` | Warp D3Q27 `fp16s` | `384×192×192` (`14.2M`) | `4.68 min` | `0.5058` | `0.0459` | `0.100*` | Done (`0.46%` vs `fp32`) |
| **`w0_gpu_smooth_std`** | **Warp D3Q27 `fp32`** | **`448×224×224` (`22.5M`)** | **`34.87 min`** | **`0.5002`** | **`0.0615`** | **`0.156`** | **Done (`1,112.2 MLUPS`, `0.39%` drift)** |
| `w0_of_g1_ddes` | OpenFOAM `kOmegaSSTDDES` | `107,672` (`G1`) | `18.26 min` | `0.3604` | `0.1453` | `0.117` | Done (over-tripped front BL contrast) |

*\*Short `t*=40` startup benchmark; `w0_gpu_smooth_std` ran full `t*=200`.*
<!-- GATE0_RESULTS_END -->

---

## Repository Structure

```text
├── README.md        # Living campaign dashboard (auto-updated per Gate)
├── CAMPAIGN_LOG.md  # Chronological CFD engineering lab notebook
├── data/            # Clean JSON summaries & benchmark metrics (no raw meshes)
├── figures/         # High-DPI publication PNG dashboards & cutaways
├── videos/          # TRUE 1:1 slow-motion H.264 MP4 reels
├── report/          # Final PhD PDF monograph
└── scripts/         # Reproducible OpenFOAM, Warp GPU LBM, geometry & analysis code
```
