# Solving Paintball: Multi-Day 3D CFD & 6-DoF Ballistics Campaign

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU Engine: OpenFOAM v2606](https://img.shields.io/badge/CPU-OpenFOAM%20v2606%20%2B%20MS--MPI-0F2942.svg)]()
[![GPU Engine: RTX 3060 Warp LBM](https://img.shields.io/badge/GPU-NVIDIA%20Warp%20D3Q27%20RR--LBM--LES-76B900.svg)]()
[![Status: Gate 0 Review](https://img.shields.io/badge/Status-Gate%200%20Review-D35400.svg)]()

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
| **Gate 0** | Wave 0 | Verification, GCI, GPU LBM calibration & Fill-Viscosity Curve | **Review** | GPU `w0_gpu_smooth_std`: **`Cd = 0.5002`**, **`1,112.2 MLUPS`**, **`4.88 GB` VRAM** (`drift = 0.39%`) |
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
| Metric | OpenFOAM v2606 (`WALE` LES) | RTX 3060 GPU (`D3Q27 RR-LBM`) | Delta / Check |
| :--- | :---: | :---: | :---: |
| **GCI (`G1 → G2 → G3`)** | `0.3579 → 0.3775 → 0.2455` | Std `0.5002` / HiRes `0.497` | `GCI_23 = 28.39%` |
| **Smooth Sphere `C_D`** | `0.3775` (`G2`) | `0.5002` (`1112.2 MLUPS`) | `32.49%` |
| **Primary Shedding `St_1`** | `0.177` | `0.156` | `-11.91%` |
| **Magnus `C_L` (`Ω*_⊥ = 0.25`)** | `-0.1367` | `0.2463` | `280.13%` |
| **Transition / Model Audit** | `WALE=0.3775` / `SSTLM=0.2806` / `DDES_G1=0.3604` | `fp16s vs fp32 = 0.456%` | `M=0.26 comp Δ = 4.52%` |

- **Recalibrated Remaining Wall-Clock (Gates 1–4):** **`61.7 hr`** (`G1: 14.2h`, `G2: 29.4h`, `G3: 13.6h`, `G4: 4.5h`).
- **Peak GPU VRAM:** `4.88 GB` (std) / `6.4 GB` (hi-res) — strictly `≤ 7.5 GB` cap.

![Gate 0 Verification Dashboard](figures/w0_gate0_verification_dashboard.png)

![Internal Liquid-Fill Viscosity Intuition Curve](figures/w0_liquid_fill_viscosity_curve.png)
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
