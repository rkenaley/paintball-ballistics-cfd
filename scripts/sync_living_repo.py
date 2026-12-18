"""Sync clean scripts, JSON summaries, PNG figures, MP4 videos, and PDF monograph
into the living GitHub repository at E:\\CFD\\paintball-ballistics-cfd.
Never copies raw STLs, polyMesh, or OpenFOAM time dumps.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from campaign_config import BASE_DIR, FIGURES_DIR, REPORT_DIR, RUNS_GPU_DIR, VIDEOS_DIR

REPO_DIR = Path(r"E:\CFD\paintball-ballistics-cfd")


def _copy_glob(src_dir: Path, pattern: str, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for p in src_dir.glob(pattern):
        if p.is_file():
            shutil.copy2(p, dst_dir / p.name)
            count += 1
    return count


def _update_readme_from_gate0() -> None:
    readme_path = REPO_DIR / "README.md"
    if not readme_path.exists():
        return
    txt = readme_path.read_text(encoding="utf-8")
    g0_path = REPORT_DIR / "gate0_summary.json"
    if not g0_path.exists():
        return
    g0 = json.loads(g0_path.read_text(encoding="utf-8"))
    gci = g0.get("gci", {})
    gv = g0.get("gpu_cross_val", {})
    tc = g0.get("turbulence_and_comp", {})
    fc = g0.get("recalibrated_forecast_hr", {})
    passed = g0.get("all_passed", False)

    badge = (
        "[![Status: Gate 0 Passed](https://img.shields.io/badge/Status-Gate%200%20Complete-117A65.svg)]()"
        if passed
        else "[![Status: Gate 0 Review](https://img.shields.io/badge/Status-Gate%200%20Review-D35400.svg)]()"
    )
    txt = re.sub(r"\[!\[Status:[^\]]+\]\([^)]+\)\]\(\)", badge, txt, count=1)

    block = f"""<!-- GATE0_RESULTS_START -->
| Metric | OpenFOAM v2606 (`WALE` LES) | RTX 3060 GPU (`D3Q27 RR-LBM`) | Delta / Check |
| :--- | :---: | :---: | :---: |
| **GCI (`G1 → G2 → G3`)** | `{gci.get('G1_Cd')} → {gci.get('G2_Cd')} → {gci.get('G3_Cd')}` | Std `{gv.get('gpu_std_Cd')}` / HiRes `{gv.get('gpu_hi_Cd')}` | `GCI_23 = {gci.get('gci_23_pct')}%` |
| **Smooth Sphere `C_D`** | `{gv.get('of_g2_Cd')}` (`G2`) | `{gv.get('gpu_std_Cd')}` (`{gv.get('std_mlups')} MLUPS`) | `{gv.get('cd_diff_pct')}%` |
| **Primary Shedding `St_1`** | `{gv.get('of_g2_St1')}` | `{gv.get('gpu_std_St1')}` | `{gv.get('st_diff_pct')}%` |
| **Magnus `C_L` (`Ω*_⊥ = 0.25`)** | `{gv.get('magnus_of_Cl')}` | `{gv.get('magnus_gpu_Cl')}` | `{gv.get('magnus_diff_pct')}%` |
| **Transition / Model Audit** | `WALE={tc.get('WALE_Cd')}` / `SSTLM={tc.get('SSTLM_Cd')}` / `DDES_G1={tc.get('DDES_G1_Cd')}` | `fp16s vs fp32 = {gv.get('fp16s_vs_fp32_err_pct')}%` | `M=0.26 comp Δ = {tc.get('Comp_delta_pct')}%` |

- **Recalibrated Remaining Wall-Clock (Gates 1–4):** **`{fc.get('total_remaining_hr')} hr`** (`G1: {fc.get('gate1_waves1_2_hr')}h`, `G2: {fc.get('gate2_waves3_4_hr')}h`, `G3: {fc.get('gate3_wave5_hr')}h`, `G4: {fc.get('gate4_wave6_hr')}h`).
- **Peak GPU VRAM:** `{gv.get('std_vram_gb')} GB` (std) / `{gv.get('hires_vram_gb')} GB` (hi-res) — strictly `≤ 7.5 GB` cap.

![Gate 0 Verification Dashboard](figures/w0_gate0_verification_dashboard.png)

![Internal Liquid-Fill Viscosity Intuition Curve](figures/w0_liquid_fill_viscosity_curve.png)
<!-- GATE0_RESULTS_END -->"""
    txt = re.sub(
        r"<!-- GATE0_RESULTS_START -->.*?<!-- GATE0_RESULTS_END -->",
        block,
        txt,
        flags=re.S,
    )
    txt = txt.replace(
        "| **Gate 0** | Wave 0 | Verification, GCI, GPU LBM calibration & Fill-Viscosity Curve | **In Progress** |",
        f"| **Gate 0** | Wave 0 | Verification, GCI, GPU LBM calibration & Fill-Viscosity Curve | **{'Done' if passed else 'Review'}** |",
    )
    readme_path.write_text(txt, encoding="utf-8", newline="\n")


def sync_repo(commit_msg: str | None = None, try_push: bool = True) -> dict:
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    counts = {
        "scripts": _copy_glob(BASE_DIR, "*.py", REPO_DIR / "scripts"),
        "data_json": _copy_glob(REPORT_DIR, "*.json", REPO_DIR / "data"),
        "figures": _copy_glob(FIGURES_DIR, "*.png", REPO_DIR / "figures"),
        "videos": _copy_glob(VIDEOS_DIR, "*.mp4", REPO_DIR / "videos"),
        "pdfs": _copy_glob(REPORT_DIR, "*.pdf", REPO_DIR / "report"),
    }
    # Also copy completed GPU summary JSONs into data/gpu_summaries/
    gpu_dst = REPO_DIR / "data" / "gpu_summaries"
    gpu_dst.mkdir(parents=True, exist_ok=True)
    n_gpu = 0
    for sf in RUNS_GPU_DIR.glob("*/summary.json"):
        shutil.copy2(sf, gpu_dst / f"{sf.parent.name}_summary.json")
        n_gpu += 1
    counts["gpu_summaries"] = n_gpu

    _update_readme_from_gate0()

    git_result = {"committed": False, "pushed": False, "note": ""}
    if commit_msg:
        subprocess.run(["git", "-C", str(REPO_DIR), "add", "-A"], check=True)
        diff_chk = subprocess.run(["git", "-C", str(REPO_DIR), "diff", "--cached", "--quiet"])
        if diff_chk.returncode != 0:
            subprocess.run(["git", "-C", str(REPO_DIR), "commit", "-m", commit_msg], check=True)
            git_result["committed"] = True
        else:
            git_result["note"] = "No staged changes to commit."

        if try_push:
            rem = subprocess.run(
                ["git", "-C", str(REPO_DIR), "remote", "get-url", "origin"],
                capture_output=True,
                text=True,
            )
            if rem.returncode == 0 and rem.stdout.strip():
                p = subprocess.run(
                    ["git", "-C", str(REPO_DIR), "push", "-u", "origin", "main"],
                    capture_output=True,
                    text=True,
                )
                git_result["pushed"] = p.returncode == 0
                if p.returncode != 0:
                    git_result["note"] = "Push skipped/failed (run `gh auth login` interactively to push)."
            else:
                git_result["note"] = "Local commit OK; no `origin` remote configured yet (awaiting `gh auth login` + `gh repo create`)."

    out = {"repo": str(REPO_DIR), "copied": counts, "git": git_result}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None, help="Git commit message")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    sync_repo(commit_msg=args.commit, try_push=not args.no_push)
