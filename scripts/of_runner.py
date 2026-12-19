"""OpenFOAM v2606 MSYS2 + 4-core MS-MPI runner, mesh/yPlus auditor, and force-history analyzer."""
import json
import math
import re
import subprocess
import time
from pathlib import Path
import numpy as np
from scipy.signal import welch

from campaign_config import (
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    MAX_MPI_PROCS,
    MPIEXEC_MSYS,
    OF_BASHRC,
    OF_PREF,
    to_msys_path,
)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8", newline="\n")


def load_status(status_path: Path) -> dict:
    if status_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))
    return {}


def save_status(status_path: Path, data: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def parse_checkmesh(log_path: Path) -> dict:
    """Parse checkMesh log and verify quality thresholds."""
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    cells_m = re.search(r"cells:\s+(\d+)", txt)
    non_ortho_m = re.search(r"Mesh non-orthogonality Max:\s+([\d.eE+-]+)\s+average:\s+([\d.eE+-]+)", txt)
    skew_m = re.search(r"Max skewness\s*=\s*([\d.eE+-]+)", txt)
    neg_vol = "negative volume" in txt.lower() and not ("0 negative" in txt.lower())
    # checkMesh prints "OK." or "Failed X mesh checks."
    failed_m = re.search(r"Failed\s+(\d+)\s+mesh checks", txt)
    pyramids_m = re.search(r"faces with negative pyramid volume", txt.lower())
    cells = int(cells_m.group(1)) if cells_m else 0
    max_no = float(non_ortho_m.group(1)) if non_ortho_m else 999.0
    avg_no = float(non_ortho_m.group(2)) if non_ortho_m else 999.0
    max_skew = float(skew_m.group(1)) if skew_m else 999.0
    failed_checks = int(failed_m.group(1)) if failed_m else 0
    mesh_ok = (
        cells > 0
        and not neg_vol
        and pyramids_m is None
        and failed_checks == 0
        and max_no < 72.0
    )
    return {
        "cells": cells,
        "max_non_ortho": max_no,
        "avg_non_ortho": avg_no,
        "max_skewness": max_skew,
        "failed_checks": failed_checks,
        "mesh_ok": mesh_ok,
        "warn_non_ortho": max_no > 65.0,
    }


def parse_yplus(case_dir: Path, log_path: Path | None = None) -> dict:
    """Parse yPlus min/max/average from postProcessing/yPlus or solver log."""
    yp_files = sorted((case_dir / "postProcessing" / "yPlus").glob("**/yPlus.dat"))
    if yp_files:
        lines = [
            ln.strip()
            for ln in yp_files[-1].read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if lines:
            parts = lines[-1].split()
            # Format: Time patch min max average
            if len(parts) >= 5:
                return {
                    "yplus_min": float(parts[2]),
                    "yplus_max": float(parts[3]),
                    "yplus_mean": float(parts[4]),
                }
    if log_path and log_path.exists():
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        matches = re.findall(r"patch\s+\S+\s+y\+\s*:\s*min\s*=\s*([\d.eE+-]+)\s*,\s*max\s*=\s*([\d.eE+-]+)\s*,\s*average\s*=\s*([\d.eE+-]+)", txt)
        if matches:
            mn, mx, av = matches[-1]
            return {"yplus_min": float(mn), "yplus_max": float(mx), "yplus_mean": float(av)}
    return {"yplus_min": None, "yplus_max": None, "yplus_mean": None}


def parse_force_coeffs(
    case_dir: Path,
    D_ref: float,
    U_ref: float,
    rho_ref: float = 1.204,
    t_star_avg_start: float = 25.0,
) -> dict:
    """Parse postProcessing/forceCoeffs and forces into aerodynamic statistics."""
    coeff_files = sorted((case_dir / "postProcessing" / "forceCoeffs").glob("**/coefficient.dat"))
    if not coeff_files:
        raise FileNotFoundError(f"No forceCoeffs coefficient.dat in {case_dir}")

    # Concatenate if restarted across time dirs
    headers = None
    rows = []
    for cf in coeff_files:
        for ln in cf.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                if "Time" in s and ("Cd" in s or "Cl" in s):
                    headers = s.lstrip("#").split()
                continue
            vals = [float(x) for x in s.split()]
            rows.append(vals)

    arr = np.array(rows, dtype=np.float64)
    # Deduplicate monotonic time
    _, uniq_idx = np.unique(arr[:, 0], return_index=True)
    arr = arr[uniq_idx]
    order = np.argsort(arr[:, 0])
    arr = arr[order]

    t = arr[:, 0]
    t_star = t * U_ref / D_ref

    col_map = {h: i for i, h in enumerate(headers)} if headers else {}
    def get_col(name: str, fallback: int) -> np.ndarray:
        idx = col_map.get(name, fallback)
        return arr[:, idx] if idx < arr.shape[1] else np.zeros_like(t)

    Cd = get_col("Cd", 1)
    # Note: depending on forceCoeffs dragDir/liftDir/pitchAxis, Cs and Cl are columns 2 & 3 (or Cl, Cs)
    Cl = get_col("Cl", 3)
    Cs = get_col("Cs", 2)
    CmRoll = get_col("CmRoll", 4)
    CmPitch = get_col("CmPitch", 5)
    CmYaw = get_col("CmYaw", 6)

    # Also read raw forces/moment if present for exact cross-check
    # Averaging window: t_star >= t_star_avg_start (or second half if run shorter)
    if t_star[-1] > t_star_avg_start + 10.0:
        mask = t_star >= t_star_avg_start
    else:
        mask = t_star >= 0.5 * t_star[-1]

    t_w = t_star[mask]
    Cd_w = Cd[mask]
    Cl_w = Cl[mask]
    Cs_w = Cs[mask]

    # Time-weighted trapezoidal mean (since adjustTimeStep produces variable dt)
    dt_w = np.gradient(t_w)
    w_sum = np.sum(dt_w)
    Cd_mean = float(np.sum(Cd_w * dt_w) / w_sum)
    Cl_mean = float(np.sum(Cl_w * dt_w) / w_sum)
    Cs_mean = float(np.sum(Cs_w * dt_w) / w_sum)
    Cmy_mean = float(np.sum(CmPitch[mask] * dt_w) / w_sum)
    Cmz_mean = float(np.sum(CmYaw[mask] * dt_w) / w_sum)

    Cl_rms = float(np.sqrt(np.sum(((Cl_w - Cl_mean) ** 2) * dt_w) / w_sum))
    Cs_rms = float(np.sqrt(np.sum(((Cs_w - Cs_mean) ** 2) * dt_w) / w_sum))

    # Stationarity drift: compare first half vs second half of averaging window (or last 25 t*)
    half = len(t_w) // 2
    Cd_h1 = float(np.mean(Cd_w[:half])) if half > 4 else Cd_mean
    Cd_h2 = float(np.mean(Cd_w[half:])) if half > 4 else Cd_mean
    drift_pct = abs(Cd_h2 - Cd_h1) / max(abs(Cd_mean), 1e-9) * 100.0

    # Interpolate onto uniform t* grid for Welch PSD & St1
    n_uni = max(512, int((t_w[-1] - t_w[0]) * 20))
    t_u = np.linspace(t_w[0], t_w[-1], n_uni)
    dt_u = t_u[1] - t_u[0]
    fs = 1.0 / dt_u
    sig = np.interp(t_u, t_w, Cl_w - Cl_mean) + 1j * np.interp(t_u, t_w, Cs_w - Cs_mean)
    freqs, p_cl = welch(np.interp(t_u, t_w, Cl_w - Cl_mean), fs=fs, nperseg=min(len(t_u), 512))
    _, p_cs = welch(np.interp(t_u, t_w, Cs_w - Cs_mean), fs=fs, nperseg=min(len(t_u), 512))
    psd_tot = p_cl + p_cs
    band = (freqs >= 0.08) & (freqs <= 0.40)
    if np.any(band):
        idx_pk = int(np.argmax(psd_tot[band]))
        St1 = float(freqs[band][idx_pk])
    else:
        St1 = 0.0

    # Low-frequency azimuthal wandering power (St < 0.05)
    low_band = (freqs > 0.0) & (freqs < 0.05)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    low_freq_power = float(np.sum(psd_tot[low_band]) * df) if np.any(low_band) else 0.0
    tot_power = float(np.sum(psd_tot) * df) if len(psd_tot) > 0 else 1.0

    # Save clean CSV summary of time history for fast downstream plotting
    csv_path = case_dir / "force_history_clean.csv"
    out_mat = np.column_stack([t, t_star, Cd, Cs, Cl, CmRoll, CmPitch, CmYaw])
    np.savetxt(
        csv_path,
        out_mat,
        delimiter=",",
        header="t_s,t_star,Cd,Cs,Cl,CmRoll,CmPitch,CmYaw",
        comments="",
    )

    return {
        "t_star_end": float(t_star[-1]),
        "Cd_mean": Cd_mean,
        "Cl_mean": Cl_mean,
        "Cs_mean": Cs_mean,
        "Cl_rms": Cl_rms,
        "Cs_rms": Cs_rms,
        "Clat_rms": float(math.hypot(Cl_rms, Cs_rms)),
        "Cmy_mean": Cmy_mean,
        "Cmz_mean": Cmz_mean,
        "St1": St1,
        "low_freq_power": low_freq_power,
        "low_freq_frac": low_freq_power / max(tot_power, 1e-12),
        "stationarity_drift_pct": drift_pct,
        "n_samples": int(len(t)),
    }


def run_of_case(
    case_dir: Path,
    solver: str = "pimpleFoam",
    n_procs: int = MAX_MPI_PROCS,
    reconstruct_latest: bool = True,
    write_cell_centres: bool = True,
    run_blockmesh: bool = True,
    run_snappy: bool = True,
    run_potential: bool = True,
    run_setfields: bool = False,
    D_ref: float = 0.01740,
    U_ref: float = 88.392,
    t_star_avg_start: float = 25.0,
    skip_if_done: bool = True,
    status_path: Path | None = None,
    case_key: str | None = None,
    parse_forces: bool = True,
) -> dict:
    """Execute full OpenFOAM meshing + MPI solve + reconstruction + diagnostics."""
    key = case_key or case_dir.name
    if skip_if_done and status_path is not None:
        st = load_status(status_path)
        if key in st and st[key].get("status") == "done":
            return st[key]

    t0 = time.time()
    msys = to_msys_path(case_dir)
    n_procs = min(int(n_procs), MAX_MPI_PROCS)

    bm_cmd = "blockMesh > log.bm 2>&1 || exit 1\n" if run_blockmesh else ""
    snappy_cmd = "snappyHexMesh -overwrite > log.snappy 2>&1 || exit 2\n" if run_snappy else ""
    pot_cmd = (
        ("potentialFoam -noFunctionObjects > log.pot 2>&1 || true\n" if solver == "rhoPimpleFoam" else "potentialFoam -noFunctionObjects -writep > log.pot 2>&1 || true\n")
        if run_potential
        else ""
    )
    sf_cmd = "setFields > log.sf 2>&1 || exit 4\n" if run_setfields else ""
    recon_flag = "-latestTime" if reconstruct_latest else ""
    cc_cmd = (
        "postProcess -func writeCellCentres -latestTime > log.cc 2>&1 || true\n"
        if write_cell_centres
        else ""
    )

    if n_procs > 1:
        solve_cmd = f"""
decomposePar -force > log.decomp 2>&1 || exit 5
set -o pipefail
"{MPIEXEC_MSYS}" -n {n_procs} {solver} -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|Courant|ExecutionTime|FOAM FATAL|^End|y\\+ :" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 6; fi
reconstructPar {recon_flag} > log.recon 2>&1 || exit 7
"""
    else:
        solve_cmd = f"""
set -o pipefail
{solver} 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|Courant|ExecutionTime|FOAM FATAL|^End|y\\+ :" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 6; fi
"""

    bash_script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
{bm_cmd}{snappy_cmd}checkMesh > log.cm 2>&1 || exit 3
{pot_cmd}{sf_cmd}{solve_cmd}{cc_cmd}rm -rf processor* > /dev/null 2>&1 || true
exit 0
"""
    proc = subprocess.run(
        [BASH_EXE, "-lc", bash_script],
        creationflags=BELOW_NORMAL_PRIORITY_CLASS,
        check=False,
    )
    wall_min = (time.time() - t0) / 60.0

    cm = parse_checkmesh(case_dir / "log.cm")
    yp = parse_yplus(case_dir, case_dir / "log.run_full")
    res = {
        "case": key,
        "solver": solver,
        "n_procs": n_procs,
        "returncode": int(proc.returncode),
        "status": "done" if proc.returncode == 0 else f"fail_{proc.returncode}",
        "wall_min": round(wall_min, 2),
        "checkMesh": cm,
        "yPlus": yp,
    }
    if proc.returncode == 0 and parse_forces:
        try:
            res["aero"] = parse_force_coeffs(
                case_dir, D_ref=D_ref, U_ref=U_ref, t_star_avg_start=t_star_avg_start
            )
        except Exception as exc:
            res["aero_error"] = str(exc)

    if status_path is not None:
        st = load_status(status_path)
        st[key] = res
        save_status(status_path, st)

    print(
        f"[{res['status']:7s}] {key:28s} | {wall_min:5.1f} min | cells={cm['cells']:,} "
        f"| nonOrtho={cm['max_non_ortho']:.1f} | y+={yp.get('yplus_mean')}"
        + (
            f" | Cd={res['aero']['Cd_mean']:.4f} St={res['aero']['St1']:.3f}"
            if "aero" in res
            else ""
        ),
        flush=True,
    )
    return res
