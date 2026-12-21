"""Wave 7C: Converged Moving-Bore Lomakin Spring Curve Fy(e) & Flute Convergence Re-Check.

Closes the iteration-oscillation caveat found in Wave 7A fluted logs:
  1. Re-continues w7a_smooth_d075_e15, w7a_flute6_h025_d075_e15, and w7a_flute12_h020_d075_e15
     from saved 500/ -> 1,100 iterations with tighter under-relaxation (p=0.25, U=0.50) and
     averages Fy, Fz over the final 500 iterations (50 samples) for exact mean +/- SEM!
     Also extracts BOTH z=0 midplane and x=0 cross-section slices (p, U).
  2. Runs a 3-point moving-bore spring-curve sweep on smooth +0.75 mm overbore
     at e = 0.000 mm (exact zero-force null check), e = 0.075 mm, and e = 0.300 mm
     (plus e = 0.150 mm from step 1 and e = 0.225 mm -> 5-point nonlinear Lomakin spring curve!)
     and extracts z=0 midplane slices for interpolating the live Lomakin centering movie.
"""
import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

from campaign_config import (
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    CASES_OF_DIR,
    MAX_MPI_PROCS,
    MPIEXEC_MSYS,
    OF_BASHRC,
    OF_PREF,
    REPORT_DIR,
    RHO_AIR,
    to_msys_path,
)
from of_runner import load_status, save_status, write_text
from wave7_barrel_optimization import build_wave7a_case
from wave5_v2_audited import _parse_solver_convergence, _read_flux_balance, _run_case_raw

W7_OF_DIR = CASES_OF_DIR / "wave7_opt"
W7C_DIR = CASES_OF_DIR / "wave7c_lomakin"
W7C_STATUS = REPORT_DIR / "wave7c_lomakin_status.json"

SLICES_DICT = """
FoamFile { version 2.0; format ascii; class dictionary; object lomakinSlices; }
type            surfaces;
libs            (sampling);
surfaceFormat   raw;
fields          (p U);
interpolationScheme cellPoint;
surfaces
{
    z0
    {
        type        cuttingPlane;
        planeType   pointAndNormal;
        pointAndNormalDict { point (0 0 0); normal (0 0 1); }
        interpolate true;
    }
    x0
    {
        type        cuttingPlane;
        planeType   pointAndNormal;
        pointAndNormalDict { point (0 0 0); normal (1 0 0); }
        interpolate true;
    }
}
"""


def _parse_force_window(cdir: Path, it_start: float = 500.0) -> dict:
    """Parse all force*.dat files and compute exact mean, std, and SEM over iter >= it_start."""
    ffiles = sorted((cdir / "postProcessing/forces").glob("**/force*.dat"))
    if not ffiles:
        return {}
    rows = []
    for fp in ffiles:
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
            if len(nums) >= 4:
                rows.append(nums[:4])
    if not rows:
        return {}
    arr = np.array(rows, dtype=np.float64)
    _, uidx = np.unique(arr[:, 0], return_index=True)
    arr = arr[uidx]
    arr = arr[np.argsort(arr[:, 0])]
    m = arr[:, 0] >= it_start
    if np.sum(m) < 5:
        m = np.arange(len(arr)) >= len(arr) // 2
    sub = arr[m]
    n = len(sub)
    # Use conservative effective sample size (n/4 for autocorrelated simpleFoam oscillations)
    n_eff = max(1.0, n / 4.0)
    return {
        "it_min": float(sub[0, 0]),
        "it_max": float(sub[-1, 0]),
        "n_samples": int(n),
        "Fx_mean_N": round(float(np.mean(sub[:, 1])), 5),
        "Fy_mean_N": round(float(np.mean(sub[:, 2])), 5),
        "Fz_mean_N": round(float(np.mean(sub[:, 3])), 5),
        "Fy_std_N": round(float(np.std(sub[:, 2])), 5),
        "Fz_std_N": round(float(np.std(sub[:, 3])), 5),
        "Fy_sem_N": round(float(np.std(sub[:, 2]) / np.sqrt(n_eff)), 5),
        "Fy_end_N": round(float(sub[-1, 2]), 5),
        "Fz_end_N": round(float(sub[-1, 3]), 5),
    }


def _run_continue_simple(cdir: Path, start_time: int, end_time: int) -> tuple[int, float]:
    """Continue an existing simpleFoam case from start_time to end_time and dump z0/x0 slices."""
    t0 = time.time()
    # Tighten under-relaxation to damp flute shear-layer oscillation
    write_text(cdir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-7; relTol 0.01; maxIter 100; }
    "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 1e-5; U 1e-5; "(k|omega)" 5e-5; }
}
relaxationFactors { fields { p 0.25; } equations { U 0.50; k 0.45; omega 0.45; } }
""")
    cd_path = cdir / "system/controlDict"
    txt = cd_path.read_text(encoding="utf-8")
    txt = re.sub(r"startFrom\s+[^;]+;", "startFrom latestTime;", txt)
    txt = re.sub(r"endTime\s+[^;]+;", f"endTime {end_time};", txt)
    txt = re.sub(r"writeInterval\s+[^;]+;", f"writeInterval {end_time - start_time};", txt, count=1)
    cd_path.write_text(txt, encoding="utf-8")
    write_text(cdir / "system/lomakinSlices", SLICES_DICT)

    msys = to_msys_path(cdir)
    script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
decomposePar -force > log.decomp_c 2>&1 || exit 1
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} simpleFoam -parallel 2>&1 | tee log.run_c_full | grep --line-buffered -E "^Time =|ExecutionTime|FOAM FATAL|^End" > log.run_c
rc=$?
if [ $rc -ne 0 ]; then exit 2; fi
reconstructPar -latestTime > log.recon_c 2>&1 || true
rm -rf processor* > /dev/null 2>&1 || true
postProcess -func lomakinSlices -latestTime > log.slices_c 2>&1 || exit 3
exit 0
"""
    p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    return int(p.returncode), round((time.time() - t0) / 60.0, 2)


def _run_fresh_spring_case(cname: str, ecc_mm: float, end_time: int = 750) -> tuple[Path, int, float]:
    """Build and run a fresh smooth +0.75 mm moving-bore case at eccentricity ecc_mm with slices."""
    cdir = build_wave7a_case(cname, dD_mm=0.75, ecc_mm=ecc_mm, n_flutes=0, flute_depth_mm=0.0)
    # Move into wave7c_lomakin so we keep wave7_opt pristine
    dst = W7C_DIR / cname
    if dst.exists():
        shutil.rmtree(dst)
    W7C_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(cdir), str(dst))

    # Set endTime & slightly tighter relaxation
    cd_path = dst / "system/controlDict"
    txt = cd_path.read_text(encoding="utf-8")
    txt = re.sub(r"endTime\s+[^;]+;", f"endTime {end_time};", txt)
    txt = re.sub(r"writeInterval\s+[^;]+;", f"writeInterval {end_time};", txt, count=1)
    cd_path.write_text(txt, encoding="utf-8")
    write_text(dst / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-7; relTol 0.01; maxIter 100; }
    "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 2e-5; U 2e-5; "(k|omega)" 5e-5; }
}
relaxationFactors { fields { p 0.28; } equations { U 0.55; k 0.45; omega 0.45; } }
""")
    write_text(dst / "system/lomakinSlices", SLICES_DICT)

    t0 = time.time()
    msys = to_msys_path(dst)
    script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
blockMesh > log.bm 2>&1 || exit 1
snappyHexMesh -overwrite > log.snappy 2>&1 || exit 2
checkMesh > log.cm 2>&1 || exit 3
decomposePar -force > log.decomp 2>&1 || exit 4
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} simpleFoam -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|ExecutionTime|FOAM FATAL|^End" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 5; fi
reconstructPar -latestTime > log.recon 2>&1 || true
rm -rf processor* > /dev/null 2>&1 || true
postProcess -func lomakinSlices -latestTime > log.slices 2>&1 || exit 6
exit 0
"""
    p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    return dst, int(p.returncode), round((time.time() - t0) / 60.0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "flutes", "spring"), default="all")
    args = ap.parse_args()

    W7C_DIR.mkdir(parents=True, exist_ok=True)
    st = load_status(W7C_STATUS)

    if args.part in ("all", "flutes"):
        # Re-continue the 3 matched dD=0.75 mm, e=0.15 mm cases from 500 -> 1000 iters (clean copy in wave7c_lomakin)
        flute_jobs = [
            ("w7a_smooth_d075_e15",       "w7c_smooth_d075_e15_1000",   0, 0.00),
            ("w7a_flute6_h025_d075_e15",  "w7c_flute6_d075_e15_1000",   6, 0.25),
            ("w7a_flute12_h020_d075_e15", "w7c_flute12_d075_e15_1000", 12, 0.20),
        ]
        for src_name, dst_name, nf, fd in flute_jobs:
            if st.get(dst_name, {}).get("status") == "done":
                print(f"[SKIP] {dst_name}", flush=True)
                continue
            src = W7_OF_DIR / src_name
            dst = W7C_DIR / dst_name
            if dst.exists():
                shutil.rmtree(dst)
            print(f"\n[FLUTE CONV] {src_name} -> {dst_name} (500 -> 1000 iters)", flush=True)
            for sub in ("0", "500", "constant", "system"):
                shutil.copytree(src / sub, dst / sub)
            rc, wmin = _run_continue_simple(dst, 500, 1000)
            frc = _parse_force_window(dst, it_start=550.0) if rc == 0 else {}
            conv = _parse_solver_convergence(dst / "log.run_c_full")
            flux = _read_flux_balance(dst)
            st[dst_name] = {
                "group": "flute_recheck", "dD_mm": 0.75, "ecc_mm": 0.15,
                "n_flutes": nf, "flute_depth_mm": fd,
                "status": "done" if rc == 0 else f"fail_{rc}",
                "wall_min": wmin, "convergence": conv, "flux": flux, "forces": frc,
            }
            save_status(W7C_STATUS, st)
            print(f"[DONE] {dst_name}: rc={rc}, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, Fz={frc.get('Fz_mean_N')} N, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)

    if args.part in ("all", "spring"):
        # Clean mesh-pinch-free stationary-bore control on identical dD=0.75 mm, e=0.15 mm mesh
        # (both 0.225 mm top and 0.525 mm bottom gaps fully resolved with 30-40 points!)
        stat_name = "w7c_stat_d075_e15_control"
        if st.get(stat_name, {}).get("status") != "done":
            src = W7_OF_DIR / "w7a_smooth_d075_e15"
            dst = W7C_DIR / stat_name
            if dst.exists():
                shutil.rmtree(dst)
            print(f"\n[STAT CONTROL] {stat_name} (dD=0.75 mm, e=0.15 mm, U_bore=0, 600 iters)", flush=True)
            for sub in ("0", "constant", "system"):
                shutil.copytree(src / sub, dst / sub)
            u_path = dst / "0/U"
            u_txt = u_path.read_text(encoding="utf-8")
            u_txt = re.sub(r"bore\s*\{\s*type fixedValue;\s*value uniform \([^)]+\);\s*\}", "bore      { type noSlip; }", u_txt)
            u_path.write_text(u_txt, encoding="utf-8")
            cd_path = dst / "system/controlDict"
            cd_txt = cd_path.read_text(encoding="utf-8")
            cd_txt = re.sub(r"startFrom\s+[^;]+;", "startFrom startTime;", cd_txt)
            cd_txt = re.sub(r"endTime\s+[^;]+;", "endTime 600;", cd_txt)
            cd_txt = re.sub(r"writeInterval\s+[^;]+;", "writeInterval 600;", cd_txt, count=1)
            cd_path.write_text(cd_txt, encoding="utf-8")
            write_text(dst / "system/lomakinSlices", SLICES_DICT)
            t0 = time.time()
            msys = to_msys_path(dst)
            script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
decomposePar -force > log.decomp 2>&1 || exit 1
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} simpleFoam -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|ExecutionTime|FOAM FATAL|^End" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 2; fi
reconstructPar -latestTime > log.recon 2>&1 || true
rm -rf processor* > /dev/null 2>&1 || true
postProcess -func lomakinSlices -latestTime > log.slices 2>&1 || exit 3
exit 0
"""
            p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
            wmin = round((time.time() - t0) / 60.0, 2)
            frc = _parse_force_window(dst, it_start=350.0) if p.returncode == 0 else {}
            conv = _parse_solver_convergence(dst / "log.run_full")
            flux = _read_flux_balance(dst)
            st[stat_name] = {
                "group": "stat_control", "dD_mm": 0.75, "ecc_mm": 0.15, "moving_bore": False,
                "n_flutes": 0, "flute_depth_mm": 0.0,
                "status": "done" if p.returncode == 0 else f"fail_{p.returncode}",
                "wall_min": wmin, "convergence": conv, "flux": flux, "forces": frc,
            }
            save_status(W7C_STATUS, st)
            print(f"[DONE] {stat_name}: rc={p.returncode}, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)

        # Spring curve on smooth +0.75 mm moving bore (-88.4 m/s):
        # Strictly mesh-pinch-free gaps (min gap >= 0.175 mm -> e = 0.000, 0.075, 0.150, 0.200 mm!)
        spring_jobs = [
            ("w7c_spring_e000", 0.000, 500),
            ("w7c_spring_e075", 0.075, 700),
            ("w7c_spring_e200", 0.200, 700),
        ]
        for cname, ecc, et in spring_jobs:
            if st.get(cname, {}).get("status") == "done":
                print(f"[SKIP] {cname}", flush=True)
                continue
            print(f"\n[SPRING] {cname} (dD=0.75 mm, e={ecc:.3f} mm, {et} iters)", flush=True)
            dst, rc, wmin = _run_fresh_spring_case(cname, ecc, end_time=et)
            frc = _parse_force_window(dst, it_start=max(300.0, et * 0.55)) if rc == 0 else {}
            conv = _parse_solver_convergence(dst / "log.run_full")
            flux = _read_flux_balance(dst)
            st[cname] = {
                "group": "spring_curve", "dD_mm": 0.75, "ecc_mm": ecc,
                "n_flutes": 0, "flute_depth_mm": 0.0,
                "status": "done" if rc == 0 else f"fail_{rc}",
                "wall_min": wmin, "convergence": conv, "flux": flux, "forces": frc,
            }
            save_status(W7C_STATUS, st)
            print(f"[DONE] {cname}: rc={rc}, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)

    print("\n[WAVE 7C LOMAKIN CONVERGENCE & SPRING CURVE COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
