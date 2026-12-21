"""Wave 7D Forensic Audit Verification Suite (3 targeted OpenFOAM v2606 checks):
  1. w7d_stat_d075_1000     : Continue w7c_stat_d075_e15_control (600 -> 1,000 iters) to close unconverged stationary-bore drift.
  2. w7d_flute6_land_e15    : Exact 6-Flute (0.25 mm) on +0.75 mm moving bore (-88.4 m/s), ROTATED 30 deg so ball moves
                              toward a LAND (0.225 mm gap) instead of into a flute trough (0.475 mm gap) -> tests 360-deg azimuthal robustness!
  3. w7d_comp_lomakin_20psig: Compressible transonic/choked moving-bore rhoPimpleFoam check at REAL 20 psig (138 kPa gauge)
                              driving pressure on smooth +0.75 mm, e = +0.15 mm -> verifies real-pressure Lomakin scaling & choked blowby!
"""
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import trimesh

from campaign_config import (
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    CASES_OF_DIR,
    D_68,
    MAX_MPI_PROCS,
    MPIEXEC_MSYS,
    NU_AIR,
    OF_BASHRC,
    OF_PREF,
    P_ATM,
    REPORT_DIR,
    RHO_AIR,
    T_ATM,
    U_LAUNCH,
    to_msys_path,
)
from of_runner import load_status, parse_checkmesh, save_status, write_text
from wave5_v2_audited import PSI_TO_PA, _parse_solver_convergence, _read_flux_balance
from wave7_barrel_optimization import build_wave7a_case
from wave7c_lomakin_converge_and_spring import SLICES_DICT, W7C_DIR, _parse_force_window, _run_continue_simple

W7D_DIR = CASES_OF_DIR / "wave7d_audit"
W7D_STATUS = REPORT_DIR / "wave7d_audit_status.json"


def _make_fluted_bore_phased_stl(
    R_base: float, flute_depth: float, n_flutes: int, phase_deg: float, x0: float, x1: float, out_path: Path
) -> Path:
    n_th = 128
    n_x = 16
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    ph = math.radians(phase_deg)
    xs = np.linspace(x0, x1, n_x)
    rr = R_base + flute_depth * (0.5 + 0.5 * np.cos(n_flutes * (th - ph))) if flute_depth > 0 else np.full(n_th, R_base)
    verts, faces = [], []
    for x in xs:
        for j in range(n_th):
            verts.append([x, rr[j] * math.cos(th[j]), rr[j] * math.sin(th[j])])
    for ix in range(n_x - 1):
        for j in range(n_th):
            jn = (j + 1) % n_th
            a = ix * n_th + j
            b = ix * n_th + jn
            c = (ix + 1) * n_th + jn
            d = (ix + 1) * n_th + j
            faces.append([a, c, b])
            faces.append([a, d, c])
    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(out_path))
    return out_path


def run_stat_continue(st: dict) -> None:
    name = "w7d_stat_d075_1000"
    if st.get(name, {}).get("status") == "done":
        print(f"[SKIP] {name}", flush=True)
        return
    src = W7C_DIR / "w7c_stat_d075_e15_control"
    dst = W7D_DIR / name
    if dst.exists():
        shutil.rmtree(dst)
    print(f"\n[7D-1] Continuing stationary control {src.name} -> {name} (600 -> 1000 iters)", flush=True)
    for sub in ("0", "600", "constant", "system"):
        shutil.copytree(src / sub, dst / sub)
    rc, wmin = _run_continue_simple(dst, 600, 1000)
    frc = _parse_force_window(dst, it_start=750.0) if rc == 0 else {}
    conv = _parse_solver_convergence(dst / "log.run_c_full")
    flux = _read_flux_balance(dst)
    st[name] = {
        "desc": "Stationary bore control on +0.75 mm e=0.15 mm converged to 1000 iters",
        "status": "done" if rc == 0 else f"fail_{rc}",
        "wall_min": wmin, "convergence": conv, "flux": flux, "forces": frc,
    }
    save_status(W7D_STATUS, st)
    print(f"[DONE 7D-1] {name}: rc={rc}, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, Fz={frc.get('Fz_mean_N')} N, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)


def run_flute6_land(st: dict) -> None:
    name = "w7d_flute6_land_e15"
    if st.get(name, {}).get("status") == "done":
        print(f"[SKIP] {name}", flush=True)
        return
    print(f"\n[7D-2] Running 6-Flute (0.25mm) +0.75mm LAND-PHASE (phase=30 deg, ball toward land, 1000 iters)", flush=True)
    # Build base template via build_wave7a_case then move to W7D_DIR and overwrite bore.stl with 30-deg rotated flutes!
    tmp = build_wave7a_case(name, dD_mm=0.75, ecc_mm=0.15, n_flutes=6, flute_depth_mm=0.25)
    dst = W7D_DIR / name
    if dst.exists():
        shutil.rmtree(dst)
    W7D_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(dst))

    R_ball = D_68 * 0.5
    R_bore = R_ball + 0.375e-3
    _make_fluted_bore_phased_stl(
        R_bore, 0.25e-3, 6, phase_deg=30.0, x0=-0.028, x1=0.032, out_path=dst / "constant/triSurface/bore.stl"
    )
    # Run 1,000 iters directly with tightened relaxation matching Wave 7C
    cd_path = dst / "system/controlDict"
    txt = cd_path.read_text(encoding="utf-8")
    txt = re.sub(r"endTime\s+[^;]+;", "endTime 1000;", txt)
    txt = re.sub(r"writeInterval\s+[^;]+;", "writeInterval 1000;", txt, count=1)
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
    residualControl { p 1e-5; U 1e-5; "(k|omega)" 5e-5; }
}
relaxationFactors { fields { p 0.25; } equations { U 0.50; k 0.45; omega 0.45; } }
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
postProcess -func lomakinSlices -latestTime > log.slices 2>&1 || true
exit 0
"""
    p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    wmin = round((time.time() - t0) / 60.0, 2)
    cm = parse_checkmesh(dst / "log.cm")
    frc = _parse_force_window(dst, it_start=550.0) if p.returncode == 0 else {}
    conv = _parse_solver_convergence(dst / "log.run_full")
    flux = _read_flux_balance(dst)
    st[name] = {
        "desc": "6-Flute (0.25mm) +0.75mm rotated 30 deg (ball displaced toward LAND, 0.225mm min gap)",
        "dD_mm": 0.75, "ecc_mm": 0.15, "n_flutes": 6, "flute_depth_mm": 0.25, "phase_deg": 30.0,
        "status": "done" if p.returncode == 0 else f"fail_{p.returncode}",
        "wall_min": wmin, "checkMesh": cm, "convergence": conv, "flux": flux, "forces": frc,
    }
    save_status(W7D_STATUS, st)
    print(f"[DONE 7D-2] {name}: rc={p.returncode}, cells={cm.get('cells')}, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, Fz={frc.get('Fz_mean_N')} N, Q={abs(flux.get('outletFlux',0))*1000:.2f} L/s, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)


def run_compressible_20psig_lomakin(st: dict) -> None:
    """Compressible transonic/choked moving-bore check at real 20 psig driving pressure on reused +0.75mm mesh!"""
    name = "w7d_comp_lomakin_20psig"
    if st.get(name, {}).get("status") == "done":
        print(f"[SKIP] {name}", flush=True)
        return
    print(f"\n[7D-3] Running COMPRESSIBLE 20 psig (138 kPa gauge) moving-bore Lomakin check (reusing +0.75mm e=0.15mm mesh)", flush=True)
    src_mesh = W7C_DIR / "w7c_smooth_d075_e15_1000/constant/polyMesh"
    dst = W7D_DIR / name
    if dst.exists():
        shutil.rmtree(dst)
    for sub in ("0", "constant", "system"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_mesh, dst / "constant/polyMesh")

    p_up = P_ATM + 20.0 * PSI_TO_PA  # 239,220 Pa (2.36 atm -> CHOKED Mach 1 throat!)
    write_text(dst / "0/p", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [1 -1 -2 0 0 0 0];
internalField uniform {0.5 * (p_up + P_ATM):.1f};
boundaryField
{{
    inlet     {{ type fixedValue; value uniform {p_up:.1f}; }}
    outlet    {{ type fixedValue; value uniform {P_ATM:.1f}; }}
    outer     {{ type zeroGradient; }}
    bore      {{ type zeroGradient; }}
    paintball {{ type zeroGradient; }}
}}
""")
    write_text(dst / "0/U", f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (20 0 0);
boundaryField
{{
    inlet     {{ type pressureInletOutletVelocity; value uniform (20 0 0); }}
    outlet    {{ type inletOutlet; inletValue uniform (0 0 0); value uniform (20 0 0); }}
    outer     {{ type noSlip; }}
    bore      {{ type fixedValue; value uniform ({-U_LAUNCH:.3f} 0 0); }}
    paintball {{ type noSlip; }}
}}
""")
    write_text(dst / "0/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions [0 0 0 1 0 0 0];
internalField uniform {T_ATM:.2f};
boundaryField
{{
    inlet     {{ type fixedValue; value uniform {T_ATM:.2f}; }}
    outlet    {{ type inletOutlet; inletValue uniform {T_ATM:.2f}; value uniform {T_ATM:.2f}; }}
    outer     {{ type zeroGradient; }}
    bore      {{ type zeroGradient; }}
    paintball {{ type zeroGradient; }}
}}
""")
    write_text(dst / "0/k", """
FoamFile { version 2.0; format ascii; class volScalarField; object k; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 2.0;
boundaryField
{
    inlet     { type fixedValue; value uniform 2.0; }
    outlet    { type inletOutlet; inletValue uniform 2.0; value uniform 2.0; }
    outer     { type kqRWallFunction; value uniform 2.0; }
    bore      { type kqRWallFunction; value uniform 2.0; }
    paintball { type kqRWallFunction; value uniform 2.0; }
}
""")
    write_text(dst / "0/omega", """
FoamFile { version 2.0; format ascii; class volScalarField; object omega; }
dimensions [0 0 -1 0 0 0 0];
internalField uniform 2500;
boundaryField
{
    inlet     { type fixedValue; value uniform 2500; }
    outlet    { type inletOutlet; inletValue uniform 2500; value uniform 2500; }
    outer     { type omegaWallFunction; value uniform 2500; }
    bore      { type omegaWallFunction; value uniform 2500; }
    paintball { type omegaWallFunction; value uniform 2500; }
}
""")
    write_text(dst / "0/nut", """
FoamFile { version 2.0; format ascii; class volScalarField; object nut; }
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet     { type calculated; value uniform 0; }
    outlet    { type calculated; value uniform 0; }
    outer     { type nutkWallFunction; value uniform 0; }
    bore      { type nutkWallFunction; value uniform 0; }
    paintball { type nutkWallFunction; value uniform 0; }
}
""")
    write_text(dst / "0/alphat", """
FoamFile { version 2.0; format ascii; class volScalarField; object alphat; }
dimensions [1 -1 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet     { type calculated; value uniform 0; }
    outlet    { type calculated; value uniform 0; }
    outer     { type compressible::alphatWallFunction; value uniform 0; }
    bore      { type compressible::alphatWallFunction; value uniform 0; }
    paintball { type compressible::alphatWallFunction; value uniform 0; }
}
""")
    write_text(dst / "constant/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
thermoType { type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }
mixture { specie { molWeight 28.96; } thermodynamics { Cp 1004.5; Hf 0; } transport { mu 1.825e-05; Pr 0.71; } }
""")
    write_text(dst / "constant/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }
""")
    write_text(dst / "constant/fvOptions", """
FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }
limitT { type limitTemperature; active yes; selectionMode all; min 150; max 650; }
""")
    write_text(dst / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss upwind;
    div(phi,h) bounded Gauss upwind;
    div(phi,K) bounded Gauss upwind;
    div(phid,p) Gauss upwind;
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
""")
    write_text(dst / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.05; maxIter 100; }
    "(U|h|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    transonic yes;
    pMin 20000;
    pMax 600000;
}
relaxationFactors { fields { p 0.25; rho 0.4; } equations { U 0.45; h 0.45; k 0.4; omega 0.4; } }
""")
    write_text(dst / "system/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {MAX_MPI_PROCS};
method scotch;
""")
    write_text(dst / "system/controlDict", """
FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application rhoSimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 600;
deltaT 1;
writeControl timeStep;
writeInterval 600;
purgeWrite 2;
writeFormat ascii;
writePrecision 7;
writeCompression off;
functions
{
    forces
    {
        type forces;
        libs (forces);
        writeControl timeStep;
        writeInterval 10;
        log no;
        patches (paintball);
        rho rho;
        rhoInf 1.204;
        CofR (0 0.00015 0);
    }
    inletFlux
    {
        type surfaceFieldValue;
        libs (fieldFunctionObjects);
        writeControl timeStep;
        writeInterval 50;
        writeFields false;
        log no;
        regionType patch;
        name inlet;
        operation sum;
        fields (phi);
    }
    outletFlux
    {
        type surfaceFieldValue;
        libs (fieldFunctionObjects);
        writeControl timeStep;
        writeInterval 50;
        writeFields false;
        log no;
        regionType patch;
        name outlet;
        operation sum;
        fields (phi);
    }
}
""")
    t0 = time.time()
    msys = to_msys_path(dst)
    script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
decomposePar -force > log.decomp 2>&1 || exit 1
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} rhoSimpleFoam -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|ExecutionTime|FOAM FATAL|^End" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 2; fi
reconstructPar -latestTime > log.recon 2>&1 || true
rm -rf processor* > /dev/null 2>&1 || true
exit 0
"""
    p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    wmin = round((time.time() - t0) / 60.0, 2)
    frc = _parse_force_window(dst, it_start=350.0) if p.returncode == 0 else {}
    conv = _parse_solver_convergence(dst / "log.run_full")
    flux = _read_flux_balance(dst)
    # Note: in rhoSimpleFoam, phi is MASS flux [kg/s]! Convert to SL/s by dividing by RHO_AIR!
    mdot_kg_s = abs(flux.get("outletFlux", 0.0))
    q_slps = (mdot_kg_s / RHO_AIR) * 1000.0
    st[name] = {
        "desc": "Compressible choked 20 psig moving-bore Lomakin check (+0.75mm smooth, e=0.15mm)",
        "p_up_psig": 20.0, "dD_mm": 0.75, "ecc_mm": 0.15, "moving_bore": True,
        "status": "done" if p.returncode == 0 else f"fail_{p.returncode}",
        "wall_min": wmin, "convergence": conv, "flux": flux,
        "mdot_kg_s": round(mdot_kg_s, 6), "Q_SL_per_s": round(q_slps, 3),
        "forces": frc,
    }
    save_status(W7D_STATUS, st)
    print(f"[DONE 7D-3] {name}: rc={p.returncode}, Fx={frc.get('Fx_mean_N')} N, Fy={frc.get('Fy_mean_N')} +/- {frc.get('Fy_sem_N')} N, mdot={mdot_kg_s*1e3:.3f} g/s ({q_slps:.2f} SL/s), imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)


def main():
    W7D_DIR.mkdir(parents=True, exist_ok=True)
    st = load_status(W7D_STATUS)
    run_stat_continue(st)
    run_flute6_land(st)
    run_compressible_20psig_lomakin(st)
    print("\n[WAVE 7D FORENSIC CHECKS COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
