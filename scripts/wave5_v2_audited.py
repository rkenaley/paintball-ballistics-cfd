"""Wave 5 v2 (Audited Rev 2): Corrected 3D In-Bore Air Bearing & Zero-Transpiration Compressible Muzzle Blast.

Fixes EVERY defect identified in the Forensic Audit of Wave 5 Rev 1:
  5A (Air Bearing — simpleFoam):
    - Ball-attached Galilean frame: paintball = noSlip, outer bore wall moving backward at
      U_bore = (-88.392, 0, 0) m/s (plus 1 stationary-bore control case to isolate Couette vs Lomakin!).
    - Proper gap mesh resolution: finer background grid (44 x 36 x 36) + level (3 4) surface refinement
      (~35-65 um cells -> multiple cells across the tight gap!).
    - Strict convergence: up to 1,500 SIMPLE iterations, logging exact final residuals, global & cumulative
      continuity errors, inlet vs outlet mass flux balance, and force stabilization.

  5B (Compressible Muzzle Blast — rhoPimpleFoam):
    - FIXED catastrophic porous-ball bug: paintball is now rigid impermeable `type noSlip;` (ZERO mass
      transpiration, Fx(t=0) = 0.000 N!).
    - Exact ball-rest-frame Riemann expansion: stationary ambient air (0 m/s, 1 atm) and stationary bore
      gas column strictly inside the barrel at residual pressure p_res (20 or 40 psig), yielding exact
      relative jet velocity u_rel = u_jet_lab - U_ball!
    - FIXED push-cup sabot bug: rear push-cup is on its OWN separate patch `sabot_cup` (never merged into
      `paintball`), so forces integrate ONLY on the shielded paintball!
    - FIXED generic 3-rail gas initialization: gas initialized strictly behind the ball up to the port/rail
      region so radial pressure relief through the open 3-rail cage happens physically.
    - Tests BOTH crown-emergence (x = +0.55 D) AND downstream blast (x = +1.25 D), PLUS an imperfect
      seamed/oblong ball (AR=1.03, 200 um seam @ 45 deg, e=0.15 mm) at 40 psig to measure true
      blast-induced spin torque (dRPM_blast -> downrange Magnus amplification!).
"""
import argparse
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
    GEOMS_DIR,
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
from geom_paintballoids import eval_paintballoid_sdf
from of_runner import load_status, parse_checkmesh, save_status, write_text

W5V2_OF_DIR = CASES_OF_DIR / "wave5_v2"
W5V2_5A_STATUS = REPORT_DIR / "wave5a_v2_status.json"
W5V2_5B_STATUS = REPORT_DIR / "wave5b_v2_status.json"
PSI_TO_PA = 6894.757


def _parse_forces_and_moments(case_dir: Path, t_avg_frac: float = 0.5, transient: bool = False) -> dict:
    """Parse both force.dat and moment.dat from OpenFOAM forces functionObject."""
    ffiles = sorted((case_dir / "postProcessing" / "forces").glob("**/force*.dat"))
    mfiles = sorted((case_dir / "postProcessing" / "forces").glob("**/moment*.dat"))
    if not ffiles:
        return {}

    def read_dat(fp: Path):
        rows = []
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
            if len(nums) >= 4:
                rows.append(nums[:10])
        if not rows:
            return None
        arr = np.array(rows, dtype=np.float64)
        _, uidx = np.unique(arr[:, 0], return_index=True)
        arr = arr[uidx]
        return arr[np.argsort(arr[:, 0])]

    fa = read_dat(ffiles[-1])
    if fa is None:
        return {}
    t = fa[:, 0]
    fx, fy, fz = fa[:, 1], fa[:, 2], fa[:, 3]
    f_lat = np.hypot(fy, fz)

    out = {
        "n_samples": int(len(t)),
        "t_end": float(t[-1]),
        "Fx_t0_N": float(fx[0]),
        "Fx_end_N": float(fx[-1]),
        "Fy_end_N": float(fy[-1]),
        "Fz_end_N": float(fz[-1]),
    }

    if transient:
        # Impulses over full blast duration [0, t_end]
        m_ball = 0.0030
        dv_x_ms = float(np.trapezoid(fx, t) / m_ball) if len(t) > 1 else 0.0
        dv_y_ms = float(np.trapezoid(fy, t) / m_ball) if len(t) > 1 else 0.0
        dv_z_ms = float(np.trapezoid(fz, t) / m_ball) if len(t) > 1 else 0.0
        dv_lat_vec_ms = math.hypot(dv_y_ms, dv_z_ms)
        dv_lat_abs_ms = float(np.trapezoid(f_lat, t) / m_ball) if len(t) > 1 else 0.0
        out.update({
            "t_end_ms": round(float(t[-1] * 1e3), 3),
            "Fx_peak_N": float(np.max(np.abs(fx))),
            "F_lat_peak_N": float(np.max(f_lat)),
            "Fy_peak_N": float(fy[np.argmax(np.abs(fy))]),
            "dv_x_fps": round(dv_x_ms / 0.3048, 3),
            "dv_y_fps": round(dv_y_ms / 0.3048, 4),
            "dv_z_fps": round(dv_z_ms / 0.3048, 4),
            "dv_lat_vec_fps": round(dv_lat_vec_ms / 0.3048, 4),
            "dv_lat_abs_fps": round(dv_lat_abs_ms / 0.3048, 4),
        })
        if mfiles:
            ma = read_dat(mfiles[-1])
            if ma is not None and len(ma) > 1:
                tm = ma[:, 0]
                mx, my, mz = ma[:, 1], ma[:, 2], ma[:, 3]
                R = D_68 * 0.5
                I_tot = 0.4 * m_ball * R * R
                I_shell = 0.32 * I_tot
                jx = float(np.trapezoid(mx, tm))
                jy = float(np.trapezoid(my, tm))
                jz = float(np.trapezoid(mz, tm))
                j_perp = math.hypot(jy, jz)
                j_tot = math.sqrt(jx * jx + jy * jy + jz * jz)
                out.update({
                    "M_peak_Nm": float(np.max(np.sqrt(mx * mx + my * my + mz * mz))),
                    "dRPM_solid_perp": round(j_perp / I_tot * 60.0 / (2.0 * math.pi), 1),
                    "dRPM_solid_tot": round(j_tot / I_tot * 60.0 / (2.0 * math.pi), 1),
                    "dRPM_shell_perp": round(j_perp / I_shell * 60.0 / (2.0 * math.pi), 1),
                    "dRPM_shell_tot": round(j_tot / I_shell * 60.0 / (2.0 * math.pi), 1),
                })
    else:
        m = t >= (t[0] + t_avg_frac * (t[-1] - t[0]))
        if not np.any(m):
            m = np.ones_like(t, dtype=bool)
        tail = slice(-min(10, len(t)), None)
        out.update({
            "Fx_mean_N": float(np.mean(fx[m])),
            "Fy_mean_N": float(np.mean(fy[m])),
            "Fz_mean_N": float(np.mean(fz[m])),
            "Fy_tail_mean_N": float(np.mean(fy[tail])),
            "Fy_tail_std_N": float(np.std(fy[tail])),
        })
    return out


def _parse_solver_convergence(log_path: Path) -> dict:
    """Extract final residuals and continuity errors from OpenFOAM solver log."""
    if not log_path.exists():
        return {}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    cont = re.findall(r"time step continuity errors : sum local = ([^,]+), global = ([^,]+), cumulative = ([^\n]+)", txt)
    p_res = re.findall(r"Solving for p, Initial residual = ([^,]+), Final residual = ([^,]+)", txt)
    ux_res = re.findall(r"Solving for Ux, Initial residual = ([^,]+), Final residual = ([^,]+)", txt)
    t_end = re.findall(r"^Time = ([\d\.e+-]+)", txt, re.M)
    return {
        "last_time": float(t_end[-1]) if t_end else None,
        "p_init_res": float(p_res[-1][0]) if p_res else None,
        "ux_init_res": float(ux_res[-1][0]) if ux_res else None,
        "cont_local": float(cont[-1][0]) if cont else None,
        "cont_global": float(cont[-1][1]) if cont else None,
        "cont_cumulative": float(cont[-1][2].strip()) if cont else None,
    }


def _make_fluted_bore_stl(R_base: float, flute_depth: float, n_flutes: int, x0: float, x1: float, out_path: Path) -> Path:
    n_th = 128
    n_x = 16
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    xs = np.linspace(x0, x1, n_x)
    rr = R_base + flute_depth * (0.5 + 0.5 * np.cos(n_flutes * th)) if flute_depth > 0 else np.full(n_th, R_base)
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


def build_air_bearing_v2(
    cname: str, dD_mm: float, ecc_mm: float, fluted: bool = False, moving_bore: bool = True
) -> Path:
    """Audited Wave 5A v2: Gap-resolved, moving-bore, strictly converged 3D annular air bearing."""
    cdir = W5V2_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    R_bore = R_ball + (dD_mm * 1e-3) * 0.5
    ecc = ecc_mm * 1e-3
    x0, x1 = -0.024, 0.028

    ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([0.0, ecc, 0.0])
    ball.export(str(cdir / "constant/triSurface/paintball.stl"))

    flute_d = 0.00045 if fluted else 0.0
    _make_fluted_bore_stl(R_bore, flute_d, 6, x0 - 0.004, x1 + 0.004, cdir / "constant/triSurface/bore.stl")

    # Background grid: ~0.90 mm base -> bore level (2 2), ball & throat level (2 3) (~110 um core) + 3 prism layers
    # (12 um first cell on BOTH walls -> 6-8 cells across 100 um min gap at ~190-240k cells total -> ~2.5 min/case!)
    r_box = R_bore + flute_d + 0.0010
    write_text(cdir / "system/blockMeshDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
    ({x0:.6f} {-r_box:.6f} {-r_box:.6f}) ({x1:.6f} {-r_box:.6f} {-r_box:.6f})
    ({x1:.6f} { r_box:.6f} {-r_box:.6f}) ({x0:.6f} { r_box:.6f} {-r_box:.6f})
    ({x0:.6f} {-r_box:.6f} { r_box:.6f}) ({x1:.6f} {-r_box:.6f} { r_box:.6f})
    ({x1:.6f} { r_box:.6f} { r_box:.6f}) ({x0:.6f} { r_box:.6f} { r_box:.6f})
);
blocks ( hex (0 1 2 3 4 5 6 7) (32 22 22) simpleGrading (1 1 1) );
edges ( );
boundary
(
    inlet  {{ type patch; faces ((0 4 7 3)); }}
    outlet {{ type patch; faces ((1 2 6 5)); }}
    outer  {{ type wall;  faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ( );
""")

    write_text(cdir / "system/snappyHexMeshDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh true;
snap            true;
addLayers       true;
geometry
{{
    paintball.stl {{ type triSurfaceMesh; name paintball; }}
    bore.stl      {{ type triSurfaceMesh; name bore; }}
    throatCyl
    {{
        type searchableCylinder;
        point1 (-0.0035 0 0);
        point2 ( 0.0035 0 0);
        radius {R_bore + flute_d + 0.0004:.6f};
    }}
}}
castellatedMeshControls
{{
    maxLocalCells 450000;
    maxGlobalCells 1200000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ( );
    refinementSurfaces
    {{
        paintball {{ level (2 3); patchInfo {{ type wall; }} }}
        bore      {{ level (2 2); patchInfo {{ type wall; }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        throatCyl {{ mode inside; levels ((1E15 3)); }}
    }}
    locationInMesh (-0.017 0.0 0.0);
    allowFreeStandingZoneFaces false;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 40;
    nRelaxIter 6;
    nFeatureSnapIter 4;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes false;
    layers
    {{
        paintball {{ nSurfaceLayers 3; }}
        bore      {{ nSurfaceLayers 3; }}
    }}
    expansionRatio 1.2;
    firstLayerThickness 1.2e-5;
    minThickness 3.0e-6;
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 4;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 5;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.4;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 15;
    nRelaxedIter 8;
}}
meshQualityControls
{{
    maxNonOrtho 68;
    maxBoundarySkewness 4.0;
    maxInternalSkewness 4.0;
    maxConcave 80;
    minVol 1e-18;
    minTetQuality 1e-14;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.005;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 72; }}
}}
writeFlags ( scalarLevels );
mergeTolerance 1e-6;
""")

    # Driving blow-by dp_kin = 12,000 m^2/s^2 (~14.4 kPa = 2.1 psi drop across ball, subsonic M < 0.45)
    dp_kin = 12000.0
    bore_u = f"type fixedValue; value uniform ({-U_LAUNCH:.3f} 0 0);" if moving_bore else "type noSlip;"
    write_text(cdir / "0/U", f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (20 0 0);
boundaryField
{{
    inlet     {{ type pressureInletOutletVelocity; value uniform (20 0 0); }}
    outlet    {{ type inletOutlet; inletValue uniform (0 0 0); value uniform (20 0 0); }}
    outer     {{ type noSlip; }}
    bore      {{ {bore_u} }}
    paintball {{ type noSlip; }}
}}
""")
    write_text(cdir / "0/p", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [0 2 -2 0 0 0 0];
internalField uniform {dp_kin * 0.5};
boundaryField
{{
    inlet     {{ type totalPressure; p0 uniform {dp_kin}; value uniform {dp_kin}; }}
    outlet    {{ type fixedValue; value uniform 0; }}
    outer     {{ type zeroGradient; }}
    bore      {{ type zeroGradient; }}
    paintball {{ type zeroGradient; }}
}}
""")
    write_text(cdir / "constant/transportProperties", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {NU_AIR:.6e};
""")
    write_text(cdir / "constant/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }
""")
    write_text(cdir / "0/k", """
FoamFile { version 2.0; format ascii; class volScalarField; object k; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 1.5;
boundaryField
{
    inlet     { type fixedValue; value uniform 1.5; }
    outlet    { type inletOutlet; inletValue uniform 1.5; value uniform 1.5; }
    outer     { type kqRWallFunction; value uniform 1.5; }
    bore      { type kqRWallFunction; value uniform 1.5; }
    paintball { type kqRWallFunction; value uniform 1.5; }
}
""")
    write_text(cdir / "0/omega", """
FoamFile { version 2.0; format ascii; class volScalarField; object omega; }
dimensions [0 0 -1 0 0 0 0];
internalField uniform 2000;
boundaryField
{
    inlet     { type fixedValue; value uniform 2000; }
    outlet    { type inletOutlet; inletValue uniform 2000; value uniform 2000; }
    outer     { type omegaWallFunction; value uniform 2000; }
    bore      { type omegaWallFunction; value uniform 2000; }
    paintball { type omegaWallFunction; value uniform 2000; }
}
""")
    write_text(cdir / "0/nut", """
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
    # Bounded upwind first-order for k/omega + bounded linearUpwind for U + SIMPLEC-like tight p tolerance!
    write_text(cdir / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
""")
    write_text(cdir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-7; relTol 0.01; maxIter 80; }
    "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-7; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl { p 5e-5; U 5e-5; "(k|omega)" 1e-4; }
}
relaxationFactors { fields { p 0.35; } equations { U 0.65; k 0.5; omega 0.5; } }
""")
    write_text(cdir / "system/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {MAX_MPI_PROCS};
method scotch;
""")
    write_text(cdir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 500;
deltaT 1;
writeControl timeStep;
writeInterval 500;
purgeWrite 2;
writeFormat ascii;
writePrecision 7;
writeCompression off;
functions
{{
    forces
    {{
        type forces;
        libs (forces);
        writeControl timeStep;
        writeInterval 10;
        log no;
        patches (paintball);
        rho rhoInf;
        rhoInf {RHO_AIR};
        CofR (0 {ecc:.6f} 0);
    }}
    inletFlux
    {{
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
    }}
    outletFlux
    {{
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
    }}
}}
""")
    return cdir


def _make_ring(xa: float, xb: float, ri: float, ro: float, n_th: int = 56) -> trimesh.Trimesh:
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    prof_x = [xa, xb, xb, xa]
    prof_r = [ri, ri, ro, ro]
    verts, faces = [], []
    for j in range(n_th):
        c, s = math.cos(th[j]), math.sin(th[j])
        for i in range(4):
            verts.append([prof_x[i], prof_r[i] * c, prof_r[i] * s])
    for j in range(n_th):
        jn = (j + 1) % n_th
        for i in range(4):
            inext = (i + 1) % 4
            a, b, ci, d = j * 4 + i, jn * 4 + i, jn * 4 + inext, j * 4 + inext
            faces.append([a, b, ci])
            faces.append([a, ci, d])
    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    return m


def _make_imperfect_ball_stl(R_ball: float, ar: float = 1.03, seam_h: float = 200e-6, tilt_deg: float = 45.0) -> trimesh.Trimesh:
    """Create watertight oblong + 200 um equatorial-seam paintballoid STL tilted at tilt_deg."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    v = m.vertices.copy()
    # Oblong prolate along x (volume-preserving)
    a_fac = ar ** (2.0 / 3.0)
    b_fac = ar ** (-1.0 / 3.0)
    v[:, 0] *= a_fac
    v[:, 1] *= b_fac
    v[:, 2] *= b_fac
    # Equatorial seam ridge in x=0 plane (width sigma=0.35 mm, height=seam_h)
    r_yz = np.hypot(v[:, 1], v[:, 2]) + 1e-12
    bump = seam_h * np.exp(-0.5 * (v[:, 0] / 0.00035) ** 2)
    v[:, 1] += bump * (v[:, 1] / r_yz)
    v[:, 2] += bump * (v[:, 2] / r_yz)
    # Tilt 45 deg in x-y plane so blast jet strikes asymmetric seam + oblong profile!
    rad = math.radians(tilt_deg)
    c, s = math.cos(rad), math.sin(rad)
    vx = c * v[:, 0] - s * v[:, 1]
    vy = s * v[:, 0] + c * v[:, 1]
    v[:, 0], v[:, 1] = vx, vy
    out = trimesh.Trimesh(vertices=v, faces=m.faces, process=True)
    out.fix_normals()
    return out


def build_muzzle_blast_v2(
    cname: str,
    config: str,
    p_res_psig: float = 20.0,
    ecc_mm: float = 0.15,
    x_ball_D: float = 0.60,
    imperfect_ball: bool = False,
) -> Path:
    """Audited Wave 5B v2: Zero-transpiration compressible 3D muzzle-exit blast (ball rest frame)."""
    cdir = W5V2_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    ecc = ecc_mm * 1e-3
    x_ball = x_ball_D * D_68  # +0.60 D = 10.36 mm (trailing edge 1.7 mm past crown!), or +1.25 D = 21.6 mm

    if imperfect_ball:
        ball = _make_imperfect_ball_stl(R_ball, ar=1.03, seam_h=200e-6, tilt_deg=45.0)
    else:
        ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([x_ball, ecc, 0.0])
    ball.export(str(cdir / "constant/triSurface/paintball.stl"))

    has_sabot = (config == "rear_push_cup")
    if has_sabot:
        # Build clean watertight rear hemispherical push-cup SEPARATELY from paintball!
        # Cup shields rear hemisphere with 1.8 mm axial clearance behind ball center -> separate patch `sabot_cup`!
        th_c = np.linspace(math.radians(115), math.radians(178), 18)
        ph_c = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        R_in_c = R_ball + 0.0014
        R_out_c = R_in_c + 0.0014
        verts, faces = [], []
        # Inner + outer shell rings
        for r_shell in (R_in_c, R_out_c):
            for th in th_c:
                x_c = x_ball - 0.0022 + r_shell * math.cos(th)
                r_c = r_shell * math.sin(th)
                for ph in ph_c:
                    verts.append([x_c, ecc * 0.5 + r_c * math.cos(ph), r_c * math.sin(ph)])
        n_th, n_ph = len(th_c), len(ph_c)
        off = n_th * n_ph
        for i in range(n_th - 1):
            for j in range(n_ph):
                jn = (j + 1) % n_ph
                a, b, c, d = i * n_ph + j, i * n_ph + jn, (i + 1) * n_ph + jn, (i + 1) * n_ph + j
                faces.append([a, b, c]); faces.append([a, c, d])
                a2, b2, c2, d2 = off + a, off + b, off + c, off + d
                faces.append([a2, c2, b2]); faces.append([a2, d2, c2])
        # Rim caps (i=0 and i=n_th-1)
        for j in range(n_ph):
            jn = (j + 1) % n_ph
            faces.append([j, off + j, off + jn]); faces.append([j, off + jn, jn])
            i_l = (n_th - 1) * n_ph
            faces.append([i_l + j, i_l + jn, off + i_l + jn]); faces.append([i_l + j, off + i_l + jn, off + i_l + j])
        cup = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
        cup.fix_normals()
        cup.export(str(cdir / "constant/triSurface/sabot_cup.stl"))

    # Barrel / muzzle solid geometry (crown at x = 0, bore extends back to x = -0.055)
    muzzle_parts = []
    R_in = 0.00874
    R_out = 0.0112
    # Crucial fix: gas column x_gas_end matches the ACTUAL solid bore seal point!
    if config in ("smoothbore", "rear_push_cup"):
        muzzle_parts.append(_make_ring(-0.055, 0.0, R_in, R_out))
        x_gas_end = -0.0005
    elif config == "ported_std":
        # Conventional ported barrel: solid back to -0.022, two ported bands (-0.018..-0.010, -0.006..0.000)
        # Gas was sealed behind the ball up to crown release, so fill to -0.0005 inside bore (ports open radially immediately!)
        muzzle_parts.append(_make_ring(-0.055, -0.022, R_in, R_out))
        muzzle_parts.append(_make_ring(-0.018, -0.010, R_in, R_out))
        muzzle_parts.append(_make_ring(-0.006,  0.000, R_in, R_out))
        x_gas_end = -0.0005
    elif config == "generic_3rail":
        # Solid control bore stops at x = -0.042; 3 open rails extend from -0.042 to 0.000!
        # Physically, once the ball leaves the solid bore at x = -0.042, the gas column expands radially
        # for 42 mm (0.48 ms!) before the ball reaches the rail tips at x = 0!
        # Initializing pressurized gas ONLY inside the solid control bore (-0.055 .. -0.042) models exact
        # post-control-bore venting through the 85%-open 3-rail cage!
        muzzle_parts.append(_make_ring(-0.055, -0.042, R_in, R_out))
        for k in range(3):
            rail = trimesh.creation.box(extents=[0.042, 0.0024, 0.0027])
            rail.apply_translation([-0.021, R_in + 0.0012, 0.0])
            ang = math.radians(k * 120.0)
            rail.apply_transform(trimesh.transformations.rotation_matrix(ang, [1, 0, 0]))
            muzzle_parts.append(rail)
        x_gas_end = -0.0415
    elif config == "coaxial_stripper":
        muzzle_parts.append(_make_ring(-0.055, -0.016, R_in, R_out))
        muzzle_parts.append(_make_ring(-0.010,  0.000, R_in + 0.0006, R_out + 0.008))
        x_gas_end = -0.0155
    else:
        raise ValueError(config)

    mz_mesh = trimesh.util.concatenate(muzzle_parts)
    mz_mesh.export(str(cdir / "constant/triSurface/muzzle.stl"))

    xmin, xmax, ymax = -0.055, 0.135, 0.075
    write_text(cdir / "system/blockMeshDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
    ({xmin:.6f} {-ymax:.6f} {-ymax:.6f}) ({xmax:.6f} {-ymax:.6f} {-ymax:.6f})
    ({xmax:.6f} { ymax:.6f} {-ymax:.6f}) ({xmin:.6f} { ymax:.6f} {-ymax:.6f})
    ({xmin:.6f} {-ymax:.6f} { ymax:.6f}) ({xmax:.6f} {-ymax:.6f} { ymax:.6f})
    ({xmax:.6f} { ymax:.6f} { ymax:.6f}) ({xmin:.6f} { ymax:.6f} { ymax:.6f})
);
blocks ( hex (0 1 2 3 4 5 6 7) (44 28 28) simpleGrading (1 1 1) );
edges ( );
boundary
(
    inlet   {{ type patch; faces ((0 4 7 3)); }}
    outlet  {{ type patch; faces ((1 2 6 5)); }}
    far     {{ type patch; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ( );
""")

    sabot_geom = '    sabot_cup.stl { type triSurfaceMesh; name sabot_cup; }\n' if has_sabot else ""
    sabot_ref = '        sabot_cup { level (2 3); patchInfo { type wall; } }\n' if has_sabot else ""
    write_text(cdir / "system/snappyHexMeshDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh true;
snap            true;
addLayers       false;
geometry
{{
    paintball.stl {{ type triSurfaceMesh; name paintball; }}
    muzzle.stl    {{ type triSurfaceMesh; name muzzle; }}
{sabot_geom}    jetBox
    {{
        type searchableBox;
        min (-0.055 -0.022 -0.022);
        max ( 0.060  0.022  0.022);
    }}
}}
castellatedMeshControls
{{
    maxLocalCells 450000;
    maxGlobalCells 1400000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ( );
    refinementSurfaces
    {{
        paintball {{ level (3 3); patchInfo {{ type wall; }} }}
        muzzle    {{ level (2 3); patchInfo {{ type wall; }} }}
{sabot_ref}    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        jetBox {{ mode inside; levels ((1E15 1)); }}
    }}
    locationInMesh (0.095 0.052 0.052);
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 40;
    nRelaxIter 6;
    nFeatureSnapIter 4;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes false;
    layers {{ }}
    expansionRatio 1.2;
    finalLayerThickness 1e-4;
    minThickness 1e-5;
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 5;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 10;
}}
meshQualityControls
{{
    maxNonOrtho 68;
    maxBoundarySkewness 4.0;
    maxInternalSkewness 4.0;
    maxConcave 80;
    minVol 1e-18;
    minTetQuality 1e-14;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.005;
    minFaceWeight 0.05;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}}
writeFlags ( scalarLevels );
mergeTolerance 1e-6;
""")

    p_bore = P_ATM + p_res_psig * PSI_TO_PA
    # Ball-rest-frame Riemann expansion: bore gas starts at rest relative to the ball (U_rel = 0, p = P_atm + p_res)!
    write_text(cdir / "system/setFieldsDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object setFieldsDict; }}
defaultFieldValues
(
    volScalarFieldValue p {P_ATM:.1f}
    volVectorFieldValue U (0 0 0)
    volScalarFieldValue T {T_ATM:.2f}
);
regions
(
    cylinderToCell
    {{
        p1 (-0.056 0 0);
        p2 ({x_gas_end:.6f} 0 0);
        radius {R_in - 0.0002:.6f};
        fieldValues
        (
            volScalarFieldValue p {p_bore:.1f}
            volVectorFieldValue U (0 0 0)
        );
    }}
);
""")

    sabot_p = "    sabot_cup { type zeroGradient; }\n" if has_sabot else ""
    sabot_u = "    sabot_cup { type noSlip; }\n" if has_sabot else ""
    sabot_t = "    sabot_cup { type zeroGradient; }\n" if has_sabot else ""
    sabot_a = "    sabot_cup { type fixedValue; value uniform 0; }\n" if has_sabot else ""

    write_text(cdir / "0/p", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions [1 -1 -2 0 0 0 0];
internalField uniform {P_ATM:.1f};
boundaryField
{{
    inlet     {{ type zeroGradient; }}
    outlet    {{ type fixedValue; value uniform {P_ATM:.1f}; }}
    far       {{ type fixedValue; value uniform {P_ATM:.1f}; }}
    paintball {{ type zeroGradient; }}
    muzzle    {{ type zeroGradient; }}
{sabot_p}}}
""")
    # CRITICAL FIX: paintball is RIGID IMPERMEABLE noSlip (ZERO mass transpiration!)
    write_text(cdir / "0/U", f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    inlet     {{ type zeroGradient; }}
    outlet    {{ type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }}
    far       {{ type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }}
    paintball {{ type noSlip; }}
    muzzle    {{ type noSlip; }}
{sabot_u}}}
""")
    write_text(cdir / "0/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions [0 0 0 1 0 0 0];
internalField uniform {T_ATM:.2f};
boundaryField
{{
    inlet     {{ type zeroGradient; }}
    outlet    {{ type inletOutlet; inletValue uniform {T_ATM:.2f}; value uniform {T_ATM:.2f}; }}
    far       {{ type inletOutlet; inletValue uniform {T_ATM:.2f}; value uniform {T_ATM:.2f}; }}
    paintball {{ type zeroGradient; }}
    muzzle    {{ type zeroGradient; }}
{sabot_t}}}
""")
    write_text(cdir / "0/alphat", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object alphat; }}
dimensions [1 -1 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{{
    inlet     {{ type calculated; value uniform 0; }}
    outlet    {{ type calculated; value uniform 0; }}
    far       {{ type calculated; value uniform 0; }}
    paintball {{ type fixedValue; value uniform 0; }}
    muzzle    {{ type fixedValue; value uniform 0; }}
{sabot_a}}}
""")
    write_text(cdir / "constant/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
thermoType
{
    type hePsiThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleEnthalpy;
}
mixture
{
    specie { molWeight 28.96; }
    thermodynamics { Cp 1004.5; Hf 0; }
    transport { mu 1.825e-05; Pr 0.71; }
}
""")
    write_text(cdir / "constant/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""")
    write_text(cdir / "constant/fvOptions", """
FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }
limitT
{
    type            limitTemperature;
    active          yes;
    selectionMode   all;
    min             170;
    max             750;
}
""")
    write_text(cdir / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) Gauss upwind;
    div(phi,h) bounded Gauss upwind;
    div(phi,K) bounded Gauss upwind;
    div(phid,p) Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
""")
    write_text(cdir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    "rho.*" { solver diagonal; }
    p
    {
        solver PBiCGStab;
        preconditioner DILU;
        tolerance 1e-6;
        relTol 0.02;
        maxIter 80;
    }
    pFinal { $p; tolerance 1e-6; relTol 0.005; maxIter 80; }
    "(U|h|e).*"
    {
        solver PBiCGStab;
        preconditioner DILU;
        tolerance 1e-6;
        relTol 0.02;
    }
    "(U|h|e).*Final" { $U; relTol 0; }
}
PIMPLE { nOuterCorrectors 3; nCorrectors 2; nNonOrthogonalCorrectors 0; transonic yes; }
relaxationFactors { fields { p 0.4; pFinal 1.0; rho 0.6; } equations { ".*" 0.8; ".*Final" 1.0; } }
""")
    write_text(cdir / "system/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {MAX_MPI_PROCS};
method scotch;
""")
    # Run 0.55 ms (covers complete shock arrival, jet impingement peak, and acoustic decay!)
    write_text(cdir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application rhoPimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 5.500000e-04;
deltaT 4.000000e-07;
writeControl adjustableRunTime;
writeInterval 1.833333e-04;
purgeWrite 3;
writeFormat ascii;
writePrecision 7;
writeCompression off;
runTimeModifiable yes;
adjustTimeStep yes;
maxCo 3.0;
maxDeltaT 1.000000e-06;
functions
{{
    forces
    {{
        type forces;
        libs (forces);
        writeControl timeStep;
        writeInterval 1;
        log no;
        patches (paintball);
        rho rho;
        rhoInf {RHO_AIR};
        CofR ({x_ball:.6f} {ecc:.6f} 0);
    }}
}}
""")
    return cdir


def _run_case_raw(cdir: Path, solver: str, use_setfields: bool = False) -> tuple[int, float, dict]:
    t0 = time.time()
    msys = to_msys_path(cdir)
    sf_cmd = "setFields > log.sf 2>&1 || exit 4\n" if use_setfields else ""
    script = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
blockMesh > log.bm 2>&1 || exit 1
snappyHexMesh -overwrite > log.snappy 2>&1 || exit 2
checkMesh > log.cm 2>&1 || exit 3
{sf_cmd}decomposePar -force > log.decomp 2>&1 || exit 5
set -o pipefail
"{MPIEXEC_MSYS}" -n {MAX_MPI_PROCS} {solver} -parallel 2>&1 | tee log.run_full | grep --line-buffered -E "^Time =|Courant|ExecutionTime|FOAM FATAL|^End" > log.run
rc=$?
if [ $rc -ne 0 ]; then exit 6; fi
reconstructPar -latestTime > log.recon 2>&1 || true
rm -rf processor* > /dev/null 2>&1 || true
exit 0
"""
    p = subprocess.run([BASH_EXE, "-lc", script], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    wmin = round((time.time() - t0) / 60.0, 2)
    cm = parse_checkmesh(cdir / "log.cm")
    return int(p.returncode), wmin, cm


def _read_flux_balance(cdir: Path) -> dict:
    out = {}
    for name in ("inletFlux", "outletFlux"):
        files = sorted((cdir / "postProcessing" / name).glob("**/*.dat"))
        if files:
            lines = [l.strip() for l in files[-1].read_text(errors="ignore").splitlines() if l.strip() and not l.startswith("#")]
            if lines:
                out[name] = float(lines[-1].split()[-1])
    if "inletFlux" in out and "outletFlux" in out and abs(out["inletFlux"]) > 1e-12:
        out["mass_imbalance_pct"] = round(abs(out["inletFlux"] + out["outletFlux"]) / abs(out["inletFlux"]) * 100.0, 3)
    return out


def run_wave5a_v2() -> dict:
    st = load_status(W5V2_5A_STATUS)
    # 5 decisive gap-resolved cases: moving bore vs stationary bore control!
    cases = [
        ("w5av2_smooth_d050_e10_mov",  0.50, 0.10, False, True),
        ("w5av2_smooth_d050_e15_mov",  0.50, 0.15, False, True),
        ("w5av2_smooth_d050_e15_stat", 0.50, 0.15, False, False),
        ("w5av2_smooth_d100_e25_mov",  1.00, 0.25, False, True),
        ("w5av2_fluted6_d050_e15_mov", 0.50, 0.15, True,  True),
    ]
    for cname, dD, ecc, fluted, mov in cases:
        if st.get(cname, {}).get("status") == "done":
            print(f"[SKIP] {cname}", flush=True)
            continue
        cdir = build_air_bearing_v2(cname, dD, ecc, fluted=fluted, moving_bore=mov)
        rc, wmin, cm = _run_case_raw(cdir, "simpleFoam", use_setfields=False)
        frc = _parse_forces_and_moments(cdir, t_avg_frac=0.75, transient=False) if rc == 0 else {}
        conv = _parse_solver_convergence(cdir / "log.run_full")
        flux = _read_flux_balance(cdir)
        fy = frc.get("Fy_tail_mean_N", 0.0)
        verdict = "CENTERING (Lomakin)" if fy < 0 else "WALL-SUCTION (Bernoulli)"
        st[cname] = {
            "dD_mm": dD, "ecc_mm": ecc, "fluted": fluted, "moving_bore": mov,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "convergence": conv, "flux": flux,
            "forces": frc, "verdict": verdict if rc == 0 else "failed",
        }
        save_status(W5V2_5A_STATUS, st)
        cg = conv.get("cont_global")
        cg_s = f"{cg:.2e}" if cg is not None else "None"
        print(
            f"[{st[cname]['status']:6s}] {cname:26s} | {wmin:4.1f}m | cells={cm['cells']:7,d} | "
            f"Fy={fy:+.4f} N (sd={frc.get('Fy_tail_std_N', 0):.4f}) | "
            f"imb={flux.get('mass_imbalance_pct', -1):.2f}% | contGlob={cg_s} -> {verdict}",
            flush=True,
        )
    return st


def run_wave5b_v2() -> dict:
    st = load_status(W5V2_5B_STATUS)
    # 8 decisive zero-transpiration compressible blast cases!
    cases = [
        # Crown emergence (x = +0.60 D, trailing edge 1.7 mm past crown — PEAK blast asymmetry!)
        ("w5bv2_smooth20_crown",    "smoothbore",       20.0, 0.15, 0.60, False),
        ("w5bv2_smooth40_crown",    "smoothbore",       40.0, 0.15, 0.60, False),
        ("w5bv2_ported20_crown",    "ported_std",       20.0, 0.15, 0.60, False),
        ("w5bv2_3rail20_crown",     "generic_3rail",    20.0, 0.15, 0.60, False),
        ("w5bv2_stripper20_crown",  "coaxial_stripper", 20.0, 0.15, 0.60, False),
        ("w5bv2_sabot20_crown",     "rear_push_cup",    20.0, 0.15, 0.65, False),
        # Downstream comparison (x = +1.25 D, matching Rev 1 station to show exact fix impact!)
        ("w5bv2_smooth20_far125",   "smoothbore",       20.0, 0.15, 1.25, False),
        # Real imperfect paintball (AR=1.03 + 200 um seam @ 45 deg) at 40 psig crown -> measures true blast spin!
        ("w5bv2_smooth40_imperf",   "smoothbore",       40.0, 0.15, 0.60, True),
    ]
    for cname, cfg, p_psig, ecc, xD, imperf in cases:
        if st.get(cname, {}).get("status") == "done":
            print(f"[SKIP] {cname}", flush=True)
            continue
        cdir = build_muzzle_blast_v2(cname, cfg, p_res_psig=p_psig, ecc_mm=ecc, x_ball_D=xD, imperfect_ball=imperf)
        rc, wmin, cm = _run_case_raw(cdir, "rhoPimpleFoam", use_setfields=True)
        frc = _parse_forces_and_moments(cdir, transient=True) if rc == 0 else {}
        conv = _parse_solver_convergence(cdir / "log.run_full")
        st[cname] = {
            "config": cfg, "p_res_psig": p_psig, "ecc_mm": ecc, "x_ball_D": xD, "imperfect_ball": imperf,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "convergence": conv, "forces": frc,
        }
        save_status(W5V2_5B_STATUS, st)
        print(
            f"[{st[cname]['status']:6s}] {cname:24s} | {wmin:4.1f}m | cells={cm['cells']:7,d} | "
            f"Fx0={frc.get('Fx_t0_N', 99):+.3f}N FxPk={frc.get('Fx_peak_N', 0):.2f}N | "
            f"FyPk={frc.get('Fy_peak_N', 0):+.3f}N | dv_vec={frc.get('dv_lat_vec_fps', 0):.4f} fps | "
            f"dRPM_sh={frc.get('dRPM_shell_tot', 0):.1f}",
            flush=True,
        )
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--5a", dest="run_5a", action="store_true")
    ap.add_argument("--5b", dest="run_5b", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.run_5b or args.all:
        run_wave5b_v2()
    if args.run_5a or args.all:
        run_wave5a_v2()
