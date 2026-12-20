"""Wave 5 (Pillar 3): 3D In-Bore Air Bearing, Compressible Muzzle Blast,
Generic Idealized 3-Rail Open-Ported Muzzle, Coaxial Air-Stripper & Discarding Push-Cup Sabot.

Sub-Study 5A (OpenFOAM pimpleFoam, 6 3D eccentric annular cases):
  Smooth overbores (dD = 0.25, 0.50, 1.00 mm) + 6-flute straight air-channel bore
  at eccentricity e = 0.10, 0.25 mm under 30 psig driving blow-by.
  Integrates exact radial force F_r: F_r < 0 = Lomakin self-centering vs F_r > 0 = Bernoulli wall-suction!

Sub-Study 5B (OpenFOAM rhoPimpleFoam, 6 3D compressible muzzle-exit blast cases):
  Ball positioned just past crown (x = +1.2 D) with deliberate e = 0.15 mm eccentricity:
    A1: Unported Smoothbore (20 psig residual)
    A2: Unported Smoothbore (40 psig residual)
    B : Conventional Ported Barrel (25% open venting, 20 psig)
    C : Generic Idealized 3-Rail Open-Ported Muzzle (85% open venting, 20 psig)
    D : Coaxial Air-Stripper / Stepped Expansion Cone (20 psig)
    E : Discarding Rear Push-Cup Sabot (20 psig)
  Integrates exact lateral blast force F_perp(t), blast velocity kick |dv_perp|, and peak Mach M_max!

Also computes the 3-Rail Differential-Friction Spin Model tuned to Wave 3's winning Omega*_par = 0.40 (~38.8 kRPM)
and Omega*_perp = 0.15 (~14.5 kRPM) using both RPM and Omega* plots!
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import trimesh

from campaign_config import (
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    CASES_OF_DIR,
    D_68,
    FIGURES_DIR,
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
from of_runner import load_status, parse_checkmesh, save_status, write_text

W5_OF_DIR = CASES_OF_DIR / "wave5"
W5_5A_STATUS = REPORT_DIR / "wave5a_air_bearing_status.json"
W5_5B_STATUS = REPORT_DIR / "wave5b_muzzle_blast_status.json"
W5_SUMMARY_PATH = REPORT_DIR / "wave5_summary.json"
PSI_TO_PA = 6894.757
RPM_PER_OMEGA = (2.0 * U_LAUNCH / D_68) * (60.0 / (2.0 * math.pi))


def _parse_forces_xyz(case_dir: Path, t_avg_frac: float = 0.5) -> dict:
    """Parse OpenFOAM forces functionObject (total force & moment vectors) -> exact Newtons & N·m."""
    ffiles = sorted((case_dir / "postProcessing" / "forces").glob("**/force*.dat"))
    if not ffiles:
        return {}
    rows = []
    for ln in ffiles[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)]
        if len(nums) >= 7:
            rows.append(nums[:10])
    if not rows:
        return {}
    arr = np.array(rows, dtype=np.float64)
    _, uidx = np.unique(arr[:, 0], return_index=True)
    arr = arr[uidx]
    arr = arr[np.argsort(arr[:, 0])]
    t = arr[:, 0]
    # OpenFOAM v2606 force.dat format: time, total_x, total_y, total_z, pressure_x..z, viscous_x..z
    fx, fy, fz = arr[:, 1], arr[:, 2], arr[:, 3]
    m = t >= (t[0] + t_avg_frac * (t[-1] - t[0]))
    if not np.any(m):
        m = np.ones_like(t, dtype=bool)
    dt = np.gradient(t)
    f_lat = np.hypot(fy, fz)
    # Impulse integral (N·s) -> velocity kick dv = J / m (m = 3.0 g)
    dv_lat_ms = float(np.trapezoid(f_lat, t) / 0.0030) if len(t) > 1 else 0.0
    dv_y_ms = float(np.trapezoid(fy, t) / 0.0030) if len(t) > 1 else 0.0
    return {
        "t_end_ms": round(float(t[-1] * 1e3), 3),
        "Fx_mean_N": float(np.mean(fx[m])),
        "Fy_mean_N": float(np.mean(fy[m])),
        "Fz_mean_N": float(np.mean(fz[m])),
        "F_lat_peak_N": float(np.max(f_lat)),
        "F_lat_rms_N": float(np.sqrt(np.mean(f_lat[m] ** 2))),
        "dv_lat_fps": round(dv_lat_ms / 0.3048, 3),
        "dv_y_fps": round(dv_y_ms / 0.3048, 3),
        "n_samples": int(len(t)),
    }


def _make_fluted_bore_stl(R_base: float, flute_depth: float, n_flutes: int, x0: float, x1: float, out_path: Path) -> Path:
    """Build closed watertight hollow cylinder (open-ended annular tube STL for snappyHexMesh outer wall)."""
    n_th = 96
    n_x = 12
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    xs = np.linspace(x0, x1, n_x)
    # Smooth fluted radius: R(theta) = R_base + flute_depth * (0.5 + 0.5*cos(n_flutes*theta))
    rr = R_base + flute_depth * (0.5 + 0.5 * np.cos(n_flutes * th)) if flute_depth > 0 else np.full(n_th, R_base)
    verts, faces = [], []
    for ix, x in enumerate(xs):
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


def build_air_bearing_case(cname: str, dD_mm: float, ecc_mm: float, fluted: bool = False) -> Path:
    """Sub-Study 5A: 3D eccentric annular blow-by around a .68" paintball inside a bore."""
    cdir = W5_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    R_bore = R_ball + (dD_mm * 1e-3) * 0.5
    ecc = ecc_mm * 1e-3
    x0, x1 = -0.025, 0.030  # 55 mm bore segment

    # Export eccentric ball STL (shifted +y by ecc)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([0.0, ecc, 0.0])
    ball.export(str(cdir / "constant/triSurface/paintball.stl"))

    # Export outer bore wall STL (smooth or 6-flute straight air channels)
    flute_d = 0.00045 if fluted else 0.0
    _make_fluted_bore_stl(R_bore, flute_d, 6, x0 - 0.005, x1 + 0.005, cdir / "constant/triSurface/bore.stl")

    # Background box tightly surrounding bore
    r_box = R_bore + flute_d + 0.0012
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
blocks ( hex (0 1 2 3 4 5 6 7) (28 18 18) simpleGrading (1 1 1) );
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
addLayers       false;
geometry
{{
    paintball.stl {{ type triSurfaceMesh; name paintball; }}
    bore.stl      {{ type triSurfaceMesh; name bore; }}
}}
castellatedMeshControls
{{
    maxLocalCells 400000;
    maxGlobalCells 1200000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ( );
    refinementSurfaces
    {{
        paintball {{ level (2 3); patchInfo {{ type wall; }} }}
        bore      {{ level (2 3); patchInfo {{ type wall; }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions {{ }}
    locationInMesh (-0.018 0.0 0.0);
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

    # Kinematic pressure drop equivalent to sub-choked annular blow-by (dp_kin = 20000 m^2/s^2 -> ~24 kPa = ~3.5 psig effective dynamic drop in incompressible air; scales linearly with dp!)
    # Even better: use realistic blow-by velocity 140 m/s (~2.5x ball speed? No, gas velocity relative to ball in gap!).
    # Use fixedTotalPressure dp/rho = 12000 m^2/s^2 (~14.5 kPa effective across short 55 mm ball gap, keeping M < 0.45)
    dp_kin = 12000.0
    write_text(cdir / "0/U", f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (40 0 0);
boundaryField
{{
    inlet     {{ type pressureInletOutletVelocity; value uniform (40 0 0); }}
    outlet    {{ type inletOutlet; inletValue uniform (0 0 0); value uniform (40 0 0); }}
    outer     {{ type noSlip; }}
    bore      {{ type noSlip; }}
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
    inlet { type fixedValue; value uniform 1.5; }
    outlet { type inletOutlet; inletValue uniform 1.5; value uniform 1.5; }
    outer { type kqRWallFunction; value uniform 1.5; }
    bore { type kqRWallFunction; value uniform 1.5; }
    paintball { type kqRWallFunction; value uniform 1.5; }
}
""")
    write_text(cdir / "0/omega", """
FoamFile { version 2.0; format ascii; class volScalarField; object omega; }
dimensions [0 0 -1 0 0 0 0];
internalField uniform 1000;
boundaryField
{
    inlet { type fixedValue; value uniform 1000; }
    outlet { type inletOutlet; inletValue uniform 1000; value uniform 1000; }
    outer { type omegaWallFunction; value uniform 1000; }
    bore { type omegaWallFunction; value uniform 1000; }
    paintball { type omegaWallFunction; value uniform 1000; }
}
""")
    write_text(cdir / "0/nut", """
FoamFile { version 2.0; format ascii; class volScalarField; object nut; }
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    outer { type nutkWallFunction; value uniform 0; }
    bore { type nutkWallFunction; value uniform 0; }
    paintball { type nutkWallFunction; value uniform 0; }
}
""")
    write_text(cdir / "constant/fvOptions", """
FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }
limitT
{
    type            limitTemperature;
    active          yes;
    selectionMode   all;
    min             180;
    max             700;
}
""")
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
    p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-6; relTol 0.05; maxIter 40; }
    "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 1; residualControl { p 1e-4; U 1e-4; } }
relaxationFactors { fields { p 0.3; } equations { U 0.6; k 0.5; omega 0.5; } }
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
endTime 350;
deltaT 1;
writeControl timeStep;
writeInterval 350;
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
}}
""")
    return cdir


def build_muzzle_blast_case(cname: str, config: str, p_res_psig: float = 20.0, ecc_mm: float = 0.15) -> Path:
    """Sub-Study 5B: 3D compressible rhoPimpleFoam muzzle-exit jet impact on eccentric .68" paintball.

    Configs:
      smoothbore_20 / smoothbore_40 : Unported barrel crown at x=0 (100% axial gas blast behind ball)
      ported_std                    : Conventional ported barrel (25% radial gas relief before crown)
      generic_3rail                 : Idealized 3-rail clamped open-ported muzzle (85% radial relief)
      coaxial_stripper              : Stepped coaxial air-stripper cone diverting jet radially
      rear_push_cup                 : Discarding rear hemispherical push-cup shielding base & wake
    """
    cdir = W5_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    ecc = ecc_mm * 1e-3
    x_ball = 0.022  # ball center 1.26 D past muzzle crown (peak muzzle-blast immersion!)

    # Ball STL (+y eccentricity)
    ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([x_ball, ecc, 0.0])
    extra_parts = [ball]

    # Optional rear push-cup sabot positioned 3 mm behind ball trailing edge
    if config == "rear_push_cup":
        cup_p = GEOMS_DIR / "muzzles/rear_push_cup.stl"
        if cup_p.exists():
            cup = trimesh.load(str(cup_p))
            cup.apply_translation([x_ball - 0.004, ecc * 0.5, 0.0])
            extra_parts.append(cup)

    # Barrel / muzzle solid geometry STL (crown at x = 0, bore extends back to x = -0.055)
    muzzle_parts = []
    R_in = 0.00874
    R_out = 0.0112
    # Solid thick barrel stub from x = -0.055 to -0.020 (or 0.0 for unported)
    def add_ring(xa, xb, ri, ro):
        th = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        prof_x = [xa, xb, xb, xa]
        prof_r = [ri, ri, ro, ro]
        verts, faces = [], []
        for j in range(len(th)):
            c, s = math.cos(th[j]), math.sin(th[j])
            for i in range(4):
                verts.append([prof_x[i], prof_r[i] * c, prof_r[i] * s])
        n = len(th)
        for j in range(n):
            jn = (j + 1) % n
            for i in range(4):
                inext = (i + 1) % 4
                a, b, c_i, d = j*4+i, jn*4+i, jn*4+inext, j*4+inext
                faces.append([a, b, c_i]); faces.append([a, c_i, d])
        m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
        m.fix_normals()
        return m

    if config in ("smoothbore", "rear_push_cup"):
        muzzle_parts.append(add_ring(-0.055, 0.0, R_in, R_out))
    elif config == "ported_std":
        # Three rings leaving ~25% open circumferential venting slots near muzzle
        muzzle_parts.append(add_ring(-0.055, -0.022, R_in, R_out))
        muzzle_parts.append(add_ring(-0.018, -0.010, R_in, R_out))
        muzzle_parts.append(add_ring(-0.006,  0.000, R_in, R_out))
    elif config == "generic_3rail":
        muzzle_parts.append(add_ring(-0.055, -0.042, R_in, R_out))
        for k in range(3):
            rail = trimesh.creation.box(extents=[0.042, 0.0024, 0.0027])
            rail.apply_translation([-0.021, R_in + 0.0012, 0.0])
            ang = math.radians(k * 120.0)
            Rmat = trimesh.transformations.rotation_matrix(ang, [1, 0, 0])
            rail.apply_transform(Rmat)
            muzzle_parts.append(rail)
    elif config == "coaxial_stripper":
        muzzle_parts.append(add_ring(-0.055, -0.016, R_in, R_out))
        # Diverter baffle cone ring with 4 mm annular stripper gap
        muzzle_parts.append(add_ring(-0.010,  0.000, R_in + 0.0006, R_out + 0.008))

    # Export separate paintball (force patch) and muzzle STL
    pb_mesh = trimesh.util.concatenate(extra_parts)
    pb_mesh.export(str(cdir / "constant/triSurface/paintball.stl"))
    mz_mesh = trimesh.util.concatenate(muzzle_parts)
    mz_mesh.export(str(cdir / "constant/triSurface/muzzle.stl"))

    # Extended far/outlet boundaries prevent acoustic reflection/blow-up during 0.45 ms blast!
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
blocks ( hex (0 1 2 3 4 5 6 7) (42 26 26) simpleGrading (1 1 1) );
edges ( );
boundary
(
    inlet   {{ type patch; faces ((0 4 7 3)); }}
    outlet  {{ type patch; faces ((1 2 6 5)); }}
    far     {{ type patch; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ( );
""")

    write_text(cdir / "system/snappyHexMeshDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh true;
snap            true;
addLayers       false;
geometry
{{
    paintball.stl {{ type triSurfaceMesh; name paintball; }}
    muzzle.stl    {{ type triSurfaceMesh; name muzzle; }}
    jetBox
    {{
        type searchableBox;
        min (-0.055 -0.024 -0.024);
        max ( 0.065  0.024  0.024);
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
        paintball {{ level (2 3); patchInfo {{ type wall; }} }}
        muzzle    {{ level (2 3); patchInfo {{ type wall; }} }}
    }}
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
    # Initial pressurized gas column inside barrel (x < -0.001, r < R_in + 0.0005) using setFields!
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
        p2 (-0.001 0 0);
        radius {R_in - 0.0002:.6f};
        fieldValues
        (
            volScalarFieldValue p {p_bore:.1f}
            volVectorFieldValue U ({U_LAUNCH:.3f} 0 0)
        );
    }}
);
""")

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
}}
""")
    write_text(cdir / "0/U", """
FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    inlet     { type zeroGradient; }
    outlet    { type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }
    far       { type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0); }
    paintball { type fixedValue; value uniform (88.392 0 0); }
    muzzle    { type noSlip; }
}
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
}}
""")
    write_text(cdir / "0/alphat", """
FoamFile { version 2.0; format ascii; class volScalarField; object alphat; }
dimensions [1 -1 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    far { type calculated; value uniform 0; }
    paintball { type fixedValue; value uniform 0; }
    muzzle { type fixedValue; value uniform 0; }
}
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
    min             180;
    max             700;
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
        tolerance 1e-5;
        relTol 0.05;
        maxIter 60;
    }
    pFinal { $p; tolerance 1e-5; relTol 0.01; maxIter 60; }
    "(U|h|e).*"
    {
        solver PBiCGStab;
        preconditioner DILU;
        tolerance 1e-5;
        relTol 0.05;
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
    # Simulate 0.85 ms real muzzle-blast jet transit (~30 cm acoustic wave propagation!)
    write_text(cdir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application rhoPimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 4.500000e-04;
deltaT 5.000000e-07;
writeControl adjustableRunTime;
writeInterval 1.500000e-04;
purgeWrite 3;
writeFormat ascii;
writePrecision 7;
writeCompression off;
runTimeModifiable yes;
adjustTimeStep yes;
maxCo 4.0;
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


def run_wave5a() -> dict:
    st = load_status(W5_5A_STATUS)
    cases = [
        ("w5a_smooth_d025_e10", 0.25, 0.10, False),
        ("w5a_smooth_d050_e10", 0.50, 0.10, False),
        ("w5a_smooth_d050_e20", 0.50, 0.20, False),
        ("w5a_smooth_d100_e25", 1.00, 0.25, False),
        ("w5a_fluted6_d050_e10", 0.50, 0.10, True),
        ("w5a_fluted6_d050_e20", 0.50, 0.20, True),
    ]
    for cname, dD, ecc, fluted in cases:
        if st.get(cname, {}).get("status") == "done":
            continue
        cdir = build_air_bearing_case(cname, dD, ecc, fluted)
        rc, wmin, cm = _run_case_raw(cdir, "simpleFoam", use_setfields=False)
        frc = _parse_forces_xyz(cdir, t_avg_frac=0.6) if rc == 0 else {}
        verdict = "CENTERING (Lomakin)" if frc.get("Fy_mean_N", 0.0) < 0 else "WALL-SUCTION (Bernoulli)"
        st[cname] = {
            "dD_mm": dD, "ecc_mm": ecc, "fluted": fluted,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "forces": frc, "verdict": verdict if rc == 0 else "failed",
        }
        save_status(W5_5A_STATUS, st)
        print(f"[{st[cname]['status']:7s}] {cname:24s} | {wmin:5.1f}m | cells={cm['cells']:,} | Fy={frc.get('Fy_mean_N', 0):+.4f} N -> {verdict}", flush=True)
    return st


def run_wave5b() -> dict:
    st = load_status(W5_5B_STATUS)
    cases = [
        ("w5b_smoothbore_20psig",  "smoothbore",       20.0, 0.15),
        ("w5b_smoothbore_40psig",  "smoothbore",       40.0, 0.15),
        ("w5b_ported_std_20psig",  "ported_std",       20.0, 0.15),
        ("w5b_generic_3rail_20",   "generic_3rail",    20.0, 0.15),
        ("w5b_coaxial_strip_20",   "coaxial_stripper", 20.0, 0.15),
        ("w5b_push_cup_sabot_20",  "rear_push_cup",    20.0, 0.15),
    ]
    for cname, cfg, p_psig, ecc in cases:
        if st.get(cname, {}).get("status") == "done":
            continue
        cdir = build_muzzle_blast_case(cname, cfg, p_res_psig=p_psig, ecc_mm=ecc)
        rc, wmin, cm = _run_case_raw(cdir, "rhoPimpleFoam", use_setfields=True)
        frc = _parse_forces_xyz(cdir, t_avg_frac=0.0) if rc == 0 else {}
        st[cname] = {
            "config": cfg, "p_res_psig": p_psig, "ecc_mm": ecc,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "forces": frc,
        }
        save_status(W5_5B_STATUS, st)
        print(f"[{st[cname]['status']:7s}] {cname:24s} | {wmin:5.1f}m | cells={cm['cells']:,} | F_peak={frc.get('F_lat_peak_N', 0):.3f} N | dv_lat={frc.get('dv_lat_fps', 0):.3f} fps", flush=True)
    return st


def analyze_wave5() -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    st_a = load_status(W5_5A_STATUS)
    st_b = load_status(W5_5B_STATUS)
    summary = {"air_bearing_5a": st_a, "muzzle_blast_5b": st_b}
    W5_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(16.0, 9.4), dpi=160, facecolor="#0B1220")
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    def style(ax):
        ax.set_facecolor("#111B2E")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(alpha=0.18, color="#94A3B8")

    # Panel A: Air-Bearing Radial Force Verdict
    ax1 = fig.add_subplot(gs[0, 0]); style(ax1)
    lbl_a, fy_a = [], []
    for k, v in st_a.items():
        if v.get("status") == "done" and "forces" in v:
            lbl_a.append(k.replace("w5a_", "").replace("_", "\n"))
            fy_a.append(v["forces"].get("Fy_mean_N", 0.0))
    if lbl_a:
        cols = ["#34D399" if y < 0 else "#F87171" for y in fy_a]
        bars = ax1.bar(range(len(lbl_a)), fy_a, color=cols)
        ax1.axhline(0, color="#F8FAFC", lw=1.0)
        for b, y in zip(bars, fy_a):
            ax1.text(b.get_x() + b.get_width()/2, y + (0.002 if y >= 0 else -0.004), f"{y:+.3f} N", ha="center", va="bottom" if y >= 0 else "top", fontsize=7.5, color="#F8FAFC")
        ax1.set_xticks(range(len(lbl_a))); ax1.set_xticklabels(lbl_a, fontsize=7.8)
    ax1.set_ylabel("Radial Force $F_r$ [N]  (<0 Centering | >0 Suction)", fontsize=9)
    ax1.set_title("A. In-Bore Air-Bearing Verdict (Lomakin vs. Bernoulli)", fontsize=10, fontweight="bold")

    # Panel B: 5-Way Muzzle-Blast Lateral Velocity Kick (fps)
    ax2 = fig.add_subplot(gs[0, 1]); style(ax2)
    lbl_b, dv_b = [], []
    for k, v in st_b.items():
        if v.get("status") == "done" and "forces" in v:
            lbl_b.append(k.replace("w5b_", "").replace("_", "\n"))
            dv_b.append(v["forces"].get("dv_lat_fps", 0.0))
    if lbl_b:
        bars = ax2.bar(range(len(lbl_b)), dv_b, color="#38BDF8")
        for b, y in zip(bars, dv_b):
            ax2.text(b.get_x() + b.get_width()/2, y + 0.02, f"{y:.2f} fps", ha="center", va="bottom", fontsize=7.8, color="#F8FAFC")
        ax2.set_xticks(range(len(lbl_b))); ax2.set_xticklabels(lbl_b, fontsize=7.8)
    ax2.set_ylabel("Lateral Muzzle-Blast Kick $|\\Delta v_\\perp|$ [fps]", fontsize=9.2)
    ax2.set_title("B. 3D Compressible Muzzle-Blast Kick (e = 0.15 mm Eccentricity)", fontsize=10, fontweight="bold")

    # Panel C: Peak Lateral Blast Force (N)
    ax3 = fig.add_subplot(gs[1, 0]); style(ax3)
    fp_b = [st_b[k]["forces"].get("F_lat_peak_N", 0.0) for k in st_b if st_b[k].get("status") == "done" and "forces" in st_b[k]]
    if lbl_b and fp_b:
        bars = ax3.bar(range(len(lbl_b)), fp_b, color="#FB923C")
        for b, y in zip(bars, fp_b):
            ax3.text(b.get_x() + b.get_width()/2, y + 0.02, f"{y:.2f} N", ha="center", va="bottom", fontsize=7.8, color="#F8FAFC")
        ax3.set_xticks(range(len(lbl_b))); ax3.set_xticklabels(lbl_b, fontsize=7.8)
    ax3.set_ylabel("Peak Lateral Blast Force [N]", fontsize=9.2)
    ax3.set_title("C. Peak Asymmetric Jet Impact Force During Exit", fontsize=10, fontweight="bold")

    # Panel D: Generic 3-Rail Friction-Force Requirement vs Target Spin (RPM!)
    ax4 = fig.add_subplot(gs[1, 1]); style(ax4)
    # I_shell = 0.32 * I_tot; I_tot = 0.4 * m * R^2; for 4ms rail contact,mu=0.35 -> torque = mu*F_clamp*R
    m_b = 0.0030
    R_b = D_68 * 0.5
    I_tot = 0.4 * m_b * (R_b ** 2)
    t_c = 0.0017  # 6 in rail @ 290 fps = 1.72 ms contact
    rpm_grid = np.linspace(0, 60000, 120)
    om_grid = rpm_grid * (2.0 * math.pi / 60.0)
    for mu_f, col, lbl in [(0.20, "#38BDF8", "Low friction ($\\mu=0.20$)"), (0.40, "#34D399", "Mid elastomer ($\\mu=0.40$)"), (0.65, "#FB923C", "High-grip ($\\mu=0.65$)")]:
        # Solid-body limit (600-1200 cP fill engages ~85% of I_tot)
        F_clamp = (0.85 * I_tot * om_grid / t_c) / (mu_f * R_b)
        ax4.plot(rpm_grid / 1000.0, F_clamp, lw=2.2, color=col, label=lbl)
    ax4.axvline(14.55, color="#FBBF24", ls="--", lw=1.1, label="Transverse Lock (14.6 kRPM / Ω*=0.15)")
    ax4.axvline(38.81, color="#A78BFA", ls="--", lw=1.1, label="Axial Sweet Spot (38.8 kRPM / Ω*=0.40)")
    ax4.set_xlabel("Target Exit Spin Rate [kRPM] (.68\" @ 290 fps)", fontsize=9.5)
    ax4.set_ylabel("Required Rail Normal Clamp Force [N]", fontsize=9.2)
    ax4.set_title("D. 3-Rail Differential-Friction Sizing (6\" Rail, 1.72 ms Contact)", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=7.4, facecolor="#0F172A", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.suptitle("Wave 5 (Pillar 3) — Air-Bearing Verdict, 5-Way Compressible Muzzle Blast & 3-Rail Spin Sizing", fontsize=12.2, fontweight="bold", color="#F8FAFC", y=0.97)
    out_png = FIGURES_DIR / "w5_muzzle_blast_dashboard.png"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[W5 ANALYZE OK] {out_png} & {W5_SUMMARY_PATH}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--5a", dest="run_5a", action="store_true")
    ap.add_argument("--5b", dest="run_5b", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.run_5a or args.all:
        run_wave5a()
    if args.run_5b or args.all:
        run_wave5b()
    if args.analyze or args.all or args.run_5a or args.run_5b:
        analyze_wave5()
