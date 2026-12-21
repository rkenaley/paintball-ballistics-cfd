"""Wave 7: Targeted 3D OpenFOAM Barrel Optimization Sweep.

Answers the two exact hardware design questions for maximum zero-spin accuracy:
  7A (Fluted Overbore Geometry — 5 moving-bore simpleFoam cases at matched e = 0.15 mm):
      De-confounds overbore clearance (dD = 0.50, 0.75, 1.00, 1.50 mm) and flute geometry
      (smooth, 6x0.25 mm, 12x0.20 mm, vs existing 6x0.45 mm @ d050) to map radial centering
      stiffness k_r = |Fy|/e [N/mm] vs. blowby air loss Q_leak [L/s].

  7B (Massive Porting 'How Much?' — 3 compressible rhoPimpleFoam cases @ 20 psig, e = 0.15 mm):
      Maps the exact open-area & vent-length knee between 0% smoothbore, 25% ported,
      45% slotted, 65% 4-rib (both full-bore & pre-vented), and 85% 3-rail open cage.
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path
import numpy as np
import trimesh

from campaign_config import (
    CASES_OF_DIR,
    D_68,
    MAX_MPI_PROCS,
    NU_AIR,
    P_ATM,
    REPORT_DIR,
    RHO_AIR,
    T_ATM,
    U_LAUNCH,
)
from of_runner import load_status, save_status, write_text
from wave5_v2_audited import (
    PSI_TO_PA,
    _make_fluted_bore_stl,
    _make_ring,
    _parse_forces_and_moments,
    _parse_solver_convergence,
    _read_flux_balance,
    _run_case_raw,
)

W7_OF_DIR = CASES_OF_DIR / "wave7_opt"
W7A_STATUS = REPORT_DIR / "wave7a_overbore_opt_status.json"
W7B_STATUS = REPORT_DIR / "wave7b_porting_opt_status.json"


def build_wave7a_case(
    cname: str, dD_mm: float, ecc_mm: float = 0.15, n_flutes: int = 0, flute_depth_mm: float = 0.0
) -> Path:
    """Gap-resolved moving-bore (-88.4 m/s) 3D annular air bearing matching Wave 5A v2 exact setup."""
    cdir = W7_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    R_bore = R_ball + (dD_mm * 1e-3) * 0.5
    ecc = ecc_mm * 1e-3
    flute_d = flute_depth_mm * 1e-3 if n_flutes > 0 else 0.0
    x0, x1 = -0.024, 0.028

    ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([0.0, ecc, 0.0])
    ball.export(str(cdir / "constant/triSurface/paintball.stl"))

    _make_fluted_bore_stl(
        R_bore, flute_d, max(1, n_flutes), x0 - 0.004, x1 + 0.004, cdir / "constant/triSurface/bore.stl"
    )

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

    dp_kin = 12000.0
    write_text(cdir / "0/U", f"""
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


def _make_arc_strut(xa: float, xb: float, ri: float, ro: float, th0_rad: float, th1_rad: float, n_arc: int = 8) -> trimesh.Trimesh:
    """Create a watertight curved cylindrical barrel rib spanning [th0, th1] from x=xa to x=xb."""
    ths = np.linspace(th0_rad, th1_rad, n_arc)
    # Build closed cross-section polygon in (y, z) and extrude along x
    pts_2d = []
    for th in ths:
        pts_2d.append([ri * math.cos(th), ri * math.sin(th)])
    for th in reversed(ths):
        pts_2d.append([ro * math.cos(th), ro * math.sin(th)])
    pts_2d = np.array(pts_2d)
    n = len(pts_2d)
    verts = []
    for x in (xa, xb):
        for y, z in pts_2d:
            verts.append([x, y, z])
    faces = []
    # Side walls
    for i in range(n):
        inext = (i + 1) % n
        a, b, c, d = i, inext, n + inext, n + i
        faces.append([a, b, c])
        faces.append([a, c, d])
    # End caps (quad strip between inner and outer arc)
    for k in range(n_arc - 1):
        i0, i1 = k, k + 1
        o0, o1 = 2 * n_arc - 1 - k, 2 * n_arc - 2 - k
        # Front cap (xa)
        faces.append([i0, o0, o1])
        faces.append([i0, o1, i1])
        # Back cap (xb)
        faces.append([n + i0, n + o1, n + o0])
        faces.append([n + i0, n + i1, n + o1])
    m = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    m.fix_normals()
    return m


def build_wave7b_porting_case(
    cname: str,
    open_pct: float,
    port_len_D: float,
    pre_vented: bool,
    p_res_psig: float = 20.0,
    ecc_mm: float = 0.15,
) -> Path:
    """Rigid noSlip compressible muzzle-blast case with parametric 4-rib axial porting."""
    cdir = W7_OF_DIR / cname
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("0", "constant/triSurface", "system"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    R_ball = D_68 * 0.5
    ecc = ecc_mm * 1e-3
    x_ball = 0.60 * D_68
    ball = trimesh.creation.icosphere(subdivisions=5, radius=R_ball)
    ball.apply_translation([x_ball, ecc, 0.0])
    ball.export(str(cdir / "constant/triSurface/paintball.stl"))

    R_in = 0.00874
    R_out = 0.0112
    L_port = port_len_D * D_68
    x_port_start = -L_port

    muzzle_parts = [_make_ring(-0.055, x_port_start, R_in, R_out)]
    # 4 symmetric structural ribs spanning x_port_start .. 0.0 with exact open_pct radial vent area!
    n_ribs = 4
    solid_frac = max(0.10, min(0.95, 1.0 - open_pct / 100.0))
    rib_span = (2.0 * math.pi / n_ribs) * solid_frac
    for k in range(n_ribs):
        # Place ribs at 45, 135, 225, 315 deg so y-axis (eccentricity direction) has clean symmetric ports
        ang_c = math.radians(45.0 + k * 90.0)
        muzzle_parts.append(_make_arc_strut(x_port_start, 0.0, R_in, R_out, ang_c - 0.5 * rib_span, ang_c + 0.5 * rib_span))
    # Thin 2.5 mm crown stabilizer ring at muzzle tip (-0.0025..0.0) for structural realism?
    # Keep open to crown like Lurker/3-rail slotted tip so gas vents cleanly right up to the crown!
    mz_mesh = trimesh.util.concatenate(muzzle_parts)
    mz_mesh.export(str(cdir / "constant/triSurface/muzzle.stl"))

    x_gas_end = (x_port_start + 0.0005) if pre_vented else -0.0005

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

    write_text(cdir / "system/snappyHexMeshDict", """
FoamFile { version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }
castellatedMesh true;
snap            true;
addLayers       false;
geometry
{
    paintball.stl { type triSurfaceMesh; name paintball; }
    muzzle.stl    { type triSurfaceMesh; name muzzle; }
    jetBox
    {
        type searchableBox;
        min (-0.055 -0.022 -0.022);
        max ( 0.060  0.022  0.022);
    }
}
castellatedMeshControls
{
    maxLocalCells 450000;
    maxGlobalCells 1400000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ( );
    refinementSurfaces
    {
        paintball { level (3 3); patchInfo { type wall; } }
        muzzle    { level (2 3); patchInfo { type wall; } }
    }
    resolveFeatureAngle 30;
    refinementRegions
    {
        jetBox { mode inside; levels ((1E15 1)); }
    }
    locationInMesh (0.095 0.052 0.052);
    allowFreeStandingZoneFaces true;
}
snapControls
{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 40;
    nRelaxIter 6;
    nFeatureSnapIter 4;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}
addLayersControls { relativeSizes false; layers { } expansionRatio 1.2; finalLayerThickness 1e-4; minThickness 1e-5; nGrow 0; featureAngle 60; slipFeatureAngle 30; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 5; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 10; }
meshQualityControls { maxNonOrtho 68; maxBoundarySkewness 4.0; maxInternalSkewness 4.0; maxConcave 80; minVol 1e-18; minTetQuality 1e-14; minArea -1; minTwist 0.02; minDeterminant 0.005; minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }
writeFlags ( scalarLevels );
mergeTolerance 1e-6;
""")

    p_bore = P_ATM + p_res_psig * PSI_TO_PA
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
    paintball { type noSlip; }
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
    inlet     { type calculated; value uniform 0; }
    outlet    { type calculated; value uniform 0; }
    far       { type calculated; value uniform 0; }
    paintball { type fixedValue; value uniform 0; }
    muzzle    { type fixedValue; value uniform 0; }
}
""")
    write_text(cdir / "constant/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
thermoType { type hePsiThermo; mixture pureMixture; transport const; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy; }
mixture { specie { molWeight 28.96; } thermodynamics { Cp 1004.5; Hf 0; } transport { mu 1.825e-05; Pr 0.71; } }
""")
    write_text(cdir / "constant/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""")
    write_text(cdir / "constant/fvOptions", """
FoamFile { version 2.0; format ascii; class dictionary; object fvOptions; }
limitT { type limitTemperature; active yes; selectionMode all; min 170; max 750; }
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
    p { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.02; maxIter 80; }
    pFinal { $p; tolerance 1e-6; relTol 0.005; maxIter 80; }
    "(U|h|e).*" { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.02; }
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
    write_text(cdir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application rhoPimpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 5.500000e-04;
deltaT 4.000000e-07;
writeControl adjustableRunTime;
writeInterval 5.500000e-04;
purgeWrite 2;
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


def run_wave7a() -> dict:
    st = load_status(W7A_STATUS)
    cases = [
        ("w7a_smooth_d075_e15",      0.75, 0.15,  0, 0.00),
        ("w7a_smooth_d100_e15",      1.00, 0.15,  0, 0.00),
        ("w7a_smooth_d150_e15",      1.50, 0.15,  0, 0.00),
        ("w7a_flute6_h025_d075_e15", 0.75, 0.15,  6, 0.25),
        ("w7a_flute12_h020_d075_e15",0.75, 0.15, 12, 0.20),
    ]
    for cname, dD, ecc, nf, fd in cases:
        if st.get(cname, {}).get("status") == "done":
            print(f"[SKIP 7A] {cname}", flush=True)
            continue
        print(f"\n[RUN 7A] {cname} (dD={dD:.2f}mm, e={ecc:.2f}mm, flutes={nf}x{fd:.2f}mm)", flush=True)
        cdir = build_wave7a_case(cname, dD, ecc, nf, fd)
        rc, wmin, cm = _run_case_raw(cdir, "simpleFoam", use_setfields=False)
        frc = _parse_forces_and_moments(cdir, t_avg_frac=0.75, transient=False) if rc == 0 else {}
        conv = _parse_solver_convergence(cdir / "log.run_full")
        flux = _read_flux_balance(cdir)
        fy = frc.get("Fy_tail_mean_N", 0.0)
        q_lps = abs(flux.get("outletFlux", 0.0)) * 1000.0
        st[cname] = {
            "dD_mm": dD, "ecc_mm": ecc, "n_flutes": nf, "flute_depth_mm": fd,
            "moving_bore": True,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "convergence": conv, "flux": flux,
            "forces": frc,
            "stiffness_N_per_mm": round(abs(fy) / ecc, 3) if fy < 0 else round(-abs(fy) / ecc, 3),
            "blowby_L_per_s": round(q_lps, 3),
            "verdict": "CENTERING (Lomakin)" if fy < 0 else "WALL-SUCTION (Bernoulli)",
        }
        save_status(W7A_STATUS, st)
        print(f"[DONE 7A] {cname}: rc={rc}, Fy={fy:+.4f} N, k={abs(fy)/ecc:.2f} N/mm, Q={q_lps:.2f} L/s, imb={flux.get('mass_imbalance_pct')}%, {wmin} min", flush=True)
    return st


def run_wave7b() -> dict:
    st = load_status(W7B_STATUS)
    cases = [
        ("w7b_port45_full",   45.0, 2.0, False),
        ("w7b_port65_full",   65.0, 2.0, False),
        ("w7b_port65_vented", 65.0, 2.0, True),
    ]
    for cname, open_pct, plen_D, pre_vent in cases:
        if st.get(cname, {}).get("status") == "done":
            print(f"[SKIP 7B] {cname}", flush=True)
            continue
        print(f"\n[RUN 7B] {cname} (open={open_pct:.0f}%, len={plen_D:.1f}D, pre_vent={pre_vent})", flush=True)
        cdir = build_wave7b_porting_case(cname, open_pct, plen_D, pre_vent)
        rc, wmin, cm = _run_case_raw(cdir, "rhoPimpleFoam", use_setfields=True)
        frc = _parse_forces_and_moments(cdir, transient=True) if rc == 0 else {}
        conv = _parse_solver_convergence(cdir / "log.run_full")
        st[cname] = {
            "open_pct": open_pct, "port_len_D": plen_D, "pre_vented": pre_vent,
            "p_res_psig": 20.0, "ecc_mm": 0.15, "x_ball_D": 0.60,
            "status": "done" if rc == 0 else f"fail_{rc}",
            "wall_min": wmin, "checkMesh": cm, "convergence": conv, "forces": frc,
        }
        save_status(W7B_STATUS, st)
        print(f"[DONE 7B] {cname}: rc={rc}, Fx0={frc.get('Fx_t0_N',0):+.4f}N, FxPk={frc.get('Fx_peak_N',0):.2f}N, dv={frc.get('dv_lat_vec_fps',0):.4f}fps, {wmin} min", flush=True)
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("all", "7a", "7b"), default="all")
    args = ap.parse_args()
    if args.part in ("all", "7a"):
        run_wave7a()
    if args.part in ("all", "7b"):
        run_wave7b()
    print("\n[WAVE 7 BARREL OPTIMIZATION COMPLETE]", flush=True)
