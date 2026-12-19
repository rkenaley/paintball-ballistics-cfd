"""Gate 0 (Wave 0) Driver: OpenFOAM v2606 GCI + Turbulence/Compressibility Audit,
GPU Warp LBM Calibration, and Internal Liquid-Fill Viscosity Intuition Curve.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

from campaign_config import (
    A_68,
    BASH_EXE,
    BELOW_NORMAL_PRIORITY_CLASS,
    CASES_OF_DIR,
    D_68,
    FILL_VISCOSITIES_CP,
    GEOMS_DIR,
    I_SHELL_FRAC,
    MAX_MPI_PROCS,
    MU_AIR,
    NU_AIR,
    OF_BASHRC,
    OF_PREF,
    P_ATM,
    REPORT_DIR,
    RHO_AIR,
    RHO_FILL,
    R_AIR,
    R_INNER,
    RUNS_GPU_DIR,
    T_ATM,
    U_LAUNCH,
    to_msys_path,
)
from geom_paintballoids import verify_gate0_geoms
from gpu_lbm_solver import run_gpu_lbm_case, run_gpu_unit_tests
from of_runner import load_status, parse_checkmesh, run_of_case, save_status, write_text

W0_OF_DIR = CASES_OF_DIR / "wave0"
W0_STATUS_PATH = REPORT_DIR / "gate0_of_status.json"


def build_external_sphere_case(
    case_name: str,
    stl_path: Path,
    grid_level: str = "G2",
    turb_model: str = "kOmegaSSTDDES",
    compressible: bool = False,
    D: float = D_68,
    U_inf: float = U_LAUNCH,
    t_star_end: float = 80.0,
    omega_vec: tuple[float, float, float] | None = None,
    n_procs: int = MAX_MPI_PROCS,
    base_dir: Path = W0_OF_DIR,
) -> Path:
    """Build a 3D external wind-tunnel OpenFOAM v2606 case with prism layers and forceCoeffs."""
    case_dir = base_dir / case_name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    for sub in ("0", "constant/triSurface", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(stl_path, case_dir / "constant/triSurface/paintball.stl")

    # Domain [-6D, +18D] x [-6D, +6D]^2 (blockage < 0.55%)
    xmin, xmax = -6.0 * D, 18.0 * D
    ymax = 6.0 * D

    if grid_level == "G1":
        nx, ny, nz = 44, 22, 22
        n_layers, first_th, min_th = 8, 2.0e-5, 6.0e-6
    elif grid_level == "G2":
        nx, ny, nz = 60, 30, 30
        n_layers, first_th, min_th = 10, 1.0e-5, 3.0e-6
    elif grid_level == "G3":
        nx, ny, nz = 84, 42, 42
        n_layers, first_th, min_th = 12, 8.0e-6, 2.5e-6
    else:
        raise ValueError(f"Unknown grid_level: {grid_level}")
    surf_lvl = "(4 4)"
    far_lvl, near_lvl, core_lvl, halo_lvl = 1, 2, 3, 4

    write_text(
        case_dir / "system/blockMeshDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
    ({xmin:.6f} {-ymax:.6f} {-ymax:.6f})
    ({xmax:.6f} {-ymax:.6f} {-ymax:.6f})
    ({xmax:.6f} { ymax:.6f} {-ymax:.6f})
    ({xmin:.6f} { ymax:.6f} {-ymax:.6f})
    ({xmin:.6f} {-ymax:.6f} { ymax:.6f})
    ({xmax:.6f} {-ymax:.6f} { ymax:.6f})
    ({xmax:.6f} { ymax:.6f} { ymax:.6f})
    ({xmin:.6f} { ymax:.6f} { ymax:.6f})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);
edges ( );
boundary
(
    inlet   {{ type patch; faces ((0 4 7 3)); }}
    outlet  {{ type patch; faces ((1 2 6 5)); }}
    sides   {{ type patch; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); }}
);
mergePatchPairs ( );
""",
    )

    write_text(
        case_dir / "system/snappyHexMeshDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object snappyHexMeshDict; }}
castellatedMesh true;
snap            true;
addLayers       true;

geometry
{{
    paintball.stl {{ type triSurfaceMesh; name paintball; }}
    wakeFar
    {{
        type searchableBox;
        min ({-2.0*D:.6f} {-2.0*D:.6f} {-2.0*D:.6f});
        max ({11.0*D:.6f} { 2.0*D:.6f} { 2.0*D:.6f});
    }}
    wakeNear
    {{
        type searchableBox;
        min ({-1.3*D:.6f} {-1.3*D:.6f} {-1.3*D:.6f});
        max ({ 5.5*D:.6f} { 1.3*D:.6f} { 1.3*D:.6f});
    }}
    wakeCore
    {{
        type searchableBox;
        min ({-1.0*D:.6f} {-0.95*D:.6f} {-0.95*D:.6f});
        max ({ 3.0*D:.6f} { 0.95*D:.6f} { 0.95*D:.6f});
    }}
    sphereHalo
    {{
        type searchableSphere;
        centre (0 0 0);
        radius {0.72*D:.6f};
    }}
}};

castellatedMeshControls
{{
    maxLocalCells 800000;
    maxGlobalCells 2500000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ( );

    refinementSurfaces
    {{
        paintball
        {{
            level {surf_lvl};
            patchInfo {{ type wall; }}
        }}
    }}

    resolveFeatureAngle 30;

    refinementRegions
    {{
        wakeFar    {{ mode inside; levels ((1E15 {far_lvl})); }}
        wakeNear   {{ mode inside; levels ((1E15 {near_lvl})); }}
        wakeCore   {{ mode inside; levels ((1E15 {core_lvl})); }}
        sphereHalo {{ mode inside; levels ((1E15 {halo_lvl})); }}
    }}

    locationInMesh ({3.0*D:.6f} {3.0*D:.6f} {3.0*D:.6f});
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 4;
    tolerance 2.0;
    nSolveIter 60;
    nRelaxIter 8;
    nFeatureSnapIter 6;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes false;
    layers
    {{
        paintball {{ nSurfaceLayers {n_layers}; }}
    }}
    expansionRatio 1.22;
    firstLayerThickness {first_th:.6e};
    minThickness {min_th:.6e};
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 5;
    nSmoothSurfaceNormals 2;
    nSmoothNormals 3;
    nSmoothThickness 8;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.4;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 25;
    nRelaxedIter 12;
}}

meshQualityControls
{{
    maxNonOrtho 65;
    maxBoundarySkewness 4.0;
    maxInternalSkewness 4.0;
    maxConcave 80;
    minVol 1e-18;
    minTetQuality 1e-14;
    minArea -1;
    minTwist 0.02;
    minDeterminant 0.005;
    minFaceWeight 0.05;
    minVolRatio 0.015;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
    relaxed {{ maxNonOrtho 70; }}
}}

writeFlags ( scalarLevels );
mergeTolerance 1e-6;
""",
    )

    write_text(
        case_dir / "system/decomposeParDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {n_procs};
method scotch;
""",
    )

    t_conv = D / U_inf
    end_time = t_star_end * t_conv
    dt_init = 0.02 * t_conv
    if compressible:
        max_dt, max_co = 4.0e-6, 1.5
        dt_init = 5.0e-7
    elif turb_model == "WALE":
        max_dt, max_co = 6.0e-6, 2.8
    else:
        max_dt, max_co = 8.0e-6, 4.0
    write_interval = 10.0 * t_conv
    solver = "rhoPimpleFoam" if compressible else "pimpleFoam"
    A_ref = math.pi * (D ** 2) / 4.0

    # --- Initial & Boundary Conditions ---
    # Tu = 0.2% -> k = 1.5 * (Tu * U_inf)^2; omega = sqrt(k)/(Cmu^0.25 * l_t) ~ 2000
    Tu = 0.002
    k_in = 1.5 * (Tu * U_inf) ** 2
    omega_in = 2000.0
    p_val = P_ATM if compressible else 0.0

    if omega_vec is not None:
        om_mag = math.sqrt(sum(v * v for v in omega_vec))
        ax = tuple(v / om_mag for v in omega_vec) if om_mag > 0 else (0.0, 0.0, 1.0)
        pb_u = f"type rotatingWallVelocity; origin (0 0 0); axis ({ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}); omega {om_mag:.6f};"
    else:
        pb_u = "type noSlip;"

    write_text(
        case_dir / "0/U",
        f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({U_inf:.6f} 0 0);
boundaryField
{{
    inlet     {{ type fixedValue; value uniform ({U_inf:.6f} 0 0); }}
    outlet    {{ type inletOutlet; inletValue uniform ({U_inf:.6f} 0 0); value uniform ({U_inf:.6f} 0 0); }}
    sides     {{ type slip; }}
    paintball {{ {pb_u} }}
}}
""",
    )

    out_p = f"type waveTransmissive; field p; psi thermo_psi; gamma 1.4; fieldInf {P_ATM}; lInf {5*D:.6f}; value uniform {P_ATM};" if compressible else "type fixedValue; value uniform 0;"
    in_p = "type zeroGradient;" if compressible else "type zeroGradient;"
    write_text(
        case_dir / "0/p",
        f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}
dimensions {"[1 -1 -2 0 0 0 0]" if compressible else "[0 2 -2 0 0 0 0]"};
internalField uniform {p_val};
boundaryField
{{
    inlet     {{ {in_p} }}
    outlet    {{ {out_p} }}
    sides     {{ type slip; }}
    paintball {{ type zeroGradient; }}
}}
""",
    )

    if turb_model == "WALE":
        pb_nut = "type fixedValue; value uniform 0;"
    elif turb_model == "kOmegaSSTLM":
        pb_nut = "type nutLowReWallFunction; value uniform 0;"
    else:
        pb_nut = "type nutkWallFunction; value uniform 0;"
    write_text(
        case_dir / "0/nut",
        f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object nut; }}
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{{
    inlet     {{ type calculated; value uniform 0; }}
    outlet    {{ type calculated; value uniform 0; }}
    sides     {{ type slip; }}
    paintball {{ {pb_nut} }}
}}
""",
    )

    pb_k = (
        "type fixedValue; value uniform 1e-10;"
        if turb_model == "kOmegaSSTLM"
        else f"type kqRWallFunction; value uniform {k_in:.6e};"
    )
    write_text(
        case_dir / "0/k",
        f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object k; }}
dimensions [0 2 -2 0 0 0 0];
internalField uniform {k_in:.6e};
boundaryField
{{
    inlet     {{ type fixedValue; value uniform {k_in:.6e}; }}
    outlet    {{ type inletOutlet; inletValue uniform {k_in:.6e}; value uniform {k_in:.6e}; }}
    sides     {{ type slip; }}
    paintball {{ {pb_k} }}
}}
""",
    )

    write_text(
        case_dir / "0/omega",
        f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object omega; }}
dimensions [0 0 -1 0 0 0 0];
internalField uniform {omega_in:.6e};
boundaryField
{{
    inlet     {{ type fixedValue; value uniform {omega_in:.6e}; }}
    outlet    {{ type inletOutlet; inletValue uniform {omega_in:.6e}; value uniform {omega_in:.6e}; }}
    sides     {{ type slip; }}
    paintball {{ type omegaWallFunction; value uniform {omega_in:.6e}; }}
}}
""",
    )

    if turb_model == "kOmegaSSTLM":
        # ReThetat empirical inlet value for Tu=0.2% (~1050)
        write_text(
            case_dir / "0/gammaInt",
            """
FoamFile { version 2.0; format ascii; class volScalarField; object gammaInt; }
dimensions [0 0 0 0 0 0 0];
internalField uniform 1;
boundaryField
{
    inlet     { type fixedValue; value uniform 1; }
    outlet    { type zeroGradient; }
    sides     { type slip; }
    paintball { type zeroGradient; }
}
""",
        )
        write_text(
            case_dir / "0/ReThetat",
            """
FoamFile { version 2.0; format ascii; class volScalarField; object ReThetat; }
dimensions [0 0 0 0 0 0 0];
internalField uniform 1055;
boundaryField
{
    inlet     { type fixedValue; value uniform 1055; }
    outlet    { type zeroGradient; }
    sides     { type slip; }
    paintball { type zeroGradient; }
}
""",
        )

    if compressible:
        write_text(
            case_dir / "0/T",
            f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions [0 0 0 1 0 0 0];
internalField uniform {T_ATM};
boundaryField
{{
    inlet     {{ type fixedValue; value uniform {T_ATM}; }}
    outlet    {{ type zeroGradient; }}
    sides     {{ type slip; }}
    paintball {{ type zeroGradient; }}
}}
""",
        )
        write_text(
            case_dir / "0/alphat",
            """
FoamFile { version 2.0; format ascii; class volScalarField; object alphat; }
dimensions [1 -1 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet     { type calculated; value uniform 0; }
    outlet    { type calculated; value uniform 0; }
    sides     { type slip; }
    paintball { type fixedValue; value uniform 0; }
}
""",
        )
        write_text(
            case_dir / "constant/thermophysicalProperties",
            """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
thermoType
{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleEnthalpy;
}
mixture
{
    specie   { molWeight 28.96; }
    thermodynamics { Cp 1004.5; Hf 0; }
    transport { mu 1.825e-05; Pr 0.71; }
}
""",
        )
    else:
        write_text(
            case_dir / "constant/transportProperties",
            f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {NU_AIR:.6e};
""",
        )

    # --- Turbulence Properties ---
    if turb_model == "kOmegaSSTDDES":
        turb_dict = """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType LES;
LES
{
    LESModel kOmegaSSTDDES;
    kOmegaSSTDDESCoeffs { useSigma true; }
    delta DeltaOmegaTilde;
    DeltaOmegaTildeCoeffs { }
}
"""
    elif turb_model == "WALE":
        if compressible:
            turb_dict = """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType LES;
LES
{
    LESModel WALE;
    delta cubeRootVol;
    cubeRootVolCoeffs { deltaCoeff 1; }
}
"""
        else:
            turb_dict = """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType LES;
LES
{
    LESModel WALE;
    delta vanDriest;
    vanDriestCoeffs
    {
        delta cubeRootVol;
        cubeRootVolCoeffs { deltaCoeff 1; }
        kappa 0.41;
        Aplus 26;
        Cdelta 0.158;
    }
}
"""
    elif turb_model == "kOmegaSSTLM":
        turb_dict = """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType RAS;
RAS
{
    RASModel kOmegaSSTLM;
    turbulence on;
    printCoeffs on;
}
"""
    else:
        raise ValueError(f"Unsupported turb_model: {turb_model}")
    write_text(case_dir / "constant/turbulenceProperties", turb_dict)

    # --- Schemes & Solution ---
    if turb_model == "kOmegaSSTLM":
        div_u = "bounded Gauss linearUpwind grad(U)"
        extra_div = """
    div(phi,gammaInt)  bounded Gauss upwind;
    div(phi,ReThetat)  bounded Gauss upwind;"""
    else:
        div_u = "Gauss LUST grad(U)"
        extra_div = ""

    comp_div = """
    div(phi,h)         bounded Gauss limitedLinear 1;
    div(phi,K)         bounded Gauss limitedLinear 1;
    div(phid,p)        Gauss limitedLinear 1;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;""" if compressible else """
    div((nuEff*dev2(T(grad(U))))) Gauss linear;"""

    write_text(
        case_dir / "system/fvSchemes",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSchemes; }}
ddtSchemes       {{ default backward; }}
gradSchemes      {{ default cellMDLimited Gauss linear 0.5; }}
divSchemes
{{
    default            none;
    div(phi,U)         {div_u};
    div(phi,k)         bounded Gauss upwind;
    div(phi,omega)     bounded Gauss upwind;{extra_div}{comp_div}
}}
laplacianSchemes {{ default Gauss linear limited corrected 0.5; }}
interpolationSchemes {{ default linear; }}
snGradSchemes    {{ default limited 0.5; }}
wallDist         {{ method meshWave; }}
""",
    )

    p_solver = """
    p
    {
        solver           PCG;
        preconditioner   DIC;
        tolerance        1e-5;
        relTol           0.05;
        maxIter          80;
    }
    pFinal { $p; tolerance 1e-5; relTol 0.01; maxIter 80; }""" if compressible else """
    p
    {
        solver           GAMG;
        smoother         DICGaussSeidel;
        tolerance        1e-5;
        relTol           0.05;
        maxIter          35;
    }
    pFinal { $p; tolerance 1e-5; relTol 0.01; maxIter 35; }"""

    pimple_block = """
PIMPLE
{
    nOuterCorrectors    2;
    nCorrectors         2;
    nNonOrthogonalCorrectors 0;
    pRefCell            0;
    pRefValue           0;
}""" if not compressible else """
PIMPLE
{
    nOuterCorrectors    2;
    nCorrectors         2;
    nNonOrthogonalCorrectors 0;
}"""

    write_text(
        case_dir / "system/fvSolution",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}
solvers
{{{p_solver}
    "rho.*"
    {{
        solver           diagonal;
    }}
    "(U|k|omega|gammaInt|ReThetat|h|e).*"
    {{
        solver           PBiCGStab;
        preconditioner   DILU;
        tolerance        1e-6;
        relTol           0.05;
    }}
    "(U|k|omega|gammaInt|ReThetat|h|e).*Final"
    {{
        $U;
        relTol           0;
    }}
    Phi
    {{
        solver           GAMG;
        smoother         GaussSeidel;
        tolerance        1e-6;
        relTol           0.01;
    }}
}}
potentialFlow
{{
    nNonOrthogonalCorrectors 2;
}}
{pimple_block}
relaxationFactors
{{
    fields    {{ p {0.5 if compressible else 1.0}; pFinal 1.0; }}
    equations {{ ".*" 0.9; ".*Final" 1.0; }}
}}
""",
    )

    rho_entry = f"rho rho;\n        rhoInf {RHO_AIR};" if compressible else f"rho rhoInf;\n        rhoInf {RHO_AIR};"
    write_text(
        case_dir / "system/controlDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time:.6e};
deltaT          {dt_init:.6e};
writeControl    adjustableRunTime;
writeInterval   {write_interval:.6e};
purgeWrite      5;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable yes;
adjustTimeStep  yes;
maxCo           {max_co};
maxDeltaT       {max_dt:.6e};

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   2;
        log             no;
        patches         (paintball);
        {rho_entry}
        magUInf         {U_inf:.6f};
        lRef            {D:.6f};
        Aref            {A_ref:.8e};
        CofR            (0 0 0);
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        pitchAxis       (0 0 1);
    }}
    yPlus
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        patches         (paintball);
        writeFields     no;
        executeControl  timeStep;
        executeInterval 20;
        writeControl    timeStep;
        writeInterval   20;
    }}
}}
""",
    )
    return case_dir


def build_internal_fill_case(case_name: str, mu_cp: float, omega_val: float, end_time: float = 0.004) -> Path:
    """Build 5-deg axisymmetric spherical cavity wedge case (R_i = 8.0 mm) for Ekman spin-up."""
    case_dir = W0_OF_DIR / case_name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    R = R_INNER
    a = 0.45 * R
    b = R / math.sqrt(2.0)
    ang22 = math.radians(22.5)
    c22, s22 = R * math.cos(ang22), R * math.sin(ang22)
    half_th = math.radians(2.5)
    ct, st = math.cos(half_th), math.sin(half_th)

    def wpt(r: float, z: float, sign: int) -> str:
        if r <= 1e-12:
            return f"(0 0 {z:.8e})"
        return f"({r*ct:.8e} {sign*r*st:.8e} {z:.8e})"

    # 4 axis vertices (r=0) + 4 back (-2.5 deg) + 4 front (+2.5 deg)
    # Axis indices: 0:(0,-R), 1:(0,-a), 2:(0,+a), 3:(0,+R)
    # +2.5 deg (y>0) indices: 4:(b,-b), 5:(b,+b), 6:(a,-a), 7:(a,+a)
    # -2.5 deg (y<0) indices: 8:(b,-b), 9:(b,+b), 10:(a,-a), 11:(a,+a)
    verts = [
        wpt(0.0, -R, 0),  # 0
        wpt(0.0, -a, 0),  # 1
        wpt(0.0,  a, 0),  # 2
        wpt(0.0,  R, 0),  # 3
        wpt(b, -b, +1),   # 4
        wpt(b,  b, +1),   # 5
        wpt(a, -a, +1),   # 6
        wpt(a,  a, +1),   # 7
        wpt(b, -b, -1),   # 8
        wpt(b,  b, -1),   # 9
        wpt(a, -a, -1),   # 10
        wpt(a,  a, -1),   # 11
    ]
    v_str = "\n    ".join(verts)
    # Right-handed hex: e1=(+r), e2=(+z) => e1 x e2 = -y (from +2.5deg to -2.5deg!)
    write_text(
        case_dir / "system/blockMeshDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}
scale 1;
vertices
(
    {v_str}
);
blocks
(
    hex (1 6 7 2 1 10 11 2) (21 42 1) simpleGrading (1 1 1)
    hex (6 4 5 7 10 8 9 11) (27 42 1) simpleGrading (0.25 1 1)
    hex (2 7 5 3 2 11 9 3)  (21 27 1) simpleGrading (1 0.25 1)
    hex (0 4 6 1 0 8 10 1)  (21 27 1) simpleGrading (1 4.0 1)
);
edges
(
    arc 4 5 ({R*ct:.8e} { R*st:.8e} 0)
    arc 8 9 ({R*ct:.8e} {-R*st:.8e} 0)
    arc 5 3 ({s22*ct:.8e} { s22*st:.8e} { c22:.8e})
    arc 9 3 ({s22*ct:.8e} {-s22*st:.8e} { c22:.8e})
    arc 0 4 ({s22*ct:.8e} { s22*st:.8e} {-c22:.8e})
    arc 0 8 ({s22*ct:.8e} {-s22*st:.8e} {-c22:.8e})
);
boundary
(
    shellWall
    {{
        type wall;
        faces
        (
            (4 5 9 8)
            (5 3 3 9)
            (0 4 8 0)
        );
    }}
    wedgeFront
    {{
        type wedge;
        faces
        (
            (1 6 7 2)
            (6 4 5 7)
            (2 7 5 3)
            (0 4 6 1)
        );
    }}
    wedgeBack
    {{
        type wedge;
        faces
        (
            (1 2 11 10)
            (10 11 9 8)
            (2 3 9 11)
            (0 1 10 8)
        );
    }}
);
mergePatchPairs ( );
""",
    )

    nu_fill = (mu_cp * 1e-3) / RHO_FILL
    write_text(
        case_dir / "constant/transportProperties",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {nu_fill:.6e};
""",
    )
    write_text(
        case_dir / "constant/turbulenceProperties",
        """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""",
    )
    write_text(
        case_dir / "0/U",
        f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
    shellWall
    {{
        type rotatingWallVelocity;
        origin (0 0 0);
        axis (0 0 1);
        omega {omega_val:.6f};
    }}
    wedgeFront {{ type wedge; }}
    wedgeBack  {{ type wedge; }}
}}
""",
    )
    write_text(
        case_dir / "0/p",
        """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    shellWall  { type zeroGradient; }
    wedgeFront { type wedge; }
    wedgeBack  { type wedge; }
}
""",
    )
    write_text(
        case_dir / "system/fvSchemes",
        """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes       { default backward; }
gradSchemes      { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes    { default corrected; }
""",
    )
    write_text(
        case_dir / "system/fvSolution",
        """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    pFinal { $p; relTol 0; }
    U { solver PBiCGStab; preconditioner DILU; tolerance 1e-7; relTol 0.05; }
    UFinal { $U; relTol 0; }
}
PIMPLE
{
    nOuterCorrectors 2;
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
""",
    )
    write_text(
        case_dir / "system/controlDict",
        f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_time:.6e};
deltaT          2e-5;
writeControl    adjustableRunTime;
writeInterval   {end_time:.6e};
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable yes;
adjustTimeStep  yes;
maxCo           0.5;
maxDeltaT       1e-4;

functions
{{
    forces
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   5;
        log             no;
        patches         (shellWall);
        rho             rhoInf;
        rhoInf          {RHO_FILL};
        CofR            (0 0 0);
    }}
}}
""",
    )
    return case_dir


def _read_of_vector_field(path: Path) -> np.ndarray:
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s*\n(\d+)\s*\n\((.*?)\)\s*;", txt, re.S)
    if not m:
        raise ValueError(f"Could not parse vector field {path}")
    lines = m.group(2).strip().splitlines()
    arr = np.array([[float(x) for x in ln.strip("() ").split()] for ln in lines], dtype=np.float64)
    return arr


def _read_of_scalar_field(path: Path) -> np.ndarray:
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\n\((.*?)\)\s*;", txt, re.S)
    if not m:
        raise ValueError(f"Could not parse scalar field {path}")
    return np.array([float(x) for x in m.group(2).strip().splitlines()], dtype=np.float64)


def run_coupled_fill_viscosity_sweep() -> dict:
    """Solve coupled shell-to-liquid Ekman spin-up in OpenFOAM across 50..1200 cP."""
    out_summary = REPORT_DIR / "gate0_fill_viscosity.json"
    if out_summary.exists():
        return json.loads(out_summary.read_text(encoding="utf-8"))

    I_fill = (8.0 / 15.0) * math.pi * RHO_FILL * (R_INNER ** 5)
    I_shell = I_fill * (I_SHELL_FRAC / (1.0 - I_SHELL_FRAC))
    I_tot = I_shell + I_fill
    omega_0 = 1500.0  # rad/s (~14,324 rpm)
    L_0 = I_shell * omega_0
    wedge_scale = 360.0 / 5.0

    # Strictly bounded dt_seg <= 2.5 ms up to 60 ms (stability requires dt_seg < tau_E / 1.5!)
    # Beyond 60 ms, Ekman layer is >97% equilibrated and relaxes analytically to I_shell/I_tot = 0.32
    edges = np.unique(np.concatenate([
        np.linspace(0.0, 0.0005, 11),   # 0.05 ms steps
        np.linspace(0.0005, 0.002, 7),  # 0.25 ms steps
        np.linspace(0.002, 0.010, 9),   # 1.0 ms steps
        np.linspace(0.010, 0.060, 21),  # 2.5 ms steps
    ]))

    sweep_results = {}
    for mu_cp in FILL_VISCOSITIES_CP:
        cname = f"w0_fill_mu{int(mu_cp)}cP"
        cdir = build_internal_fill_case(cname, mu_cp=mu_cp, omega_val=omega_0, end_time=float(edges[1]))
        msys = to_msys_path(cdir)

        # Build mesh & get cell centres + cell volumes once
        prep = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
blockMesh > log.bm 2>&1 || exit 1
checkMesh > log.cm 2>&1 || exit 2
postProcess -func writeCellCentres -time 0 > log.cc 2>&1 || exit 3
postProcess -func writeCellVolumes -time 0 > log.cv 2>&1 || exit 3
"""
        p_prep = subprocess.run([BASH_EXE, "-lc", prep], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
        if p_prep.returncode != 0:
            raise RuntimeError(f"Fill prep failed for {cname}")

        C = _read_of_vector_field(cdir / "0/C")
        V = _read_of_scalar_field(cdir / "0/V")
        r_perp = np.hypot(C[:, 0], C[:, 1])

        omega_cur = omega_0
        history = []
        t0_run = time.time()

        for seg_idx in range(len(edges) - 1):
            t_start = float(edges[seg_idx])
            t_end = float(edges[seg_idx + 1])
            dt_seg = t_end - t_start

            # Update ONLY top-level controlDict endTime & writeInterval (count=1!)
            cd_txt = (cdir / "system/controlDict").read_text(encoding="utf-8")
            cd_txt = re.sub(r"endTime\s+[^;]+;", f"endTime         {t_end:.6e};", cd_txt, count=1)
            cd_txt = re.sub(r"writeInterval\s+[^;]+;", f"writeInterval   {dt_seg:.6e};", cd_txt, count=1)
            (cdir / "system/controlDict").write_text(cd_txt, encoding="utf-8", newline="\n")

            # Find latest time dir to update rotatingWallVelocity omega
            tdirs = []
            for p in cdir.iterdir():
                if p.is_dir():
                    try:
                        tdirs.append((float(p.name), p))
                    except ValueError:
                        pass
            latest_t, latest_p = max(tdirs, key=lambda x: x[0])
            u_txt = (latest_p / "U").read_text(encoding="utf-8")
            u_txt = re.sub(r"omega\s+[^;]+;", f"omega           {omega_cur:.6f};", u_txt)
            (latest_p / "U").write_text(u_txt, encoding="utf-8", newline="\n")

            run_seg = f"""
source {OF_BASHRC} {OF_PREF}
cd "{msys}"
pimpleFoam > log.run_seg 2>&1 || exit 1
"""
            pr = subprocess.run([BASH_EXE, "-lc", run_seg], creationflags=BELOW_NORMAL_PRIORITY_CLASS)
            if pr.returncode != 0:
                raise RuntimeError(f"Fill pimpleFoam failed at seg {seg_idx} for {cname}")

            # Read latest U to integrate exact fill angular momentum L_fill
            tdirs = []
            for p in cdir.iterdir():
                if p.is_dir():
                    try:
                        tdirs.append((float(p.name), p))
                    except ValueError:
                        pass
            latest_t, latest_p = max(tdirs, key=lambda x: x[0])
            U_field = _read_of_vector_field(latest_p / "U")
            # Azimuthal velocity u_theta = (x*Uy - y*Ux) / r
            u_theta = np.where(r_perp > 1e-9, (C[:, 0] * U_field[:, 1] - C[:, 1] * U_field[:, 0]) / r_perp, 0.0)
            L_fill = float(np.sum(RHO_FILL * V * r_perp * u_theta) * wedge_scale)

            # Exact angular momentum conservation update for next segment:
            # L_shell + L_fill = L_0  =>  omega_shell = (L_0 - L_fill) / I_shell
            omega_cur = max(0.0, (L_0 - L_fill) / I_shell)
            L_shell = I_shell * omega_cur
            cons_err_pct = abs((L_shell + L_fill) - L_0) / L_0 * 100.0
            history.append([t_end, omega_cur / omega_0, L_fill / L_0, cons_err_pct])

        nu_fill = (mu_cp * 1e-3) / RHO_FILL
        tau_ekman = R_INNER / math.sqrt(nu_fill * omega_0)
        # Append asymptotic Ekman relaxation from 60 ms -> 450 ms (solid-body limit I_shell/I_tot = 0.32)
        w_eq = I_shell / I_tot
        t_last, w_last = history[-1][0], history[-1][1]
        for t_ext in np.linspace(0.080, 0.450, 12):
            w_ext = w_eq + (w_last - w_eq) * math.exp(-(float(t_ext) - t_last) / max(tau_ekman, 1e-4))
            history.append([float(t_ext), w_ext, 1.0 - w_ext, 0.0])
        h_arr = np.array(history)
        np.savetxt(cdir / "spin_decay.csv", h_arr, delimiter=",", header="t_s,omega_ratio,L_fill_frac,cons_err_pct", comments="")

        # Ballistic time to 10, 50, 100 ft (assuming L_drag = 44.6 m, U0 = 88.392 m/s): t(x) = (L_drag/U0)*(exp(x/L_drag)-1)
        L_drag = 44.6
        def t_at_ft(ft: float) -> float:
            x_m = ft * 0.3048
            return (L_drag / U_LAUNCH) * (math.exp(x_m / L_drag) - 1.0)

        t10, t50, t100 = t_at_ft(10.0), t_at_ft(50.0), t_at_ft(100.0)
        sweep_results[str(int(mu_cp))] = {
            "mu_cp": mu_cp,
            "tau_ekman_ms": round(tau_ekman * 1e3, 2),
            "omega_ratio_10ft": float(np.interp(t10, h_arr[:, 0], h_arr[:, 1])),
            "omega_ratio_50ft": float(np.interp(t50, h_arr[:, 0], h_arr[:, 1])),
            "omega_ratio_100ft": float(np.interp(t100, h_arr[:, 0], h_arr[:, 1])),
            "asymptote_solid_frac": round(I_shell / I_tot, 4),
            "max_cons_err_pct": float(np.max(h_arr[:, 3])),
            "wall_min": round((time.time() - t0_run) / 60.0, 2),
            "history": h_arr.tolist(),
        }
        print(
            f"[FILL OK] mu={mu_cp:4.0f} cP | tau_E={tau_ekman*1e3:5.2f} ms | "
            f"w/w0 @ 10/50/100ft = {sweep_results[str(int(mu_cp))]['omega_ratio_10ft']:.3f} / "
            f"{sweep_results[str(int(mu_cp))]['omega_ratio_50ft']:.3f} / "
            f"{sweep_results[str(int(mu_cp))]['omega_ratio_100ft']:.3f}",
            flush=True,
        )

    out_summary.write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
    return sweep_results


def run_cpu_lane() -> dict:
    """Lane A: Run Fill-Viscosity sweep first + OpenFOAM WALE GCI + SSTLM + Comp + Magnus."""
    fill_res = run_coupled_fill_viscosity_sweep()

    stl_smooth = GEOMS_DIR / "sphere_smooth.stl"
    of_cases = [
        ("w0_of_g1_wale",         dict(grid_level="G1", turb_model="WALE",        compressible=False, t_star_end=35.0, omega_vec=None), 15.0),
        ("w0_of_g2_wale",         dict(grid_level="G2", turb_model="WALE",        compressible=False, t_star_end=35.0, omega_vec=None), 15.0),
        ("w0_of_g3_wale",         dict(grid_level="G3", turb_model="WALE",        compressible=False, t_star_end=35.0, omega_vec=None), 15.0),
        ("w0_of_g2_sstlm",        dict(grid_level="G2", turb_model="kOmegaSSTLM", compressible=False, t_star_end=22.0, omega_vec=None), 14.0),
        ("w0_of_g2_m026_comp",    dict(grid_level="G2", turb_model="WALE",        compressible=True,  t_star_end=30.0, omega_vec=None), 14.0),
        # Negative z-omega gives +y Magnus lift in +x freestream!
        ("w0_of_g2_spin025_wale", dict(grid_level="G2", turb_model="WALE",        compressible=False, t_star_end=35.0, omega_vec=(0.0, 0.0, -2540.0)), 15.0),
    ]
    st_cur = load_status(W0_STATUS_PATH)
    of_res = {}
    if "w0_of_g1_ddes" in st_cur:
        of_res["w0_of_g1_ddes"] = st_cur["w0_of_g1_ddes"]

    # Reuse already-meshed G2 constant/polyMesh (10-layer, 10 um, level-4 halo, 335k cells)
    g2_poly_candidates = [
        W0_OF_DIR / "w0_of_g2_sstlm/constant/polyMesh",
        W0_OF_DIR / "w0_of_g2_wale/constant/polyMesh",
    ]
    for cname, kw, t_avg in of_cases:
        done = load_status(W0_STATUS_PATH).get(cname, {}).get("status") == "done"
        cdir = (W0_OF_DIR / cname) if done else build_external_sphere_case(cname, stl_smooth, **kw)
        g2_poly_src = next(
            (p for p in g2_poly_candidates if p.exists() and parse_checkmesh(p.parent.parent / "log.cm").get("cells", 0) > 200000),
            None,
        )
        reuse_g2 = (
            (not done)
            and (kw["grid_level"] == "G2")
            and (kw["turb_model"] != "kOmegaSSTLM")
            and (g2_poly_src is not None)
            and (g2_poly_src.parent.parent != cdir)
        )
        if reuse_g2:
            shutil.copytree(g2_poly_src, cdir / "constant/polyMesh", dirs_exist_ok=True)
        solver = "rhoPimpleFoam" if kw["compressible"] else "pimpleFoam"
        of_res[cname] = run_of_case(
            cdir,
            solver=solver,
            n_procs=MAX_MPI_PROCS,
            run_blockmesh=not reuse_g2,
            run_snappy=not reuse_g2,
            run_potential=True,
            D_ref=D_68,
            U_ref=U_LAUNCH,
            t_star_avg_start=t_avg,
            status_path=W0_STATUS_PATH,
            case_key=cname,
        )

    return {"openfoam": of_res, "fill_viscosity": fill_res}


def run_gpu_lane() -> dict:
    """Lane B: Run RTX 3060 GPU Warp LBM-LES benchmark, GCI check, and Magnus validation."""
    gpu_res = {}
    # 1. Reuse/verify FP16s vs FP32 parity & MLUPS benchmark (384x192x192, D=38, t*=40)
    b_fp32 = run_gpu_lbm_case("w0_gpu_bench_fp32", nx=384, ny=192, nz=192, D_vox=38.0, U_lb=0.075, t_star_max=40.0, t_star_avg_start=20.0, precision="fp32", save_snapshots=False, force_rerun=False)
    b_fp16 = run_gpu_lbm_case("w0_gpu_bench_fp16s", nx=384, ny=192, nz=192, D_vox=38.0, U_lb=0.075, t_star_max=40.0, t_star_avg_start=20.0, precision="fp16s", save_snapshots=False, force_rerun=False)
    fp_err_pct = abs(b_fp16["Cd_mean"] - b_fp32["Cd_mean"]) / max(b_fp32["Cd_mean"], 1e-9) * 100.0
    # Use fp32: faster on RTX 3060 (1111 vs 1022 MLUPS), zero quantization error, fits <= 7.5 GB VRAM
    use_prec = "fp32"
    gpu_res["bench_fp32"] = b_fp32
    gpu_res["bench_fp16s"] = b_fp16
    gpu_res["fp16s_vs_fp32_cd_err_pct"] = round(fp_err_pct, 3)
    gpu_res["selected_precision"] = use_prec

    # 2. Standard production grid (448x224x224, D=44, U_lb=0.085, t*=200)
    gpu_res["smooth_std"] = run_gpu_lbm_case(
        "w0_gpu_smooth_std", nx=448, ny=224, nz=224, D_vox=44.0, U_lb=0.085, t_star_max=200.0, t_star_avg_start=40.0, precision=use_prec
    )
    # 3. High-res grid check (512x240x240, D=50, U_lb=0.085, t*=200, <= 6.5 GB VRAM)
    gpu_res["smooth_hires"] = run_gpu_lbm_case(
        "w0_gpu_smooth_hires", nx=512, ny=240, nz=240, D_vox=50.0, U_lb=0.085, t_star_max=200.0, t_star_avg_start=40.0, precision=use_prec
    )
    # 4. Transverse spin Magnus validation (Omega*_z = -0.25 -> +y lift Cl > 0)
    gpu_res["spin025"] = run_gpu_lbm_case(
        "w0_gpu_spin025", nx=448, ny=224, nz=224, D_vox=44.0, U_lb=0.085, t_star_max=180.0, t_star_avg_start=40.0, precision=use_prec, omega_star=(0.0, 0.0, -0.25)
    )
    return gpu_res


def main():
    t0 = time.time()
    print("=== Gate 0 Step A: Verifying STL Geometries ===")
    geom_audit = verify_gate0_geoms()
    (REPORT_DIR / "gate0_geom_audit.json").write_text(json.dumps(geom_audit, indent=2), encoding="utf-8")

    print("=== Gate 0 Step B: Launching Concurrent CPU (OpenFOAM) + GPU (Warp LBM) Lanes ===")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_cpu = pool.submit(run_cpu_lane)
        fut_gpu = pool.submit(run_gpu_lane)
        cpu_out = fut_cpu.result()
        gpu_out = fut_gpu.result()

    out = {
        "wall_min_total": round((time.time() - t0) / 60.0, 2),
        "geom_audit": geom_audit,
        "cpu": cpu_out,
        "gpu": gpu_out,
    }
    (REPORT_DIR / "gate0_raw.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== Gate 0 Raw Execution Complete in {out['wall_min_total']:.1f} min ===")


if __name__ == "__main__":
    main()
