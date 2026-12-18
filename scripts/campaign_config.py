"""Master physical constants, paintballoid catalog, Re/spin matrices, and hardware guardrails."""
from pathlib import Path
import math

BASE_DIR = Path(r"E:\CFD\Cases\paintball_ballistics")
CASES_OF_DIR = BASE_DIR / "cases_of"
RUNS_GPU_DIR = BASE_DIR / "runs_gpu"
GEOMS_DIR = BASE_DIR / "geoms"
FIGURES_DIR = BASE_DIR / "figures"
VIDEOS_DIR = BASE_DIR / "videos"
REPORT_DIR = BASE_DIR / "report"

# --- Atmospheric Air (20 degC, 101,325 Pa) ---
P_ATM = 101325.0          # Pa
T_ATM = 293.15            # K
RHO_AIR = 1.204           # kg/m^3
MU_AIR = 1.825e-5         # Pa.s
NU_AIR = 1.5158e-5        # m^2/s (MU_AIR / RHO_AIR ~ 1.5158e-5)
C_SOUND = 343.2           # m/s
GAMMA = 1.4
R_AIR = 287.058           # J/(kg.K)

# --- Baseline .68 Paintball ---
D_68 = 0.01740            # m (0.685 in)
A_68 = math.pi * (D_68 ** 2) / 4.0
M_68 = 0.0030             # kg (3.00 g)
U_LAUNCH = 88.392         # m/s (290 fps)
RE_LAUNCH = U_LAUNCH * D_68 / NU_AIR  # ~1.0145e5
M_LAUNCH = U_LAUNCH / C_SOUND         # ~0.2576

# --- Caliber Table (nominal diameter [m], nominal mass [kg]) ---
CALIBER_TABLE = {
    "cal43": {"caliber": ".43", "D": 0.01092, "mass": 0.00085},
    "cal50": {"caliber": ".50", "D": 0.01270, "mass": 0.00130},
    "cal60": {"caliber": ".60", "D": 0.01524, "mass": 0.00210},
    "cal68": {"caliber": ".68", "D": 0.01740, "mass": 0.00300},
    "cal75": {"caliber": ".75", "D": 0.01905, "mass": 0.00395},
}

# --- Internal Liquid Fill Properties ---
RHO_FILL = 1120.0         # kg/m^3 (PEG / cornstarch / dye fill)
R_INNER = 0.0080          # m (cavity radius for .68 ball)
I_SHELL_FRAC = 0.32       # shell fraction of total moment of inertia
FILL_VISCOSITIES_CP = [50.0, 150.0, 300.0, 600.0, 1200.0]

# --- Hardware & Hard Resource Guardrails ---
MAX_VRAM_GB = 7.5
MAX_RAM_GB = 20.0
MAX_MPI_PROCS = 4
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

BASH_EXE = r"E:\CFD\OpenFOAM-v2606\msys64\usr\bin\bash.exe"
MPIEXEC_MSYS = "/c/Program Files/Microsoft MPI/Bin/mpiexec.exe"
OF_BASHRC = "/home/ofuser/OpenFOAM/OpenFOAM-v2606/etc/bashrc"
OF_PREF = "/home/ofuser/OpenFOAM/OpenFOAM-v2606/etc/pref.sh"


def to_msys_path(p: Path | str) -> str:
    """Convert a Windows Path (e.g. E:\\CFD\\...) to MSYS2 path (/e/CFD/...)."""
    s = str(Path(p).resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/{s[0].lower()}{s[2:]}"
    return s
