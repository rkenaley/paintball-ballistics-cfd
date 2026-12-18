"""Parametric watertight STL and analytical SDF generators for paintballoid projectiles and muzzles."""
import math
from pathlib import Path
import numpy as np
import trimesh

from campaign_config import D_68, GEOMS_DIR


def _ensure_outward_watertight(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_watertight:
        raise ValueError(f"Generated mesh '{name}' is not watertight!")
    return mesh


def _rotate_y_z_matrix(angle_deg: float, axis: str = "z") -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    R = np.eye(4)
    if axis == "z":
        R[0, 0], R[0, 1] = c, -s
        R[1, 0], R[1, 1] = s, c
    elif axis == "y":
        R[0, 0], R[0, 2] = c, s
        R[2, 0], R[2, 2] = -s, c
    elif axis == "x":
        R[1, 1], R[1, 2] = c, -s
        R[2, 1], R[2, 2] = s, c
    return R


def make_sphere_stl(D: float = D_68, subdiv: int = 5, out_path: Path | None = None) -> trimesh.Trimesh:
    """Create watertight smooth reference sphere centered at origin."""
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=D * 0.5)
    mesh = _ensure_outward_watertight(mesh, "sphere_smooth")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_seamed_sphere_stl(
    D: float = D_68,
    seam_h: float = 100e-6,
    seam_w: float = 0.0006,
    phi_deg: float = 0.0,
    subdiv: int = 6,
    out_path: Path | None = None,
) -> trimesh.Trimesh:
    """Smooth sphere with Gaussian-filleted equatorial weld ridge (local z=0 before rotation).

    phi_deg=0 aligns the equatorial seam plane normal with +x (Wait: normal along x means ridge lies in y-z plane at x=0, i.e. 90 deg to flow?
    Convention: phi_deg=0 places ridge along x-y equator (parallel to freestream +x, pole along z);
    tilting around y by phi_deg inclines the seam plane relative to freestream (+x).
    Wait: let's define local seam plane at z_loc = 0 (parallel to freestream when phi_deg=0),
    and rotate around y by phi_deg so at phi_deg=90 the seam is at x=0 perpendicular to freestream!
    """
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=D * 0.5)
    v = mesh.vertices.copy()
    R0 = D * 0.5
    r = np.linalg.norm(v, axis=1, keepdims=True)
    n = v / np.maximum(r, 1e-12)
    # Arc distance from z_loc = 0 equator
    lat = np.arcsin(np.clip(n[:, 2], -1.0, 1.0))
    s_arc = R0 * lat
    sigma = seam_w * 0.42466  # FWHM = seam_w
    dr = seam_h * np.exp(-0.5 * (s_arc / sigma) ** 2)
    v = n * (R0 + dr[:, None])
    mesh.vertices = v
    if abs(phi_deg) > 1e-9:
        mesh.apply_transform(_rotate_y_z_matrix(phi_deg, axis="y"))
    mesh = _ensure_outward_watertight(mesh, f"seamed_h{seam_h*1e6:.0f}_phi{phi_deg:.1f}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_step_seam_sphere_stl(
    D: float = D_68,
    step_offset: float = 150e-6,
    phi_deg: float = 0.0,
    subdiv: int = 6,
    out_path: Path | None = None,
) -> trimesh.Trimesh:
    """Two hemispheres with smooth radial/lateral mold-mismatch step at the equator."""
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=D * 0.5)
    v = mesh.vertices.copy()
    R0 = D * 0.5
    r = np.linalg.norm(v, axis=1, keepdims=True)
    n = v / np.maximum(r, 1e-12)
    # Smooth tanh step across +/-0.15 mm band around z=0 so mesh stays crisp and watertight
    blend = 0.5 * (1.0 + np.tanh(n[:, 2] * R0 / 0.00015))
    v[:, 1] += step_offset * (blend - 0.5)
    mesh.vertices = v
    if abs(phi_deg) > 1e-9:
        mesh.apply_transform(_rotate_y_z_matrix(phi_deg, axis="y"))
    mesh = _ensure_outward_watertight(mesh, f"step_seam_{step_offset*1e6:.0f}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_dimpled_sphere_stl(
    D: float = D_68,
    depth: float = 0.00035,
    radius: float = 0.0025,
    theta_deg: float = 55.0,
    subdiv: int = 6,
    out_path: Path | None = None,
) -> trimesh.Trimesh:
    """Sphere with a localized flat-spot/shipping dimple centered at polar angle theta_deg from -x stagnation."""
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=D * 0.5)
    v = mesh.vertices.copy()
    R0 = D * 0.5
    r = np.linalg.norm(v, axis=1, keepdims=True)
    n = v / np.maximum(r, 1e-12)
    th = math.radians(theta_deg)
    # Freestream is +x, so forward stagnation is at (-1, 0, 0)
    center_dir = np.array([-math.cos(th), math.sin(th), 0.0])
    ang = np.arccos(np.clip(n @ center_dir, -1.0, 1.0))
    arc = R0 * ang
    dr = -depth * np.exp(-0.5 * (arc / (radius * 0.55)) ** 2)
    mesh.vertices = n * (R0 + dr[:, None])
    mesh = _ensure_outward_watertight(mesh, "dimpled_sphere")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_oblong_spheroid_stl(
    D_eq: float = D_68,
    aspect_ratio: float = 1.03,
    prolate: bool = True,
    alpha_deg: float = 0.0,
    subdiv: int = 5,
    out_path: Path | None = None,
) -> trimesh.Trimesh:
    """Volume-matched prolate or oblate spheroid pitched by alpha_deg around z."""
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=1.0)
    R_eq = D_eq * 0.5
    if prolate:
        # a > b = c, volume = (4/3) pi a b^2 = (4/3) pi R_eq^3 => b = R_eq * AR^(-1/3), a = AR * b
        b = R_eq * (aspect_ratio ** (-1.0 / 3.0))
        a = aspect_ratio * b
        scales = np.array([a, b, b])
    else:
        # oblate: c < a = b, volume = (4/3) pi a^2 c => c = R_eq * AR^(-2/3), a = AR * c
        c_ax = R_eq * (aspect_ratio ** (-2.0 / 3.0))
        a_ax = aspect_ratio * c_ax
        scales = np.array([c_ax, a_ax, a_ax])
    mesh.vertices = mesh.vertices * scales[None, :]
    if abs(alpha_deg) > 1e-9:
        mesh.apply_transform(_rotate_y_z_matrix(alpha_deg, axis="z"))
    mesh = _ensure_outward_watertight(mesh, f"oblong_AR{aspect_ratio:.3f}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_composite_paintballoid_stl(
    D: float = D_68,
    aspect_ratio: float = 1.025,
    seam_h: float = 100e-6,
    seam_w: float = 0.0006,
    phi_deg: float = 30.0,
    subdiv: int = 6,
    out_path: Path | None = None,
) -> trimesh.Trimesh:
    """Realistic composite paintballoid: oblong spheroid + equatorial seam ridge."""
    mesh = trimesh.creation.icosphere(subdivisions=subdiv, radius=1.0)
    R_eq = D * 0.5
    b = R_eq * (aspect_ratio ** (-1.0 / 3.0))
    a = aspect_ratio * b
    n = mesh.vertices.copy()
    lat = np.arcsin(np.clip(n[:, 2], -1.0, 1.0))
    s_arc = R_eq * lat
    sigma = seam_w * 0.42466
    dr = seam_h * np.exp(-0.5 * (s_arc / sigma) ** 2)
    v = n * np.array([[a, b, b]]) + n * dr[:, None]
    mesh.vertices = v
    if abs(phi_deg) > 1e-9:
        mesh.apply_transform(_rotate_y_z_matrix(phi_deg, axis="y"))
    mesh = _ensure_outward_watertight(mesh, "composite_paintballoid")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out_path))
    return mesh


def make_barrel_muzzle_primitives(out_dir: Path = GEOMS_DIR / "muzzles") -> dict[str, Path]:
    """Generate parametric muzzle geometry STL primitives (Wave 5 readiness)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # 1. Generic Idealized 3-Rail Clamped Open-Ported Muzzle (3 rails at 120 deg, 18 deg width -> 85% open venting)
    rails = []
    R_bore = 0.00874  # 0.688 in bore radius
    R_outer = 0.0110
    L_rail = 0.1524   # 6.0 in open-ported 3-rail cage (x = 0 .. 0.1524)
    n_seg = 6
    n_ax = 16
    for k in range(3):
        theta0 = math.radians(k * 120.0 - 9.0)
        theta1 = math.radians(k * 120.0 + 9.0)
        # Build tapered solid rail prism
        pts_in = []
        pts_out = []
        for ia in range(n_ax + 1):
            x = L_rail * ia / n_ax
            # Progressive smooth entry chamfer on rail leading inner radius over first 15 mm
            t_chamf = min(1.0, x / 0.015)
            r_in = R_bore + 0.00015 * (1.0 - t_chamf)
            th_row = np.linspace(theta0, theta1, n_seg)
            for th in th_row:
                pts_in.append([x, r_in * math.cos(th), r_in * math.sin(th)])
                pts_out.append([x, R_outer * math.cos(th), R_outer * math.sin(th)])
        # Simple extruded box approximation aligned per rail for clean watertight STL
        rail = trimesh.creation.box(extents=[L_rail, 0.0024, 0.0027])
        rail.apply_translation([L_rail * 0.5, R_bore + 0.0012, 0.0])
        rail.apply_transform(_rotate_y_z_matrix(k * 120.0, axis="x"))
        rails.append(rail)
    three_rail = trimesh.util.concatenate(rails)
    p_3rail = out_dir / "generic_3rail_cage.stl"
    three_rail.export(str(p_3rail))
    paths["generic_3rail_cage"] = p_3rail

    # 2. Rear hemispherical push-cup sabot (2.0 mm wall, 17.5 mm OD)
    outer_cup = trimesh.creation.icosphere(subdivisions=4, radius=0.00875)
    # Clip front half (x > 0) analytically by building a thick hemisphere shell
    phi = np.linspace(math.pi * 0.5, math.pi, 24)
    th = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    verts = []
    faces = []
    R_cup_in = 0.00872
    R_cup_out = 0.00965
    # Inner arc + outer arc closed ring
    profile_r = []
    profile_x = []
    for p in phi:
        profile_x.append(R_cup_in * math.cos(p))
        profile_r.append(R_cup_in * math.sin(p))
    for p in reversed(phi):
        profile_x.append(R_cup_out * math.cos(p))
        profile_r.append(R_cup_out * math.sin(p))
    n_prof = len(profile_x)
    for j in range(len(th)):
        c, s = math.cos(th[j]), math.sin(th[j])
        for i in range(n_prof):
            verts.append([profile_x[i], profile_r[i] * c, profile_r[i] * s])
    n_th = len(th)
    for j in range(n_th):
        jn = (j + 1) % n_th
        for i in range(n_prof):
            inext = (i + 1) % n_prof
            a = j * n_prof + i
            b = jn * n_prof + i
            c_idx = jn * n_prof + inext
            d = j * n_prof + inext
            faces.append([a, b, c_idx])
            faces.append([a, c_idx, d])
    cup = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    cup.fix_normals()
    p_cup = out_dir / "rear_push_cup.stl"
    cup.export(str(p_cup))
    paths["rear_push_cup"] = p_cup
    return paths


def eval_paintballoid_sdf(
    pts: np.ndarray,
    D: float = D_68,
    shape: str = "sphere",
    seam_h: float = 0.0,
    seam_w: float = 0.0006,
    phi_deg: float = 0.0,
    aspect_ratio: float = 1.0,
    prolate: bool = True,
    alpha_deg: float = 0.0,
    dimple_depth: float = 0.0,
    dimple_radius: float = 0.0025,
    dimple_theta_deg: float = 55.0,
) -> np.ndarray:
    """Fast vectorized signed distance field (<0 inside solid, >0 fluid) for GPU LBM Bouzidi boundaries."""
    x = pts[..., 0]
    y = pts[..., 1]
    z = pts[..., 2]
    if abs(alpha_deg) > 1e-9:
        rad = math.radians(-alpha_deg)
        c, s = math.cos(rad), math.sin(rad)
        xr = c * x - s * y
        yr = s * x + c * y
        x, y = xr, yr
    if abs(phi_deg) > 1e-9:
        rad = math.radians(-phi_deg)
        c, s = math.cos(rad), math.sin(rad)
        xr = c * x + s * z
        zr = -s * x + c * z
        x, z = xr, zr

    R0 = 0.5 * D
    if shape in ("oblong", "composite") or abs(aspect_ratio - 1.0) > 1e-6:
        if prolate:
            b = R0 * (aspect_ratio ** (-1.0 / 3.0))
            a = aspect_ratio * b
            ax, ay, az = a, b, b
        else:
            c_ax = R0 * (aspect_ratio ** (-2.0 / 3.0))
            a_ax = aspect_ratio * c_ax
            ax, ay, az = c_ax, a_ax, a_ax
        k0 = np.sqrt((x / ax) ** 2 + (y / ay) ** 2 + (z / az) ** 2)
        k1 = np.sqrt((x / (ax * ax)) ** 2 + (y / (ay * ay)) ** 2 + (z / (az * az)) ** 2)
        sdf = np.where(k0 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -min(ax, ay, az))
    else:
        r = np.sqrt(x * x + y * y + z * z)
        sdf = r - R0

    if seam_h > 0.0:
        r = np.maximum(np.sqrt(x * x + y * y + z * z), 1e-12)
        lat = np.arcsin(np.clip(z / r, -1.0, 1.0))
        s_arc = R0 * lat
        sigma = seam_w * 0.42466
        sdf = sdf - seam_h * np.exp(-0.5 * (s_arc / sigma) ** 2)

    if dimple_depth > 0.0:
        r = np.maximum(np.sqrt(x * x + y * y + z * z), 1e-12)
        th = math.radians(dimple_theta_deg)
        dot = (-math.cos(th) * x + math.sin(th) * y) / r
        arc = R0 * np.arccos(np.clip(dot, -1.0, 1.0))
        sdf = sdf + dimple_depth * np.exp(-0.5 * (arc / (dimple_radius * 0.55)) ** 2)

    return sdf


def verify_gate0_geoms() -> dict:
    """Generate and verify all Gate 0 reference STLs and barrel muzzle primitives."""
    GEOMS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    specs = [
        ("sphere_smooth", make_sphere_stl(D_68, subdiv=5, out_path=GEOMS_DIR / "sphere_smooth.stl")),
        ("sphere_seam_100um_phi45", make_seamed_sphere_stl(D_68, 100e-6, 0.0006, 45.0, subdiv=5, out_path=GEOMS_DIR / "sphere_seam_100um_phi45.stl")),
        ("sphere_step_150um_phi45", make_step_seam_sphere_stl(D_68, 150e-6, 45.0, subdiv=5, out_path=GEOMS_DIR / "sphere_step_150um_phi45.stl")),
        ("sphere_dimple", make_dimpled_sphere_stl(D_68, 350e-6, 0.0025, 55.0, subdiv=5, out_path=GEOMS_DIR / "sphere_dimple.stl")),
        ("oblong_prolate_103", make_oblong_spheroid_stl(D_68, 1.03, True, 0.0, subdiv=5, out_path=GEOMS_DIR / "oblong_prolate_103.stl")),
        ("composite_paintballoid", make_composite_paintballoid_stl(D_68, 1.025, 100e-6, 0.0006, 30.0, subdiv=5, out_path=GEOMS_DIR / "composite_paintballoid.stl")),
    ]
    for name, m in specs:
        ext = m.bounding_box.extents
        d_eff = (6.0 * m.volume / math.pi) ** (1.0 / 3.0)
        results[name] = {
            "watertight": bool(m.is_watertight),
            "faces": int(len(m.faces)),
            "extents_mm": [round(float(v * 1e3), 4) for v in ext],
            "d_eq_mm": round(float(d_eff * 1e3), 4),
            "d_err_pct": round(abs(d_eff - D_68) / D_68 * 100.0, 4),
        }
    muzzles = make_barrel_muzzle_primitives()
    results["muzzle_primitives"] = {k: str(v) for k, v in muzzles.items()}
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(verify_gate0_geoms(), indent=2))
