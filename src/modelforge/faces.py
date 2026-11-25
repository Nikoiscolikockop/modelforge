"""Detailed procedural characters: heads with real facial geometry.

Builds a stylized humanoid head/bust from topology operations — jaw shaping,
cut eye sockets with inset eyeballs (iris + pupil), swept brows, nose, lips,
ears, hair shell, neck and shoulders — plus sculpting brushes for extra
detail and a rebuildable expression system.

    import modelforge as mf

    scene = mf.Scene()
    hero = mf.faces.build_character(scene, name="Hero", skin="#f2c9a0",
                                    eye="#3aa0ff", hair="#2b1d16",
                                    hair_style="ponytail", expression="smile")
    mf.faces.set_expression(scene, hero, "surprised")
    mf.faces.sculpt(hero["head"], brush="inflate", center=(0.35, -0.5, 1.75),
                    radius=0.25, strength=0.06)
    scene.export("hero.glb")

Convention: the engine is Z-up and the character faces ``-Y``.
``build_character`` returns a dict of MeshObjects (``"head"``, ``"eyeL"``,
``"hair"``, ...) — separate parts so you can animate them; everything is
already placed in world space.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import noise as _noise
from . import primitives as _prim
from . import surfaces as _surf
from .halfedge import Mesh, Vert
from .materials import Material
from .mathutils import transform_points
from .meshops.topo import extrude_faces, inset_faces, smooth_vertices_laplacian
from .modifiers import catmull_clark, displace

__all__ = ["build_character", "set_expression", "sculpt", "add_pores",
           "EXPRESSIONS", "HAIR_STYLES"]

EXPRESSIONS = ("neutral", "smile", "frown", "angry", "surprised", "wink")
HAIR_STYLES = ("bald", "buzz", "cap", "ponytail")

_R = 1.0  # head ellipsoid unit radii (x=width, y=depth, z=height) below
_RX, _RY, _RZ = 0.78, 0.88, 1.00
_HEAD_C = np.array([0.0, 0.0, 1.55])  # world center of the head


# ----------------------------------------------------------------- helpers ----

def _hex_rgb(h: str) -> Tuple[float, float, float]:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def _sph_dir(az_deg: float, el_deg: float) -> np.ndarray:
    """Unit direction from head center; az=0 -> front (-Y), az=90 -> +X."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return np.array([math.sin(az) * math.cos(el),
                     -math.cos(az) * math.cos(el),
                     math.sin(el)])


def _surf_point(az_deg: float, el_deg: float, out: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Point (and outward normal) on the head ellipsoid surface (local frame)."""
    d = _sph_dir(az_deg, el_deg)
    # radius of the ellipsoid along direction d
    r = _R / math.sqrt((d[0] / _RX) ** 2 + (d[1] / _RY) ** 2 + (d[2] / _RZ) ** 2)
    p = d * r * out
    # ellipsoid normal (gradient of (x/a)^2+(y/b)^2+(z/c)^2)
    n = d / np.array([_RX ** 2, _RY ** 2, _RZ ** 2])
    n = n / np.linalg.norm(n)
    if n @ d < 0:
        n = -n
    return p, n


def _surf_point_shaped(az_deg: float, el_deg: float,
                       out: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Surface point/normal including jaw shaping (for lower-face features)."""
    p, n = _surf_point(az_deg, el_deg, out=out)
    return _shape_point(p), n


def _nearest_face(mesh: Mesh, point: Sequence[float]):
    centers = np.array([f.center() for f in mesh.faces if f is not None
                        and f.loop is not None])
    faces = [f for f in mesh.faces if f is not None and f.loop is not None]
    d = np.linalg.norm(centers - np.asarray(point, dtype=np.float64), axis=1)
    return faces[int(np.argmin(d))]


def _grow_faces(mesh: Mesh, seed, k: int = 2) -> List:
    """Region-grow ``k`` rings around a face via shared edges."""
    region = {seed}
    frontier = [seed]
    for _ in range(int(k)):
        nxt: List = []
        for f in frontier:
            for e in f.edges():
                for nf in e.faces:
                    if nf is not None and nf not in region:
                        region.add(nf)
                        nxt.append(nf)
        frontier = nxt
    return list(region)


def _region_center(faces) -> np.ndarray:
    pts = np.array([v.co for f in faces for v in f.verts()])
    return pts.mean(axis=0)


def _ellipsoid_shape() -> np.ndarray:
    return np.diag([_RX, _RY, _RZ, 1.0])


def _shape_head(mesh: Mesh) -> None:
    """Egg/jaw shaping + forehead flattening on the unit-sphere head."""
    for v in mesh.verts:
        v.co[:] = _shape_point(v.co)
    mesh.invalidate_caches()


def _shape_point(p: np.ndarray) -> np.ndarray:
    """Apply the same jaw/forehead shaping to a single point (for placing
    features on the already-shaped surface)."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    if z < 0.35:
        k = min(1.0, (0.35 - z) / 1.35)
        s = 1.0 - 0.40 * k ** 1.6
        x = x * s
        y = y * s + 0.06 * k ** 2
    if z > 0.55:
        y = y + 0.04 * (z - 0.55)
    return np.array([x, y, z])


# ---------------------------------------------------------------- sculpting ----

def sculpt(target, brush: str = "inflate", center: Optional[Sequence[float]] = None,
           radius: float = 0.35, strength: float = 0.1,
           direction: Optional[Sequence[float]] = None,
           seed: int = 0) -> int:
    """Sculpt brush with cosine falloff, in world space.

    ``brush``: ``inflate`` | ``deflate`` | ``pinch`` | ``move`` | ``smooth`` |
    ``flatten`` | ``noise``.  ``target`` is a MeshObject or a Mesh; MeshObject
    brushes use world coordinates.  Returns the number of affected vertices.
    """
    from .scene import MeshObject  # circular-import safe

    obj = target if isinstance(target, MeshObject) else None
    mesh = obj.mesh if obj is not None else target
    M = obj.matrix_world() if obj is not None else np.eye(4)
    verts = [v for v in mesh.verts if v.edges]
    if not verts:
        return 0
    world = transform_points(M, np.array([v.co for v in verts]))
    c = np.asarray(center, dtype=np.float64) if center is not None else world.mean(axis=0)
    d = np.linalg.norm(world - c, axis=1)
    w = np.clip(1.0 - d / max(radius, 1e-9), 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * w)  # smooth falloff
    mask = w > 1e-4
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return 0
    nrm = mesh.vertex_normals()
    # to world
    R = M[:3, :3]
    nrm_w = (nrm @ R.T) if obj is not None else nrm
    rng = np.random.default_rng(seed)
    delta_w = np.zeros((len(idx), 3))
    if brush == "inflate":
        delta_w = nrm_w[idx] * (strength * w[idx])[:, None]
    elif brush == "deflate":
        delta_w = -nrm_w[idx] * (strength * w[idx])[:, None]
    elif brush == "pinch":
        delta_w = (c - world[idx]) * (strength * w[idx])[:, None]
    elif brush == "move":
        if direction is None:
            raise ValueError("brush 'move' needs direction=(x, y, z)")
        delta_w = np.asarray(direction, dtype=np.float64)[None, :] * (strength * w[idx])[:, None]
    elif brush == "smooth":
        pass  # handled below via laplacian on the affected set
    elif brush == "flatten":
        if direction is None:
            direction = (0, 0, 1)
        dn = np.asarray(direction, dtype=np.float64)
        dn = dn / max(np.linalg.norm(dn), 1e-12)
        h = (world[idx] - c) @ dn
        delta_w = -dn[None, :] * (h * w[idx])[:, None]
    elif brush == "noise":
        n = _noise.fbm_3d(world[idx], scale=max(6.0 / radius, 4.0), seed=seed)
        delta_w = (np.column_stack([n, n, np.sin(n)]) * strength * 0.5) * w[idx][:, None]
    else:
        raise ValueError(f"unknown brush {brush!r}")
    if brush == "smooth":
        smooth_vertices_laplacian(mesh, factor=min(0.6, abs(strength) * 5),
                                  iterations=2, verts=[verts[i] for i in idx])
    else:
        delta_l = delta_w @ R if obj is not None else delta_w  # world -> local
        for j, i in enumerate(idx):
            verts[i].co = verts[i].co + delta_l[j]
    mesh.invalidate_caches()
    return len(idx)


def add_pores(mesh: Mesh, strength: float = 0.004, scale: float = 22.0,
              seed: int = 1) -> None:
    """High-frequency skin noise (pores / micro detail) on a mesh."""
    pos = np.array([v.co for v in mesh.verts])
    n = _noise.fbm_3d(pos, scale=scale, octaves=3, seed=seed)
    n = n - n.mean()
    for v, dv in zip(mesh.verts, n):
        v.co = v.co + v.co / max(np.linalg.norm(v.co), 1e-9) * dv * strength
    mesh.invalidate_caches()


# ---------------------------------------------------------------- features ----

def _add_socket(mesh: Mesh, az: float, el: float, size: float = 0.17,
                depth: float = 0.055) -> Tuple[np.ndarray, np.ndarray]:
    """Cut an eye socket into the head; returns (world center, outward normal)."""
    p_loc, n_loc = _surf_point(az, el)
    c_local = np.array([p_loc[0], p_loc[1], p_loc[2]])  # head local == world offset later
    seed = _nearest_face(mesh, c_local)
    region = _grow_faces(mesh, seed, 2)
    inset_faces(mesh, region, thickness=size)
    # push the inner region in along its normal
    inner = [f for f in mesh.faces if f is not None and f.loop is not None
             and np.linalg.norm(f.center() - c_local) < size * 2.2
             and f.normal() @ n_loc < 0.2]
    if inner:
        nrm = _region_normal(inner)
        extrude_faces(mesh, inner, vector=-nrm * depth)
    return c_local, n_loc


def _region_normal(faces) -> np.ndarray:
    ns = np.array([f.normal() for f in faces])
    n = ns.mean(axis=0)
    return n / max(np.linalg.norm(n), 1e-12)


def _bent_box(size: Sequence[float], bend: float = 0.0) -> Mesh:
    """Box with optional parabolic bend along its x-axis (for brows)."""
    m = _prim.cube(size)
    for v in m.verts:
        v.co[2] += bend * (v.co[0] / (size[0] / 2)) ** 2 * (size[2] / 2)
    m.invalidate_caches()
    return m


def _nose_mesh() -> Mesh:
    """Soft rounded nose blob (half embedded into the face)."""
    m = _prim.uv_sphere(24, 16, 1.0)
    m.transform(np.diag([0.11, 0.15, 0.22, 1.0]))
    for v in m.verts:  # slightly bridge the top (nose bridge) and narrow the tip
        x, y, z = v.co
        if z > 0.0:
            v.co[1] = y - 0.02 * z           # top leans back into the face
        v.co[0] = x * (1.0 - 0.18 * max(0.0, -z))
    m.invalidate_caches()
    return m


def _bend_lips(mesh: Mesh, k: float) -> None:
    """Smile (k>0) / frown (k<0) bend applied to lip tori in local frame."""
    for v in mesh.verts:
        v.co[2] += k * v.co[0] ** 2
    mesh.invalidate_caches()


def _lip_mesh(major: float, minor: float) -> Mesh:
    """Lip torus: wide + flat ellipse arc (XZ plane), front = -Y."""
    m = _prim.torus(28, 10, major, minor)
    for v in m.verts:  # torus XY-plane -> XZ-plane, then squash to lip shape
        x, y, z = v.co
        v.co = np.array([x * 1.35, z, y * 0.40])
    m.invalidate_caches()
    return m


def _hair_mesh(hair_style: str, rng: np.random.Generator) -> Optional[Mesh]:
    if hair_style == "bald":
        return None
    seg, rings = 48, 32
    m = _prim.uv_sphere(seg, rings, 1.0)
    m.transform(np.diag([_RX * 1.045, _RY * 1.045, _RZ * 1.045, 1.0]))
    # clumped strand noise (never dips below the scalp surface)
    pos = np.array([v.co for v in m.verts])
    n = _noise.fbm_3d(pos, scale=7.0, octaves=3, seed=int(rng.integers(0, 1e6)))
    amp = 0.010 if hair_style == "buzz" else 0.040
    for v, dv in zip(m.verts, n):
        v.co = v.co * (1.035 + (dv + 1.0) * 0.5 * amp * 3.0)
    # cut below the hairline: keep crown/sides/back, open the face
    kill = []
    for f in m.faces:
        if f is None or f.loop is None:
            continue
        c = f.center()
        d = c / max(np.linalg.norm(c), 1e-9)
        front = d[1] < -0.05
        side_keep = d[2] > 0.30 or d[1] > 0.35 or (abs(d[0]) > 0.72 and d[2] > -0.05)
        if front and d[2] < 0.42:
            side_keep = False
        if hair_style == "buzz" and d[2] < -0.25 and d[1] < 0.2:
            side_keep = False
        if not side_keep:
            kill.append(f)
    from .meshops.topo import delete_faces

    delete_faces(m, kill)
    return m


def _ponytail(scene, mat, seed_rng) -> Optional[object]:
    path = [(0.02, 0.72, 2.62), (0.10, 0.95, 2.35), (0.16, 1.25, 2.05),
            (0.14, 1.45, 1.75), (0.10, 1.50, 1.45)]
    m = _surf.pipe(path, radius=0.085, segments=12)
    obj = scene.add("Ponytail", m, materials=[mat])
    return obj


# ------------------------------------------------------------ the builder ----

def build_character(scene, name: str = "Hero", style: str = "bust",
                    skin: str = "#f2c9a0", eye: str = "#3aa0ff",
                    hair: str = "#2b1d16", hair_style: str = "cap",
                    expression: str = "neutral", asymmetry: float = 0.15,
                    seed: int = 0, detail: int = 2) -> Dict[str, object]:
    """Build a detailed character into ``scene``; returns the part dict.

    ``style``: ``"head"`` (head only) or ``"bust"`` (head + neck + shoulders).
    ``expression``: one of :data:`EXPRESSIONS`.  ``hair_style``: :data:`HAIR_STYLES`.
    ``detail``: 0 = fast preview, 1 = default, 2 = extra sculpt + pores.
    """
    if expression not in EXPRESSIONS:
        raise ValueError(f"expression must be one of {EXPRESSIONS}")
    if hair_style not in HAIR_STYLES:
        raise ValueError(f"hair_style must be one of {HAIR_STYLES}")
    rng = np.random.default_rng(seed)
    parts: Dict[str, object] = {}
    c = _HEAD_C

    def m_(nm: str, mesh, color, rough=0.6, metal=0.0, emit=None) -> object:
        mat = scene.material(f"{name}_{nm}", base_color=color, roughness=rough,
                             metallic=metal)
        if emit:
            mat.emission = emit
        o = scene.add(f"{name}_{nm}", mesh, materials=[mat])
        return o

    # -- head -------------------------------------------------------------------
    seg, rings = (64, 44) if detail >= 2 else (48, 32)
    head = _prim.uv_sphere(seg, rings, 1.0)
    head.transform(_ellipsoid_shape())
    _shape_head(head)
    if detail >= 2:
        sculpt(head, "inflate", center=(0.42, -0.30, 0.25), radius=0.45,
               strength=0.045)   # cheekbone R
        sculpt(head, "inflate", center=(-0.42, -0.30, 0.25), radius=0.45,
               strength=0.045)   # cheekbone L
        sculpt(head, "inflate", center=(0.0, -0.55, 0.55), radius=0.5,
               strength=0.035)   # brow ridge
        sculpt(head, "inflate", center=(0.0, -0.4, -0.55), radius=0.4,
               strength=0.04)    # chin
        add_pores(head, strength=0.0035, seed=seed)
    if asymmetry > 0:
        n = _noise.fbm_3d(np.array([v.co for v in head.verts]), scale=3.5,
                          octaves=2, seed=seed + 7)
        for v, dv in zip(head.verts, n):
            v.co[0] += dv * asymmetry * 0.012
    head_obj = m_("Head", head, _hex_rgb(skin), rough=0.55)
    head_obj.move(*c)
    parts["head"] = head_obj

    # -- eye sockets + eyeballs ---------------------------------------------------
    eye_az, eye_el = 24.0, 6.0
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        az = eye_az * sgn
        c_local, n_loc = _add_socket(head, az, eye_el, size=0.16, depth=0.05)
        cw = c_local + c       # head local coords + head center = world
        nw = n_loc
        eye_c = cw + nw * 0.01
        eb = _prim.uv_sphere(24, 16, 0.145)
        eb_obj = m_(f"Eye{side}", eb, (0.93, 0.94, 0.96), rough=0.12)
        eb_obj.move(*eye_c)
        parts[f"eye{side}"] = eb_obj
        # iris/pupil look straight ahead; sit proud of the eyeball bulge
        fwd = np.array([0.0, -1.0, 0.0])
        iris = _prim.uv_sphere(20, 12, 0.06)
        iris.transform(np.diag([1.0, 0.55, 1.0, 1.0]))
        ir = m_(f"Iris{side}", iris, _hex_rgb(eye), rough=0.25)
        ir.move(*(eye_c + fwd * 0.135))
        parts[f"iris{side}"] = ir
        pup = _prim.uv_sphere(14, 8, 0.028)
        pup.transform(np.diag([1.0, 0.5, 1.0, 1.0]))
        pu = m_(f"Pupil{side}", pup, (0.02, 0.02, 0.02), rough=0.1)
        pu.move(*(eye_c + fwd * 0.152))
        parts[f"pupil{side}"] = pu

    # -- brows (rotate about own center BEFORE translating) ------------------------
    brow_bend = {"angry": -0.35, "frown": -0.15, "surprised": 0.3}.get(expression, 0.0)
    brow_tilt = {"angry": 16.0, "frown": -8.0, "surprised": 8.0}.get(expression, 0.0)
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        az = (eye_az + 4.0) * sgn
        p_loc, n_loc = _surf_point(az, eye_el + 13.0)
        bm = _bent_box((0.30, 0.045, 0.04), bend=brow_bend)
        bo = m_(f"Brow{side}", bm, _hex_rgb(hair), rough=0.8)
        bo.rotate("z", math.radians(az * 0.7 + brow_tilt * sgn))  # mesh centered at origin
        bo.rotate("x", math.radians(8.0))
        bo.move(*(c + p_loc * 1.03))
        parts[f"brow{side}"] = bo

    # -- nose + nostrils -------------------------------------------------------------
    p_loc, n_loc = _surf_point_shaped(0.0, -20.0)
    nm = _nose_mesh()
    no = m_("Nose", nm, _hex_rgb(skin), rough=0.55)
    no.move(*(c + p_loc * 0.97))
    parts["nose"] = no
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        pp, _ = _surf_point_shaped(6.5 * sgn, -30.0)
        ns = _prim.uv_sphere(12, 8, 0.036)
        ns.transform(np.diag([1.0, 1.0, 0.6, 1.0]))
        nso = m_(f"Nostril{side}", ns, tuple(np.array(_hex_rgb(skin)) * 0.35), rough=0.7)
        nso.move(*(c + pp * 1.02))
        parts[f"nostril{side}"] = nso

    # -- lips + mouth -----------------------------------------------------------------
    smile = {"smile": 0.45, "wink": 0.5, "angry": -0.2, "frown": -0.4,
             "surprised": 0.1}.get(expression, 0.0)
    sep = 0.030 if expression == "surprised" else 0.0
    lip_col = tuple(np.array(_hex_rgb(skin)) * 0.72 + np.array([0.12, 0.02, 0.02]))
    p_up, n_up = _surf_point_shaped(0.0, -33.0)
    lip_up = _lip_mesh(0.115, 0.028)
    _bend_lips(lip_up, smile * 0.5)
    lu = m_("LipUpper", lip_up, lip_col, rough=0.35)
    lu.move(*(c + p_up * 1.01))
    lu.move(0, 0, sep)
    parts["lip_upper"] = lu
    p_lo, _ = _surf_point_shaped(0.0, -40.0)
    lip_lo = _lip_mesh(0.10, 0.032)
    _bend_lips(lip_lo, smile)
    ll = m_("LipLower", lip_lo, tuple(np.array(lip_col) * 0.92), rough=0.35)
    ll.move(*(c + p_lo * 1.01))
    ll.move(0, 0, -sep)
    parts["lip_lower"] = ll
    inner = _prim.cube((0.13, 0.05, 0.012 + sep * 2))
    io = m_("MouthInner", inner, (0.10, 0.03, 0.03), rough=0.6)
    io.move(*(c + p_up * 0.985))
    parts["mouth"] = io

    # -- ears (ring plane = YZ, sticking out along ±X) ----------------------------------
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        em = _prim.torus(20, 10, 0.11, 0.035)
        for v in em.verts:  # rotate XY-ring into YZ-plane, then flatten/elongate
            x, y, z = v.co
            v.co = np.array([z, y * 0.45, x * 1.45])
        em.invalidate_caches()
        inner_m = _prim.torus(16, 8, 0.055, 0.02)
        for v in inner_m.verts:
            x, y, z = v.co
            v.co = np.array([z, y * 0.40, x * 1.35])
        inner_m.invalidate_caches()
        ep, en = _surf_point_shaped(88.0 * sgn, -4.0)
        eo = m_(f"Ear{side}", em, _hex_rgb(skin), rough=0.55)
        eo.move(*(c + ep * 1.03))
        parts[f"ear{side}"] = eo
        io2 = m_(f"EarInner{side}", inner_m, tuple(np.array(_hex_rgb(skin)) * 0.6), rough=0.6)
        io2.move(*(c + ep * 1.10))
        parts[f"ear_inner{side}"] = io2

    # -- hair --------------------------------------------------------------------------
    hm = _hair_mesh(hair_style, rng)
    if hm is not None:
        ho = m_("Hair", hm, _hex_rgb(hair), rough=0.85)
        ho.move(*c)
        parts["hair"] = ho
        if hair_style == "ponytail":
            tail = _ponytail(scene, ho.materials[0], rng)
            parts["ponytail"] = tail

    # -- neck + shoulders ----------------------------------------------------------------
    if style == "bust":
        neck = _prim.cylinder(24, 0.23, 0.62)
        nk = m_("Neck", neck, _hex_rgb(skin), rough=0.55)
        nk.move(0, 0.02, 0.52)
        parts["neck"] = nk
        sh = _prim.cube((1.7, 0.75, 0.62))
        catmull_clark(sh, levels=2)
        for v in sh.verts:  # taper the top toward the neck
            if v.co[2] > 0.1:
                s = 1.0 - 0.25 * (v.co[2] / 0.31)
                v.co[0] *= s
                v.co[1] *= s
        sh.invalidate_caches()
        so = m_("Shoulders", sh, (0.25, 0.42, 0.62), rough=0.75)
        so.move(0, 0.02, 0.10)
        parts["shoulders"] = so

    parts["_params"] = dict(name=name, style=style, skin=skin, eye=eye, hair=hair,
                            hair_style=hair_style, expression=expression,
                            asymmetry=asymmetry, seed=seed, detail=detail)
    parts["_order"] = ["head", "eyeL", "eyeR", "irisL", "irisR", "pupilL", "pupilR",
                       "browL", "browR", "nose", "nostrilL", "nostrilR",
                       "lip_upper", "lip_lower", "mouth", "earL", "ear_innerL",
                       "earR", "ear_innerR", "hair", "ponytail", "neck", "shoulders"]
    return parts


def set_expression(scene, character: Dict[str, object], expression: str) -> Dict[str, object]:
    """Rebuild a character with a new expression (removes the old parts)."""
    params = dict(character["_params"])
    params["expression"] = expression
    for key in character["_order"]:
        obj = character.get(key)
        if obj is not None and obj.name in scene.objects:
            del scene.objects[obj.name]
    # materials are recreated too (cheap; avoid duplicates by clearing orphans)
    keep = set()
    for o in scene.objects.values():
        keep.update(id(m) for m in o.materials)
    scene.materials = [m for m in scene.materials if id(m) in keep]
    return build_character(scene, **params)
