"""Mechanical detail kit: greebles, panel lines, bolts, vents, wear.

Turns a plain blockout into a "detailed sci-fi prop" with one call per
detail layer.  All functions operate on a :class:`~modelforge.scene.MeshObject`
in its **local** space (the object's own transform is applied afterwards).

    import modelforge as mf

    scene = mf.Scene()
    hull = scene.add_cube("Hull", size=(2, 1.2, 0.8))
    mf.detail_kit.panel_lines(hull, axis="x", count=3)
    mf.detail_kit.bolts(hull, face="top", grid=(3, 2))
    mf.detail_kit.greeble(hull, face="top", density=0.5, seed=3)
    mf.detail_kit.vents(hull, face="front", count=5)
    mf.detail_kit.superdetail(hull, subdiv=1, noise=0.003)
    scene.export("hull.glb")

Detail geometry is merged into the object's mesh and tagged with material
slot 1 (auto-created as a darker "detail" material you can restyle).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import noise as _noise
from . import primitives as _prim
from .materials import Material
from .meshops.topo import bevel_edges
from .modifiers import catmull_clark

__all__ = ["greeble", "panel_lines", "bolts", "bolt_circle", "vents", "wear",
           "superdetail", "SIDE_NORMALS"]

SIDE_NORMALS = {
    "top": (0, 0, 1), "bottom": (0, 0, -1),
    "front": (0, -1, 0), "back": (0, 1, 0),
    "left": (-1, 0, 0), "right": (1, 0, 0),
}


# ----------------------------------------------------------------- helpers ----

def _detail_slot(obj) -> int:
    """Ensure the object has a detail material slot; returns its index."""
    if len(obj.materials) < 2:
        base = obj.materials[0]
        col = np.asarray(base.base_color_const()) * 0.45
        obj.materials.append(Material(f"{obj.name}_detail",
                                      base_color=tuple(col),
                                      roughness=0.7, metallic=0.2))
    return 1


def _side_faces(obj, face: str) -> List:
    """Faces whose center lies on the chosen local bbox side."""
    n = np.asarray(SIDE_NORMALS[face], dtype=np.float64)
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    center = (lo + hi) / 2
    span = float(np.linalg.norm(hi - lo)) + 1e-9
    lim = 0.45 * ((hi - center) @ n) / span   # relative depth of this side
    out = []
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        c = f.center()
        d = (c - center) / span
        if f.normal() @ n > 0.55 and d @ n > lim:
            out.append(f)
    return out


def _local_bbox(mesh) -> Tuple[np.ndarray, np.ndarray]:
    pos = mesh.positions
    return pos.min(axis=0), pos.max(axis=0)


def _frame_from_normal(n: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping local +Z onto the face normal ``n``."""
    n = n / max(np.linalg.norm(n), 1e-12)
    a = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, n)
    s = np.linalg.norm(v)
    c = a @ n
    if s < 1e-9:
        return np.eye(4) if c > 0 else _rot180_any_perp(n)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + (1 - c) * (K @ K) / (s * s)
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _rot180_any_perp(n: np.ndarray) -> np.ndarray:
    axis = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0.0, 1, 0])
    v = np.cross(axis, n)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + 2 * (K @ K)  # 180 deg rotation about v
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _align_prim(mesh, R: np.ndarray, origin: Sequence[float]) -> None:
    from .mathutils import transform_points

    pos = transform_points(R, mesh.positions)
    for v, p in zip(mesh.verts, pos):
        v.co = p + np.asarray(origin, dtype=np.float64)
    mesh.invalidate_caches()


def _merge(obj, part, mat_index: int) -> None:
    """Merge a part (Mesh or MeshObject) into the object's mesh, tagging
    the added faces with ``mat_index``."""
    part_mesh = part.mesh if hasattr(part, "mesh") else part
    mesh = obj.mesh
    n_before = len(mesh.verts)
    mesh.merge_from(part_mesh)
    new_verts = set(range(n_before, len(mesh.verts)))
    for f in mesh.faces:
        if f is not None and f.loop is not None:
            if all(v.index in new_verts for v in f.verts()) and f.mat == 0:
                f.mat = mat_index
    mesh.garbage_collect()
    mesh.invalidate_caches()


def _raycast(mesh, origin: np.ndarray, direction: np.ndarray):
    """Closest-hit ray cast (Möller-Trumbore). Returns (point, normal) or None."""
    pos, tris = mesh.triangulated_arrays()
    if len(tris) == 0:
        return None
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1), 0.0)
    svec = origin - v0
    u = f * np.einsum("ij,ij->i", svec, h)
    q = np.cross(svec, e1)
    v = f * np.einsum("j,ij->i", d, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    if not hit.any():
        return None
    tt = np.where(hit, t, np.inf)
    k = int(np.argmin(tt))
    n = np.cross(e1[k], e2[k])
    n = n / max(np.linalg.norm(n), 1e-12)
    return origin + d * tt[k], n


# ---------------------------------------------------------------- greebles ----

def greeble(obj, face: str = "top", density: float = 0.4, seed: int = 0,
            min_size: float = 0.05, max_size: float = 0.18,
            max_height: float = 0.12,
            styles: Sequence[str] = ("box", "cyl", "dome", "antenna")) -> int:
    """Scatter small mechanical detail boxes/cylinders on one side.

    Sample positions cover the whole side rectangle (scaled by its area), so
    low-poly blockouts get detail too.  Returns the number of greebles added.
    """
    rng = np.random.default_rng(seed)
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    mi = _detail_slot(obj)
    n_side = np.asarray(SIDE_NORMALS[face], dtype=np.float64)
    up = 2 if abs(n_side[2]) > 0.5 else 1
    ua = [i for i in range(3) if i != up]
    side_area = (hi[ua[0]] - lo[ua[0]]) * (hi[ua[1]] - lo[ua[1]])
    n_target = max(4, int(density * 30 * max(side_area, 0.25)))
    n_target = min(n_target, 80)
    count = 0
    for _ in range(n_target):
        fx = rng.uniform(0.08, 0.92)
        fy = rng.uniform(0.08, 0.92)
        c = np.zeros(3)
        c[ua[0]] = lo[ua[0]] + (hi[ua[0]] - lo[ua[0]]) * fx
        c[ua[1]] = lo[ua[1]] + (hi[ua[1]] - lo[ua[1]]) * fy
        c[up] = (hi[up] + 0.25) if n_side[up] > 0 else (lo[up] - 0.25)
        hit = _raycast(mesh, c, -n_side)
        if hit is None:
            continue
        c, nrm = hit
        if nrm @ n_side < 0.3:
            continue
        style = styles[int(rng.integers(0, len(styles)))]
        s = rng.uniform(min_size, max_size)
        h = rng.uniform(max_height * 0.4, max_height)
        if style == "box":
            part = _prim.cube((s, s * rng.uniform(0.5, 1.4), h))
            part.transform(_frame_from_normal(nrm))
            _align_prim(part, np.eye(4), c - nrm * h * 0.45)
        elif style == "cyl":
            part = _prim.cylinder(int(rng.integers(6, 13)), s * 0.5, h)
            part.transform(_frame_from_normal(nrm))
            _align_prim(part, np.eye(4), c - nrm * h * 0.45)
        elif style == "dome":
            part = _prim.uv_sphere(16, 10, s * 0.5)
            part.transform(np.diag([1, 1, h / max(s * 0.5, 1e-6), 1]))
            part.transform(_frame_from_normal(nrm))
            _align_prim(part, np.eye(4), c - nrm * h * 0.15)
        else:  # antenna
            hh = h * rng.uniform(1.5, 3.0)
            part = _prim.cylinder(6, s * 0.12, hh)
            part.transform(_frame_from_normal(nrm))
            _align_prim(part, np.eye(4), c - nrm * hh * 0.45)
        _merge(obj, part, mi)
        count += 1
    return count


# ------------------------------------------------------------ panel lines ----

def panel_lines(obj, axis: str = "x", count: int = 3, width: float = 0.014,
                depth: float = 0.006) -> int:
    """Cut ``count`` dark panel-seam lines across the object.

    ``axis``: "x" | "y" | "z" — direction across which the seams run.  Each
    seam is a thin plate intersecting the hull, so it shows on every side the
    line passes (top, sides, bottom) — the classic sci-fi panel wrap.
    Call this BEFORE greeble()/bolts().  Returns the number of seams created.
    """
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    mi = _detail_slot(obj)
    ai = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    others = [i for i in range(3) if i != ai]
    made = 0
    for i in range(1, int(count) + 1):
        t = i / (int(count) + 1)
        plate = [0.0, 0.0, 0.0]
        plate[ai] = width
        plate[others[0]] = (hi - lo)[others[0]] + 0.004
        plate[others[1]] = (hi - lo)[others[1]] + 0.004
        seam = _prim.cube(tuple(plate))
        c = (lo + hi) / 2
        c[ai] = lo[ai] + (hi[ai] - lo[ai]) * t
        _align_prim(seam, np.eye(4), c)
        _merge(obj, seam, mi)
        made += 1
    mesh.invalidate_caches()
    return made


# ------------------------------------------------------------------ bolts ----

def bolts(obj, face: str = "top", grid: Tuple[int, int] = (3, 3),
          margin: float = 0.12, radius: float = 0.03, height: float = 0.02) -> int:
    """Hex-head bolts laid out on a grid over the chosen side."""
    rng = np.random.default_rng(7)
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    mi = _detail_slot(obj)
    n = np.asarray(SIDE_NORMALS[face], dtype=np.float64)
    # in-plane axes
    up = 2 if abs(n[2]) > 0.5 else 1
    ua = [i for i in range(3) if i != up]
    count = 0
    gx, gy = int(grid[0]), int(grid[1])
    for ix in range(gx):
        for iy in range(gy):
            fx = (ix + 0.5) / gx
            fy = (iy + 0.5) / gy
            c = np.zeros(3)
            c[ua[0]] = lo[ua[0]] + (hi[ua[0]] - lo[ua[0]]) * (margin + fx * (1 - 2 * margin))
            c[ua[1]] = lo[ua[1]] + (hi[ua[1]] - lo[ua[1]]) * (margin + fy * (1 - 2 * margin))
            c[up] = hi[up] if n[up] > 0 else lo[up]
            # move onto the actual surface: nearest face center along n
            surf_c = _surface_point(obj, c, n)
            head = _prim.cylinder(6, radius, height)
            head.transform(_frame_from_normal(n))
            _align_prim(head, np.eye(4), surf_c - n * height * 0.45)
            _merge(obj, head, mi)
            count += 1
    return count


def bolt_circle(obj, face: str = "front", count: int = 6, radius: float = 0.3,
                bolt_radius: float = 0.03, height: float = 0.02) -> int:
    """A circular ring of bolts around the face center (flange look)."""
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    mi = _detail_slot(obj)
    n = np.asarray(SIDE_NORMALS[face], dtype=np.float64)
    up = 2 if abs(n[2]) > 0.5 else 1
    ua = [i for i in range(3) if i != up]
    center = (lo + hi) / 2
    made = 0
    for i in range(int(count)):
        a = 2 * math.pi * i / int(count)
        c = center.copy()
        c[ua[0]] += math.cos(a) * radius
        c[ua[1]] += math.sin(a) * radius
        surf_c = _surface_point(obj, c, n)
        head = _prim.cylinder(6, bolt_radius, height)
        head.transform(_frame_from_normal(n))
        _align_prim(head, np.eye(4), surf_c - n * height * 0.45)
        _merge(obj, head, mi)
        made += 1
    return made


def _surface_point(obj, p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Project ``p`` onto the mesh surface: nearest face center (local space)."""
    mesh = obj.mesh
    faces = [f for f in mesh.faces if f is not None and f.loop is not None]
    centers = np.array([f.center() for f in faces])
    d = np.linalg.norm(centers - p, axis=1)
    return centers[int(np.argmin(d))]


# ------------------------------------------------------------------ vents ----

def vents(obj, face: str = "front", count: int = 5, width: float = 0.08,
          height: float = 0.012, depth: float = 0.03, spacing: float = 0.035) -> int:
    """A row of recessed vent slots on the chosen side."""
    mesh = obj.mesh
    lo, hi = _local_bbox(mesh)
    mi = _detail_slot(obj)
    n = np.asarray(SIDE_NORMALS[face], dtype=np.float64)
    up = 2 if abs(n[2]) > 0.5 else 1
    ua = [i for i in range(3) if i != up]
    center = (lo[ua] + hi[ua]) / 2
    total = count * width + (count - 1) * spacing
    made = 0
    for i in range(int(count)):
        off = -total / 2 + width / 2 + i * (width + spacing)
        c = np.zeros(3)
        c[ua[0]] = center[0] + off
        c[ua[1]] = center[1]
        c[up] = hi[up] if n[up] > 0 else lo[up]
        surf_c = _surface_point(obj, c, n)
        size = [0.0, 0.0, 0.0]
        size[ua[0]], size[ua[1]], size[up] = width, height, depth
        slot = _prim.cube(tuple(size))
        slot.transform(_frame_from_normal(n))
        _align_prim(slot, np.eye(4), surf_c - n * depth * 0.25)
        _merge(obj, slot, mi)
        made += 1
    return made


# ------------------------------------------------------------------- wear ----

def wear(obj, amount: float = 0.5, seed: int = 0, bevel_sharp: bool = True) -> None:
    """Battle-worn look: micro surface dents + softened sharp edges."""
    mesh = obj.mesh
    pos = np.array([v.co for v in mesh.verts])
    if len(pos) == 0:
        return
    n = _noise.fbm_3d(pos, scale=9.0, octaves=3, seed=seed)
    n = n - n.mean()
    for v, dv in zip(mesh.verts, n):
        v.co = v.co + v.co / max(np.linalg.norm(v.co), 1e-9) * dv * amount * 0.01
    if bevel_sharp:
        sharp = []
        for e in mesh.edges:
            fs = [lf.f for lf in e.loops if lf.f is not None]
            if len(fs) == 2:
                n1, n2 = fs[0].normal(), fs[1].normal()
                if float(n1 @ n2) < 0.7:
                    sharp.append(e)
        if sharp:
            # bevels on subdivided ngons can tangle topology — bevel, verify,
            # and restore the pre-bevel mesh if the result is non-manifold
            backup = mesh.copy()
            bevel_edges(mesh, sharp[:400], width=0.006, segments=1)
            if not mesh.is_manifold():
                mesh.verts.clear()
                mesh.faces.clear()
                mesh.edges.clear()
                mesh._edge_map.clear()
                mesh.merge_from(backup)
    mesh.invalidate_caches()


# ------------------------------------------------------------- superdetail ----

def superdetail(obj, subdiv: int = 1, noise: float = 0.003, seed: int = 0,
                triangulate: bool = False) -> dict:
    """One-call density pass: Catmull-Clark subdivision + micro noise.

    Returns stats ``{"verts": ..., "faces": ...}``.  Call this AFTER placing
    greebles/bolts so everything is subdivided together.
    """
    mesh = obj.mesh
    if subdiv > 0:
        catmull_clark(mesh, levels=int(subdiv))
    if noise > 0:
        pos = np.array([v.co for v in mesh.verts])
        n = _noise.fbm_3d(pos, scale=14.0, octaves=2, seed=seed)
        n = n - n.mean()
        for v, dv in zip(mesh.verts, n):
            v.co = v.co + v.co / max(np.linalg.norm(v.co), 1e-9) * dv * noise
    if triangulate:
        from .meshops.topo import triangulate_faces

        triangulate_faces(mesh)
    mesh.invalidate_caches()
    return {"verts": len(mesh.verts), "faces": len(mesh.faces)}
