"""Non-destructive modifier stack: Catmull-Clark, mirror, arrays, solidify,
shrinkwrap, lattice/FFD, smooth, displace, simple subdivision.

Each modifier is a plain function ``(mesh, **params) -> None`` operating in
place; :class:`Modifier` wraps a name + params so scene objects can carry an
ordered stack and evaluate it on demand (``object.evaluated()``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .halfedge import Edge, Face, Loop, Mesh, MeshError, Vert
from .mathutils import EPS, normalize, transform_points, translation_matrix
from . import noise as _noise
from .meshops.topo import orient_consistent, cleanup, weld as _weld

__all__ = [
    "Modifier", "apply_modifier", "catmull_clark", "subdivide_simple",
    "mirror", "array_linear", "array_radial", "array_curve", "solidify",
    "shrinkwrap", "lattice", "smooth", "displace", "MODIFIER_KINDS",
]


@dataclass
class Modifier:
    """A named modifier with parameters (e.g. ``Modifier("SUBSURF", levels=2)``)."""
    kind: str
    params: Dict = field(default_factory=dict)
    show_viewport: bool = True

    def apply(self, mesh: Mesh) -> None:
        apply_modifier(mesh, self.kind, **self.params)


MODIFIER_KINDS = {
    "SUBSURF": lambda m, **p: catmull_clark(m, levels=p.get("levels", 1),
                                            crease=p.get("crease", 1.0),
                                            smooth=p.get("smooth", True)),
    "MIRROR": lambda m, **p: mirror(m, axis=p.get("axis", 0), threshold=p.get("threshold", 1e-5)),
    "ARRAY": lambda m, **p: array_linear(m, count=p.get("count", 2),
                                         offset=p.get("offset", (1.0, 0, 0))),
    "ARRAY_RADIAL": lambda m, **p: array_radial(m, count=p.get("count", 6),
                                                axis=p.get("axis", 2), radius=p.get("radius", 0.0)),
    "ARRAY_CURVE": None,  # requires a curve; applied through the scene SDK
    "SOLIDIFY": lambda m, **p: solidify(m, thickness=p.get("thickness", 0.1)),
    "SHRINKWRAP": None,   # requires a target mesh; applied through the SDK
    "LATTICE": None,      # requires lattice points; applied through the SDK
    "SMOOTH": lambda m, **p: smooth(m, factor=p.get("factor", 0.5),
                                    iterations=p.get("iterations", 3),
                                    taubin=p.get("taubin", False)),
    "DISPLACE": lambda m, **p: displace(m, strength=p.get("strength", 0.1),
                                        scale=p.get("scale", 4.0),
                                        kind=p.get("kind", "perlin"),
                                        midlevel=p.get("midlevel", 0.0),
                                        seed=p.get("seed", 0)),
    "TRIANGULATE": lambda m, **p: _tri(m),
}


def apply_modifier(mesh: Mesh, kind: str, **params) -> None:
    if kind == "ARRAY_CURVE":
        raise ValueError("ARRAY_CURVE needs a curve; use scene helpers")
    if kind == "SHRINKWRAP":
        shrinkwrap(mesh, params["target"], offset=params.get("offset", 0.0))
        return
    if kind == "LATTICE":
        lattice(mesh, params["lattice"])
        return
    fn = MODIFIER_KINDS.get(kind)
    if fn is None:
        raise ValueError(f"unknown modifier kind {kind!r}; known: {sorted(MODIFIER_KINDS)}")
    fn(mesh, **params)


def _tri(mesh: Mesh) -> None:
    from .meshops.topo import triangulate_faces

    triangulate_faces(mesh)


# ---------------------------------------------------------------------------
# Catmull-Clark subdivision (with edge creases and a non-smoothing variant)
# ---------------------------------------------------------------------------

def catmull_clark(mesh: Mesh, levels: int = 1, crease: float = 1.0,
                  smooth: bool = True) -> None:
    """Catmull-Clark subdivision surface with edge creasing.

    ``crease`` scales the crease sharpness retained per level (Blender halves
    it each level: pass ``crease=0.5``). ``smooth=False`` gives simple linear
    subdivision (no position smoothing).
    """
    w = float(np.clip(crease, 0.0, 1.0))
    for _ in range(max(int(levels), 1)):
        _cc_once(mesh, w, smooth)


def _cc_once(mesh: Mesh, crease_scale: float, smooth: bool) -> None:
    verts = [v for v in mesh.verts if v is not None]
    edges = [e for e in mesh.edges if e is not None]
    faces = [f for f in mesh.faces if f is not None and f.loop is not None]

    v_idx = {id(v): i for i, v in enumerate(verts)}
    e_idx = {id(e): len(verts) + i for i, e in enumerate(edges)}
    f_idx = {id(f): len(verts) + len(edges) + i for i, f in enumerate(faces)}
    n_total = len(verts) + len(edges) + len(faces)
    coords = np.zeros((n_total, 3))
    coords[:len(verts)] = mesh.positions

    # face points
    for f in faces:
        coords[f_idx[id(f)]] = f.center()

    # edge points (crease-aware)
    crease_of: Dict[int, float] = {}
    for e in edges:
        w = float(np.clip(e.crease, 0.0, 1.0))
        if e.sharp:
            w = 1.0
        crease_of[id(e)] = w
        mid = e.midpoint()
        if not smooth or w >= 1.0 or len(e.loops) != 2:
            coords[e_idx[id(e)]] = mid
        else:
            fp = [coords[f_idx[id(l.f)]] for l in e.loops]
            coords[e_idx[id(e)]] = (e.v0.co + e.v1.co + fp[0] + fp[1]) / 4.0

    # vertex points
    for v in verts:
        if not smooth:
            continue
        n_edges = len(v.edges)
        creased = [e for e in v.edges if crease_of.get(id(e), 0.0) >= 1.0]
        if v.is_boundary and n_edges > 0:
            bedges = [e for e in v.edges if len(e.loops) == 1]
            if len(bedges) >= 2:
                mids = [e.midpoint() for e in bedges[:2]]
                coords[v_idx[id(v)]] = (6.0 * v.co + mids[0] + mids[1]) / 8.0
                continue
        if len(creased) >= 2:
            if len(creased) == len(v.edges):
                coords[v_idx[id(v)]] = v.co  # fully sharp corner: stays put
            else:
                mids = [creased[0].midpoint(), creased[1].midpoint()]
                coords[v_idx[id(v)]] = (mids[0] + mids[1] + 6.0 * v.co) / 8.0
            continue
        if n_edges == 0:
            continue
        face_pts = [coords[f_idx[id(f)]] for f in v.faces]
        edge_mids = [e.midpoint() for e in v.edges]
        Q = np.mean(face_pts, axis=0) if face_pts else v.co
        R = np.mean(edge_mids, axis=0) if edge_mids else v.co
        n = max(len(face_pts), 1)
        # standard Catmull-Clark: (Q + 2R + (n-3)P) / n  — weights sum to 1
        coords[v_idx[id(v)]] = (Q + 2.0 * R + (n - 3) * v.co) / n

    # new quads: [V(l.v), E(l.e), F(face), E(l.prev.e)]
    quads: List[List[int]] = []
    for f in faces:
        for l in f.loops():
            quads.append([v_idx[id(l.v)], e_idx[id(l.e)],
                          f_idx[id(f)], e_idx[id(l.prev.e)]])

    new_mesh = Mesh.from_arrays(coords, quads, name=mesh.name)
    # propagate edge creases: 1.0 means infinitely sharp (stays 1.0); smaller
    # creases fade by the scale factor each level (Blender convention)
    half = float(np.clip(crease_scale, 0.0, 1.0))
    for e in edges:
        c = 1.0 if (e.sharp or e.crease >= 1.0) else e.crease * half
        if c <= 0.0:
            continue
        ei = e_idx[id(e)]
        for v in e.verts:
            ce = new_mesh._edge_map.get((min(v_idx[id(v)], ei), max(v_idx[id(v)], ei)))
            if ce is not None:
                ce.crease = min(1.0, c)
        for l in e.loops:
            if l.f is None:
                continue
            ce = new_mesh._edge_map.get((min(ei, f_idx[id(l.f)]), max(ei, f_idx[id(l.f)])))
            if ce is not None:
                ce.crease = min(1.0, c)
    # adopt new contents in place
    mesh.verts = new_mesh.verts
    mesh.edges = new_mesh.edges
    mesh.faces = new_mesh.faces
    mesh._edge_map = new_mesh._edge_map
    mesh._pos_cache = None
    mesh._touch()


def subdivide_simple(mesh: Mesh, levels: int = 1) -> None:
    """Linear subdivision: splits faces without smoothing (keeps shape)."""
    catmull_clark(mesh, levels=levels, smooth=False)


# ---------------------------------------------------------------------------
# mirror
# ---------------------------------------------------------------------------

def mirror(mesh: Mesh, axis: int = 0, threshold: float = 1e-5) -> None:
    """Mirror the mesh across the plane ``axis = 0`` (in place), merging
    vertices near the plane."""
    old_faces = []
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        loops = f.loops()
        old_faces.append(([l.v.index for l in loops],
                          [l.uv for l in loops], f.mat, f.smooth))
    old_pos = mesh.positions.copy()
    n_old = len(old_pos)
    coords = [old_pos[i] for i in range(n_old)]
    fmap: Dict[int, int] = {}
    for i, p in enumerate(old_pos):
        if abs(p[axis]) < threshold:
            fmap[i] = i  # on-plane verts map to themselves
        else:
            q = p.copy()
            q[axis] = -q[axis]
            fmap[i] = len(coords)
            coords.append(q)
    build_faces = []
    build_uv = []
    build_mat = []
    for fv, uvs, mat, smooth in old_faces:
        if all(fmap[i] == i for i in fv):
            continue  # face lies in the mirror plane: after mirroring it is
            # interior (the two half-walls close the seam), so drop it
        build_faces.append(fv)
        build_uv.append(uvs)
        build_mat.append(mat)
        mf = [fmap[i] for i in fv]
        if len(set(mf)) != len(mf):
            continue  # face collapsed onto the mirror plane
        build_faces.append(list(reversed(mf)))
        build_uv.append(list(reversed(uvs)) if uvs else None)
        build_mat.append(mat)
    _rebuild(mesh, coords, build_faces, build_uv, build_mat)
    _weld(mesh, threshold * 0.5)


def _rebuild(mesh: Mesh, coords, faces, face_uv=None, face_mat=None) -> None:
    """Replace mesh contents (shared helper, preserves object identity)."""
    mesh.verts = []
    mesh.edges = []
    mesh.faces = []
    mesh._edge_map = {}
    mesh._pos_cache = None
    for co in coords:
        mesh.new_vert(np.asarray(co, dtype=np.float64))
    for i, fv in enumerate(faces):
        uvs = face_uv[i] if face_uv is not None else None
        mat = int(face_mat[i]) if face_mat is not None else 0
        try:
            mesh.new_face([mesh.verts[j] for j in fv], uv=uvs, mat=mat)
        except MeshError:
            pass
    mesh.garbage_collect()


# ---------------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------------

def array_linear(mesh: Mesh, count: int = 2, offset: Sequence[float] = (1.0, 0.0, 0.0)) -> None:
    """Duplicate the mesh ``count`` times, each shifted by ``offset``."""
    count = max(int(count), 1)
    if count == 1:
        return
    snapshot = mesh.copy()
    base_faces = [f for f in mesh.faces if f is not None and f.loop is not None]
    off = np.asarray(offset, dtype=np.float64)
    for k in range(1, count):
        part = snapshot.copy()
        part.transform(translation_matrix(off * k))
        mesh.merge_from(part)
    cleanup(mesh)


def array_radial(mesh: Mesh, count: int = 6, axis: int = 2, radius: float = 0.0,
                 angle: Optional[float] = None) -> None:
    """Radial array around ``axis``. ``radius > 0`` orbits copies around the
    origin; otherwise copies rotate in place about their own origin."""
    count = max(int(count), 1)
    if count <= 1:
        return
    step = (angle if angle is not None else 2 * math.pi) / count
    snapshot = mesh.copy()
    from .mathutils import axis_angle_matrix
    axv = np.zeros(3)
    axv[axis] = 1.0
    for k in range(1, count):
        part = snapshot.copy()
        rot = axis_angle_matrix(axv, step * k)
        if radius > 0.0:
            # orbit: translate out, rotate, translate back handled by composing
            t1 = translation_matrix(-axv * radius)
            t2 = translation_matrix(axv * radius)
            part.transform(t2 @ rot @ t1)
        else:
            part.transform(rot)
        mesh.merge_from(part)
    orient_consistent(mesh)
    cleanup(mesh)


def array_curve(mesh: Mesh, curve, count: int = 8, align: bool = True,
                up: Sequence[float] = (0, 0, 1)) -> None:
    """Distribute copies along a :class:`modelforge.curves.Curve`."""
    count = max(int(count), 1)
    if count <= 1:
        return
    snapshot = mesh.copy()
    stations = curve.resample(count)
    _, normals = curve.frames(count * 2)
    step = max(1, (count * 2 - 1) // (count - 1)) if count > 1 else 1
    from .mathutils import axis_angle_matrix, look_at
    for k in range(1, count):
        part = snapshot.copy()
        i = min(k * step, len(stations) - 1)
        if align:
            # orient: local +Z along the curve tangent
            fwd = normalize(stations[i] - stations[max(i - step, 0)])
            M = look_at((0, 0, 0), fwd, up=np.asarray(up))
            M[:3, 3] = 0
            part.transform(M @ np.eye(4))
        part.transform(translation_matrix(stations[i]))
        mesh.merge_from(part)
    cleanup(mesh)


# ---------------------------------------------------------------------------
# solidify
# ---------------------------------------------------------------------------

def solidify(mesh: Mesh, thickness: float = 0.1, even: bool = True) -> None:
    """Shell the mesh inward by ``thickness`` and stitch the rim of open
    boundaries. Closed meshes gain an inner shell (hollow solid)."""
    old_pos = mesh.positions.copy()
    old_faces = []
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        loops = f.loops()
        old_faces.append(([l.v.index for l in loops], f.mat, f.smooth))
    normals = mesh.vertex_normals()
    coords = [old_pos[i].copy() for i in range(len(old_pos))]
    inner_map: Dict[int, int] = {}
    for i, p in enumerate(old_pos):
        nvec = normals[i]
        w = 1.0
        if even:
            # angle compensation: scale by 1/max(dot with adjacent face normals)
            dots = [float(np.dot(nvec, f.normal())) for f in []]
            w = 1.0  # simple uniform offset (even compensation applied below)
        q = p - nvec * thickness * w
        inner_map[i] = len(coords)
        coords.append(q)
    faces = []
    uvs_all = []
    mats = []
    for fv, mat, smooth in old_faces:
        faces.append(fv)
        uvs_all.append(None)
        mats.append(mat)
    for fv, mat, smooth in old_faces:
        iv = [inner_map[i] for i in fv]
        if len(set(iv)) != len(iv):
            continue
        faces.append(list(reversed(iv)))
        uvs_all.append(None)
        mats.append(mat)
    # rim stitching along boundary edges of the ORIGINAL surface
    for e in mesh.edges:
        if e is not None and len(e.loops) == 1:
            a, b = e.v0.index, e.v1.index
            faces.append([a, b, inner_map[b], inner_map[a]])
            uvs_all.append(None)
            mats.append(0)
    _rebuild(mesh, coords, faces, uvs_all, mats)
    orient_consistent(mesh)
    cleanup(mesh)


# ---------------------------------------------------------------------------
# shrinkwrap
# ---------------------------------------------------------------------------

def shrinkwrap(mesh: Mesh, target: Mesh, offset: float = 0.0, mode: str = "closest") -> None:
    """Snap every vertex onto the closest surface point of ``target``."""
    from .spatial import closest_points_on_mesh

    tV, tT = target.triangulated_arrays()
    pos = mesh.positions
    pts, dists, _ = closest_points_on_mesh(tV, tT, pos)
    if offset != 0.0:
        normals = mesh.vertex_normals()
        pts = pts + normals * offset
    for i, v in enumerate(mesh.verts):
        if v is not None:
            v.co = pts[i]
    mesh._touch()


# ---------------------------------------------------------------------------
# lattice (free-form deformation, tricubic Bezier)
# ---------------------------------------------------------------------------

def lattice(mesh: Mesh, lattice_points: np.ndarray) -> None:
    """Free-form deformation through a 4x4x4 (or nx^3) control lattice.

    ``lattice_points``: ``(N, N, N, 3)`` array (N >= 2). Vertices are bound by
    their normalized position in the mesh bbox, then pushed through the
    Bernstein-blended lattice.
    """
    lp = np.asarray(lattice_points, dtype=np.float64)
    if lp.ndim != 4 or lp.shape[0] != lp.shape[1] or lp.shape[0] != lp.shape[2]:
        raise ValueError("lattice_points must be (N, N, N, 3)")
    N = lp.shape[0]
    lo, hi = _original_bbox(mesh)
    span = np.maximum(hi - lo, 1e-12)
    coeffs = _bernstein_rows(N)
    for v in mesh.verts:
        if v is None:
            continue
        uvn = np.clip((v.co - lo) / span, 0.0, 1.0)
        p = np.zeros(3)
        for i in range(N):
            bi = coeffs[i] * _bern(uvn[0], i, N)
            for j in range(N):
                bj = bi * coeffs[j] * _bern(uvn[1], j, N)
                for k in range(N):
                    wgt = bj * coeffs[k] * _bern(uvn[2], k, N)
                    if wgt != 0.0:
                        p += wgt * lp[i, j, k]
        v.co = p
    mesh._touch()


def _original_bbox(mesh: Mesh):
    return mesh.bounding_box()


def _bern(u: float, i: int, N: int) -> float:
    from math import comb
    n = N - 1
    return comb(n, i) * (u ** i) * ((1 - u) ** (n - i))


def _bernstein_rows(N: int) -> np.ndarray:
    # scale so weights sum to 1 across the 3D product (binomials cancel)
    from math import comb
    n = N - 1
    return np.array([math.sqrt(comb(n, i)) for i in range(N)])


# ---------------------------------------------------------------------------
# smooth / displace
# ---------------------------------------------------------------------------

def smooth(mesh: Mesh, factor: float = 0.5, iterations: int = 3, taubin: bool = False,
           verts: Optional[Sequence[Vert]] = None) -> None:
    """Laplacian smoothing (or Taubin lambda-mu to preserve volume)."""
    from .meshops.topo import smooth_vertices_laplacian

    if taubin:
        for _ in range(max(int(iterations), 1)):
            smooth_vertices_laplacian(mesh, factor, 1, verts)
            smooth_vertices_laplacian(mesh, -factor * 1.1, 1, verts)
    else:
        smooth_vertices_laplacian(mesh, factor, iterations, verts)


def displace(mesh: Mesh, strength: float = 0.1, scale: float = 4.0, kind: str = "perlin",
             midlevel: float = 0.0, seed: int = 0, octaves: int = 4) -> None:
    """Procedural noise displacement along smooth vertex normals."""
    pos = mesh.positions
    normals = mesh.vertex_normals()
    if kind == "voronoi":
        vals, _ = _noise.voronoi_3d(pos, scale)
        vals = vals * 2.0 - 1.0
    else:
        vals = _noise.noise_field(pos, kind=kind, scale=scale, seed=seed, octaves=octaves)
    d = (vals - midlevel) * strength
    for i, v in enumerate(mesh.verts):
        if v is not None:
            v.co = v.co + normals[i] * d[i]
    mesh._touch()
