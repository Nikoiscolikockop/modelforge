"""Exact CSG booleans via manifold3d, plus a voxel fallback and a surface-nets
voxel remesher.

``boolean()`` uses the manifold3d library (robust, exact, production CSG) when
available. Without it, ``boolean_voxel`` combines occupancy grids and rebuilds
with surface nets (watertight approximation).

``voxel_remesh`` rebuilds any mesh as a watertight, uniformly-tessellated
surface at a given resolution - the standard "fuse organic parts" tool.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .halfedge import Mesh
from .meshops.topo import cleanup, orient_consistent, weld as _weld

__all__ = ["boolean", "boolean_voxel", "voxel_remesh", "HAS_MANIFOLD"]

try:
    import manifold3d as _m3d

    HAS_MANIFOLD = True
except ImportError:  # pragma: no cover
    _m3d = None
    HAS_MANIFOLD = False


def _to_triman(mesh: Mesh) -> Tuple[np.ndarray, np.ndarray]:
    """Welded, triangulated copy of a mesh (preparation for CSG / remesh)."""
    work = mesh.copy()
    _weld(work, 1e-6)
    from .meshops.topo import triangulate_faces

    triangulate_faces(work)
    cleanup(work)
    return work.triangulated_arrays()


def _manifold_from(mesh: Mesh):
    V, T = _to_triman(mesh)
    props = np.asarray(V, dtype=np.float32)
    tris = np.asarray(T, dtype=np.uint32)
    return _m3d.Manifold(_m3d.Mesh(vert_properties=props, tri_verts=tris))


def _mesh_from_manifold(man) -> Mesh:
    mm = man.to_mesh()
    verts = np.asarray(mm.vert_properties, dtype=np.float64)[:, :3]
    tv = mm.tri_verts
    tris = np.asarray(tv() if callable(tv) else tv, dtype=np.int64)
    m = Mesh.from_tri_arrays(verts, tris, name="Boolean")
    _weld(m, 1e-6)
    orient_consistent(m)
    cleanup(m)
    return m


def boolean(mesh_a: Mesh, mesh_b: Mesh, op: str = "union") -> Mesh:
    """Exact CSG boolean of two closed meshes.

    ``op``: ``'union'``, ``'difference'`` or ``'intersect'``.
    Returns a NEW watertight Mesh (inputs are untouched). Requires
    ``manifold3d`` (``pip install manifold3d``); falls back to
    :func:`boolean_voxel` when unavailable.
    """
    if op not in ("union", "difference", "intersect"):
        raise ValueError(f"unknown boolean op {op!r}")
    if not _m3d:
        return boolean_voxel(mesh_a, mesh_b, op)
    A = _manifold_from(mesh_a)
    B = _manifold_from(mesh_b)
    if op == "union":
        result = A + B
    elif op == "difference":
        result = A - B
    else:
        result = A ^ B
    return _mesh_from_manifold(result)


# ---------------------------------------------------------------------------
# voxelization + surface nets (fallback booleans and remeshing)
# ---------------------------------------------------------------------------

def _voxelize_nodes(V: np.ndarray, T: np.ndarray, lo: np.ndarray, cell: float,
                    shape: Tuple[int, int, int]) -> np.ndarray:
    """Occupancy at grid nodes: parity along three axes with majority vote.

    Each axis casts one jittered ray per column and records all crossings;
    the 3-axis majority removes axis-aligned tangency artifacts (silhouettes,
    poles). The small off-axis jitter breaks degenerate ray/edge hits.
    """
    from .spatial import TriGrid

    grid = TriGrid(V, T)
    votes = None
    for axis in (0, 1, 2):
        parity = _parity_along_axis(V, T, lo, cell, shape, grid, axis).astype(np.int32)
        votes = parity if votes is None else votes + parity
    return votes >= 2  # majority over 3 axis directions


def _parity_along_axis(V: np.ndarray, T: np.ndarray, lo: np.ndarray, cell: float,
                       shape, grid, axis: int) -> np.ndarray:
    """Parity occupancy from rays along one axis (jittered off-axis)."""
    nx, ny, nz = shape
    res = grid.resolution
    nodes = np.zeros((nx + 1, ny + 1, nz + 1), dtype=bool)
    d = np.zeros(3)
    d[axis] = 1.0
    d[(axis + 1) % 3] = 3e-5
    d[(axis + 2) % 3] = 7e-5
    d /= np.linalg.norm(d)
    clamp = lambda q: int(np.clip(q, 0, res - 1))
    other = [a for a in range(3) if a != axis]
    for ia in range(shape[other[0]] + 1):
        ua = lo[other[0]] + cell * ia
        ca = clamp((ua - grid.lo[other[0]]) / grid.cell_size[other[0]])
        for ib in range(shape[other[1]] + 1):
            ub = lo[other[1]] + cell * ib
            cb = clamp((ub - grid.lo[other[1]]) / grid.cell_size[other[1]])
            orig = np.array([lo[0], lo[1], lo[2]]) - cell
            orig[axis] = lo[axis] - cell
            orig[other[0]] = ua
            orig[other[1]] = ub
            cand = set()
            for ix in range(res):
                key = [0, 0, 0]
                key[axis] = ix
                key[other[0]] = ca
                key[other[1]] = cb
                cand.update(grid.grid.get(tuple(key), ()))
            crossings = []
            for t in cand:
                v0, v1, v2 = V[T[t]]
                tt = _moller(orig, d, v0, v1, v2)
                if tt >= 0.0:
                    crossings.append(orig[axis] + tt * d[axis])
            cross = np.sort(np.asarray(crossings))
            node_along = lo[axis] + cell * np.arange(shape[axis] + 1)
            beyond = len(cross) - np.searchsorted(cross, node_along, side="right")
            idx = [slice(None)] * 3
            idx[axis] = slice(None)
            idx[other[0]] = ia
            idx[other[1]] = ib
            nodes[tuple(idx)] = (beyond % 2) == 1
    return nodes


def _moller(orig, d, v0, v1, v2, eps=1e-9) -> float:
    e1 = v1 - v0
    e2 = v2 - v0
    pv = np.cross(d, e2)
    det = np.dot(e1, pv)
    if abs(det) < 1e-12:
        return -1.0
    inv = 1.0 / det
    tv = orig - v0
    u = np.dot(tv, pv) * inv
    if u < -eps or u > 1.0 + eps:
        return -1.0
    qv = np.cross(tv, e1)
    v = np.dot(d, qv) * inv
    if v < -eps or u + v > 1.0 + eps:
        return -1.0
    t = np.dot(e2, qv) * inv
    return t if t > eps else -1.0


def _grid_bounds(mesh: Mesh, resolution: int) -> Tuple[np.ndarray, float, Tuple[int, int, int]]:
    lo, hi = mesh.bounding_box()
    lo = lo - 2 * (hi - lo) * 0.01 - 1e-6
    hi = hi + 2 * (hi - lo) * 0.01 + 1e-6
    span = hi - lo
    cell = float(np.max(span) / max(resolution, 4))
    shape = tuple(int(np.ceil(s / cell)) for s in span)
    return lo, cell, shape


def _surface_nets(nodes: np.ndarray, lo: np.ndarray, cell: float, name: str,
                  sdf: Optional[dict] = None) -> Mesh:
    """Surface nets over an occupancy grid; watertight quad mesh.

    ``sdf``: optional mapping ``node tuple -> signed distance`` used to
    interpolate edge crossings accurately (otherwise edge midpoints are used,
    which slightly shrinks curved surfaces).
    """
    nx, ny, nz = nodes.shape
    nx, ny, nz = nx - 1, ny - 1, nz - 1
    verts_idx: dict = {}
    coords: list = []

    def node_pos(i, j, k):
        return np.array([i * cell + lo[0], j * cell + lo[1], k * cell + lo[2]])

    def crossing_point(i, j, k, di, dj, dk):
        a = (i, j, k)
        b = (i + di, j + dj, k + dk)
        pa, pb = node_pos(*a), node_pos(*b)
        if sdf is not None and a in sdf and b in sdf:
            da, db = sdf[a], sdf[b]
            denom = da - db
            if abs(denom) > 1e-12:
                t = float(np.clip(da / denom, 0.05, 0.95))
                return pa + (pb - pa) * t
        return (pa + pb) * 0.5

    def cell_vertex(i: int, j: int, k: int) -> Optional[int]:
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            return None
        key = (i, j, k)
        if key in verts_idx:
            return verts_idx[key]
        corners = nodes[i:i + 2, j:j + 2, k:k + 2]
        if corners.min() == corners.max():
            return None
        pos = np.zeros(3)
        cnt = 0
        base = corners[0, 0, 0]
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    if corners[dx, dy, dz] != base:
                        pos += crossing_point(i, j, k, dx, dy, dz)
                        cnt += 1
        if cnt == 0:
            return None
        verts_idx[key] = len(coords)
        coords.append(pos / cnt)
        return verts_idx[key]

    faces: list = []

    def add_quad(a: Optional[int], b: Optional[int], c: Optional[int], d: Optional[int]) -> None:
        if a is not None and b is not None and c is not None and d is not None:
            if len({a, b, c, d}) == 4:
                faces.append([a, b, c, d])

    # x-direction edges
    for i in range(nx):
        for j in range(ny + 1):
            for k in range(nz + 1):
                if nodes[i, j, k] != nodes[i + 1, j, k]:
                    add_quad(cell_vertex(i, j - 1, k - 1), cell_vertex(i, j, k - 1),
                             cell_vertex(i, j, k), cell_vertex(i, j - 1, k))
    # y-direction edges
    for i in range(nx + 1):
        for j in range(ny):
            for k in range(nz + 1):
                if nodes[i, j, k] != nodes[i, j + 1, k]:
                    add_quad(cell_vertex(i - 1, j, k - 1), cell_vertex(i - 1, j, k),
                             cell_vertex(i, j, k), cell_vertex(i, j, k - 1))
    # z-direction edges
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz):
                if nodes[i, j, k] != nodes[i, j, k + 1]:
                    add_quad(cell_vertex(i - 1, j - 1, k), cell_vertex(i, j - 1, k),
                             cell_vertex(i, j, k), cell_vertex(i - 1, j, k))
    m = Mesh.from_arrays(np.asarray(coords), faces, name=name)
    orient_consistent(m)
    cleanup(m)
    return m


def _mixed_node_mask(nodes: np.ndarray) -> np.ndarray:
    """Boolean mask over nodes touching a sign-changing cell."""
    nx, ny, nz = nodes.shape
    mixed = np.zeros((nx - 1, ny - 1, nz - 1), dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                mixed |= nodes[dx:dx + nx - 1, dy:dy + ny - 1, dz:dz + nz - 1] != nodes[0:nx - 1, 0:ny - 1, 0:nz - 1]
    mask = np.zeros_like(nodes)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                mask[dx:dx + nx - 1, dy:dy + ny - 1, dz:dz + nz - 1] |= mixed
    return mask


def _node_sdf(nodes: np.ndarray, lo: np.ndarray, cell: float,
              surfaces: list) -> dict:
    """Signed distance estimate at nodes adjacent to the surface band.

    ``surfaces``: list of ``(V, T)`` triangulated meshes; distance is the
    minimum over all of them, sign taken from the parity occupancy.
    """
    from . import native

    mask = _mixed_node_mask(nodes)
    ids = np.argwhere(mask)
    if len(ids) == 0:
        return {}
    pts = np.column_stack([lo[0] + cell * ids[:, 0], lo[1] + cell * ids[:, 1],
                           lo[2] + cell * ids[:, 2]])
    best = np.full(len(pts), np.inf)
    for V, T in surfaces:
        _, d, _ = native.closest_points(V, T, pts)
        best = np.minimum(best, d)
    inside = nodes[mask]
    sdf = {}
    for k in range(len(ids)):
        sdf[(int(ids[k, 0]), int(ids[k, 1]), int(ids[k, 2]))] = (
            -float(best[k]) if inside[k] else float(best[k]))
    return sdf


def boolean_voxel(mesh_a: Mesh, mesh_b: Mesh, op: str = "union",
                  resolution: int = 48) -> Mesh:
    """Approximate voxel boolean (watertight, surface-nets rebuilt)."""
    if op not in ("union", "difference", "intersect"):
        raise ValueError(f"unknown boolean op {op!r}")
    VA, TA = _to_triman(mesh_a)
    VB, TB = _to_triman(mesh_b)
    # combined bounds
    lo = np.minimum(mesh_a.bounding_box()[0], mesh_b.bounding_box()[0]) - 1e-6
    hi = np.maximum(mesh_a.bounding_box()[1], mesh_b.bounding_box()[1]) + 1e-6
    pad = (hi - lo) * 0.01
    lo, hi = lo - pad, hi + pad
    cell = float(np.max(hi - lo) / max(resolution, 4))
    shape = tuple(int(np.ceil(s / cell)) for s in (hi - lo))
    na = _voxelize_nodes(VA, TA, lo, cell, shape)
    nb = _voxelize_nodes(VB, TB, lo, cell, shape)
    if op == "union":
        nodes = na | nb
    elif op == "difference":
        nodes = na & ~nb
    else:
        nodes = na & nb
    sdf = _node_sdf(nodes, lo, cell, [(VA, TA), (VB, TB)])
    return _surface_nets(nodes, lo, cell, f"Boolean_{op}", sdf=sdf)


def voxel_remesh(mesh: Mesh, resolution: int = 48) -> Mesh:
    """Rebuild the mesh as a watertight surface-nets solid at ``resolution``
    cells across the largest bbox dimension."""
    V, T = _to_triman(mesh)
    lo, cell, shape = _grid_bounds(mesh, resolution)
    nodes = _voxelize_nodes(V, T, lo, cell, shape)
    sdf = _node_sdf(nodes, lo, cell, [(V, T)])
    return _surface_nets(nodes, lo, cell, f"{mesh.name}_remesh", sdf=sdf)
