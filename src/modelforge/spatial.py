"""Spatial acceleration structures: triangle grids, raycasts, closest points,
inside tests and mesh-mesh overlap queries. Used by shrinkwrap, snapping,
intersection checks, voxelization and remeshing.

Hot paths transparently dispatch to the optional C++ extension
(``modelforge._modelforge_native``) when installed; the NumPy implementations
here are the always-available reference.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import native
from .mathutils import EPS

__all__ = [
    "TriGrid",
    "raycast",
    "raycast_batch",
    "closest_points_on_mesh",
    "points_inside_mesh",
    "tri_tri_intersect",
    "mesh_mesh_candidate_pairs",
    "mesh_mesh_intersecting",
]


class TriGrid:
    """Uniform grid bucketing triangle indices by their 3D bounding boxes.

    Parameters
    ----------
    verts: (N, 3) vertex positions
    tris:  (T, 3) triangle vertex indices (ints)
    resolution: grid cells per axis (auto if None)
    """

    def __init__(self, verts: np.ndarray, tris: np.ndarray, resolution: Optional[int] = None) -> None:
        self.verts = np.asarray(verts, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        n = max(len(self.tris), 1)
        if resolution is None:
            resolution = int(np.clip(round(n ** (1.0 / 3.0)) * 2, 4, 96))
        tri_pts = self.verts[self.tris]  # (T, 3, 3)
        self.lo = tri_pts.min(axis=(0, 1))
        self.hi = tri_pts.max(axis=(0, 1))
        self.resolution = int(resolution)
        self.cell_size = np.maximum((self.hi - self.lo) / self.resolution, 1e-12)
        self.grid: dict = {}
        tv = tri_pts
        lo_cells = np.floor((tv.min(axis=1) - self.lo) / self.cell_size).astype(np.int64)
        hi_cells = np.floor((tv.max(axis=1) - self.lo) / self.cell_size).astype(np.int64)
        np.clip(lo_cells, 0, self.resolution - 1, out=lo_cells)
        np.clip(hi_cells, 0, self.resolution - 1, out=hi_cells)
        for t in range(len(self.tris)):
            for ix in range(lo_cells[t, 0], hi_cells[t, 0] + 1):
                for iy in range(lo_cells[t, 1], hi_cells[t, 1] + 1):
                    for iz in range(lo_cells[t, 2], hi_cells[t, 2] + 1):
                        self.grid.setdefault((ix, iy, iz), []).append(t)

    def cell_of(self, p: np.ndarray) -> Tuple[int, int, int]:
        c = np.floor((np.asarray(p, dtype=np.float64) - self.lo) / self.cell_size).astype(np.int64)
        return (int(np.clip(c[0], 0, self.resolution - 1)),
                int(np.clip(c[1], 0, self.resolution - 1)),
                int(np.clip(c[2], 0, self.resolution - 1)))

    def ring_cells(self, cell: Tuple[int, int, int], r: int):
        lo_x, hi_x = max(0, cell[0] - r), min(self.resolution - 1, cell[0] + r)
        for ix in range(lo_x, hi_x + 1):
            lo_y, hi_y = max(0, cell[1] - r), min(self.resolution - 1, cell[1] + r)
            for iy in range(lo_y, hi_y + 1):
                lo_z, hi_z = max(0, cell[2] - r), min(self.resolution - 1, cell[2] + r)
                for iz in range(lo_z, hi_z + 1):
                    yield (ix, iy, iz)


# ---------------------------------------------------------------------------
# raycasting
# ---------------------------------------------------------------------------

def raycast(verts: np.ndarray, tris: np.ndarray, orig: np.ndarray, direction: np.ndarray,
            grid: Optional[TriGrid] = None, max_dist: float = 1e18) -> Tuple[float, int]:
    """Cast one ray. Returns ``(distance, tri_index)``, ``(-1.0, -1)`` on miss."""
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    orig = np.asarray(orig, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if grid is None:
        grid = TriGrid(verts, tris)
    cell = grid.cell_of(orig)
    best_t, best_tri = max_dist, -1
    r = 0
    res = grid.resolution
    while r <= 2 * res and best_t == max_dist:
        for c in grid.ring_cells(cell, r):
            for t in grid.grid.get(c, ()):
                if best_tri == t:
                    continue
                v0, v1, v2 = verts[tris[t]]
                e1, e2 = v1 - v0, v2 - v0
                pvec = np.cross(direction, e2)
                det = np.dot(e1, pvec)
                if abs(det) < 1e-12:
                    continue
                inv = 1.0 / det
                tvec = orig - v0
                u = np.dot(tvec, pvec) * inv
                if u < -1e-9 or u > 1.0 + 1e-9:
                    continue
                qvec = np.cross(tvec, e1)
                v = np.dot(direction, qvec) * inv
                if v < -1e-9 or u + v > 1.0 + 1e-9:
                    continue
                tt = np.dot(e2, qvec) * inv
                if 1e-9 < tt < best_t:
                    best_t, best_tri = tt, t
        r += 1
        # stop expanding once the ring is farther than the best hit
        if best_t < r * float(np.linalg.norm(grid.cell_size)):
            break
    if best_tri < 0 or best_t >= max_dist:
        return -1.0, -1
    return best_t, best_tri


def raycast_batch(verts: np.ndarray, tris: np.ndarray, origins: np.ndarray, directions: np.ndarray,
                  max_dist: float = 1e18) -> Tuple[np.ndarray, np.ndarray]:
    """Cast N rays (origins (N,3), directions (N,3) or one shared (3,)).

    Returns ``(distances, tri_ids)`` with ``-1`` for misses. Uses the native
    extension when available.
    """
    origins = np.atleast_2d(np.asarray(origins, dtype=np.float64))
    directions = np.asarray(directions, dtype=np.float64)
    if directions.ndim == 1:
        directions = np.tile(directions, (len(origins), 1))
    if native.HAS_NATIVE:
        return native.raycast_batch(verts, tris, origins, directions, max_dist)
    grid = TriGrid(verts, tris)
    dists = np.full(len(origins), -1.0)
    tri_ids = np.full(len(origins), -1, dtype=np.int64)
    for i in range(len(origins)):
        t, tid = raycast(verts, tris, origins[i], directions[i], grid=grid, max_dist=max_dist)
        dists[i], tri_ids[i] = t, tid
    return dists, tri_ids


# ---------------------------------------------------------------------------
# closest points (batched, vectorized over candidate triangles)
# ---------------------------------------------------------------------------

def _closest_on_tris_batch(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closest point on each triangle in a stacked batch to one query point.

    Vectorized version of Ericson's ``closest_point_on_tri``.
    Returns ``(points (T,3), squared_distances (T,))``.
    """
    ab, ac, ap = b - a, c - a, p[None, :] - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    denom = d00 * d11 - d01 * d01
    denom = np.where(np.abs(denom) < 1e-18, 1e-18, denom)

    # barycentric of the projection
    v = (d11 * d1 - d01 * d2) / denom
    w = (d00 * d2 - d01 * d1) / denom
    proj = a + ab * v[:, None] + ac * w[:, None]

    # region tests: pick the correct candidate per triangle
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    cand_pts = np.stack([a, b, c, a, a, b, proj], axis=0)  # (7, T, 3)
    cand_ok = np.stack([
        (d1 <= 0) & (d2 <= 0),                    # vertex a
        (d3 >= 0) & (d4 <= d3),                   # vertex b
        (d6 >= 0) & (d5 <= d6),                   # vertex c
        (vc <= 0) & (d1 >= 0) & (d3 <= 0),        # edge ab
        (vb <= 0) & (d2 >= 0) & (d6 <= 0),        # edge ac
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),  # edge bc
        np.ones_like(d1, dtype=bool),             # face
    ], axis=0)

    # first True wins
    chosen = np.zeros((len(a), 3))
    chosen_sq = np.full(len(a), np.inf)
    remaining = np.ones(len(a), dtype=bool)
    for k in range(cand_ok.shape[0]):
        m = cand_ok[k] & remaining
        pts = cand_pts[k]
        if m.any():
            d = pts[m] - p[None, :]
            sq = np.einsum("ij,ij->i", d, d)
            chosen[m] = pts[m]
            chosen_sq[m] = sq
            remaining &= ~m
    return chosen, chosen_sq


def closest_points_on_mesh(verts: np.ndarray, tris: np.ndarray, points: np.ndarray,
                           grid: Optional[TriGrid] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest surface point for each query point.

    Returns ``(closest (N,3), distances (N,), tri_ids (N,))``.
    """
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if native.HAS_NATIVE and len(points) * len(tris) > 2_000_000:
        return native.closest_points(verts, tris, points)
    if grid is None:
        grid = TriGrid(verts, tris)
    tv = verts[tris]
    out_pts = np.zeros((len(points), 3))
    out_d = np.zeros(len(points))
    out_t = np.full(len(points), -1, dtype=np.int64)
    for i, p in enumerate(points):
        r = 0
        best_sq = np.inf
        best_t = -1
        best_pt = p.copy()
        cell = grid.cell_of(p)
        while r <= 2 * grid.resolution:
            cand_ids: List[int] = []
            for c in grid.ring_cells(cell, r):
                cand_ids.extend(grid.grid.get(c, ()))
            if cand_ids:
                ids = np.unique(np.asarray(cand_ids, dtype=np.int64))
                a, b, c = tv[ids, 0], tv[ids, 1], tv[ids, 2]
                pts, sq = _closest_on_tris_batch(p, a, b, c)
                k = int(np.argmin(sq))
                if sq[k] < best_sq:
                    best_sq, best_t, best_pt = float(sq[k]), int(ids[k]), pts[k]
            # rings are searched in order; once a ring farther than the best
            # distance is fully empty of better candidates we can stop
            ring_min = r * float(np.linalg.norm(grid.cell_size))
            if best_sq <= ring_min * ring_min:
                break
            r += 1
        out_pts[i], out_d[i], out_t[i] = best_pt, np.sqrt(max(best_sq, 0.0)), best_t
    return out_pts, out_d, out_t


# ---------------------------------------------------------------------------
# inside / outside tests
# ---------------------------------------------------------------------------

def points_inside_mesh(verts: np.ndarray, tris: np.ndarray, points: np.ndarray,
                       direction: np.ndarray = (1.0, 0.0, 0.0)) -> np.ndarray:
    """Even-odd ray-parity containment test; returns bool array."""
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    dists, _ = raycast_batch(verts, tris, points, np.asarray(direction, dtype=np.float64))
    return dists >= 0.0


# ---------------------------------------------------------------------------
# triangle-triangle & mesh-mesh intersection
# ---------------------------------------------------------------------------

def tri_tri_intersect(p1: np.ndarray, q1: np.ndarray, r1: np.ndarray,
                      p2: np.ndarray, q2: np.ndarray, r2: np.ndarray, eps: float = 1e-10) -> bool:
    """Moller's triangle-triangle overlap test (scalar, for candidate pairs)."""
    # separating-axis test via signed distances + edge-edge cross products
    def _seg_tri(a, b, t0, t1, t2):
        # returns True if segment ab intersects triangle t0t1t2
        n = np.cross(t1 - t0, t2 - t0)
        da, db = np.dot(a - t0, n), np.dot(b - t0, n)
        if abs(da) < eps and abs(db) < eps:
            # coplanar segment: fall back to point-in-triangle tests
            for pt in (a, b):
                if _point_in_tri(pt, t0, t1, t2, eps):
                    return True
            return False
        if (da > eps and db > -eps) or (da < -eps and db < eps):
            return False
        t = da / (da - db) if abs(da - db) > eps else 0.5
        return _point_in_tri(a + (b - a) * t, t0, t1, t2, eps)

    def _point_in_tri(p, t0, t1, t2, eps):
        n = np.cross(t1 - t0, t2 - t0)
        if abs(np.dot(p - t0, n)) > eps * max(1.0, np.linalg.norm(n)):
            return False
        return _same_side_bary(p, t0, t1, t2, eps)

    def _same_side_bary(p, a, b, c, eps):
        # barycentric coordinates all in [0, 1]  <=>  point in triangle
        v0, v1, v2 = b - a, c - a, p - a
        d00, d01, d11 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v1, v1)
        d20, d21 = np.dot(v2, v0), np.dot(v2, v1)
        denom = d00 * d11 - d01 * d01
        if abs(denom) < eps:
            return False
        u = (d11 * d20 - d01 * d21) / denom
        v = (d00 * d21 - d01 * d20) / denom
        return u >= -eps and v >= -eps and u + v <= 1.0 + eps

    t1 = (p1, q1, r1)
    t2 = (p2, q2, r2)
    # quick AABB rejection
    a1 = np.minimum.reduce(t1)
    b1 = np.maximum.reduce(t1)
    a2 = np.minimum.reduce(t2)
    b2 = np.maximum.reduce(t2)
    if np.any(a1 > b2 + eps) or np.any(a2 > b1 + eps):
        return False
    # edges of t1 vs t2 and vice versa
    for (a, b) in ((p1, q1), (q1, r1), (r1, p1)):
        if _seg_tri(a, b, *t2):
            return True
    for (a, b) in ((p2, q2), (q2, r2), (r2, p2)):
        if _seg_tri(a, b, *t1):
            return True
    return False


def mesh_mesh_candidate_pairs(verts_a: np.ndarray, tris_a: np.ndarray,
                              verts_b: np.ndarray, tris_b: np.ndarray,
                              max_pairs: int = 200_000) -> np.ndarray:
    """Coarse candidate triangle pairs between two meshes via AABB grid."""
    grid_b = TriGrid(verts_b, tris_b)
    tv_a = np.asarray(verts_a, dtype=np.float64)[np.asarray(tris_a, dtype=np.int64)]
    pairs = []
    res = grid_b.resolution
    for t in range(len(tris_a)):
        lo = np.floor((tv_a[t].min(axis=0) - grid_b.lo) / grid_b.cell_size).astype(np.int64)
        hi = np.floor((tv_a[t].max(axis=0) - grid_b.lo) / grid_b.cell_size).astype(np.int64)
        lo = np.clip(lo, 0, res - 1)
        hi = np.clip(hi, 0, res - 1)
        found = set()
        for ix in range(lo[0], hi[0] + 1):
            for iy in range(lo[1], hi[1] + 1):
                for iz in range(lo[2], hi[2] + 1):
                    found.update(grid_b.grid.get((ix, iy, iz), ()))
        for t_b in found:
            pairs.append((t, t_b))
            if len(pairs) >= max_pairs:
                return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2) if pairs else np.zeros((0, 2), dtype=np.int64)


def mesh_mesh_intersecting(verts_a: np.ndarray, tris_a: np.ndarray,
                           verts_b: np.ndarray, tris_b: np.ndarray) -> bool:
    """True if any triangle of A intersects any triangle of B."""
    pairs = mesh_mesh_candidate_pairs(verts_a, tris_a, verts_b, tris_b)
    va, vb = np.asarray(verts_a, dtype=np.float64), np.asarray(verts_b, dtype=np.float64)
    ta, tb = np.asarray(tris_a, dtype=np.int64), np.asarray(tris_b, dtype=np.int64)
    for (i, j) in pairs:
        p1, q1, r1 = va[ta[i]]
        p2, q2, r2 = vb[tb[j]]
        if tri_tri_intersect(p1, q1, r1, p2, q2, r2):
            return True
    return False
