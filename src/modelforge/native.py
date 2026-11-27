"""Optional native accelerator: load the C++ extension or fall back to NumPy.

Every function here dispatches to ``modelforge._modelforge_native`` (compiled at
install time when pybind11 + a C++ compiler are available) and otherwise uses
a pure-NumPy reference implementation. The two paths are API-identical, so
engine code never branches on availability.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:  # optional, compiled by setup.py when a toolchain is present
    from . import _modelforge_native as _ext  # type: ignore[attr-defined]

    HAS_NATIVE = True
except ImportError:  # pragma: no cover - environment dependent
    _ext = None
    HAS_NATIVE = False


# ---------------------------------------------------------------------------
# weld (merge by distance)
# ---------------------------------------------------------------------------

def _weld_reference(positions: np.ndarray, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform-grid clustering weld. Returns ``(merged_positions, remap)``."""
    pos = np.asarray(positions, dtype=np.float64)
    n = len(pos)
    inv = 1.0 / max(tol, 1e-12)
    reps: dict = {}
    remap = np.empty(n, dtype=np.int64)
    merged: list = []
    tol_sq = tol * tol
    for i in range(n):
        cx, cy, cz = pos[i] * inv
        cx_i, cy_i, cz_i = int(cx // 1), int(cy // 1), int(cz // 1)
        found = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    idxs = reps.get((cx_i + dx, cy_i + dy, cz_i + dz))
                    if not idxs:
                        continue
                    for r in idxs:
                        d = pos[i] - merged[r]
                        if float(d @ d) <= tol_sq:
                            found = r
                            break
                    if found >= 0:
                        break
                if found >= 0:
                    break
            if found >= 0:
                break
        if found < 0:
            found = len(merged)
            merged.append(pos[i].copy())
            reps.setdefault((cx_i, cy_i, cz_i), []).append(found)
        remap[i] = found
    return np.asarray(merged, dtype=np.float64), remap


def weld(positions: np.ndarray, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Merge coincident vertices within ``tol``; returns merged positions + per-index remap."""
    if HAS_NATIVE:
        return _ext.weld(np.asarray(positions, dtype=np.float64), float(tol))
    return _weld_reference(positions, tol)


# ---------------------------------------------------------------------------
# vertex normals
# ---------------------------------------------------------------------------

def _vertex_normals_reference(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    pos = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    normals = np.zeros_like(pos)
    if len(tris):
        v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)  # area weighted
        for k in range(3):
            np.add.at(normals, tris[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(lens < 1e-12, 1.0, lens)


def vertex_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals for a triangulated mesh."""
    if HAS_NATIVE:
        return _ext.vertex_normals(np.asarray(positions, dtype=np.float64),
                                   np.asarray(tris, dtype=np.int64))
    return _vertex_normals_reference(positions, tris)


# ---------------------------------------------------------------------------
# closest points on mesh
# ---------------------------------------------------------------------------

def closest_points(verts: np.ndarray, tris: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .spatial import closest_points_on_mesh  # local import to avoid a cycle

    if HAS_NATIVE:
        return _ext.closest_points(np.asarray(verts, dtype=np.float64),
                                   np.asarray(tris, dtype=np.int64),
                                   np.asarray(points, dtype=np.float64))
    return closest_points_on_mesh(verts, tris, points)


# ---------------------------------------------------------------------------
# batch raycast
# ---------------------------------------------------------------------------

def raycast_batch(verts: np.ndarray, tris: np.ndarray, origins: np.ndarray,
                  directions: np.ndarray, max_dist: float = 1e18) -> Tuple[np.ndarray, np.ndarray]:
    from .spatial import raycast as _raycast_one, TriGrid

    if HAS_NATIVE:
        return _ext.raycast_batch(np.asarray(verts, dtype=np.float64),
                                  np.asarray(tris, dtype=np.int64),
                                  np.asarray(origins, dtype=np.float64),
                                  np.asarray(directions, dtype=np.float64),
                                  float(max_dist))
    grid = TriGrid(verts, tris)
    dists = np.full(len(origins), -1.0)
    ids = np.full(len(origins), -1, dtype=np.int64)
    for i in range(len(origins)):
        t, tid = _raycast_one(verts, tris, origins[i], directions[i], grid=grid, max_dist=max_dist)
        dists[i], ids[i] = t, tid
    return dists, ids


def describe() -> str:
    return f"native extension: {'available' if HAS_NATIVE else 'unavailable (NumPy fallback active)'}"
