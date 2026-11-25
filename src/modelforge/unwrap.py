"""UV unwrapping: smart axis-cluster projection with island packing, plus
cube / cylindrical / spherical presets.

``smart_uv_project`` clusters faces by dominant normal direction (6 axis
bins), projects each cluster orthographically, normalizes each island and
shelf-packs the islands into the unit square. UVs land per-corner on loops
(``loop.uv``). This is an approximation of Blender's Smart UV Project: fast,
deterministic, non-overlapping, good enough for baked procedural textures.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .halfedge import Face, Mesh

__all__ = ["smart_uv_project", "cube_project", "cylinder_project", "sphere_project"]


_AXIS_FRAMES = [
    (0, ((0, 1), (0, 2), 1.0)),    # +X: project (y, z)
    (0, ((0, 1), (0, 2), -1.0)),   # -X
    (1, ((1, 0), (1, 2), 1.0)),    # +Y: project (x, z)
    (1, ((1, 0), (1, 2), -1.0)),   # -Y
    (2, ((2, 0), (2, 1), 1.0)),    # +Z: project (x, y)
    (2, ((2, 0), (2, 1), -1.0)),   # -Z
]


def _axis_of_face(f: Face) -> int:
    n = f.normal()
    a = int(np.argmax(np.abs(n)))
    return a * 2 + (0 if n[a] >= 0 else 1)


def _project_face(f: Face, axis_bin: int) -> List[Tuple[float, float]]:
    sign = 1.0 if axis_bin % 2 == 0 else -1.0
    a = axis_bin // 2
    u_ax, v_ax = (1, 2) if a == 0 else ((0, 2) if a == 1 else (0, 1))
    uvs = []
    for l in f.loops():
        co = l.v.co
        u = float(co[u_ax]) * (1.0 if sign > 0 else -1.0)
        v = float(co[v_ax])
        uvs.append((u, v))
    return uvs


def _pack_islands(islands: List[List[Tuple[float, float]]],
                  margin: float = 0.01) -> List[List[Tuple[float, float]]]:
    """Normalize each island to its own bbox, then shelf-pack into [0,1]^2."""
    entries = []
    for idx, uvs in enumerate(islands):
        arr = np.asarray(uvs, dtype=np.float64)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        norm = (arr - lo) / span
        entries.append((idx, norm, float(span[0]), float(span[1])))
    # shelf pack: sort by height, place left-to-right, wrap rows
    entries.sort(key=lambda e: -e[3])
    placed: dict = {}
    x = y = row_h = 0.0
    budget = 1.0 - 2 * margin
    for idx, norm, w, h in entries:
        if x + w * budget * 0.5 > budget:
            x = 0.0
            y += row_h + margin
            row_h = 0.0
        placed[idx] = norm * budget * 0.5 + np.array([margin + x, margin + y])
        placed[idx] = np.clip(placed[idx], 0.0, 1.0)
        x += w * budget * 0.5 + margin
        row_h = max(row_h, h * budget * 0.5)
    return [placed[i] for i in range(len(islands))]


def smart_uv_project(mesh: Mesh, margin: float = 0.01) -> None:
    """Smart-UV the whole mesh (per-corner UVs on loops)."""
    faces = [f for f in mesh.faces if f is not None and f.loop is not None]
    clusters: dict = {}
    for f in faces:
        b = _axis_of_face(f)
        clusters.setdefault(b, []).append(f)
    islands: List[List[Tuple[float, float]]] = []
    island_faces: List[List[Face]] = []
    for b, flist in clusters.items():
        uvs = []
        for f in flist:
            uvs.append(_project_face(f, b))
        islands.append([uv for quad in uvs for uv in quad])
        island_faces.append(flist)
    packed = _pack_islands(islands, margin)
    for flist, uvs in zip(island_faces, packed):
        k = 0
        for f in flist:
            for l in f.loops():
                l.uv = np.asarray(uvs[k], dtype=np.float64)
                k += 1


def cube_project(mesh: Mesh, scale: float = 1.0) -> None:
    """Per-face dominant-axis projection without packing (coords as UVs)."""
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        uvs = _project_face(f, _axis_of_face(f))
        for l, uv in zip(f.loops(), uvs):
            l.uv = np.asarray(uv, dtype=np.float64) * scale * 0.5 + 0.5


def cylinder_project(mesh: Mesh, axis: int = 2) -> None:
    """Cylindrical UV: angle around ``axis`` -> U, height -> V."""
    others = [a for a in range(3) if a != axis]
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        for l in f.loops():
            co = l.v.co
            u = math.atan2(co[others[1]], co[others[0]]) / (2 * math.pi) + 0.5
            v = float(co[axis]) * 0.5 + 0.5
            l.uv = np.asarray([u, v], dtype=np.float64)


def sphere_project(mesh: Mesh) -> None:
    """Spherical UV (equirectangular): longitude -> U, latitude -> V."""
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        for l in f.loops():
            co = l.v.co
            r = float(np.linalg.norm(co)) or 1.0
            u = math.atan2(co[1], co[0]) / (2 * math.pi) + 0.5
            v = math.acos(float(np.clip(co[2] / r, -1.0, 1.0))) / math.pi
            l.uv = np.asarray([u, 1.0 - v], dtype=np.float64)
