"""Surface generators: lathe/revolve, lofting, sweeping, polygon extrusion.

Every generator builds real half-edge topology through
:func:`modelforge.halfedge.Mesh.from_arrays`-style construction, with correct
outward winding (verified by positive signed volume in the test suite).
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .curves import Curve, circle_points
from .halfedge import Mesh
from .mathutils import EPS, normalize, parallel_transport_frames, resample_polyline

__all__ = ["lathe", "loft", "sweep", "pipe", "extrude_polygon"]


def _ring_mesh(name: str, rings: List[np.ndarray], quads_closure: bool,
               cap_start: bool, cap_end: bool, ring_closed: bool = True) -> Mesh:
    """Build a mesh from stacked vertex rings (the shared tube builder).

    ``rings``: list of (n, 3) arrays, equal lengths, ordered along the tube.
    Winding convention: rings CCW seen from the tube's forward direction,
    quads ``[i, j], [i, j+1], [i+1, j+1], [i+1, j]`` (cylinder-style, outward).
    """
    m = Mesh(name)
    ring_ids: List[List[int]] = []
    pole_ids: List[Optional[int]] = []
    for ring in rings:
        pts = np.asarray(ring, dtype=np.float64)
        ids = []
        pole = None
        if ring_closed and np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
            pts = pts[:-1]  # drop duplicated closing point
        for p in pts:
            ids.append(m.new_vert(p).index)
        ring_ids.append(ids)
        pole_ids.append(pole)

    n_rings = len(rings)
    for i in range(n_rings - 1):
        lo, hi = ring_ids[i], ring_ids[i + 1]
        n = len(lo)
        if n != len(hi):
            raise ValueError("rings must have equal vertex counts")
        for j in range(n):
            jn = (j + 1) % n
            m.new_face([m.verts[lo[j]], m.verts[lo[jn]], m.verts[hi[jn]], m.verts[hi[j]]])
    if quads_closure and n_rings > 2:
        lo, hi = ring_ids[-1], ring_ids[0]
        n = len(lo)
        for j in range(n):
            jn = (j + 1) % n
            m.new_face([m.verts[lo[j]], m.verts[lo[jn]], m.verts[hi[jn]], m.verts[hi[j]]])
    if cap_start:
        ring = ring_ids[0]
        m.new_face([m.verts[ring[j]] for j in reversed(range(len(ring)))])  # outward -tube
    if cap_end:
        ring = ring_ids[-1]
        m.new_face([m.verts[ring[j]] for j in range(len(ring))])            # outward +tube
    return m


# ---------------------------------------------------------------------------
# lathe / revolve
# ---------------------------------------------------------------------------

def lathe(profile: Sequence[Tuple[float, float]], segments: int = 32,
          cap_bottom: bool = True, cap_top: bool = True,
          name: str = "Lathe") -> Mesh:
    """Revolve a 2D profile ``(radius, height)`` around the Z axis.

    The profile is ordered bottom -> top. Points with ``radius <= 0`` create
    poles (triangle fans). Open profile ends are capped with ngon fans unless
    ``cap_bottom`` / ``cap_top`` are disabled.
    """
    n = max(int(segments), 3)
    prof = [(float(r), float(z)) for (r, z) in profile]
    m = Mesh(name)
    angles = [2 * math.pi * j / n for j in range(n)]
    row_ids: List[List[int]] = []   # None entry = pole row
    pole_ids: List[Optional[int]] = []
    for (r, z) in prof:
        if abs(r) < 1e-7:
            row_ids.append(None)
            pole_ids.append(m.new_vert((0.0, 0.0, z)).index)
        else:
            ids = [m.new_vert((r * math.cos(a), r * math.sin(a), z)).index for a in angles]
            row_ids.append(ids)
            pole_ids.append(None)

    def connect(i_lo: int, i_hi: int) -> None:
        lo, hi = row_ids[i_lo], row_ids[i_hi]
        p_lo, p_hi = pole_ids[i_lo], pole_ids[i_hi]
        if lo is not None and hi is not None:
            nn = len(lo)
            for j in range(nn):
                jn = (j + 1) % nn
                m.new_face([m.verts[lo[j]], m.verts[lo[jn]], m.verts[hi[jn]], m.verts[hi[j]]])
        elif lo is not None and p_hi is not None:
            nn = len(lo)
            for j in range(nn):
                jn = (j + 1) % nn
                m.new_face([m.verts[lo[j]], m.verts[lo[jn]], m.verts[p_hi]])
        elif lo is None and hi is not None and p_lo is not None:
            nn = len(hi)
            for j in range(nn):
                jn = (j + 1) % nn
                m.new_face([m.verts[p_lo], m.verts[hi[jn]], m.verts[hi[j]]])

    for i in range(len(prof) - 1):
        connect(i, i + 1)

    def cap(row_i: int, bottom: bool) -> None:
        ring = row_ids[row_i]
        if ring is None:
            return
        # plain ring ngon (no center fan): every ring edge stays shared with
        # the side quads, so the cap seals the tube exactly
        if bottom:
            m.new_face([m.verts[ring[j]] for j in reversed(range(len(ring)))])
        else:
            m.new_face([m.verts[ring[j]] for j in range(len(ring))])

    if cap_bottom and row_ids[0] is not None:
        cap(0, True)
    if cap_top and row_ids[-1] is not None:
        cap(len(prof) - 1, False)
    return m


# ---------------------------------------------------------------------------
# lofting
# ---------------------------------------------------------------------------

def loft(sections: Sequence[np.ndarray], cap_start: bool = False, cap_end: bool = False,
         closed_path: bool = False, name: str = "Loft") -> Mesh:
    """Loft (skin) a surface through cross-section rings.

    ``sections``: sequence of ``(n_i, 3)`` rings. Rings with differing vertex
    counts are resampled by arc length to a common count. Ring winding is
    auto-aligned. ``closed_path`` loops the last section back to the first.
    """
    if len(sections) < 2:
        raise ValueError("loft needs >= 2 sections")
    rings = [np.asarray(s, dtype=np.float64) for s in sections]
    # strip duplicated closing point for resampling
    cleaned = []
    for r in rings:
        if np.linalg.norm(r[0] - r[-1]) < 1e-9 and len(r) > 3:
            r = r[:-1]
        cleaned.append(r)
    target = max(len(r) for r in cleaned)
    rings = [resample_polyline(r, target, closed=True) for r in cleaned]
    # align winding: each ring's 2D signed area (about its centroid) must match ring 0
    ref = _ring_normal_sign(rings[0])
    aligned = [rings[0]]
    for r in rings[1:]:
        if _ring_normal_sign(r) != ref:
            aligned.append(r[::-1].copy())
        else:
            aligned.append(r)
    return _ring_mesh(name, aligned, quads_closure=closed_path,
                      cap_start=cap_start, cap_end=cap_end)


def _ring_normal_sign(ring: np.ndarray) -> float:
    """Signed area of a ring projected onto its best-fit plane (XY of basis)."""
    c = ring.mean(axis=0)
    u, s, vt = np.linalg.svd(ring - c, full_matrices=False)
    n = vt[2]
    a = np.array([1.0, 0.0, 0.0])
    if abs(n[0]) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    t = normalize(np.cross(a, n))
    b = np.cross(n, t)
    pts = np.column_stack([(ring - c) @ t, (ring - c) @ b])
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) + x[-1] * y[0] - x[0] * y[-1])
    return 1.0 if area2 >= 0 else -1.0


# ---------------------------------------------------------------------------
# sweeping
# ---------------------------------------------------------------------------

def sweep(profile: Sequence[Tuple[float, float]], path: Union[Sequence[Sequence[float]], np.ndarray, Curve],
          twist: Union[float, Callable[[float], float]] = 0.0,
          taper: Union[float, Callable[[float], float]] = 1.0,
          closed_path: bool = False, cap_start: Optional[bool] = None,
          cap_end: Optional[bool] = None, up: Tuple[float, float, float] = (0, 0, 1),
          name: str = "Sweep") -> Mesh:
    """Sweep a 2D profile ``(u, v)`` along a 3D path with twist and taper.

    ``path``: point list or :class:`modelforge.curves.Curve`.
    ``twist``: total radians (linear) or callable ``t -> radians``.
    ``taper``: end scale (linear from 1) or callable ``t -> scale``.
    Frames are parallel-transported (twist-free baseline).
    """
    if isinstance(path, Curve):
        stations = path.resample(64)
        closed = path.closed
    else:
        stations = np.asarray(path, dtype=np.float64).reshape(-1, 3)
        closed = closed_path or (np.linalg.norm(stations[0] - stations[-1]) < 1e-9 and len(stations) > 2)
    prof = np.asarray(profile, dtype=np.float64)
    if np.linalg.norm(prof[0] - prof[-1]) < 1e-9 and len(prof) > 3:
        prof = prof[:-1]
    n_prof = len(prof)
    n_st = len(stations)
    tangents, normals = parallel_transport_frames(stations, closed=closed, up=np.asarray(up))
    rings = []
    for i in range(n_st):
        t = i / max(n_st - 1, 1)
        th = float(twist(t)) if callable(twist) else float(twist) * t
        sc = float(taper(t)) if callable(taper) else 1.0 + (float(taper) - 1.0) * t
        N, B = normals[i], np.cross(tangents[i], normals[i])
        ca, sa = math.cos(th), math.sin(th)
        ring = np.empty((n_prof, 3))
        for j in range(n_prof):
            u, v = prof[j]
            u2 = u * ca - v * sa
            v2 = u * sa + v * ca
            ring[j] = stations[i] + sc * (u2 * N + v2 * B)
        rings.append(ring)
    if cap_start is None:
        cap_start = not closed
    if cap_end is None:
        cap_end = not closed
    mesh = _ring_mesh(name, rings, quads_closure=closed,
                      cap_start=cap_start, cap_end=cap_end)
    return mesh


def pipe(path: Union[Sequence[Sequence[float]], np.ndarray, Curve], radius: float = 0.2,
         segments: int = 16, twist: float = 0.0, taper: float = 1.0,
         closed_path: bool = False, caps: Optional[bool] = None,
         name: str = "Pipe") -> Mesh:
    """Circular tube of constant (or tapered) radius along a path."""
    profile = circle_points(radius, segments)
    return sweep(profile, path, twist=twist, taper=taper, closed_path=closed_path,
                 cap_start=caps, cap_end=caps, name=name)


# ---------------------------------------------------------------------------
# polygon extrusion
# ---------------------------------------------------------------------------

def extrude_polygon(points2d: Sequence[Tuple[float, float]], depth: float = 0.2,
                    bevel: float = 0.0, name: str = "ExtrudedPolygon") -> Mesh:
    """Solid extrusion of a CCW 2D polygon (ngon caps + quad sides)."""
    pts = np.asarray(points2d, dtype=np.float64)
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-9:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        raise ValueError("polygon needs >= 3 points")
    m = Mesh(name)
    bottom = [m.new_vert((p[0], p[1], -depth / 2)).index for p in pts]
    top = [m.new_vert((p[0], p[1], depth / 2)).index for p in pts]
    m.new_face([m.verts[i] for i in reversed(bottom)])          # cap -Z
    m.new_face([m.verts[i] for i in top])                       # cap +Z
    for j in range(n):
        jn = (j + 1) % n
        m.new_face([m.verts[bottom[j]], m.verts[bottom[jn]],
                    m.verts[top[jn]], m.verts[top[j]]])
    return m
