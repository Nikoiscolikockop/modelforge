"""Vector / matrix helpers shared across PolyForge.

Conventions
-----------
* Coordinate system: right-handed, **Z-up**, meters (Blender-style).
  The glTF exporter converts to Y-up on export.
* Matrices are 4x4 homogeneous ``numpy.ndarray`` (float64), row-major,
  applied as ``M @ [x, y, z, 1]``.
* All helpers accept either single vectors ``(3,)`` or stacked arrays ``(N, 3)``.

No third-party dependencies beyond NumPy.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple, Union

import numpy as np

EPS = 1e-9

VecLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# scalar / small-vector utilities
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(edge1 - edge0, EPS), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def norm(v: np.ndarray) -> Union[float, np.ndarray]:
    return np.linalg.norm(v, axis=-1)


def normalize(v: np.ndarray) -> np.ndarray:
    """Return ``v / |v|`` with a zero-safe fallback (zero vectors stay zero)."""
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.where(n < EPS, 1.0, n)
    return v / n


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.cross(a, b)


def dot(a: np.ndarray, b: np.ndarray) -> Union[float, np.ndarray]:
    return np.einsum("...i,...i->...", a, b)


def lerp(a: np.ndarray, b: np.ndarray, t: Union[float, np.ndarray]) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return a + (b - a) * np.asarray(t)[..., None] if np.ndim(t) else a + (b - a) * t


def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    u = normalize(np.asarray(u, dtype=np.float64))
    v = normalize(np.asarray(v, dtype=np.float64))
    return float(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0)))


def orthonormal_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return an arbitrary right-handed tangent basis ``(t, b)`` for unit normal ``n``."""
    n = normalize(np.asarray(n, dtype=np.float64))
    a = np.array([1.0, 0.0, 0.0])
    if abs(n[0]) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    t = normalize(np.cross(a, n))
    b = np.cross(n, t)
    return t, b


# ---------------------------------------------------------------------------
# triangle / polygon geometry
# ---------------------------------------------------------------------------

def tri_normal(v0: VecLike, v1: VecLike, v2: VecLike) -> np.ndarray:
    """Unit normal of one triangle (zero for degenerate)."""
    return normalize(np.cross(np.asarray(v1) - np.asarray(v0), np.asarray(v2) - np.asarray(v0)))


def tri_normals_batch(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Unit normals of stacked triangles, shape ``(T, 3)`` (zero rows for degenerate tris)."""
    return normalize(np.cross(v1 - v0, v2 - v0))


def newell_normal(poly: np.ndarray) -> np.ndarray:
    """Area-weighted normal of a polygon (Newell's method). Works for ngons."""
    poly = np.asarray(poly, dtype=np.float64)
    n = np.zeros(3)
    m = len(poly)
    for i in range(m):
        cur = poly[i]
        nxt = poly[(i + 1) % m]
        n[0] += (cur[1] - nxt[1]) * (cur[2] + nxt[2])
        n[1] += (cur[2] - nxt[2]) * (cur[0] + nxt[0])
        n[2] += (cur[0] - nxt[0]) * (cur[1] + nxt[1])
    return normalize(n)


def polygon_area(poly: np.ndarray) -> float:
    """Area of a 3D polygon (Newell magnitude / 2)."""
    poly = np.asarray(poly, dtype=np.float64)
    n = np.zeros(3)
    m = len(poly)
    for i in range(m):
        cur = poly[i]
        nxt = poly[(i + 1) % m]
        n[0] += (cur[1] - nxt[1]) * (cur[2] + nxt[2])
        n[1] += (cur[2] - nxt[2]) * (cur[0] + nxt[0])
        n[2] += (cur[0] - nxt[0]) * (cur[1] + nxt[1])
    return 0.5 * float(np.linalg.norm(n))


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) == 0:
        raise ValueError("empty polygon")
    return poly.mean(axis=0)


def barycentric(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of point ``p`` in triangle ``(a, b, c)`` (projected to dominant axis)."""
    p = np.asarray(p, dtype=np.float64)
    a, b, c = (np.asarray(x, dtype=np.float64) for x in (a, b, c))
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = np.dot(ab, ab), np.dot(ab, ac), np.dot(ac, ac)
    d20, d21 = np.dot(ap, ab), np.dot(ap, ac)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < EPS:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return np.array([1.0 - v - w, v, w])


def closest_point_on_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point on triangle ``abc`` to ``p`` (Ericson, Real-Time Collision Detection)."""
    p = np.asarray(p, dtype=np.float64)
    a, b, c = (np.asarray(x, dtype=np.float64) for x in (a, b, c))
    ab = b - a
    ac = c - a
    ap = p - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab
    cp = p - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


def ray_triangle(orig: np.ndarray, direction: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
                 eps: float = 1e-9) -> float:
    """Moller-Trumbore. Returns hit distance ``t`` or ``-1.0``."""
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(direction, e2)
    det = np.dot(e1, pvec)
    if abs(det) < eps:
        return -1.0
    inv = 1.0 / det
    tvec = orig - v0
    u = np.dot(tvec, pvec) * inv
    if u < -eps or u > 1.0 + eps:
        return -1.0
    qvec = np.cross(tvec, e1)
    v = np.dot(direction, qvec) * inv
    if v < -eps or u + v > 1.0 + eps:
        return -1.0
    t = np.dot(e2, qvec) * inv
    return t if t > eps else -1.0


# ---------------------------------------------------------------------------
# matrices
# ---------------------------------------------------------------------------

def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def axis_angle_matrix(axis: VecLike, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix about ``axis`` (does not need to be unit length)."""
    k = normalize(np.asarray(axis, dtype=np.float64))
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    R = np.eye(3) * c + s * K + (1.0 - c) * np.outer(k, k)
    M = np.eye(4)
    M[:3, :3] = R
    return M


def scale_matrix(s: VecLike) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    M = np.eye(4)
    M[0, 0], M[1, 1], M[2, 2] = s
    return M


def translation_matrix(t: VecLike) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = np.asarray(t, dtype=np.float64)
    return M


def quaternion_to_mat4(q: Sequence[float]) -> np.ndarray:
    """Quaternion ``(w, x, y, z)`` -> rotation matrix."""
    w, x, y, z = (float(a) for a in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    M = np.eye(4)
    M[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    return M


def mat4_to_quaternion(M: np.ndarray) -> Tuple[float, float, float, float]:
    """Rotation matrix (upper-left 3x3 used) -> quaternion ``(w, x, y, z)``."""
    R = np.asarray(M, dtype=np.float64)[:3, :3]
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return (w, x, y, z)


def mat4_decompose(M: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]:
    """Decompose a TRS matrix (no shear) into ``(location, quaternion, scale)``."""
    M = np.asarray(M, dtype=np.float64)
    loc = M[:3, 3].copy()
    sx = np.linalg.norm(M[:3, 0])
    sy = np.linalg.norm(M[:3, 1])
    sz = np.linalg.norm(M[:3, 2])
    R = M[:3, :3] / np.array([max(sx, EPS), max(sy, EPS), max(sz, EPS)])
    # re-orthonormalize against tiny numerical drift
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:  # mirror
        R[:, 2] *= -1
        sz = -sz
    return loc, mat4_to_quaternion(R), np.array([sx, sy, sz])


def mat4_compose(loc: VecLike = (0, 0, 0), quat: Sequence[float] = (1, 0, 0, 0),
                 scale: VecLike = (1, 1, 1)) -> np.ndarray:
    M = quaternion_to_mat4(quat)
    M[:3, 3] = np.asarray(loc, dtype=np.float64)
    M[:3, :3] *= np.asarray(scale, dtype=np.float64)[:, None]
    return M


def mat4_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a) @ np.asarray(b)


def transform_points(M: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply 4x4 matrix to an ``(N, 3)`` point array (or a single 3-vector)."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    p = pts[None, :] if single else pts
    out = p @ np.asarray(M, dtype=np.float64)[:3, :3].T + M[:3, 3]
    return out[0] if single else out


def transform_directions(M: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Apply only the rotation/scale part of ``M`` to direction vectors."""
    d = np.asarray(dirs, dtype=np.float64)
    single = d.ndim == 1
    v = d[None, :] if single else d
    out = v @ np.asarray(M, dtype=np.float64)[:3, :3].T
    return out[0] if single else out


def look_at(eye: VecLike, target: VecLike, up: VecLike = (0, 0, 1)) -> np.ndarray:
    """World-space camera matrix (camera looks along its local -Z? -> we use +Z forward convention)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = normalize(target - eye)          # camera +Z points at target
    up = np.asarray(up, dtype=np.float64)
    right = normalize(np.cross(up, fwd))
    true_up = np.cross(fwd, right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = right, true_up, fwd
    M[:3, 3] = eye
    return M


def fit_view(bbox_min: np.ndarray, bbox_max: np.ndarray, direction: np.ndarray,
             extra_margin: float = 1.15, fov_deg: float = 38.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(eye, target)`` placing the camera to fit a bbox along
    ``direction`` with the given field of view (degrees)."""
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)
    center = (bbox_min + bbox_max) * 0.5
    radius = 0.5 * float(np.linalg.norm(bbox_max - bbox_min))
    d = normalize(np.asarray(direction, dtype=np.float64))
    half_fov = math.radians(max(fov_deg, 5.0)) / 2.0
    dist = (radius / math.tan(half_fov)) * extra_margin
    eye = center + d * max(dist, radius * 1.2 + 0.05)
    return eye, center


# ---------------------------------------------------------------------------
# misc numeric helpers
# ---------------------------------------------------------------------------

def resample_polyline(points: np.ndarray, count: int, closed: bool = False) -> np.ndarray:
    """Resample a polyline to ``count`` points by arc length."""
    pts = np.asarray(points, dtype=np.float64)
    seg = pts[1:] - pts[:-1]
    if closed:
        seg = np.vstack([seg, pts[:1] - pts[-1:]])
    seglen = np.linalg.norm(seg, axis=1)
    total = float(seglen.sum()) or 1.0
    cumulative = np.concatenate([[0.0], np.cumsum(seglen)])
    targets = np.linspace(0.0, total if not closed else total * (1 - 1.0 / count), count)
    out = np.empty((count, pts.shape[1]))
    j = 0
    for i, t in enumerate(targets):
        while j < len(seglen) - 1 and cumulative[j + 1] < t:
            j += 1
        seg_t = (t - cumulative[j]) / max(seglen[j], EPS)
        out[i] = pts[j] + seg[j] * clamp(seg_t, 0.0, 1.0)
    return out


def polyline_length(points: np.ndarray, closed: bool = False) -> float:
    pts = np.asarray(points, dtype=np.float64)
    seg = pts[1:] - pts[:-1]
    if closed:
        seg = np.vstack([seg, pts[:1] - pts[-1:]])
    return float(np.linalg.norm(seg, axis=1).sum())


def parallel_transport_frames(points: np.ndarray, closed: bool = False,
                              up: VecLike = (0, 0, 1)) -> Tuple[np.ndarray, np.ndarray]:
    """Compute parallel-transported ``(tangent, normal)`` frames along a polyline.

    Returns ``(tangents, normals)``, both ``(N, 3)``. The binormal is
    ``cross(tangent, normal)``. Twist-free for open curves; for closed curves
    the residual twist is distributed evenly around the loop.
    """
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    if n_pts < 2:
        raise ValueError("frames need >= 2 points")
    seg = pts[1:] - pts[:-1]
    if closed:
        seg = np.vstack([seg, pts[:1] - pts[-1:]])
    # per-POINT tangents aligned 1:1 with stations: station i uses its forward
    # segment; the last open station reuses the final segment direction
    tangents = np.empty((n_pts, 3))
    tangents[:-1] = seg[:n_pts - 1]
    tangents[-1] = seg[-1]
    tangents = normalize(tangents)
    # ensure no zero tangents
    tangents[np.linalg.norm(tangents, axis=1) < EPS] = np.array([0.0, 0.0, 1.0])

    normals = np.zeros_like(tangents)
    up = np.asarray(up, dtype=np.float64)
    first = up - tangents[0] * np.dot(up, tangents[0])
    if np.linalg.norm(first) < EPS:
        first = np.array([1.0, 0.0, 0.0]) - tangents[0] * np.dot(np.array([1.0, 0.0, 0.0]), tangents[0])
    normals[0] = normalize(first)
    for i in range(1, n_pts):
        v1, v2 = tangents[i - 1], tangents[i]
        axis = np.cross(v1, v2)
        s = np.linalg.norm(axis)
        if s < 1e-12:
            normals[i] = normals[i - 1]
            continue
        angle = math.acos(clamp(np.dot(v1, v2), -1.0, 1.0))
        rot = axis_angle_matrix(axis, angle)[:3, :3]
        normals[i] = rot @ normals[i - 1]

    if closed and n_pts > 2:
        # distribute residual twist so first/last frames match
        n0, n1 = normals[0], normals[-1]
        ang = angle_between(n0, n1)
        if np.dot(np.cross(n1, n0), tangents[-1]) < 0:
            ang = -ang
        for i in range(n_pts):
            t = i / n_pts
            rot = axis_angle_matrix(tangents[min(i, n_pts - 1)], -ang * t)[:3, :3]
            normals[i] = rot @ normals[i]
    return tangents, normalize(normals)


def signed_angle(v1: np.ndarray, v2: np.ndarray, ref: np.ndarray) -> float:
    """Signed angle from ``v1`` to ``v2`` around ``ref`` (radians, in [-pi, pi])."""
    v1, v2, ref = (normalize(np.asarray(x, dtype=np.float64)) for x in (v1, v2, ref))
    a = math.acos(clamp(np.dot(v1, v2), -1.0, 1.0))
    if np.dot(np.cross(v1, v2), ref) < 0:
        a = -a
    return a
