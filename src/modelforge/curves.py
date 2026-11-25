"""Parametric curves: polylines, Bezier splines with auto handles, NURBS.

All curves implement :class:`Curve`: ``evaluate(t)`` (vectorized over an
array of parameters in [0, 1]), ``sample(n)``, ``length()``, ``frames()``
(parallel-transported tangents/normals), and ``resample(n)``. Curves feed the
surface generators (lathe/loft/sweep) and the curve-array modifier.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from .mathutils import EPS, parallel_transport_frames, polyline_length, resample_polyline

__all__ = ["Curve", "PolyCurve", "BezierCurve", "NurbsCurve", "circle_points", "rectangle_points"]


def _atleast_pts(points: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)


class Curve:
    """Base class for parametric 3D curves."""

    def evaluate(self, t: Union[float, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def length(self, samples: int = 256) -> float:
        pts = self.sample(samples)
        return polyline_length(pts, closed=self.closed)

    def sample(self, count: int = 64) -> np.ndarray:
        t = np.linspace(0.0, 1.0, max(int(count), 2))
        return self.evaluate(t)

    @property
    def closed(self) -> bool:
        return False

    def frames(self, count: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """``(points, normals)`` parallel-transported along the curve."""
        pts = self.sample(count)
        _, normals = parallel_transport_frames(pts, closed=self.closed)
        return pts, normals

    def resample(self, count: int = 64) -> np.ndarray:
        pts = self.sample(max(count * 4, 64))
        return resample_polyline(pts, count, closed=self.closed)

    def start(self) -> np.ndarray:
        return self.evaluate(0.0)

    def end(self) -> np.ndarray:
        return self.evaluate(1.0)


class PolyCurve(Curve):
    """Piecewise-linear curve through the given points."""

    def __init__(self, points: Sequence[Sequence[float]], closed: bool = False) -> None:
        self.points = _atleast_pts(points)
        self._closed = bool(closed)

    @property
    def closed(self) -> bool:
        return self._closed

    def length(self, samples: int = 256) -> float:  # exact for polylines
        return polyline_length(self.points, closed=self._closed)

    def evaluate(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        pts = self.points if not self._closed else np.vstack([self.points, self.points[:1]])
        seg = pts[1:] - pts[:-1]
        seglen = np.linalg.norm(seg, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seglen)])
        total = cum[-1] or 1.0
        out = np.zeros((len(t), 3))
        tt = np.clip(t, 0.0, 1.0) * total
        for i, x in enumerate(tt):
            j = int(np.searchsorted(cum, x, side="right") - 1)
            j = min(j, len(seglen) - 1)
            f = (x - cum[j]) / max(seglen[j], EPS)
            out[i] = pts[j] + seg[j] * np.clip(f, 0.0, 1.0)
        return out


class BezierCurve(Curve):
    """Piecewise cubic Bezier spline.

    With ``handles=None`` smooth auto-handles are generated (Catmull-Rom
    style, like Blender's AUTO handles). Explicit handles are
    ``[((in_vec, out_vec), ...)]`` per control point.
    """

    def __init__(self, points: Sequence[Sequence[float]], handles: Optional[Sequence] = None) -> None:
        self.points = _atleast_pts(points)
        self.handles = handles
        n = len(self.points)
        if n < 2:
            raise ValueError("BezierCurve needs >= 2 points")
        # build cubic segments: (P0, P1, P2, P3)
        segs = []
        if handles is not None:
            for i in range(n - 1):
                _, out_i = handles[i]
                in_j, _ = handles[i + 1]
                segs.append((self.points[i], self.points[i] + np.asarray(out_i),
                             self.points[i + 1] + np.asarray(in_j), self.points[i + 1]))
        else:
            for i in range(n - 1):
                p0 = self.points[i]
                p3 = self.points[i + 1]
                prev = self.points[i - 1] if i > 0 else p0 - (p3 - p0)
                nxt = self.points[i + 2] if i + 2 < n else p3 + (p3 - p0)
                p1 = p0 + (p3 - prev) / 6.0
                p2 = p3 - (nxt - p0) / 6.0
                segs.append((p0, p1, p2, p3))
        self.segments = segs
        # cumulative segment lengths for arclength-ish parameterization
        lens = []
        for (a, b, c, d) in segs:
            lens.append(np.linalg.norm(b - a) + np.linalg.norm(c - b) + np.linalg.norm(d - c))
        lens = np.asarray(lens)
        s = lens.sum()
        self._weights = (lens / s) if s > EPS else np.full(len(segs), 1.0 / len(segs))

    def evaluate(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.zeros((len(t), 3))
        edges = np.concatenate([[0.0], np.cumsum(self._weights)])
        for i, x in enumerate(np.clip(t, 0.0, 1.0)):
            k = int(np.searchsorted(edges, x, side="right") - 1)
            k = min(k, len(self.segments) - 1)
            u = (x - edges[k]) / max(self._weights[k], EPS)
            a, b, c, d = self.segments[k]
            w0 = (1 - u) ** 3
            w1 = 3 * u * (1 - u) ** 2
            w2 = 3 * u * u * (1 - u)
            w3 = u ** 3
            out[i] = w0 * a + w1 * b + w2 * c + w3 * d
        return out


class NurbsCurve(Curve):
    """NURBS curve (clamped uniform knots by default, rational weights)."""

    def __init__(self, points: Sequence[Sequence[float]], degree: int = 3,
                 weights: Optional[Sequence[float]] = None,
                 knots: Optional[Sequence[float]] = None) -> None:
        self.points = _atleast_pts(points)
        self.degree = int(np.clip(degree, 1, len(self.points) - 1))
        self.weights = (np.ones(len(self.points)) if weights is None
                        else np.asarray(weights, dtype=np.float64))
        n_ctrl = len(self.points)
        n_knots = n_ctrl + self.degree + 1
        if knots is None:
            inner = n_ctrl - self.degree - 1
            knots = ([0.0] * (self.degree + 1) +
                     [(i + 1) / (inner + 1) for i in range(inner)] +
                     [1.0] * (self.degree + 1))
        self.knots = np.asarray(knots, dtype=np.float64)
        if len(self.knots) != n_knots:
            raise ValueError(f"need {n_knots} knots, got {len(self.knots)}")

    def _basis(self, t: float) -> Tuple[np.ndarray, int]:
        """Cox-de Boor basis and span for parameter t in [0, 1]."""
        p = self.degree
        knots = self.knots
        # find span (clamp into valid range)
        t = float(np.clip(t, 0.0, 1.0 - 1e-9))
        span = p
        while span < len(self.points) - 1 and knots[span + 1] <= t:
            span += 1
        N = np.zeros(p + 1)
        left = np.zeros(p + 1)
        right = np.zeros(p + 1)
        N[0] = 1.0
        for j in range(1, p + 1):
            left[j] = t - knots[span + 1 - j]
            right[j] = knots[span + j] - t
            saved = 0.0
            for r in range(j):
                temp = N[r] / max(right[r + 1] + left[j - r], EPS)
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved
        return N, span

    def evaluate(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.zeros((len(t), 3))
        for i, x in enumerate(t):
            N, span = self._basis(float(x))
            idx = np.arange(span - self.degree, span + 1)
            w = self.weights[idx]
            denom = float(np.sum(N * w)) or 1.0
            out[i] = (N[:, None] * w[:, None] * self.points[idx]).sum(axis=0) / denom
        return out


# ---------------------------------------------------------------------------
# 2D profile helpers (used by sweep / lathe)
# ---------------------------------------------------------------------------

def circle_points(radius: float = 1.0, segments: int = 32,
                  center: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    a = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    return np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)])


def rectangle_points(width: float = 1.0, height: float = 1.0) -> np.ndarray:
    w, h = width / 2.0, height / 2.0
    return np.array([(-w, -h), (w, -h), (w, h), (-w, h)], dtype=np.float64)
