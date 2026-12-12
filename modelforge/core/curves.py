"""Curves and surface tools: Bezier, NURBS, loft, lathe, sweep.

All functions are pure Python and return :class:`modelforge.core.mesh.Mesh`
objects (for the surface builders) or plain polylines (for the curve
evaluators).  ``lathe`` revolves a 2D ``[(radius, height)]`` profile around
the Y axis, matching the convention used across ModelForge.
"""

import math

from .mesh import Mesh

__all__ = ['BezierCurve', 'NURBSCurve', 'loft', 'lathe', 'sweep', 'tube']


class BezierCurve(object):
    """Cubic Bezier chain.

    *points* is a list of ``(x, y, z)`` control points.  When
    ``len(points) - 1`` is a multiple of 3 the points are treated as a
    chain of cubic segments sharing endpoints; otherwise the points are
    treated as *through-points* and converted to a Catmull-Rom-style
    cubic chain automatically (with duplicated endpoints for the caps).
    """

    def __init__(self, points):
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        if len(pts) < 2:
            raise ValueError('BezierCurve needs at least 2 points')
        if (len(pts) - 1) % 3 == 0:
            self.segments = [pts[i:i + 4]
                             for i in range(0, len(pts) - 1, 3)]
        else:
            self.segments = self._through_to_bezier(pts)
        self._n = len(self.segments)

    @staticmethod
    def _through_to_bezier(pts):
        """Convert through-points into cubic bezier segments."""
        if len(pts) == 2:
            p0, p3 = pts
            return [[p0,
                     (p0[0] * 2 / 3.0 + p3[0] / 3.0,
                      p0[1] * 2 / 3.0 + p3[1] / 3.0,
                      p0[2] * 2 / 3.0 + p3[2] / 3.0),
                     (p0[0] / 3.0 + p3[0] * 2 / 3.0,
                      p0[1] / 3.0 + p3[1] * 2 / 3.0,
                      p0[2] / 3.0 + p3[2] * 2 / 3.0),
                     p3]]
        ext = [pts[0]] + list(pts) + [pts[-1]]
        segments = []
        for i in range(len(ext) - 3):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            c1 = (p1[0] + (p2[0] - p0[0]) / 6.0,
                  p1[1] + (p2[1] - p0[1]) / 6.0,
                  p1[2] + (p2[2] - p0[2]) / 6.0)
            c2 = (p2[0] - (p3[0] - p1[0]) / 6.0,
                  p2[1] - (p3[1] - p1[1]) / 6.0,
                  p2[2] - (p3[2] - p1[2]) / 6.0)
            segments.append([p1, c1, c2, p2])
        return segments

    def evaluate(self, t):
        """Evaluate at global parameter *t* in ``[0, 1]`` (de Casteljau)."""
        t = min(1.0, max(0.0, float(t)))
        if self._n == 0:
            raise ValueError('curve has no segments')
        scaled = t * self._n
        index = min(self._n - 1, int(math.floor(scaled)))
        u = scaled - index
        seg = self.segments[index]
        p = list(seg)
        while len(p) > 1:
            nxt = []
            for i in range(len(p) - 1):
                nxt.append((
                    p[i][0] + (p[i + 1][0] - p[i][0]) * u,
                    p[i][1] + (p[i + 1][1] - p[i][1]) * u,
                    p[i][2] + (p[i + 1][2] - p[i][2]) * u,
                ))
            p = nxt
        return p[0]

    def to_polyline(self, n=32):
        """Sample *n* evenly spaced points along the whole curve."""
        n = max(2, int(n))
        return [self.evaluate(i / float(n - 1)) for i in range(n)]


class NURBSCurve(object):
    """Clamped, uniform NURBS curve (Cox-de Boor evaluation)."""

    def __init__(self, points, degree=3, weights=None):
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        n = len(pts)
        if n < 2:
            raise ValueError('NURBSCurve needs at least 2 points')
        degree = int(degree)
        if degree >= n:
            degree = n - 1
        if degree < 1:
            degree = 1
        self.points = pts
        self.degree = degree
        if weights is None:
            self.weights = [1.0] * n
        else:
            if len(weights) != n:
                raise ValueError('weights must match point count')
            self.weights = [max(1e-6, float(w)) for w in weights]
        self.knots = self._clamped_knots(n, degree)

    @staticmethod
    def _clamped_knots(n, degree):
        inner = n - degree - 1
        knots = [0.0] * (degree + 1)
        for i in range(1, inner + 1):
            knots.append(i / float(inner + 1))
        knots.extend([1.0] * (degree + 1))
        return knots

    def _basis(self, span, u):
        """Cox-de Boor basis values N[span-degree .. span] at *u*."""
        degree = self.degree
        N = [1.0] + [0.0] * degree
        left = [0.0] * (degree + 1)
        right = [0.0] * (degree + 1)
        for j in range(1, degree + 1):
            saved = 0.0
            for r in range(j):
                left[r] = u - self.knots[span + r]
                right[r] = self.knots[span + 1 + r] - u
                denominator = left[r] + right[r]
                if denominator == 0.0:
                    temp = 0.0
                else:
                    temp = N[r] / denominator
                N[r] = saved + right[r] * temp
                saved = left[r] * temp
            N[j] = saved
        return N

    def evaluate(self, t):
        """Evaluate at *t* in ``[0, 1]`` (rational de Boor)."""
        u = min(1.0, max(0.0, float(t)))
        degree = self.degree
        n = len(self.points)
        if u >= 1.0:
            return self.points[-1]
        if u <= 0.0:
            return self.points[0]
        # find knot span
        span = degree
        knots = self.knots
        while span < n - 1 and u >= knots[span + 1]:
            span += 1
        N = self._basis(span, u)
        x = y = z = w = 0.0
        for r in range(degree + 1):
            index = span - degree + r
            weight = self.weights[index]
            basis = N[r] * weight
            p = self.points[index]
            x += basis * p[0]
            y += basis * p[1]
            z += basis * p[2]
            w += basis
        if abs(w) < 1e-12:
            return self.points[-1]
        return (x / w, y / w, z / w)

    def to_polyline(self, n=64):
        """Sample *n* evenly spaced points along the curve."""
        n = max(2, int(n))
        return [self.evaluate(i / float(n - 1)) for i in range(n)]


def _connect_rings(rings, close=False):
    """Build quad faces (as triangles) between consecutive rings."""
    faces = []
    ring_count = len(rings) if close else len(rings) - 1
    for r in range(ring_count):
        a_ring = rings[r]
        b_ring = rings[(r + 1) % len(rings)]
        count = min(len(a_ring), len(b_ring))
        for i in range(count):
            j = (i + 1) % count
            a0, a1 = a_ring[i], a_ring[j]
            b0, b1 = b_ring[i], b_ring[j]
            faces.append([a0, a1, b1])
            faces.append([a0, b1, b0])
    return faces


def loft(profiles, close=False):
    """Loft surfaces through *profiles* (equal-length polylines).

    *profiles* is a list of polylines ``[(x, y, z), ...]`` sharing the same
    point count.  With ``close=True`` the last ring connects back to the
    first, forming a closed loop surface (a tube).
    """
    if len(profiles) < 2:
        raise ValueError('loft needs at least 2 profiles')
    count = len(profiles[0])
    for p in profiles:
        if len(p) != count:
            raise ValueError('all profiles must share the same point count')
    verts = []
    rings = []
    for profile in profiles:
        ring = []
        for p in profile:
            ring.append(len(verts))
            verts.append([float(p[0]), float(p[1]), float(p[2])])
        rings.append(ring)
    faces = _connect_rings(rings, close=close)
    return Mesh(verts, faces, name='loft')


def lathe(profile2d, seg=24):
    """Revolve a 2D ``[(u, v)]`` profile around the Y axis.

    *u* is the radius, *v* the height.  Profile ends with ``u`` close to
    zero are closed with a centre-point fan; otherwise the surface stays
    an open tube (matching the RX3 kit recipes).
    """
    seg = max(3, int(seg))
    profile = [(float(p[0]), float(p[1])) for p in profile2d]
    if len(profile) < 2:
        raise ValueError('lathe profile needs at least 2 points')
    verts = []
    rings = []
    for (u, v) in profile:
        ring = []
        if abs(u) < 1e-9:
            centre = len(verts)
            verts.append([0.0, v, 0.0])
            for s in range(seg):
                ring.append(centre)
        else:
            for s in range(seg):
                theta = 2.0 * math.pi * s / float(seg)
                ring.append(len(verts))
                verts.append([u * math.cos(theta), v, u * math.sin(theta)])
        rings.append(ring)
    faces = _connect_rings(rings, close=False)
    return Mesh(verts, faces, name='lathe')


def sweep(profile2d, path3d, seg=24):
    """Sweep a 2D profile along a 3D path (parallel-transport-ish frames).

    The profile ``(u, v)`` is carried perpendicular to the path tangent;
    *seg* controls how many samples the path polyline is resampled to.
    """
    seg = max(8, int(seg))
    profile = [(float(p[0]), float(p[1])) for p in profile2d]
    path = [(float(p[0]), float(p[1]), float(p[2])) for p in path3d]
    if len(path) < 2:
        raise ValueError('sweep path needs at least 2 points')
    if len(profile) < 2:
        raise ValueError('sweep profile needs at least 2 points')
    # resample path by arc length
    lengths = [0.0]
    for i in range(1, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]
        dz = path[i][2] - path[i - 1][2]
        lengths.append(lengths[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    total = lengths[-1]
    if total < 1e-12:
        sampled = [path[0]] * seg
    else:
        sampled = []
        for s in range(seg):
            target = total * s / float(seg - 1)
            i = 1
            while i < len(lengths) - 1 and lengths[i] < target:
                i += 1
            span = lengths[i] - lengths[i - 1]
            frac = 0.0 if span < 1e-12 else (target - lengths[i - 1]) / span
            p0, p1 = path[i - 1], path[i]
            sampled.append((
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ))
    rings = []
    verts = []
    for i, p in enumerate(sampled):
        if i < len(sampled) - 1:
            t = (sampled[i + 1][0] - p[0], sampled[i + 1][1] - p[1],
                 sampled[i + 1][2] - p[2])
        else:
            t = (p[0] - sampled[i - 1][0], p[1] - sampled[i - 1][1],
                 p[2] - sampled[i - 1][2])
        t_len = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
        if t_len < 1e-12:
            t = (0.0, 1.0, 0.0)
        else:
            t = (t[0] / t_len, t[1] / t_len, t[2] / t_len)
        ref = (0.0, 1.0, 0.0)
        if abs(t[0] * ref[0] + t[1] * ref[1] + t[2] * ref[2]) > 0.9:
            ref = (1.0, 0.0, 0.0)
        # right = t x ref
        rx = t[1] * ref[2] - t[2] * ref[1]
        ry = t[2] * ref[0] - t[0] * ref[2]
        rz = t[0] * ref[1] - t[1] * ref[0]
        r_len = math.sqrt(rx * rx + ry * ry + rz * rz)
        if r_len < 1e-12:
            right = (1.0, 0.0, 0.0)
        else:
            right = (rx / r_len, ry / r_len, rz / r_len)
        nrm = (t[1] * right[2] - t[2] * right[1],
               t[2] * right[0] - t[0] * right[2],
               t[0] * right[1] - t[1] * right[0])
        ring = []
        for (u, v) in profile:
            ring.append(len(verts))
            verts.append([
                p[0] + u * right[0] + v * nrm[0],
                p[1] + u * right[1] + v * nrm[1],
                p[2] + u * right[2] + v * nrm[2],
            ])
        rings.append(ring)
    faces = _connect_rings(rings, close=False)
    return Mesh(verts, faces, name='sweep')


def tube(path3d, r=0.2, r_end=None, seg=24, sides=12, caps=True):
    """Tapered circular tube swept along a 3D path (twist-free).

    The workhorse behind organic Tentacle-style models: tentacles, tails,
    branches, limbs, necks and horns are all a path plus two radii.
    ``r`` is the radius at the path start, ``r_end`` the radius at the
    end (defaults to ``r`` for a uniform pipe).  Frames are propagated
    with parallel transport so the tube never twists on curved paths.
    ``seg`` resamples the path (rings), ``sides`` is the ring resolution,
    ``caps=False`` leaves both ends open (e.g. to join tubes).
    """
    seg = max(2, int(seg))
    sides = max(3, int(sides))
    path = [(float(p[0]), float(p[1]), float(p[2])) for p in path3d]
    if len(path) < 2:
        raise ValueError('tube path needs at least 2 points')
    r0 = float(r)
    r1 = r0 if r_end is None else float(r_end)
    # arc-length resample
    lengths = [0.0]
    for i in range(1, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]
        dz = path[i][2] - path[i - 1][2]
        lengths.append(lengths[-1] + math.sqrt(dx * dx + dy * dy + dz * dz))
    total = lengths[-1]
    if total < 1e-12:
        sampled = [path[0]] * seg
    else:
        sampled = []
        for s in range(seg):
            target = total * s / float(seg - 1)
            i = 1
            while i < len(lengths) - 1 and lengths[i] < target:
                i += 1
            span = lengths[i] - lengths[i - 1]
            frac = 0.0 if span < 1e-12 else (target - lengths[i - 1]) / span
            p0, p1 = path[i - 1], path[i]
            sampled.append((
                p0[0] + (p1[0] - p0[0]) * frac,
                p0[1] + (p1[1] - p0[1]) * frac,
                p0[2] + (p1[2] - p0[2]) * frac,
            ))
    # parallel-transport frames: carry `right` from ring to ring
    verts = []
    rings = []
    right = None
    for i, p in enumerate(sampled):
        if i < len(sampled) - 1:
            t = (sampled[i + 1][0] - p[0], sampled[i + 1][1] - p[1],
                 sampled[i + 1][2] - p[2])
        else:
            t = (p[0] - sampled[i - 1][0], p[1] - sampled[i - 1][1],
                 p[2] - sampled[i - 1][2])
        t_len = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
        if t_len < 1e-12:
            t = (0.0, 1.0, 0.0)
        else:
            t = (t[0] / t_len, t[1] / t_len, t[2] / t_len)
        if right is None:
            ref = (0.0, 1.0, 0.0)
            if abs(t[0] * ref[0] + t[1] * ref[1] + t[2] * ref[2]) > 0.9:
                ref = (1.0, 0.0, 0.0)
            rx = t[1] * ref[2] - t[2] * ref[1]
            ry = t[2] * ref[0] - t[0] * ref[2]
            rz = t[0] * ref[1] - t[1] * ref[0]
            r_len = math.sqrt(rx * rx + ry * ry + rz * rz)
            right = (rx / r_len, ry / r_len, rz / r_len)
        else:
            # project the carried right vector onto the new ring plane
            dot = right[0] * t[0] + right[1] * t[1] + right[2] * t[2]
            right = (right[0] - t[0] * dot, right[1] - t[1] * dot,
                     right[2] - t[2] * dot)
            r_len = math.sqrt(right[0] ** 2 + right[1] ** 2 + right[2] ** 2)
            if r_len < 1e-9:
                right = (1.0, 0.0, 0.0)
            else:
                right = (right[0] / r_len, right[1] / r_len,
                         right[2] / r_len)
        nrm = (t[1] * right[2] - t[2] * right[1],
               t[2] * right[0] - t[0] * right[2],
               t[0] * right[1] - t[1] * right[0])
        radius = r0 + (r1 - r0) * (i / float(seg - 1)) if seg > 1 else r0
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / float(sides)
            ring.append(len(verts))
            verts.append([
                p[0] + (right[0] * math.cos(ang) + nrm[0] * math.sin(ang))
                * radius,
                p[1] + (right[1] * math.cos(ang) + nrm[1] * math.sin(ang))
                * radius,
                p[2] + (right[2] * math.cos(ang) + nrm[2] * math.sin(ang))
                * radius,
            ])
        rings.append(ring)
    faces = _connect_rings(rings, close=False)
    if caps and r0 > 1e-9:  # start cap (faces -tangent)
        center = len(verts)
        verts.append(list(sampled[0]))
        for s2 in range(sides):
            faces.append([center, rings[0][(s2 + 1) % sides],
                          rings[0][s2]])
    if caps and r1 > 1e-9:  # end cap
        center = len(verts)
        verts.append(list(sampled[-1]))
        last = rings[-1]
        for s2 in range(sides):
            faces.append([center, last[s2], last[(s2 + 1) % sides]])
    return Mesh(verts, faces, name='tube')
