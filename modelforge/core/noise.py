"""Deterministic procedural noise (pure Python, standard library only).

Classic Gustavson-style simplex noise in 2D and 3D plus fractal Brownian
motion.  The permutation table is seeded from a fixed constant, so every
call is deterministic across runs and platforms — important for AI agents
that must reproduce their own outputs.
"""

import math
import random

__all__ = ['simplex2', 'simplex3', 'fbm2', 'fbm3']

_G3 = [
    (1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
    (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
    (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
]

_F2 = 0.5 * (math.sqrt(3.0) - 1.0)
_G2 = (3.0 - math.sqrt(3.0)) / 6.0
_F3 = 1.0 / 3.0
_G3_FACTOR = 1.0 / 6.0

_perm = list(range(256))
random.Random(1337).shuffle(_perm)
PERM = _perm + _perm  # doubled to avoid wrapping


def _grad2(hash_value, x, y):
    # 8 gradient directions for 2D
    grads = (
        (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
        (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
    )
    gx, gy = grads[hash_value & 7]
    return gx * x + gy * y


def simplex2(xin, yin):
    """2D simplex noise; returns a value roughly in ``[-1, 1]``."""
    skew = (xin + yin) * _F2
    i = math.floor(xin + skew)
    j = math.floor(yin + skew)
    unskew = (i + j) * _G2
    x0 = xin - (i - unskew)
    y0 = yin - (j - unskew)
    i = int(i) & 255
    j = int(j) & 255
    if x0 > y0:
        i1, j1 = 1, 0
    else:
        i1, j1 = 0, 1
    x1 = x0 - i1 + _G2
    y1 = y0 - j1 + _G2
    x2 = x0 - 1.0 + 2.0 * _G2
    y2 = y0 - 1.0 + 2.0 * _G2
    ii = i & 255
    jj = j & 255
    n = 0.0

    t0 = 0.5 - x0 * x0 - y0 * y0
    if t0 > 0.0:
        g = PERM[ii + PERM[jj]] & 7
        t0 *= t0
        n += t0 * t0 * _grad2(g, x0, y0)
    t1 = 0.5 - x1 * x1 - y1 * y1
    if t1 > 0.0:
        g = PERM[ii + i1 + PERM[jj + j1]] & 7
        t1 *= t1
        n += t1 * t1 * _grad2(g, x1, y1)
    t2 = 0.5 - x2 * x2 - y2 * y2
    if t2 > 0.0:
        g = PERM[ii + 1 + PERM[jj + 1]] & 7
        t2 *= t2
        n += t2 * t2 * _grad2(g, x2, y2)
    return 70.0 * n


def simplex3(xin, yin, zin):
    """3D simplex noise; returns a value roughly in ``[-1, 1]``."""
    skew = (xin + yin + zin) * _F3
    i = math.floor(xin + skew)
    j = math.floor(yin + skew)
    k = math.floor(zin + skew)
    unskew = (i + j + k) * _G3_FACTOR
    x0 = xin - (i - unskew)
    y0 = yin - (j - unskew)
    z0 = zin - (k - unskew)
    i = int(i)
    j = int(j)
    k = int(k)
    if x0 >= y0:
        if y0 >= z0:
            i1, j1, k1 = 1, 0, 0
            i2, j2, k2 = 1, 1, 0
        elif x0 >= z0:
            i1, j1, k1 = 1, 0, 0
            i2, j2, k2 = 1, 0, 1
        else:
            i1, j1, k1 = 0, 0, 1
            i2, j2, k2 = 1, 0, 1
    else:
        if y0 < z0:
            i1, j1, k1 = 0, 0, 1
            i2, j2, k2 = 0, 1, 1
        elif x0 < z0:
            i1, j1, k1 = 0, 1, 0
            i2, j2, k2 = 0, 1, 1
        else:
            i1, j1, k1 = 0, 1, 0
            i2, j2, k2 = 1, 1, 0
    x1 = x0 - i1 + _G3_FACTOR
    y1 = y0 - j1 + _G3_FACTOR
    z1 = z0 - k1 + _G3_FACTOR
    x2 = x0 - i2 + 2.0 * _G3_FACTOR
    y2 = y0 - j2 + 2.0 * _G3_FACTOR
    z2 = z0 - k2 + 2.0 * _G3_FACTOR
    x3 = x0 - 1.0 + 3.0 * _G3_FACTOR
    y3 = y0 - 1.0 + 3.0 * _G3_FACTOR
    z3 = z0 - 1.0 + 3.0 * _G3_FACTOR
    ii = i & 255
    jj = j & 255
    kk = k & 255
    n = 0.0

    t0 = 0.6 - x0 * x0 - y0 * y0 - z0 * z0
    if t0 > 0.0:
        g = _G3[PERM[ii + PERM[jj + PERM[kk]]] % 12]
        t0 *= t0
        n += t0 * t0 * (g[0] * x0 + g[1] * y0 + g[2] * z0)
    t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1
    if t1 > 0.0:
        g = _G3[PERM[ii + i1 + PERM[jj + j1 + PERM[kk + k1]]] % 12]
        t1 *= t1
        n += t1 * t1 * (g[0] * x1 + g[1] * y1 + g[2] * z1)
    t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2
    if t2 > 0.0:
        g = _G3[PERM[ii + i2 + PERM[jj + j2 + PERM[kk + k2]]] % 12]
        t2 *= t2
        n += t2 * t2 * (g[0] * x2 + g[1] * y2 + g[2] * z2)
    t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3
    if t3 > 0.0:
        g = _G3[PERM[ii + 1 + PERM[jj + 1 + PERM[kk + 1]]] % 12]
        t3 *= t3
        n += t3 * t3 * (g[0] * x3 + g[1] * y3 + g[2] * z3)
    return 32.0 * n


def fbm2(x, y, octaves=4, lac=2.0, gain=0.5):
    """Fractal Brownian motion over :func:`simplex2`."""
    total = 0.0
    amplitude = 1.0
    frequency = 1.0
    norm = 0.0
    for _ in range(max(1, int(octaves))):
        total += simplex2(x * frequency, y * frequency) * amplitude
        norm += amplitude
        amplitude *= gain
        frequency *= lac
    return total / norm if norm > 0.0 else 0.0


def fbm3(x, y, z, octaves=4, lac=2.0, gain=0.5):
    """Fractal Brownian motion over :func:`simplex3`."""
    total = 0.0
    amplitude = 1.0
    frequency = 1.0
    norm = 0.0
    for _ in range(max(1, int(octaves))):
        total += simplex3(x * frequency, y * frequency,
                          z * frequency) * amplitude
        norm += amplitude
        amplitude *= gain
        frequency *= lac
    return total / norm if norm > 0.0 else 0.0
