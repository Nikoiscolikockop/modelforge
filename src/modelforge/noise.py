"""Procedural noise fields for displacement, sculpting and texture baking.

All functions are **vectorized**: they accept either a single point ``(3,)``
or a stacked array ``(N, 3)`` and return ``(N,)`` values.

Available fields: value noise, Perlin gradient noise, fractal Brownian
motion (fBm), Voronoi (F1 distance + cell id), checker, and a convenience
dispatcher :func:`noise_field`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# integer hashing (splitmix-style, fully vectorized, wrap-around uint64)
# ---------------------------------------------------------------------------

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xBF58476D1CE4E5B9)
_C3 = np.uint64(0x94D049BB133111EB)


def _mix_u64(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.uint64)
    h = h ^ (h >> np.uint64(30))
    h = h * _C2
    h = h ^ (h >> np.uint64(27))
    h = h * _C3
    h = h ^ (h >> np.uint64(31))
    return h


def _hash_cell(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Hash integer lattice coordinates to a uniform uint64 (wrap-around intended)."""
    with np.errstate(over="ignore"):
        return _hash_cell_inner(ix, iy, iz, seed)


def _hash_cell_inner(ix, iy, iz, seed) -> np.ndarray:
    ix = np.asarray(ix, dtype=np.int64).astype(np.uint64)
    iy = np.asarray(iy, dtype=np.int64).astype(np.uint64)
    iz = np.asarray(iz, dtype=np.int64).astype(np.uint64)
    s = np.uint64(seed & 0xFFFFFFFF) * _C1
    return _mix_u64(ix * np.uint64(0x8DA6B343) ^ iy * np.uint64(0xD8163841) ^ iz * np.uint64(0xCB1AB31F) ^ s)


def _rand01(h: np.ndarray) -> np.ndarray:
    """uint64 hash -> float in [0, 1)."""
    return (np.asarray(h, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


# ---------------------------------------------------------------------------
# value noise
# ---------------------------------------------------------------------------

def value_noise_3d(p: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [0, 1]."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    q = p * float(scale)
    base = np.floor(q)
    w = _fade(q - base)

    def corner_val(dx, dy, dz):
        h = _hash_cell(base[:, 0] + dx, base[:, 1] + dy, base[:, 2] + dz, seed)
        return _rand01(h)

    # corner order: dz varies fastest
    c000 = corner_val(0, 0, 0)
    c001 = corner_val(0, 0, 1)
    c010 = corner_val(0, 1, 0)
    c011 = corner_val(0, 1, 1)
    c100 = corner_val(1, 0, 0)
    c101 = corner_val(1, 0, 1)
    c110 = corner_val(1, 1, 0)
    c111 = corner_val(1, 1, 1)
    x00 = c000 + (c100 - c000) * w[:, 0]
    x10 = c010 + (c110 - c010) * w[:, 0]
    x01 = c001 + (c101 - c001) * w[:, 0]
    x11 = c011 + (c111 - c011) * w[:, 0]
    y0 = x00 + (x10 - x00) * w[:, 1]
    y1 = x01 + (x11 - x01) * w[:, 1]
    return y0 + (y1 - y0) * w[:, 2]


# ---------------------------------------------------------------------------
# perlin gradient noise
# ---------------------------------------------------------------------------

_GRADIENTS = np.array([
    [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
    [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
    [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
], dtype=np.float64)
_GRADIENTS /= np.linalg.norm(_GRADIENTS, axis=1, keepdims=True)


def perlin_noise_3d(p: np.ndarray, scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Classic Perlin gradient noise, roughly in [-1, 1]."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    q = p * float(scale)
    base = np.floor(q)
    f = _fade(q - base)
    total = np.zeros(len(q))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _hash_cell(base[:, 0] + dx, base[:, 1] + dy, base[:, 2] + dz, seed)
                g = _GRADIENTS[(h % np.uint64(12)).astype(np.int64)]
                corner = base + np.array([dx, dy, dz], dtype=np.float64)
                d = np.einsum("ij,ij->i", g, q - corner)
                wx = f[:, 0] if dx else 1.0 - f[:, 0]
                wy = f[:, 1] if dy else 1.0 - f[:, 1]
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                total += d * wx * wy * wz
    return total * 0.87


# ---------------------------------------------------------------------------
# fractal Brownian motion
# ---------------------------------------------------------------------------

def fbm_3d(p: np.ndarray, scale: float = 1.0, octaves: int = 4, lacunarity: float = 2.0,
           gain: float = 0.5, kind: str = "perlin", seed: int = 0) -> np.ndarray:
    """Fractal Brownian motion of value or perlin noise."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    total = np.zeros(len(p))
    amplitude = 1.0
    frequency = float(scale)
    norm = 0.0
    for o in range(int(octaves)):
        if kind == "perlin":
            total += amplitude * perlin_noise_3d(p, frequency, seed + o * 1013)
        else:
            total += amplitude * (value_noise_3d(p, frequency, seed + o * 1013) * 2.0 - 1.0)
        norm += amplitude
        amplitude *= gain
        frequency *= lacunarity
    return total / max(norm, 1e-9)


# ---------------------------------------------------------------------------
# voronoi
# ---------------------------------------------------------------------------

def voronoi_3d(p: np.ndarray, scale: float = 1.0, seed: int = 0,
               metric: str = "euclidean") -> Tuple[np.ndarray, np.ndarray]:
    """3D Voronoi: returns ``(F1 distance, cell id)`` arrays.

    Evaluates the 27 neighboring jittered-lattice cells per point.
    """
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    q = p * float(scale)
    base = np.floor(q)
    best = np.full(len(q), np.inf)
    best_id = np.zeros(len(q), dtype=np.uint64)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                cell = base + np.array([dx, dy, dz], dtype=np.float64)
                h = _hash_cell(cell[:, 0].astype(np.int64), cell[:, 1].astype(np.int64),
                               cell[:, 2].astype(np.int64), seed)
                feature = cell + _rand01(h)[:, None] * np.stack([
                    _rand01(_mix_u64(h ^ np.uint64(0xA5A5A5A5))),
                    _rand01(_mix_u64(h ^ np.uint64(0x5A5A5A5A))),
                    _rand01(_mix_u64(h ^ np.uint64(0xFF00FF00))),
                ], axis=1)
                d = feature - q
                if metric == "euclidean":
                    dist = np.einsum("ij,ij->i", d, d)
                elif metric == "manhattan":
                    dist = np.abs(d).sum(axis=1)
                elif metric == "chebyshev":
                    dist = np.abs(d).max(axis=1)
                else:
                    raise ValueError(f"unknown metric {metric!r}")
                closer = dist < best
                best = np.where(closer, dist, best)
                best_id = np.where(closer, h, best_id)
    return np.sqrt(best), best_id.astype(np.uint32)


def checker_3d(p: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Checkerboard field in {0, 1}."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    q = np.floor(p * float(scale))
    return (np.mod(q[:, 0] + q[:, 1] + q[:, 2], 2.0)).astype(np.float64)


# ---------------------------------------------------------------------------
# dispatcher (used by materials and displace modifier)
# ---------------------------------------------------------------------------

_NOISE_TYPES = ("perlin", "value", "fbm", "voronoi", "checker")


def noise_field(p: np.ndarray, kind: str = "perlin", scale: float = 1.0, seed: int = 0,
                octaves: int = 4, **kwargs) -> np.ndarray:
    """Evaluate a named noise field at points ``p``.

    Returns values in a per-kind range: perlin/fbm ~[-1, 1]; value/checker [0, 1];
    voronoi returns the F1 distance tuple ``(dist, cell_id)``.
    """
    if kind == "perlin":
        return perlin_noise_3d(p, scale, seed)
    if kind == "value":
        return value_noise_3d(p, scale, seed)
    if kind == "fbm":
        return fbm_3d(p, scale, octaves=octaves, seed=seed, **kwargs)
    if kind == "voronoi":
        return voronoi_3d(p, scale, seed)[0]
    if kind == "checker":
        return checker_3d(p, scale)
    raise ValueError(f"unknown noise kind {kind!r}; expected one of {_NOISE_TYPES}")
