"""Organic kit: rocks, foliage (branches/leaves/trees), tentacles and other
natural forms built from lathes, sweeps, noise displacement and voxel fusion."""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..halfedge import Mesh
from .. import surfaces as _surf
from .. import primitives as _prim
from .. import booleans as _bool
from ..modifiers import displace as _displace, catmull_clark

__all__ = ["rock", "branch", "leaf", "tree", "tentacle", "coral", "pebble_pile"]


def rock(radius: float = 0.3, seed: int = 3, detail: int = 3) -> Mesh:
    """Noise-displaced icosphere rock."""
    m = _prim.ico_sphere(detail, radius)
    _displace(m, strength=radius * 0.28, scale=2.6, kind="perlin", seed=seed)
    return m


def pebble_pile(count: int = 7, seed: int = 5, area_r: float = 0.4) -> Mesh:
    rng = random.Random(seed)
    out = Mesh("Pebbles")
    for _ in range(count):
        r = rng.uniform(0.06, 0.14)
        p = rock(r, seed=rng.randrange(9999), detail=2)
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0, area_r)
        p.transform(_translation((d * math.cos(a), d * math.sin(a), r * 0.55)))
        out.merge_from(p)
    return out


def branch(length: float = 1.0, base_r: float = 0.05, tip_r: float = 0.012,
           curve: float = 0.3, wobble: float = 0.08, seed: int = 1) -> Mesh:
    """Tapered, slightly noisy branch along a bent path."""
    rng = random.Random(seed)
    n = 8
    path = []
    for i in range(n + 1):
        t = i / n
        path.append((wobble * math.sin(t * 5 + seed) * t + curve * t * t,
                     wobble * math.cos(t * 4 + seed) * t,
                     length * t))
    return _surf.pipe(path, radius=base_r, segments=10, taper=tip_r / base_r,
                      name="Branch")


def leaf(length: float = 0.18, width: float = 0.07) -> Mesh:
    """Simple two-sided leaf (flattened, pointed loft)."""
    sections = []
    w_min = width * 0.08
    for i in range(6):
        t = i / 5
        w = max(width * math.sin(math.pi * min(t * 1.15, 1.0)) * (1 - 0.35 * t), w_min)
        z_off = 0.012 * math.sin(math.pi * t)
        ring = np.array([[-w, 0.0, 0.0], [length * t, 0.0, z_off + w_min * 0.4],
                         [length * t, 0.0, 0.0], [length * t, w, 0.0]])
        sections.append(ring)
    return _surf.loft(sections, cap_start=True, cap_end=True, name="Leaf")


def tree(height: float = 1.4, seed: int = 7, levels: int = 3) -> Mesh:
    """Procedural tree: trunk + recursive branches + leaf clusters."""
    rng = random.Random(seed)
    out = Mesh("Tree")
    trunk = branch(height * 0.55, 0.06, 0.03, curve=0.05, seed=seed)
    out.merge_from(trunk)

    def add_branches(base_z: float, base_r: float, level: int, x0: float, y0: float):
        if level <= 0:
            return
        for k in range(3 if level == levels else 2):
            a = rng.uniform(0, 2 * math.pi)
            tilt = rng.uniform(0.5, 1.0)
            ln = height * 0.3 * (0.7 ** (levels - level)) * rng.uniform(0.8, 1.2)
            z0 = base_z + height * 0.1 * (levels - level)
            path = [(x0, y0, z0)]
            tip_x = x0 + math.cos(a) * ln * tilt
            tip_y = y0 + math.sin(a) * ln * tilt
            tip_z = z0 + ln * 0.8
            mid_x = (x0 + tip_x) / 2 + rng.uniform(-0.05, 0.05)
            mid_y = (y0 + tip_y) / 2 + rng.uniform(-0.05, 0.05)
            path.append((mid_x, mid_y, (z0 + tip_z) / 2))
            path.append((tip_x, tip_y, tip_z))
            br = _surf.pipe(path, radius=base_r, segments=8,
                            taper=0.35, caps=True)
            out.merge_from(br)
            if level > 1:
                add_branches(tip_z, base_r * 0.5, level - 1, tip_x, tip_y)
            else:
                for _ in range(3):
                    lf = leaf(rng.uniform(0.12, 0.2))
                    lf.transform(_translation((tip_x + rng.uniform(-0.06, 0.06),
                                               tip_y + rng.uniform(-0.06, 0.06),
                                               tip_z + rng.uniform(-0.04, 0.04))))
                    out.merge_from(lf)

    add_branches(height * 0.5, 0.025, levels, 0.0, 0.0)
    return out


def tentacle(length: float = 0.8, base_r: float = 0.08, curl: float = 2.0,
             seed: int = 2) -> Mesh:
    """Curling tentacle with suction bumps (unioned spheres along the path)."""
    rng = random.Random(seed)
    path = []
    n = 20
    for i in range(n + 1):
        t = i / n
        a = curl * t
        r = (1 - t) * length * 0.45
        path.append((r * math.sin(a) * 1.0, r * math.cos(a) * 0.6, length * t * 0.8))
    body = _surf.pipe(path, radius=base_r, segments=12, taper=0.1, caps=True)
    for i in range(6):
        t = 0.15 + 0.7 * i / 6
        idx = int(t * n)
        p = path[idx]
        s = _prim.uv_sphere(8, 4, base_r * 0.22 * (1 - t))
        s.transform(_translation((p[0] * 1.05, p[1] * 1.05, p[2] + base_r * 0.5)))
        try:
            body = _bool.boolean(body, s, "union")
        except Exception:
            break
    return body


def coral(height: float = 0.5, seed: int = 9, arms: int = 5) -> Mesh:
    """Branching coral from fused tapered branches."""
    rng = random.Random(seed)
    out = Mesh("Coral")
    base = _surf.lathe([(0, 0), (0.08, 0.02), (0.06, 0.06), (0.045, 0.1)], segments=16)
    out.merge_from(base)
    for k in range(arms):
        a = 2 * math.pi * k / arms + rng.uniform(-0.3, 0.3)
        ln = height * rng.uniform(0.6, 1.0)
        path = [(0, 0, 0.1)]
        for i in range(1, 5):
            t = i / 4
            path.append((math.cos(a) * ln * t * 0.7 + rng.uniform(-0.03, 0.03) * t,
                         math.sin(a) * ln * t * 0.7 + rng.uniform(-0.03, 0.03) * t,
                         0.1 + ln * t))
        br = _surf.pipe(path, radius=0.03, segments=8, taper=0.15, caps=True)
        out.merge_from(br)
    return out


def _translation(v) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M
