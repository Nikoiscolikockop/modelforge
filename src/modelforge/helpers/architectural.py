"""Architectural kit: moldings/trims, fluted columns, stairs, walls with
openings, tiled roofs and balustrades."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..halfedge import Mesh
from .. import surfaces as _surf
from .. import primitives as _prim
from .. import booleans as _bool

__all__ = ["crown_molding", "fluted_column", "column_capital", "stair",
           "wall_with_opening", "roof_tiles", "balustrade", "pediment"]


def crown_molding(length: float = 1.0, profile: Optional[Sequence[Tuple[float, float]]] = None,
                   segments: int = 4) -> Mesh:
    """Sweep a classic crown profile along a straight run."""
    if profile is None:
        profile = [(-0.06, 0.00), (-0.06, 0.05), (-0.02, 0.07), (0.02, 0.10),
                   (0.05, 0.08), (0.05, 0.14), (0.00, 0.16)]
    path = [(-length / 2, 0, 0), (length / 2, 0, 0)]
    up = (0, 0, 1)
    # sweep with the profile facing down (ceiling trim)
    prof = [(u, -v) for (u, v) in profile]
    return _surf.sweep(prof, path, up=(0, 1, 0), name="CrownMolding")


def fluted_column(height: float = 1.6, radius: float = 0.16, flutes: int = 12,
                  flute_depth: float = 0.02, base_h: float = 0.12,
                  capital_h: float = 0.12) -> Mesh:
    """Doric-style fluted column with base and capital discs."""
    shaft = _prim.cylinder(64, radius, height - base_h - capital_h)
    shaft.transform(_translation((0, 0, base_h)))
    cutters = []
    for k in range(flutes):
        a = 2 * math.pi * k / flutes
        c = _prim.cylinder(10, radius * 0.22, height * 3)
        c.transform(_translation(((radius + flute_depth * 0.1) * math.cos(a),
                                  (radius + flute_depth * 0.1) * math.sin(a), 0)))
        cutters.append(c)
    shaft_solid = shaft
    for c in cutters:
        shaft_solid = _bool.boolean(shaft_solid, c, "difference")
    base = _prim.cylinder(48, radius * 1.25, base_h)
    base.transform(_translation((0, 0, base_h / 2)))
    cap = _prim.cylinder(48, radius * 1.2, capital_h)
    cap.transform(_translation((0, 0, height - capital_h / 2)))
    out = _bool.boolean(shaft_solid, base, "union")
    out = _bool.boolean(out, cap, "union")
    return out


def column_capital(radius: float = 0.16, height: float = 0.16) -> Mesh:
    """Echinus capital: lathe profile with an abacus plate."""
    prof = [(radius * 0.72, 0.0), (radius * 0.85, height * 0.3),
            (radius * 1.05, height * 0.65), (radius * 1.12, height * 0.85),
            (radius * 1.12, height)]
    m = _surf.lathe(prof, segments=32)
    plate = _prim.cube(size=(radius * 2.5, radius * 2.5, height * 0.18))
    plate.transform(_translation((0, 0, height + height * 0.09)))
    return _bool.boolean(m, plate, "union")


def stair(steps: int = 8, width: float = 0.8, step_h: float = 0.16,
          step_d: float = 0.28) -> Mesh:
    """Straight staircase as unioned boxes."""
    out = Mesh("Stair")
    for k in range(steps):
        b = _prim.cube(size=(width, step_d * (steps - k), step_h * (k + 1)))
        b.transform(_translation((0, -step_d * (steps - k) / 2 + step_d * (steps - k) / 2,
                                  step_h * (k + 1) / 2)))
        out.merge_from(b)
    return out


def wall_with_opening(width: float = 2.0, height: float = 1.4, thickness: float = 0.15,
                      opening_w: float = 0.6, opening_h: float = 0.9,
                      opening_x: float = 0.0, sill: float = 0.25) -> Mesh:
    """Wall slab with a rectangular window/door cut."""
    wall = _prim.cube(size=(width, thickness, height))
    wall.transform(_translation((0, 0, height / 2)))
    opener = _prim.cube(size=(opening_w, thickness * 3, opening_h))
    opener.transform(_translation((opening_x, 0, sill + opening_h / 2)))
    return _bool.boolean(wall, opener, "difference")


def roof_tiles(length: float = 1.2, depth: float = 0.8, rows: int = 6,
               cols: int = 8, tile_r: float = 0.055) -> Mesh:
    """Curved roof tiles in a grid (overlapping rows)."""
    out = Mesh("RoofTiles")
    for r in range(rows):
        z = depth * 0.5 - depth * r / max(rows - 1, 1)
        y = -depth / 2 + depth * r / max(rows - 1, 1)
        row = _bool.boolean(_prim.cylinder(12, tile_r, length), _prim.cylinder(10, tile_r * 0.72, length * 1.02), "difference")
        row.transform(_rotation_x(math.pi / 2) @ _translation((0, y, z + 0.35)))
        out.merge_from(row)
    return out


def balustrade(length: float = 1.0, height: float = 0.5, balusters: int = 7) -> Mesh:
    """Handrail + balusters + newel posts."""
    out = Mesh("Balustrade")
    rail = _prim.cube(size=(length, 0.07, 0.05))
    rail.transform(_translation((0, 0, height)))
    out.merge_from(rail)
    for k in range(balusters):
        x = -length / 2 + length * (k + 0.5) / balusters
        b = _surf.lathe([(0.018, 0), (0.03, 0.05), (0.02, height * 0.5),
                         (0.03, height * 0.9), (0.018, height)], segments=10)
        b.transform(_translation((x, 0, 0)))
        out.merge_from(b)
    for x in (-length / 2, length / 2):
        post = _prim.cube(size=(0.07, 0.07, height + 0.08))
        post.transform(_translation((x, 0, (height + 0.08) / 2)))
        out.merge_from(post)
    return out


def pediment(width: float = 1.6, height: float = 0.4, depth: float = 0.3) -> Mesh:
    """Triangular pediment (extruded triangle prism)."""
    pts = [(-width / 2, 0.0), (width / 2, 0.0), (0.0, height)]
    return _surf.extrude_polygon(pts, depth, name="Pediment")


def _translation(v) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M


def _rotation_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)
