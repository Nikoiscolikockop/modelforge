"""2D module: SVG rendering/export of scene projections + flat-shape kit.

Real, self-contained SVG output (no dependencies):

* ``export_svg`` — orthographic projection of scene objects to an SVG file
  with painter-sorted filled triangles and per-object material colors.
* ``export_svg_views`` — front/side/top sheet on one page.
* ``Shape2D`` helpers — build 2D profiles (rect, circle, star, gear teeth)
  returned as numpy point loops, ready for ``scene.add_extruded_polygon``.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["export_svg", "export_svg_views", "rect2d", "circle2d", "star2d",
           "gear_profile2d", "poly2d_to_svg"]


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------

def _project(points: np.ndarray, view: str) -> np.ndarray:
    """Orthographic projection to 2D (y-down image space)."""
    if view == "front":
        return points[:, [0, 2]] * np.array([1.0, -1.0])  # X-Z
    if view == "side":
        return points[:, [1, 2]] * np.array([1.0, -1.0])  # Y-Z
    if view == "top":
        return points[:, [0, 1]] * np.array([1.0, 1.0])   # X-Y
    raise ValueError(f"unknown view {view!r} (front/side/top)")


def _world_tris(obj) -> np.ndarray:
    from .mathutils import transform_points
    mesh = obj.evaluated() if obj.modifiers else obj.mesh
    pos, tris = mesh.triangulated_arrays()
    pos = transform_points(obj.matrix_world(), pos)
    return pos[tris]


def _tri_color(obj) -> Tuple[int, int, int]:
    if obj.materials:
        c = obj.materials[0].base_color_const()
        return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
    return (200, 200, 200)


# ---------------------------------------------------------------------------
# SVG export
# ---------------------------------------------------------------------------

def poly2d_to_svg(polys: Sequence[np.ndarray], path: str,
                  size: int = 512, stroke: str = "#222") -> str:
    """Write 2D point loops ((n,2) arrays, y-down) as an SVG file."""
    allp = np.concatenate(polys, axis=0)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = np.maximum(hi - lo, 1e-9).max()
    scale = size * 0.9 / span
    def tx(p: np.ndarray) -> str:
        q = (p - lo) * scale + size * 0.05
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in q)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
             f'height="{size}" viewBox="0 0 {size} {size}">']
    for p in polys:
        parts.append(f'<polygon points="{tx(p)}" fill="#eee" '
                     f'stroke="{stroke}" stroke-width="1.5"/>')
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return os.path.abspath(path)


def export_svg(objects: Sequence, path: str, view: str = "front",
               size: int = 640, bg: str = "#ffffff") -> str:
    """Orthographic SVG render of scene objects (painter-sorted triangles).

    ``view``: ``front`` (X-Z), ``side`` (Y-Z) or ``top`` (X-Y).
    """
    drawn: List[Tuple[float, str]] = []
    for obj in objects:
        tris = _world_tris(obj)
        pts2 = _project(tris.reshape(-1, 3), view)
        tri2 = pts2.reshape(-1, 3, 2)
        depth = tris.reshape(-1, 3, 3).mean(axis=1)
        # painter's algorithm: far first. view axis = the dropped axis
        ax = {"front": 1, "side": 0, "top": 2}[view]
        order = np.argsort(depth[:, ax])
        color = _tri_color(obj)
        fill = f"rgb({color[0]},{color[1]},{color[2]})"
        allp = pts2
        lo, hi = allp.min(axis=0), allp.max(axis=0)
        span = max((hi - lo).max(), 1e-9)
        scale = size * 0.85 / span
        off = size * 0.075 - lo * scale
        for i in order:
            q = tri2[i] * scale + off
            pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in q)
            drawn.append((float(depth[i, ax]),
                          f'<polygon points="{pstr}" fill="{fill}" '
                          f'stroke="rgba(0,0,0,0.25)" stroke-width="0.6"/>'))
    drawn.sort(key=lambda t: -t[0])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
           f'height="{size}" viewBox="0 0 {size} {size}">'
           f'<rect width="100%" height="100%" fill="{bg}"/>'
           + "".join(d[1] for d in drawn) + "</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return os.path.abspath(path)


def export_svg_views(objects: Sequence, path: str, size: int = 480) -> str:
    """Front/side/top 3-view SVG sheet on one page."""
    cells = []
    for i, view in enumerate(("front", "side", "top")):
        tmp = path.replace(".svg", f"_{view}.tmp.svg")
        export_svg(objects, tmp, view=view, size=size)
        with open(tmp, "r", encoding="utf-8") as fh:
            inner = fh.read()
        inner = inner.split(">", 1)[1].rsplit("</svg>", 1)[0]
        cells.append(f'<g transform="translate({(i % 2) * size},'
                     f'{(i // 2) * size})">{inner}</g>')
        os.remove(tmp)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size * 2}" '
           f'height="{size * 2}">' + "".join(cells) + "</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
# flat-shape kit (feeds scene.add_extruded_polygon)
# ---------------------------------------------------------------------------

def rect2d(w: float, h: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Rectangle corner loop (4, 2)."""
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])


def circle2d(radius: float, segments: int = 48,
             cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    return np.stack([cx + radius * np.cos(a), cy + radius * np.sin(a)], axis=1)


def star2d(points: int = 5, outer: float = 1.0, inner: float = 0.45,
           cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, points * 2, endpoint=False) - math.pi / 2
    r = np.where(np.arange(points * 2) % 2 == 0, outer, inner)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def gear_profile2d(teeth: int = 12, module: float = 0.08,
                   cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Simplified involute-approximation gear outline (for extrusion)."""
    rp = teeth * module / 2          # pitch radius
    ra = rp + module                 # addendum
    rd = rp - 1.25 * module          # dedendum
    pts: List[Tuple[float, float]] = []
    step = 2 * math.pi / teeth
    for i in range(teeth):
        base = i * step
        for f, r in ((0.00, rd), (0.10, ra), (0.35, ra), (0.50, rp),
                     (0.65, ra), (0.90, ra), (1.00, rd)):
            a = base + f * step
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)
