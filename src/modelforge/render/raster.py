"""Headless software renderer: a NumPy z-buffer rasterizer (no GPU needed).

Renders shaded views (2 directional lights + hemispheric ambient + rim term),
with an optional floor grid, and wireframe mode. Fast enough for the 100k-
triangle class meshes the engine produces (per-triangle numpy bbox fill).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..mathutils import fit_view, look_at, normalize

__all__ = ["render_meshes", "ViewSpec"]

_LIGHTS = [
    (normalize(np.array([0.5, -0.8, 1.2])), 0.85),
    (normalize(np.array([-0.7, 0.4, 0.6])), 0.35),
]
_AMBIENT = np.array([0.30, 0.32, 0.36])
_BG_TOP = np.array([0.16, 0.17, 0.20])
_BG_BOTTOM = np.array([0.05, 0.05, 0.07])


def _camera(eye: np.ndarray, target: np.ndarray, fov_deg: float = 38.0,
            size=(512, 512)):
    w, h = size
    M = look_at(eye, target)
    f = h / (2 * math.tan(math.radians(fov_deg) / 2))
    return M, f


def _project(pts: np.ndarray, M: np.ndarray, f: float, size=(512, 512)):
    w, h = size
    cam = (pts - M[:3, 3]) @ M[:3, :3]     # world -> camera space (basis = columns)
    z = cam[:, 2]
    valid = z > 1e-6
    sx = w / 2 + f * cam[:, 0] / np.where(valid, z, 1)
    sy = h / 2 - f * cam[:, 1] / np.where(valid, z, 1)
    return np.column_stack([sx, sy]), z, valid


def _shade_world(normal: np.ndarray, view_dir: np.ndarray, albedo: np.ndarray,
                 metallic: float = 0.0) -> np.ndarray:
    """Shade (N,3) normals with albedo broadcasting; returns (N,3) RGB."""
    normal = np.atleast_2d(normal)
    albedo = np.atleast_2d(albedo)
    col = _AMBIENT[None, :] * albedo
    for ldir, inten in _LIGHTS:
        diff = np.clip(normal @ ldir, 0.0, None)[:, None] * inten
        h = normalize(ldir + view_dir)
        spec = (np.clip(normal @ h, 0.0, None) ** 48)[:, None] * (0.30 if metallic > 0.5 else 0.08)
        col = col + (albedo * diff + np.array([1, 1, 1])[None, :] * spec * 0.9) * inten
    fres = (1.0 - np.clip(normal @ view_dir, 0.0, None))[:, None] ** 3
    col = col + np.array([0.22, 0.24, 0.28])[None, :] * fres * (0.12 + 0.30 * metallic)
    return np.clip(col, 0.0, 1.0)


def _draw_wire_line(img: np.ndarray, zbuf: np.ndarray, p0, p1, color) -> None:
    h, w = img.shape[:2]
    x0, y0 = int(round(p0[0])), int(round(p0[1]))
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, steps + 1).astype(int)
    ys = np.linspace(y0, y1, steps + 1).astype(int)
    m = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    img[ys[m], xs[m]] = color


def render_meshes(parts: List[dict], size=512, mode: str = "shaded",
                  direction: Sequence[float] = (1.0, -1.0, 0.8), fov: float = 38.0,
                  floor_grid: bool = True,
                  eye: Optional[Sequence[float]] = None,
                  target: Optional[Sequence[float]] = None) -> np.ndarray:
    """Render one view.

    ``parts``: [{"positions": (N,3) world space, "tris": (M,3),
                 "colors": (M,3) per-face RGB, "uv": optional, "metallic": float}]
    ``size``: int (square) or ``(width, height)`` tuple.
    ``eye``/``target``: explicit camera placement; when omitted the camera is
    auto-fitted along ``direction``.
    ``mode``: "shaded" | "wireframe" | "flat"
    """
    if isinstance(size, (tuple, list)):
        w, h = int(size[0]), int(size[1])
    else:
        w = h = int(size)
    all_pts = np.vstack([p["positions"] for p in parts])
    lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
    d = normalize(np.asarray(direction, dtype=np.float64))
    if eye is None or target is None:
        auto_eye, auto_target = fit_view(lo, hi, d, extra_margin=1.15, fov_deg=fov)
        if eye is None:
            eye = auto_eye
        if target is None:
            target = auto_target
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    M, f = _camera(eye, target, fov, (w, h))

    img = np.zeros((h, w, 3), dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    t = (yy / max(h - 1, 1))
    img[:] = (_BG_TOP[None, None, :] * (1 - t[..., None]) + _BG_BOTTOM[None, None, :] * t[..., None])

    zbuf = np.full((h, w), np.inf)
    view_size = (w, h)

    if floor_grid:
        gspan = float(np.linalg.norm(hi - lo)) * 1.2 + 0.5
        cz = max(0.0, lo[2] - 0.01)
        n_lines = 12
        for k in range(n_lines + 1):
            q = -gspan / 2 + gspan * k / n_lines
            a = np.array([lo[0] - gspan, q, cz])
            b = np.array([hi[0] + gspan, q, cz])
            c = np.array([q, lo[1] - gspan, cz])
            e = np.array([q, hi[1] + gspan, cz])
            for (p0, p1) in ((a, b), (c, e)):
                pa, za, va = _project(p0[None, :], M, f, view_size)
                pb, zb, vb = _project(p1[None, :], M, f, view_size)
                if va[0] and vb[0]:
                    gcol = np.array([0.20, 0.22, 0.26])
                    _draw_wire_line(img, zbuf, pa[0], pb[0], gcol)

    view_dir = normalize(target - eye)
    for part in parts:
        pos = np.asarray(part["positions"], dtype=np.float64)
        tris = np.asarray(part["tris"], dtype=np.int64)
        colors = np.asarray(part["colors"], dtype=np.float64)
        metallic = float(part.get("metallic", 0.0))
        if len(tris) == 0:
            continue
        sx, z, valid = _project(pos, M, f, view_size)
        if mode == "wireframe":
            wcol = np.array([0.35, 0.85, 0.95])
            for tri in tris:
                if not (valid[tri].all()):
                    continue
                _draw_wire_line(img, zbuf, sx[tri[0]], sx[tri[1]], wcol)
                _draw_wire_line(img, zbuf, sx[tri[1]], sx[tri[2]], wcol)
                _draw_wire_line(img, zbuf, sx[tri[2]], sx[tri[0]], wcol)
            continue
        for ti, tri in enumerate(tris):
            if not valid[tri].all():
                continue
            p2d = sx[tri]
            minx = max(int(np.floor(p2d[:, 0].min())), 0)
            maxx = min(int(np.ceil(p2d[:, 0].max())), w - 1)
            miny = max(int(np.floor(p2d[:, 1].min())), 0)
            maxy = min(int(np.ceil(p2d[:, 1].max())), h - 1)
            if minx > maxx or miny > maxy:
                continue
            xs = xx[miny:maxy + 1, minx:maxx + 1].ravel()
            ys = yy[miny:maxy + 1, minx:maxx + 1].ravel()
            x0, y0 = p2d[0]
            x1, y1 = p2d[1]
            x2, y2 = p2d[2]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            depth = w0 * z[tri[0]] + w1 * z[tri[1]] + w2 * z[tri[2]]
            sub = np.ravel_multi_index((ys, xs), (h, w))
            zb_flat = zbuf.ravel()
            better = inside & (depth < zb_flat[sub])
            if not better.any():
                continue
            n = part.get("normals")
            if n is not None:
                nrm = (n[tri[0]][None, :] * w0[better][:, None]
                       + n[tri[1]][None, :] * w1[better][:, None]
                       + n[tri[2]][None, :] * w2[better][:, None])
                lens = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = nrm / np.where(lens < 1e-12, 1.0, lens)
            else:
                e1 = pos[tri[1]] - pos[tri[0]]
                e2 = pos[tri[2]] - pos[tri[0]]
                nrm = np.tile(normalize(np.cross(e1, e2)), (int(better.sum()), 1))
            albedo = colors[ti] if mode != "flat" else colors[ti]
            shaded = _shade_world(nrm, view_dir, np.clip(albedo, 0.02, 1.0), metallic)
            zb_flat[sub[better]] = depth[better]
            img.reshape(-1, 3)[sub[better]] = shaded
    return img


class ViewSpec:
    """Named view directions for contact sheets."""

    VIEWS = {
        "front": (0.0, -1.0, 0.35),
        "back": (0.0, 1.0, 0.35),
        "side": (1.0, 0.0, 0.35),
        "side_left": (-1.0, 0.0, 0.35),
        "top": (0.35, -0.2, 1.0),
        "persp": (0.9, -0.9, 0.6),
        "three_quarter": (0.8, -0.7, 0.5),
        "wireframe": (0.9, -0.9, 0.6),
    }
