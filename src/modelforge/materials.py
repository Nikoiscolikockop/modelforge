"""PBR materials with a small procedural node graph.

A :class:`Material` carries base color (a constant RGB or a node tree),
metallic, roughness and emission. Procedural nodes (:class:`TexNoise`,
:class:`TexVoronoi`, :class:`TexChecker`, :class:`MixRGB`) are evaluated per
texel through :func:`bake_to_image` so exporters receive a plain texture map.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from . import noise as _noise

__all__ = ["Material", "TexNoise", "TexVoronoi", "TexChecker", "MixRGB", "bake_to_image",
           "ColorInput"]

ColorInput = Union[Tuple[float, float, float], "ProceduralNode"]


class ProceduralNode:
    """Base class: ``evaluate(uv (N,2), pos (N,3)) -> (N,3) RGB in [0,1]``."""

    def evaluate(self, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class TexNoise(ProceduralNode):
    """fBm noise blended between two colors."""

    def __init__(self, scale: float = 5.0, detail: int = 4, color1=(0.2, 0.2, 0.2),
                 color2=(0.8, 0.8, 0.8), seed: int = 0, dimension: int = 3) -> None:
        self.scale = float(scale)
        self.detail = int(detail)
        self.color1 = np.asarray(color1, dtype=np.float64)
        self.color2 = np.asarray(color2, dtype=np.float64)
        self.seed = int(seed)

    def evaluate(self, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
        t = _noise.fbm_3d(pos, self.scale, octaves=self.detail, seed=self.seed)
        t = np.clip(t * 0.5 + 0.5, 0.0, 1.0)[:, None]
        return self.color1[None, :] * (1 - t) + self.color2[None, :] * t


class TexVoronoi(ProceduralNode):
    """Voronoi F1 distance ramped between two colors (cellular look)."""

    def __init__(self, scale: float = 6.0, color1=(0.1, 0.1, 0.1), color2=(0.9, 0.9, 0.9),
                 seed: int = 0) -> None:
        self.scale = float(scale)
        self.color1 = np.asarray(color1, dtype=np.float64)
        self.color2 = np.asarray(color2, dtype=np.float64)
        self.seed = int(seed)

    def evaluate(self, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
        d, _ = _noise.voronoi_3d(pos, self.scale, seed=self.seed)
        t = np.clip(d, 0.0, 1.0)[:, None]
        return self.color1[None, :] * (1 - t) + self.color2[None, :] * t


class TexChecker(ProceduralNode):
    """Two-color checkerboard driven by UV or 3D position."""

    def __init__(self, scale: float = 4.0, color1=(0.8, 0.8, 0.8), color2=(0.2, 0.2, 0.2)) -> None:
        self.scale = float(scale)
        self.color1 = np.asarray(color1, dtype=np.float64)
        self.color2 = np.asarray(color2, dtype=np.float64)

    def evaluate(self, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
        if uv is not None and len(uv):
            q = np.floor(np.asarray(uv) * self.scale)
            c = np.mod(q[:, 0] + q[:, 1], 2.0)
        else:
            c = _noise.checker_3d(pos, self.scale)
        t = c[:, None]
        return self.color1[None, :] * (1 - t) + self.color2[None, :] * t


class MixRGB(ProceduralNode):
    """Linear mix of two color inputs by a constant factor."""

    def __init__(self, factor: float = 0.5, a: ColorInput = (0, 0, 0),
                 b: ColorInput = (1, 1, 1)) -> None:
        self.factor = float(np.clip(factor, 0.0, 1.0))
        self.a = a
        self.b = b

    def evaluate(self, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
        ca = _eval_color(self.a, uv, pos)
        cb = _eval_color(self.b, uv, pos)
        return ca * (1 - self.factor) + cb * self.factor


def _eval_color(c: ColorInput, uv: np.ndarray, pos: np.ndarray) -> np.ndarray:
    if isinstance(c, ProceduralNode):
        return c.evaluate(uv, pos)
    return np.asarray(c, dtype=np.float64)[None, :].repeat(len(pos), axis=0)


class Material:
    """PBR material (glTF metallic-roughness workflow)."""

    def __init__(self, name: str = "Material", base_color: ColorInput = (0.8, 0.8, 0.8),
                 metallic: float = 0.0, roughness: float = 0.6,
                 emission: ColorInput = (0.0, 0.0, 0.0), emission_strength: float = 1.0,
                 alpha: float = 1.0) -> None:
        self.name = name
        self.base_color = base_color
        self.metallic = float(np.clip(metallic, 0.0, 1.0))
        self.roughness = float(np.clip(roughness, 0.03, 1.0))
        self.emission = emission
        self.emission_strength = float(emission_strength)
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.baked_image: Optional[np.ndarray] = None  # (H, W, 3/4) uint8

    def is_procedural(self) -> bool:
        return isinstance(self.base_color, ProceduralNode) or isinstance(self.emission, ProceduralNode)

    def base_color_const(self) -> Tuple[float, float, float]:
        if isinstance(self.base_color, ProceduralNode):
            return (0.8, 0.8, 0.8)
        return tuple(float(x) for x in self.base_color[:3])

    def bake(self, mesh, size: int = 256, use_uv: bool = True) -> np.ndarray:
        """Bake the procedural base color into an image; stores and returns it."""
        img = bake_to_image(self.base_color, mesh, size=size, use_uv=use_uv)
        self.baked_image = img
        return img


def bake_to_image(color_input: ColorInput, mesh, size: int = 256, use_uv: bool = True) -> np.ndarray:
    """Rasterize a color input over the UV atlas (or triplanar over position).

    Returns an ``(size, size, 3)`` uint8 image. Requires UVs when ``use_uv``;
    falls back to a position-space cube bake otherwise.
    """
    has_uv = any(f is not None and f.loop is not None and l.uv is not None
                 for f in mesh.faces for l in (f.loops()[:1] if f.loop is not None else []))
    ys, xs = np.mgrid[0:size, 0:size]
    uv = np.column_stack([(xs.ravel() + 0.5) / size, 1.0 - (ys.ravel() + 0.5) / size])
    if use_uv and has_uv:
        pos = _uv_to_position(mesh, uv)
    else:
        # simple bbox fold: uv maps across the bbox footprint and height
        lo, hi = mesh.bounding_box()
        span = np.maximum(hi - lo, 1e-9)
        pos = lo[None, :] + np.column_stack([
            uv[:, 0] * span[0], uv[:, 1] * span[1], uv[:, 0] * span[2]])
    rgb = _eval_color(color_input, uv, pos)
    rgb = np.clip(rgb, 0.0, 1.0).reshape(size, size, 3)
    return (rgb * 255).astype(np.uint8)


def _uv_to_position(mesh, uv: np.ndarray) -> np.ndarray:
    """For each texel, find a surface position whose UV matches (nearest corner)."""
    uvs = []
    pts = []
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        for l in f.loops():
            if l.uv is not None:
                uvs.append(l.uv)
                pts.append(l.v.co)
    uvs = np.asarray(uvs)
    pts = np.asarray(pts)
    out = np.zeros((len(uv), 3))
    # brute-force nearest corner in chunks (fine for bake sizes <= 512)
    chunk = 4096
    for k in range(0, len(uv), chunk):
        q = uv[k:k + chunk]
        d2 = ((q[:, None, :] - uvs[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        out[k:k + chunk] = pts[idx]
    return out
