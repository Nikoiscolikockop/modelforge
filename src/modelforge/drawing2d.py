"""2D model generation: a vector canvas that draws shapes, text and gradients,
then exports SVG, PNG, sprite sheets — or extrudes into real 3D meshes.

    import modelforge as mf

    c = mf.twod.Canvas(512, 512, bg="#101018")
    c.circle(256, 256, 180, fill=("linear", "#ff5252", "#7c4dff", 45))
    c.text(256, 480, "PLAYER ONE", size=32, fill="#ffffff", align="center")
    c.to_svg("logo.svg")
    c.to_png("logo.png", scale=2)
    mesh = c.extrude(depth=0.4)          # 3D mesh of every filled shape
    scene.add("Logo", mesh)

Shapes are stored as vector records, so SVG output stays fully editable and
``extrude`` always has clean outlines.  Text uses a built-in 5x7 bitmap font
(no system fonts needed) — ideal for sprites, HUD icons and pixel art.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["Canvas", "sprite_sheet"]

_S = 2.0  # supersample factor for rasterization


def _hex_rgb(h: str) -> Tuple[float, float, float]:
    h = str(h).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def _rgb_hex(rgb: Sequence[float]) -> str:
    return "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb[:3])


def _parse_fill(fill):
    """Returns (kind, payload): kind in {"solid", "linear"}."""
    if isinstance(fill, (tuple, list)) and fill and fill[0] == "linear":
        return "linear", fill[1:]
    return "solid", fill


# ------------------------------------------------------------ 5x7 bitmap font ----

_FONT: Dict[str, Tuple[int, ...]] = {
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    " ": (0, 0, 0, 0, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 0x0C, 0x0C),
    "!": (0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x04),
    "?": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04),
    ",": (0, 0, 0, 0, 0x0C, 0x04, 0x08),
    "-": (0, 0, 0, 0x1F, 0, 0, 0),
    "_": (0, 0, 0, 0, 0, 0, 0x1F),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    ":": (0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0),
    "+": (0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "*": (0, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0),
    "%": (0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13),
    "=": (0, 0, 0x1F, 0, 0x1F, 0, 0),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "'": (0x04, 0x04, 0, 0, 0, 0, 0),
    '"': (0x0A, 0x0A, 0, 0, 0, 0, 0),
}


def _text_width(s: str, size: float) -> float:
    return len(s) * 6 * size / 7.0


# ---------------------------------------------------------------- canvas ----

class Canvas:
    """A 2D vector drawing surface."""

    def __init__(self, width: int = 512, height: int = 512,
                 bg: str = "#ffffff") -> None:
        self.w = int(width)
        self.h = int(height)
        self.bg = bg
        self.shapes: List[dict] = []

    # -- shape helpers -------------------------------------------------------

    def _add(self, kind: str, **kw) -> "Canvas":
        kw["kind"] = kind
        self.shapes.append(kw)
        return self

    def rect(self, x: float, y: float, w: float, h: float,
             fill="#222222", radius: float = 0.0, opacity: float = 1.0,
             stroke=None, stroke_w: float = 2.0) -> "Canvas":
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        return self._add("poly", points=pts, fill=fill, opacity=opacity,
                         stroke=stroke, stroke_w=stroke_w, radius=radius,
                         bbox=(x, y, x + w, y + h))

    def circle(self, cx: float, cy: float, r: float, fill="#222222",
               opacity: float = 1.0, stroke=None,
               stroke_w: float = 2.0) -> "Canvas":
        return self.ellipse(cx, cy, r, r, fill, opacity, stroke, stroke_w)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float,
                fill="#222222", opacity: float = 1.0, stroke=None,
                stroke_w: float = 2.0) -> "Canvas":
        pts = [(cx + rx * math.cos(2 * math.pi * i / 40),
                cy + ry * math.sin(2 * math.pi * i / 40)) for i in range(40)]
        return self._add("poly", points=pts, fill=fill, opacity=opacity,
                         stroke=stroke, stroke_w=stroke_w, radius=0,
                         bbox=(cx - rx, cy - ry, cx + rx, cy + ry))

    def polygon(self, points: Sequence[Sequence[float]], fill="#222222",
                opacity: float = 1.0, stroke=None,
                stroke_w: float = 2.0) -> "Canvas":
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return self._add("poly", points=[tuple(p) for p in points], fill=fill,
                         opacity=opacity, stroke=stroke, stroke_w=stroke_w,
                         radius=0,
                         bbox=(min(xs), min(ys), max(xs), max(ys)))

    def star(self, cx: float, cy: float, r_outer: float, r_inner: float = None,
             points: int = 5, fill="#ffcc00", opacity: float = 1.0) -> "Canvas":
        r_inner = r_outer * 0.42 if r_inner is None else r_inner
        pts = []
        for i in range(points * 2):
            r = r_outer if i % 2 == 0 else r_inner
            a = math.pi * i / points - math.pi / 2
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return self.polygon(pts, fill, opacity)

    def path(self, d: str, fill="#222222", opacity: float = 1.0) -> "Canvas":
        """SVG-style path: ``M x y`` ``L x y`` ``C x1 y1 x2 y2 x y``
        ``Q x1 y1 x y`` ``Z`` (absolute coordinates)."""
        pts = self._flatten_path(d)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return self._add("poly", points=pts, fill=fill, opacity=opacity,
                         stroke=None, stroke_w=0, radius=0,
                         bbox=(min(xs), min(ys), max(xs), max(ys)), raw_d=d)

    @staticmethod
    def _flatten_path(d: str, seg: int = 16) -> List[Tuple[float, float]]:
        toks = d.replace(",", " ").split()
        i = 0
        cur = (0.0, 0.0)
        start = cur
        out: List[Tuple[float, float]] = []
        while i < len(toks):
            cmd = toks[i]
            if cmd == "M":
                cur = (float(toks[i + 1]), float(toks[i + 2]))
                start = cur
                out.append(cur)
                i += 3
            elif cmd == "L":
                cur = (float(toks[i + 1]), float(toks[i + 2]))
                out.append(cur)
                i += 3
            elif cmd == "C":
                p0 = cur
                c1 = (float(toks[i + 1]), float(toks[i + 2]))
                c2 = (float(toks[i + 3]), float(toks[i + 4]))
                p1 = (float(toks[i + 5]), float(toks[i + 6]))
                for k in range(1, seg + 1):
                    t = k / seg
                    mt = 1 - t
                    x = mt**3 * p0[0] + 3 * mt**2 * t * c1[0] + \
                        3 * mt * t**2 * c2[0] + t**3 * p1[0]
                    y = mt**3 * p0[1] + 3 * mt**2 * t * c1[1] + \
                        3 * mt * t**2 * c2[1] + t**3 * p1[1]
                    out.append((x, y))
                cur = p1
                i += 7
            elif cmd == "Q":
                p0 = cur
                c1 = (float(toks[i + 1]), float(toks[i + 2]))
                p1 = (float(toks[i + 3]), float(toks[i + 4]))
                for k in range(1, seg + 1):
                    t = k / seg
                    mt = 1 - t
                    x = mt**2 * p0[0] + 2 * mt * t * c1[0] + t**2 * p1[0]
                    y = mt**2 * p0[1] + 2 * mt * t * c1[1] + t**2 * p1[1]
                    out.append((x, y))
                cur = p1
                i += 5
            elif cmd == "Z":
                out.append(start)
                cur = start
                i += 1
            else:
                i += 1
        return out

    def text(self, x: float, y: float, s: str, size: float = 16.0,
             fill="#111111", align: str = "left",
             opacity: float = 1.0) -> "Canvas":
        s = str(s).upper()
        if align == "center":
            x -= _text_width(s, size) / 2
        elif align == "right":
            x -= _text_width(s, size)
        cell = size / 7.0
        glyphs = []
        for k, ch in enumerate(s):
            rows = _FONT.get(ch, _FONT["?"])
            for r in range(7):
                for c in range(5):
                    if rows[r] >> (4 - c) & 1:
                        gx = x + (k * 6 + c) * cell
                        gy = y + r * cell
                        glyphs.append((gx, gy))
        return self._add("dots", dots=glyphs, cell=cell, fill=fill,
                         opacity=opacity,
                         bbox=(x, y, x + _text_width(s, size), y + size))

    # -- raster ----------------------------------------------------------------

    def _raster(self, scale: float = 1.0, supersample: float = _S):
        from PIL import Image, ImageDraw

        W, H = int(self.w * scale * supersample), int(self.h * scale * supersample)
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        # background
        bg_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(bg_img)
        kind, payload = _parse_fill(self.bg)
        if kind == "linear":
            self._paste_gradient(d, bg_img, payload, (0, 0, W, H), 1.0)
        else:
            rgb = _hex_rgb(payload)
            d.rectangle([0, 0, W, H], fill=tuple(int(v * 255) for v in rgb) + (255,))
        img.alpha_composite(bg_img)
        dr = ImageDraw.Draw(img)
        for sh in self.shapes:
            kind, payload = _parse_fill(sh["fill"])
            pts = [((p[0] * scale) * supersample, (p[1] * scale) * supersample)
                   for p in sh["points"]] if sh["kind"] == "poly" else None
            if kind == "solid":
                col = tuple(int(v * 255) for v in _hex_rgb(payload)) + \
                    (int(sh["opacity"] * 255),)
                if sh["kind"] == "poly" and pts:
                    if sh.get("radius"):
                        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                        dr.rounded_rectangle(
                            [min(xs), min(ys), max(xs), max(ys)],
                            radius=sh["radius"] * scale * supersample, fill=col)
                    else:
                        dr.polygon(pts, fill=col)
                elif sh["kind"] == "dots":
                    cell = sh["cell"] * scale * supersample
                    for (gx, gy) in sh["dots"]:
                        dr.rectangle([gx * scale * supersample,
                                      gy * scale * supersample,
                                      (gx + sh["cell"]) * scale * supersample - 0.5,
                                      (gy + sh["cell"]) * scale * supersample - 0.5],
                                     fill=col)
            else:  # linear gradient
                c1, c2, ang = payload[0], payload[1], (payload[2] if len(payload) > 2 else 90)
                if sh["kind"] == "poly" and pts:
                    mask = Image.new("L", (W, H), 0)
                    md = ImageDraw.Draw(mask)
                    if sh.get("radius"):
                        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                        md.rounded_rectangle(
                            [min(xs), min(ys), max(xs), max(ys)],
                            radius=sh["radius"] * scale * supersample, fill=255)
                    else:
                        md.polygon(pts, fill=255)
                    self._composite_gradient(img, mask, c1, c2, ang,
                                             sh["opacity"])
        if supersample != 1:
            img = img.resize((max(1, int(W / supersample)),
                              max(1, int(H / supersample))), Image.LANCZOS)
        return img

    def _paste_gradient(self, draw, img, payload, box, opacity):
        c1, c2 = _hex_rgb(payload[0]), _hex_rgb(payload[1])
        arr = np.zeros((box[3] - box[1], box[2] - box[0], 3))
        for ch in range(3):
            grad = np.linspace(c1[ch], c2[ch], box[3] - box[1])[:, None]
            arr[..., ch] = grad
        self._last_grad = arr  # consumed by _composite_gradient
        draw.rectangle(box, fill=(255, 255, 255))

    def _composite_gradient(self, img, mask, c1, c2, angle_deg, opacity):
        W, H = img.size
        arr = self._gradient_array(W, H, _hex_rgb(c1), _hex_rgb(c2), angle_deg)
        m = np.asarray(mask, dtype=np.float64) / 255.0
        m = m[..., None]
        base = np.asarray(img).astype(np.float64)
        over = np.zeros_like(base)
        over[..., 0], over[..., 1], over[..., 2] = arr[..., 0], arr[..., 1], arr[..., 2]
        over[..., 3] = 255.0 * opacity
        a = m * (over[..., 3:4] / 255.0)
        out = base[..., :3] * (1 - a) + over[..., :3] * a
        base[..., :3] = np.clip(out * 255.0, 0, 255)
        base[..., 3] = np.maximum(base[..., 3], m[..., 0] * 255 * opacity)
        from PIL import Image as _PILImage

        img.paste(_PILImage.fromarray(base.astype(np.uint8)), (0, 0))

    @staticmethod
    def _gradient_array(w, h, c1, c2, angle_deg):
        ang = math.radians(angle_deg if angle_deg is not None else 90)
        yy, xx = np.mgrid[0:h, 0:w]
        t = (xx * math.cos(ang) + yy * math.sin(ang))
        t = t / max(t.max() - t.min(), 1e-9)
        return np.stack([c1[i] * (1 - t) + c2[i] * t for i in range(3)], axis=-1)

    # -- export -------------------------------------------------------------

    def to_png(self, path: str, scale: float = 1.0) -> str:
        img = self._raster(scale=scale)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        img.save(path)
        return path

    def to_svg(self, path: str) -> str:
        defs, body = [], []
        gid = 0
        body.append(f'<rect width="{self.w}" height="{self.h}" fill="{self.bg}"/>')
        for sh in self.shapes:
            kind, payload = _parse_fill(sh["fill"])
            op = f' opacity="{sh["opacity"]}"' if sh["opacity"] < 1 else ""
            if sh["kind"] == "poly":
                pts = " ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in sh["points"])
                if kind == "linear":
                    gid += 1
                    c1, c2 = payload[0], payload[1]
                    ang = payload[2] if len(payload) > 2 else 90
                    defs.append(
                        f'<linearGradient id="g{gid}" gradientTransform='
                        f'"rotate({ang})"><stop offset="0" stop-color="{c1}"/>'
                        f'<stop offset="1" stop-color="{c2}"/></linearGradient>')
                    fill = f"url(#g{gid})"
                else:
                    fill = payload
                d_attr = f' d="{sh["raw_d"]}"' if sh.get("raw_d") else ""
                body.append(f'<polygon points="{pts}" fill="{fill}"{op}{d_attr}/>')
            elif sh["kind"] == "dots":
                col = payload
                cells = "".join(
                    f'<rect x="{gx:.2f}" y="{gy:.2f}" width="{sh["cell"]:.2f}" '
                    f'height="{sh["cell"]:.2f}"/>'
                    for gx, gy in sh["dots"])
                body.append(f'<g fill="{col}"{op}>{cells}</g>')
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" '
               f'height="{self.h}" viewBox="0 0 {self.w} {self.h}">'
               + ("" if not defs else "<defs>" + "".join(defs) + "</defs>")
               + "".join(body) + "</svg>")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(svg)
        return path

    # -- 2D → 3D bridge --------------------------------------------------------

    def extrude(self, depth: float = 0.3, name: str = "Extruded2D",
                unit_scale: Optional[float] = None) -> "Mesh":
        """Extrude every filled shape into a single 3D mesh.

        The canvas is centered at the origin and fitted into ~1 unit.
        """
        from . import primitives as _prim
        from .halfedge import Mesh as _Mesh
        from .mathutils import transform_points
        from .surfaces import extrude_polygon

        if unit_scale is None:
            unit_scale = 1.0 / max(self.w, self.h)
        out = _Mesh(name)
        for sh in self.shapes:
            kind, payload = _parse_fill(sh["fill"])
            if sh["kind"] != "poly":
                continue
            pts = [(p[0] * unit_scale - 0.5, 0.5 - p[1] * unit_scale)
                   for p in sh["points"]]
            part = extrude_polygon(pts, depth)
            out.merge_from(part)
        out.invalidate_caches()
        return out


def sprite_sheet(canvases: Sequence[Canvas], out_png: str, out_meta: str = "",
                 cols: int = 0, fps: int = 12) -> dict:
    """Pack frames (Canvases of equal size) into a sprite sheet + JSON meta."""
    from PIL import Image

    if not canvases:
        raise ValueError("no frames given")
    w, h = canvases[0].w, canvases[0].h
    cols = int(cols) or int(math.ceil(math.sqrt(len(canvases))))
    rows = int(math.ceil(len(canvases) / cols))
    sheet = Image.new("RGBA", (cols * w, rows * h), (0, 0, 0, 0))
    frames = []
    for i, c in enumerate(canvases):
        img = c._raster(scale=1.0, supersample=1.0)
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(img, (x, y), img)
        frames.append({"x": x, "y": y, "w": w, "h": h})
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    sheet.save(out_png)
    meta = {"sheet": os.path.basename(out_png), "count": len(frames),
            "frame_width": w, "frame_height": h, "cols": cols, "rows": rows,
            "fps": fps, "frames": frames}
    out_meta = out_meta or (os.path.splitext(out_png)[0] + ".json")
    with open(out_meta, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta
