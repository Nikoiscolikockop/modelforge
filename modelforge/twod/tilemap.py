"""Tilemap: hex-coloured tile grid with heightmap painter and file IO.

Tiles hold ``None`` (empty) or a ``'#rrggbb'`` colour string.  SVG/PNG
writers render one rectangle per tile at ``tile_size`` pixels; empty tiles
show the background (``#101418``) in raster output and are simply omitted
from the SVG.  JSON round-trips preserve colour strings exactly.
"""

import json
import os
import re

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    Image = None
    ImageDraw = None
    HAS_PIL = False

__all__ = ['Tilemap']

_HEX_RE = re.compile(r'^#?[0-9a-fA-F]{6}$')
DEFAULT_BG = '#101418'


def _validate_color(color):
    if color is None:
        return None
    if not isinstance(color, str) or not _HEX_RE.match(color):
        raise ValueError("tile color must be None or '#rrggbb', got %r"
                         % (color,))
    return color


def _hex_rgb(color):
    s = color[1:] if color.startswith('#') else color
    v = int(s, 16)
    return ((v >> 16) & 255, (v >> 8) & 255, v & 255)


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


class Tilemap(object):
    """A w x h grid of tiles, each ``None`` or a hex colour string."""

    def __init__(self, w=40, h=30, tile_size=32):
        w = int(w)
        h = int(h)
        tile_size = int(tile_size)
        if w <= 0 or h <= 0 or tile_size <= 0:
            raise ValueError('tilemap dimensions must be positive')
        self.w = w
        self.h = h
        self.tile_size = tile_size
        self.grid = [[None] * w for _ in range(h)]

    # -- painting ------------------------------------------------------------

    def set(self, x, y, color):
        """Set tile (x, y) to *color* (``None`` clears it)."""
        color = _validate_color(color)
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise IndexError('tile out of bounds: (%r, %r)' % (x, y))
        self.grid[y][x] = color
        return self

    def get(self, x, y):
        """Return the colour of tile (x, y) (``None`` if empty)."""
        if not (0 <= x < self.w and 0 <= y < self.h):
            raise IndexError('tile out of bounds: (%r, %r)' % (x, y))
        return self.grid[y][x]

    def fill(self, x0, y0, x1, y1, color):
        """Fill the inclusive corner rectangle (clamped to the map bounds)."""
        color = _validate_color(color)
        for y in range(max(0, min(y0, y1)), min(self.h, max(y0, y1) + 1)):
            row = self.grid[y]
            for x in range(max(0, min(x0, x1)), min(self.w, max(x0, x1) + 1)):
                row[x] = color
        return self

    def border(self, color):
        """Paint the perimeter tiles."""
        color = _validate_color(color)
        top = self.grid[0]
        bottom = self.grid[self.h - 1]
        for x in range(self.w):
            top[x] = color
            bottom[x] = color
        for y in range(self.h):
            self.grid[y][0] = color
            self.grid[y][self.w - 1] = color
        return self

    def from_heightmap(self, fn, water='#2a6fb0', sand='#d8c078',
                       grass='#3f9d4f', rock='#8a8a8a', snow='#e8e8e8'):
        """Paint every tile from ``fn(x, y)`` in [-1, 1].

        Bands: ``< -0.3`` water, ``< 0`` sand, ``< 0.5`` grass,
        ``< 0.8`` rock, otherwise snow.  Returns ``self``.
        """
        if not callable(fn):
            raise TypeError('from_heightmap expects a callable fn(x, y)')
        bands = [_validate_color(c) for c in (water, sand, grass, rock, snow)]
        for y in range(self.h):
            row = self.grid[y]
            for x in range(self.w):
                v = float(fn(x, y))
                if v < -0.3:
                    row[x] = bands[0]
                elif v < 0.0:
                    row[x] = bands[1]
                elif v < 0.5:
                    row[x] = bands[2]
                elif v < 0.8:
                    row[x] = bands[3]
                else:
                    row[x] = bands[4]
        return self

    # -- output --------------------------------------------------------------

    def to_svg(self, path):
        """Write one ``<rect>`` per filled tile; returns the path written."""
        ts = self.tile_size
        W = self.w * ts
        H = self.h * ts
        out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
               'viewBox="0 0 %d %d" shape-rendering="crispEdges">' % (W, H, W, H)]
        out.append('<rect x="0" y="0" width="%d" height="%d" fill="%s"/>'
                   % (W, H, DEFAULT_BG))
        for y in range(self.h):
            row = self.grid[y]
            for x in range(self.w):
                c = row[x]
                if c is None:
                    continue
                out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="%s"/>'
                           % (x * ts, y * ts, ts, ts, c))
        out.append('</svg>')
        path = os.fspath(path)
        _ensure_parent(path)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(out) + '\n')
        return path

    def to_png(self, path):
        """Rasterize the map; returns the path actually written.

        Uses Pillow when available (any extension; unrecognised extensions
        fall back to ``.png``), otherwise writes a binary PPM (P6).
        """
        ts = self.tile_size
        W = self.w * ts
        H = self.h * ts
        path = os.fspath(path)
        root, ext = os.path.splitext(path)
        if HAS_PIL:
            if ext.lower() in ('.png', '.ppm') and root:
                target = path
            else:
                target = (root + '.png') if root else 'tilemap.png'
            img = Image.new('RGB', (W, H), DEFAULT_BG)
            drw = ImageDraw.Draw(img)
            for y in range(self.h):
                row = self.grid[y]
                for x in range(self.w):
                    c = row[x]
                    if c is None:
                        continue
                    drw.rectangle([x * ts, y * ts, x * ts + ts - 1,
                                   y * ts + ts - 1], fill=_hex_rgb(c))
            _ensure_parent(target)
            img.save(target)
            return target
        if ext.lower() == '.ppm' and root:
            target = path
        else:
            target = (root + '.ppm') if root else 'tilemap.ppm'
        raw = bytearray(bytes(_hex_rgb(DEFAULT_BG)) * (W * H))
        for y in range(self.h):
            row = self.grid[y]
            for x in range(self.w):
                c = row[x]
                if c is None:
                    continue
                rgb = bytes(_hex_rgb(c)) * ts
                px0 = x * ts
                for py in range(y * ts, y * ts + ts):
                    start = (py * W + px0) * 3
                    raw[start:start + ts * 3] = rgb
        _ensure_parent(target)
        with open(target, 'wb') as fh:
            fh.write(b'P6\n%d %d\n255\n' % (W, H))
            fh.write(bytes(raw))
        return target

    # -- JSON round-trip -------------------------------------------------------

    def to_json(self, path):
        """Serialize the map to JSON; returns the path written."""
        payload = {
            'w': self.w,
            'h': self.h,
            'tile_size': self.tile_size,
            'tiles': [list(row) for row in self.grid],
        }
        path = os.fspath(path)
        _ensure_parent(path)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh)
        return path

    @classmethod
    def from_json(cls, path):
        """Rebuild a Tilemap from a file written by :meth:`to_json`."""
        with open(os.fspath(path), 'r', encoding='utf-8') as fh:
            payload = json.load(fh)
        tm = cls(int(payload['w']), int(payload['h']),
                 int(payload.get('tile_size', 32)))
        tiles = payload['tiles']
        if len(tiles) != tm.h or any(len(row) != tm.w for row in tiles):
            raise ValueError('corrupt tilemap json: grid shape mismatch')
        tm.grid = [[_validate_color(c) for c in row] for row in tiles]
        return tm
