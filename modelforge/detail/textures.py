"""Procedural texture generators producing rows of (r, g, b) pixels.

Every generator is deterministic (the noise fields use fixed offsets into
the core simplex/fbm implementation) and returns ``(w, h, rows)`` where
``rows[y][x]`` is an ``(r, g, b)`` int tuple with channels in 0..255.

Pillow is an optional dependency used only by :func:`rows_to_png`; without
it a binary PPM (P6) file is written instead.
"""

import os
from math import atan2, cos, sin, sqrt

from modelforge.core import noise

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

__all__ = [
    'hex_to_rgb',
    'skin_texture',
    'iris_texture',
    'jersey_texture',
    'rows_to_png',
]


def _clamp8(value):
    """Clamp *value* to an int in 0..255."""
    v = int(round(value))
    if v < 0:
        return 0
    if v > 255:
        return 255
    return v


def hex_to_rgb(hex_color):
    """Convert ``'#rrggbb'`` (or bare ``'rrggbb'``, any case) to (r, g, b)."""
    if not isinstance(hex_color, str):
        raise TypeError('hex_color must be a string')
    s = hex_color.strip()
    if s.startswith('#'):
        s = s[1:]
    if len(s) != 6:
        raise ValueError("expected '#rrggbb', got %r" % (hex_color,))
    try:
        value = int(s, 16)
    except ValueError:
        raise ValueError("expected '#rrggbb', got %r" % (hex_color,))
    return ((value >> 16) & 255, (value >> 8) & 255, value & 255)


def skin_texture(size=256, tone=(224, 172, 140)):
    """Skin: base *tone* plus fbm blotches and pore noise within +-10.

    Two deterministic noise layers are combined: a low-frequency mottling
    (+-6) and a high-frequency pore grain (+-4), so the total deviation from
    the base tone stays inside +-10 intensity.  Returns (w, h, rows).
    """
    size = int(size)
    if size <= 0:
        raise ValueError('size must be positive')
    tr, tg, tb = (int(c) for c in tone)
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            blotch = noise.fbm2(x * 0.045 + 13.1, y * 0.045 + 7.7, 3)
            pore = noise.fbm2(x * 0.55 + 101.3, y * 0.55 + 41.9, 2)
            d = blotch * 6.0 + pore * 4.0  # bounded to +-10
            row.append((_clamp8(tr + d), _clamp8(tg + d), _clamp8(tb + d)))
        rows.append(row)
    return size, size, rows


def iris_texture(size=128, color=(60, 120, 200)):
    """Radial iris: black pupil, streaked iris ring, white sclera outside.

    Normalised radius *r* (0 at the centre, 1 at the image edge midpoint):
    ``r < 0.2`` pupil (black), ``0.2..0.85`` iris ring coloured from *color*
    with radial streak noise plus limbal darkening toward the outer edge,
    beyond that white sclera.  Returns (w, h, rows).
    """
    size = int(size)
    if size <= 0:
        raise ValueError('size must be positive')
    cr, cg, cb = (int(c) for c in color)
    centre = (size - 1) / 2.0
    half = size / 2.0
    black = (0, 0, 0)
    white = (255, 255, 255)
    rows = []
    for y in range(size):
        dy = (y - centre) / half
        row = []
        for x in range(size):
            dx = (x - centre) / half
            r = sqrt(dx * dx + dy * dy)
            if r < 0.2:
                row.append(black)  # pupil
            elif r <= 0.85:
                ang = atan2(dy, dx)
                streak = noise.fbm2(cos(ang) * 6.0 + 3.7, sin(ang) * 6.0 + 9.2, 3)
                rings = noise.fbm2(r * 9.0 + 21.4, r * 4.0 - 5.8, 2)
                f = 0.72 + 0.28 * (0.65 * streak + 0.35 * rings)
                f *= 1.0 - 0.35 * max(0.0, (r - 0.62) / 0.23)  # limbal ring
                row.append((_clamp8(cr * f), _clamp8(cg * f), _clamp8(cb * f)))
            else:
                row.append(white)  # sclera
        rows.append(row)
    return size, size, rows


def jersey_texture(size=256, primary='#d00000', secondary='#ffffff'):
    """Knit jersey: horizontal primary/secondary stripes with fabric noise.

    Eight stripes alternate *primary* / *secondary*; every pixel carries
    deterministic fabric fuzz (+-6 from fbm) and a thread-weave component
    (+-2 on a 4px diagonal rhythm).  Returns (w, h, rows).
    """
    size = int(size)
    if size <= 0:
        raise ValueError('size must be positive')
    col_a = hex_to_rgb(primary)
    col_b = hex_to_rgb(secondary)
    stripe = max(1, size // 8)
    rows = []
    for y in range(size):
        base = col_a if (y // stripe) % 2 == 0 else col_b
        row = []
        for x in range(size):
            fuzz = noise.fbm2(x * 0.35 + 57.3, y * 0.35 + 91.1, 2)
            weave = 2.0 if (x + y) % 4 < 2 else -2.0
            d = fuzz * 6.0 + weave
            row.append((_clamp8(base[0] + d), _clamp8(base[1] + d),
                        _clamp8(base[2] + d)))
        rows.append(row)
    return size, size, rows


def rows_to_png(path, w, h, rows):
    """Write pixel *rows* to *path*; returns the path actually written.

    With Pillow available the image is written through
    ``Image.frombytes('RGB', ...)``; without it a binary PPM (P6) file is
    written to the same basename with a ``.ppm`` extension.  When *path*
    carries no recognised image extension, ``.png`` is appended.
    """
    w = int(w)
    h = int(h)
    if w <= 0 or h <= 0:
        raise ValueError('image size must be positive')
    if len(rows) != h:
        raise ValueError('rows has %d entries, expected %d' % (len(rows), h))
    raw = bytearray(w * h * 3)
    i = 0
    for row in rows:
        if len(row) != w:
            raise ValueError('row width mismatch: %d, expected %d' % (len(row), w))
        for (r, g, b) in row:
            raw[i] = _clamp8(r)
            raw[i + 1] = _clamp8(g)
            raw[i + 2] = _clamp8(b)
            i += 3
    path = os.fspath(path)
    root, ext = os.path.splitext(path)
    if HAS_PIL:
        if ext.lower() in ('.png', '.ppm') and root:
            target = path
        else:
            target = (root + '.png') if root else 'image.png'
        Image.frombytes('RGB', (w, h), bytes(raw)).save(target)
        return target
    if ext.lower() == '.ppm' and root:
        target = path
    else:
        target = (root + '.ppm') if root else 'image.ppm'
    with open(target, 'wb') as fh:
        fh.write(b'P6\n%d %d\n255\n' % (w, h))
        fh.write(bytes(raw))
    return target
