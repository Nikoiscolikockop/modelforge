"""Pixel sprites: RGBA pixel grid, algorithmic characters, sheets, PNG out."""

import os
from math import ceil

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

__all__ = ['Sprite', 'make_character_sprite', 'export_png', 'export_sprite_png',
           'sprite_sheet']

DEFAULT_PALETTE = {
    'skin': '#e8b08c',
    'hair': '#3a2a1a',
    'shirt': '#d00000',
    'pants': '#22335a',
    'shoes': '#111111',
    'eye': '#1a1a1a',
}

_MASTER = 16  # canonical character layout size


def _parse_color(color):
    """Normalize '#rrggbb', '#rrggbbaa', (r,g,b) or (r,g,b,a) to RGBA ints."""
    if isinstance(color, str):
        s = color.strip()
        if s.startswith('#'):
            s = s[1:]
        if len(s) == 6:
            v = int(s, 16)
            return ((v >> 16) & 255, (v >> 8) & 255, v & 255, 255)
        if len(s) == 8:
            v = int(s, 16)
            return ((v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255, v & 255)
        raise ValueError(
            "color string must be '#rrggbb' or '#rrggbbaa', got %r" % (color,))
    if isinstance(color, (tuple, list)):
        if len(color) == 3:
            r, g, b = (int(c) for c in color)
            return (r, g, b, 255)
        if len(color) == 4:
            r, g, b, a = (int(c) for c in color)
            return (r, g, b, a)
        raise ValueError('color tuple must have 3 or 4 components, got %r'
                         % (color,))
    raise TypeError('color must be a string or tuple, got %r' % (color,))


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


class Sprite(object):
    """A width x height grid of ``(r, g, b, a)`` pixels, transparent by default.

    Out-of-bounds writes (``set_px``/``fill_rect``/``draw_circle``) are
    clipped silently; ``get_px`` raises ``IndexError`` for out-of-bounds
    reads.
    """

    def __init__(self, width=16, height=16):
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError('sprite size must be positive')
        self.width = width
        self.height = height
        self._px = [[(0, 0, 0, 0)] * width for _ in range(height)]

    def set_px(self, x, y, color):
        """Set the pixel at (x, y); accepts '#rrggbb' or an RGB(A) tuple."""
        c = _parse_color(color)
        if 0 <= x < self.width and 0 <= y < self.height:
            self._px[y][x] = c
        return self

    def get_px(self, x, y):
        """Return the ``(r, g, b, a)`` tuple at (x, y)."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError('pixel out of bounds: (%r, %r)' % (x, y))
        return self._px[y][x]

    def fill_rect(self, x, y, w, h, color):
        """Fill the rectangle with top-left (x, y) and size (w, h)."""
        c = _parse_color(color)
        for yy in range(max(0, y), min(self.height, y + max(0, h))):
            row = self._px[yy]
            for xx in range(max(0, x), min(self.width, x + max(0, w))):
                row[xx] = c
        return self

    def draw_circle(self, cx, cy, r, color):
        """Draw a filled circle centred at (cx, cy) with radius r."""
        c = _parse_color(color)
        r = float(r)
        r2 = r * r
        for yy in range(max(0, int(cy - r)), min(self.height, int(cy + r) + 1)):
            for xx in range(max(0, int(cx - r)), min(self.width, int(cx + r) + 1)):
                dx = xx - cx
                dy = yy - cy
                if dx * dx + dy * dy <= r2:
                    self._px[yy][xx] = c
        return self

    def to_rows(self):
        """Return the pixel grid as a list of rows of (r, g, b, a) tuples."""
        return [[self._px[y][x] for x in range(self.width)]
                for y in range(self.height)]

    def blit(self, other, ox=0, oy=0):
        """Copy every pixel of *other* onto this sprite at offset (ox, oy)."""
        if not isinstance(other, Sprite):
            raise TypeError('blit expects a Sprite, got %r' % (other,))
        for yy in range(other.height):
            ty = oy + yy
            if not (0 <= ty < self.height):
                continue
            dst_row = self._px[ty]
            src_row = other._px[yy]
            for xx in range(other.width):
                tx = ox + xx
                if 0 <= tx < self.width:
                    dst_row[tx] = src_row[xx]
        return self


def _draw_character(sp, pal, style):
    """Paint a 16x16 algorithmic pixel character onto *sp*.

    side  -- profile view facing +x (single eye, nose bump, stride stance)
    front -- facing the viewer (two eyes, mouth, arms at the sides)
    top   -- seen from above (hair disc, shoulders, arms out, feet ahead)
    """
    skin = pal['skin']
    hair = pal['hair']
    shirt = pal['shirt']
    pants = pal['pants']
    shoes = pal['shoes']
    eye = pal['eye']

    if style == 'side':
        # head (facing +x)
        sp.fill_rect(4, 0, 7, 1, hair)   # crown
        sp.fill_rect(3, 1, 9, 1, hair)   # upper head
        sp.fill_rect(3, 2, 4, 4, hair)   # back of head
        sp.fill_rect(7, 2, 5, 1, hair)   # fringe over the forehead
        sp.fill_rect(7, 3, 5, 3, skin)   # face
        sp.fill_rect(7, 6, 4, 1, skin)   # jaw
        sp.set_px(10, 4, eye)            # eye
        sp.set_px(12, 5, skin)           # nose profile
        # torso
        sp.fill_rect(7, 7, 3, 1, skin)   # neck
        sp.fill_rect(5, 8, 6, 4, shirt)
        sp.set_px(10, 10, skin)          # hand at the front edge
        sp.set_px(10, 11, skin)
        # legs (stride) + shoes pointing +x
        sp.fill_rect(6, 12, 2, 2, pants)
        sp.fill_rect(9, 12, 2, 2, pants)
        sp.fill_rect(6, 14, 3, 2, shoes)
        sp.fill_rect(9, 14, 3, 2, shoes)
    elif style == 'front':
        # head (facing the viewer)
        sp.fill_rect(5, 0, 6, 1, hair)   # crown
        sp.fill_rect(4, 1, 8, 2, hair)   # upper head
        sp.fill_rect(4, 3, 8, 1, hair)   # fringe
        sp.fill_rect(4, 4, 8, 3, skin)   # face
        sp.set_px(6, 5, eye)             # left eye
        sp.set_px(9, 5, eye)             # right eye
        sp.fill_rect(7, 6, 2, 1, eye)    # mouth
        # torso
        sp.fill_rect(7, 7, 2, 1, skin)   # neck
        sp.fill_rect(4, 8, 8, 4, shirt)
        sp.fill_rect(3, 8, 1, 2, shirt)  # left sleeve
        sp.set_px(3, 10, skin)           # left hand
        sp.fill_rect(12, 8, 1, 2, shirt)  # right sleeve
        sp.set_px(12, 10, skin)          # right hand
        # legs + shoes
        sp.fill_rect(5, 12, 2, 2, pants)
        sp.fill_rect(9, 12, 2, 2, pants)
        sp.fill_rect(5, 14, 2, 2, shoes)
        sp.fill_rect(9, 14, 2, 2, shoes)
    else:  # 'top'
        # head seen from above
        sp.draw_circle(7.5, 4.5, 3.7, hair)
        # shoulders + arms out to the sides
        sp.fill_rect(4, 8, 8, 3, shirt)
        sp.fill_rect(2, 8, 2, 3, shirt)
        sp.set_px(2, 11, skin)           # left hand (forward)
        sp.fill_rect(12, 8, 2, 3, shirt)
        sp.set_px(13, 11, skin)          # right hand (forward)
        # body + feet ahead
        sp.fill_rect(6, 11, 4, 2, pants)
        sp.fill_rect(5, 13, 2, 2, shoes)
        sp.fill_rect(9, 13, 2, 2, shoes)
    return sp


def make_character_sprite(palette=None, style='side', size=16):
    """Build an algorithmic pixel character as a :class:`Sprite`.

    palette:
        Optional dict overriding :data:`DEFAULT_PALETTE` keys
        (skin/hair/shirt/pants/shoes/eye); unknown keys raise ``ValueError``.
    style:
        ``'side'``, ``'front'`` or ``'top'`` -- each produces a genuinely
        different layout.
    size:
        Output edge length.  The canonical 16x16 layout is nearest-neighbour
        upscaled for larger sizes; ``size < 16`` raises ``ValueError``.
    """
    pal = dict(DEFAULT_PALETTE)
    if palette is not None:
        unknown = set(palette) - set(DEFAULT_PALETTE)
        if unknown:
            raise ValueError('unknown palette keys: %s'
                             % ', '.join(sorted(map(repr, unknown))))
        pal.update(palette)
    style = str(style).lower()
    if style not in ('side', 'front', 'top'):
        raise ValueError("style must be 'side', 'front' or 'top', got %r"
                         % (style,))
    size = int(size)
    if size < _MASTER:
        raise ValueError('size must be >= %d, got %d' % (_MASTER, size))
    master = Sprite(_MASTER, _MASTER)
    _draw_character(master, pal, style)
    if size == _MASTER:
        return master
    out = Sprite(size, size)
    for y in range(size):
        sy = y * _MASTER // size
        src_row = master._px[sy]
        for x in range(size):
            out._px[y][x] = src_row[x * _MASTER // size]
    return out


def export_png(sprite, path, scale=4):
    """Write *sprite* to *path*; returns the path actually written.

    With Pillow available the PNG keeps its alpha channel; without it a
    binary PPM (P6) is written with transparent pixels flattened onto
    white.  Unrecognised extensions fall back to ``.png`` (or ``.ppm`` when
    Pillow is missing).
    """
    if not isinstance(sprite, Sprite):
        raise TypeError('export_png expects a Sprite, got %r' % (sprite,))
    scale = max(1, int(scale))
    w = sprite.width * scale
    h = sprite.height * scale
    rows = sprite.to_rows()
    path = os.fspath(path)
    root, ext = os.path.splitext(path)
    if HAS_PIL:
        if ext.lower() in ('.png', '.ppm') and root:
            target = path
        else:
            target = (root + '.png') if root else 'sprite.png'
        img = Image.new('RGBA', (w, h))
        data = []
        for y in range(h):
            src = rows[y // scale]
            for x in range(w):
                data.append(src[x // scale])
        img.putdata(data)
        if target.lower().endswith('.ppm'):
            flat = Image.new('RGB', (w, h), (255, 255, 255))
            flat.paste(img, mask=img.split()[3])
            flat.save(target)
        else:
            img.save(target)
        return target
    if ext.lower() == '.ppm' and root:
        target = path
    else:
        target = (root + '.ppm') if root else 'sprite.ppm'
    raw = bytearray(w * h * 3)
    i = 0
    for y in range(h):
        src = rows[y // scale]
        for x in range(w):
            r, g, b, a = src[x // scale]
            f = a / 255.0
            raw[i] = int(r * f + 255 * (1 - f) + 0.5)
            raw[i + 1] = int(g * f + 255 * (1 - f) + 0.5)
            raw[i + 2] = int(b * f + 255 * (1 - f) + 0.5)
            i += 3
    _ensure_parent(target)
    with open(target, 'wb') as fh:
        fh.write(b'P6\n%d %d\n255\n' % (w, h))
        fh.write(bytes(raw))
    return target


# Alias so both module-level names work: export_png (definition) and the
# package-level export_sprite_png.
export_sprite_png = export_png


def sprite_sheet(sprites, columns):
    """Lay *sprites* out on a grid with *columns* columns; returns a Sprite.

    All sprites must share one size.  The sheet is ``columns * w`` wide and
    ``ceil(len(sprites) / columns) * h`` tall; sprites are pasted row by
    row, left to right.
    """
    sprites = list(sprites)
    if not sprites:
        raise ValueError('sprite_sheet needs at least one sprite')
    columns = int(columns)
    if columns < 1:
        raise ValueError('columns must be >= 1')
    w0, h0 = sprites[0].width, sprites[0].height
    for s in sprites:
        if s.width != w0 or s.height != h0:
            raise ValueError('all sprites must share one size')
    rows = int(ceil(len(sprites) / float(columns)))
    sheet = Sprite(columns * w0, rows * h0)
    for i, s in enumerate(sprites):
        sheet.blit(s, (i % columns) * w0, (i // columns) * h0)
    return sheet
