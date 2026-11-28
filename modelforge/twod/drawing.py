"""Fluent 2D vector drawing with SVG serialization and PNG rasterization.

SVG is the canonical output: every element is serialized exactly, with
attribute values and text properly escaped.  PNG export (``save_png``)
requires Pillow and rasterizes the supported element subset:
rect/circle/ellipse/polygon/line/text plus a best-effort subset of path
commands (M/L/H/V/Z and endpoints of C/S/Q/T/A).
"""

import os
import re

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    Image = None
    ImageDraw = None
    HAS_PIL = False

__all__ = ['VectorDrawing']

_TOKEN_RE = re.compile(r'[A-Za-z]|[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?')
_CURVE_ARITY = {
    'C': 6, 'c': 6,
    'S': 4, 's': 4,
    'Q': 4, 'q': 4,
    'T': 2, 't': 2,
    'A': 7, 'a': 7,
}


def _num(value):
    """Format a number for SVG output (ints stay ints, floats use repr)."""
    f = float(value)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return repr(f)


def _esc_attr(value):
    return (str(value)
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;'))


def _esc_text(value):
    return (str(value)
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;'))


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _path_to_polylines(d):
    """Best-effort parse of an SVG path ``d`` into ``(points, closed)`` pairs.

    M/m/L/l/H/h/V/v/Z/z are followed exactly; C/S/Q/T/A curves contribute
    their endpoints only (straight chords), which is sufficient for a
    rasterized preview.  Malformed input is skipped, never raised.
    """
    tokens = _TOKEN_RE.findall(d)
    polylines = []
    cur = []
    closed = False
    x = y = 0.0
    sx = sy = 0.0
    cmd = None
    i = 0
    n = len(tokens)

    def flush():
        nonlocal cur, closed
        if len(cur) >= 2:
            polylines.append((cur, closed))
        cur = []
        closed = False

    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
            if cmd in ('Z', 'z'):
                if cur:
                    cur.append((sx, sy))
                closed = True
                flush()
                x, y = sx, sy
                cmd = None
                continue
        if cmd is None:
            i += 1  # stray number before any command: skip
            continue
        if cmd in ('M', 'm', 'L', 'l'):
            arity = 2
        elif cmd in ('H', 'h', 'V', 'v'):
            arity = 1
        else:
            arity = _CURVE_ARITY[cmd]
        if i + arity > n:
            break  # truncated argument list
        args = [float(t) for t in tokens[i:i + arity]]
        i += arity
        rel = cmd.islower()
        if cmd in ('M', 'm'):
            nx = x + args[0] if rel else args[0]
            ny = y + args[1] if rel else args[1]
            flush()
            cur = [(nx, ny)]
            x, y = nx, ny
            sx, sy = nx, ny
            cmd = 'L' if cmd == 'M' else 'l'  # implicit lineto after moveto
        elif cmd in ('L', 'l'):
            nx = x + args[0] if rel else args[0]
            ny = y + args[1] if rel else args[1]
            cur.append((nx, ny))
            x, y = nx, ny
        elif cmd in ('H', 'h'):
            nx = x + args[0] if rel else args[0]
            cur.append((nx, y))
            x = nx
        elif cmd in ('V', 'v'):
            ny = y + args[0] if rel else args[0]
            cur.append((x, ny))
            y = ny
        else:  # best-effort curve: keep the endpoint only
            ex = x + args[-2] if rel else args[-2]
            ey = y + args[-1] if rel else args[-1]
            cur.append((ex, ey))
            x, y = ex, ey
    flush()
    return polylines


class VectorDrawing(object):
    """Accumulates vector primitives and serializes them to SVG / PNG.

    All builder methods are fluent (they return ``self``) and elements are
    emitted in insertion order, after the background rectangle.
    """

    def __init__(self, width=800, height=600, bg='#101418'):
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError('drawing size must be positive')
        self.width = width
        self.height = height
        self.bg = bg
        self._items = []  # list of (tag, attrs dict, text-or-None)

    # -- fluent builders ----------------------------------------------------

    def _add(self, tag, attrs, text=None):
        self._items.append((tag, attrs, text))
        return self

    @staticmethod
    def _stroke_attrs(attrs, stroke, stroke_width):
        if stroke is not None:
            attrs['stroke'] = stroke
            try:
                attrs['stroke-width'] = max(0.0, float(stroke_width))
            except (TypeError, ValueError):
                attrs['stroke-width'] = 1.0

    def rect(self, x, y, w, h, fill='#ffffff', stroke=None, stroke_width=1, rx=0):
        attrs = {'x': x, 'y': y, 'width': w, 'height': h, 'fill': fill}
        if rx:
            attrs['rx'] = rx
        self._stroke_attrs(attrs, stroke, stroke_width)
        return self._add('rect', attrs)

    def circle(self, cx, cy, r, fill, stroke=None, stroke_width=1):
        attrs = {'cx': cx, 'cy': cy, 'r': r, 'fill': fill}
        self._stroke_attrs(attrs, stroke, stroke_width)
        return self._add('circle', attrs)

    def ellipse(self, cx, cy, rx, ry, fill, stroke=None, stroke_width=1):
        attrs = {'cx': cx, 'cy': cy, 'rx': rx, 'ry': ry, 'fill': fill}
        self._stroke_attrs(attrs, stroke, stroke_width)
        return self._add('ellipse', attrs)

    def polygon(self, points, fill, stroke=None, stroke_width=1):
        pts = [(float(p[0]), float(p[1])) for p in points]
        if len(pts) < 3:
            raise ValueError('polygon needs at least three points')
        attrs = {'points': pts, 'fill': fill}
        self._stroke_attrs(attrs, stroke, stroke_width)
        return self._add('polygon', attrs)

    def line(self, x1, y1, x2, y2, stroke='#ffffff', width=2):
        attrs = {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
        self._stroke_attrs(attrs, stroke, width)
        return self._add('line', attrs)

    def path(self, d, fill='none', stroke=None, width=1):
        if not isinstance(d, str) or not d.strip():
            raise ValueError('path data must be a non-empty string')
        attrs = {'d': d, 'fill': fill}
        self._stroke_attrs(attrs, stroke, width)
        return self._add('path', attrs)

    def text(self, x, y, s, size=24, fill='#ffffff', family='sans-serif',
             anchor='start', weight='normal'):
        attrs = {'x': x, 'y': y, 'font-size': size, 'fill': fill,
                 'font-family': family, 'text-anchor': anchor,
                 'font-weight': weight}
        return self._add('text', attrs, str(s))

    # -- output -------------------------------------------------------------

    def to_svg(self):
        """Serialize to an SVG document string (elements in insertion order)."""
        w, h = _num(self.width), _num(self.height)
        out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s" '
               'viewBox="0 0 %s %s">' % (w, h, w, h)]
        out.append('<rect x="0" y="0" width="%s" height="%s" fill="%s"/>'
                   % (w, h, _esc_attr(self.bg)))
        for tag, attrs, text in self._items:
            parts = [tag]
            for key, value in attrs.items():
                if key == 'points':
                    rendered = ' '.join(
                        '%s,%s' % (_num(px), _num(py)) for px, py in value)
                elif isinstance(value, bool):
                    rendered = _esc_attr(value)
                elif isinstance(value, (int, float)):
                    rendered = _num(value)
                else:
                    rendered = _esc_attr(value)
                parts.append('%s="%s"' % (key, rendered))
            if text is None:
                out.append('<%s/>' % ' '.join(parts))
            else:
                out.append('<%s>%s</%s>' % (' '.join(parts), _esc_text(text), tag))
        out.append('</svg>')
        return '\n'.join(out) + '\n'

    def save_svg(self, path):
        """Write the SVG document to *path*; returns the path written."""
        path = os.fspath(path)
        _ensure_parent(path)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(self.to_svg())
        return path

    def save_png(self, path, scale=1):
        """Rasterize to *path* (Pillow required); returns the path written.

        Rectangles, circles/ellipses, polygons, lines, text (Pillow's default
        font) and the straight-line subset of path commands are drawn in
        insertion order at ``scale`` times the SVG canvas size.
        """
        if not HAS_PIL:
            raise RuntimeError(
                'Pillow is not installed; PNG export unavailable - '
                'use save_svg() instead')
        scale = max(1, int(scale))
        s = float(scale)
        W = int(round(self.width * scale))
        H = int(round(self.height * scale))
        img = Image.new('RGB', (W, H), self.bg)
        drw = ImageDraw.Draw(img)
        for tag, attrs, text in self._items:
            fill = attrs.get('fill')
            has_fill = fill is not None and fill != 'none'
            stroke = attrs.get('stroke')
            sw = attrs.get('stroke-width')
            sw = 1 if sw is None else max(1, int(round(float(sw) * scale)))
            if tag == 'rect':
                x = attrs['x'] * s
                y = attrs['y'] * s
                box = [x, y, x + attrs['width'] * s, y + attrs['height'] * s]
                rx = attrs.get('rx', 0) or 0
                drawn = False
                if rx and hasattr(drw, 'rounded_rectangle'):
                    try:
                        drw.rounded_rectangle(
                            box, radius=rx * s,
                            fill=fill if has_fill else None,
                            outline=stroke, width=sw if stroke else 1)
                        drawn = True
                    except (ValueError, TypeError):
                        drawn = False
                if not drawn:
                    drw.rectangle(box, fill=fill if has_fill else None,
                                  outline=stroke, width=sw if stroke else 1)
            elif tag in ('circle', 'ellipse'):
                rx = attrs['r'] if tag == 'circle' else attrs['rx']
                ry = attrs['r'] if tag == 'circle' else attrs['ry']
                box = [(attrs['cx'] - rx) * s, (attrs['cy'] - ry) * s,
                       (attrs['cx'] + rx) * s, (attrs['cy'] + ry) * s]
                drw.ellipse(box, fill=fill if has_fill else None,
                            outline=stroke, width=sw if stroke else 1)
            elif tag == 'polygon':
                pts = [(px * s, py * s) for px, py in attrs['points']]
                try:
                    drw.polygon(pts, fill=fill if has_fill else None,
                                outline=stroke, width=sw if stroke else 1)
                except TypeError:  # older Pillow without polygon width
                    drw.polygon(pts, fill=fill if has_fill else None,
                                outline=stroke)
                    if stroke:
                        drw.line(pts + [pts[0]], fill=stroke, width=sw)
            elif tag == 'line':
                drw.line([(attrs['x1'] * s, attrs['y1'] * s),
                          (attrs['x2'] * s, attrs['y2'] * s)],
                         fill=stroke, width=sw)
            elif tag == 'path':
                for pts, closed in _path_to_polylines(attrs['d']):
                    pts_s = [(px * s, py * s) for px, py in pts]
                    if closed and has_fill and len(pts_s) >= 3:
                        drw.polygon(pts_s, fill=fill)
                    if stroke:
                        drw.line(pts_s, fill=stroke, width=sw)
            elif tag == 'text':
                drw.text((attrs['x'] * s, attrs['y'] * s), text,
                         fill=fill if has_fill else '#000000')
        path = os.fspath(path)
        root, ext = os.path.splitext(path)
        if ext.lower() in ('.png', '.ppm') and root:
            target = path
        else:
            target = (root + '.png') if root else 'drawing.png'
        _ensure_parent(target)
        img.save(target)
        return target
