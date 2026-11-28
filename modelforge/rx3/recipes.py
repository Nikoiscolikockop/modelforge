"""Ready-made RX3 asset recipes: a football player kit and a stadium banner.

Everything is rendered in pure Python: geometry comes from the ModelForge
core primitives/curves, head and skin/jersey textures come from
``modelforge.detail``, and the number/text decals are rasterized from the
built-in 5x7 blocky bitmap font below.
"""

import inspect

from modelforge.core import primitives
from modelforge.core.curves import lathe
from modelforge.core.mesh import merge_meshes
from modelforge.detail.head import make_head
from modelforge.detail.textures import hex_to_rgb, jersey_texture, skin_texture

from .package import RX3Package


def _merge(meshes):
    """Merge a list of meshes via the core ``merge_meshes``.

    The core accepts either ``merge_meshes([m1, m2, ...])`` or
    ``merge_meshes(m1, m2, ...)`` depending on version; introspect the
    signature once and call accordingly.
    """
    meshes = list(meshes)
    try:
        varargs = any(
            param.kind == inspect.Parameter.VAR_POSITIONAL
            for param in inspect.signature(merge_meshes).parameters.values())
    except (TypeError, ValueError):
        varargs = None
    if varargs:
        return merge_meshes(*meshes)
    if varargs is not None:
        return merge_meshes(meshes)
    # Introspection unavailable: try list style, then varargs.
    try:
        return merge_meshes(meshes)
    except TypeError:
        return merge_meshes(*meshes)

# ----------------------------------------------------------------------
# 5x7 blocky bitmap font (each glyph: 7 strings of 5 chars, '#' = ink)
# ----------------------------------------------------------------------
_DIGIT_PATTERNS = {
    '0': ('.###.',
          '#...#',
          '#..##',
          '#.#.#',
          '##..#',
          '#...#',
          '.###.'),
    '1': ('..#..',
          '.##..',
          '..#..',
          '..#..',
          '..#..',
          '..#..',
          '.###.'),
    '2': ('.###.',
          '#...#',
          '....#',
          '...#.',
          '..#..',
          '.#...',
          '#####'),
    '3': ('#####',
          '...#.',
          '..#..',
          '...#.',
          '....#',
          '#...#',
          '.###.'),
    '4': ('...#.',
          '..##.',
          '.#.#.',
          '#..#.',
          '#####',
          '...#.',
          '...#.'),
    '5': ('#####',
          '#....',
          '####.',
          '....#',
          '....#',
          '#...#',
          '.###.'),
    '6': ('..##.',
          '.#...',
          '#....',
          '####.',
          '#...#',
          '#...#',
          '.###.'),
    '7': ('#####',
          '....#',
          '...#.',
          '..#..',
          '.#...',
          '.#...',
          '.#...'),
    '8': ('.###.',
          '#...#',
          '#...#',
          '.###.',
          '#...#',
          '#...#',
          '.###.'),
    '9': ('.###.',
          '#...#',
          '#...#',
          '.####',
          '....#',
          '...#.',
          '.##..'),
}

_LETTER_PATTERNS = {
    'A': ('.###.',
          '#...#',
          '#...#',
          '#####',
          '#...#',
          '#...#',
          '#...#'),
    'B': ('####.',
          '#...#',
          '#...#',
          '####.',
          '#...#',
          '#...#',
          '####.'),
    'C': ('.###.',
          '#...#',
          '#....',
          '#....',
          '#....',
          '#...#',
          '.###.'),
    'D': ('####.',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '####.'),
    'E': ('#####',
          '#....',
          '#....',
          '####.',
          '#....',
          '#....',
          '#####'),
    'F': ('#####',
          '#....',
          '#....',
          '####.',
          '#....',
          '#....',
          '#....'),
    'G': ('.###.',
          '#...#',
          '#....',
          '#.###',
          '#...#',
          '#...#',
          '.###.'),
    'H': ('#...#',
          '#...#',
          '#...#',
          '#####',
          '#...#',
          '#...#',
          '#...#'),
    'I': ('#####',
          '..#..',
          '..#..',
          '..#..',
          '..#..',
          '..#..',
          '#####'),
    'J': ('..###',
          '...#.',
          '...#.',
          '...#.',
          '...#.',
          '#..#.',
          '.##..'),
    'K': ('#...#',
          '#..#.',
          '#.#..',
          '##...',
          '#.#..',
          '#..#.',
          '#...#'),
    'L': ('#....',
          '#....',
          '#....',
          '#....',
          '#....',
          '#....',
          '#####'),
    'M': ('#...#',
          '##.##',
          '#.#.#',
          '#...#',
          '#...#',
          '#...#',
          '#...#'),
    'N': ('#...#',
          '##..#',
          '#.#.#',
          '#..##',
          '#...#',
          '#...#',
          '#...#'),
    'O': ('.###.',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '.###.'),
    'P': ('####.',
          '#...#',
          '#...#',
          '####.',
          '#....',
          '#....',
          '#....'),
    'Q': ('.###.',
          '#...#',
          '#...#',
          '#...#',
          '#.#.#',
          '#..#.',
          '.##.#'),
    'R': ('####.',
          '#...#',
          '#...#',
          '####.',
          '#.#..',
          '#..#.',
          '#...#'),
    'S': ('.####',
          '#....',
          '#....',
          '.###.',
          '....#',
          '....#',
          '####.'),
    'T': ('#####',
          '..#..',
          '..#..',
          '..#..',
          '..#..',
          '..#..',
          '..#..'),
    'U': ('#...#',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '.###.'),
    'V': ('#...#',
          '#...#',
          '#...#',
          '#...#',
          '#...#',
          '.#.#.',
          '..#..'),
    'W': ('#...#',
          '#...#',
          '#...#',
          '#.#.#',
          '#.#.#',
          '##.##',
          '#...#'),
    'X': ('#...#',
          '#...#',
          '.#.#.',
          '..#..',
          '.#.#.',
          '#...#',
          '#...#'),
    'Y': ('#...#',
          '#...#',
          '.#.#.',
          '..#..',
          '..#..',
          '..#..',
          '..#..'),
    'Z': ('#####',
          '....#',
          '...#.',
          '..#..',
          '.#...',
          '#....',
          '#####'),
}

_SPACE_PATTERN = ('.....',
                  '.....',
                  '.....',
                  '.....',
                  '.....',
                  '.....',
                  '.....')

# Complete alphabet: A-Z, 0-9 and space.
ALPHABET = dict(_LETTER_PATTERNS)
ALPHABET.update(_DIGIT_PATTERNS)
ALPHABET[' '] = _SPACE_PATTERN

# Full digit patterns exposed separately (subset view of the same font).
DIGITS = {ch: _DIGIT_PATTERNS[ch] for ch in '0123456789'}


def _fill_block(rows, x0, y0, w, h, color, width, height):
    """Fill a ``w x h`` block (clipped to the canvas) with ``color``."""
    for y in range(max(0, y0), min(height, y0 + h)):
        row = rows[y]
        for x in range(max(0, x0), min(width, x0 + w)):
            row[x] = color


def _draw_glyph_rows(rows, text, x0, y0, cell, fg, width, height):
    """Draw ``text`` with the 5x7 font starting at pixel (x0, y0).

    Each glyph is 5 cells wide and 7 cells tall; the per-character advance is
    6 cells (5 + one blank spacing column).  Out-of-canvas pixels are clipped.
    """
    for ci, ch in enumerate(text):
        pattern = ALPHABET.get(ch)
        if pattern is None:
            pattern = _SPACE_PATTERN
        gx = x0 + ci * 6 * cell
        for ry, row_pattern in enumerate(pattern):
            for rx, ink in enumerate(row_pattern):
                if ink != '#':
                    continue
                _fill_block(rows, gx + rx * cell, y0 + ry * cell,
                            cell, cell, fg, width, height)


def _number_decal_rows(width, height, text, cell=30):
    """White decal with a black blocky number, centered on the canvas."""
    bg = (255, 255, 255)
    fg = (0, 0, 0)
    rows = [[bg for _ in range(width)] for _ in range(height)]
    chars = ''.join(ch if ch in DIGITS else ' ' for ch in str(text))
    if not chars.strip():
        return rows
    total_w = (len(chars) * 6 - 1) * cell
    glyph_h = 7 * cell
    x0 = (width - total_w) // 2
    y0 = (height - glyph_h) // 2
    _draw_glyph_rows(rows, chars, x0, y0, cell, fg, width, height)
    return rows


def _solid_rows(width, height, color):
    """Uniform ``(r, g, b)`` rows of the given color."""
    rows = []
    for _y in range(height):
        rows.append([tuple(color) for _ in range(width)])
    return rows


def _text_texture_rows(width, height, text, bg_rgb, fg_rgb, cell=8):
    """Texture rows with ``text`` rendered centered using the 5x7 font."""
    rows = _solid_rows(width, height, bg_rgb)
    chars = ''.join(ch if ch in ALPHABET else ' ' for ch in text.upper())
    stripped = chars.strip()
    if not stripped:
        return rows
    # Skip leading/trailing spaces from centering math.
    total_w = (len(stripped) * 6 - 1) * cell
    glyph_h = 7 * cell
    if total_w <= 0:
        return rows
    x0 = (width - total_w) // 2
    if x0 < 0:
        x0 = 0  # over-long text simply clips on the right
    y0 = (height - glyph_h) // 2
    if y0 < 0:
        y0 = 0
    _draw_glyph_rows(rows, stripped, x0, y0, cell, fg_rgb, width, height)
    return rows


# ----------------------------------------------------------------------
# recipes
# ----------------------------------------------------------------------
def make_player_kit(name='player', jersey_color='#d00000',
                    shorts_color='#ffffff', skin_tone='#e8b08c',
                    sock_color='#ffffff', number=9, seed=1):
    """Build a complete RX3 package with a low-poly football player.

    The player is grouped into four meshes (``head``, ``body``, ``shorts``,
    ``legs``) with matching materials, plus four textures (``skin``,
    ``jersey``, ``number``, ``sock``).  All geometry/texture parameters are
    pure Python and deterministic for a given ``seed``.
    """
    # -- head (from modelforge.detail, scaled + placed on the neck) -----
    head = make_head(style='stylized', seed=seed)
    head.scale(0.45, 0.45, 0.45)
    head.translate(0.0, 1.62, 0.0)

    # -- torso via lathe ------------------------------------------------
    torso = lathe([(0.16, 0.0), (0.30, 0.15), (0.32, 0.35), (0.30, 0.55),
                   (0.24, 0.62)], 24)
    torso.translate(0.0, 0.95, 0.0)

    # -- arms + hands ----------------------------------------------------
    arm_left = primitives.cylinder(r=0.07, h=0.5, seg=12)
    arm_left.rotate_z(0.15)
    arm_left.translate(0.38, 1.25, 0.0)
    arm_right = primitives.cylinder(r=0.07, h=0.5, seg=12)
    arm_right.rotate_z(-0.15)
    arm_right.translate(-0.38, 1.25, 0.0)
    hand_left = primitives.sphere(r=0.06, seg=12, rings=8)
    hand_left.translate(0.44, 0.98, 0.0)
    hand_right = primitives.sphere(r=0.06, seg=12, rings=8)
    hand_right.translate(-0.44, 0.98, 0.0)
    body = _merge([torso, arm_left, arm_right, hand_left, hand_right])

    # -- shorts ----------------------------------------------------------
    shorts = lathe([(0.30, 0.0), (0.31, 0.18), (0.29, 0.35)], 24)
    shorts.translate(0.0, 0.72, 0.0)

    # -- legs + socks + boots ---------------------------------------------
    leg_left = primitives.cylinder(r=0.08, h=0.55, seg=12)
    leg_left.translate(0.15, 0.28, 0.0)
    leg_right = primitives.cylinder(r=0.08, h=0.55, seg=12)
    leg_right.translate(-0.15, 0.28, 0.0)
    sock_left = primitives.cylinder(r=0.085, h=0.18, seg=12)
    sock_left.translate(0.15, 0.09, 0.0)
    sock_right = primitives.cylinder(r=0.085, h=0.18, seg=12)
    sock_right.translate(-0.15, 0.09, 0.0)
    boot_left = primitives.cube(1.0)
    boot_left.scale(0.18, 0.1, 0.3)
    boot_left.translate(0.15, 0.03, 0.08)
    boot_right = primitives.cube(1.0)
    boot_right.scale(0.18, 0.1, 0.3)
    boot_right.translate(-0.15, 0.03, 0.08)
    legs = _merge([leg_left, leg_right, sock_left, sock_right,
                   boot_left, boot_right])

    # -- package ----------------------------------------------------------
    pkg = RX3Package(name=name)
    pkg.add_material('head_mat', base_color=skin_tone, roughness=0.65,
                     metalness=0.0)
    pkg.add_material('jersey_mat', base_color=jersey_color, roughness=0.85,
                     metalness=0.0)
    pkg.add_material('shorts_mat', base_color=shorts_color, roughness=0.8,
                     metalness=0.0)
    pkg.add_material('sock_mat', base_color=sock_color, roughness=0.9,
                     metalness=0.0)

    pkg.add_mesh('head', head, material='head_mat')
    pkg.add_mesh('body', body, material='jersey_mat')
    pkg.add_mesh('shorts', shorts, material='shorts_mat')
    pkg.add_mesh('legs', legs, material='sock_mat')

    skin_w, skin_h, skin_rows = skin_texture(256, hex_to_rgb(skin_tone))
    pkg.add_texture('skin', skin_rows, skin_w, skin_h)
    jersey_w, jersey_h, jersey_rows = jersey_texture(256, jersey_color,
                                                     '#ffffff')
    pkg.add_texture('jersey', jersey_rows, jersey_w, jersey_h)
    number_rows = _number_decal_rows(256, 256, str(int(number)), cell=30)
    pkg.add_texture('number', number_rows, 256, 256)
    sock_rgb = hex_to_rgb(sock_color)
    pkg.add_texture('sock', _solid_rows(64, 64, sock_rgb), 64, 64)
    return pkg


def make_stadium_banner(text='MODELFORGE', bg='#0a3d91', fg='#ffffff',
                        width=512, height=128):
    """Build an RX3 package containing a stadium banner mesh plus a texture
    with the requested text rendered in the blocky 5x7 font (cell = 8 px)."""
    banner = primitives.cube(1.0)
    banner.scale(4.0, 0.2, 1.0)
    banner.solidify(0.02)
    pkg = RX3Package(name='banner')
    pkg.add_material('banner_mat', base_color=bg, roughness=0.6,
                     metalness=0.0)
    pkg.add_mesh('banner', banner, material='banner_mat')
    bg_rgb = hex_to_rgb(bg)
    fg_rgb = hex_to_rgb(fg)
    rows = _text_texture_rows(width, height, text, bg_rgb, fg_rgb, cell=8)
    pkg.add_texture('banner', rows, width, height)
    return pkg
