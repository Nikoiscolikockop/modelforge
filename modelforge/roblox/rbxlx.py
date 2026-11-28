"""Roblox ``.rbxlx`` place file generation for ModelForge.

Builds a well-formed Roblox XML place document from simple Python
records: parts, spawn locations, point lights, scripts and screen GUIs
(see :mod:`modelforge.roblox.ui`).  Pure standard library.
"""

import math
import os
import xml.sax.saxutils as _sax

__all__ = ['RobloxPlace']

MATERIAL_TOKENS = {
    'plastic': 256,
    'smoothplastic': 272,
    'neon': 288,
    'wood': 512,
    'woodplanks': 513,
    'metal': 1088,
    'concrete': 816,
    'grass': 1280,
}

SHAPE_TOKENS = {
    'ball': 0,
    'block': 1,
    'cylinder': 2,
    'wedge': 3,
}

DEFAULT_COLOR = (163, 163, 163)  # '#a3a3a3'


def _parse_color(color):
    """Normalize '#rrggbb' or (r, g, b) into 0-255 int channels."""
    if color is None:
        return DEFAULT_COLOR
    if isinstance(color, str):
        text = color.strip().lstrip('#')
        if len(text) == 3:
            text = ''.join(ch * 2 for ch in text)
        if len(text) != 6:
            raise ValueError('invalid hex color: %r' % (color,))
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    channels = tuple(color)
    if len(channels) != 3:
        raise ValueError('color tuple must have 3 channels, got %r' % (color,))

    def _channel(value):
        value = float(value)
        if value <= 1.0:
            value *= 255.0
        return max(0, min(255, int(round(value))))

    return (_channel(channels[0]), _channel(channels[1]),
            _channel(channels[2]))


def _color3uint8(rgb):
    r, g, b = rgb
    return 0xFF000000 | (r << 16) | (g << 8) | b


def _material_token(material):
    key = str(material).lower().replace('_', '').replace(' ', '')
    if key not in MATERIAL_TOKENS:
        raise ValueError('unknown material %r; choose from %s'
                         % (material, ', '.join(sorted(MATERIAL_TOKENS))))
    return MATERIAL_TOKENS[key]


def _shape_token(shape):
    key = str(shape).lower().replace('_', '').replace(' ', '')
    if key not in SHAPE_TOKENS:
        raise ValueError('unknown shape %r; choose from %s'
                         % (shape, ', '.join(sorted(SHAPE_TOKENS))))
    return SHAPE_TOKENS[key]


def _num(value):
    """Format a number compactly for XML (no exponent noise)."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    f = float(value)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return repr(f)


def _esc(text):
    return _sax.escape(str(text))


def _bool_xml(name, value):
    return '<bool name="%s">%s</bool>' % (_esc(name), 'true' if value else 'false')


def _string_xml(name, value):
    return '<string name="%s">%s</string>' % (_esc(name), _esc(value))


def _float_xml(name, value):
    return '<float name="%s">%s</float>' % (_esc(name), _num(value))


def _int_xml(name, value):
    return '<int name="%s">%d</int>' % (_esc(name), int(value))


def _token_xml(name, value):
    return '<token name="%s">%d</token>' % (_esc(name), int(value))


def _yaw_matrix(yaw_deg):
    """Return the rbxlx CFrame rotation components for a yaw about Y.

    The XML format stores the row-major *transpose* of the rotation
    matrix, hence the sign placement below.
    """
    theta = math.radians(float(yaw_deg))
    c = math.cos(theta)
    s = math.sin(theta)
    return (c, 0.0, -s,
            0.0, 1.0, 0.0,
            s, 0.0, c)


def _cframe_xml(position, yaw_deg):
    x, y, z = position
    rot = _yaw_matrix(yaw_deg)
    labels = ('R00', 'R01', 'R02', 'R10', 'R11', 'R12',
              'R20', 'R21', 'R22')
    lines = ['      <Coordinate3 name="CFrame">',
             '        <X>%s</X>' % _num(x),
             '        <Y>%s</Y>' % _num(y),
             '        <Z>%s</Z>' % _num(z)]
    for label, value in zip(labels, rot):
        lines.append('        <%s>%s</%s>' % (label, _num(value), label))
    lines.append('      </Coordinate3>')
    return lines


def _vector3_xml(name, vec):
    return ['      <Vector3 name="%s">' % _esc(name),
            '        <X>%s</X>' % _num(vec[0]),
            '        <Y>%s</Y>' % _num(vec[1]),
            '        <Z>%s</Z>' % _num(vec[2]),
            '      </Vector3>']


def _cdata(source):
    """Escape *source* for inclusion in a CDATA section."""
    return str(source).replace(']]>', ']]]]><![CDATA[>')


# ---------------------------------------------------------------------------
# ScreenGui item-dict rendering (consumes dicts produced by ui.ScreenGui)
# ---------------------------------------------------------------------------

FONT_TOKENS = {
    # Best-effort Enum.Font token values.
    'legacy': 2,
    'arial': 3,
    'arialbold': 4,
    'sourcesans': 5,
    'sourcesansbold': 6,
    'sourcesanssemibold': 7,
    'sourcelight': 8,
    'sourceitalic': 9,
    'gotham': 10,
    'gothammedium': 11,
    'gothamsemibold': 12,
    'gothambold': 13,
    'gothamblack': 14,
    'amaticsc': 15,
    'anton': 16,
    'arcade': 17,
    'bangers': 18,
    'creepster': 19,
    'denkone': 20,
    'fredokaone': 21,
}

TEXT_X_ALIGNMENT_TOKENS = {'left': 0, 'center': 1, 'right': 2}


def _hex_to_floats(color):
    """'#rrggbb' -> (r, g, b) floats in 0..1 for Color3 elements."""
    rgb = _parse_color(color)
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _udim2_xml(name, value):
    xs, xo, ys, yo = value['__udim2__']
    return ('<UDim2 name="%s"><XS>%d</XS><XO>%d</XO>'
            '<YS>%d</YS><YO>%d</YO></UDim2>'
            % (_esc(name), int(xs), int(xo), int(ys), int(yo)))


def _udim_xml(name, value):
    scale, offset = value['__udim__']
    return ('<UDim name="%s"><S>%s</S><O>%d</O></UDim>'
            % (_esc(name), _num(float(scale)), int(offset)))


def _color3_xml(name, value):
    r, g, b = value['__color3__']
    return ('<Color3 name="%s"><R>%s</R><G>%s</G><B>%s</B></Color3>'
            % (_esc(name), _num(float(r)), _num(float(g)), _num(float(b))))


def _color_sequence_xml(name, value):
    colors = value['__colorsequence__']
    if not colors:
        colors = ['#ffffff']
    count = len(colors)
    points = []
    for idx, color in enumerate(colors):
        time = 0.0 if count == 1 else idx / float(count - 1)
        r, g, b = _hex_to_floats(color)
        points.append('<ColorSequenceKeypoint><Time>%s</Time>'
                      '<Value><R>%s</R><G>%s</G><B>%s</B></Value>'
                      '</ColorSequenceKeypoint>'
                      % (_num(time), _num(r), _num(g), _num(b)))
    return ('<ColorSequence name="%s"><ControlPoints>%s</ControlPoints>'
            '</ColorSequence>' % (_esc(name), ''.join(points)))


def _font_token(font_name):
    return FONT_TOKENS.get(str(font_name).lower().replace(' ', ''), 5)


def _render_ui_prop(name, value):
    """Render one ScreenGui property element according to its type."""
    if isinstance(value, bool):
        return _bool_xml(name, value)
    if isinstance(value, int):
        return _int_xml(name, value)
    if isinstance(value, float):
        return _float_xml(name, value)
    if isinstance(value, dict):
        if '__udim2__' in value:
            return _udim2_xml(name, value)
        if '__udim__' in value:
            return _udim_xml(name, value)
        if '__color3__' in value:
            return _color3_xml(name, value)
        if '__colorsequence__' in value:
            return _color_sequence_xml(name, value)
        if '__token__' in value:
            return _token_xml(name, value['__token__'])
        raise ValueError('unsupported ui prop structure for %r: %r'
                         % (name, value))
    if name == 'Font' and isinstance(value, str):
        return _token_xml(name, _font_token(value))
    if name == 'TextXAlignment' and isinstance(value, str):
        return _token_xml(name, TEXT_X_ALIGNMENT_TOKENS.get(value.lower(), 1))
    return _string_xml(name, value)


def _render_ui_item(item, indent, lines, next_referent):
    """Recursively append ScreenGui-family Item XML for *item*."""
    pad = ' ' * indent
    class_name = str(item.get('class', 'Frame'))
    lines.append('%s<Item class="%s" referent="%s">'
                 % (pad, _esc(class_name), next_referent()))
    lines.append('%s  <Properties>' % pad)
    for prop_name, prop_value in (item.get('props') or {}).items():
        lines.append('%s    %s'
                     % (pad, _render_ui_prop(prop_name, prop_value)))
    lines.append('%s  </Properties>' % pad)
    for child in item.get('children') or []:
        _render_ui_item(child, indent + 2, lines, next_referent)
    lines.append('%s</Item>' % pad)


class RobloxPlace(object):
    """In-memory Roblox place that serializes to ``.rbxlx`` XML."""

    def __init__(self, name='MyPlace'):
        self.name = str(name)
        self._parts = []      # Part / SpawnLocation records
        self._scripts = []    # Script / LocalScript records
        self._guis = []       # ScreenGui item dicts (from ui.ScreenGui)
        self._referent = 0

    # -- referents ----------------------------------------------------------

    def _next_referent(self):
        ref = 'RBX%d' % self._referent
        self._referent += 1
        return ref

    # -- builders -----------------------------------------------------------

    def _add_part_record(self, class_name, name, size, position, yaw_deg,
                         color, material, shape, anchored, transparency,
                         can_collide, neutral):
        record = {
            'class': class_name,
            'name': str(name),
            'size': (float(size[0]), float(size[1]), float(size[2])),
            'position': (float(position[0]), float(position[1]),
                         float(position[2])),
            'yaw_deg': float(yaw_deg),
            'color': _parse_color(color),
            'material': _material_token(material),
            'shape': _shape_token(shape),
            'anchored': bool(anchored),
            'transparency': float(transparency),
            'can_collide': bool(can_collide),
            'neutral': bool(neutral),
            'children': [],
        }
        self._parts.append(record)
        return record

    def add_part(self, name='Part', size=(4, 1, 2), position=(0, 0, 0),
                 yaw_deg=0, color='#a3a3a3', material='Plastic',
                 shape='Block', anchored=True, transparency=0.0,
                 can_collide=True):
        """Add a Part (or arbitrary brick) to the Workspace.

        *color* accepts ``'#rrggbb'`` or a 3-channel tuple (0-1 floats or
        0-255 ints).  *material* is one of :data:`MATERIAL_TOKENS` keys;
        *shape* one of :data:`SHAPE_TOKENS` keys.  Returns the record.
        """
        return self._add_part_record('Part', name, size, position, yaw_deg,
                                     color, material, shape, anchored,
                                     transparency, can_collide, False)

    def add_spawn(self, position=(0, 1, 0), size=(6, 1, 6)):
        """Add a SpawnLocation brick; returns its record."""
        return self._add_part_record('SpawnLocation', 'SpawnLocation', size,
                                     position, 0, '#7f7f7f', 'Plastic',
                                     'Block', True, 0.0, True, True)

    def add_point_light(self, part_name, brightness=1.0, range_=16.0):
        """Attach a PointLight Item inside the named part."""
        for record in self._parts:
            if record['name'] == str(part_name):
                record['children'].append({
                    'class': 'PointLight',
                    'name': 'PointLight',
                    'brightness': float(brightness),
                    'range': float(range_),
                })
                return record
        raise KeyError('no part named %r in place %r'
                       % (part_name, self.name))

    def add_script(self, name, source, kind='Script'):
        """Register a script.

        ``kind='Script'`` places it under ServerScriptService;
        ``kind='LocalScript'`` under StarterPlayer/StarterPlayerScripts.
        """
        class_name = str(kind)
        if class_name not in ('Script', 'LocalScript'):
            raise ValueError("kind must be 'Script' or 'LocalScript', got %r"
                             % (kind,))
        self._scripts.append({
            'class': class_name,
            'name': str(name),
            'source': str(source),
            'container': ('ServerScriptService' if class_name == 'Script'
                          else 'StarterPlayerScripts'),
        })
        return self._scripts[-1]

    def set_gui(self, screen_gui_builder):
        """Attach ScreenGui item dict(s) to be nested under StarterGui.

        Accepts a single builder (anything exposing ``to_item_dict()``),
        a raw item dict, or a list/tuple of either.
        """
        items = screen_gui_builder
        if not isinstance(items, (list, tuple)):
            items = [items]
        for item in items:
            if hasattr(item, 'to_item_dict'):
                item = item.to_item_dict()
            if not isinstance(item, dict) or 'class' not in item:
                raise ValueError('gui item must be a ScreenGui item dict or '
                                 'expose to_item_dict(), got %r' % (item,))
            self._guis.append(item)
        return self

    # -- serialization ------------------------------------------------------

    def _part_property_lines(self, record):
        lines = []
        lines.append('      %s' % _string_xml('Name', record['name']))
        lines.extend(_vector3_xml('size', record['size']))
        lines.extend(_cframe_xml(record['position'], record['yaw_deg']))
        lines.append('      <Color3uint8 name="Color3uint8">%d</Color3uint8>'
                     % _color3uint8(record['color']))
        lines.append('      %s' % _bool_xml('Anchored', record['anchored']))
        lines.append('      %s' % _token_xml('Shape', record['shape']))
        lines.append('      %s' % _float_xml('Transparency',
                                             record['transparency']))
        lines.append('      %s' % _bool_xml('CanCollide',
                                            record['can_collide']))
        if record['class'] == 'SpawnLocation':
            lines.append('      %s' % _bool_xml('Neutral', record['neutral']))
        return lines

    def _script_item_lines(self, script, indent):
        pad = ' ' * indent
        lines = ['%s<Item class="%s" referent="%s">'
                 % (pad, _esc(script['class']), self._next_referent())]
        lines.append('%s  <Properties>' % pad)
        lines.append('%s    %s' % (pad, _string_xml('Name', script['name'])))
        lines.append('%s    <ProtectedString name="Source"><![CDATA[%s]]>'
                     '</ProtectedString>'
                     % (pad, _cdata(script['source'])))
        lines.append('%s  </Properties>' % pad)
        lines.append('%s</Item>' % pad)
        return lines

    def _render_gui_item(self, item, indent, lines):
        _render_ui_item(item, indent, lines, self._next_referent)

    def to_xml(self):
        """Serialize the whole place to an ``.rbxlx`` XML string."""
        lines = ['<?xml version="1.0" encoding="utf-8"?>',
                 '<roblox version="4">']

        # ---- Workspace -----------------------------------------------------
        lines.append('  <Item class="Workspace" referent="%s">'
                     % self._next_referent())
        lines.append('    <Properties>')
        lines.append('      %s' % _string_xml('Name', self.name))
        lines.append('    </Properties>')
        for record in self._parts:
            lines.append('    <Item class="%s" referent="%s">'
                         % (_esc(record['class']), self._next_referent()))
            lines.append('      <Properties>')
            lines.extend(self._part_property_lines(record))
            lines.append('      </Properties>')
            for child in record['children']:
                if child['class'] == 'PointLight':
                    lines.append('      <Item class="PointLight" referent="%s">'
                                 % self._next_referent())
                    lines.append('        <Properties>')
                    lines.append('          %s'
                                 % _float_xml('Brightness',
                                              child['brightness']))
                    lines.append('          %s' % _float_xml('Range',
                                                             child['range']))
                    lines.append('        </Properties>')
                    lines.append('      </Item>')
            lines.append('    </Item>')
        lines.append('  </Item>')

        # ---- ServerScriptService ------------------------------------------
        server_scripts = [s for s in self._scripts
                          if s['container'] == 'ServerScriptService']
        if server_scripts:
            lines.append('  <Item class="ServerScriptService" referent="%s">'
                         % self._next_referent())
            lines.append('    <Properties>')
            lines.append('      %s'
                         % _string_xml('Name', 'ServerScriptService'))
            lines.append('    </Properties>')
            for script in server_scripts:
                lines.extend(self._script_item_lines(script, 4))
            lines.append('  </Item>')

        # ---- StarterPlayer/StarterPlayerScripts ----------------------------
        local_scripts = [s for s in self._scripts
                         if s['container'] == 'StarterPlayerScripts']
        if local_scripts:
            lines.append('  <Item class="StarterPlayer" referent="%s">'
                         % self._next_referent())
            lines.append('    <Properties>')
            lines.append('      %s' % _string_xml('Name', 'StarterPlayer'))
            lines.append('    </Properties>')
            lines.append('    <Item class="StarterPlayerScripts" referent="%s">'
                         % self._next_referent())
            lines.append('      <Properties>')
            lines.append('        %s'
                         % _string_xml('Name', 'StarterPlayerScripts'))
            lines.append('      </Properties>')
            for script in local_scripts:
                lines.extend(self._script_item_lines(script, 6))
            lines.append('    </Item>')
            lines.append('  </Item>')

        # ---- StarterGui -----------------------------------------------------
        if self._guis:
            lines.append('  <Item class="StarterGui" referent="%s">'
                         % self._next_referent())
            lines.append('    <Properties>')
            lines.append('      %s' % _string_xml('Name', 'StarterGui'))
            lines.append('    </Properties>')
            for gui_item in self._guis:
                self._render_gui_item(gui_item, 4, lines)
            lines.append('  </Item>')

        lines.append('</roblox>')
        return '\n'.join(lines) + '\n'

    def save(self, path):
        """Write the XML to *path* (utf-8) and return the path."""
        path = str(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(self.to_xml())
        return path
