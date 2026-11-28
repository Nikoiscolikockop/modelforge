"""Fluent ScreenGui builder producing item dicts for rbxlx serialization.

Example::

    gui = ScreenGui('Hud')
    frame = gui.frame('Panel', position=(10, 10), size=(240, 120),
                      bg='#0f1420', corner_radius=12)
    frame.textlabel('Title', 'Hello', position=(10, 16), size=(220, 40))
    frame.textbutton('Play', 'Play', position=(70, 72), size=(100, 34),
                     corner_radius=8)
    gui.uigradient(['#ff0000', '#0000ff'], rotation=90)

``ScreenGui.to_item_dict()`` returns the nested
``{'class', 'props', 'children'}`` structure consumed by
``RobloxPlace.set_gui``.
"""

__all__ = ['ScreenGui', 'Frame']

TEXT_X_ALIGNMENT = ('Left', 'Center', 'Right')


def _udim2(position_or_size):
    """``(x_px, y_px)`` -> UDim2 marker dict with scale 0, offset px."""
    x, y = position_or_size
    return {'__udim2__': (0, int(x), 0, int(y))}


def _udim(corner_radius):
    """Pixel corner radius -> UDim marker dict (scale 0, offset px)."""
    return {'__udim__': (0.0, int(corner_radius))}


def _color3(color):
    """'#rrggbb' -> Color3 marker dict with 0..1 float channels."""
    text = str(color).strip().lstrip('#')
    if len(text) == 3:
        text = ''.join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ValueError('invalid hex color: %r' % (color,))
    rgb = (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    return {'__color3__': (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)}


def _background_props(bg, transparency):
    """BackgroundColor3/BackgroundTransparency props for *bg*."""
    if bg == 'transparent':
        return {'BackgroundTransparency': 1.0}
    return {
        'BackgroundColor3': _color3(bg),
        'BackgroundTransparency': float(transparency),
    }


def _corner_item(corner_radius):
    return {
        'class': 'UICorner',
        'props': {'CornerRadius': _udim(corner_radius)},
        'children': [],
    }


def _gradient_item(colors, rotation):
    return {
        'class': 'UIGradient',
        'props': {
            'Rotation': float(rotation),
            'Color': {'__colorsequence__': [str(c) for c in colors]},
        },
        'children': [],
    }


class Frame(object):
    """Fluent wrapper around a Frame element dict."""

    def __init__(self, element, gui=None):
        self._element = element
        self._gui = gui  # owning ScreenGui (set by ScreenGui.frame)

    @property
    def element(self):
        return self._element

    def to_item_dict(self):
        """Return the owning ScreenGui's item dict (so a chained
        ``ScreenGui(...).frame(...)`` result can be passed straight to
        ``RobloxPlace.set_gui``)."""
        if self._gui is None:
            raise RuntimeError('Frame is not attached to a ScreenGui')
        return self._gui.to_item_dict()

    @property
    def children(self):
        return self._element.setdefault('children', [])

    def _add(self, element):
        self.children.append(element)
        return self

    def _attach_to_last(self, item):
        """Attach *item* to the last child element (or the frame itself)."""
        if self.children:
            self.children[-1].setdefault('children', []).append(item)
        else:
            self._element.setdefault('children', []).append(item)
        return self

    def textlabel(self, name, text, position=(0, 0), size=(200, 40),
                  bg='transparent', text_color='#ffffff', text_size=20,
                  font='GothamBold', text_x_alignment='Center'):
        """Append a TextLabel; returns *self* for chaining."""
        if str(text_x_alignment) not in TEXT_X_ALIGNMENT:
            raise ValueError('text_x_alignment must be one of %s, got %r'
                             % (TEXT_X_ALIGNMENT, text_x_alignment))
        props = {
            'Name': str(name),
            'Position': _udim2(position),
            'Size': _udim2(size),
            'BorderSizePixel': 0,
            'Text': str(text),
            'TextColor3': _color3(text_color),
            'TextSize': int(text_size),
            'Font': str(font),
            'TextXAlignment': str(text_x_alignment),
        }
        props.update(_background_props(bg, 0.0))
        return self._add({
            'class': 'TextLabel',
            'props': props,
            'children': [],
        })

    def textbutton(self, name, text, position=(0, 0), size=(120, 40),
                   bg='#1f6feb', text_color='#ffffff', text_size=20,
                   corner_radius=8, hover_hint=None):
        """Append a TextButton (with optional UICorner); returns *self*."""
        props = {
            'Name': str(name),
            'Position': _udim2(position),
            'Size': _udim2(size),
            'BackgroundColor3': _color3(bg),
            'BackgroundTransparency': 0.0,
            'BorderSizePixel': 0,
            'AutoButtonColor': True,
            'Text': str(text),
            'TextColor3': _color3(text_color),
            'TextSize': int(text_size),
            'Font': 'GothamBold',
            'TextXAlignment': 'Center',
        }
        element = {
            'class': 'TextButton',
            'props': props,
            'children': [],
        }
        if hover_hint is not None:
            element['meta'] = {'hover_hint': str(hover_hint)}
        if corner_radius:
            element.setdefault('children', []).append(
                _corner_item(corner_radius))
        return self._add(element)

    def image(self, name, position=(0, 0), size=(100, 100), image_id='',
              bg='transparent'):
        """Append an ImageLabel; returns *self* for chaining."""
        props = {
            'Name': str(name),
            'Position': _udim2(position),
            'Size': _udim2(size),
            'BorderSizePixel': 0,
            'Image': str(image_id),
        }
        props.update(_background_props(bg, 0.0))
        return self._add({
            'class': 'ImageLabel',
            'props': props,
            'children': [],
        })

    def uigradient(self, colors=('#ff0000', '#0000ff'), rotation=90):
        """Attach a UIGradient to the last element; returns *self*."""
        return self._attach_to_last(_gradient_item(colors, rotation))

    def corner(self, corner_radius=8):
        """Attach a UICorner to the last element; returns *self*."""
        return self._attach_to_last(_corner_item(corner_radius))


class ScreenGui(object):
    """Top-level ScreenGui builder; serializes via ``to_item_dict``."""

    def __init__(self, name='ScreenGui', reset_on_spawn=True):
        self._name = str(name)
        self._reset_on_spawn = bool(reset_on_spawn)
        self._children = []

    @property
    def children(self):
        return self._children

    def frame(self, name='Frame', position=(0, 0), size=(200, 50),
              bg='#ffffff', transparency=0.0, corner_radius=0):
        """Append a Frame and return a :class:`Frame` wrapper for it.

        When *corner_radius* is > 0 a UICorner item is attached to the
        new frame automatically.
        """
        props = {
            'Name': str(name),
            'Position': _udim2(position),
            'Size': _udim2(size),
            'BorderSizePixel': 0,
            'Enabled': True,
        }
        props.update(_background_props(bg, transparency))
        element = {
            'class': 'Frame',
            'props': props,
            'children': [],
        }
        if corner_radius:
            element['children'].append(_corner_item(corner_radius))
        self._children.append(element)
        return Frame(element, gui=self)

    def _attach_to_last(self, item):
        """Attach *item* to the last top-level frame element."""
        if not self._children:
            raise RuntimeError('ScreenGui has no frames; call frame() first')
        self._children[-1].setdefault('children', []).append(item)
        return self

    def uigradient(self, colors=('#ff0000', '#0000ff'), rotation=90):
        """Attach a UIGradient to the last frame element; returns *self*."""
        return self._attach_to_last(_gradient_item(colors, rotation))

    def corner(self, corner_radius=8):
        """Attach a UICorner to the last frame element; returns *self*."""
        return self._attach_to_last(_corner_item(corner_radius))

    def to_item_dict(self):
        """Return the item-dict structure consumed by ``RobloxPlace.set_gui``."""
        return {
            'class': 'ScreenGui',
            'props': {
                'Name': self._name,
                'ResetOnSpawn': self._reset_on_spawn,
                'Enabled': True,
            },
            'children': [_copy_element(child) for child in self._children],
        }


def _copy_element(element):
    """Deep-copy an item dict so later builder mutations are isolated."""
    copied = {
        'class': element.get('class'),
        'props': dict(element.get('props') or {}),
    }
    if 'meta' in element:
        copied['meta'] = dict(element['meta'])
    copied['children'] = [_copy_element(child)
                          for child in element.get('children') or []]
    return copied
