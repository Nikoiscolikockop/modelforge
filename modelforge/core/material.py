"""PBR-style material descriptor (pure Python).

Colors are stored as ``(r, g, b)`` floats in ``0..1``.  ``'#rrggbb'`` hex
strings are accepted anywhere a color is expected and converted
automatically, matching the convention of ``Object.color``.
"""

__all__ = ['Material', 'parse_color']


def parse_color(color, default=(1.0, 1.0, 1.0)):
    """Normalize a color spec to ``(r, g, b)`` floats in ``0..1``.

    Accepts ``'#rrggbb'`` / ``'#rgb'`` strings, tuples of 3-4 numbers
    (interpreted as 0..1, or 0..255 when any component exceeds 1.0) and
    ``None`` (returns *default*).
    """
    if color is None:
        return tuple(default)
    if isinstance(color, str):
        text = color.strip().lstrip('#')
        if len(text) == 3:
            text = ''.join(ch * 2 for ch in text)
        if len(text) != 6:
            return tuple(default)
        try:
            value = int(text, 16)
        except ValueError:
            return tuple(default)
        return (((value >> 16) & 255) / 255.0,
                ((value >> 8) & 255) / 255.0,
                (value & 255) / 255.0)
    values = [float(c) for c in tuple(color)[:3]]
    if any(v > 1.0 for v in values):
        values = [v / 255.0 for v in values]
    while len(values) < 3:
        values.append(0.0)
    return tuple(min(1.0, max(0.0, v)) for v in values)


class Material(object):
    """Simple PBR material: base color + metalness/roughness/emission."""

    def __init__(self, name='Material', base_color=(1.0, 1.0, 1.0),
                 metalness=0.0, roughness=0.5, emission=(0.0, 0.0, 0.0)):
        self.name = str(name)
        self.base_color = parse_color(base_color)
        self.metalness = min(1.0, max(0.0, float(metalness)))
        self.roughness = min(1.0, max(0.0, float(roughness)))
        self.emission = parse_color(emission, (0.0, 0.0, 0.0))

    def as_rgb255(self):
        """Base color as ``(r, g, b)`` ints in ``0..255`` (renderer form)."""
        return tuple(int(round(c * 255.0)) for c in self.base_color)

    def to_dict(self):
        return {
            'name': self.name,
            'base_color': list(self.base_color),
            'metalness': self.metalness,
            'roughness': self.roughness,
            'emission': list(self.emission),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(name=data.get('name', 'Material'),
                   base_color=tuple(data.get('base_color', (1.0, 1.0, 1.0))),
                   metalness=data.get('metalness', 0.0),
                   roughness=data.get('roughness', 0.5),
                   emission=tuple(data.get('emission', (0.0, 0.0, 0.0))))

    def __repr__(self):
        return 'Material(name=%r, base_color=%r)' % (self.name,
                                                     self.base_color)
