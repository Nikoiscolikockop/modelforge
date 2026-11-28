"""Non-destructive modifier stack (pure Python).

Every modifier implements ``apply(mesh) -> Mesh`` and never mutates its
input — it works on a copy and returns the result.  Scenes serialize
modifier stacks through :data:`MODIFIER_REGISTRY` via
:func:`modifier_to_dict` / :func:`modifier_from_dict`.
"""

from . import noise
from .mesh import Mesh

__all__ = ['Subdivide', 'Smooth', 'Mirror', 'Array', 'Solidify', 'Displace',
           'MODIFIER_REGISTRY', 'modifier_to_dict', 'modifier_from_dict']


class Subdivide(object):
    """Midpoint subdivision (triangles 1 -> 4)."""

    PARAMS = ('levels',)

    def __init__(self, levels=1):
        self.levels = max(0, int(levels))

    def apply(self, mesh):
        out = mesh.copy()
        out.subdivide(self.levels)
        return out


class Smooth(object):
    """Laplacian smoothing."""

    PARAMS = ('factor', 'iterations')

    def __init__(self, factor=0.5, iterations=1):
        self.factor = float(factor)
        self.iterations = max(0, int(iterations))

    def apply(self, mesh):
        out = mesh.copy()
        out.smooth(self.iterations, self.factor)
        return out


class Mirror(object):
    """Mirror across an axis plane and weld the seam."""

    PARAMS = ('axis', 'merge_dist')

    def __init__(self, axis='x', merge_dist=1e-4):
        axis = str(axis).lower()
        if axis not in ('x', 'y', 'z'):
            raise ValueError("axis must be 'x', 'y' or 'z'")
        self.axis = axis
        self.merge_dist = float(merge_dist)

    def apply(self, mesh):
        mirrored = mesh.copy()
        sx, sy, sz = (1.0, 1.0, 1.0)
        if self.axis == 'x':
            sx = -1.0
        elif self.axis == 'y':
            sy = -1.0
        else:
            sz = -1.0
        mirrored.scale(sx, sy, sz)
        mirrored.flip_normals()
        out = mesh.copy()
        out.concat(mirrored)
        out.merge_vertices(self.merge_dist)
        return out


class Array(object):
    """Repeat the mesh *count* times, stepping by *offset* each copy."""

    PARAMS = ('count', 'offset')

    def __init__(self, count=3, offset=(1.0, 0.0, 0.0)):
        self.count = max(1, int(count))
        self.offset = (float(offset[0]), float(offset[1]),
                       float(offset[2]))

    def apply(self, mesh):
        out = mesh.copy()
        for i in range(1, self.count):
            copy = mesh.copy()
            copy.translate(self.offset[0] * i, self.offset[1] * i,
                           self.offset[2] * i)
            out.concat(copy)
        return out


class Solidify(object):
    """Give the surface thickness (shell with inner copy + walls)."""

    PARAMS = ('thickness',)

    def __init__(self, thickness=0.1):
        self.thickness = float(thickness)

    def apply(self, mesh):
        out = mesh.copy()
        out.solidify(self.thickness)
        return out


class Displace(object):
    """Push vertices along their normals by a noise field.

    ``noise_fn(x, y, z) -> float`` defaults to a deterministic fbm field;
    *scale* only affects the default noise frequency.
    """

    PARAMS = ('noise_fn', 'strength', 'scale')

    def __init__(self, noise_fn=None, strength=0.1, scale=1.0):
        self.noise_fn = noise_fn
        self.strength = float(strength)
        self.scale = float(scale)

    def _default_noise(self):
        s = self.scale

        def field(x, y, z):
            return noise.fbm2(x * s + 11.7, y * s + 3.1, 3)

        return field

    def apply(self, mesh):
        out = mesh.copy()
        field = self.noise_fn if callable(self.noise_fn) \
            else self._default_noise()
        normals = out.vertex_normals()
        normals.extend([(0.0, 0.0, 0.0)] * (len(out.verts) - len(normals)))
        for i, v in enumerate(out.verts):
            d = field(v[0], v[1], v[2]) * self.strength
            n = normals[i] if i < len(normals) else (0.0, 0.0, 0.0)
            v[0] += n[0] * d
            v[1] += n[1] * d
            v[2] += n[2] * d
        return out


MODIFIER_REGISTRY = {
    'Subdivide': Subdivide,
    'Smooth': Smooth,
    'Mirror': Mirror,
    'Array': Array,
    'Solidify': Solidify,
    'Displace': Displace,
}


def modifier_to_dict(modifier):
    """Serialize a modifier instance to a JSON-safe dict."""
    cls = type(modifier)
    params = {}
    for name in getattr(cls, 'PARAMS', ()):
        value = getattr(modifier, name, None)
        if callable(value):
            params[name] = None  # custom callables are not serializable
        elif name == 'offset':
            params[name] = list(value)
        else:
            params[name] = value
    return {'type': cls.__name__, 'params': params}


def modifier_from_dict(data):
    """Rebuild a modifier from :func:`modifier_to_dict` output."""
    cls = MODIFIER_REGISTRY.get(str(data.get('type', '')))
    if cls is None:
        raise ValueError('Unknown modifier type: %r' % (data.get('type'),))
    params = dict(data.get('params', {}) or {})
    for name in list(params):
        if params[name] is None and name in ('noise_fn',):
            del params[name]
    if 'offset' in params and isinstance(params['offset'], (list, tuple)):
        params['offset'] = tuple(params['offset'])
    return cls(**params)
