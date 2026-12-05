"""Procedural terrain: noise heightfields, water planes, height bands.

The terrain generator is deterministic (seeded fbm noise) and shares the
exact same height function with the scatter module, so props scattered
on a terrain sit precisely on its surface::

    from modelforge.terrain import build_terrain

    obj, water = build_terrain(builder, name='Hills', size=14,
                               subdiv=40, amplitude=1.4, water=0.2)

MFScript exposes this through the ``terrain`` verb.
"""

from .core.mesh import Mesh
from .core.noise import fbm2

__all__ = ['height_at', 'terrain_mesh', 'build_terrain', 'split_by_height']


class TerrainParams(object):
    """Shared heightfield parameters (kept in one place so ``height_at``
    always matches the generated mesh)."""

    def __init__(self, size=14.0, amplitude=1.2, seed=1337, octaves=5,
                 ridged=0.15, offset=(0.0, 0.0), freq=0.35):
        self.size = float(size)
        self.amplitude = float(amplitude)
        self.seed = int(seed)
        self.octaves = max(1, int(octaves))
        self.ridged = min(1.0, max(0.0, float(ridged)))
        self.offset = (float(offset[0]), float(offset[1]))
        self.freq = float(freq)

    def height(self, x, z):
        ox, oz = self.offset
        base = fbm2((x + ox) * self.freq + self.seed * 0.173,
                    (z + oz) * self.freq - self.seed * 0.291,
                    self.octaves)
        if self.ridged <= 0.0:
            value = base
        else:
            ridge = 1.0 - abs(fbm2((x + ox) * self.freq * 1.7 + 91.3,
                                   (z + oz) * self.freq * 1.7 - 17.7,
                                   max(2, self.octaves - 1)))
            value = (1.0 - self.ridged) * base + self.ridged * ridge
        return value * self.amplitude


def height_at(x, z, size=14.0, amplitude=1.2, seed=1337, octaves=5,
              ridged=0.15, offset=(0.0, 0.0)):
    """Terrain height at world (x, z) — identical to the generated mesh."""
    return TerrainParams(size=size, amplitude=amplitude, seed=seed,
                         octaves=octaves, ridged=ridged,
                         offset=offset).height(float(x), float(z))


def terrain_mesh(size=14.0, subdiv=40, amplitude=1.2, seed=1337,
                 octaves=5, ridged=0.15, offset=(0.0, 0.0),
                 name='Terrain'):
    """Build a heightfield terrain grid on the XZ plane facing +Y."""
    subdiv = max(2, int(subdiv))
    params = TerrainParams(size=size, amplitude=amplitude, seed=seed,
                           octaves=octaves, ridged=ridged, offset=offset)
    hx = size * 0.5
    vertices = []
    for iy in range(subdiv + 1):
        for ix in range(subdiv + 1):
            x = -hx + size * ix / float(subdiv)
            z = hx - size * iy / float(subdiv)
            vertices.append([x, params.height(x, z), z])

    def vid(ix, iy):
        return iy * (subdiv + 1) + ix

    faces = []
    for iy in range(subdiv):
        for ix in range(subdiv):
            faces.append([vid(ix, iy), vid(ix + 1, iy),
                          vid(ix + 1, iy + 1), vid(ix, iy + 1)])
    return Mesh(vertices, faces, name=name)


def build_terrain(builder, name='Terrain', size=14.0, subdiv=40,
                  amplitude=1.2, seed=1337, octaves=5, ridged=0.15,
                  offset=(0.0, 0.0), water=None, color='#5a8f4f',
                  water_color='#2e6f9e'):
    """Add a terrain object (and optional water plane) to *builder*.

    Returns ``(terrain_object, water_object_or_None)``.  ``water`` is the
    water level in world Y (e.g. ``0.15``); it is only added when the
    terrain actually dips below it.
    """
    mesh = terrain_mesh(size=size, subdiv=subdiv, amplitude=amplitude,
                        seed=seed, octaves=octaves, ridged=ridged,
                        offset=offset, name=name)
    obj = builder.add_mesh(mesh, name=name, color=color)
    water_obj = None
    if water is not None:
        lowest = min(v[1] for v in mesh.verts)
        level = float(water)
        if lowest < level:
            from .core.primitives import plane
            water_mesh = plane(size=size * 0.999)
            water_obj = builder.add_mesh(water_mesh, name=name + '_Water',
                                         location=(0, level, 0),
                                         color=water_color)
    return obj, water_obj


def split_by_height(mesh, levels=(0.35, 0.7), labels=('low', 'mid', 'high'),
                    name_prefix='band'):
    """Split a terrain mesh into stacked height bands.

    Returns ``[(label, Mesh), ...]`` (only non-empty bands).  Useful for
    tinting grass/rock/snow separately — note that stacked bands overlap
    in bounding boxes, which ``Scene.validate()`` reports as warnings.
    """
    levels = [float(v) for v in levels]
    labels = list(labels)
    if len(labels) != len(levels) + 1:
        raise ValueError('labels needs one more entry than levels')
    buckets = [[] for _ in labels]
    for face in mesh.faces:
        avg = sum(mesh.verts[i][1] for i in face) / float(len(face))
        band = len(levels)
        for i, level in enumerate(levels):
            if avg < level:
                band = i
                break
        buckets[band].append(face)
    out = []
    for label, faces in zip(labels, buckets):
        if not faces:
            continue
        remap = {}

        def index_of(i):
            if i not in remap:
                remap[i] = len(remap)
            return remap[i]

        new_faces = [[index_of(i) for i in face] for face in faces]
        verts = [None] * len(remap)
        for original, new_index in remap.items():
            verts[new_index] = list(mesh.verts[original])
        out.append((label, Mesh(verts, new_faces,
                                name='%s_%s' % (name_prefix, label))))
    return out
