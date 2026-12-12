"""Primitive mesh factories (pure Python).

Every factory returns a :class:`modelforge.core.mesh.Mesh`.  Both
``sphere(radius=, segments=)`` and the short ``sphere(r=, seg=)`` spellings
are accepted; the same aliasing applies to cylinders and cones.
"""

import math

from .mesh import Mesh

__all__ = ['cube', 'plane', 'grid', 'circle', 'sphere', 'icosphere',
           'cylinder', 'cone', 'torus']


def _dims(size):
    if hasattr(size, '__len__'):
        if len(size) != 3:
            raise ValueError('size must be scalar or 3-sequence, got %r'
                             % (size,))
        return tuple(float(v) for v in size)
    s = float(size)
    return (s, s, s)


def _pick(short, long_, default):
    value = long_ if long_ is not None else short
    return default if value is None else value


def cube(size=2.0, center=(0.0, 0.0, 0.0)):
    """Axis-aligned box.  *size* is edge length (scalar or (sx, sy, sz))."""
    sx, sy, sz = _dims(size)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    cx, cy, cz = center
    vertices = [
        (cx - hx, cy - hy, cz + hz),  # 0 front bottom left
        (cx + hx, cy - hy, cz + hz),  # 1 front bottom right
        (cx + hx, cy + hy, cz + hz),  # 2 front top right
        (cx - hx, cy + hy, cz + hz),  # 3 front top left
        (cx + hx, cy - hy, cz - hz),  # 4 back bottom right
        (cx - hx, cy - hy, cz - hz),  # 5 back bottom left
        (cx - hx, cy + hy, cz - hz),  # 6 back top left
        (cx + hx, cy + hy, cz - hz),  # 7 back top right
    ]
    quads = [
        (0, 1, 2, 3),  # +Z
        (4, 5, 6, 7),  # -Z
        (1, 4, 7, 2),  # +X
        (5, 0, 3, 6),  # -X
        (3, 2, 7, 6),  # +Y
        (5, 4, 1, 0),  # -Y
    ]
    return Mesh.from_quads(vertices, quads, name='cube')


def plane(size=2.0, center=(0.0, 0.0, 0.0)):
    """Flat quad on the XZ plane facing +Y."""
    sx, _sy, sz = _dims(size)
    hx, hz = sx * 0.5, sz * 0.5
    cx, cy, cz = center
    vertices = [
        (cx - hx, cy, cz + hz),
        (cx + hx, cy, cz + hz),
        (cx + hx, cy, cz - hz),
        (cx - hx, cy, cz - hz),
    ]
    return Mesh.from_quads(vertices, [(0, 1, 2, 3)], name='plane')


def grid(size=2.0, subdiv=8, center=(0.0, 0.0, 0.0)):
    """Subdivided plane on the XZ plane facing +Y (``subdiv`` x ``subdiv``)."""
    subdiv = max(1, int(subdiv))
    sx, _sy, sz = _dims(size)
    hx, hz = sx * 0.5, sz * 0.5
    cx, cy, cz = center
    vertices = []
    for iy in range(subdiv + 1):
        for ix in range(subdiv + 1):
            vertices.append((
                cx - hx + sx * ix / float(subdiv),
                cy,
                cz + hz - sz * iy / float(subdiv),
            ))

    def vid(ix, iy):
        return iy * (subdiv + 1) + ix

    quads = []
    for iy in range(subdiv):
        for ix in range(subdiv):
            quads.append((vid(ix, iy), vid(ix + 1, iy),
                          vid(ix + 1, iy + 1), vid(ix, iy + 1)))
    return Mesh.from_quads(vertices, quads, name='grid')


def circle(r=None, seg=None, radius=None, segments=None,
           center=(0.0, 0.0, 0.0)):
    """Flat n-gon on the XZ plane facing +Y (single n-gon face)."""
    radius = _pick(r, radius, 1.0)
    segments = max(3, int(_pick(seg, segments, 24)))
    cx, cy, cz = center
    vertices = []
    for s in range(segments):
        theta = 2.0 * math.pi * s / float(segments)
        vertices.append((cx + radius * math.cos(theta), cy,
                         cz + radius * math.sin(theta)))
    mesh = Mesh(vertices, name='circle')
    # reversed order -> normal faces +Y
    mesh.faces.append(list(reversed(range(segments))))
    return mesh


def sphere(r=None, seg=None, rings=None, radius=None, segments=None,
           center=(0.0, 0.0, 0.0)):
    """UV sphere (quads split into triangles) centred on *center*."""
    radius = _pick(r, radius, 1.0)
    segments = max(3, int(_pick(seg, segments, 12)))
    rings = max(2, int(_pick(rings, rings, 8)))
    cx, cy, cz = center
    vertices = [(cx, cy + radius, cz)]  # north pole
    for ring in range(1, rings):
        phi = math.pi * ring / float(rings)
        for s in range(segments):
            theta = 2.0 * math.pi * s / float(segments)
            vertices.append((
                cx + radius * math.sin(phi) * math.cos(theta),
                cy + radius * math.cos(phi),
                cz + radius * math.sin(phi) * math.sin(theta),
            ))
    vertices.append((cx, cy - radius, cz))  # south pole
    south = len(vertices) - 1
    faces = []

    def ring_vertex(ring, s):
        return 1 + (ring - 1) * segments + (s % segments)

    for s in range(segments):  # top cap (CCW seen from outside)
        faces.append((0, ring_vertex(1, s + 1), ring_vertex(1, s)))
    for ring in range(1, rings - 1):  # body quads
        for s in range(segments):
            a = ring_vertex(ring, s)
            b = ring_vertex(ring, s + 1)
            c = ring_vertex(ring + 1, s + 1)
            d = ring_vertex(ring + 1, s)
            faces.append((a, b, c))
            faces.append((a, c, d))
    for s in range(segments):  # bottom cap
        faces.append((south, ring_vertex(rings - 1, s + 1),
                      ring_vertex(rings - 1, s)))
    return Mesh(vertices, faces, name='sphere')


def icosphere(r=None, subdiv=None, radius=None, segments=None,
              center=(0.0, 0.0, 0.0)):
    """Icosphere: icosahedron subdivided *subdiv* times, normalized."""
    radius = _pick(r, radius, 1.0)
    subdiv = max(0, int(_pick(subdiv, segments, 1)))
    cx, cy, cz = center
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    base = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]
    verts = []
    for v in base:
        length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        verts.append([v[0] / length, v[1] / length, v[2] / length])
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdiv):
        midpoint = {}
        new_faces = []

        def mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key in midpoint:
                return midpoint[key]
            p, q = verts[a], verts[b]
            m = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0,
                 (p[2] + q[2]) / 2.0]
            length = math.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2)
            m = [m[0] / length, m[1] / length, m[2] / length]
            verts.append(m)
            midpoint[key] = len(verts) - 1
            return midpoint[key]

        for (a, b, c) in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c),
                              (ab, bc, ca)])
        faces = new_faces
    scaled = [[cx + radius * v[0], cy + radius * v[1],
               cz + radius * v[2]] for v in verts]
    return Mesh(scaled, faces, name='icosphere')


def cylinder(r=None, h=None, seg=None, radius=None, height=None,
             segments=None, rings=1, center=(0.0, 0.0, 0.0), capped=True):
    """Cylinder along the Y axis with (optionally) capped ends.

    ``rings`` adds intermediate axial rows (the default ``rings=1`` is
    the classic two-ring cylinder).  Raise ``rings`` before bending,
    twisting or tapering so the deformer has geometry to work with.
    """
    radius = _pick(r, radius, 1.0)
    height = _pick(h, height, 2.0)
    segments = max(3, int(_pick(seg, segments, 12)))
    rings = max(1, int(rings))
    cx, cy, cz = center
    hy = height * 0.5
    vertices = [(cx, cy + hy, cz), (cx, cy - hy, cz)]
    for row in range(rings + 1):
        y = cy + hy - height * row / float(rings)
        for s in range(segments):
            theta = 2.0 * math.pi * s / float(segments)
            vertices.append((
                cx + radius * math.cos(theta),
                y,
                cz + radius * math.sin(theta),
            ))

    def ring(row, s):
        return 2 + row * segments + (s % segments)

    faces = []
    for row in range(rings):  # side quads between consecutive rows
        for s in range(segments):
            a, b = ring(row, s), ring(row, s + 1)
            c, d = ring(row + 1, s + 1), ring(row + 1, s)
            faces.append((a, b, c))
            faces.append((a, c, d))
    if capped:
        for s in range(segments):  # caps
            faces.append((0, ring(0, s + 1), ring(0, s)))
            faces.append((1, ring(rings, s), ring(rings, s + 1)))
    return Mesh(vertices, faces, name='cylinder')


def cone(r=None, h=None, seg=None, radius=None, height=None, segments=None,
         rings=1, center=(0.0, 0.0, 0.0), capped=True):
    """Cone along the Y axis: apex at ``+h/2``, base ring at ``-h/2``.

    ``rings`` inserts intermediate rows between apex and base (the
    default ``rings=1`` is the classic single-slope cone) for smooth
    bending and tapering.
    """
    radius = _pick(r, radius, 0.5)
    height = _pick(h, height, 1.0)
    segments = max(3, int(_pick(seg, segments, 24)))
    rings = max(1, int(rings))
    cx, cy, cz = center
    hy = height * 0.5
    vertices = [(cx, cy + hy, cz)]  # apex
    vertices.append((cx, cy - hy, cz))  # base centre

    def ring(row, s):
        return 2 + (row - 1) * segments + (s % segments)

    for row in range(1, rings + 1):  # rows below the apex
        t = row / float(rings)
        y = cy + hy - height * t
        row_radius = radius * (1.0 - t)
        for s in range(segments):
            theta = 2.0 * math.pi * s / float(segments)
            vertices.append((
                cx + row_radius * math.cos(theta),
                y,
                cz + row_radius * math.sin(theta),
            ))

    faces = []
    for s in range(segments):  # side (CCW seen from outside)
        faces.append((0, ring(1, s + 1), ring(1, s)))
    for row in range(1, rings):  # side quads between rows
        for s in range(segments):
            a, b = ring(row, s), ring(row, s + 1)
            c, d = ring(row + 1, s + 1), ring(row + 1, s)
            faces.append((a, b, c))
            faces.append((a, c, d))
    if capped:
        for s in range(segments):  # base cap faces -Y
            faces.append((1, ring(rings, s), ring(rings, s + 1)))
    return Mesh(vertices, faces, name='cone')


def torus(R=1.0, r=0.3, seg1=32, seg2=16, center=(0.0, 0.0, 0.0)):
    """Torus around the Y axis: *R* ring radius, *r* tube radius."""
    seg1 = max(3, int(seg1))
    seg2 = max(3, int(seg2))
    cx, cy, cz = center
    vertices = []
    for i in range(seg1):
        theta = 2.0 * math.pi * i / float(seg1)
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(seg2):
            phi = 2.0 * math.pi * j / float(seg2)
            cp, sp = math.cos(phi), math.sin(phi)
            vertices.append((
                cx + (R + r * cp) * ct,
                cy + r * sp,
                cz + (R + r * cp) * st,
            ))

    def vid(i, j):
        return (i % seg1) * seg2 + (j % seg2)

    faces = []
    for i in range(seg1):
        for j in range(seg2):
            a, b = vid(i, j), vid(i + 1, j)
            c, d = vid(i + 1, j + 1), vid(i, j + 1)
            faces.append((a, d, c))
            faces.append((a, c, b))
    return Mesh(vertices, faces, name='torus')
