"""Scatter & instancing: distribute props on ground planes, rings, grids
or directly on a surface mesh (e.g. trees on terrain).

All functions are deterministic given the same *seed*.  ``scatter()``
turns a prototype (``rock``, ``tree``, ``pine``, ``bush``, ``pillar``,
``gem``) into either one merged mesh (fast, one object) or individual
objects.  MFScript exposes this through the ``scatter`` verb::

    terrain as "Hills" size=14 subdiv=40 amplitude=1.4 water=0.2
    scatter on "Hills" as "Forest" kind=pine count=30 seed=7
"""

import math
import random

from .core.mesh import Mesh, merge_meshes

__all__ = ['ring_positions', 'grid_positions', 'random_positions',
           'on_surface', 'scatter', 'scatter_mesh', 'PROTOTYPES',
           'make_rock', 'make_tree', 'make_pine', 'make_bush',
           'make_pillar', 'make_gem']


# ---------------------------------------------------------------------------
# position generators (all return [(x, y, z), ...])
# ---------------------------------------------------------------------------
def ring_positions(radius, count, center=(0.0, 0.0, 0.0), start_deg=0.0):
    """Evenly spaced positions on a circle of *radius* around *center*."""
    radius = float(radius)
    count = max(0, int(count))
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    start = math.radians(float(start_deg))
    out = []
    for i in range(count):
        angle = start + 2.0 * math.pi * i / max(1, count)
        out.append((cx + radius * math.cos(angle), cy,
                    cz + radius * math.sin(angle)))
    return out


def grid_positions(cols, rows, spacing=(1.5, 0.0, 1.5),
                   center=(0.0, 0.0, 0.0), jitter=0.0, seed=None):
    """Regular grid of positions; *jitter* perturbs each cell (needs seed)."""
    cols = max(0, int(cols))
    rows = max(0, int(rows))
    sx = float(spacing[0]) if len(spacing) == 3 else float(spacing[0])
    sz = float(spacing[2]) if len(spacing) == 3 else float(spacing[1])
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    rng = random.Random(seed) if seed is not None and jitter > 0 else None
    out = []
    for row in range(rows):
        for col in range(cols):
            x = cx + (col - (cols - 1) * 0.5) * sx
            z = cz + (row - (rows - 1) * 0.5) * sz
            if rng is not None:
                x += rng.uniform(-jitter, jitter)
                z += rng.uniform(-jitter, jitter)
            out.append((x, cy, z))
    return out


def random_positions(extent, count, seed=1337, min_dist=0.5, y=0.0):
    """Jittered-grid "blue noise-ish" positions inside ``extent``.

    *extent* is ``(width, 0, depth)`` (centered on the origin).  Points
    keep at least *min_dist* apart where possible; the generator falls
    back to plain jittering after 40 failed tries per point so it always
    terminates.
    """
    extent = (float(extent[0]), float(extent[-1]))
    count = max(0, int(count))
    min_dist = float(min_dist)
    rng = random.Random(seed)
    if count == 0:
        return []
    cols = max(1, int(math.ceil(math.sqrt(count * extent[0] / max(1e-9,
                                                                extent[1])))))
    rows = max(1, int(math.ceil(count / float(cols))))
    cell_w = extent[0] / cols
    cell_d = extent[1] / rows
    radius = min(cell_w, cell_d) * 0.5
    min_dist = min(min_dist, radius * 1.9)
    cells = [(col, row) for row in range(rows) for col in range(cols)]
    rng.shuffle(cells)
    points = []
    for col, row in cells[:count]:
        for _attempt in range(40):
            x = (col + 0.5) * cell_w - extent[0] * 0.5 \
                + rng.uniform(-0.3, 0.3) * cell_w
            z = (row + 0.5) * cell_d - extent[1] * 0.5 \
                + rng.uniform(-0.3, 0.3) * cell_d
            if all((x - px) ** 2 + (z - pz) ** 2 >= min_dist * min_dist
                   for px, _, pz in points):
                break
        points.append((x, float(y), z))
    return points


def on_surface(mesh, count, seed=1337, up_min=0.5):
    """Sample random points on a mesh's upward-facing surface.

    Returns ``[(position, normal, face_index), ...]`` — positions are
    area-weighted random barycentric samples, so scattering a prop on a
    terrain object places it exactly on the terrain skin.  ``up_min``
    filters faces whose normal is not pointing up enough (world -Y is
    "up" is NOT assumed; the check is against +Y).
    """
    count = max(0, int(count))
    if count == 0 or not mesh.faces:
        return []
    normals = mesh.face_normals()
    weights = []
    usable = []
    for index, face in enumerate(mesh.faces):
        normal = normals[index] if index < len(normals) else (0, 1, 0)
        if normal[1] < up_min:
            continue
        if len(face) < 3:
            continue
        # polygon area proxy: sum of triangle areas from the first vertex
        verts = [mesh.verts[i] for i in face]
        area = 0.0
        for k in range(1, len(verts) - 1):
            ax = verts[k][0] - verts[0][0]
            ay = verts[k][1] - verts[0][1]
            az = verts[k][2] - verts[0][2]
            bx = verts[k + 1][0] - verts[0][0]
            by = verts[k + 1][1] - verts[0][1]
            bz = verts[k + 1][2] - verts[0][2]
            cx = ay * bz - az * by
            cy = az * bx - ax * bz
            cz = ax * by - ay * bx
            area += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        if area > 1e-12:
            usable.append((index, normal))
            weights.append(area)
    if not usable:
        return []
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        face_index, normal = rng.choices(usable, weights=weights, k=1)[0]
        verts = [mesh.verts[i] for i in mesh.faces[face_index][:3]]
        r1 = rng.random()
        r2 = rng.random()
        if r1 + r2 > 1.0:
            r1, r2 = 1.0 - r1, 1.0 - r2
        r3 = 1.0 - r1 - r2
        point = tuple(
            r1 * verts[0][k] + r2 * verts[1][k] + r3 * verts[2][k]
            for k in range(3))
        out.append((point, tuple(normal), face_index))
    return out


# ---------------------------------------------------------------------------
# prototypes: small props, built at origin, y=0 base
# ---------------------------------------------------------------------------
def _prop_from_parts(parts, name='prop'):
    merged = Mesh(name=name)
    for mesh in parts:
        merged.concat(mesh)
    merged.merge_vertices(1e-4)
    return merged


def make_rock(rng=None, scale=1.0):
    """A noise-displaced boulder."""
    from .core.primitives import icosphere
    from .core.modifiers import Displace
    from .core.noise import fbm2
    mesh = icosphere(radius=0.35 * scale, subdiv=1)
    mesh.scale(1.0, 0.7, 1.0)
    field = (lambda x, y, z: fbm2(x * 4.0 + 3.3, y * 4.0 + 7.7, 3))
    normals = mesh.vertex_normals()
    normals.extend([(0, 0, 0)] * (len(mesh.verts) - len(normals)))
    for i, v in enumerate(mesh.verts):
        d = field(v[0], v[1], v[2]) * 0.12 * scale
        v[0] += normals[i][0] * d
        v[1] += normals[i][1] * d
        v[2] += normals[i][2] * d
    mesh.recalc_normals()
    return mesh


def make_tree(rng=None, scale=1.0):
    """Round-crown tree: cylinder trunk + icosphere canopy."""
    from .core.primitives import cylinder, icosphere
    trunk = cylinder(radius=0.08 * scale, height=0.5 * scale, segments=7)
    trunk.translate(0, 0.25 * scale, 0)
    crown = icosphere(radius=0.34 * scale, subdiv=1)
    crown.translate(0, 0.78 * scale, 0)
    return _prop_from_parts([trunk, crown], name='tree')


def make_pine(rng=None, scale=1.0):
    """Conifer: trunk + two stacked cones."""
    from .core.primitives import cylinder, cone
    trunk = cylinder(radius=0.07 * scale, height=0.45 * scale, segments=7)
    trunk.translate(0, 0.22 * scale, 0)
    lower = cone(radius=0.32 * scale, height=0.65 * scale, segments=9)
    lower.translate(0, 0.72 * scale, 0)
    upper = cone(radius=0.21 * scale, height=0.55 * scale, segments=9)
    upper.translate(0, 1.2 * scale, 0)
    return _prop_from_parts([trunk, lower, upper], name='pine')


def make_bush(rng=None, scale=1.0):
    """Squashed icosphere shrub."""
    from .core.primitives import icosphere
    mesh = icosphere(radius=0.28 * scale, subdiv=1)
    mesh.scale(1.0, 0.62, 1.0)
    mesh.translate(0, 0.16 * scale, 0)
    return mesh


def make_pillar(rng=None, scale=1.0):
    """Broken column: cylinder + cap slab."""
    from .core.primitives import cylinder, cube
    column = cylinder(radius=0.13 * scale, height=0.85 * scale, segments=10)
    column.translate(0, 0.42 * scale, 0)
    cap = cube(size=0.34 * scale)
    cap.translate(0, 0.92 * scale, 0)
    tilt = (rng or random.Random(7)).uniform(-0.25, 0.25)
    column.rotate_z(tilt)
    return _prop_from_parts([column, cap], name='pillar')


def make_gem(rng=None, scale=1.0):
    """Elongated crystal gem."""
    from .core.primitives import icosphere
    mesh = icosphere(radius=0.22 * scale, subdiv=1)
    mesh.scale(0.8, 1.6, 0.8)
    mesh.translate(0, 0.34 * scale, 0)
    return mesh


PROTOTYPES = {
    'rock': make_rock,
    'tree': make_tree,
    'pine': make_pine,
    'bush': make_bush,
    'pillar': make_pillar,
    'gem': make_gem,
}

DEFAULT_COLORS = {
    'rock': '#8a8f98',
    'tree': '#3f7d3a',
    'pine': '#2f6b4f',
    'bush': '#4f8f45',
    'pillar': '#c9c2b2',
    'gem': '#7fd4ff',
}


def scatter_mesh(kind, positions, seed=1337, scale_min=0.7, scale_max=1.4,
                 rotate=True, name=None):
    """Merge *kind* prototypes at *positions* into one Mesh."""
    if kind not in PROTOTYPES:
        raise ValueError('unknown scatter kind %r (choose from %s)'
                         % (kind, ', '.join(sorted(PROTOTYPES))))
    factory = PROTOTYPES[kind]
    rng = random.Random(seed)
    out = Mesh(name=name or ('scattered_' + kind))
    for position in positions:
        scale = rng.uniform(scale_min, scale_max)
        mesh = factory(rng=rng, scale=scale)
        if rotate:
            mesh.rotate_y(rng.uniform(0.0, 2.0 * math.pi))
        mesh.translate(position[0], position[1], position[2])
        out.concat(mesh)
    out.merge_vertices(1e-6)
    return out


def scatter(builder, name, kind, positions, seed=1337, scale_min=0.7,
            scale_max=1.4, rotate=True, merge=True, color=None):
    """Place scattered props into *builder*.

    With ``merge=True`` (default) returns a single Object containing all
    copies — cheap to render and export.  With ``merge=False`` returns
    the list of individual Objects (use for per-instance animation).
    """
    if merge:
        mesh = scatter_mesh(kind, positions, seed=seed,
                            scale_min=scale_min, scale_max=scale_max,
                            rotate=rotate, name=name)
        return builder.add_mesh(mesh, name=name,
                                color=color or DEFAULT_COLORS.get(kind))
    rng = random.Random(seed)
    factory = PROTOTYPES[kind]
    objects = []
    for i, position in enumerate(positions):
        scale = rng.uniform(scale_min, scale_max)
        mesh = factory(rng=rng, scale=scale)
        if rotate:
            mesh.rotate_y(rng.uniform(0.0, 2.0 * math.pi))
        mesh.translate(position[0], position[1], position[2])
        objects.append(builder.add_mesh(
            mesh, name='%s.%d' % (name, i),
            color=color or DEFAULT_COLORS.get(kind)))
    return objects
