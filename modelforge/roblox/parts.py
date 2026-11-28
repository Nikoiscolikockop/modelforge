"""Mesh voxelization into Roblox parts and ready-to-play game templates.

- :func:`mesh_to_parts` voxelizes a :class:`modelforge.core.mesh.Mesh`
  and greedy-merges occupied cells into boxes along X, then Y, then Z.
- :func:`add_mesh_to_place` stamps those boxes into a RobloxPlace.
- :func:`game_template` (alias :func:`build_game`) builds a playable
  baseplate arena with walls, spawn, welcome GUI and a leaderstats
  script.
"""

import math

from .rbxlx import RobloxPlace
from .ui import ScreenGui

__all__ = ['mesh_to_parts', 'add_mesh_to_place', 'game_template',
           'build_game', 'SCORE_KEEPER_SCRIPT']

SCORE_KEEPER_SCRIPT = """\
-- ScoreKeeper: gives every player a leaderstats folder with a Score value.
local Players = game:GetService("Players")

local function onPlayerAdded(player)
	local leaderstats = Instance.new("Folder")
	leaderstats.Name = "leaderstats"
	leaderstats.Parent = player

	local score = Instance.new("IntValue")
	score.Name = "Score"
	score.Value = 0
	score.Parent = leaderstats
end

Players.PlayerAdded:Connect(onPlayerAdded)

-- Handle players already present when this script runs.
for _, player in ipairs(Players:GetPlayers()) do
	onPlayerAdded(player)
end
"""


def _mesh_arrays(mesh):
    """Extract ``(vertices, faces)`` from a mesh-like object.

    Supports the common attribute names used across ModelForge mesh
    classes so the module works with any contract-compliant core Mesh.
    """
    vertices = None
    for attr in ('vertices', 'verts', 'positions'):
        value = getattr(mesh, attr, None)
        if value:
            vertices = value
            break
    if vertices is None:
        getter = getattr(mesh, 'get_vertices', None)
        if callable(getter):
            vertices = getter()
    faces = None
    for attr in ('faces', 'triangles', 'indices', 'tris'):
        value = getattr(mesh, attr, None)
        if value:
            faces = value
            break
    if faces is None:
        getter = getattr(mesh, 'get_faces', None)
        if callable(getter):
            faces = getter()
    if vertices is None or faces is None:
        raise TypeError('mesh object %r does not expose vertices/faces'
                        % (mesh,))
    vertices = [(float(v[0]), float(v[1]), float(v[2])) for v in vertices]
    faces = [(int(f[0]), int(f[1]), int(f[2])) for f in faces]
    return vertices, faces


def _merge_runs(cells):
    """Greedy-merge occupied grid cells into axis-aligned boxes.

    Stage 1 merges runs along X, stage 2 along Y, stage 3 along Z.
    Returns ``[(i0, i1, j0, j1, k0, k1), ...]`` grid ranges.
    """
    # ---- stage 1: merge along X -------------------------------------------
    by_jk = {}
    for (i, j, k) in cells:
        by_jk.setdefault((j, k), set()).add(i)
    xruns = []  # (i0, i1, j, k)
    for (j, k), iset in by_jk.items():
        ordered = sorted(iset)
        start = prev = ordered[0]
        for i in ordered[1:]:
            if i == prev + 1:
                prev = i
                continue
            xruns.append((start, prev, j, k))
            start = prev = i
        xruns.append((start, prev, j, k))

    # ---- stage 2: merge along Y -------------------------------------------
    by_ik = {}
    for (i0, i1, j, k) in xruns:
        by_ik.setdefault((i0, i1, k), set()).add(j)
    yruns = []  # (i0, i1, j0, j1, k)
    for (i0, i1, k), jset in by_ik.items():
        ordered = sorted(jset)
        start = prev = ordered[0]
        for j in ordered[1:]:
            if j == prev + 1:
                prev = j
                continue
            yruns.append((i0, i1, start, prev, k))
            start = prev = j
        yruns.append((i0, i1, start, prev, k))

    # ---- stage 3: merge along Z -------------------------------------------
    by_ij = {}
    for (i0, i1, j0, j1, k) in yruns:
        by_ij.setdefault((i0, i1, j0, j1), set()).add(k)
    boxes = []  # (i0, i1, j0, j1, k0, k1)
    for (i0, i1, j0, j1), kset in by_ij.items():
        ordered = sorted(kset)
        start = prev = ordered[0]
        for k in ordered[1:]:
            if k == prev + 1:
                prev = k
                continue
            boxes.append((i0, i1, j0, j1, start, prev))
            start = prev = k
        boxes.append((i0, i1, j0, j1, start, prev))
    return boxes


def mesh_to_parts(mesh, voxel_size=1.0, max_parts=2000):
    """Voxelize *mesh* and merge cells into box part descriptors.

    Sampling walks barycentric steps of ``voxel_size * 0.5`` across each
    triangle (covering edges and interior) and marks the grid cell under
    each sample.  Returns a list of dicts::

        {'size': (sx, sy, sz), 'position': (cx, cy, cz)}

    with sizes/positions in world units, capped at *max_parts* entries.
    """
    voxel_size = float(voxel_size)
    if voxel_size <= 0:
        raise ValueError('voxel_size must be > 0, got %r' % (voxel_size,))
    max_parts = int(max_parts)
    if max_parts <= 0:
        raise ValueError('max_parts must be > 0, got %r' % (max_parts,))
    vertices, faces = _mesh_arrays(mesh)
    if not vertices or not faces:
        return []

    min_x = min(v[0] for v in vertices)
    min_y = min(v[1] for v in vertices)
    min_z = min(v[2] for v in vertices)

    cells = set()
    step = voxel_size * 0.5

    def _mark(point):
        gi = int(math.floor((point[0] - min_x) / voxel_size))
        gj = int(math.floor((point[1] - min_y) / voxel_size))
        gk = int(math.floor((point[2] - min_z) / voxel_size))
        cells.add((gi, gj, gk))

    for face in faces:
        a = vertices[face[0]]
        b = vertices[face[1]]
        c = vertices[face[2]]
        longest = max(_distance(a, b), _distance(b, c), _distance(a, c))
        n = max(1, min(512, int(math.ceil(longest / step))))
        for ia in range(n + 1):
            u = ia / float(n)
            for ib in range(n - ia + 1):
                v = ib / float(n)
                w = 1.0 - u - v
                _mark((u * a[0] + v * b[0] + w * c[0],
                       u * a[1] + v * b[1] + w * c[1],
                       u * a[2] + v * b[2] + w * c[2]))

    parts = []
    for (i0, i1, j0, j1, k0, k1) in _merge_runs(cells):
        sx = (i1 - i0 + 1) * voxel_size
        sy = (j1 - j0 + 1) * voxel_size
        sz = (k1 - k0 + 1) * voxel_size
        cx = min_x + (i0 + i1 + 1) * voxel_size * 0.5
        cy = min_y + (j0 + j1 + 1) * voxel_size * 0.5
        cz = min_z + (k0 + k1 + 1) * voxel_size * 0.5
        parts.append({'size': (sx, sy, sz), 'position': (cx, cy, cz)})
        if len(parts) >= max_parts:
            break
    return parts


def _distance(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
                     + (p[2] - q[2]) ** 2)


def add_mesh_to_place(place, mesh, name, color, voxel_size=1.0,
                      position=(0, 0, 0), yaw_deg=0):
    """Voxelize *mesh* and add each merged box as a Part named ``name_i``.

    Positions are offset by *position*; sizes are already in world units
    (cell count * voxel_size).  Returns *place* for chaining.
    """
    boxes = mesh_to_parts(mesh, voxel_size=voxel_size)
    ox, oy, oz = position
    for idx, box in enumerate(boxes):
        cx, cy, cz = box['position']
        place.add_part(
            name='%s_%d' % (name, idx),
            size=box['size'],
            position=(cx + ox, cy + oy, cz + oz),
            yaw_deg=yaw_deg,
            color=color,
        )
    return place


def game_template(name='MyGame', width=64, length=64):
    """Build a playable arena place: baseplate, Neon walls, spawn,
    welcome GUI and the ScoreKeeper leaderstats script."""
    place = RobloxPlace(name=str(name))

    # Baseplate: top surface sits at y = 0.
    place.add_part(name='Baseplate', size=(width, 1, length),
                   position=(0.0, -0.5, 0.0), color='#3f9d4f',
                   material='Grass')

    # Four border walls (Neon), 8 studs tall, centered on the baseplate.
    wall_height = 8.0
    wall_thickness = 2.0
    center_y = wall_height * 0.5
    place.add_part(name='WallNorth', size=(width, wall_height, wall_thickness),
                   position=(0.0, center_y, -length * 0.5), color='#1f6feb',
                   material='Neon')
    place.add_part(name='WallSouth', size=(width, wall_height, wall_thickness),
                   position=(0.0, center_y, length * 0.5), color='#1f6feb',
                   material='Neon')
    place.add_part(name='WallEast', size=(wall_thickness, wall_height, length),
                   position=(width * 0.5, center_y, 0.0), color='#1f6feb',
                   material='Neon')
    place.add_part(name='WallWest', size=(wall_thickness, wall_height, length),
                   position=(-width * 0.5, center_y, 0.0), color='#1f6feb',
                   material='Neon')

    # Spawn pad on top of the baseplate.
    place.add_spawn(position=(0.0, 0.5, 0.0), size=(6, 1, 6))

    # Welcome GUI: rounded panel, title label and a Play button.
    gui = ScreenGui(name='WelcomeGui')
    panel = gui.frame(name='WelcomeFrame', position=(10, 10), size=(240, 120),
                      bg='#0f1420', transparency=0.15, corner_radius=12)
    panel.textlabel(name='WelcomeLabel', text='Welcome to ' + str(name),
                    position=(10, 16), size=(220, 40), bg='transparent',
                    text_color='#ffffff', text_size=22, font='GothamBold',
                    text_x_alignment='Center')
    panel.textbutton(name='PlayButton', text='Play', position=(70, 72),
                     size=(100, 34), bg='#1f6feb', text_color='#ffffff',
                     text_size=20, corner_radius=8, hover_hint='Start playing')
    place.set_gui(gui)

    # Leaderstats script under ServerScriptService.
    place.add_script('ScoreKeeper', SCORE_KEEPER_SCRIPT, kind='Script')
    return place


# Convenience alias.
build_game = game_template
