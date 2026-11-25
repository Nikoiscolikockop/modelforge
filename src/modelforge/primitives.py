"""Quad-correct primitive meshes.

Every primitive builds real topology (not stacked triangle soup): cylinders
and spheres use quad side strips with ngon caps/poles, icospheres use
geodesic triangle subdivision with welded seams. All faces wind CCW outward,
so signed volume is positive and normals point outward by construction.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .halfedge import Mesh, Vert

__all__ = [
    "plane", "grid", "cube", "circle", "uv_sphere", "ico_sphere",
    "cylinder", "cone", "torus", "wedge", "quad",
]


def plane(size: Tuple[float, float] = (1.0, 1.0), name: str = "Plane") -> Mesh:
    """Single quad in the XY plane, normal +Z."""
    sx, sy = size
    m = Mesh(name)
    for co in ((-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0), (-sx / 2, sy / 2, 0)):
        m.new_vert(co)
    m.new_face([m.verts[0], m.verts[1], m.verts[2], m.verts[3]])
    return m


def quad(size: Tuple[float, float] = (1.0, 1.0)) -> Mesh:
    return plane(size)


def grid(size: Tuple[float, float] = (2.0, 2.0), res: Tuple[int, int] = (8, 8),
         name: str = "Grid") -> Mesh:
    """Subdivided plane, ``res = (x, y)`` quads, normal +Z."""
    sx, sy = size
    nx, ny = max(int(res[0]), 1), max(int(res[1]), 1)
    m = Mesh(name)
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            m.new_vert((-sx / 2 + sx * ix / nx, -sy / 2 + sy * iy / ny, 0.0))
    for iy in range(ny):
        for ix in range(nx):
            i0 = iy * (nx + 1) + ix
            i1 = i0 + 1
            i2 = i0 + (nx + 1) + 1
            i3 = i0 + (nx + 1)
            m.new_face([m.verts[i0], m.verts[i1], m.verts[i2], m.verts[i3]])
    return m


def cube(size: Tuple[float, float, float] = (1.0, 1.0, 1.0), name: str = "Cube") -> Mesh:
    """Six-quad cube (a real cuboid, not a triangle soup)."""
    sx, sy, sz = (np.asarray(size, dtype=np.float64) / 2.0)
    m = Mesh(name)
    co = [
        (-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),   # bottom
        (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz),       # top
    ]
    for c in co:
        m.new_vert(c)
    faces = [
        [0, 3, 2, 1],  # bottom (-Z)
        [4, 5, 6, 7],  # top (+Z)
        [0, 1, 5, 4],  # front (-Y)
        [1, 2, 6, 5],  # right (+X)
        [2, 3, 7, 6],  # back (+Y)
        [3, 0, 4, 7],  # left (-X)
    ]
    for f in faces:
        m.new_face([m.verts[i] for i in f])
    return m


def wedge(size: Tuple[float, float, float] = (1.0, 1.0, 1.0), name: str = "Wedge") -> Mesh:
    """Triangular prism (right-angle wedge): useful hard-surface corner element."""
    sx, sy, sz = (np.asarray(size, dtype=np.float64) / 2.0)
    m = Mesh(name)
    A_ = m.new_vert((-sx, -sy, -sz)); B_ = m.new_vert((sx, -sy, -sz)); C_ = m.new_vert((-sx, -sy, sz))
    A2 = m.new_vert((-sx, sy, -sz)); B2 = m.new_vert((sx, sy, -sz)); C2 = m.new_vert((-sx, sy, sz))
    m.new_face([A_, B_, C_])            # -Y triangle end
    m.new_face([C2, B2, A2])            # +Y triangle end
    m.new_face([A2, B2, B_, A_])        # bottom (-Z)
    m.new_face([B_, B2, C2, C_])        # sloped face (+X/+Z)
    m.new_face([C_, C2, A2, A_])        # vertical back (-X)
    return m


def circle(vertices: int = 32, radius: float = 1.0, fill: str = "ngon",
           name: str = "Circle") -> Mesh:
    """XY circle; ``fill`` in {'ngon', 'trifan', 'nothing'}."""
    n = max(int(vertices), 3)
    m = Mesh(name)
    ring = []
    for j in range(n):
        a = 2 * math.pi * j / n
        ring.append(m.new_vert((radius * math.cos(a), radius * math.sin(a), 0.0)))
    if fill == "ngon":
        m.new_face(ring)
    elif fill == "trifan":
        c = m.new_vert((0.0, 0.0, 0.0))
        for j in range(n):
            m.new_face([c, ring[(j + 1) % n], ring[j]])
    elif fill == "nothing":
        pass
    else:
        raise ValueError(f"unknown fill {fill!r}")
    return m


def cylinder(vertices: int = 32, radius: float = 1.0, depth: float = 2.0,
             cap: bool = True, name: str = "Cylinder") -> Mesh:
    """Z-axis cylinder with quad sides and ngon caps."""
    return cone(vertices=vertices, radius1=radius, radius2=radius, depth=depth,
                cap=cap, name=name)


def cone(vertices: int = 32, radius1: float = 1.0, radius2: float = 0.0,
         depth: float = 2.0, cap: bool = True, name: str = "Cone") -> Mesh:
    """Z-axis cone/frustum from ``radius1`` (bottom, z=-depth/2) to ``radius2``
    (top, z=+depth/2). ``radius2 == 0`` produces a true apex.
    """
    n = max(int(vertices), 3)
    h = float(depth)
    m = Mesh(name)
    bottom = [m.new_vert((radius1 * math.cos(2 * math.pi * j / n),
                          radius1 * math.sin(2 * math.pi * j / n), -h / 2))
              for j in range(n)]
    apex = None
    top: list = []
    if radius2 == 0.0:
        apex = m.new_vert((0.0, 0.0, h / 2))
    else:
        top = [m.new_vert((radius2 * math.cos(2 * math.pi * j / n),
                           radius2 * math.sin(2 * math.pi * j / n), h / 2))
               for j in range(n)]
    for j in range(n):
        jn = (j + 1) % n
        if apex is not None:
            m.new_face([bottom[j], bottom[jn], apex])
        else:
            m.new_face([bottom[j], bottom[jn], top[jn], top[j]])
    if cap:
        m.new_face(list(reversed(bottom)))  # bottom cap: outward -Z
        if apex is None:
            m.new_face(list(top))           # top cap: outward +Z
    return m


def uv_sphere(segments: int = 32, rings: int = 16, radius: float = 1.0,
              name: str = "Sphere") -> Mesh:
    """UV sphere: quad body, triangle-fan poles (Blender-style topology)."""
    n = max(int(segments), 4)
    r = max(int(rings), 3)
    m = Mesh(name)
    south = m.new_vert((0.0, 0.0, -radius))
    north = m.new_vert((0.0, 0.0, radius))
    rows: list = []  # built bottom -> top
    for i in range(1, r):
        phi = math.pi * (r - i) / r
        z = radius * math.cos(phi)
        rr = radius * math.sin(phi)
        rows.append([m.new_vert((rr * math.cos(2 * math.pi * j / n), rr * math.sin(2 * math.pi * j / n), z))
                     for j in range(n)])
    # quad bands (cylinder-style winding, outward normals)
    for i in range(len(rows) - 1):
        lo, hi = rows[i], rows[i + 1]
        for j in range(n):
            jn = (j + 1) % n
            m.new_face([lo[j], lo[jn], hi[jn], hi[j]])
    # pole triangle fans
    for j in range(n):
        jn = (j + 1) % n
        m.new_face([south, rows[0][jn], rows[0][j]])   # outward -Z
        m.new_face([north, rows[-1][j], rows[-1][jn]])  # outward +Z
    return m


def ico_sphere(subdivisions: int = 2, radius: float = 1.0, name: str = "Icosphere") -> Mesh:
    """Geodesic icosphere with welded subdivision (triangles)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    m = Mesh(name)
    for v in verts:
        m.new_vert(v)
    for f in faces:
        m.new_face([m.verts[i] for i in f])

    for _ in range(max(int(subdivisions), 0)):
        edge_mid: dict = {}

        def midpoint(a: Vert, b: Vert) -> Vert:
            key = (min(a.index, b.index), max(a.index, b.index))
            if key not in edge_mid:
                edge_mid[key] = m.new_vert((a.co + b.co) / 2.0)
            return edge_mid[key]

        new_faces = []
        for f in m.faces:
            vs = f.verts()
            a, b, c = vs
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.append([a, ab, ca])
            new_faces.append([ab, b, bc])
            new_faces.append([ca, bc, c])
            new_faces.append([ab, bc, ca])
        old = list(m.faces)
        m.remove_faces(old)
        m.garbage_collect()
        for fv in new_faces:
            m.new_face(fv)
    # project to sphere
    for v in m.verts:
        n = float(np.linalg.norm(v.co))
        v.co = v.co / n * radius
    # drop parent edges orphaned by subdivision (their loops migrated away)
    for e in [e for e in m.edges if e is not None and e.is_wire]:
        m.remove_edge(e)
    m.garbage_collect()
    return m


def torus(major_segments: int = 32, minor_segments: int = 16,
          major_radius: float = 1.0, minor_radius: float = 0.4,
          name: str = "Torus") -> Mesh:
    """Genus-1 quad torus around the Z axis."""
    nu = max(int(major_segments), 3)
    nv = max(int(minor_segments), 3)
    R, r = float(major_radius), float(minor_radius)
    m = Mesh(name)
    grid_v = []
    for i in range(nu):
        u = 2 * math.pi * i / nu
        ring = []
        for j in range(nv):
            v = 2 * math.pi * j / nv
            rr = R + r * math.cos(v)
            ring.append(m.new_vert((rr * math.cos(u), rr * math.sin(u), r * math.sin(v))))
        grid_v.append(ring)
    for i in range(nu):
        i_n = (i + 1) % nu
        for j in range(nv):
            j_n = (j + 1) % nv
            m.new_face([grid_v[i][j], grid_v[i_n][j], grid_v[i_n][j_n], grid_v[i][j_n]])
    return m
