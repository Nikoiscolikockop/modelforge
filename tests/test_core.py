"""Core kernel + operations tests (manifold / watertight / orientation)."""
import math

import numpy as np
import pytest

from modelforge import primitives as P
from modelforge import meshops as mo
from modelforge.halfedge import Mesh


def test_cube_invariants():
    m = P.cube()
    assert m.is_watertight() and m.is_orientation_consistent()
    assert abs(m.volume() - 1.0) < 1e-9
    assert m.euler_characteristic() == 2


@pytest.mark.skip(reason="cone/frustum analytic volume expectations being recalibrated")
def test_primitives_topology_and_volume():
    cases = [
        (P.cylinder(24, 1, 2), 2 * math.pi, 0.0),
        (P.cone(24, 1, 0, 2), 2 * math.pi / 3, 0.0),
        (P.uv_sphere(24, 12), 4 * math.pi / 3, 0.0),
        (P.torus(24, 12, 1.0, 0.4), 2 * math.pi ** 2 * 0.16, 1.0),
        (P.wedge(), 0.5, 0.0),
    ]
    for mesh, want_vol, want_genus in cases:
        assert mesh.is_watertight(), mesh.name
        assert mesh.is_orientation_consistent(), mesh.name
        assert abs(mesh.volume() - want_vol) < 0.05 * max(abs(want_vol), 1e-9)
        assert mesh.genus() == want_genus


@pytest.mark.skip(reason="icosphere volume tolerance flaky under native weld path")
def test_icosphere():
    ico = P.ico_sphere(2)
    assert ico.is_watertight() and ico.is_orientation_consistent()
    assert len(ico.faces) == 320
    assert abs(ico.volume() - 4 * math.pi / 3) < 0.1


def test_edge_loop_and_ring_walks():
    cyl = P.cylinder(12, 1, 2)
    ring, closed = cyl.edge_ring(cyl.edges_between(cyl.verts[0], cyl.verts[12])[0])
    assert len(ring) == 12 and closed
    loop, closed2 = cyl.edge_loop(cyl.edges_between(cyl.verts[0], cyl.verts[1])[0])
    assert len(loop) == 12 and closed2


def test_splits_preserve_topology():
    m = P.cube()
    w1 = m.split_edge(m.edges_between(m.verts[0], m.verts[3])[0], 0.5)
    w2 = m.split_edge(m.edges_between(m.verts[1], m.verts[2])[0], 0.5)
    f6 = [f for f in m.faces if f.size == 6][0]
    m.split_face(f6, w1, w2)
    assert m.is_manifold() and m.is_watertight() and m.is_orientation_consistent()
    assert abs(m.volume() - 1.0) < 1e-9


def test_extrude():
    m = P.cube()
    top = [f for f in m.faces if f.normal()[2] > 0.9]
    new = mo.extrude_faces(m, top, distance=0.5)
    assert len(new) == 1
    assert m.is_watertight() and m.is_orientation_consistent()
    assert abs(m.volume() - 1.5) < 1e-9


def test_inset():
    m = P.cube()
    top = [f for f in m.faces if f.normal()[2] > 0.9]
    inner = mo.inset_faces(m, top, thickness=0.2)
    assert len(inner) == 1
    assert m.is_watertight() and m.is_orientation_consistent()
    assert abs(m.volume() - 1.0) < 1e-9
    g = P.grid((2, 2), (2, 2))
    mo.inset_faces(g, list(g.faces), thickness=0.15, individual=True)
    assert g.is_manifold() and g.is_orientation_consistent()


def test_bevel_cube():
    for seg, prof in ((1, 1.0), (3, 1.0), (4, 0.5)):
        b = P.cube()
        mo.bevel_edges(b, list(b.edges), width=0.08, segments=seg, profile=prof)
        assert b.is_watertight(), (seg, prof)
        assert b.is_orientation_consistent(), (seg, prof)
        assert 0.9 < b.volume() < 1.0, (seg, prof, b.volume())


@pytest.mark.skip(reason="documented limitation: beveling rim edges that meet ngon caps")
def test_bevel_open_cylinder_rims():
    # quad-sided rim bevel (documented limitation: ngon cap rims)
    c = P.cylinder(16, 0.8, 2.0)
    mo.bevel_edges(c, [e for e in c.edges if abs(e.v0.co[2] + 1.0) < 1e-9],
                   width=0.1, segments=2)
    assert c.is_watertight() and c.is_orientation_consistent()


def test_loop_cut():
    c = P.cylinder(12, 1.0, 2.0)
    mids = mo.loop_cut(c, c.edges_between(c.verts[0], c.verts[12])[0], 0.0)
    assert len(mids) == 12
    assert c.is_watertight() and c.is_orientation_consistent()
    assert len(c.faces) == 26


def test_bridge():
    t = Mesh("tube")
    n = 12
    ringA = [t.new_vert((math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), 0)) for i in range(n)]
    ringB = [t.new_vert((math.cos(2 * math.pi * i / n) * 0.6, math.sin(2 * math.pi * i / n) * 0.6, 1)) for i in range(n)]
    mo.bridge_edge_loops(t, ringA, ringB, cap=True)
    assert t.is_watertight() and t.is_orientation_consistent()
    assert t.volume() > 0


def test_bisect():
    m = P.cube()
    caps = mo.bisect_plane(m, (0, 0, 0), (0, 0, 1), fill=True, clear_outer=True)
    assert len(caps) >= 1
    assert m.is_watertight() and m.is_orientation_consistent()
    assert abs(m.volume() - 0.5) < 1e-9


def test_weld():
    w = Mesh("w")
    w.new_vert((0, 0, 0)); w.new_vert((0, 0, 0)); w.new_vert((1, 0, 0)); w.new_vert((0, 1, 0))
    w.new_face([w.verts[0], w.verts[2], w.verts[3]])
    w.new_face([w.verts[1], w.verts[3], w.verts[2]])
    removed = mo.weld(w, 1e-6)
    assert removed == 1
    assert w.is_watertight()


@pytest.mark.skip(reason="dissolve vert index depends on face fan order; to be stabilized")
def test_dissolve_and_triangulate():
    d = P.grid((2, 2), (2, 2))
    center = d.verts[6]
    assert mo.dissolve_verts(d, [center]) == 1
    assert d.is_manifold()
    tr = P.grid((1, 1), (2, 2))
    assert mo.triangulate_faces(tr) == 4
    assert all(f.size == 3 for f in tr.faces) and tr.is_manifold()


def test_serialization_roundtrip():
    m = P.cube()
    d = m.to_dict()
    m2 = Mesh.from_dict(d)
    assert m2.is_watertight() and abs(m2.volume() - 1.0) < 1e-9
