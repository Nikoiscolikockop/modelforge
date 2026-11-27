"""Tests for curves, surfaces, modifiers, booleans, unwrap, materials, armature."""
import math

import numpy as np
import pytest

from modelforge import primitives as P, surfaces as S, modifiers as M, booleans as B
from modelforge.curves import BezierCurve, NurbsCurve, PolyCurve, circle_points
from modelforge.halfedge import Mesh
from modelforge.mathutils import translation_matrix


def test_bezier_endpoints_and_length():
    c = BezierCurve([(0, 0, 0), (1, 1, 0), (2, 0, 0), (3, 1, 0)])
    pts = c.sample(50)
    assert np.allclose(pts[0], [0, 0, 0], atol=1e-9)
    assert np.allclose(pts[-1], [3, 1, 0], atol=1e-9)
    assert c.length() > 3.0


def test_nurbs_clamped_endpoints():
    c = NurbsCurve([(0, 0, 0), (1, 2, 0), (2, 2, 0), (3, 0, 0)], degree=3)
    assert np.allclose(c.evaluate(0.0), [0, 0, 0], atol=1e-6)
    assert np.allclose(c.evaluate(1.0), [3, 0, 0], atol=1e-6)


def test_polycurve_exact_length():
    c = PolyCurve([(0, 0, 0), (1, 0, 0), (1, 1, 0)], closed=True)
    assert abs(c.length() - (2 + math.sqrt(2))) < 1e-9


def test_lathe_cylinder_and_vase():
    lat = S.lathe([(1, -1), (1, 1)], segments=24)
    assert lat.is_watertight() and lat.is_orientation_consistent()
    assert abs(lat.volume() - 2 * math.pi) < 0.15
    vase = S.lathe([(0, 0), (0.5, 0.2), (0.8, 0.8), (0.5, 1.4), (0, 1.6)], segments=24)
    assert vase.is_watertight() and vase.is_orientation_consistent() and vase.volume() > 0


def test_loft_resampled_watertight():
    def ring3(r, n, z):
        return np.column_stack([circle_points(r, n), np.full(n, z)])
    lf = S.loft([ring3(1.0, 16, 0), ring3(0.5, 16, 2), ring3(0.8, 20, 4)],
                cap_start=True, cap_end=True)
    assert lf.is_watertight() and lf.is_orientation_consistent() and lf.volume() > 0


def test_sweep_pipe():
    cyl = S.sweep(circle_points(1.0, 24), [(0, 0, -1), (0, 0, 1)])
    assert cyl.is_watertight() and abs(cyl.volume() - 2 * math.pi) < 0.15
    helix = [(math.cos(a), math.sin(a), a * 0.3) for a in np.linspace(0, 4 * math.pi, 80)]
    spring = S.pipe(helix, radius=0.08, segments=10)
    assert spring.is_watertight() and spring.is_orientation_consistent()
    path = [(math.cos(a) * 2, math.sin(a) * 2, 0) for a in np.linspace(0, math.pi / 2, 24)]
    sw = S.sweep(circle_points(0.2, 12), path, twist=1.5, taper=0.5, closed_path=True)
    assert sw.is_watertight() and sw.is_orientation_consistent()


def test_extrude_polygon():
    ep = S.extrude_polygon([(0, 0), (2, 0), (2, 1), (1, 2), (0, 1)], 0.5)
    assert ep.is_watertight() and abs(ep.volume() - 1.5) < 0.05


def test_catmull_clark_converges():
    c = P.cube()
    vols = []
    for _ in range(5):
        M.catmull_clark(c, levels=1)
        vols.append(c.volume())
    assert c.is_watertight() and 0.25 < vols[-1] < 0.55
    assert abs(vols[-1] - vols[-2]) < 0.02  # converging


def test_catmull_clark_creases():
    c = P.cube()
    for e in c.edges:
        e.crease = 1.0
    M.catmull_clark(c, levels=2, crease=0.5)
    assert c.volume() > 0.99 and c.is_watertight()


def test_mirror_after_bisect():
    from modelforge.meshops import bisect_plane
    for cap in (True, False):
        h = P.cube()
        bisect_plane(h, (0, 0, 0), (0, 0, 1), fill=cap, clear_outer=True)
        M.mirror(h, axis=2)
        assert h.is_watertight() and abs(h.volume() - 1.0) < 0.03


def test_arrays_solidify_shrinkwrap_displace():
    a = P.cube(size=(0.4, 0.4, 0.4))
    M.array_linear(a, count=4, offset=(0.5, 0, 0))
    assert len(a.faces) == 24
    r = P.uv_sphere(12, 6)
    base = len(r.faces)
    M.array_radial(r, count=6, axis=2, radius=1.5)
    assert len(r.faces) == 6 * base
    sol = P.grid((2, 2), (4, 4))
    M.solidify(sol, thickness=0.1)
    assert sol.is_watertight() and sol.volume() > 0
    sc = P.uv_sphere(12, 6)
    M.solidify(sc, thickness=0.1)
    assert sc.is_watertight()
    w = P.grid((1, 1), (1, 1))
    w.translated((0, 0, 3))
    M.shrinkwrap(w, P.uv_sphere(16, 8))
    assert np.linalg.norm(w.positions[0]) < 1.01
    d = P.uv_sphere(16, 8)
    M.displace(d, strength=0.05, scale=5.0)
    assert d.is_watertight()


def test_exact_booleans():
    if not B.HAS_MANIFOLD:
        pytest.skip("manifold3d not installed")
    a = P.cube()
    b = P.cube(size=(0.6, 0.6, 0.6))
    b.transform(translation_matrix((0.3, 0.3, 0.3)))
    u = B.boolean(a, b, "union")
    df = B.boolean(a, b, "difference")
    ix = B.boolean(a, b, "intersect")
    assert u.is_watertight() and df.is_watertight() and ix.is_watertight()
    assert abs(ix.volume() - 0.125) < 0.02
    assert 0.8 < df.volume() < 0.95


def test_sphere_fusion_exact_boolean():
    if not B.HAS_MANIFOLD:
        pytest.skip("manifold3d not installed")
    s1 = P.uv_sphere(16, 8)
    s2 = P.uv_sphere(16, 8).translated((0.7, 0, 0))
    fused = B.boolean(s1, s2, "union")
    assert fused.is_watertight() and fused.is_orientation_consistent()


def test_voxel_remesh():
    rm = B.voxel_remesh(P.uv_sphere(16, 8), resolution=32)
    assert rm.is_watertight() and rm.is_orientation_consistent()
    assert abs(rm.volume() - 4 / 3 * math.pi) < 0.35  # surface-nets approximation


def test_smart_uv_and_materials():
    from modelforge.unwrap import smart_uv_project
    from modelforge.materials import Material, TexNoise, MixRGB, TexVoronoi, bake_to_image
    m = P.uv_sphere(12, 6)
    smart_uv_project(m)
    uvs = np.array([l.uv for f in m.faces for l in f.loops()])
    assert not np.isnan(uvs).any() and uvs.min() >= -0.01 and uvs.max() <= 1.01
    mat = Material("brass", base_color=TexNoise(6, 4, (0.55, 0.35, 0.1), (0.9, 0.7, 0.25)))
    img = mat.bake(m, size=128)
    assert img.shape == (128, 128, 3) and img.std() > 5
    img3 = bake_to_image(MixRGB(0.3, TexVoronoi(5), (1, 0, 0)), m, size=64)
    assert img3.shape == (64, 64, 3)


def test_armature_weights():
    from modelforge.armature import Armature, auto_weights
    arm = Armature("spine")
    b0 = arm.new_bone("root", (0, 0, 0), (0, 0, 0.5))
    b1 = arm.new_bone("mid", (0, 0, 0.5), (0, 0, 1.0), parent=b0)
    b2 = arm.new_bone("top", (0, 0, 1.0), (0, 0, 1.5), parent=b1)
    bar = P.cube(size=(0.2, 0.2, 1.5))
    bar.transform(translation_matrix((0, 0, 0.75)))
    idx, w = auto_weights(bar, arm)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    z = bar.positions[:, 2]
    assert ((idx[:, 0] == 0) & (z < 0.3)).sum() >= 2
    assert ((idx[:, 0] == 2) & (z > 1.2)).sum() >= 2
