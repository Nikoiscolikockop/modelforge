"""Tests for the core mesh kernel: primitives, ops, topology, curves."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.core import curves, matrix, noise, primitives
from modelforge.core.mesh import Mesh, merge_meshes
from modelforge.core.modifiers import (Array, Displace, Mirror, Smooth,
                                       Solidify, Subdivide,
                                       modifier_from_dict, modifier_to_dict)
from modelforge.core.armature import Armature
from modelforge.core.material import Material, parse_color
from modelforge.core.scene import Camera, Light, Object, Scene


def cube_mesh():
    return primitives.cube(size=2.0)


class PrimitiveTests(unittest.TestCase):
    def test_cube_counts(self):
        cube = cube_mesh()
        self.assertEqual(cube.vertex_count(), 8)
        self.assertEqual(cube.face_count(), 12)  # 6 quads -> 12 triangles

    def test_sphere_counts_and_bounds(self):
        sphere = primitives.sphere(radius=1.0, segments=16, rings=8)
        self.assertGreater(sphere.face_count(), 16)
        (mnx, mny, mnz), (mxx, mxy, mxz) = sphere.bounds()
        self.assertAlmostEqual(max(abs(mny), abs(mxy)), 1.0, places=5)

    def test_short_kwargs_aliases(self):
        sphere = primitives.sphere(r=1.0, seg=16, rings=8)
        cyl = primitives.cylinder(r=0.5, h=1.0, seg=12)
        cone = primitives.cone(r=0.5, h=1.0, seg=12)
        for mesh in (sphere, cyl, cone):
            self.assertGreater(mesh.face_count(), 0)

    def test_torus_circle_grid_icosphere(self):
        torus = primitives.torus(R=1.0, r=0.3, seg1=12, seg2=6)
        circle = primitives.circle(r=1.0, seg=8)
        grid = primitives.grid(size=2.0, subdiv=4)
        ico = primitives.icosphere(r=1.0, subdiv=1)
        self.assertEqual(torus.face_count(), 12 * 6 * 2)
        self.assertEqual(circle.face_count(), 1)
        self.assertEqual(grid.face_count(), 32)  # 16 quads -> 32 triangles
        self.assertGreater(ico.face_count(), 20)

    def test_cone_apex_up(self):
        cone = primitives.cone(r=0.5, h=1.0, seg=8)
        (mnx, mny, _), (mxx, mxy, __) = cone.bounds()
        tol = (mxy - mny) * 1e-4
        near_max = sum(1 for v in cone.verts if v[1] >= mxy - tol)
        near_min = sum(1 for v in cone.verts if v[1] <= mny + tol)
        self.assertEqual(near_max, 1)   # apex is a single vertex
        self.assertEqual(near_min, 9)   # base centre + ring


class TransformTests(unittest.TestCase):
    def test_translate_bbox(self):
        cube = cube_mesh().translate(3.0, 4.0, 5.0)
        (mnx, mny, mnz), (mxx, mxy, mxz) = cube.bounds()
        self.assertAlmostEqual(mnx, 2.0, places=6)
        self.assertAlmostEqual(mxy, 5.0, places=6)

    def test_rotate_z(self):
        cube = cube_mesh().rotate_z(math.pi / 2.0)
        # a 2x2 footprint rotated 90 degrees keeps the same footprint
        x_extent = cube.bounds()[1][0] - cube.bounds()[0][0]
        y_extent = cube.bounds()[1][1] - cube.bounds()[0][1]
        self.assertAlmostEqual(x_extent, 2.0, places=5)
        self.assertAlmostEqual(y_extent, 2.0, places=5)

    def test_transform_matrix(self):
        m = matrix.mat_mul(matrix.mat_translate(1.0, 0.0, 0.0),
                           matrix.mat_scale(2.0, 2.0, 2.0))
        cube = cube_mesh().transform(m)
        extent = cube.bounds()[1][0] - cube.bounds()[0][0]
        self.assertAlmostEqual(extent, 4.0, places=5)
        self.assertAlmostEqual(cube.bounds()[0][0], -1.0, places=5)

    def test_scale_scalar(self):
        cube = cube_mesh().scale(3)
        extent = cube.bounds()[1][2] - cube.bounds()[0][2]
        self.assertAlmostEqual(extent, 6.0, places=5)


class TopologyTests(unittest.TestCase):
    def test_extrude_region_grows(self):
        cube = cube_mesh()
        before = cube.face_count()
        before_bbox = cube.bounds()
        # top face = +Y quad (split into 2 triangles by from_quads)
        normals = cube.face_normals()
        top = [i for i, n in enumerate(normals) if n[1] > 0.9]
        self.assertEqual(len(top), 2)
        cube.extrude_region(top, 1.0)
        # 2 caps + 8 wall triangles replace the 2 original top triangles
        self.assertEqual(cube.face_count(), before + 8)
        new_max_y = cube.bounds()[1][1]
        self.assertGreater(new_max_y, before_bbox[1][1] + 0.5)

    def test_inset_and_bevel(self):
        cube = cube_mesh()
        before = cube.face_count()
        # inset one triangle: 1 inner + 3 wall triangles replace it
        cube.inset_faces([0], 0.2)
        self.assertEqual(cube.face_count(), before + 6)  # 6 walls + 1 inner
        cube2 = cube_mesh()
        cube2.bevel_faces([1], width=0.2, depth=0.1)
        self.assertEqual(cube2.face_count(), before + 6)

    def test_bridge(self):
        a = primitives.circle(r=1.0, seg=6)
        b = primitives.circle(r=1.0, seg=6).translate(0.0, 2.0, 0.0)
        mesh = merge_meshes([a, b])
        ring_a = [i for i, v in enumerate(mesh.verts) if v[1] < 0.5]
        ring_b = [i for i, v in enumerate(mesh.verts) if v[1] > 1.5]
        mesh.bridge(ring_a, ring_b)
        self.assertEqual(mesh.face_count(), 2 + 12)
        self.assertTrue(mesh.is_manifold())

    def test_solidify(self):
        sphere = primitives.sphere(radius=1.0, segments=12, rings=6)
        before = sphere.face_count()
        sphere.solidify(0.2)
        self.assertEqual(sphere.face_count(), before * 2)
        self.assertEqual(sphere.vertex_count(),
                         primitives.sphere(radius=1.0, segments=12,
                                           rings=6).vertex_count() * 2)

    def test_subdivide_quadruples_triangles(self):
        sphere = primitives.sphere(radius=1.0, segments=8, rings=4)
        verts_before = sphere.vertex_count()
        faces_before = sphere.face_count()
        sphere.subdivide(1)
        self.assertEqual(sphere.face_count(), faces_before * 4)
        # closed triangle mesh: V' = V + E, E = 3F/2
        self.assertEqual(sphere.vertex_count(),
                         verts_before + faces_before * 3 // 2)

    def test_smooth_preserves_topology(self):
        cube = cube_mesh()
        verts_before = cube.vertex_count()
        faces_before = cube.face_count()
        cube.smooth(iterations=2, factor=0.5)
        self.assertEqual(cube.vertex_count(), verts_before)
        self.assertEqual(cube.face_count(), faces_before)

    def test_merge_vertices_welds(self):
        mesh = Mesh()
        mesh.verts = [[0, 0, 0], [0, 0, 1e-9], [1, 0, 0], [0, 1, 0]]
        mesh.faces = [[0, 2, 3], [1, 2, 3]]
        mesh.merge_vertices(eps=1e-6)
        self.assertEqual(mesh.vertex_count(), 3)
        self.assertEqual(mesh.face_count(), 1)

    def test_manifold_flags(self):
        self.assertTrue(primitives.sphere(radius=1.0, segments=8,
                                          rings=4).is_manifold())
        self.assertTrue(cube_mesh().is_manifold())
        broken = cube_mesh()
        broken.delete_faces([0])
        self.assertFalse(broken.is_manifold())

    def test_flip_and_recalc_normals(self):
        sphere = primitives.sphere(radius=1.0, segments=8, rings=4)
        sphere.recalc_normals()
        normals = sphere.vertex_normals()
        top_normal = normals[0]  # north pole vertex
        self.assertGreater(top_normal[1], 0.9)  # outward

    def test_concat_and_merge_meshes(self):
        a = cube_mesh()
        b = cube_mesh().translate(3.0, 0.0, 0.0)
        merged = merge_meshes([a, b])
        self.assertEqual(merged.vertex_count(), 16)
        self.assertEqual(merged.face_count(), 24)

    def test_triangulate_fan(self):
        ngon = primitives.circle(r=1.0, seg=6)
        tris = ngon.triangulate()
        self.assertEqual(len(tris), 4)


class ModifierTests(unittest.TestCase):
    def test_subdivide_modifier_non_destructive(self):
        cube = cube_mesh()
        before = cube.face_count()
        out = Subdivide(1).apply(cube)
        self.assertEqual(cube.face_count(), before)
        self.assertEqual(out.face_count(), before * 4)

    def test_mirror_and_array(self):
        cube = cube_mesh()
        mirrored = Mirror('x').apply(cube)
        self.assertEqual(mirrored.face_count(), cube.face_count() * 2)
        (mnx, _, _), (mxx, _, _) = mirrored.bounds()
        self.assertAlmostEqual(mnx, -mxx, places=6)  # symmetric about 0
        arr = Array(count=3, offset=(2.0, 0, 0)).apply(cube)
        self.assertEqual(arr.face_count(), cube.face_count() * 3)

    def test_displace_deterministic(self):
        sphere = primitives.sphere(radius=1.0, segments=8, rings=4)
        a = Displace(strength=0.2, scale=1.0).apply(sphere)
        b = Displace(strength=0.2, scale=1.0).apply(sphere)
        self.assertEqual(a.verts, b.verts)

    def test_solidify_and_smooth_modifiers(self):
        cube = cube_mesh()
        solid = Solidify(0.2).apply(cube)
        self.assertEqual(solid.face_count(), cube.face_count() * 2)
        smooth = Smooth(0.5, 2).apply(cube)
        self.assertEqual(smooth.face_count(), cube.face_count())

    def test_serialization_roundtrip(self):
        for modifier in (Subdivide(2), Smooth(0.3, 2), Mirror('y'),
                         Array(4, (1.0, 0.5, 0.0)), Solidify(0.05),
                         Displace(strength=0.2, scale=2.0)):
            data = modifier_to_dict(modifier)
            rebuilt = modifier_from_dict(data)
            self.assertIsInstance(rebuilt, type(modifier))


class MaterialTests(unittest.TestCase):
    def test_hex_parsing(self):
        material = Material(name='m', base_color='#ff8800')
        self.assertAlmostEqual(material.base_color[0], 1.0, places=5)
        self.assertAlmostEqual(material.base_color[2], 0.0, places=5)

    def test_parse_color_255_tuple(self):
        rgb = parse_color((255, 136, 0))
        self.assertAlmostEqual(rgb[0], 1.0, places=5)


class SceneTests(unittest.TestCase):
    def test_scene_add_and_describe(self):
        scene = Scene()
        scene.add(Object(name='A', mesh=cube_mesh()))
        scene.add(Object(name='B', mesh=primitives.sphere(radius=0.5)))
        text = scene.describe()
        self.assertIn('A', text)
        self.assertIn('B', text)
        self.assertIn('verts', text)

    def test_validate_warnings(self):
        scene = Scene()
        scene.add(Object(name='A', mesh=cube_mesh(), location=(0, 0, 0)))
        broken = cube_mesh()
        broken.delete_faces([0])
        scene.add(Object(name='B', mesh=broken, location=(0.1, 0, 0)))
        warnings = scene.validate()
        self.assertTrue(any('overlap' in w for w in warnings))
        self.assertTrue(any('manifold' in w for w in warnings))

    def test_to_dict_roundtrip(self):
        scene = Scene()
        obj = scene.add(Object(name='A', mesh=cube_mesh(),
                               location=(1, 2, 3), color='#ff0000'))
        obj.modifiers.append(Subdivide(1))
        scene.add_material(Material(name='mat', base_color='#00ff00'))
        data = scene.to_dict()
        import json
        blob = json.dumps(data)  # must be JSON safe
        rebuilt = Scene.from_dict(json.loads(blob))
        self.assertEqual(len(rebuilt.objects), 1)
        restored = rebuilt.get('A')
        self.assertEqual(restored.mesh.face_count(), 12)
        self.assertEqual(len(restored.modifiers), 1)
        self.assertAlmostEqual(restored.location[0], 1.0, places=6)
        self.assertIn('mat', rebuilt.materials)

    def test_object_fluent_api(self):
        obj = Object(name='A', mesh=cube_mesh())
        obj.move(0, 1, 0).rotate(90, axis='y').resize(2).paint('#112233')
        self.assertAlmostEqual(obj.location[1], 1.0, places=6)
        self.assertAlmostEqual(obj.rotation[1], math.pi / 2.0, places=6)
        self.assertEqual(obj.scale[0], 2.0)
        self.assertEqual(obj.color, '#112233')
        obj.mirror('x')
        self.assertEqual(obj.mesh.face_count(), 24)
        obj.array(3, offset=(2.0, 0, 0))
        self.assertEqual(obj.mesh.face_count(), 72)
        # object was rotated 90 deg about Y: mesh X extent maps to world Z
        (mnx, _mny, mnz), (mxx, _mxy, mxz) = obj.bbox
        self.assertAlmostEqual(mxx - mnx, 4.0, places=5)   # 2 (mesh z) * 2
        self.assertAlmostEqual(mxz - mnz, 12.0, places=5)  # 6 (mesh x) * 2

    def test_camera_look_at(self):
        camera = Camera(location=(0, 0, -10), look_at=(0, 0, 10))
        self.assertAlmostEqual(camera.rotation[1], 0.0, places=6)
        camera = Camera(location=(0, 0, 0), look_at=(10, 0, 0))
        self.assertAlmostEqual(camera.rotation[1], math.pi / 2.0, places=6)

    def test_light_aliases(self):
        light = Light(kind='sun', position=(3, 3, 4))
        self.assertEqual(light.kind, 'directional')
        self.assertEqual(light.location, (3.0, 3.0, 4.0))
        with self.assertRaises(ValueError):
            Light(kind='laser')


class CurveTests(unittest.TestCase):
    def test_bezier_through_points(self):
        curve = curves.BezierCurve([(0, 0, 0), (1, 1, 0), (2, 0, 0),
                                    (3, 1, 0), (4, 0, 0)])
        points = curve.to_polyline(20)
        self.assertEqual(len(points), 20)
        self.assertAlmostEqual(points[0][0], 0.0, places=6)
        self.assertAlmostEqual(points[-1][0], 4.0, places=6)

    def test_nurbs_endpoint_interpolation(self):
        curve = curves.NURBSCurve([(0, 0, 0), (1, 2, 0), (2, 0, 0),
                                   (3, 2, 0), (4, 0, 0)], degree=3)
        self.assertEqual(curve.evaluate(0.0), (0.0, 0.0, 0.0))
        self.assertEqual(curve.evaluate(1.0), (4.0, 0.0, 0.0))

    def test_lathe_closes_at_axis(self):
        profile = [(0.0, 0.0), (1.0, 0.5), (1.0, 1.5), (0.0, 2.0)]
        mesh = curves.lathe(profile, seg=8)
        self.assertGreater(mesh.face_count(), 0)
        (mnx, _, _), (mxx, _, _) = mesh.bounds()
        self.assertAlmostEqual(mxx - mnx, 2.0, places=5)

    def test_loft(self):
        rings = []
        for y in (0.0, 1.0, 2.0):
            rings.append([(1.0 * math.cos(a), y, 1.0 * math.sin(a))
                          for a in [2 * math.pi * i / 8
                                    for i in range(8)]])
        mesh = curves.loft(rings)
        self.assertEqual(mesh.face_count(), 32)

    def test_sweep(self):
        profile = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
        path = [(0, 0, 0), (0, 1, 0), (2, 1, 0)]
        mesh = curves.sweep(profile, path, seg=16)
        self.assertGreater(mesh.face_count(), 0)


class NoiseTests(unittest.TestCase):
    def test_deterministic_and_bounded(self):
        a = noise.simplex2(1.5, -2.3)
        b = noise.simplex2(1.5, -2.3)
        self.assertEqual(a, b)
        for args in ((0.1, 0.2), (-3.7, 8.1), (100.5, -0.25)):
            self.assertLessEqual(abs(noise.simplex2(*args)), 1.5)
        self.assertLessEqual(abs(noise.simplex3(0.3, 1.2, -4.5)), 1.5)

    def test_fbm2(self):
        value = noise.fbm2(0.77, 2.9, 4)
        self.assertLessEqual(abs(value), 1.5)


class ArmatureTests(unittest.TestCase):
    def test_skinning_translates(self):
        mesh = primitives.cube(size=1.0)
        armature = Armature()
        armature.add_bone('root', head=(0, 0, 0), tail=(0, 1, 0))
        armature.pose('root', matrix.mat_translate(0.0, 5.0, 0.0))
        weights = {i: [('root', 1.0)] for i in range(mesh.vertex_count())}
        skinned = armature.apply(mesh, weights)
        (mnx, mny, _), (mxx, mxy, _) = skinned.bounds()
        self.assertAlmostEqual(mny - mesh.bounds()[0][1], 5.0, places=5)


if __name__ == '__main__':
    unittest.main()
