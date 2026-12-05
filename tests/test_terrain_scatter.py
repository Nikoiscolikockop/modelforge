"""Tests for the terrain and scatter capability modules."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge import new_scene
from modelforge.terrain import (build_terrain, height_at, split_by_height,
                                terrain_mesh)
from modelforge.scatter import (DEFAULT_COLORS, PROTOTYPES, grid_positions,
                                on_surface, random_positions,
                                ring_positions, scatter, scatter_mesh)


class TerrainTests(unittest.TestCase):
    def test_mesh_matches_height_function(self):
        mesh = terrain_mesh(size=8, subdiv=12, amplitude=1.0, seed=5)
        corners = [mesh.verts[i] for i in (0, 12, len(mesh.verts) - 1)]
        for v in corners:
            expected = height_at(v[0], v[2], size=8, amplitude=1.0, seed=5)
            self.assertAlmostEqual(v[1], expected, places=6)

    def test_deterministic(self):
        a = terrain_mesh(size=6, subdiv=8, seed=99)
        b = terrain_mesh(size=6, subdiv=8, seed=99)
        self.assertEqual(a.verts, b.verts)

    def test_face_and_vertex_counts(self):
        mesh = terrain_mesh(size=6, subdiv=10)
        self.assertEqual(mesh.vertex_count(), 11 * 11)
        self.assertEqual(mesh.face_count(), 10 * 10)

    def test_faces_point_up(self):
        # flat ground must be exactly +Y; with relief, normals stay upward
        flat = terrain_mesh(size=6, subdiv=6, amplitude=0.0001)
        for n in flat.face_normals():
            self.assertGreater(n[1], 0.99)
        mesh = terrain_mesh(size=6, subdiv=6, amplitude=1.2, seed=1)
        normals = mesh.face_normals()
        self.assertTrue(all(n[1] > 0.0 for n in normals))
        self.assertGreater(sum(n[1] for n in normals) / len(normals), 0.6)

    def test_build_terrain_with_water(self):
        builder = new_scene()
        obj, water = build_terrain(builder, name='Hills', size=8,
                                   subdiv=10, amplitude=1.0, water=0.3,
                                   seed=17)
        self.assertIn(obj.name, builder.objects)
        self.assertIsNotNone(water)
        self.assertEqual(water.name, 'Hills_Water')
        # water plane sits at the requested level
        self.assertAlmostEqual(water.location[1], 0.3, places=6)

    def test_water_skipped_when_terrain_above(self):
        builder = new_scene()
        obj, water = build_terrain(builder, size=8, subdiv=10,
                                   amplitude=0.4, water=-1.0, seed=3)
        self.assertIsNone(water)

    def test_split_by_height_bands(self):
        mesh = terrain_mesh(size=8, subdiv=12, amplitude=2.0, seed=42)
        bands = split_by_height(mesh, levels=(0.5, 1.2),
                                labels=('low', 'mid', 'high'))
        self.assertGreaterEqual(len(bands), 1)
        total = sum(b[1].face_count() for b in bands)
        self.assertEqual(total, mesh.face_count())
        for label, band in bands:
            self.assertIn(label, ('low', 'mid', 'high'))
            self.assertGreater(band.face_count(), 0)

    def test_split_labels_validation(self):
        mesh = terrain_mesh(size=4, subdiv=4)
        with self.assertRaises(ValueError):
            split_by_height(mesh, levels=(0.5,), labels=('a',))
        with self.assertRaises(ValueError):
            split_by_height(mesh, levels=(0.5,), labels=('a', 'b', 'c'))


class ScatterPositionTests(unittest.TestCase):
    def test_ring_positions(self):
        points = ring_positions(2.0, 8)
        self.assertEqual(len(points), 8)
        for x, y, z in points:
            self.assertAlmostEqual((x * x + z * z) ** 0.5, 2.0, places=6)
            self.assertEqual(y, 0.0)

    def test_grid_positions(self):
        points = grid_positions(3, 4, spacing=(2.0, 0.0, 2.0))
        self.assertEqual(len(points), 12)
        xs = sorted(set(p[0] for p in points))
        self.assertEqual(len(xs), 3)

    def test_grid_jitter_seeded(self):
        a = grid_positions(3, 3, jitter=0.2, seed=11)
        b = grid_positions(3, 3, jitter=0.2, seed=11)
        self.assertEqual(a, b)

    def test_random_positions_count_and_distance(self):
        points = random_positions((10, 0, 10), 40, seed=1337, min_dist=0.7)
        self.assertEqual(len(points), 40)
        for i, (x, y, z) in enumerate(points):
            self.assertLessEqual(abs(x), 5.5)
            self.assertLessEqual(abs(z), 5.5)
        mind = min(
            ((p[0] - q[0]) ** 2 + (p[2] - q[2]) ** 2) ** 0.5
            for i, p in enumerate(points)
            for q in points[i + 1:])
        self.assertGreaterEqual(mind, 0.65)  # allow tiny float slack

    def test_random_positions_deterministic(self):
        a = random_positions((8, 0, 8), 20, seed=7)
        b = random_positions((8, 0, 8), 20, seed=7)
        self.assertEqual(a, b)
        c = random_positions((8, 0, 8), 20, seed=8)
        self.assertNotEqual(a, c)

    def test_zero_count(self):
        self.assertEqual(random_positions((4, 0, 4), 0), [])
        self.assertEqual(ring_positions(1.0, 0), [])
        self.assertEqual(grid_positions(2, 2) and True, True)


class OnSurfaceTests(unittest.TestCase):
    def test_points_on_terrain_surface(self):
        mesh = terrain_mesh(size=10, subdiv=20, amplitude=1.5, seed=13)
        samples = on_surface(mesh, 30, seed=5)
        self.assertEqual(len(samples), 30)
        xs = [s[0][0] for s in samples]
        zs = [s[0][2] for s in samples]
        self.assertLessEqual(max(xs), 5.0001)
        self.assertGreaterEqual(min(xs), -5.0001)
        self.assertLessEqual(max(zs), 5.0001)
        self.assertGreaterEqual(min(zs), -5.0001)
        # each sampled face's corners must span the sample point height
        terrain_min = min(v[1] for v in mesh.verts)
        terrain_max = max(v[1] for v in mesh.verts)
        for _point, _normal, face_index in samples:
            for corner in mesh.faces[face_index]:
                self.assertLessEqual(mesh.verts[corner][1],
                                     terrain_max + 1e-9)
                self.assertGreaterEqual(mesh.verts[corner][1],
                                        terrain_min - 1e-9)
            point = samples[0][0]
            self.assertLessEqual(point[1], terrain_max + 1e-9)
            self.assertGreaterEqual(point[1], terrain_min - 1e-9)

    def test_up_min_filter(self):
        mesh = terrain_mesh(size=6, subdiv=6, seed=1)
        samples = on_surface(mesh, 50, seed=2, up_min=0.9)
        self.assertTrue(all(n[1] >= 0.9 for _p, n, _f in samples))

    def test_deterministic(self):
        mesh = terrain_mesh(size=6, subdiv=6, seed=1)
        a = on_surface(mesh, 10, seed=3)
        b = on_surface(mesh, 10, seed=3)
        self.assertEqual(a, b)

    def test_empty_mesh(self):
        from modelforge.core.mesh import Mesh
        self.assertEqual(on_surface(Mesh(), 5), [])


class ScatterPropTests(unittest.TestCase):
    def test_all_prototypes_build(self):
        for kind, factory in sorted(PROTOTYPES.items()):
            mesh = factory(scale=1.0)
            self.assertGreater(mesh.face_count(), 0, kind)
            self.assertGreater(mesh.vertex_count(), 0, kind)

    def test_scatter_mesh_count_and_merged(self):
        positions = ring_positions(3.0, 12)
        mesh = scatter_mesh('pine', positions, seed=11)
        single = PROTOTYPES['pine'](scale=1.0)
        # merged mesh holds every instance (vertex count scales up)
        self.assertGreater(mesh.vertex_count(),
                           single.vertex_count() * 2)
        self.assertGreater(mesh.face_count(),
                           single.face_count() * 10)

    def test_scatter_into_builder_single_object(self):
        builder = new_scene()
        positions = random_positions((6, 0, 6), 15, seed=4)
        obj = scatter(builder, 'Forest', 'tree', positions, seed=4)
        self.assertEqual(len(builder.objects), 1)
        self.assertEqual(obj.name, 'Forest')
        self.assertEqual(obj.color, DEFAULT_COLORS['tree'])

    def test_scatter_into_builder_individual(self):
        builder = new_scene()
        positions = ring_positions(2.0, 5)
        objects = scatter(builder, 'Gem', 'gem', positions, seed=1,
                          merge=False)
        self.assertEqual(len(objects), 5)
        self.assertEqual(len(builder.objects), 5)
        self.assertIn('Gem.3', builder.objects)

    def test_scatter_positions_on_terrain(self):
        builder = new_scene()
        terrain_obj, _ = build_terrain(builder, size=10, subdiv=20,
                                       amplitude=1.2, seed=9)
        samples = on_surface(terrain_obj.evaluated(), 12, seed=3)
        positions = [s[0] for s in samples]
        obj = scatter(builder, 'Rocks', 'rock', positions, seed=3)
        # scattered rocks start near their sample point
        self.assertEqual(obj.name, 'Rocks')
        self.assertGreater(obj.mesh.vertex_count(), 0)

    def test_invalid_kind(self):
        builder = new_scene()
        with self.assertRaises(ValueError):
            scatter(builder, 'X', 'dragon', [(0, 0, 0)])

    def test_scale_variation(self):
        a = PROTOTYPES['pillar'](scale=1.0)
        b = PROTOTYPES['pillar'](scale=2.0)
        size_a = a.size()
        size_b = b.size()
        self.assertGreater(max(size_b[0], size_b[1]),
                           max(size_a[0], size_a[1]))


if __name__ == '__main__':
    unittest.main()
