"""Tests for the exporters: OBJ, STL, GLB, JSON roundtrip."""

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.core import primitives
from modelforge.core.scene import Object, Scene
from modelforge.export import export_glb, export_json, export_obj, export_stl
from modelforge.export.json_scene import import_json


class ExportBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_export_')
        self.scene = Scene()
        cube = self.scene.add(Object(name='Cube', mesh=primitives.cube(
            size=1.0), location=(0, 0.5, 0), color='#ff0000'))
        cube.rotate(30, axis='y')
        self.scene.add(Object(name='Ball',
                              mesh=primitives.sphere(radius=0.4,
                                                     segments=8, rings=4),
                              location=(2, 0.4, 0), color='#00ff00'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)


class ObjTests(ExportBase):
    def test_obj_written(self):
        path = export_obj(self.scene, self.path('scene.obj'), mtl=True)
        self.assertTrue(os.path.exists(path))
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn('o Cube', content)
        self.assertIn('o Ball', content)
        self.assertIn('mtllib', content)
        self.assertIn('usemtl', content)
        v_count = sum(1 for line in content.splitlines()
                      if line.startswith('v '))
        expected = (8 + primitives.sphere(radius=0.4, segments=8,
                                          rings=4).vertex_count())
        self.assertEqual(v_count, expected)

    def test_mtl_written(self):
        export_obj(self.scene, self.path('scene.obj'), mtl=True)
        mtl_path = self.path('scene.mtl')
        self.assertTrue(os.path.exists(mtl_path))
        with open(mtl_path, 'r', encoding='utf-8') as f:
            self.assertIn('newmtl', f.read())

    def test_bare_mesh_input(self):
        path = export_obj(primitives.cube(size=1.0),
                          self.path('bare.obj'), mtl=False)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertNotIn('mtllib', content)
        self.assertIn('o mesh', content)


class StlTests(ExportBase):
    def test_binary_stl_size(self):
        path = export_stl(self.scene, self.path('scene.stl'), binary=True)
        tris = 12 + primitives.sphere(radius=0.4, segments=8,
                                      rings=4).face_count()
        size = os.path.getsize(path)
        self.assertEqual(size, 84 + 50 * tris)
        with open(path, 'rb') as f:
            header = f.read(80)
            self.assertTrue(header.startswith(b'ModelForge'))

    def test_ascii_stl(self):
        path = export_stl(self.scene, self.path('scene.stl'), binary=False)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        self.assertIn('solid modelforge', content)
        self.assertIn('facet normal', content)


class GlbTests(ExportBase):
    def test_glb_structure(self):
        path = export_glb(self.scene, self.path('scene.glb'))
        with open(path, 'rb') as f:
            data = f.read()
        self.assertEqual(data[:4], b'glTF')
        version, total = struct.unpack_from('<II', data, 4)
        self.assertEqual(version, 2)
        self.assertEqual(total, len(data))
        json_len, json_type = struct.unpack_from('<II', data, 12)
        self.assertEqual(json_type, 0x4E4F534A)
        gltf = json.loads(data[20:20 + json_len].decode('utf-8'))
        self.assertEqual(gltf['asset']['version'], '2.0')
        self.assertEqual(len(gltf['meshes']), 2)
        self.assertEqual(len(gltf['nodes']), 2)
        # rotation quaternion present and normalized
        quat = gltf['nodes'][0]['rotation']
        norm = math.sqrt(sum(c * c for c in quat))
        self.assertAlmostEqual(norm, 1.0, places=5)
        # bin chunk present at the end
        offset = 20 + json_len
        bin_len, bin_type = struct.unpack_from('<II', data, offset)
        self.assertEqual(bin_type, 0x004E4942)
        self.assertEqual(offset + 8 + bin_len, len(data))


class JsonTests(ExportBase):
    def test_roundtrip(self):
        path = export_json(self.scene, self.path('scene.json'))
        scene = import_json(path)
        self.assertEqual(len(scene.objects), 2)
        restored = scene.get('Cube')
        self.assertEqual(restored.mesh.face_count(), 12)
        self.assertAlmostEqual(restored.location[1], 0.5, places=6)


if __name__ == '__main__':
    unittest.main()
