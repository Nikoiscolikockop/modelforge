import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import unittest
import xml.etree.ElementTree as ET

from modelforge.core import primitives
from modelforge.rx3.dds import DDSReader, DDSWriter, dds_bytes_from_rows
from modelforge.rx3.package import RX3Package
from modelforge.rx3.recipes import make_player_kit, make_stadium_banner


def _gradient_rows(width, height):
    """Deterministic 4x4 RGB pattern for the DDS roundtrip test."""
    return [[((i * 61 + j * 17) % 256, (i * 13 + j * 97) % 256,
              (i * 200 + j * 5) % 256) for i in range(width)]
            for j in range(height)]


def _vertex_count(mesh):
    """Vertex count (vertex_count() if the core provides it, else len)."""
    if callable(getattr(mesh, 'vertex_count', None)):
        return mesh.vertex_count()
    return len(getattr(mesh, 'vertices', getattr(mesh, 'verts', [])))


def _face_count(mesh):
    """Face count (face_count() if the core provides it, else len)."""
    if callable(getattr(mesh, 'face_count', None)):
        return mesh.face_count()
    return len(mesh.faces)


class TestDDS(unittest.TestCase):
    def test_header_and_roundtrip(self):
        rows = _gradient_rows(4, 4)
        first = rows[0][0]
        data = dds_bytes_from_rows(4, 4, rows)
        # 128-byte header + width * height * 4 BGRA bytes
        self.assertEqual(len(data), 128 + 4 * 4 * 4)
        self.assertEqual(data[:4], b'DDS ')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'gradient.dds')
            returned = DDSWriter.write(path, 4, 4, rows)
            self.assertEqual(returned, path)
            self.assertTrue(os.path.exists(path))
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), data)
            width, height, back = DDSReader.read(path)
            self.assertEqual((width, height), (4, 4))
            self.assertEqual(len(back), 4)
            self.assertEqual(len(back[0]), 4)
            self.assertEqual(tuple(back[0][0]), tuple(first))

    def test_alpha_pixels_accepted(self):
        rows = [[(10, 20, 30, 128) for _ in range(2)] for _ in range(2)]
        data = dds_bytes_from_rows(2, 2, rows)
        self.assertEqual(len(data), 128 + 2 * 2 * 4)
        # byte0 = B, byte2 = R for the first pixel
        self.assertEqual(data[128], 30)
        self.assertEqual(data[130], 10)

    def test_bad_magic_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'bad.dds')
            with open(path, 'wb') as f:
                f.write(b'NOPE' + b'\x00' * 200)
            with self.assertRaises(ValueError):
                DDSReader.read(path)

    def test_truncated_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'short.dds')
            with open(path, 'wb') as f:
                f.write(b'DDS ' + b'\x00' * 40)
            with self.assertRaises(ValueError):
                DDSReader.read(path)


class TestRX3Package(unittest.TestCase):
    def test_save_load_extract(self):
        pkg = RX3Package(name='demo')
        pkg.add_material('red', base_color='#ff2200', roughness=0.5,
                         metalness=0.1)
        pkg.add_material('gray', base_color=(120, 120, 128), roughness=0.9)
        rows = _gradient_rows(4, 4)
        pkg.add_texture('checker', rows, 4, 4)
        mesh = primitives.cube(1.0)
        pkg.add_mesh('cube', mesh, material='red')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'demo.rx3')
            pkg.save(path)
            loaded = RX3Package.load(path)
            self.assertEqual(loaded.name, 'demo')
            self.assertIn('cube', loaded.meshes)
            self.assertEqual(loaded.meshes['cube'].vertex_count(),
                             _vertex_count(mesh))
            self.assertEqual(loaded.meshes['cube'].face_count(),
                             _face_count(mesh))
            self.assertEqual(loaded.mesh_materials.get('cube'), 'red')
            self.assertIn('red', loaded.materials)
            self.assertEqual(loaded.materials['red']['roughness'], 0.5)
            self.assertIn('checker', loaded.textures)
            self.assertEqual(loaded.textures['checker'][0], 4)
            self.assertEqual(loaded.textures['checker'][1], 4)
            root = ET.fromstring(loaded.manifest_xml)
            self.assertEqual(root.tag, 'rx3_manifest')
            self.assertEqual(root.get('name'), 'demo')
            mesh_names = [m.get('name') for m in root.findall('./meshes/mesh')]
            self.assertIn('cube', mesh_names)
            outdir = os.path.join(td, 'extract')
            paths = loaded.export_extract(outdir)
            names = [os.path.basename(p) for p in paths]
            self.assertIn('manifest.xml', names)
            self.assertIn('cube.obj', names)
            self.assertIn('checker.dds', names)
            for p in paths:
                self.assertTrue(os.path.exists(p))
            # the extracted dds is readable again
            dds_path = os.path.join(outdir, 'checker.dds')
            w, h, _ = DDSReader.read(dds_path)
            self.assertEqual((w, h), (4, 4))

    def test_bad_magic_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'notrx3.bin')
            with open(path, 'wb') as f:
                f.write(b'JUNKJUNKJUNK')
            with self.assertRaises(ValueError):
                RX3Package.load(path)

    def test_truncated_block_raises(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'cut.rx3')
            with open(path, 'wb') as f:
                f.write(b'RX3F' + b'\x01\x00\x00\x00')
                # declares a huge block length but provides no payload
                f.write(b'\xff\xff\xff\xff' + b'MANI')
            with self.assertRaises(ValueError):
                RX3Package.load(path)


class TestPlayerKit(unittest.TestCase):
    def test_make_player_kit(self):
        pkg = make_player_kit()
        self.assertGreaterEqual(len(pkg.meshes), 3)
        self.assertIn('head', pkg.meshes)
        self.assertIn('body', pkg.meshes)
        self.assertIn('legs', pkg.meshes)
        self.assertGreater(pkg.meshes['head'].vertex_count(), 50)
        self.assertIn('skin', pkg.textures)
        self.assertIn('jersey', pkg.textures)
        self.assertIn('number', pkg.textures)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'player.rx3')
            pkg.save(path)
            loaded = RX3Package.load(path)
            self.assertGreaterEqual(len(loaded.meshes), 3)
            self.assertGreater(loaded.meshes['head'].vertex_count(), 50)
            root = ET.fromstring(loaded.manifest_xml)
            self.assertEqual(root.tag, 'rx3_manifest')


class TestStadiumBanner(unittest.TestCase):
    def test_make_stadium_banner(self):
        pkg = make_stadium_banner()
        self.assertIn('banner', pkg.meshes)
        self.assertIn('banner', pkg.textures)
        self.assertIn('banner_mat', pkg.materials)
        rows = pkg.textures['banner'][2]
        self.assertEqual(len(pkg.textures['banner']), 3)
        self.assertTrue(rows)  # dds bytes present
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'banner.rx3')
            pkg.save(path)
            loaded = RX3Package.load(path)
            self.assertIn('banner', loaded.meshes)
            self.assertEqual(loaded.textures['banner'][0], 512)
            self.assertEqual(loaded.textures['banner'][1], 128)


if __name__ == '__main__':
    unittest.main()
