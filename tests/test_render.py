"""Tests for the software renderer: array output, files, modes."""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.core import primitives
from modelforge.core.scene import Light, Object, Scene
from modelforge.render.renderer import HAS_PIL, render, render_to_rgb_array


def make_scene():
    scene = Scene()
    scene.add(Object(name='Cube', mesh=primitives.cube(size=1.0),
                     location=(0, 0.5, 0), color='#ff8800'))
    scene.add(Object(name='Ball',
                     mesh=primitives.sphere(radius=0.4, segments=10,
                                            rings=5),
                     location=(1.5, 0.4, 0), color='#22cc66'))
    scene.lights.append(Light(kind='point', position=(3, 4, -3),
                              intensity=1.2))
    return scene


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_render_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_array_shape_and_content(self):
        rgb, w, h = render_to_rgb_array(make_scene(), 160, 120)
        self.assertEqual((w, h), (160, 120))
        self.assertEqual(len(rgb), 160 * 120 * 3)
        background = bytes((24, 26, 34))
        non_bg = sum(1 for i in range(0, len(rgb), 3)
                     if rgb[i:i + 3] != background)
        self.assertGreater(non_bg, 100)  # the cube is actually drawn

    def test_render_writes_file(self):
        scene = make_scene()
        path = render(scene, os.path.join(self.tmp, 'render.png'),
                      160, 120)
        self.assertTrue(os.path.exists(path))
        ext = os.path.splitext(path)[1].lower()
        if HAS_PIL:
            self.assertEqual(ext, '.png')
        else:
            self.assertEqual(ext, '.ppm')
            with open(path, 'rb') as f:
                self.assertTrue(f.read(2) == b'P6')

    def test_modes(self):
        scene = make_scene()
        for mode in ('shaded', 'flat', 'wireframe'):
            rgb, _w, _h = render_to_rgb_array(scene, 120, 90, mode=mode)
            background = bytes((24, 26, 34))
            non_bg = sum(1 for i in range(0, len(rgb), 3)
                         if rgb[i:i + 3] != background)
            self.assertGreater(non_bg, 0, msg='mode %s drew nothing' % mode)

    def test_empty_scene_is_background(self):
        scene = Scene()
        rgb, w, h = render_to_rgb_array(scene, 64, 48)
        background = bytes((24, 26, 34))
        self.assertEqual(rgb, background * (w * h))


if __name__ == '__main__':
    unittest.main()
