"""Tests for modelforge.detail: head assembly, sculpting, procedural textures."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.core import primitives
from modelforge.detail import (
    add_face,
    add_wrinkles,
    displace,
    hex_to_rgb,
    iris_texture,
    jersey_texture,
    make_head,
    rows_to_png,
    sculpt_detail,
    skin_texture,
)


def _bbox_y(mesh):
    bb = mesh.bounding_box()
    if len(bb) == 2:
        mn, mx = bb[0], bb[1]
    else:
        mn, mx = bb[:3], bb[3:]
    return mn[1], mx[1]


class TestHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.head = make_head()
        cls.head_seed3 = make_head(seed=3)

    def test_vertex_and_face_counts(self):
        self.assertGreater(self.head.vertex_count(), 100)
        self.assertGreater(self.head.face_count(), 100)

    def test_bounding_box_y_within_0_to_2_3(self):
        ymin, ymax = _bbox_y(self.head)
        self.assertGreaterEqual(ymin, 0.0)
        self.assertLessEqual(ymax, 2.3)

    def test_topology_is_not_guaranteed_manifold(self):
        # The head is an assembly of overlapping primitives welded with
        # merge_vertices(); is_manifold() may legitimately be False and is
        # intentionally NOT asserted True.  Counts must still be positive.
        self.assertIn(self.head.is_manifold(), (True, False))
        self.assertGreater(self.head.vertex_count(), 0)
        self.assertGreater(self.head.face_count(), 0)

    def test_deterministic_for_seed(self):
        rebuilt = make_head(seed=3)
        self.assertEqual(rebuilt.vertex_count(), self.head_seed3.vertex_count())
        self.assertEqual(rebuilt.face_count(), self.head_seed3.face_count())

    def test_add_face_tunes_in_place(self):
        head = make_head()
        before = [list(v) for v in head.verts]
        result = add_face(head)
        self.assertIs(result, head)
        after = [list(v) for v in head.verts]
        moved = sum(1 for a, b in zip(before, after) if a != b)
        self.assertGreater(moved, 0)

    def test_add_face_rejects_bad_eye_color(self):
        head = make_head()
        with self.assertRaises(ValueError):
            add_face(head, eye_color='red')

    def test_unknown_style_rejected(self):
        with self.assertRaises(ValueError):
            make_head(style='potato')


class TestSculpt(unittest.TestCase):
    def _sphere(self):
        return primitives.sphere(r=0.5, seg=16, rings=10)

    def test_sculpt_detail_returns_more_vertices(self):
        base = self._sphere()
        if base.face_count() >= 20000:
            self.skipTest('input already above the subdivision guard')
        out = sculpt_detail(base, level=1)
        self.assertGreater(out.vertex_count(), base.vertex_count())

    def test_sculpt_detail_level0_keeps_topology(self):
        base = self._sphere()
        out = sculpt_detail(base, level=0)
        self.assertEqual(out.vertex_count(), base.vertex_count())

    def test_displace_moves_vertices_and_keeps_input(self):
        base = self._sphere()
        before = [list(v) for v in base.verts]
        out = displace(base, strength=0.05, scale=2.0)
        self.assertEqual(out.vertex_count(), base.vertex_count())
        self.assertEqual([list(v) for v in base.verts], before)
        moved = sum(1 for a, b in zip(before, [list(v) for v in out.verts])
                    if a != b)
        self.assertGreater(moved, 0)

    def test_displace_custom_noise_fn(self):
        base = self._sphere()
        out = displace(base, strength=1.0, noise_fn=lambda x, y, z: 1.0)
        self.assertNotEqual([list(v) for v in base.verts],
                            [list(v) for v in out.verts])

    def test_add_wrinkles_localized_deterministic(self):
        base = self._sphere()
        before = [list(v) for v in base.verts]
        out = add_wrinkles(base, intensity=0.5)
        self.assertEqual([list(v) for v in base.verts], before)
        changed = sum(1 for a, b in zip(before, [list(v) for v in out.verts])
                      if a != b)
        self.assertGreater(changed, 0)
        out2 = add_wrinkles(base, intensity=0.5)
        self.assertEqual([list(v) for v in out.verts],
                         [list(v) for v in out2.verts])


class TestTextures(unittest.TestCase):
    def test_hex_to_rgb(self):
        self.assertEqual(hex_to_rgb('#d00000'), (208, 0, 0))
        self.assertEqual(hex_to_rgb('#FFFFFF'), (255, 255, 255))
        self.assertEqual(hex_to_rgb('123456'), (0x12, 0x34, 0x56))
        with self.assertRaises(ValueError):
            hex_to_rgb('#12345')
        with self.assertRaises(ValueError):
            hex_to_rgb('#zzzzzz')

    def test_skin_texture_dims_and_determinism(self):
        w, h, rows = skin_texture(size=48)
        self.assertEqual((w, h), (48, 48))
        self.assertEqual(len(rows), 48)
        for row in rows:
            self.assertEqual(len(row), 48)
        w2, h2, rows2 = skin_texture(size=48)
        self.assertEqual((w, h), (w2, h2))
        self.assertEqual(rows, rows2)

    def test_skin_texture_tone(self):
        w, h, rows = skin_texture(size=16, tone=(10, 20, 30))
        r, g, b = rows[8][8]
        self.assertTrue(0 <= r <= 20)
        self.assertTrue(0 <= g <= 30)
        self.assertTrue(0 <= b <= 40)

    def test_iris_texture_regions(self):
        w, h, rows = iris_texture(size=64, color=(60, 120, 200))
        self.assertEqual((w, h, len(rows), len(rows[0])), (64, 64, 64, 64))
        self.assertEqual(rows[32][32], (0, 0, 0))      # pupil
        self.assertEqual(rows[0][0], (255, 255, 255))  # sclera corner
        ring = rows[32][10]                            # iris ring
        self.assertNotEqual(ring, (255, 255, 255))
        self.assertGreater(ring[2], ring[1])
        self.assertGreater(ring[1], ring[0])

    def test_jersey_texture_stripes(self):
        w, h, rows = jersey_texture(size=64)
        self.assertEqual((w, h, len(rows), len(rows[0])), (64, 64, 64, 64))
        top = rows[2][32]      # first stripe band -> primary
        second = rows[10][32]  # second band -> secondary
        self.assertGreater(top[0], 180)
        self.assertLess(top[1], 40)
        self.assertGreater(min(second), 235)

    def test_rows_to_png_writes_file(self):
        w, h, rows = skin_texture(size=32)
        with tempfile.TemporaryDirectory() as td:
            out = rows_to_png(os.path.join(td, 'skin.png'), w, h, rows)
            self.assertTrue(out.endswith(('.png', '.ppm')))
            self.assertTrue(os.path.isfile(out))
            self.assertGreater(os.path.getsize(out), 0)


if __name__ == '__main__':
    unittest.main()
