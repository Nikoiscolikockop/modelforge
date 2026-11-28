"""Tests for modelforge.twod: vector drawing, pixel sprites, tilemaps."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.twod import (
    Sprite,
    Tilemap,
    VectorDrawing,
    export_sprite_png,
    make_character_sprite,
    sprite_sheet,
)


class TestDrawing(unittest.TestCase):
    def test_to_svg_contains_svg_and_rect(self):
        d = VectorDrawing(120, 90)
        d.rect(5, 5, 40, 20, fill='#ff0000', stroke='#000000',
               stroke_width=2, rx=3)
        d.circle(60, 45, 12, fill='#00ff00')
        svg = d.to_svg()
        self.assertIn('<svg', svg)
        self.assertIn('<rect', svg)
        self.assertIn('<circle', svg)

    def test_svg_escapes_text_and_keeps_order(self):
        d = VectorDrawing(50, 50)
        d.text(5, 10, 'a<b & "c"', size=12)
        d.line(0, 0, 10, 10, stroke='#ffffff', width=2)
        svg = d.to_svg()
        self.assertIn('a&lt;b &amp; &quot;c&quot;', svg)
        self.assertLess(svg.index('<text'), svg.index('<line'))

    def test_fluent_returns_self(self):
        d = VectorDrawing()
        self.assertIs(d.rect(0, 0, 1, 1), d)
        self.assertIs(d.circle(0, 0, 1, '#fff'), d)
        self.assertIs(d.ellipse(0, 0, 2, 1, '#fff'), d)
        self.assertIs(d.polygon([(0, 0), (4, 0), (0, 4)], '#fff'), d)
        self.assertIs(d.line(0, 0, 1, 1, '#fff'), d)
        self.assertIs(d.path('M0 0 L1 1', stroke='#fff'), d)
        self.assertIs(d.text(0, 0, 'hi'), d)

    def test_polygon_needs_three_points(self):
        d = VectorDrawing()
        with self.assertRaises(ValueError):
            d.polygon([(0, 0), (1, 1)], '#fff')

    def test_save_svg_writes_file(self):
        d = VectorDrawing(80, 60)
        d.rect(2, 2, 10, 10, fill='#abcdef')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'out.svg')
            self.assertEqual(d.save_svg(path), path)
            with open(path, encoding='utf-8') as fh:
                content = fh.read()
        self.assertTrue(content.startswith('<svg'))
        self.assertIn('</svg>', content)

    def test_save_png_rasterizes(self):
        d = VectorDrawing(64, 48)
        d.rect(2, 2, 20, 10, fill='#ff0000')
        d.circle(40, 24, 8, fill='#00ff00')
        d.polygon([(10, 30), (30, 30), (20, 44)], fill='#0000ff')
        d.line(0, 0, 64, 48, stroke='#ffffff', width=2)
        d.path('M2 2 L20 2 L20 20 Z', fill='none', stroke='#ffff00', width=1)
        d.text(4, 4, 'MF', size=10)
        with tempfile.TemporaryDirectory() as td:
            out = d.save_png(os.path.join(td, 'draw.png'), scale=2)
            self.assertTrue(out.endswith('.png'))
            self.assertGreater(os.path.getsize(out), 0)

    def test_save_png_without_pil_raises(self):
        import modelforge.twod.drawing as drawing_mod
        if drawing_mod.HAS_PIL:
            self.skipTest('Pillow installed; RuntimeError path not reachable')
        d = VectorDrawing(10, 10)
        d.rect(0, 0, 5, 5)
        with self.assertRaises(RuntimeError):
            d.save_png('unused.png')


class TestSprite(unittest.TestCase):
    def test_sprite_basics(self):
        s = Sprite(8, 6)
        self.assertEqual((s.width, s.height), (8, 6))
        self.assertEqual(s.get_px(0, 0), (0, 0, 0, 0))
        s.set_px(1, 1, '#ff8800')
        self.assertEqual(s.get_px(1, 1), (255, 136, 0, 255))
        s.set_px(2, 2, (10, 20, 30))
        self.assertEqual(s.get_px(2, 2), (10, 20, 30, 255))
        s.set_px(3, 3, (1, 2, 3, 4))
        self.assertEqual(s.get_px(3, 3), (1, 2, 3, 4))
        rows = s.to_rows()
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(rows[0]), 8)
        self.assertEqual(rows[1][1], (255, 136, 0, 255))
        with self.assertRaises(IndexError):
            s.get_px(99, 0)

    def test_set_px_ignores_out_of_bounds(self):
        s = Sprite(4, 4)
        s.set_px(-1, 0, '#ff0000')
        s.set_px(0, 99, '#ff0000')
        self.assertEqual(s.get_px(0, 0), (0, 0, 0, 0))

    def test_fill_rect_and_circle(self):
        s = Sprite(16, 16)
        s.fill_rect(2, 2, 4, 3, '#102030')
        for y in range(2, 5):
            for x in range(2, 6):
                self.assertEqual(s.get_px(x, y), (16, 32, 48, 255))
        self.assertEqual(s.get_px(6, 2), (0, 0, 0, 0))
        c = Sprite(16, 16)
        c.draw_circle(8, 8, 3, '#ffffff')
        self.assertEqual(c.get_px(8, 8), (255, 255, 255, 255))
        c.draw_circle(0, 0, 4, '#010203')  # clipped at the edge, must not raise
        self.assertEqual(c.get_px(0, 0), (1, 2, 3, 255))

    def test_character_sprite_layouts(self):
        rows_by_style = {}
        for style in ('side', 'front', 'top'):
            sp = make_character_sprite(style=style)
            self.assertEqual((sp.width, sp.height), (16, 16))
            opaque = sum(1 for row in sp.to_rows() for px in row if px[3] > 0)
            self.assertGreaterEqual(opaque, 20)
            rows_by_style[style] = sp.to_rows()
        self.assertNotEqual(rows_by_style['side'], rows_by_style['front'])
        self.assertNotEqual(rows_by_style['front'], rows_by_style['top'])
        self.assertNotEqual(rows_by_style['side'], rows_by_style['top'])

    def test_character_sprite_palette(self):
        sp = make_character_sprite(palette={'shirt': '#00ff00'}, style='front')
        greens = sum(1 for row in sp.to_rows() for px in row
                     if px == (0, 255, 0, 255))
        self.assertGreater(greens, 0)
        with self.assertRaises(ValueError):
            make_character_sprite(palette={'not_a_key': '#000000'})

    def test_character_sprite_upscale(self):
        sp = make_character_sprite(style='side', size=32)
        self.assertEqual((sp.width, sp.height), (32, 32))
        # 2x nearest-neighbour: master pixels repeat in 2x2 blocks
        self.assertEqual(sp.get_px(9, 0), sp.get_px(10, 1))

    def test_sprite_sheet(self):
        sprites = [make_character_sprite(style=s) for s in ('side', 'front', 'top')]
        sheet = sprite_sheet(sprites, columns=1)
        self.assertEqual((sheet.width, sheet.height), (16, 48))
        self.assertEqual(sheet.get_px(5, 0), sprites[0].get_px(5, 0))
        self.assertEqual(sheet.get_px(5, 16), sprites[1].get_px(5, 0))
        self.assertEqual(sheet.get_px(7, 34), sprites[2].get_px(7, 2))
        grid = sprite_sheet(sprites, columns=2)
        self.assertEqual((grid.width, grid.height), (32, 32))
        with self.assertRaises(ValueError):
            sprite_sheet([], columns=1)

    def test_export_sprite_png(self):
        sp = make_character_sprite()
        with tempfile.TemporaryDirectory() as td:
            out = export_sprite_png(sp, os.path.join(td, 'char.png'), scale=2)
            self.assertTrue(os.path.isfile(out))
            self.assertGreater(os.path.getsize(out), 0)


class TestTilemap(unittest.TestCase):
    def test_set_get_fill_border(self):
        t = Tilemap(6, 4, 8)
        t.set(2, 1, '#ff0000')
        self.assertEqual(t.get(2, 1), '#ff0000')
        self.assertIsNone(t.get(0, 0))
        t.fill(0, 0, 1, 1, '#00ff00')
        self.assertEqual(t.get(1, 1), '#00ff00')
        t.border('#0000ff')
        self.assertEqual(t.get(0, 0), '#0000ff')
        self.assertEqual(t.get(5, 3), '#0000ff')
        self.assertEqual(t.get(1, 1), '#00ff00')
        with self.assertRaises(IndexError):
            t.set(99, 0, '#123456')
        with self.assertRaises(ValueError):
            t.set(0, 0, 'nothex')

    def test_from_heightmap_distinct_colors(self):
        from modelforge.core import noise
        t = Tilemap(20, 14, 4)
        t.from_heightmap(
            lambda x, y: noise.fbm2(x * 0.31 + 3.1, y * 0.31 + 7.7, 4) * 2.0)
        colors = set()
        for row in t.grid:
            for c in row:
                if c is not None:
                    colors.add(c)
        self.assertGreaterEqual(len(colors), 3)
        self.assertTrue(colors.issubset(
            {'#2a6fb0', '#d8c078', '#3f9d4f', '#8a8a8a', '#e8e8e8'}))

    def test_json_roundtrip(self):
        t = Tilemap(5, 3, 4)
        t.set(2, 1, '#abcd12')
        t.set(4, 0, '#00ff00')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'map.json')
            self.assertEqual(t.to_json(path), path)
            t2 = Tilemap.from_json(path)
        self.assertEqual((t2.w, t2.h, t2.tile_size), (5, 3, 4))
        self.assertEqual(t2.get(2, 1), '#abcd12')
        self.assertEqual(t2.grid, t.grid)

    def test_to_svg_and_to_png(self):
        t = Tilemap(4, 3, 6)
        t.from_heightmap(lambda x, y: ((x * 7 + y * 13) % 10) / 5.0 - 1.0)
        with tempfile.TemporaryDirectory() as td:
            svg_path = t.to_svg(os.path.join(td, 'map.svg'))
            self.assertTrue(os.path.isfile(svg_path))
            with open(svg_path, encoding='utf-8') as fh:
                content = fh.read()
            self.assertIn('<svg', content)
            self.assertIn('<rect', content)
            png_path = t.to_png(os.path.join(td, 'map.png'))
            self.assertTrue(os.path.isfile(png_path))
            self.assertGreater(os.path.getsize(png_path), 0)


if __name__ == '__main__':
    unittest.main()
