import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from modelforge.roblox import (RobloxPlace, ScreenGui, mesh_to_parts,
                               add_mesh_to_place, game_template, build_game)
from modelforge.roblox.ui import Frame

try:
    from modelforge.core import primitives
    HAS_CORE = True
except ImportError:
    HAS_CORE = False


def mesh_bounds(mesh):
    """Best-effort bbox of a mesh; falls back to a +/-2 cube."""
    for attr in ('vertices', 'verts', 'positions'):
        verts = getattr(mesh, attr, None)
        if verts:
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            zs = [v[2] for v in verts]
            return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))
    return (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0)


def make_mesh(size=4):
    try:
        return primitives.cube(size=size)
    except TypeError:
        return primitives.cube()


class GameTemplateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_roblox_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _save_template(self, name='TestGame'):
        place = game_template(name)
        path = os.path.join(self.tmp, 'game.rbxlx')
        self.assertEqual(place.save(path), path)
        return path, place

    def test_save_returns_path_and_parses(self):
        path, _place = self._save_template()
        self.assertTrue(os.path.exists(path))
        tree = ET.parse(path)
        root = tree.getroot()
        self.assertEqual(root.tag, 'roblox')
        self.assertEqual(root.get('version'), '4')

    def test_required_classes_present(self):
        path, _place = self._save_template()
        root = ET.parse(path).getroot()
        classes = {item.get('class') for item in root.iter('Item')}
        for expected in ('Part', 'SpawnLocation', 'ScreenGui', 'Frame',
                         'TextLabel', 'TextButton', 'UICorner', 'Script'):
            self.assertIn(expected, classes,
                          'missing Item class %r; have %r'
                          % (expected, sorted(classes)))

    def test_color3uint8_positive(self):
        path, _place = self._save_template()
        root = ET.parse(path).getroot()
        values = [int(el.text) for el in root.iter('Color3uint8')]
        self.assertTrue(values)
        for value in values:
            self.assertGreater(value, 0)
        # Alpha channel is always set (0xFF000000 base).
        self.assertTrue(all(value >= 0xFF000000 for value in values))

    def test_leaderstats_script(self):
        path, _place = self._save_template()
        root = ET.parse(path).getroot()
        sources = [el.text or '' for el in root.iter('ProtectedString')]
        self.assertTrue(sources)
        self.assertTrue(any('leaderstats' in src for src in sources),
                        'no script contains leaderstats')
        self.assertTrue(any('Score' in src for src in sources))

    def test_spawn_and_walls(self):
        _path, place = self._save_template()
        classes = [rec['class'] for rec in place._parts]
        self.assertEqual(classes.count('SpawnLocation'), 1)
        self.assertEqual(classes.count('Part'), 5)  # baseplate + 4 walls
        names = [rec['name'] for rec in place._parts]
        for expected in ('Baseplate', 'WallNorth', 'WallSouth', 'WallEast',
                         'WallWest'):
            self.assertIn(expected, names)

    def test_build_game_alias(self):
        self.assertIs(build_game, game_template)


class RobloxPlaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_place_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _parse(self, place):
        path = os.path.join(self.tmp, 'place.rbxlx')
        place.save(path)
        return ET.parse(path).getroot()

    def test_add_part_record(self):
        place = RobloxPlace('Zed')
        record = place.add_part(name='Crate', size=(2, 3, 4),
                                position=(1, 2, 3), yaw_deg=90,
                                color=(1.0, 0.0, 0.0), material='Neon',
                                shape='Cylinder', transparency=0.25)
        self.assertEqual(record['class'], 'Part')
        self.assertEqual(record['material'], 288)
        self.assertEqual(record['shape'], 2)
        root = self._parse(place)
        part = [el for el in root.iter('Item')
                if el.get('class') == 'Part'][0]
        name_el = part.find("./Properties/string[@name='Name']")
        self.assertEqual(name_el.text, 'Crate')
        size_el = part.find("./Properties/Vector3[@name='size']")
        self.assertEqual(size_el.find('X').text, '2')
        self.assertEqual(size_el.find('Z').text, '4')
        cframe = part.find("./Properties/Coordinate3[@name='CFrame']")
        self.assertAlmostEqual(float(cframe.find('Y').text), 2.0)
        # yaw 90deg: transposed matrix has sin in R20
        self.assertAlmostEqual(float(cframe.find('R20').text), 1.0, places=5)
        color_el = part.find("./Properties/Color3uint8[@name='Color3uint8']")
        self.assertEqual(int(color_el.text), 0xFF000000 | (255 << 16))
        token_el = part.find("./Properties/token[@name='Shape']")
        self.assertEqual(token_el.text, '2')

    def test_point_light_nested(self):
        place = RobloxPlace()
        place.add_part(name='Lamp', size=(1, 1, 1), position=(0, 5, 0))
        record = place.add_point_light('Lamp', brightness=2.0, range_=32.0)
        self.assertEqual(record['children'][0]['class'], 'PointLight')
        root = self._parse(place)
        lamp = [el for el in root.iter('Item') if el.get('class') == 'Part'][0]
        lights = lamp.findall('Item[@class="PointLight"]')
        self.assertEqual(len(lights), 1)
        brightness = lights[0].find("./Properties/float[@name='Brightness']")
        self.assertEqual(float(brightness.text), 2.0)

    def test_point_light_missing_part_raises(self):
        place = RobloxPlace()
        with self.assertRaises(KeyError):
            place.add_point_light('Nope')

    def test_local_script_under_starter_player(self):
        place = RobloxPlace()
        place.add_script('Clicker', 'print("hi")', kind='LocalScript')
        root = self._parse(place)
        classes = {el.get('class') for el in root.iter('Item')}
        self.assertIn('StarterPlayer', classes)
        self.assertIn('StarterPlayerScripts', classes)
        self.assertIn('LocalScript', classes)
        self.assertNotIn('ServerScriptService', classes)

    def test_cdata_escaping(self):
        place = RobloxPlace()
        tricky = 'local s = "a]]>b"'
        place.add_script('Tricky', tricky)
        root = self._parse(place)
        source = [el for el in root.iter('ProtectedString')][0]
        self.assertEqual(source.text, tricky)

    def test_invalid_material_raises(self):
        place = RobloxPlace()
        with self.assertRaises(ValueError):
            place.add_part(material='Unobtainium')

    def test_referents_unique(self):
        place = game_template('Refs')
        root = self._parse(place)
        refs = [el.get('referent') for el in root.iter('Item')]
        self.assertEqual(len(refs), len(set(refs)))


class ScreenGuiTests(unittest.TestCase):
    def test_fluent_chain_and_structure(self):
        gui = ScreenGui('Hud', reset_on_spawn=False)
        frame = gui.frame('Panel', position=(4, 4), size=(120, 60),
                          bg='#101010', transparency=0.2)
        self.assertIsInstance(frame, Frame)
        result = frame.textlabel('Label', 'Hi', position=(0, 0), size=(120, 30))
        self.assertIs(result, frame)
        result = frame.textbutton('Btn', 'Go', position=(10, 30),
                                  size=(60, 20), corner_radius=6,
                                  hover_hint='click me')
        self.assertIs(result, frame)
        result = gui.uigradient(['#ff0000', '#0000ff'], rotation=45)
        self.assertIs(result, gui)

        item = gui.to_item_dict()
        self.assertEqual(item['class'], 'ScreenGui')
        self.assertEqual(item['props']['Name'], 'Hud')
        self.assertFalse(item['props']['ResetOnSpawn'])
        frame_item = item['children'][0]
        self.assertEqual(frame_item['class'], 'Frame')
        kinds = [child['class'] for child in frame_item['children']]
        self.assertEqual(kinds, ['TextLabel', 'TextButton', 'UIGradient'])
        button = frame_item['children'][1]
        self.assertEqual(button['children'][0]['class'], 'UICorner')

    def test_frame_corner_radius_attaches_uicorner(self):
        gui = ScreenGui()
        gui.frame('Rounded', corner_radius=12)
        item = gui.to_item_dict()
        corners = [child for child in item['children'][0]['children']
                   if child['class'] == 'UICorner']
        self.assertEqual(len(corners), 1)
        self.assertEqual(corners[0]['props']['CornerRadius']['__udim__'],
                         (0.0, 12))

    def test_frame_corner_method(self):
        gui = ScreenGui()
        frame = gui.frame('Flat')
        self.assertIs(frame.corner(8), frame)
        item = gui.to_item_dict()
        self.assertEqual(item['children'][0]['children'][0]['class'],
                         'UICorner')

    def test_transparent_bg(self):
        gui = ScreenGui()
        frame = gui.frame('Panel', bg='transparent')
        frame.textlabel('L', 'text', bg='transparent')
        item = gui.to_item_dict()
        self.assertEqual(item['children'][0]['props']['BackgroundTransparency'],
                         1.0)
        self.assertNotIn('BackgroundColor3',
                         item['children'][0]['props'])
        label = item['children'][0]['children'][0]
        self.assertEqual(label['props']['BackgroundTransparency'], 1.0)

    def test_uigradient_without_frame_raises(self):
        gui = ScreenGui()
        with self.assertRaises(RuntimeError):
            gui.corner(8)


@unittest.skipUnless(HAS_CORE, 'modelforge.core unavailable')
class MeshToPartsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mf_mesh_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cube_voxelized(self):
        mesh = make_mesh(size=4)
        boxes = mesh_to_parts(mesh, voxel_size=1.0)
        self.assertGreaterEqual(len(boxes), 1)
        lo, hi = mesh_bounds(mesh)
        for box in boxes:
            sx, sy, sz = box['size']
            self.assertTrue(sx > 0 and sy > 0 and sz > 0,
                            'non-positive size %r' % (box['size'],))
            for dim in range(3):
                center = box['position'][dim]
                self.assertGreaterEqual(center, lo[dim] - 1.0,
                                        'center below bbox')
                self.assertLessEqual(center, hi[dim] + 1.0,
                                     'center above bbox')

    def test_volume_approximation(self):
        mesh = make_mesh(size=4)
        boxes = mesh_to_parts(mesh, voxel_size=1.0)
        volume = sum(b['size'][0] * b['size'][1] * b['size'][2]
                     for b in boxes)
        self.assertGreaterEqual(volume, 8.0)   # shell coverage sanity
        self.assertLessEqual(volume, 4 ** 3 * 2.0 + 8.0)

    def test_max_parts_cap(self):
        mesh = make_mesh(size=4)
        boxes = mesh_to_parts(mesh, voxel_size=0.25, max_parts=5)
        self.assertEqual(len(boxes), 5)

    def test_invalid_voxel_size(self):
        mesh = make_mesh(size=2)
        with self.assertRaises(ValueError):
            mesh_to_parts(mesh, voxel_size=0.0)

    def test_add_mesh_to_place_increases_part_count(self):
        place = RobloxPlace('Meshed')
        path1 = os.path.join(self.tmp, 'before.rbxlx')
        place.save(path1)
        before = len([el for el in ET.parse(path1).getroot().iter('Item')
                      if el.get('class') == 'Part'])

        offset = (0, 10, 0)
        add_mesh_to_place(place, make_mesh(size=2), 'Tower', '#ff0000',
                          voxel_size=1.0, position=offset, yaw_deg=45)
        path2 = os.path.join(self.tmp, 'after.rbxlx')
        place.save(path2)
        root2 = ET.parse(path2).getroot()
        after = len([el for el in root2.iter('Item')
                     if el.get('class') == 'Part'])
        self.assertGreater(after, before)

        parts = [rec for rec in place._parts if rec['name'].startswith('Tower')]
        self.assertTrue(parts)
        self.assertTrue(all(rec['class'] == 'Part' for rec in parts))
        lo, hi = mesh_bounds(make_mesh(size=2))
        for rec in parts:
            for dim in range(3):
                center = rec['position'][dim] - offset[dim]
                self.assertGreaterEqual(center, lo[dim] - 1.0)
                self.assertLessEqual(center, hi[dim] + 1.0)


if __name__ == '__main__':
    unittest.main()
