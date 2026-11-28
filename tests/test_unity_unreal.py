import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import tempfile
import unittest

from modelforge.sdk import new_scene
from modelforge.unity import UnityExporter, UnityUI
from modelforge.unreal import UnrealExporter, UMGSpec


def _build_demo_scene():
    """Create a scene with a cube and a sphere via the sdk builder."""
    b = new_scene()
    added = False
    for adder in ('add_cube', 'cube'):
        fn = getattr(b, adder, None)
        if callable(fn):
            fn(name='Cube')
            added = True
            break
    for adder in ('add_sphere', 'sphere'):
        fn = getattr(b, adder, None)
        if callable(fn):
            fn(name='Sphere')
            added = True
            break
    if not added:
        # Fall back to raw primitives registered on the builder/scene.
        from modelforge.core import primitives
        scene = getattr(b, 'scene', b)
        add = getattr(scene, 'add', None) or getattr(scene, 'add_object', None)
        if callable(add):
            add(primitives.cube(1.0))
            add(primitives.sphere(0.5, 12, 8))
    return b


class TestUnityUI(unittest.TestCase):
    def test_fluent_recording_and_json(self):
        ui = UnityUI()
        result = ui.canvas().panel('P').text('T', 'Hello').button('B', 'Click')
        self.assertIs(result, ui)
        kinds = [el['kind'] for el in ui.elements]
        self.assertEqual(kinds, ['canvas', 'panel', 'text', 'button'])
        self.assertEqual(ui.elements[1]['parent_index'], 0)
        self.assertEqual(ui.elements[2]['parent_index'], 1)
        self.assertEqual(ui.elements[3]['parent_index'], 1)
        self.assertEqual(ui.elements[2]['params']['text'], 'Hello')
        self.assertEqual(ui.elements[3]['params']['onClick_log'], 'Clicked')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'ui.json')
            self.assertEqual(ui.to_json(path), path)
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        self.assertEqual(len(data), 4)
        self.assertEqual(data[0]['kind'], 'canvas')
        self.assertEqual(data[1]['name'], 'P')

    def test_image_element(self):
        ui = UnityUI()
        ui.canvas().image('Logo', position=(4, 4), size=(32, 32),
                          color='#3355ff')
        self.assertEqual(ui.elements[-1]['kind'], 'image')
        self.assertEqual(ui.elements[-1]['params']['color'], '#3355ff')


class TestUnityExport(unittest.TestCase):
    def test_save_all(self):
        b = _build_demo_scene()
        with tempfile.TemporaryDirectory() as td:
            paths = UnityExporter(b.scene).save_all(td)
            self.assertTrue(paths)
            obj_paths = [p for p in paths if p.endswith('.obj')]
            self.assertTrue(obj_paths)
            for p in obj_paths:
                self.assertTrue(os.path.exists(p))
            cs_paths = [p for p in paths if p.endswith('.cs')]
            self.assertEqual(len(cs_paths), 1)
            with open(cs_paths[0], 'r', encoding='utf-8') as f:
                cs = f.read()
            self.assertIn('MenuItem', cs)
            self.assertIn('mesh.vertices', cs)
            self.assertIn('RecalculateNormals', cs)
            self.assertIn('namespace ModelForge', cs)
            self.assertIn('ModelForge > Build Scene', cs.replace('// ', ''))
            self.assertTrue(any(p.endswith('README_UNITY.txt') for p in paths))

    def test_builder_csharp_with_ui(self):
        b = _build_demo_scene()
        ui = UnityUI()
        ui.canvas().panel('P').text('T', 'Hello').button('B', 'Click')
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'builder.cs')
            UnityExporter(b.scene).save_builder_csharp(path, ui=ui)
            with open(path, 'r', encoding='utf-8') as f:
                cs = f.read()
        self.assertIn('BuildUI', cs)
        self.assertIn('RenderMode.ScreenSpaceOverlay', cs)
        self.assertIn('StandaloneInputModule', cs)
        self.assertIn('"Hello"', cs)
        self.assertIn('Debug.Log("Clicked")', cs)
        self.assertIn('Arial.ttf', cs)


class TestUMGSpec(unittest.TestCase):
    def test_fluent_recording_and_json(self):
        spec = UMGSpec()
        result = spec.canvas_panel('HUD').text_block('Title', 'MODELFORGE')
        self.assertIs(result, spec)
        spec.button('StartBtn', 'Start', position=(10, 60), size=(160, 40))
        spec.image('Logo', position=(340, 10), size=(80, 80), color='#ffffff')
        kinds = [el['kind'] for el in spec.elements]
        self.assertEqual(kinds,
                         ['canvas_panel', 'text_block', 'button', 'image'])
        self.assertEqual(spec.elements[1]['parent_index'], 0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'umg.json')
            self.assertEqual(spec.to_json(path), path)
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        self.assertEqual(len(data), 4)
        self.assertEqual(data[0]['kind'], 'canvas_panel')


class TestUnrealExport(unittest.TestCase):
    def test_save_import_script(self):
        b = _build_demo_scene()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'mf_import.py')
            UnrealExporter(b.scene).save_import_script(path)
            with open(path, 'r', encoding='utf-8') as f:
                script = f.read()
        self.assertIn('AssetImportTask', script)
        self.assertIn('spawn_actor_from_object', script)
        self.assertIn('MaterialEditingLibrary', script)
        self.assertIn('import unreal', script)
        # generated script must itself be valid python
        compile(script, path, 'exec')

    def test_save_all(self):
        b = _build_demo_scene()
        spec = UMGSpec().canvas_panel('HUD').text_block('Title', 'Hello')
        with tempfile.TemporaryDirectory() as td:
            paths = UnrealExporter(b.scene).save_all(td, umg_spec=spec)
            self.assertTrue(any(p.endswith('.obj') for p in paths))
            self.assertTrue(any(p.endswith('mf_import.py') for p in paths))
            self.assertTrue(any(p.endswith('README_UNREAL.txt') for p in paths))
            script = [p for p in paths if p.endswith('mf_import.py')][0]
            with open(script, 'r', encoding='utf-8') as f:
                text = f.read()
            self.assertIn('WB_HUD', text)
            self.assertIn('text_block', text)


if __name__ == '__main__':
    unittest.main()
