"""Tests for MFScript: lexer, parser, runtime verbs, caps and output."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modelforge.script import (MFScriptError, MFScriptRuntimeError,
                               MFScriptSyntaxError, parse, run_file,
                               run_script, tokenize)
from modelforge.script.parser import parse_expression_source


class LexerTests(unittest.TestCase):
    def test_basic_stream(self):
        tokens = tokenize('box as "Wall" size=(2, 1.5, 0.3)')
        kinds = [t.kind for t in tokens if t.kind != 'NEWLINE']
        self.assertEqual(kinds, ['NAME', 'KEYWORD', 'STRING', 'NAME',
                                 'OP', 'OP', 'NUMBER', 'OP', 'NUMBER',
                                 'OP', 'NUMBER', 'OP', 'EOF'])

    def test_indent_dedent(self):
        tokens = tokenize('repeat 2 as i:\n    box as "b"\nbox as "c"\n')
        kinds = [t.kind for t in tokens]
        self.assertIn('INDENT', kinds)
        self.assertIn('DEDENT', kinds)
        # INDENT opens the block line; DEDENT precedes the outdented line
        first = kinds.index('INDENT')
        self.assertEqual(kinds[first + 1], 'NAME')      # box
        self.assertEqual(kinds[first + 4], 'NEWLINE')
        self.assertEqual(kinds[first + 5], 'DEDENT')
        self.assertEqual(kinds[first + 6], 'NAME')      # outdented box

    def test_comments_and_blank_lines(self):
        tokens = tokenize('# only a comment\n\n   \nbox as "B"\n')
        names = [t.value for t in tokens if t.kind == 'NAME']
        self.assertEqual(names, ['box'])

    def test_hash_inside_string_kept(self):
        tokens = tokenize('box as "#tag"\n')
        strings = [t.value for t in tokens if t.kind == 'STRING']
        self.assertEqual(strings, ['#tag'])

    def test_operators(self):
        tokens = tokenize('let x = 1 >= 2 != 3 == 4 <= 5 < 6 > 7\n')
        ops = [t.value for t in tokens if t.kind == 'OP']
        self.assertEqual(ops, ['=', '>=', '!=', '==', '<=', '<', '>'])

    def test_unterminated_string(self):
        with self.assertRaises(MFScriptSyntaxError):
            tokenize('box as "oops\n')

    def test_bad_character(self):
        with self.assertRaises(MFScriptSyntaxError):
            tokenize('box @ 3\n')

    def test_line_numbers(self):
        tokens = tokenize('let a = 1\nlet b = )\n')
        bad = [t for t in tokens if t.kind == 'OP' and t.value == ')'][0]
        self.assertEqual(bad.line, 2)


class ParserTests(unittest.TestCase):
    def test_let_and_verb(self):
        program = parse('let wall_h = 2.4\nbox as "W" size=wall_h\n')
        self.assertEqual(program[0]['type'], 'let')
        self.assertEqual(program[0]['name'], 'wall_h')
        self.assertEqual(program[1]['type'], 'verb')
        self.assertEqual(program[1]['verb'], 'box')
        self.assertEqual(program[1]['as'], 'W')

    def test_repeat_block(self):
        program = parse('repeat 4 as i:\n    box as "p_{i}"\n')
        self.assertEqual(program[0]['type'], 'repeat')
        self.assertEqual(program[0]['var'], 'i')
        self.assertEqual(len(program[0]['body']), 1)

    def test_if_else(self):
        program = parse('if count() > 3:\n    print "big"\nelse:\n    print "small"\n')
        self.assertEqual(program[0]['type'], 'if')
        self.assertEqual(len(program[0]['orelse']), 1)

    def test_for_range_step(self):
        program = parse('for i in range(2, 8, 2):\n    print i\n')
        self.assertEqual(program[0]['type'], 'for')
        self.assertEqual(program[0]['var'], 'i')

    def test_fn_def(self):
        program = parse('fn tower(name, x):\n    box as "{name}" at=(x, 0, 0)\n')
        self.assertEqual(program[0]['type'], 'fn')
        self.assertEqual(program[0]['params'], ['name', 'x'])

    def test_nested_blocks(self):
        source = ('repeat 2 as i:\n'
                  '    if i > 0:\n'
                  '        print "again"\n')
        program = parse(source)
        self.assertEqual(program[0]['body'][0]['type'], 'if')

    def test_unknown_verb_error(self):
        with self.assertRaises(MFScriptSyntaxError):
            parse('explodeit as "X"\n')

    def test_missing_block_error(self):
        with self.assertRaises(MFScriptSyntaxError):
            parse('repeat 3 as i:\nlet x = 1\n')

    def test_bad_indent_error(self):
        with self.assertRaises(MFScriptSyntaxError):
            parse('repeat 3 as i:\n    box as "a"\n  box as "b"\n')

    def test_expression_ast(self):
        node = parse_expression_source('2 + 3 * (4 - 1)')
        self.assertEqual(node['k'], 'bin')

    def test_scene_statement(self):
        program = parse('scene "Castle"\n')
        self.assertEqual(program[0]['type'], 'scene')
        self.assertEqual(program[0]['name'], 'Castle')


class RuntimeVerbTests(unittest.TestCase):
    def test_primitives_and_counts(self):
        manifest = run_script(
            'scene "T"\n'
            'box as "B" size=2\n'
            'sphere as "S" r=0.5\n'
            'cylinder as "C" r=0.4 h=1.5\n'
            'cone as "K" r=0.5 h=1\n'
            'torus as "T2" R=0.8 r=0.2\n'
            'plane as "P" size=6\n'
            'grid as "G" size=4 subdiv=6\n'
            'circle as "C2" r=1\n'
            'icosphere as "I" r=0.4 subdiv=1\n')
        self.assertEqual(manifest['object_count'], 9)
        self.assertEqual(manifest['scene'], 'T')
        self.assertIn('B', manifest['objects'])

    def test_lathe_and_sweep(self):
        manifest = run_script(
            'lathe as "Vase" profile=[(0,0),(0.3,0),(0.3,1),(0.1,1.2)] seg=12\n'
            'sweep as "Pipe" profile=[(0.05,0),(0,0.06),(-0.05,0)] path=[(0,0,0),(0,1,0)] seg=10\n')
        self.assertEqual(manifest['object_count'], 2)
        self.assertGreater(manifest['faces'], 0)

    def test_variables_and_interpolation(self):
        manifest = run_script(
            'let n = 3\n'
            'repeat n as i:\n'
            '    box as "b_{i}" size=0.5 at=(i, 0, 0)\n')
        self.assertEqual(manifest['object_count'], 3)
        self.assertIn('b_0', manifest['objects'])
        self.assertIn('b_2', manifest['objects'])

    def test_move_rotate_resize_paint(self):
        manifest = run_script(
            'box as "B" size=1\n'
            'move on "B" to=(1, 2, 3)\n'
            'move on "B" by=(0, 1, 0)\n'
            'rotate on "B" deg=45 axis=z\n'
            'resize on "B" scale=(2, 1, 1)\n'
            'paint on "B" color="#ff0000" metalness=0.5 roughness=0.3\n')
        builder_objects = list(manifest['objects'])
        self.assertEqual(builder_objects, ['B'])

    def test_move_targets_last_object_by_default(self):
        manifest = run_script(
            'sphere as "S1" r=0.5\n'
            'sphere as "S2" r=0.5\n'
            'move to=(4, 0, 0)\n')
        self.assertEqual(manifest['object_count'], 2)

    def test_fn_and_call(self):
        manifest = run_script(
            'fn tower(name, x):\n'
            '    cylinder as "{name}" r=0.5 h=3 at=(x, 1.5, -3)\n'
            'call tower("T1", 2.0)\n'
            'call tower("T2", -2.0)\n')
        self.assertIn('T1', manifest['objects'])
        self.assertIn('T2', manifest['objects'])

    def test_if_else_and_expressions(self):
        manifest = run_script(
            'let x = 10\n'
            'if x > 5:\n'
            '    print "big"\n'
            'else:\n'
            '    print "small"\n')
        self.assertEqual(manifest['log'], ['big'])

    def test_merge_removes_sources(self):
        manifest = run_script(
            'box as "A" size=1 at=(0,0,0)\n'
            'box as "B" size=1 at=(2,0,0)\n'
            'merge as "AB" from=["A", "B"]\n')
        self.assertEqual(manifest['objects'], ['AB'])

    def test_mesh_ops_change_geometry(self):
        manifest = run_script(
            'box as "B" size=1 subdiv=1\n'
            'inset on "B" faces=[0] thickness=0.2\n'
            'bevel on "B" faces=[0] width=0.05 depth=0.05\n'
            'solidify on "B" thickness=0.1\n')
        self.assertGreater(manifest['faces'], 12)

    def test_material_verb_and_reference(self):
        manifest = run_script(
            'material as "gold" color=(0.9,0.7,0.2) metalness=0.9 roughness=0.2\n'
            'torus as "Ring" R=0.5 r=0.1\n'
            'paint on "Ring" material="gold"\n')

        self.assertEqual(manifest['object_count'], 1)

    def test_light_camera_render_export(self):
        out_dir = '/tmp/mfscript_test_out'
        manifest = run_script(
            'scene "Out"\n'
            'box as "B" size=1\n'
            'light kind=sun from=(4,6,-3)\n'
            'light kind=point at=(0,3,2)\n'
            'camera at=(5,4,-6) look=(0,0,0) fov=50\n'
            'render "preview.png" width=320 height=240\n'
            'export "model.glb"\n',
            out_dir=out_dir)
        self.assertTrue(os.path.exists(os.path.join(out_dir,
                                                    'preview.png')))
        self.assertTrue(os.path.exists(os.path.join(out_dir, 'model.glb')))
        self.assertEqual(manifest['renders'], [os.path.join(out_dir,
                                                            'preview.png')])

    def test_terrain_and_scatter_verbs(self):
        manifest = run_script(
            'terrain as "Hills" size=10 subdiv=16 amplitude=1.0 seed=3 water=0.2\n'
            'scatter on "Hills" as "Forest" kind=pine count=8 seed=7\n'
            'scatter as "Rocks" kind=rock count=6 seed=9 extent=(8, 0, 8)\n'
            'scatter as "Ring" kind=gem count=5 layout=ring radius=4\n'
            'scatter as "Grid" kind=bush count=6 layout=grid cols=3 rows=2 spacing=(2, 0, 2)\n')
        names = manifest['objects']
        self.assertIn('Hills', names)
        self.assertIn('Hills_Water', names)
        self.assertEqual(manifest['object_count'], 6)

    def test_all_scatter_kinds(self):
        lines = []
        for kind in ('rock', 'tree', 'pine', 'bush', 'pillar', 'gem'):
            lines.append('scatter as "%s" kind=%s count=2 extent=(4,0,4)'
                         % (kind, kind))
        manifest = run_script('\n'.join(lines))
        self.assertEqual(manifest['object_count'], 6)

    def test_builtin_functions(self):
        manifest = run_script(
            'box as "A" size=1\n'
            'print count()\n'
            'print verts("A")\n'
            'print faces("A")\n'
            'print exists("A")\n'
            'print sqrt(9) + floor(2.7) + abs(-3) + min(1, 2) + max(1, 2)\n')
        self.assertEqual(manifest['log'], ['1', '8', '12', 'True', '11'])

    def test_return_value_from_fn(self):
        manifest = run_script(
            'fn double(x):\n'
            '    return x * 2\n'
            'let y = double(21)\n'
            'print y\n')
        self.assertEqual(manifest['log'], ['42'])

    def test_string_concat_and_math_in_strings(self):
        manifest = run_script(
            'let tag = "wall"\n'
            'print tag + "-" + "east"\n'
            'box as "x_{1 + 1}" size=0.5\n')
        self.assertEqual(manifest['log'], ['wall-east'])
        self.assertIn('x_2', manifest['objects'])


class RuntimeSafetyTests(unittest.TestCase):
    def test_repeat_cap(self):
        with self.assertRaises(MFScriptError):
            run_script('repeat 501 as i:\n    print i\n')

    def test_object_cap(self):
        with self.assertRaises(MFScriptError):
            run_script('repeat 500 as i:\n    box as "b_{i}"\n'
                       'repeat 500 as j:\n    box as "c_{j}"\n')

    def test_undefined_variable(self):
        with self.assertRaises(MFScriptRuntimeError):
            run_script('let y = missing\n')

    def test_unknown_target(self):
        with self.assertRaises(MFScriptRuntimeError):
            run_script('move on "Ghost" to=(0, 0, 0)\n')

    def test_unknown_scatter_kind(self):
        with self.assertRaises(MFScriptRuntimeError):
            run_script('scatter as "X" kind=dragon count=2\n')

    def test_unknown_material(self):
        with self.assertRaises(MFScriptRuntimeError):
            run_script('box as "B"\npaint on "B" material="nope"\n')

    def test_division_by_zero(self):
        with self.assertRaises(MFScriptError):
            run_script('let x = 1 / 0\n')

    def test_recursion_cap(self):
        with self.assertRaises(MFScriptError):
            run_script('fn loop(n):\n    call loop(n + 1)\ncall loop(0)\n')

    def test_export_bad_format(self):
        with self.assertRaises(MFScriptError):
            run_script('box as "B"\nexport "model.xyz"\n')


class RunFileTests(unittest.TestCase):
    def test_run_file_end_to_end(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            script_path = os.path.join(tmp, 'mini.mf')
            with open(script_path, 'w') as handle:
                handle.write('scene "Mini"\n'
                             'box as "B" size=1\n'
                             'render "mini.png" width=160 height=120\n'
                             'export "mini.glb"\n')
            manifest = run_file(script_path, out_dir=os.path.join(tmp,
                                                                  'out'))
            self.assertEqual(manifest['scene'], 'Mini')
            self.assertTrue(os.path.exists(
                os.path.join(tmp, 'out', 'mini.png')))


class DeformerVerbTests(unittest.TestCase):
    """The organic-shape verbs: bend, twist, taper, stretch, bulge, wave,
    spherify, shear (see modelforge/core/deform.py)."""

    def _bounds(self, mesh):
        lo = [min(v[i] for v in mesh.verts) for i in range(3)]
        hi = [max(v[i] for v in mesh.verts) for i in range(3)]
        return lo, hi

    def test_every_deformer_verb_runs(self):
        for verb in ('bend', 'twist', 'taper', 'stretch', 'bulge', 'wave',
                     'spherify', 'shear'):
            manifest = run_script(
                'scene "D"\n'
                'cylinder as "C" r=0.4 h=2.0 seg=12 rings=6\n'
                '%s on "C"\n' % verb)
            self.assertEqual(manifest['object_count'], 1, verb)
            self.assertGreater(manifest['verts'], 80, verb)

    def test_topology_preserved(self):
        before = run_script('cylinder as "C" r=0.4 h=2 seg=12 rings=6\n')
        after = run_script('cylinder as "C" r=0.4 h=2 seg=12 rings=6\n'
                           'bend on "C" angle=120\n'
                           'twist on "C" angle=90\n'
                           'taper on "C" end=0.4\n'
                           'spherify on "C" factor=0.3\n')
        self.assertEqual(before['verts'], after['verts'])
        self.assertEqual(before['faces'], after['faces'])

    def test_bend_full_turn_makes_ring(self):
        from modelforge.core.primitives import cylinder
        from modelforge.core.deform import bend
        mesh = bend(cylinder(r=0.5, h=6.283185, seg=48, rings=12),
                    axis='y', angle=360.0)
        lo, hi = self._bounds(mesh)
        # closed torus: ring spans R - tube .. R + tube in two axes
        self.assertAlmostEqual(hi[0] - lo[0], 3.0, places=1)
        self.assertAlmostEqual(hi[2] - lo[2], 1.0, places=1)

    def test_stretch_volume_preserved(self):
        from modelforge.core.primitives import cube
        from modelforge.core.deform import stretch
        mesh = stretch(cube(size=2.0), axis='y', factor=2.0)
        lo, hi = self._bounds(mesh)
        self.assertAlmostEqual(hi[1] - lo[1], 4.0, places=5)
        self.assertAlmostEqual(hi[0] - lo[0], 2.0 / (2 ** 0.5), places=3)

    def test_spherify_cube_becomes_ball(self):
        from modelforge.core.primitives import cube
        from modelforge.core.deform import spherify
        mesh = spherify(cube(size=2.0), factor=1.0)
        dists = [(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
                 for v in mesh.verts]
        self.assertAlmostEqual(max(dists) - min(dists), 0.0, places=4)

    def test_rings_parameter_adds_resolution(self):
        thin = run_script('cylinder as "C" r=0.5 h=2 seg=12\n')
        dense = run_script('cylinder as "C" r=0.5 h=2 seg=12 rings=8\n')
        self.assertGreater(dense['verts'], thin['verts'] * 3)

    def test_deform_chain_example_runs(self):
        import tempfile
        example = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), 'examples', 'creature.mf')
        with tempfile.TemporaryDirectory() as tmp:
            manifest = run_file(example, out_dir=tmp)
            self.assertEqual(manifest['object_count'], 14)
            self.assertTrue(os.path.exists(
                os.path.join(tmp, 'creature.obj')))


if __name__ == '__main__':
    unittest.main()
