"""MFScript runtime: executes the parsed AST against a SceneBuilder.

The runtime owns:

* a verb table (one handler per modeling verb — the language's
  vocabulary, see ``docs/MFSCRIPT.md``),
* a deterministic expression evaluator (no randomness unless the script
  calls ``rand()``, which is seeded once per run),
* string interpolation — ``"post_{i}"`` evaluates ``i`` in the current
  scope,
* safety caps (loop iteration, object count, recursion depth) so a
  runaway AI script fails fast instead of exhausting memory.

``run_script(source, out_dir=None)`` returns a manifest dict describing
everything the run produced, so chatbot AIs can quote it back to the
user.
"""

import math
import os
import re
import random

from .lexer import MFScriptSyntaxError, tokenize
from .parser import _Parser, parse, parse_expression_source
from ..sdk.builder import new_scene
from ..core.material import Material
from ..core.mesh import merge_meshes

__all__ = ['MFScriptError', 'MFScriptRuntimeError', 'run_script',
           'run_file', 'Interpreter', 'MAX_ITERATIONS', 'MAX_OBJECTS']

MAX_ITERATIONS = 500          # per repeat/for statement
MAX_OBJECTS = 900             # per run
MAX_RECURSION = 24            # fn call depth
_BUILTIN_MATH = {
    'abs': abs, 'min': min, 'max': max, 'floor': math.floor,
    'ceil': math.ceil, 'round': round, 'sqrt': math.sqrt, 'sin': math.sin,
    'cos': math.cos, 'tan': math.tan, 'atan': math.atan, 'pow': pow,
    'int': int, 'float': float,
}

# Bare words that may appear after ``key=`` without quotes; variables of
# the same name always win, these are only used as a fallback.
_LITERAL_WORDS = frozenset((
    'sun', 'point', 'directional', 'shaded', 'wireframe', 'flat',
    'random', 'ring', 'grid',
    'rock', 'tree', 'pine', 'bush', 'pillar', 'gem',
    'x', 'y', 'z',
))


class MFScriptError(Exception):
    """Base class for all MFScript execution errors."""


class MFScriptRuntimeError(MFScriptError):
    """Raised when a script does something invalid at run time."""

    def __init__(self, message, line=None):
        self.line = line
        if line is not None:
            message = 'line %d: %s' % (line, message)
        super(MFScriptRuntimeError, self).__init__(message)


class _ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


def _as_vec3(value, what):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    raise MFScriptRuntimeError('%s must be an (x, y, z) tuple' % what)


def _as_vec2(value, what):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise MFScriptRuntimeError('%s must be an (u, v) tuple' % what)


def _as_float(value, what):
    if isinstance(value, (int, float)):
        return float(value)
    raise MFScriptRuntimeError('%s must be a number' % what)


class Interpreter(object):
    """Executes one MFScript program against a fresh SceneBuilder."""

    def __init__(self, out_dir=None, rand_seed=1337):
        self.out_dir = out_dir
        self.builder = None
        self.globals = {}
        self.functions = {}
        self.log = []
        self.renders = []
        self.exports = []
        self.last_object = None
        self._rng = random.Random(rand_seed)
        self._object_count = 0
        self._depth = 0

    # ------------------------------------------------------------------
    # entry points
    # ------------------------------------------------------------------
    def run(self, source, scene_name=None):
        statements = parse(source)
        self.builder = new_scene(name=scene_name or 'MFScript')
        for statement in statements:
            self.exec_stmt(statement, self.globals)
        return self.manifest()

    def manifest(self):
        objects = list(self.builder.objects)
        verts = faces = 0
        for obj in self.builder.objects.values():
            if obj.mesh is not None:
                verts += obj.mesh.vertex_count()
                faces += obj.mesh.face_count()
        return {
            'language': 'MFScript',
            'scene': self.builder.scene.name,
            'objects': objects,
            'object_count': len(objects),
            'verts': verts,
            'faces': faces,
            'renders': list(self.renders),
            'exports': list(self.exports),
            'log': list(self.log),
            'warnings': self.builder.validate(),
        }

    # ------------------------------------------------------------------
    # expression evaluation
    # ------------------------------------------------------------------
    def eval_expr(self, node, env, line=None):
        kind = node['k']
        if kind == 'num':
            return node['v']
        if kind == 'const':
            return node['v']
        if kind == 'str':
            return self.interpolate(node['v'], env, line)
        if kind == 'name':
            name = node['v']
            if name in env:
                return env[name]
            if name in self.globals:
                return self.globals[name]
            if name == 'pi':
                return math.pi
            if name in _LITERAL_WORDS:
                return name
            raise MFScriptRuntimeError(
                'undefined variable %r (define it with "let %s = ...")'
                % (name, name), line)
        if kind == 'tuple':
            return tuple(self.eval_expr(item, env, line)
                         for item in node['items'])
        if kind == 'list':
            return [self.eval_expr(item, env, line)
                    for item in node['items']]
        if kind == 'neg':
            return -_as_float(self.eval_expr(node['a'], env, line),
                              'operand of unary -')
        if kind == 'not':
            return not self.truthy(node['a'], env, line)
        if kind == 'bin':
            return self._binary(node, env, line)
        if kind == 'cmp':
            return self._compare(node, env, line)
        if kind == 'bool':
            left = self.truthy(node['a'], env, line)
            if node['op'] == 'and':
                return left and self.truthy(node['b'], env, line)
            return left or self.truthy(node['b'], env, line)
        if kind == 'call':
            return self._call_function(node['name'], node['args'], env,
                                       line)
        raise MFScriptRuntimeError('bad expression node %r' % kind, line)

    def truthy(self, node, env, line):
        return bool(self.eval_expr(node, env, line))

    def _binary(self, node, env, line):
        a = self.eval_expr(node['a'], env, line)
        b = self.eval_expr(node['b'], env, line)
        op = node['op']
        if op == '+':
            if isinstance(a, str) or isinstance(b, str):
                return str(a) + str(b)
            return a + b
        if op == '-':
            return a - b
        if op == '*':
            if isinstance(a, str) and isinstance(b, (int, float)):
                return a * int(b)
            return a * b
        if op == '/':
            if float(b) == 0.0:
                raise MFScriptRuntimeError('division by zero', line)
            return float(a) / float(b)
        raise MFScriptRuntimeError('unknown operator %r' % op, line)

    def _compare(self, node, env, line):
        a = self.eval_expr(node['a'], env, line)
        b = self.eval_expr(node['b'], env, line)
        op = node['op']
        if op == '==':
            return a == b
        if op == '!=':
            return a != b
        if op == '>':
            return a > b
        if op == '<':
            return a < b
        if op == '>=':
            return a >= b
        if op == '<=':
            return a <= b
        raise MFScriptRuntimeError('unknown comparison %r' % op, line)

    def _call_function(self, name, arg_nodes, env, line):
        args = [self.eval_expr(a, env, line) for a in arg_nodes]
        builder = self.builder
        if name == 'count':
            return len(builder.objects)
        if name == 'verts':
            obj = builder.objects.get(str(args[0]))
            return obj.mesh.vertex_count() if obj and obj.mesh else 0
        if name == 'faces':
            obj = builder.objects.get(str(args[0]))
            return obj.mesh.face_count() if obj and obj.mesh else 0
        if name == 'exists':
            return str(args[0]) in builder.objects
        if name == 'bbox':
            obj = builder.objects.get(str(args[0]))
            if obj is None:
                raise MFScriptRuntimeError(
                    'bbox(): unknown object %r' % (args[0],), line)
            return obj.bounding_box_world()
        if name == 'rand':
            return self._rng.random()
        if name in self.functions:
            return self._call_script_fn(name, args, line)
        if name in _BUILTIN_MATH:
            return _BUILTIN_MATH[name](*args)
        raise MFScriptRuntimeError(
            'unknown function %r (builtins: count, verts, faces, exists, '
            'bbox, rand, %s)' % (name, ', '.join(sorted(_BUILTIN_MATH))),
            line)

    def _call_script_fn(self, name, args, line):
        params, body = self.functions[name]
        if self._depth >= MAX_RECURSION:
            raise MFScriptRuntimeError(
                'function recursion too deep (limit %d)' % MAX_RECURSION,
                line)
        if len(args) != len(params):
            raise MFScriptRuntimeError(
                'fn %s takes %d argument(s), got %d'
                % (name, len(params), len(args)), line)
        env = dict(self.globals)
        env.update(zip(params, args))
        self._depth += 1
        try:
            for statement in body:
                self.exec_stmt(statement, env)
        except _ReturnSignal as signal:
            return signal.value
        finally:
            self._depth -= 1
        return None

    def interpolate(self, text, env, line=None):
        """Evaluate ``{expr}`` slots inside string literals."""
        if '{' not in text:
            return text

        def replace(match):
            expr_text = match.group(1)
            tokens = tokenize(expr_text)
            parser = _Parser(tokens)
            node = parser.parse_expression()
            value = self.eval_expr(node, env, line)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            return str(value)

        return re.sub(r'\{([^{}]+)\}', replace, text)

    # ------------------------------------------------------------------
    # statement execution
    # ------------------------------------------------------------------
    def exec_stmt(self, statement, env):
        stype = statement['type']
        line = statement.get('line')
        if stype == 'scene':
            name = self.interpolate(statement['name'], env, line)
            self.builder = new_scene(name=name)
            self.last_object = None
        elif stype == 'let':
            env[statement['name']] = self.eval_expr(statement['expr'],
                                                    env, line)
        elif stype == 'verb':
            self.exec_verb(statement, env)
        elif stype == 'repeat':
            count = int(_as_float(
                self.eval_expr(statement['count'], env, line), 'repeat'))
            if count < 0:
                raise MFScriptRuntimeError('repeat count must be >= 0',
                                           line)
            if count > MAX_ITERATIONS:
                raise MFScriptRuntimeError(
                    'repeat count %d exceeds the %d-iteration limit'
                    % (count, MAX_ITERATIONS), line)
            for index in range(count):
                scope = dict(env)
                if statement['var']:
                    scope[statement['var']] = index
                for inner in statement['body']:
                    self.exec_stmt(inner, scope)
        elif stype == 'for':
            start = int(self.eval_expr(statement['start'], env, line))
            stop = int(self.eval_expr(statement['stop'], env, line))
            step_node = statement['step']
            step = int(self.eval_expr(step_node, env, line)) \
                if step_node is not None else 1
            iterations = list(range(start, stop, step))
            if len(iterations) > MAX_ITERATIONS:
                raise MFScriptRuntimeError(
                    'for-loop exceeds the %d-iteration limit'
                    % MAX_ITERATIONS, line)
            for index in iterations:
                scope = dict(env)
                scope[statement['var']] = index
                for inner in statement['body']:
                    self.exec_stmt(inner, scope)
        elif stype == 'if':
            if self.truthy(statement['cond'], env, line):
                for inner in statement['body']:
                    self.exec_stmt(inner, env)
            elif statement.get('orelse'):
                for inner in statement['orelse']:
                    self.exec_stmt(inner, env)
        elif stype == 'fn':
            self.functions[statement['name']] = (statement['params'],
                                                 statement['body'])
        elif stype == 'call':
            self._call_script_fn_with_kwargs(statement, env)
        elif stype == 'return':
            value = None
            if statement.get('expr') is not None:
                value = self.eval_expr(statement['expr'], env, line)
            raise _ReturnSignal(value)
        elif stype == 'print':
            value = self.eval_expr(statement['expr'], env, line)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            self.log.append(str(value))
        else:
            raise MFScriptRuntimeError('unknown statement %r' % stype,
                                       line)

    def _call_script_fn_with_kwargs(self, statement, env):
        name = statement['name']
        line = statement['line']
        if name not in self.functions:
            raise MFScriptRuntimeError('undefined fn %r' % name, line)
        params, _body = self.functions[name]
        args = [self.eval_expr(a, env, line) for a in statement['args']]
        if len(args) > len(params):
            raise MFScriptRuntimeError(
                'fn %s takes %d argument(s), got %d'
                % (name, len(params), len(args)), line)
        bound = dict(zip(params, args))
        for key, node in statement['kwargs'].items():
            if key not in params:
                raise MFScriptRuntimeError(
                    'fn %s has no parameter %r' % (name, key), line)
            bound[key] = self.eval_expr(node, env, line)
        missing = [p for p in params if p not in bound]
        if missing:
            raise MFScriptRuntimeError(
                'fn %s is missing argument(s): %s'
                % (name, ', '.join(missing)), line)
        self._call_script_fn(name, [bound[p] for p in params], line)

    # ------------------------------------------------------------------
    # verbs
    # ------------------------------------------------------------------
    def exec_verb(self, statement, env):
        verb = statement['verb']
        line = statement.get('line')
        params = statement['params']

        def value(key, default=None):
            if key in params:
                return self.eval_expr(params[key], env, line)
            return default

        def require(key, cast=None):
            if key not in params:
                raise MFScriptRuntimeError(
                    "verb '%s' needs a %s= parameter" % (verb, key), line)
            result = self.eval_expr(params[key], env, line)
            if cast:
                result = cast(result, key)
            return result

        handler = getattr(self, '_verb_' + verb, None)
        if handler is None:
            raise MFScriptRuntimeError('unknown verb %r' % verb, line)

        as_name = statement['as']
        on_name = statement['on']
        positional = statement['pos']
        if positional is not None:
            positional = self.interpolate(positional, env, line)
        if as_name is not None:
            as_name = self.interpolate(as_name, env, line)
        if on_name is not None:
            on_name = self.interpolate(on_name, env, line)
        handler(as_name, on_name, positional, params, value, require, env,
                line)

    # -- object creation -------------------------------------------------
    def _check_capacity(self, line):
        self._object_count += 1
        if self._object_count > MAX_OBJECTS:
            raise MFScriptRuntimeError(
                'scene exceeds the %d-object limit' % MAX_OBJECTS, line)

    def _add(self, mesh, as_name, params, value, color, line):
        """Common object registration for every creation verb."""
        self._check_capacity(line)
        name = as_name or 'Object'
        location = value('at')
        rotation = value('rot')
        scale = value('scale')
        obj = self.builder.add_mesh(
            mesh, name=name,
            location=_as_vec3(location, 'at') if location else (0, 0, 0),
            rotation_deg=rotation if rotation is not None else (0, 0, 0),
            scale=_as_vec3(scale, 'scale') if scale else (1, 1, 1),
            color=color if color else '#a3a3a3')
        self._apply_material(obj, value, line)
        self.last_object = obj.name
        return obj

    def _apply_material(self, obj, value, line):
        material_name = value('material')
        metalness = value('metalness')
        roughness = value('roughness')
        if metalness is not None or roughness is not None:
            material = Material(name=obj.name + '_mat',
                                base_color=obj.color,
                                metalness=metalness if metalness is not None
                                else 0.0,
                                roughness=roughness if roughness is not None
                                else 0.5)
            self.builder.add_material(material)
            obj.set_material(material)
        if material_name is not None:
            material = self.builder.scene.materials.get(str(material_name))
            if material is None:
                raise MFScriptRuntimeError(
                    'unknown material %r (create it with: material as %r)'
                    % (material_name, material_name), line)
            obj.set_material(material)

    def _verb_box(self, as_name, on_name, pos, params, value, require, env,
                  line):
        size = value('size', 2.0)
        if isinstance(size, (list, tuple)):
            size = _as_vec3(size, 'size')
            mesh = _cube_box(size)
        else:
            from ..core.primitives import cube
            mesh = cube(size=float(size))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_sphere(self, as_name, on_name, pos, params, value, require,
                     env, line):
        from ..core.primitives import sphere
        mesh = sphere(radius=float(value('r', 1.0)),
                      segments=int(value('seg', 16)),
                      rings=int(value('rings', 8)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_icosphere(self, as_name, on_name, pos, params, value,
                        require, env, line):
        from ..core.primitives import icosphere
        mesh = icosphere(radius=float(value('r', 1.0)),
                         subdiv=int(value('subdiv', 1)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_cylinder(self, as_name, on_name, pos, params, value, require,
                       env, line):
        from ..core.primitives import cylinder
        mesh = cylinder(radius=float(value('r', 1.0)),
                        height=float(value('h', 2.0)),
                        segments=int(value('seg', 16)),
                        rings=int(value('rings', 1)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_cone(self, as_name, on_name, pos, params, value, require, env,
                   line):
        from ..core.primitives import cone
        mesh = cone(radius=float(value('r', 0.5)),
                    height=float(value('h', 1.0)),
                    segments=int(value('seg', 24)),
                    rings=int(value('rings', 1)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_torus(self, as_name, on_name, pos, params, value, require,
                    env, line):
        from ..core.primitives import torus
        mesh = torus(R=float(value('R', 1.0)), r=float(value('r', 0.3)),
                     seg1=int(value('seg1', 24)),
                     seg2=int(value('seg2', 12)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_plane(self, as_name, on_name, pos, params, value, require,
                    env, line):
        from ..core.primitives import plane
        mesh = plane(size=float(value('size', 2.0)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_grid(self, as_name, on_name, pos, params, value, require, env,
                   line):
        from ..core.primitives import grid
        mesh = grid(size=float(value('size', 2.0)),
                    subdiv=int(value('subdiv', 8)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_circle(self, as_name, on_name, pos, params, value, require,
                     env, line):
        from ..core.primitives import circle
        mesh = circle(radius=float(value('r', 1.0)),
                      segments=int(value('seg', 24)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_lathe(self, as_name, on_name, pos, params, value, require,
                    env, line):
        from ..core.curves import lathe
        profile = require('profile')
        if not isinstance(profile, (list, tuple)) or len(profile) < 2:
            raise MFScriptRuntimeError(
                'lathe needs a profile=[(u, v), ...] with >= 2 points',
                line)
        profile2d = [_as_vec2(point, 'profile point') for point in profile]
        mesh = lathe(profile2d, seg=int(value('seg', 24)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_sweep(self, as_name, on_name, pos, params, value, require,
                    env, line):
        from ..core.curves import sweep
        profile = require('profile')
        path = require('path')
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            raise MFScriptRuntimeError(
                'sweep needs a path=[(x, y, z), ...] with >= 2 points',
                line)
        profile2d = [_as_vec2(point, 'profile point') for point in profile]
        path3d = [_as_vec3(point, 'path point') for point in path]
        mesh = sweep(profile2d, path3d, seg=int(value('seg', 24)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_tube(self, as_name, on_name, pos, params, value, require,
                   env, line):
        """Tapered circular tube along a 3D path: tentacles, tails,
        branches, limbs, necks and horns from a path plus two radii."""
        from ..core.curves import tube
        path = require('path')
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            raise MFScriptRuntimeError(
                'tube needs a path=[(x, y, z), ...] with >= 2 points', line)
        path3d = [_as_vec3(point, 'path point') for point in path]
        r_end = value('r_end')
        mesh = tube(path3d,
                    r=float(value('r', 0.2)),
                    r_end=float(r_end) if r_end is not None else None,
                    seg=int(value('seg', 24)),
                    sides=int(value('sides', 12)),
                    caps=bool(value('caps', True)))
        self._add(mesh, as_name, params, value, value('color'), line)

    def _verb_loft(self, as_name, on_name, pos, params, value, require,
                   env, line):
        """Loft a surface through 3D profile rings (equal point counts)."""
        from ..core.curves import loft
        profiles = require('profiles')
        if not isinstance(profiles, (list, tuple)) or len(profiles) < 2:
            raise MFScriptRuntimeError(
                'loft needs profiles=[[(x, y, z), ...], ...] with >= 2 '
                'rings', line)
        rings = []
        for ring in profiles:
            if not isinstance(ring, (list, tuple)) or len(ring) < 2:
                raise MFScriptRuntimeError(
                    'each loft profile needs >= 2 points', line)
            rings.append([_as_vec3(pt, 'loft point') for pt in ring])
        mesh = loft(rings, close=bool(value('close', False)))
        self._add(mesh, as_name, params, value, value('color'), line)

    # -- merge -------------------------------------------------------------
    def _verb_merge(self, as_name, on_name, pos, params, value, require,
                    env, line):
        sources = require('from')
        if not isinstance(sources, (list, tuple)) or not sources:
            raise MFScriptRuntimeError(
                "merge needs from=[\"Name\", ...]", line)
        meshes = []
        for source in sources:
            obj = self.builder.objects.get(str(source))
            if obj is None:
                raise MFScriptRuntimeError(
                    'merge: unknown object %r' % (source,), line)
            meshes.append(obj.evaluated())
        self._check_capacity(line)
        merged = merge_meshes(meshes)
        obj = self.builder.add_mesh(merged, name=as_name or 'Merged',
                                    color=value('color') or '#a3a3a3')
        self._apply_material(obj, value, line)
        self.last_object = obj.name
        for source in sources:
            self.builder.scene.remove(str(source))

    # -- transforms ----------------------------------------------------------
    def _target(self, on_name, params, value, line):
        name = on_name or value('target') or self.last_object
        if name is None:
            raise MFScriptRuntimeError(
                'no target object: add "on \"Name\"" or create an object '
                'first', line)
        obj = self.builder.objects.get(str(name))
        if obj is None:
            raise MFScriptRuntimeError(
                'unknown object %r' % (name,), line)
        return obj

    def _verb_move(self, as_name, on_name, pos, params, value, require, env,
                   line):
        obj = self._target(on_name, params, value, line)
        to = value('to')
        by = value('by')
        if to is None and by is None:
            to = value('at')
        if to is not None:
            obj.move(*_as_vec3(to, 'to'))
        elif by is not None:
            dx, dy, dz = _as_vec3(by, 'by')
            obj.move(obj.location[0] + dx, obj.location[1] + dy,
                     obj.location[2] + dz)
        else:
            raise MFScriptRuntimeError(
                "move needs to=(x, y, z) or by=(dx, dy, dz)", line)

    def _verb_rotate(self, as_name, on_name, pos, params, value, require,
                     env, line):
        obj = self._target(on_name, params, value, line)
        obj.rotate(float(value('deg', 90.0)), axis=str(value('axis', 'z')))

    def _verb_resize(self, as_name, on_name, pos, params, value, require,
                     env, line):
        obj = self._target(on_name, params, value, line)
        scale = value('scale')
        uniform = value('uniform')
        if scale is not None:
            obj.resize(*_as_vec3(scale, 'scale'))
        elif uniform is not None:
            obj.resize(float(uniform))
        else:
            raise MFScriptRuntimeError(
                "resize needs scale=(sx, sy, sz) or uniform=s", line)

    def _verb_paint(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        color = value('color') or pos
        if color is not None:
            obj.paint(str(color))
        self._apply_material(obj, value, line)

    def _verb_material(self, as_name, on_name, pos, params, value, require,
                       env, line):
        name = as_name or pos or 'Material'
        material = Material(
            name=str(name),
            base_color=value('color') or (1.0, 1.0, 1.0),
            metalness=float(value('metalness', 0.0)),
            roughness=float(value('roughness', 0.5)),
            emission=value('emission') or (0.0, 0.0, 0.0))
        self.builder.add_material(material)

    # -- mesh operations -----------------------------------------------------
    def _verb_subdiv(self, as_name, on_name, pos, params, value, require,
                     env, line):
        obj = self._target(on_name, params, value, line)
        obj.subdivide(int(value('level', 1)))

    def _verb_smooth(self, as_name, on_name, pos, params, value, require,
                     env, line):
        obj = self._target(on_name, params, value, line)
        obj.smooth(factor=float(value('factor', 0.5)),
                   iterations=int(value('iterations', 1)))

    def _verb_solidify(self, as_name, on_name, pos, params, value, require,
                       env, line):
        obj = self._target(on_name, params, value, line)
        obj.solidify(thickness=float(value('thickness', 0.1)))

    def _verb_mirror(self, as_name, on_name, pos, params, value, require,
                     env, line):
        obj = self._target(on_name, params, value, line)
        obj.mirror(axis=str(value('axis', 'x')))

    def _verb_array(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        obj.array(count=int(value('count', 3)),
                  offset=_as_vec3(value('offset', (1.0, 0.0, 0.0)),
                                  'offset'))

    def _verb_displace(self, as_name, on_name, pos, params, value, require,
                       env, line):
        obj = self._target(on_name, params, value, line)
        obj.displace(strength=float(value('strength', 0.1)),
                     scale=float(value('scale', 1.0)))

    # -- deformers (organic shapes) -----------------------------------------
    def _verb_bend(self, as_name, on_name, pos, params, value, require, env,
                   line):
        obj = self._target(on_name, params, value, line)
        obj.bend(axis=str(value('axis', 'y')),
                 angle=float(value('angle', 90.0)),
                 toward=str(value('toward', 'x')),
                 origin=value('origin'), length=value('length'))

    def _verb_twist(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        obj.twist(axis=str(value('axis', 'y')),
                  angle=float(value('angle', 180.0)),
                  origin=value('origin'), length=value('length'))

    def _verb_taper(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        obj.taper(axis=str(value('axis', 'y')),
                  start=float(value('start', 1.0)),
                  end=float(value('end', 0.0)),
                  power=float(value('power', 1.0)),
                  origin=value('origin'), length=value('length'))

    def _verb_stretch(self, as_name, on_name, pos, params, value, require,
                      env, line):
        obj = self._target(on_name, params, value, line)
        obj.stretch(axis=str(value('axis', 'y')),
                    factor=float(value('factor', 2.0)),
                    keep_volume=bool(value('keep_volume', True)))

    def _verb_bulge(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        obj.bulge(axis=str(value('axis', 'y')),
                  factor=float(value('factor', 1.4)),
                  at=float(value('at', 0.5)),
                  radius=float(value('radius', 0.35)),
                  origin=value('origin'), length=value('length'))

    def _verb_wave(self, as_name, on_name, pos, params, value, require,
                   env, line):
        obj = self._target(on_name, params, value, line)
        obj.wave(axis=str(value('axis', 'y')),
                 amp=float(value('amp', 0.15)),
                 freq=float(value('freq', 3.0)),
                 phase=float(value('phase', 0.0)),
                 toward=str(value('toward', 'x')),
                 origin=value('origin'), length=value('length'))

    def _verb_spherify(self, as_name, on_name, pos, params, value, require,
                       env, line):
        obj = self._target(on_name, params, value, line)
        obj.spherify(factor=float(value('factor', 0.6)))

    def _verb_shear(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        obj.shear(axis=str(value('axis', 'y')),
                  factor=float(value('factor', 0.5)))

    def _face_list(self, value, line):
        faces = value('faces')
        if faces is None:
            return None
        if not isinstance(faces, (list, tuple)):
            faces = [faces]
        return [int(index) for index in faces]

    def _verb_extrude(self, as_name, on_name, pos, params, value, require,
                      env, line):
        obj = self._target(on_name, params, value, line)
        faces = self._face_list(value, line)
        if faces is None:
            raise MFScriptRuntimeError(
                'extrude needs faces=[0, 1, ...]', line)
        offset = float(value('offset', 0.5))
        obj.mesh.extrude_region(faces, offset=offset)

    def _verb_inset(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        faces = self._face_list(value, line)
        if faces is None:
            raise MFScriptRuntimeError(
                'inset needs faces=[0, 1, ...]', line)
        obj.mesh.inset_faces(faces, thickness=float(value('thickness',
                                                          0.2)))

    def _verb_bevel(self, as_name, on_name, pos, params, value, require,
                    env, line):
        obj = self._target(on_name, params, value, line)
        faces = self._face_list(value, line)
        if faces is None:
            raise MFScriptRuntimeError(
                'bevel needs faces=[0, 1, ...]', line)
        obj.mesh.bevel_faces(faces, width=float(value('width', 0.1)),
                             depth=float(value('depth', 0.05)))

    # -- scene furniture -------------------------------------------------------
    def _verb_light(self, as_name, on_name, pos, params, value, require,
                    env, line):
        kind = str(value('kind', pos or 'sun')).lower()
        at = value('at')
        frm = value('from')
        direction = _as_vec3(frm, 'from') if frm else None
        position = _as_vec3(at, 'at') if at else None
        if direction is None and position is None and kind != 'point':
            direction = (4.0, 6.0, -3.0)
        from ..core.scene import Light
        light = Light(kind=kind,
                      location=position if kind == 'point'
                      else (direction or (4.0, 6.0, -3.0)),
                      color=value('color') or '#ffffff',
                      intensity=float(value('intensity', 1.0)),
                      position=position, direction=direction)
        self.builder.scene.add_light(light)

    def _verb_camera(self, as_name, on_name, pos, params, value, require,
                     env, line):
        at = value('at') or (8.0, 6.0, -10.0)
        look = value('look')
        self.builder.set_camera(
            location=_as_vec3(at, 'at'),
            look_at=_as_vec3(look, 'look') if look else None,
            fov=float(value('fov', 55.0)))

    # -- terrain + scatter (delegates to the capability modules) ---------------
    def _verb_terrain(self, as_name, on_name, pos, params, value, require,
                      env, line):
        from ..terrain import build_terrain
        self._check_capacity(line)
        obj, water = build_terrain(
            self.builder,
            name=as_name or 'Terrain',
            size=float(value('size', 14.0)),
            subdiv=int(value('subdiv', 40)),
            amplitude=float(value('amplitude', 1.2)),
            seed=int(value('seed', 1337)),
            octaves=int(value('octaves', 5)),
            ridged=float(value('ridged', 0.15)),
            water=value('water'),
            color=value('color') or '#5a8f4f',
            water_color=value('water_color') or '#2e6f9e')
        self.last_object = obj.name
        if water is not None:
            self.last_object = water.name

    def _verb_scatter(self, as_name, on_name, pos, params, value, require,
                      env, line):
        from ..scatter import (PROTOTYPES, on_surface, ring_positions,
                               grid_positions, random_positions, scatter)
        kind = str(value('kind', 'rock')).lower()
        if kind not in PROTOTYPES:
            raise MFScriptRuntimeError(
                'unknown scatter kind %r (choose from %s)'
                % (kind, ', '.join(sorted(PROTOTYPES))), line)
        count = int(value('count', 12))
        if count < 1 or count > MAX_ITERATIONS:
            raise MFScriptRuntimeError(
                'scatter count must be between 1 and %d' % MAX_ITERATIONS,
                line)
        seed = int(value('seed', 1337))
        layout = str(value('layout', 'random')).lower()
        if on_name:
            obj = self.builder.objects.get(str(on_name))
            if obj is None:
                raise MFScriptRuntimeError(
                    'scatter: unknown object %r' % (on_name,), line)
            samples = on_surface(obj.evaluated(), count, seed=seed)
            positions = [sample[0] for sample in samples]
        elif layout == 'ring':
            positions = ring_positions(float(value('radius', 4.0)), count,
                                       center=_as_vec3(value('center',
                                                             (0, 0, 0)),
                                                       'center'))
        elif layout == 'grid':
            positions = grid_positions(
                int(value('cols', 4)), int(value('rows', 4)),
                spacing=_as_vec3(value('spacing', (1.5, 0, 1.5)),
                                 'spacing')[:3])
        else:
            positions = random_positions(
                _as_vec3(value('extent', (10.0, 0, 10.0)), 'extent'),
                count, seed=seed,
                min_dist=float(value('min_dist', 0.6)))
        self._check_capacity(line)
        obj = scatter(self.builder, as_name or ('Scattered_' + kind), kind,
                      positions, seed=seed,
                      scale_min=float(value('scale_min', 0.7)),
                      scale_max=float(value('scale_max', 1.4)),
                      rotate=bool(value('rotate', True)),
                      merge=bool(value('merge', True)),
                      color=value('color'))
        self.last_object = obj.name if obj is not None else None

    # -- output ------------------------------------------------------------------
    def _resolve_path(self, path, line):
        path = str(path)
        if not path:
            raise MFScriptRuntimeError('path must not be empty', line)
        if self.out_dir and not os.path.isabs(path):
            path = os.path.join(self.out_dir, path)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return path

    def _verb_render(self, as_name, on_name, pos, params, value, require,
                     env, line):
        path = self._resolve_path(pos or value('path', 'render.png'), line)
        self.builder.render(path,
                            width=int(value('width', 1280)),
                            height=int(value('height', 720)),
                            mode=str(value('mode', 'shaded')))
        self.renders.append(path)

    def _verb_export(self, as_name, on_name, pos, params, value, require,
                     env, line):
        path = self._resolve_path(pos or value('path'), line)
        try:
            self.builder.export(path)
        except ValueError as error:
            raise MFScriptRuntimeError(str(error), line)
        self.exports.append(path)


def _cube_box(size):
    """Cube with explicit per-axis size (avoids scalar-only primitive)."""
    from ..core.primitives import cube
    mesh = cube(size=1.0)
    mesh.scale(size[0], size[1], size[2])
    return mesh


def run_script(source, out_dir=None, scene_name=None, rand_seed=1337):
    """Run MFScript *source*; returns the run manifest dict.

    *out_dir* is the base directory for every relative render/export path.
    """
    interpreter = Interpreter(out_dir=out_dir, rand_seed=rand_seed)
    manifest = interpreter.run(source, scene_name=scene_name)
    return manifest


def run_file(path, out_dir=None, rand_seed=1337):
    """Run a ``.mf`` file from disk; returns the run manifest dict."""
    if isinstance(path, bytes):
        path = path.decode('utf-8')
    with open(path, 'r', encoding='utf-8') as handle:
        source = handle.read()
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(path)),
                               'out')
    scene_name = os.path.splitext(os.path.basename(path))[0]
    return run_script(source, out_dir=out_dir, scene_name=scene_name,
                      rand_seed=rand_seed)
