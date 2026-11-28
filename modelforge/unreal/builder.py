"""Unreal Engine export for ModelForge scenes.

Produces:

* ``.obj`` (+ ``.mtl``) files, one per scene object, via
  :func:`modelforge.export.obj.export_obj`;
* a complete Unreal **Editor Python** script (``mf_import.py``) that imports
  the OBJs via ``unreal.AssetImportTask``, spawns actors, builds one material
  per object with ``unreal.MaterialEditingLibrary`` and creates the UMG
  widget blueprint;
* a ``README_UNREAL.txt`` with the exact run steps.

Coordinate system note: ModelForge is **right-handed Y-up** while Unreal is
**left-handed Z-up**.  The generated script therefore maps
``(x, y, z)_mf -> (x, -y, z)_ue`` and turns the ModelForge heading (rotation
about +Y, degrees) into Unreal yaw with the sign flipped.
"""

import math
import os

from modelforge.export.obj import export_obj

from .ui import UMGSpec

_README_TEXT = """ModelForge -> Unreal Engine import steps
=========================================

1. Enable the "Python Editor Script Plugin" (Edit > Plugins), then restart
   the Unreal Editor.

2. Copy the exported folder contents (the .obj mesh files with their .mtl
   sidecars and mf_import.py) into your Unreal project folder, or anywhere
   on disk the editor can read.

3. In Unreal Editor open:  Window > Output Log, switch the command console
   to Cmd, and run (replace the path with the absolute path of mf_import.py):

       py.exec open(r"C:/path/to/mf_import.py").read()

   Alternatively use:  Tools > Execute Python Script  and pick mf_import.py.

4. The script imports the OBJs into /Game/ModelForge, spawns one actor per
   object with the correct transform, creates one material per object
   (BaseColor vector parameter) and creates /Game/ModelForge/WB_HUD.

5. Open WB_HUD in the UMG Designer and recreate the widget tree listed in
   the comment block at the bottom of mf_import.py (stock Unreal cannot
   author UMG widget graphs from plain Python).

Coordinate note: ModelForge is right-handed Y-up; Unreal is left-handed
Z-up.  The generated script maps (x, y, z)_mf -> (x, -y, z)_ue and flips the
sign of the yaw.
"""

_HEX_DIGITS = set('0123456789abcdefABCDEF')


def _parse_hex_color(color):
    s = str(color).strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    if len(s) != 6 or any(c not in _HEX_DIGITS for c in s):
        return None
    n = int(s, 16)
    return ((n >> 16) & 255, (n >> 8) & 255, n & 255)


def _iter_objects(scene):
    objs = getattr(scene, 'objects', None)
    if objs is None:
        try:
            objs = list(scene)
        except TypeError:
            objs = []
    if isinstance(objs, dict):
        return list(objs.values())
    return list(objs)


def _object_name(obj, index):
    name = getattr(obj, 'name', None)
    if not name:
        name = 'Object%d' % (index + 1)
    return str(name)


def _file_safe(name):
    out = []
    for ch in str(name):
        if ch.isalnum() or ch in ('-', '_', '.'):
            out.append(ch)
        else:
            out.append('_')
    return ''.join(out) or 'object'


def _object_mesh(obj):
    """World-space mesh of a scene object (evaluated() or transformed())."""
    evaluated = getattr(obj, 'evaluated', None)
    if callable(evaluated):
        return evaluated()
    mesh = getattr(obj, 'mesh', None)
    if mesh is None:
        return obj
    transformed = getattr(mesh, 'transformed', None)
    if callable(transformed):
        return transformed(
            location=getattr(obj, 'location', (0.0, 0.0, 0.0)),
            rotation=getattr(obj, 'rotation', (0.0, 0.0, 0.0)),
            scale=getattr(obj, 'scale', (1.0, 1.0, 1.0)))
    return mesh


def _object_transform(obj):
    """Return ``(position, rotation_euler_degrees, scale)`` for an object.

    The core scene stores ``rotation`` as Euler XYZ in radians; converted
    to degrees here for Unreal's yaw/pitch/roll Rotator.
    """
    pos = getattr(obj, 'position', None)
    if pos is None:
        pos = getattr(obj, 'location', None)
    if pos is None:
        pos = (0.0, 0.0, 0.0)
    rot = getattr(obj, 'rotation_degrees', None)
    rot_is_degrees = rot is not None
    if rot is None:
        rot = getattr(obj, 'rotation', None)
    if rot is None:
        rot = (0.0, 0.0, 0.0)
        rot_is_degrees = True
    scl = getattr(obj, 'scale', None)
    if scl is None:
        scl = (1.0, 1.0, 1.0)
    pos = tuple(float(v) for v in pos)
    rot = tuple(float(v) for v in rot)
    scl = tuple(float(v) for v in scl)
    if not rot_is_degrees:
        rot = tuple(math.degrees(v) for v in rot)
    return pos, rot, scl


def _object_color01(obj):
    raw = getattr(obj, 'color', None)
    if raw is None:
        raw = getattr(obj, 'base_color', None)
    if raw is None:
        return (0.8, 0.8, 0.8)
    if isinstance(raw, str):
        rgb = _parse_hex_color(raw)
        if rgb is None:
            return (0.8, 0.8, 0.8)
        return tuple(c / 255.0 for c in rgb)
    vals = [float(c) for c in raw]
    if any(v > 1.0 for v in vals[:3]):
        vals = [v / 255.0 for v in vals]
    while len(vals) < 3:
        vals.append(0.8)
    return tuple(vals[:3])


def _py_str(text):
    """Escape a Python string literal for the generated script."""
    return repr(str(text))


def _py_seq(seq):
    """Render a numeric tuple/list as a Python literal tuple."""
    return '( %s, )' % ', '.join(repr(float(v)) for v in seq)


def _py_path(path):
    """Render a filesystem path as a Python string literal."""
    s = str(path)
    if '"' in s:
        return repr(s)
    return 'r"%s"' % s


def _umg_tree_lines(umg_spec):
    """Human-readable UMG widget tree lines for the embedded comment block."""
    if umg_spec is None:
        umg_spec = UMGSpec()
        (umg_spec.canvas_panel('HUD')
                 .text_block('Title', 'MODELFORGE')
                 .button('StartBtn', 'Start', position=(10, 60),
                         size=(160, 40))
                 .image('Logo', position=(340, 10), size=(80, 80),
                        color='#ffffff'))
    lines = ['Create this widget tree in the UMG Designer of WB_HUD:']
    names = {}
    for idx, el in enumerate(umg_spec.elements):
        names[idx] = el.get('name', el.get('kind', 'widget'))
    for idx, el in enumerate(umg_spec.elements):
        params = el.get('params', {}) or {}
        parent_idx = el.get('parent_index', -1)
        depth = 0 if parent_idx == -1 else 1
        parts = []
        for key, value in params.items():
            parts.append('%s=%s' % (key, value))
        parent_txt = ''
        if parent_idx != -1 and parent_idx in names:
            parent_txt = '  (parent: %s)' % names[parent_idx]
        lines.append('%s%s %s%s  %s'
                     % ('  ' * depth, el.get('kind', 'widget'),
                        _py_str(el.get('name', '')), parent_txt,
                        '  '.join(parts)))
    return lines


class UnrealExporter(object):
    """Export a ModelForge :class:`modelforge.core.scene.Scene` for Unreal
    Engine (Python editor automation)."""

    def __init__(self, scene):
        self.scene = scene

    # ------------------------------------------------------------------
    # OBJ export
    # ------------------------------------------------------------------
    def save_obj(self, dirpath):
        """Write one ``.obj`` (plus ``.mtl``) per scene object into
        ``dirpath``.  Returns the list of written ``.obj`` paths."""
        os.makedirs(dirpath, exist_ok=True)
        paths = []
        used_names = set()
        for i, obj in enumerate(_iter_objects(self.scene)):
            mesh = _object_mesh(obj)
            base = _file_safe(_object_name(obj, i))
            name = base
            suffix = 2
            while name in used_names:
                name = '%s_%d' % (base, suffix)
                suffix += 1
            used_names.add(name)
            path = os.path.join(dirpath, name + '.obj')
            export_obj(mesh, path, mtl=True)
            paths.append(path)
        return paths

    # ------------------------------------------------------------------
    # Unreal editor python import script
    # ------------------------------------------------------------------
    def _collect_entries(self):
        """Gather per-object import parameters."""
        entries = []
        for i, obj in enumerate(_iter_objects(self.scene)):
            pos, rot_deg, scl = _object_transform(obj)
            entries.append({
                'name': _file_safe(_object_name(obj, i)),
                'position': pos,
                # MF heading (about +Y) -> UE yaw (about +Z); the y mirror
                # flips the rotation sense, hence the negated sign.
                'yaw_deg': -rot_deg[1],
                'scale': scl,
                'color': _object_color01(obj),
            })
        return entries

    def save_import_script(self, path='mf_import.py', umg_spec=None):
        """Generate a complete Unreal Editor Python import script.
        Returns ``path``."""
        entries = self._collect_entries()
        if os.path.isabs(path):
            script_dir = os.path.dirname(path)
        else:
            script_dir = os.path.dirname(os.path.abspath(path))
        obj_dir = script_dir if script_dir else os.path.abspath('.')
        lines = []
        a = lines.append
        a('# -*- coding: utf-8 -*-')
        a('"""Auto-generated Unreal import script (ModelForge).')
        a('')
        a('How to run inside the Unreal Editor:')
        a("  1. Enable the 'Python Editor Script Plugin' (Edit > Plugins), restart.")
        a('  2. Open Window > Output Log, switch the console to Cmd, then run:')
        a("       py.exec open(r'<path to this file>').read()")
        a('     or use Tools > Execute Python Script and select this file.')
        a('  3. OBJs are imported into /Game/ModelForge, actors are spawned into')
        a('     the current level and one BaseColor material is created per object.')
        a('')
        a('Coordinate mapping: ModelForge is right-handed Y-up, Unreal is')
        a('left-handed Z-up: (x, y, z)_mf -> (x, -y, z)_ue, yaw = -rot_y_deg.')
        a('"""')
        a('')
        a('import os')
        a('')
        a('import unreal')
        a('')
        a('OBJ_DIR = %s  # folder that contains the exported .obj files' % _py_path(obj_dir))
        a('DEST_PATH = "/Game/ModelForge"')
        a('')
        a('')
        a('def _spawn_from_object(mesh, location):')
        a('    """Spawn an actor; EditorLevelLibrary with UE5 subsystem fallback."""')
        a('    try:')
        a('        return unreal.EditorLevelLibrary.spawn_actor_from_object(mesh, location)')
        a('    except AttributeError:')
        a('        subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)')
        a('        return subsystem.spawn_actor_from_object(mesh, location)')
        a('')
        a('')
        a('def _assign_material(mesh, actor, mat, name):')
        a('    # StaticMesh material slot assignment API varies by version:')
        a('    # try the actor component first, then the asset, then warn.')
        a('    try:')
        a('        comp = actor.get_component_by_class(unreal.StaticMeshComponent)')
        a('        if comp is not None:')
        a('            comp.set_material(0, mat)')
        a('            return')
        a('    except Exception:')
        a('        pass')
        a('    try:')
        a('        mesh.set_material(0, mat)')
        a('    except Exception:')
        a("        unreal.log_warning('Could not assign material slot for %s; "
        "set M_%s manually in the Static Mesh Editor.' % (name, name))")
        a('')
        a('')
        a('def import_and_spawn(name, position, yaw_deg, scale, color):')
        a('    """Import OBJ_DIR/name.obj to /Game/ModelForge and spawn it."""')
        a('    obj_path = os.path.join(OBJ_DIR, name + ".obj")')
        a('    task = unreal.AssetImportTask()')
        a('    task.filename = obj_path')
        a('    task.destination_path = DEST_PATH')
        a('    task.automated = True')
        a('    task.replace_existing = True')
        a('    task.save = True')
        a('    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])')
        a('    mesh = unreal.EditorAssetLibrary.load_asset(DEST_PATH + "/" + name)')
        a('    # ModelForge (x, y, z) -> Unreal (x, -y, z)')
        a('    location = unreal.Vector(position[0], -position[1], position[2])')
        a('    actor = _spawn_from_object(mesh, location)')
        a('    actor.set_actor_rotation(unreal.Rotator(roll=0.0, pitch=0.0, yaw=yaw_deg))')
        a('    actor.set_actor_scale3d(unreal.Vector(scale[0], scale[1], scale[2]))')
        a('    mat_path = DEST_PATH + "/M_" + name')
        a('    mat = unreal.MaterialEditingLibrary.create_material(mat_path, unreal.Material)')
        a('    node = unreal.MaterialEditingLibrary.create_material(')
        a('        mat, unreal.MaterialExpressionVectorParameter)')
        a('    unreal.MaterialEditingLibrary.set_parameter_name(node, "BaseColor")')
        a('    node.default = unreal.LinearColor(color[0], color[1], color[2], 1.0)')
        a('    unreal.MaterialEditingLibrary.connect_material_property(')
        a('        mat, node, unreal.MaterialProperty.MP_BASE_COLOR)')
        a('    unreal.EditorAssetLibrary.save_asset(mat_path)')
        a('    _assign_material(mesh, actor, mat, name)')
        a("    unreal.log('ModelForge: imported and spawned %s' % name)")
        a('')
        a('')
        a('def main():')
        a('    # --- import meshes, spawn actors, create materials ---')
        for entry in entries:
            a('    import_and_spawn(')
            a('        %s,' % _py_str(entry['name']))
            a('        %s,' % _py_seq(entry['position']))
            a('        %r,' % float(entry['yaw_deg']))
            a('        %s,' % _py_seq(entry['scale']))
            a('        %s,' % _py_seq(entry['color']))
            a('    )')
        a('')
        a('    # -------------------------------------------------------------')
        a('    # UMG (Widget Blueprint)')
        a('    # -------------------------------------------------------------')
        a('    try:')
        a('        widget_bp = unreal.EditorAssetLibrary.create_asset(')
        a('            DEST_PATH + "/WB_HUD", None, unreal.WidgetBlueprint)')
        a('    except Exception:')
        a('        widget_bp = None')
        a('    if widget_bp is not None:')
        a('        unreal.EditorAssetLibrary.save_asset(DEST_PATH + "/WB_HUD")')
        a('    # NOTE: UMG widget trees cannot be fully authored from plain Python')
        a('    # in stock Unreal (that requires Blueprint graph editing), so')
        a('    # recreate the listed tree manually in the UMG Designer:')
        for line in _umg_tree_lines(umg_spec):
            a('    # %s' % line)
        a('')
        a('')
        a('# Run unconditionally: the editor executes this file via py.exec /')
        a('# Tools > Execute Python Script, where __name__ is not "__main__".')
        a('main()')
        source = '\n'.join(lines) + '\n'
        dirpath = os.path.dirname(os.path.abspath(path))
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(source)
        return path

    # ------------------------------------------------------------------
    # bundle
    # ------------------------------------------------------------------
    def save_all(self, dirpath, umg_spec=None):
        """Write everything needed for Unreal: the ``.obj`` files, the
        ``mf_import.py`` script and a ``README_UNREAL.txt``.  Returns all
        paths."""
        os.makedirs(dirpath, exist_ok=True)
        paths = list(self.save_obj(dirpath))
        script_path = os.path.join(dirpath, 'mf_import.py')
        self.save_import_script(script_path, umg_spec=umg_spec)
        paths.append(script_path)
        readme_path = os.path.join(dirpath, 'README_UNREAL.txt')
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(_README_TEXT)
        paths.append(readme_path)
        return paths
