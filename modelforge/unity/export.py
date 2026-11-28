"""Unity export for ModelForge scenes.

Produces:

* ``.obj`` (+ ``.mtl``) files, one per scene object, via
  :func:`modelforge.export.obj.export_obj`;
* a complete, compilable Unity **editor** C# script
  (``ModelForgeSceneBuilder.cs``) that rebuilds every object in the editor
  (``GameObject`` + ``MeshFilter``/``MeshRenderer`` + ``Standard`` material +
  transform) and creates a uGUI canvas with panels/texts/buttons/images;
* a ``README_UNITY.txt`` with the exact import steps.

Coordinate system note: ModelForge is **right-handed Y-up**, exactly the same
handedness and up axis as Unity, so positions, rotations and scales map **1:1**
— no axis conversion is applied.

All numbers are baked into the generated C# source as culture-invariant float
literals (formatted with ``'%.6g'`` plus an ``f`` suffix), so the file
compiles identically on every locale without any runtime formatting.
"""

import math
import os

from modelforge.export.obj import export_obj

_README_TEXT = """ModelForge -> Unity import steps
=================================

1. In your Unity project create a folder named:  Assets/ModelForge
   (Project window > right-click Assets > Create > Folder).

2. Drop the exported files into Assets/ModelForge:
     - the .obj mesh files (their .mtl sidecars are picked up too),
     - ModelForgeSceneBuilder.cs.

3. Wait for Unity to compile the script, then open the menu:
       ModelForge > Build Scene
   The editor script rebuilds every object (mesh + Standard material +
   transform) and creates a Screen Space Overlay canvas with the recorded
   UI elements (panels / texts / buttons / images).

Notes:
   - ModelForge is right-handed Y-up, the same as Unity, so coordinates
     map 1:1 with no conversion.
   - The generated C# contains only culture-invariant numeric literals,
     so it compiles identically on every locale.
   - If you re-export, just overwrite the files and run
     ModelForge > Build Scene again.
"""

_HEX_DIGITS = set('0123456789abcdefABCDEF')


def _fnum(value):
    """Format a number as a culture-invariant C# ``float`` literal."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return '0f'
    if v != v or v in (float('inf'), float('-inf')):
        return '0f'
    return '%.6gf' % v


def _cs_str(text):
    """Escape a Python string as a C# string literal."""
    s = str(text)
    s = (s.replace('\\', '\\\\')
          .replace('"', '\\"')
          .replace('\n', '\\n')
          .replace('\r', '\\r')
          .replace('\t', '\\t'))
    return '"%s"' % s


def _parse_hex_color(color):
    """Parse ``'#rrggbb'`` into an ``(r, g, b)`` int triple, or None."""
    s = str(color).strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    if len(s) != 6 or any(c not in _HEX_DIGITS for c in s):
        return None
    n = int(s, 16)
    return ((n >> 16) & 255, (n >> 8) & 255, n & 255)


def _iter_objects(scene):
    """List the objects of a scene (dict registry, list or plain iteration)."""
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
    """The evaluated (world-space) mesh of a scene object.

    Prefers an ``evaluated()`` method, falls back to baking the object's
    location/rotation/scale into a static mesh copy via
    ``Mesh.transformed`` (the core evaluation path).
    """
    evaluated = getattr(obj, 'evaluated', None)
    if callable(evaluated):
        return evaluated()
    mesh = getattr(obj, 'mesh', None)
    if mesh is None:
        return obj  # obj already behaves like a Mesh
    transformed = getattr(mesh, 'transformed', None)
    if callable(transformed):
        return transformed(
            location=getattr(obj, 'location', (0.0, 0.0, 0.0)),
            rotation=getattr(obj, 'rotation', (0.0, 0.0, 0.0)),
            scale=getattr(obj, 'scale', (1.0, 1.0, 1.0)))
    return mesh


def _object_local_mesh(obj):
    """The local (pre-transform) mesh of a scene object, if available."""
    mesh = getattr(obj, 'mesh', None)
    if mesh is not None:
        return mesh
    evaluated = getattr(obj, 'evaluated', None)
    if callable(evaluated):
        return evaluated()
    return obj


def _object_transform(obj):
    """Return ``(position, rotation_euler_degrees, scale)`` for an object.

    The core scene stores ``rotation`` as Euler XYZ in radians; it is
    converted to Unity's degree-based ``Transform.eulerAngles`` here.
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
    """Object base color as an ``(r, g, b)`` float triple in 0..1."""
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


def _mesh_verts(mesh):
    """Vertex list of a mesh (supports both ``verts`` and ``vertices``)."""
    verts = getattr(mesh, 'verts', None)
    if verts is None:
        verts = getattr(mesh, 'vertices', [])
    return verts


def _mesh_triangles(mesh):
    """Triangle index triples of a mesh.

    Prefers ``mesh.triangulate()``; falls back to fan-triangulating the
    (already triangular or quad) face list.
    """
    triangulate = getattr(mesh, 'triangulate', None)
    if callable(triangulate):
        return [tuple(int(i) for i in tri) for tri in triangulate()]
    faces = getattr(mesh, 'faces', []) or []
    tris = []
    for face in faces:
        f = [int(i) for i in face]
        for i in range(1, len(f) - 1):
            tris.append((f[0], f[i], f[i + 1]))
    return tris


class UnityExporter(object):
    """Export a ModelForge :class:`modelforge.core.scene.Scene` for Unity 3D."""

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
    # C# scene builder script
    # ------------------------------------------------------------------
    def _collect_entries(self):
        """Gather (name, local_mesh, color, position, rotation_deg, scale)."""
        entries = []
        for i, obj in enumerate(_iter_objects(self.scene)):
            pos, rot_deg, scl = _object_transform(obj)
            entries.append({
                'name': _object_name(obj, i),
                'mesh': _object_local_mesh(obj),
                'color': _object_color01(obj),
                'position': pos,
                'rotation_deg': rot_deg,
                'scale': scl,
            })
        if not entries:
            # Cap: never emit an empty builder — use a default demo cube.
            from modelforge.core import primitives
            entries.append({
                'name': 'DemoCube',
                'mesh': primitives.cube(1.0),
                'color': (0.8, 0.8, 0.8),
                'position': (0.0, 0.0, 0.0),
                'rotation_deg': (0.0, 0.0, 0.0),
                'scale': (1.0, 1.0, 1.0),
            })
        return entries

    def save_builder_csharp(self, path='ModelForgeSceneBuilder.cs',
                            namespace='ModelForge', ui=None):
        """Generate a complete compilable Unity editor script that rebuilds
        the scene (objects + optional uGUI layout).  Returns ``path``."""
        entries = self._collect_entries()
        lines = []
        a = lines.append
        a('// ----------------------------------------------------------------------------')
        a('// %s - generated by the ModelForge unity exporter.' % os.path.basename(path))
        a('//')
        a('// Usage:')
        a('//   1. Create a folder Assets/ModelForge in your Unity project.')
        a('//   2. Drop the exported .obj (+ .mtl) files and this script into it.')
        a('//   3. Open the Unity menu:  ModelForge > Build Scene.')
        a('//')
        a('// Coordinate system: ModelForge is right-handed Y-up, exactly like Unity,')
        a('// so all coordinates map 1:1 (no axis conversion).')
        a('// Every number below is a culture-invariant float literal, so the file')
        a('// compiles identically on any locale.')
        a('// ----------------------------------------------------------------------------')
        a('using UnityEngine;')
        a('using UnityEditor;')
        a('using UnityEngine.UI;')
        a('using UnityEngine.EventSystems;')
        a('')
        a('namespace %s' % namespace)
        a('{')
        a('    public class ModelForgeSceneBuilder')
        a('    {')
        a('        [MenuItem("ModelForge/Build Scene")]')
        a('        public static void BuildScene()')
        a('        {')
        for entry in entries:
            _emit_object_block(a, entry)
        a('            BuildUI();')
        a('        }')
        a('')
        a('        static void BuildUI()')
        a('        {')
        a('            GameObject canvasGo = new GameObject("ModelForgeCanvas");')
        a('            Canvas canvas = canvasGo.AddComponent<Canvas>();')
        a('            canvas.renderMode = RenderMode.ScreenSpaceOverlay;')
        a('            canvasGo.AddComponent<CanvasScaler>();')
        a('            canvasGo.AddComponent<GraphicRaycaster>();')
        a('            if (EventSystem.current == null)')
        a('            {')
        a('                GameObject es = new GameObject("EventSystem");')
        a('                es.AddComponent<EventSystem>();')
        a('                es.AddComponent<StandaloneInputModule>();')
        a('            }')
        a('            Font font = Resources.GetBuiltinResource<Font>("Arial.ttf");')
        a('')
        elements = getattr(ui, 'elements', None) if ui is not None else None
        if elements:
            _emit_ui_elements(a, elements)
        else:
            _emit_default_ui(a)
        a('        }')
        a('    }')
        a('}')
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
    def save_all(self, dirpath, ui=None):
        """Write everything needed for Unity: the ``.obj`` files, the C#
        builder script and a ``README_UNITY.txt``.  Returns all paths."""
        os.makedirs(dirpath, exist_ok=True)
        paths = list(self.save_obj(dirpath))
        cs_path = os.path.join(dirpath, 'ModelForgeSceneBuilder.cs')
        self.save_builder_csharp(cs_path, namespace='ModelForge', ui=ui)
        paths.append(cs_path)
        readme_path = os.path.join(dirpath, 'README_UNITY.txt')
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(_README_TEXT)
        paths.append(readme_path)
        return paths


# ----------------------------------------------------------------------
# C# emission helpers
# ----------------------------------------------------------------------
def _emit_object_block(a, entry):
    """Emit one scoped C# block building a GameObject from mesh data."""
    mesh = entry['mesh']
    verts = _mesh_verts(mesh)
    tris = []
    for tri in _mesh_triangles(mesh):
        tris.extend(int(t) for t in tri)
    r, g, b = entry['color']
    px, py, pz = entry['position']
    rx, ry, rz = entry['rotation_deg']
    sx, sy, sz = entry['scale']
    a('            // Object: %s' % entry['name'])
    a('            {')
    a('                GameObject go = new GameObject(%s);' % _cs_str(entry['name']))
    a('                MeshFilter mf = go.AddComponent<MeshFilter>();')
    a('                Mesh mesh = new Mesh();')
    a('                mesh.vertices = new Vector3[]')
    a('                {')
    for v in verts:
        a('                    new Vector3(%s, %s, %s),'
          % (_fnum(v[0]), _fnum(v[1]), _fnum(v[2])))
    a('                };')
    a('                mesh.triangles = new int[]')
    a('                {')
    for i in range(0, len(tris) - len(tris) % 3, 3):
        a('                    %d, %d, %d,' % (tris[i], tris[i + 1], tris[i + 2]))
    a('                };')
    a('                mesh.RecalculateNormals();')
    a('                mesh.RecalculateBounds();')
    a('                mf.sharedMesh = mesh;')
    a('                MeshRenderer mr = go.AddComponent<MeshRenderer>();')
    a('                Material mat = new Material(Shader.Find("Standard"));')
    a('                mat.color = new Color(%s, %s, %s, 1f);'
      % (_fnum(r), _fnum(g), _fnum(b)))
    a('                mr.sharedMaterial = mat;')
    a('                Transform t = go.transform;')
    a('                t.position = new Vector3(%s, %s, %s);'
      % (_fnum(px), _fnum(py), _fnum(pz)))
    a('                t.eulerAngles = new Vector3(%s, %s, %s);'
      % (_fnum(rx), _fnum(ry), _fnum(rz)))
    a('                t.localScale = new Vector3(%s, %s, %s);'
      % (_fnum(sx), _fnum(sy), _fnum(sz)))
    a('            }')
    a('')


def _emit_rect(a, var, parent_var, position, size):
    px, py = position
    sw, sh = size
    a('            RectTransform %sRT = %sGo.GetComponent<RectTransform>();' % (var, var))
    a('            %sRT.SetParent(%s.transform, false);' % (var, parent_var))
    a('            %sRT.anchorMin = new Vector2(0f, 0f);' % var)
    a('            %sRT.anchorMax = new Vector2(0f, 0f);' % var)
    a('            %sRT.pivot = new Vector2(0f, 0f);' % var)
    a('            %sRT.anchoredPosition = new Vector2(%s, %s);'
      % (var, _fnum(px), _fnum(py)))
    a('            %sRT.sizeDelta = new Vector2(%s, %s);'
      % (var, _fnum(sw), _fnum(sh)))


def _emit_color(a, var, hex_color, alpha=None):
    a('            Color %sCol;' % var)
    a('            ColorUtility.TryParseHtmlString(%s, out %sCol);'
      % (_cs_str(hex_color), var))
    if alpha is not None:
        a('            %sCol.a = %s;' % (var, _fnum(alpha)))


def _emit_ui_elements(a, elements):
    """Emit C# for the recorded UnityUI elements."""
    a('            // ---- ModelForge UI elements ----')
    var_names = {}
    canvas_named = False
    for idx, el in enumerate(elements):
        kind = el.get('kind', '')
        params = el.get('params', {}) or {}
        name = str(el.get('name', kind))
        var = '%s%d' % (kind, idx)
        parent_idx = el.get('parent_index', -1)
        parent_var = var_names.get(parent_idx, 'canvasGo')
        if kind == 'canvas':
            if not canvas_named:
                a('            // Canvas root: %s' % name)
                a('            canvasGo.name = %s;' % _cs_str(name))
                a('')
                canvas_named = True
                var_names[idx] = 'canvasGo'
            else:
                a('            // NOTE: extra canvas %s ignored (single overlay canvas).' % name)
            continue
        if kind == 'panel':
            a('            // Panel: %s' % name)
            a('            GameObject %sGo = new GameObject(%s, typeof(Image));'
              % (var, _cs_str(name)))
            _emit_rect(a, var, parent_var,
                       params.get('position', (10, 10)),
                       params.get('size', (200, 60)))
            a('            Image %sImg = %sGo.GetComponent<Image>();' % (var, var))
            _emit_color(a, var, params.get('bg', '#ffffff'),
                        params.get('alpha', 1.0))
            a('            %sImg.color = %sCol;' % (var, var))
            var_names[idx] = var + 'Go'
            a('')
        elif kind == 'text':
            a('            // Text: %s' % name)
            a('            GameObject %sGo = new GameObject(%s, typeof(Text));'
              % (var, _cs_str(name)))
            _emit_rect(a, var, parent_var,
                       params.get('position', (0, 0)),
                       params.get('size', (160, 30)))
            a('            Text %sText = %sGo.GetComponent<Text>();' % (var, var))
            a('            %sText.text = %s;' % (var, _cs_str(params.get('text', ''))))
            a('            %sText.font = font;' % var)
            a('            %sText.fontSize = %d;' % (var, int(params.get('text_size', 24))))
            a('            %sText.alignment = TextAnchor.MiddleLeft;' % var)
            _emit_color(a, var, params.get('color', '#ffffff'))
            a('            %sText.color = %sCol;' % (var, var))
            var_names[idx] = var + 'Go'
            a('')
        elif kind == 'button':
            a('            // Button: %s' % name)
            a('            GameObject %sGo = new GameObject(%s, typeof(Image), typeof(Button));'
              % (var, _cs_str(name)))
            _emit_rect(a, var, parent_var,
                       params.get('position', (40, 40)),
                       params.get('size', (160, 40)))
            a('            Image %sImg = %sGo.GetComponent<Image>();' % (var, var))
            _emit_color(a, var, params.get('bg', '#1f6feb'))
            a('            %sImg.color = %sCol;' % (var, var))
            label = var + 'Label'
            a('            GameObject %sGo = new GameObject(%s + "_Text", typeof(Text));'
              % (label, _cs_str(name)))
            a('            RectTransform %sRT = %sGo.GetComponent<RectTransform>();'
              % (label, label))
            a('            %sRT.SetParent(%sGo.transform, false);' % (label, var))
            a('            %sRT.anchorMin = new Vector2(0f, 0f);' % label)
            a('            %sRT.anchorMax = new Vector2(1f, 1f);' % label)
            a('            %sRT.pivot = new Vector2(0.5f, 0.5f);' % label)
            a('            %sRT.offsetMin = new Vector2(0f, 0f);' % label)
            a('            %sRT.offsetMax = new Vector2(0f, 0f);' % label)
            a('            Text %sText = %sGo.GetComponent<Text>();' % (label, label))
            a('            %sText.text = %s;' % (label, _cs_str(params.get('text', ''))))
            a('            %sText.font = font;' % label)
            a('            %sText.fontSize = %d;' % (label, int(params.get('text_size', 20))))
            a('            %sText.alignment = TextAnchor.MiddleCenter;' % label)
            _emit_color(a, label, params.get('text_color', '#ffffff'))
            a('            %sText.color = %sCol;' % (label, label))
            a('            Button %sBtn = %sGo.GetComponent<Button>();' % (var, var))
            a('            %sBtn.onClick.AddListener(() => Debug.Log(%s));'
              % (var, _cs_str(params.get('onClick_log', 'Clicked'))))
            var_names[idx] = var + 'Go'
            a('')
        elif kind == 'image':
            a('            // Image: %s' % name)
            a('            GameObject %sGo = new GameObject(%s, typeof(Image));'
              % (var, _cs_str(name)))
            _emit_rect(a, var, parent_var,
                       params.get('position', (0, 0)),
                       params.get('size', (100, 100)))
            a('            Image %sImg = %sGo.GetComponent<Image>();' % (var, var))
            _emit_color(a, var, params.get('color', '#ffffff'))
            a('            %sImg.color = %sCol;' % (var, var))
            var_names[idx] = var + 'Go'
            a('')
        else:
            a('            // Unknown UI element kind skipped: %s' % kind)
            a('')


def _emit_default_ui(a):
    """Emit the default welcome title used when no UI spec is provided."""
    a('            // Default welcome title (no UI spec provided)')
    a('            GameObject titleGo = new GameObject("WelcomeTitle", typeof(Text));')
    a('            RectTransform titleRT = titleGo.GetComponent<RectTransform>();')
    a('            titleRT.SetParent(canvasGo.transform, false);')
    a('            titleRT.anchorMin = new Vector2(0.5f, 1f);')
    a('            titleRT.anchorMax = new Vector2(0.5f, 1f);')
    a('            titleRT.pivot = new Vector2(0.5f, 1f);')
    a('            titleRT.anchoredPosition = new Vector2(0f, -40f);')
    a('            titleRT.sizeDelta = new Vector2(640f, 64f);')
    a('            Text titleText = titleGo.GetComponent<Text>();')
    a('            titleText.text = "Built with ModelForge";')
    a('            titleText.font = font;')
    a('            titleText.fontSize = 32;')
    a('            titleText.alignment = TextAnchor.MiddleCenter;')
    a('            titleText.color = Color.white;')
    a('')
