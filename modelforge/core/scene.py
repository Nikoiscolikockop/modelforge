"""Core scene graph: Scene, Object, Camera, Light.

Objects carry a :class:`~modelforge.core.mesh.Mesh`, a TRS transform, a
display color, an optional material and a non-destructive modifier stack
(:mod:`modelforge.core.modifiers`).  ``Object.evaluated()`` returns the
fully evaluated world-space mesh, which renderers and exporters consume.
"""

from math import asin, atan2, radians

__all__ = ['Scene', 'Object', 'Camera', 'Light']


def _vec3(value, default):
    if value is None:
        return tuple(float(v) for v in default)
    if hasattr(value, '__len__') and len(value) == 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    v = float(value)
    return (v, v, v)


class Object(object):
    """A transformable mesh instance inside a :class:`Scene`.

    ``location`` is world-space translation, ``rotation`` is Euler XYZ in
    radians, ``scale`` per-axis multipliers, ``color`` a '#rrggbb' hex
    string (or tuple) used by the renderer.
    """

    def __init__(self, name='Object', mesh=None, location=(0, 0, 0),
                 rotation=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                 visible=True, modifiers=None, material=None):
        self.name = str(name)
        self.mesh = mesh
        self.location = _vec3(location, (0.0, 0.0, 0.0))
        self.rotation = _vec3(rotation, (0.0, 0.0, 0.0))
        self.scale = _vec3(scale, (1.0, 1.0, 1.0))
        self.color = color
        self.visible = bool(visible)
        self.modifiers = list(modifiers) if modifiers else []
        self.material = material

    # -- evaluation ----------------------------------------------------------
    def evaluated(self):
        """Return the modifier-stack + TRS evaluated mesh (world space)."""
        if self.mesh is None:
            from .mesh import Mesh
            return Mesh(name=self.name)
        mesh = self.mesh.copy()
        for modifier in self.modifiers:
            mesh = modifier.apply(mesh)
        from . import transforms
        verts = transforms.apply_transform(mesh.verts, self.rotation,
                                           self.location, self.scale)
        from .mesh import Mesh as _Mesh
        return _Mesh([list(v) for v in verts], [list(f) for f in mesh.faces],
                     name=self.name)

    def world_matrix(self):
        """Return ``(rotation_matrix, location, scale)`` for the renderer."""
        from . import transforms
        return (transforms.rotation_matrix(self.rotation), self.location,
                self.scale)

    def bounding_box_world(self):
        """World-space AABB ``((min), (max))`` of the evaluated mesh."""
        mesh = self.evaluated()
        return mesh.bounds()

    # -- fluent API (all methods return self) ---------------------------------
    def move(self, x, y, z):
        """Set the absolute world location."""
        self.location = _vec3((x, y, z), (0.0, 0.0, 0.0))
        return self

    def rotate(self, deg, axis='z'):
        """Rotate *deg* degrees further about *axis* ('x', 'y' or 'z')."""
        axis = str(axis).lower()
        index = {'x': 0, 'y': 1, 'z': 2}[axis]
        rot = list(self.rotation)
        rot[index] += radians(float(deg))
        self.rotation = tuple(rot)
        return self

    def resize(self, sx, sy=None, sz=None):
        """Set the scale (scalar or per-axis) — fluent form of
        ``obj.scale = (sx, sy, sz)``."""
        if sy is None and sz is None:
            sy = sz = sx
        self.scale = _vec3((sx, sy, sz), (1.0, 1.0, 1.0))
        return self

    def paint(self, color):
        """Set the display color — fluent form of ``obj.color = ...``."""
        self.color = color
        return self

    def set_material(self, material):
        """Assign a :class:`modelforge.core.material.Material` (or name)."""
        self.material = material
        if material is not None and getattr(material, 'base_color', None):
            from .material import parse_color
            rgb = parse_color(material.base_color)
            self.color = '#%02x%02x%02x' % (
                int(round(rgb[0] * 255)), int(round(rgb[1] * 255)),
                int(round(rgb[2] * 255)))
        return self

    def _edit_mesh(self, op, *args, **kwargs):
        """Run a mesh op on the mesh in place (creates a copy if needed)."""
        if self.mesh is None:
            from .mesh import Mesh
            self.mesh = Mesh(name=self.name)
        result = op(self.mesh, *args, **kwargs)
        from .mesh import Mesh as _Mesh
        if isinstance(result, _Mesh):
            self.mesh = result
        return self

    def mirror(self, axis='x'):
        """Mirror the mesh about an axis plane (welds the seam)."""
        from .modifiers import Mirror
        return self._edit_mesh(lambda mesh: Mirror(axis).apply(mesh))

    def array(self, count=3, offset=(1.0, 0.0, 0.0)):
        """Repeat the mesh in a linear array."""
        from .modifiers import Array
        return self._edit_mesh(lambda mesh: Array(count, offset).apply(mesh))

    def smooth(self, factor=0.5, iterations=1):
        """Laplacian-smooth the mesh."""
        return self._edit_mesh(lambda mesh: mesh.smooth(iterations, factor))

    def subdivide(self, levels=1):
        """Midpoint-subdivide the mesh."""
        return self._edit_mesh(lambda mesh: mesh.subdivide(levels))

    def solidify(self, thickness=0.1):
        """Shell the mesh with a given thickness."""
        return self._edit_mesh(lambda mesh: mesh.solidify(thickness))

    def displace(self, strength=0.1, scale=1.0):
        """Noise-displace the mesh along its normals."""
        from .modifiers import Displace
        return self._edit_mesh(
            lambda mesh: Displace(None, strength, scale).apply(mesh))

    # -- deformers (organic shapes, see core/deform.py) ----------------------
    def bend(self, axis='y', angle=90.0, toward='x', origin=None,
             length=None):
        """Arc-bend the mesh around a curvature circle."""
        from .deform import bend as _bend
        return self._edit_mesh(
            lambda mesh: _bend(mesh, axis=axis, angle=angle, toward=toward,
                               origin=origin, length=length))

    def twist(self, axis='y', angle=180.0, origin=None, length=None):
        """Progressively twist cross-sections along the axis."""
        from .deform import twist as _twist
        return self._edit_mesh(
            lambda mesh: _twist(mesh, axis=axis, angle=angle, origin=origin,
                                length=length))

    def taper(self, axis='y', start=1.0, end=0.0, power=1.0, origin=None,
              length=None):
        """Scale cross-sections from ``start`` to ``end`` along the axis."""
        from .deform import taper as _taper
        return self._edit_mesh(
            lambda mesh: _taper(mesh, axis=axis, start=start, end=end,
                                power=power, origin=origin, length=length))

    def stretch(self, axis='y', factor=2.0, keep_volume=True):
        """Squash-and-stretch along the axis (volume-compensated)."""
        from .deform import stretch as _stretch
        return self._edit_mesh(
            lambda mesh: _stretch(mesh, axis=axis, factor=factor,
                                  keep_volume=keep_volume))

    def bulge(self, axis='y', factor=1.4, at=0.5, radius=0.35, origin=None,
              length=None):
        """Gaussian bulge along the axis (muscles, bellies)."""
        from .deform import bulge as _bulge
        return self._edit_mesh(
            lambda mesh: _bulge(mesh, axis=axis, factor=factor, at=at,
                                radius=radius, origin=origin, length=length))

    def wave(self, axis='y', amp=0.15, freq=3.0, phase=0.0, toward='x',
             origin=None, length=None):
        """Sine ripple perpendicular to the axis."""
        from .deform import wave as _wave
        return self._edit_mesh(
            lambda mesh: _wave(mesh, axis=axis, amp=amp, freq=freq,
                               phase=phase, toward=toward, origin=origin,
                               length=length))

    def spherify(self, factor=0.6):
        """Blend vertices toward the enclosing sphere (soft blobs)."""
        from .deform import spherify as _spherify
        return self._edit_mesh(
            lambda mesh: _spherify(mesh, factor=factor))

    def shear(self, axis='y', factor=0.5):
        """Skew in-plane coordinates along the axis (cartoon lean)."""
        from .deform import shear as _shear
        return self._edit_mesh(
            lambda mesh: _shear(mesh, axis=axis, factor=factor))

    def deform(self, kind, **params):
        """Apply any deformer by name: ``obj.deform('bend', angle=120)``."""
        from .deform import deform as _deform
        return self._edit_mesh(lambda mesh: _deform(mesh, kind, **params))

    @property
    def bbox(self):
        """World-space bounding box of the evaluated mesh."""
        return self.bounding_box_world()

    def __repr__(self):
        return 'Object(name=%r, location=%r)' % (self.name, self.location)


class Camera(object):
    """Simple camera looking along +Z in its local frame.

    When *look_at* is given, the rotation is derived automatically so the
    camera points from *location* toward *look_at*.
    """

    def __init__(self, location=(0.0, 0.0, -10.0), rotation=(0.0, 0.0, 0.0),
                 fov=60.0, look_at=None):
        self.location = _vec3(location, (0.0, 0.0, -10.0))
        if look_at is not None:
            self.rotation = _camera_rotation_toward(self.location, look_at)
        else:
            self.rotation = _vec3(rotation, (0.0, 0.0, 0.0))
        self.fov = float(fov)
        self.look_at = look_at

    def __repr__(self):
        return 'Camera(location=%r, fov=%r)' % (self.location, self.fov)


def _camera_rotation_toward(location, target):
    """Euler XYZ (radians) making a +Z-facing camera look at *target*."""
    dx = float(target[0]) - location[0]
    dy = float(target[1]) - location[1]
    dz = float(target[2]) - location[2]
    length = (dx * dx + dy * dy + dz * dz) ** 0.5
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    dx, dy, dz = dx / length, dy / length, dz / length
    pitch = -asin(max(-1.0, min(1.0, dy)))
    yaw = atan2(dx, dz)
    return (pitch, yaw, 0.0)


class Light(object):
    """Directional ('directional'/'sun') or point ('point') light."""

    VALID_KINDS = ('directional', 'point')
    _ALIASES = {'sun': 'directional', 'directional': 'directional',
                'point': 'point'}

    def __init__(self, kind='directional', location=(5.0, 8.0, -6.0),
                 color='#ffffff', intensity=1.0, position=None,
                 direction=None):
        kind = self._ALIASES.get(str(kind))
        if kind not in self.VALID_KINDS:
            raise ValueError('light kind must be one of %r, got %r'
                             % (self.VALID_KINDS, kind))
        self.kind = kind
        if direction is not None and kind == 'directional':
            # renderer convention: for directional lights ``location`` is
            # the light travel direction vector, not a position
            self.location = _vec3(direction, location)
        else:
            self.location = _vec3(position, location)
        self.color = color
        self.intensity = float(intensity)

    @property
    def position(self):
        """Alias of :attr:`location`."""
        return self.location

    def __repr__(self):
        return 'Light(kind=%r, location=%r)' % (self.kind, self.location)


class Scene(object):
    """Container of named :class:`Object` instances plus camera/lights."""

    def __init__(self, name='Scene', background=(24, 26, 34)):
        self.name = str(name)
        self.background = tuple(background)
        self.objects = {}   # name -> Object (insertion ordered)
        self.camera = Camera()
        self.lights = []
        self.materials = {}  # name -> Material

    def add(self, obj):
        """Register *obj* under its (unique-ified) name; returns *obj*."""
        name = str(obj.name)
        base, suffix = name, 1
        while name in self.objects and self.objects[name] is not obj:
            suffix += 1
            name = '%s.%d' % (base, suffix)
        obj.name = name
        self.objects[name] = obj
        return obj

    add_object = add

    def remove(self, name):
        """Remove object by *name*; returns it or ``None``."""
        return self.objects.pop(str(name), None)

    def get(self, name, default=None):
        return self.objects.get(str(name), default)

    def add_light(self, light):
        self.lights.append(light)
        return light

    def add_material(self, material):
        """Register a Material (or accept a name string to create one)."""
        from .material import Material
        if isinstance(material, str):
            material = Material(name=material)
        self.materials[material.name] = material
        return material

    # -- spatial grounding -----------------------------------------------------
    def describe(self):
        """Human-readable summary: per-object counts, location, bbox."""
        lines = ['Scene %r: %d object(s), %d light(s)' % (
            self.name, len(self.objects), len(self.lights))]
        for obj in self.objects.values():
            if obj.mesh is None:
                lines.append('  - %s: (no mesh) at %s' % (
                    obj.name, tuple(round(v, 3) for v in obj.location)))
                continue
            (mnx, mny, mnz), (mxx, mxy, mxz) = obj.bounding_box_world()
            lines.append(
                '  - %s: %d verts, %d faces at %s bbox '
                '[%.2f %.2f %.2f]..[%.2f %.2f %.2f]' % (
                    obj.name, obj.mesh.vertex_count(),
                    obj.mesh.face_count(),
                    tuple(round(v, 3) for v in obj.location),
                    mnx, mny, mnz, mxx, mxy, mxz))
        return '\n'.join(lines)

    def validate(self):
        """Return a list of warning strings (empty list == healthy)."""
        warnings = []
        for obj in self.objects.values():
            if obj.mesh is None:
                warnings.append('%s: object has no mesh' % obj.name)
                continue
            degenerate = 0
            for face in obj.mesh.faces:
                if len(face) < 3:
                    degenerate += 1
            if degenerate:
                warnings.append('%s: %d degenerate face(s)'
                                % (obj.name, degenerate))
            if obj.mesh.vertex_count() >= 3 and not obj.mesh.is_manifold():
                warnings.append('%s: mesh is not manifold '
                                '(ok for assemblies, wrong for 3D printing)'
                                % obj.name)
        names = list(self.objects)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = self.objects[names[i]].bounding_box_world()
                b = self.objects[names[j]].bounding_box_world()
                overlap = all(a[1][k] > b[0][k] and b[1][k] > a[0][k]
                              for k in range(3))
                if overlap:
                    warnings.append('%s and %s bounding boxes overlap'
                                    % (names[i], names[j]))
        return warnings

    # -- serialization -----------------------------------------------------------
    def to_dict(self):
        """JSON-safe dict of the whole scene (mesh data included)."""
        from . import modifiers as _modifiers
        data = {
            'name': self.name,
            'background': list(self.background),
            'camera': {
                'location': list(self.camera.location),
                'rotation': list(self.camera.rotation),
                'fov': self.camera.fov,
            },
            'lights': [
                {'kind': l.kind, 'location': list(l.location),
                 'color': l.color, 'intensity': l.intensity}
                for l in self.lights
            ],
            'materials': [
                m.to_dict() for m in self.materials.values()
            ],
            'objects': [],
        }
        for obj in self.objects.values():
            entry = {
                'name': obj.name,
                'location': list(obj.location),
                'rotation': list(obj.rotation),
                'scale': list(obj.scale),
                'color': obj.color,
                'visible': obj.visible,
                'material': (obj.material.name
                             if hasattr(obj.material, 'name')
                             else obj.material),
                'modifiers': [_modifiers.modifier_to_dict(m)
                              for m in obj.modifiers],
            }
            if obj.mesh is not None:
                entry['mesh'] = {
                    'name': obj.mesh.name,
                    'verts': [list(v) for v in obj.mesh.verts],
                    'faces': [list(f) for f in obj.mesh.faces],
                }
            data['objects'].append(entry)
        return data

    @classmethod
    def from_dict(cls, data):
        """Rebuild a Scene from :meth:`to_dict` output."""
        from .material import Material
        from .modifiers import modifier_from_dict
        from .mesh import Mesh
        scene = cls(name=data.get('name', 'Scene'),
                    background=tuple(data.get('background', (24, 26, 34))))
        cam = data.get('camera') or {}
        scene.camera = Camera(location=tuple(cam.get('location',
                                                     (0.0, 0.0, -10.0))),
                              rotation=tuple(cam.get('rotation', (0, 0, 0))),
                              fov=cam.get('fov', 60.0))
        for light in data.get('lights', []):
            scene.lights.append(Light(kind=light.get('kind', 'directional'),
                                      location=tuple(light.get(
                                          'location', (5.0, 8.0, -6.0))),
                                      color=light.get('color', '#ffffff'),
                                      intensity=light.get('intensity', 1.0)))
        for mat in data.get('materials', []):
            scene.add_material(Material.from_dict(mat))
        name_to_material = {m.name: m for m in scene.materials.values()}
        for entry in data.get('objects', []):
            mesh = None
            mesh_data = entry.get('mesh')
            if mesh_data:
                mesh = Mesh(verts=mesh_data.get('verts', []),
                            faces=mesh_data.get('faces', []),
                            name=mesh_data.get('name', 'mesh'))
            material = None
            mat_ref = entry.get('material')
            if isinstance(mat_ref, str) and mat_ref in name_to_material:
                material = name_to_material[mat_ref]
            obj = Object(
                name=entry.get('name', 'Object'),
                mesh=mesh,
                location=tuple(entry.get('location', (0.0, 0.0, 0.0))),
                rotation=tuple(entry.get('rotation', (0.0, 0.0, 0.0))),
                scale=tuple(entry.get('scale', (1.0, 1.0, 1.0))),
                color=entry.get('color', '#a3a3a3'),
                visible=entry.get('visible', True),
                material=material,
            )
            for mod_data in entry.get('modifiers', []):
                try:
                    obj.modifiers.append(modifier_from_dict(mod_data))
                except ValueError:
                    pass  # unknown modifier types are skipped on load
            scene.add(obj)
        return scene

    def __len__(self):
        return len(self.objects)

    def __contains__(self, name):
        return str(name) in self.objects

    def __iter__(self):
        return iter(self.objects.values())

    def __repr__(self):
        return 'Scene(name=%r, objects=%d, lights=%d)' % (
            self.name, len(self.objects), len(self.lights))
