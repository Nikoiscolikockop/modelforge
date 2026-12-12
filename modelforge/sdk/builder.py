"""SceneBuilder SDK: fluent construction of core Scenes.

This is the primary AI-facing API::

    from modelforge import new_scene

    b = new_scene()
    b.add_cube('Cube', size=1.0, color='#1f6feb').move(0, 0.5, 0)
    b.add_sphere('Ball', radius=0.4, location=(2, 0.4, 0), color='#ff8800')
    print(b.describe())
    print(b.validate())
    b.render('render.png')
    b.export('scene.glb')

Every ``add_*`` method returns the created Object handle; the handle's
fluent methods (``move/rotate/scale/color/material/mirror/array/smooth/
subdivide/solidify/displace``) all return the handle itself, so chains
read like a modeling recipe.
"""

import math
import os

from ..core.mesh import Mesh
from ..core.primitives import (circle, cone, cube, cylinder, grid,
                               icosphere, plane, sphere, torus)
from ..core.scene import Camera, Light, Object, Scene

__all__ = ['new_scene', 'SceneBuilder']

_EXPORTERS = {
    '.obj': lambda scene, path: _export_obj(scene, path),
    '.stl': lambda scene, path: _export_stl(scene, path),
    '.glb': lambda scene, path: _export_glb(scene, path),
    '.json': lambda scene, path: _export_json(scene, path),
}


def _export_obj(scene, path):
    from ..export.obj import export_obj
    return export_obj(scene, path, mtl=True)


def _export_stl(scene, path):
    from ..export.stl import export_stl
    return export_stl(scene, path, binary=True)


def _export_glb(scene, path):
    from ..export.glb import export_glb
    return export_glb(scene, path)


def _export_json(scene, path):
    from ..export.json_scene import export_json
    return export_json(scene, path)


class SceneBuilder(object):
    """Fluent builder producing a :class:`modelforge.core.scene.Scene`.

    ``add_*`` methods return the created Object handle; ``objects``
    mirrors ``scene.objects`` (same dict, name -> Object).
    """

    def __init__(self, name='Scene', background=(24, 26, 34)):
        self.scene = Scene(name=name, background=background)
        self.objects = self.scene.objects
        self._counters = {}

    def _unique_name(self, base):
        base = str(base)
        if base not in self.objects:
            return base
        counter = self._counters.get(base, 1)
        while True:
            candidate = '%s.%d' % (base, counter)
            counter += 1
            if candidate not in self.objects:
                self._counters[base] = counter
                return candidate

    @staticmethod
    def _rotation_rad(rotation_deg):
        """Accept scalar (yaw) or (rx, ry, rz) degrees -> radians tuple."""
        if rotation_deg is None:
            return (0.0, 0.0, 0.0)
        if hasattr(rotation_deg, '__len__'):
            if len(rotation_deg) != 3:
                raise ValueError('rotation_deg must be scalar or 3-sequence')
            return tuple(math.radians(float(v)) for v in rotation_deg)
        return (0.0, math.radians(float(rotation_deg)), 0.0)

    # ------------------------------------------------------------------
    # object creation
    # ------------------------------------------------------------------
    def add_mesh(self, mesh, name='Mesh', location=(0, 0, 0),
                 rotation_deg=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                 visible=True, material=None):
        """Add an arbitrary Mesh as an Object handle.

        Both ``add_mesh(mesh, name='Head')`` and the docs-style
        ``add_mesh('Head', mesh)`` call orders are accepted.
        """
        if isinstance(mesh, str) and isinstance(name, Mesh):
            mesh, name = name, mesh
        obj = Object(name=self._unique_name(name), mesh=mesh,
                     location=location,
                     rotation=self._rotation_rad(rotation_deg),
                     scale=scale, color=color, visible=visible,
                     material=material)
        if material is not None and hasattr(material, 'name'):
            self.scene.materials.setdefault(material.name, material)
        self.scene.add(obj)
        return obj

    def _add_primitive(self, mesh, name, location, rotation_deg, scale,
                       color, visible, material=None):
        return self.add_mesh(mesh, name=name, location=location,
                             rotation_deg=rotation_deg, scale=scale,
                             color=color, visible=visible,
                             material=material)

    def add_cube(self, name='Cube', size=2.0, location=(0, 0, 0),
                 rotation_deg=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                 visible=True, material=None):
        """Add a cube (size scalar or per-axis) and return the handle."""
        return self._add_primitive(cube(size=size), name, location,
                                   rotation_deg, scale, color, visible,
                                   material)

    def add_sphere(self, name='Sphere', radius=1.0, location=(0, 0, 0),
                   rotation_deg=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                   segments=12, rings=8, visible=True, material=None,
                   r=None):
        """Add a UV sphere and return the handle (``r`` aliases radius)."""
        if r is not None:
            radius = r
        return self._add_primitive(
            sphere(radius=radius, segments=segments, rings=rings), name,
            location, rotation_deg, scale, color, visible, material)

    def add_plane(self, name='Plane', size=2.0, location=(0, 0, 0),
                  rotation_deg=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                  visible=True, material=None):
        """Add a ground plane (facing +Y) and return the handle."""
        return self._add_primitive(plane(size=size), name, location,
                                   rotation_deg, scale, color, visible,
                                   material)

    def add_grid(self, name='Grid', size=2.0, subdiv=8, location=(0, 0, 0),
                 rotation_deg=(0, 0, 0), scale=(1, 1, 1), color='#a3a3a3',
                 visible=True, material=None):
        """Add a subdivided ground grid and return the handle."""
        return self._add_primitive(grid(size=size, subdiv=subdiv), name,
                                   location, rotation_deg, scale, color,
                                   visible, material)

    def add_circle(self, name='Circle', radius=1.0, segments=24,
                   location=(0, 0, 0), rotation_deg=(0, 0, 0),
                   scale=(1, 1, 1), color='#a3a3a3', visible=True,
                   material=None):
        """Add a flat circle n-gon (facing +Y) and return the handle."""
        return self._add_primitive(circle(radius=radius,
                                          segments=segments), name,
                                   location, rotation_deg, scale, color,
                                   visible, material)

    def add_cylinder(self, name='Cylinder', radius=1.0, height=2.0,
                     location=(0, 0, 0), rotation_deg=(0, 0, 0),
                     scale=(1, 1, 1), color='#a3a3a3', segments=12,
                     rings=1, visible=True, material=None, r=None, h=None,
                     seg=None):
        """Add a Y-axis cylinder (``r``/``h``/``seg`` alias the long names;
        ``rings`` adds axial rows for bending/twisting)."""
        if r is not None:
            radius = r
        if h is not None:
            height = h
        if seg is not None:
            segments = seg
        return self._add_primitive(
            cylinder(radius=radius, height=height, segments=segments,
                     rings=rings),
            name, location, rotation_deg, scale, color, visible, material)

    def add_cone(self, name='Cone', radius=0.5, height=1.0, segments=24,
                 rings=1, location=(0, 0, 0), rotation_deg=(0, 0, 0),
                 scale=(1, 1, 1), color='#a3a3a3', visible=True,
                 material=None):
        """Add a Y-axis cone (apex up; ``rings`` adds axial rows) and
        return the handle."""
        return self._add_primitive(
            cone(radius=radius, height=height, segments=segments,
                 rings=rings), name,
            location, rotation_deg, scale, color, visible, material)

    def add_torus(self, name='Torus', R=1.0, r=0.3, seg1=32, seg2=16,
                  location=(0, 0, 0), rotation_deg=(0, 0, 0),
                  scale=(1, 1, 1), color='#a3a3a3', visible=True,
                  material=None):
        """Add a torus around the Y axis and return the handle."""
        return self._add_primitive(torus(R=R, r=r, seg1=seg1, seg2=seg2),
                                   name, location, rotation_deg, scale,
                                   color, visible, material)

    def add_icosphere(self, name='Icosphere', radius=1.0, subdiv=1,
                      location=(0, 0, 0), rotation_deg=(0, 0, 0),
                      scale=(1, 1, 1), color='#a3a3a3', visible=True,
                      material=None, r=None):
        """Add an icosphere (``r`` aliases radius)."""
        if r is not None:
            radius = r
        return self._add_primitive(icosphere(radius=radius,
                                             subdiv=subdiv), name,
                                   location, rotation_deg, scale, color,
                                   visible, material)

    # ------------------------------------------------------------------
    # materials / lights / camera
    # ------------------------------------------------------------------
    def add_material(self, material):
        """Register a :class:`modelforge.core.material.Material`."""
        return self.scene.add_material(material)

    def add_light(self, name='Light', kind='directional',
                  location=(5.0, 8.0, -6.0), color='#ffffff', intensity=1.0,
                  position=None):
        """Add a Light to the scene; returns the Light handle."""
        light = Light(kind=kind, location=location, color=color,
                      intensity=intensity, position=position)
        self.scene.add_light(light)
        return light

    def set_camera(self, location=(0.0, 0.0, -10.0), rotation=(0, 0, 0),
                   fov=60.0, look_at=None):
        """Configure the scene camera; returns it."""
        self.scene.camera = Camera(location=location, rotation=rotation,
                                   fov=fov, look_at=look_at)
        return self.scene.camera

    # ------------------------------------------------------------------
    # spatial grounding
    # ------------------------------------------------------------------
    def describe(self):
        """Human-readable scene summary (objects, counts, bboxes)."""
        return self.scene.describe()

    def validate(self):
        """List of warning strings; empty list means healthy."""
        return self.scene.validate()

    def bbox(self, name):
        """World-space bounding box ``((min), (max))`` of object *name*."""
        obj = self.objects[str(name)]
        return obj.bounding_box_world()

    # ------------------------------------------------------------------
    # output
    # ------------------------------------------------------------------
    def export(self, path):
        """Export the scene; format is picked from the file extension."""
        ext = os.path.splitext(str(path))[1].lower()
        exporter = _EXPORTERS.get(ext)
        if exporter is None:
            raise ValueError(
                'unsupported export format %r (use .obj/.stl/.glb/.json)'
                % (ext,))
        return exporter(self.scene, path)

    def render(self, path='render.png', width=1280, height=720, bg=None,
               mode='shaded'):
        """Render the scene to *path* (PNG with Pillow, else PPM)."""
        from ..render.renderer import render
        background = bg if bg is not None else self.scene.background
        return render(self.scene, path, width, height, background, mode)

    def build(self):
        """Return the assembled Scene."""
        return self.scene


def new_scene(name='Scene', background=(24, 26, 34)):
    """Create a fresh :class:`SceneBuilder`."""
    return SceneBuilder(name=name, background=background)
