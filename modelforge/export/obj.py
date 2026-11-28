"""Wavefront OBJ exporter (+ optional MTL companion file)."""

import os

from ..core.material import parse_color
from ..core.scene import Object, Scene

__all__ = ['export_obj']


def _iter_objects(source):
    """Normalize Scene | Object | Mesh input into ``(name, obj)`` pairs."""
    from ..core.mesh import Mesh
    if isinstance(source, Scene):
        for obj in source.objects.values():
            yield obj.name, obj
    elif isinstance(source, Object):
        yield source.name, source
    elif isinstance(source, Mesh):
        yield 'mesh', Object(name='mesh', mesh=source)
    else:
        raise TypeError('export_obj accepts Scene, Object or Mesh, got %r'
                        % (type(source).__name__,))


def _rgb255(color):
    rgb = parse_color(color, (0.64, 0.64, 0.64))
    return tuple(int(round(c * 255.0)) for c in rgb)


def export_obj(source, path, mtl=True):
    """Write *source* as a Wavefront OBJ (with per-object groups).

    Vertex transforms (location/rotation/scale) and the modifier stack are
    baked in via ``Object.evaluated()``.  When *mtl* is True a companion
    ``<name>.mtl`` file with one ``newmtl`` per object is written next to
    the OBJ and referenced with ``mtllib`` / ``usemtl`` statements.

    Returns the OBJ path written.
    """
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    entries = [(name, obj.evaluated() if hasattr(obj, 'evaluated') else obj,
                getattr(obj, 'color', None))
               for name, obj in _iter_objects(source)]
    total_verts = sum(mesh.vertex_count() for _n, mesh, _c in entries)

    mtl_path = None
    if mtl:
        mtl_path = os.path.splitext(path)[0] + '.mtl'

    with open(path, 'w', encoding='utf-8') as f:
        if mtl_path:
            f.write('mtllib %s\n' % os.path.basename(mtl_path))
        f.write('# Exported by ModelForge (%d object(s), %d vertices)\n'
                % (len(entries), total_verts))
        vert_offset = 0
        norm_offset = 0
        used_materials = set()
        for name, mesh, color in entries:
            f.write('o %s\n' % name)
            if mtl_path:
                material_name = 'mat_%s' % ''.join(
                    ch if ch.isalnum() else '_' for ch in name)
                if material_name not in used_materials:
                    used_materials.add(material_name)
                f.write('usemtl %s\n' % material_name)
            for v in mesh.verts:
                f.write('v %.6f %.6f %.6f\n' % (v[0], v[1], v[2]))
            normals = mesh.vertex_normals()
            for n in normals:
                f.write('vn %.6f %.6f %.6f\n' % (n[0], n[1], n[2]))
            for face in mesh.faces:
                idx = ' '.join(
                    '%d//%d' % (vi + vert_offset + 1,
                                vi + norm_offset + 1)
                    for vi in face)
                f.write('f %s\n' % idx)
            vert_offset += mesh.vertex_count()
            norm_offset += mesh.vertex_count()

    if mtl_path:
        with open(mtl_path, 'w', encoding='utf-8') as f:
            f.write('# Exported by ModelForge\n')
            for name, _mesh, color in entries:
                material_name = 'mat_%s' % ''.join(
                    ch if ch.isalnum() else '_' for ch in name)
                r, g, b = _rgb255(color)
                f.write('newmtl %s\n' % material_name)
                f.write('Kd %.4f %.4f %.4f\n' % (r / 255.0, g / 255.0,
                                                 b / 255.0))
                f.write('Ka 0.0000 0.0000 0.0000\n')
                f.write('Ks 0.1000 0.1000 0.1000\n')
                f.write('Ns 32.0\n')
                f.write('d 1.0\n')
                f.write('illum 2\n')
    return path
