"""STL exporter (binary by default, ASCII optional)."""

import os
import struct

from ..core.scene import Object, Scene

__all__ = ['export_stl']


def _iter_meshes(source):
    """Normalize Scene | Object | Mesh input into evaluated meshes."""
    from ..core.mesh import Mesh
    if isinstance(source, Scene):
        for obj in source.objects.values():
            if obj.mesh is not None:
                yield obj.evaluated()
    elif isinstance(source, Object):
        if source.mesh is not None:
            yield source.evaluated()
    elif isinstance(source, Mesh):
        yield source
    else:
        raise TypeError('export_stl accepts Scene, Object or Mesh, got %r'
                        % (type(source).__name__,))


def _triangles(meshes):
    for mesh in meshes:
        verts = mesh.verts
        for (i, j, k) in mesh.triangulate():
            yield verts[i], verts[j], verts[k]


def export_stl(source, path, binary=True):
    """Write *source* as STL.  Returns the path written."""
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tris = list(_triangles(_iter_meshes(source)))
    if binary:
        with open(path, 'wb') as f:
            header = b'ModelForge binary STL'.ljust(80, b' ')
            f.write(header)
            f.write(struct.pack('<I', len(tris)))
            pack_tri = struct.Struct('<12fH')
            for (p, q, r) in tris:
                ux, uy, uz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
                vx, vy, vz = r[0] - p[0], r[1] - p[1], r[2] - p[2]
                nx = uy * vz - uz * vy
                ny = uz * vx - ux * vz
                nz = ux * vy - uy * vx
                length = (nx * nx + ny * ny + nz * nz) ** 0.5
                if length > 1e-12:
                    nx, ny, nz = nx / length, ny / length, nz / length
                else:
                    nx = ny = nz = 0.0
                f.write(pack_tri.pack(nx, ny, nz,
                                      p[0], p[1], p[2],
                                      q[0], q[1], q[2],
                                      r[0], r[1], r[2],
                                      0))
    else:
        with open(path, 'w', encoding='utf-8') as f:
            f.write('solid modelforge\n')
            for (p, q, r) in tris:
                ux, uy, uz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
                vx, vy, vz = r[0] - p[0], r[1] - p[1], r[2] - p[2]
                nx = uy * vz - uz * vy
                ny = uz * vx - ux * vz
                nz = ux * vy - uy * vx
                length = (nx * nx + ny * ny + nz * nz) ** 0.5
                if length > 1e-12:
                    nx, ny, nz = nx / length, ny / length, nz / length
                else:
                    nx = ny = nz = 0.0
                f.write('  facet normal %.6e %.6e %.6e\n' % (nx, ny, nz))
                f.write('    outer loop\n')
                for v in (p, q, r):
                    f.write('      vertex %.6e %.6e %.6e\n'
                            % (v[0], v[1], v[2]))
                f.write('    endloop\n')
                f.write('  endfacet\n')
            f.write('endsolid modelforge\n')
    return path
