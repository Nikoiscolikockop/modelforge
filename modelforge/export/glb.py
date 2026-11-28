"""glTF 2.0 binary exporter (.glb).

Writes a spec-compliant glTF 2.0 asset: JSON chunk + binary chunk, one
mesh primitive per scene object (positions + normals + indices), nodes
with TRS (rotation as quaternion), and ``pbrMetallicRoughness`` materials
derived from each object's display color.
"""

import json
import math
import os
import struct

from ..core.material import parse_color
from ..core.scene import Object, Scene

__all__ = ['export_glb']

_GLTF_MAGIC = 0x46546C67  # 'glTF'
_CHUNK_JSON = 0x4E4F534A  # 'JSON'
_CHUNK_BIN = 0x004E4942   # 'BIN\x00'


def _iter_objects(source):
    if isinstance(source, Scene):
        for obj in source.objects.values():
            yield obj
    elif isinstance(source, Object):
        yield source
    else:
        from ..core.mesh import Mesh
        if isinstance(source, Mesh):
            yield Object(name='mesh', mesh=source)
        else:
            raise TypeError('export_glb accepts Scene, Object or Mesh, '
                            'got %r' % (type(source).__name__,))


def _euler_to_quat(rx, ry, rz):
    """XYZ-order euler (radians) -> quaternion (x, y, z, w) for R=Rz*Ry*Rx.

    Matches ``transforms.rotation_matrix`` (R = Rz * Ry * Rx), which is the
    world matrix used by every ModelForge renderer/exporter.
    """
    cx, sx = math.cos(rx / 2.0), math.sin(rx / 2.0)
    cy, sy = math.cos(ry / 2.0), math.sin(ry / 2.0)
    cz, sz = math.cos(rz / 2.0), math.sin(rz / 2.0)
    qx = sx * cy * cz - cx * sy * sz
    qy = cx * sy * cz + sx * cy * sz
    qz = cx * cy * sz - sx * sy * cz
    qw = cx * cy * cz + sx * sy * sz
    return (qx, qy, qz, qw)


def export_glb(source, path):
    """Write *source* as a glTF 2.0 binary (.glb).  Returns the path."""
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    bin_buffer = bytearray()
    buffer_views = []
    accessors = []
    meshes = []
    nodes = []
    materials = []
    nodes_to_scene = []

    for obj in _iter_objects(source):
        if obj.mesh is None:
            continue
        mesh = obj.evaluated()
        verts = mesh.verts
        if not verts or not mesh.faces:
            continue
        tris = mesh.triangulate()
        if not tris:
            continue
        normals = mesh.vertex_normals()

        pos_bytes = b''.join(struct.pack('<3f', v[0], v[1], v[2])
                             for v in verts)
        norm_bytes = b''.join(struct.pack('<3f', n[0], n[1], n[2])
                              for n in normals)
        idx_bytes = b''.join(struct.pack('<3I', *tri) for tri in tris)

        min_x = min(v[0] for v in verts)
        min_y = min(v[1] for v in verts)
        min_z = min(v[2] for v in verts)
        max_x = max(v[0] for v in verts)
        max_y = max(v[1] for v in verts)
        max_z = max(v[2] for v in verts)

        def add_view(data, target):
            padding = (4 - len(bin_buffer) % 4) % 4
            bin_buffer.extend(b'\x00' * padding)
            offset = len(bin_buffer)
            bin_buffer.extend(data)
            buffer_views.append({
                'buffer': 0,
                'byteOffset': offset,
                'byteLength': len(data),
                'target': target,
            })
            return len(buffer_views) - 1

        pos_view = add_view(pos_bytes, 34962)  # ARRAY_BUFFER
        norm_view = add_view(norm_bytes, 34962)
        idx_view = add_view(idx_bytes, 34963)  # ELEMENT_ARRAY_BUFFER

        accessors.append({
            'bufferView': pos_view,
            'componentType': 5126,  # FLOAT
            'count': len(verts),
            'type': 'VEC3',
            'min': [min_x, min_y, min_z],
            'max': [max_x, max_y, max_z],
        })
        pos_accessor = len(accessors) - 1
        accessors.append({
            'bufferView': norm_view,
            'componentType': 5126,
            'count': len(normals),
            'type': 'VEC3',
        })
        norm_accessor = len(accessors) - 1
        accessors.append({
            'bufferView': idx_view,
            'componentType': 5125,  # UNSIGNED_INT
            'count': len(tris) * 3,
            'type': 'SCALAR',
        })
        idx_accessor = len(accessors) - 1

        rgb = parse_color(getattr(obj, 'color', None), (0.64, 0.64, 0.64))
        materials.append({
            'name': 'mat_%s' % obj.name,
            'pbrMetallicRoughness': {
                'baseColorFactor': [rgb[0], rgb[1], rgb[2], 1.0],
                'metallicFactor': 0.0,
                'roughnessFactor': 0.7,
            },
        })
        material_index = len(materials) - 1

        meshes.append({
            'name': obj.name,
            'primitives': [{
                'attributes': {'POSITION': pos_accessor,
                               'NORMAL': norm_accessor},
                'indices': idx_accessor,
                'material': material_index,
                'mode': 4,  # TRIANGLES
            }],
        })

        quat = _euler_to_quat(obj.rotation[0], obj.rotation[1],
                              obj.rotation[2])
        nodes.append({
            'name': obj.name,
            'mesh': len(meshes) - 1,
            'translation': [obj.location[0], obj.location[1],
                            obj.location[2]],
            'rotation': [quat[0], quat[1], quat[2], quat[3]],
            'scale': [obj.scale[0], obj.scale[1], obj.scale[2]],
        })
        nodes_to_scene.append(len(nodes) - 1)

    if not meshes:
        raise ValueError('nothing to export: no visible mesh objects')

    gltf = {
        'asset': {'version': '2.0',
                  'generator': 'ModelForge glb exporter'},
        'scene': 0,
        'scenes': [{'name': 'Scene', 'nodes': nodes_to_scene}],
        'nodes': nodes,
        'meshes': meshes,
        'materials': materials,
        'buffers': [{'byteLength': len(bin_buffer)}],
        'bufferViews': buffer_views,
        'accessors': accessors,
    }

    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_padding = (4 - len(json_bytes) % 4) % 4
    json_bytes += b' ' * json_padding
    bin_padding = (4 - len(bin_buffer) % 4) % 4
    bin_buffer.extend(b'\x00' * bin_padding)

    total = (12
             + 8 + len(json_bytes)
             + 8 + len(bin_buffer))
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', _GLTF_MAGIC, 2, total))
        f.write(struct.pack('<II', len(json_bytes), _CHUNK_JSON))
        f.write(json_bytes)
        f.write(struct.pack('<II', len(bin_buffer), _CHUNK_BIN))
        f.write(bytes(bin_buffer))
    return path
