"""RX3 container package (ModelForge game-ready asset bundle).

An :class:`RX3Package` collects materials, textures (as uncompressed BGRA8
DDS payloads) and meshes, and serializes them into a single compact binary
``.rx3`` file, or extracts them back to plain ``.obj`` / ``.dds`` / ``.xml``
files.  Everything here is pure standard library plus the ModelForge core.

File layout (all integers little-endian unless noted)::

    b'RX3F'                      magic
    u16 version (=1)
    u16 flags  (=0)
    blocks:  u32 BIG-ENDIAN payload_len + 4-byte tag + payload
             tags: b'MANI' (utf-8 XML manifest)
                   b'MATS' (concatenated material records)
                   b'MESH' (concatenated mesh records)
                   b'TEXS' (concatenated texture records)

Material record:  u16 name_len + name(utf-8) + 4*f32 rgba + f32 roughness
                  + f32 metalness
Mesh record:      u16 name_len + name(utf-8) + u32 vert_count + per vertex
                  3*f32 position + 3*f32 normal + 2*f32 uv + u32 index_count
                  + index_count * u32
Texture record:   u16 name_len + name(utf-8) + u32 width + u32 height
                  + u8 format(0 = BGRA8) + u32 dds_len + dds bytes
"""

import math
import os
import struct
import xml.etree.ElementTree as ET

from modelforge.core.mesh import Mesh
from modelforge.export.obj import export_obj

from .dds import dds_bytes_from_rows

_MAGIC = b'RX3F'
_VERSION = 1
_TAG_MANI = b'MANI'
_TAG_MATS = b'MATS'
_TAG_MESH = b'MESH'
_TAG_TEXS = b'TEXS'
_U16 = struct.Struct('<H')
_U32 = struct.Struct('<I')
_U32_BE = struct.Struct('>I')
_U8 = struct.Struct('<B')
_VERT = struct.Struct('<3f3f2f')
_RGBA = struct.Struct('<4f')
_PROP = struct.Struct('<2f')


def _hex_color_to_rgb255(color):
    """Parse ``'#rrggbb'`` (or ``'rgb'``) into an ``(r, g, b)`` int triple."""
    s = str(color).strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError('Invalid hex color: %r' % (color,))
    try:
        n = int(s, 16)
    except ValueError:
        raise ValueError('Invalid hex color: %r' % (color,))
    return ((n >> 16) & 255, (n >> 8) & 255, n & 255)


def _color_to_rgba01(color):
    """Normalize a color spec to an ``(r, g, b, a)`` float tuple in 0..1.

    Accepts ``'#rrggbb'`` strings or tuples/lists of 3-4 numbers.  Numeric
    components greater than 1.0 are interpreted as 0..255 and rescaled.
    """
    if isinstance(color, str):
        rgb = _hex_color_to_rgb255(color)
        vals = [c / 255.0 for c in rgb]
    elif isinstance(color, (tuple, list)):
        vals = [float(c) for c in color]
        if len(vals) < 3 or len(vals) > 4:
            raise ValueError('Color tuple must have 3 or 4 components: %r'
                             % (color,))
        if any(v > 1.0 for v in vals[:3]):
            vals = [v / 255.0 for v in vals]
    else:
        raise ValueError('Unsupported color spec: %r' % (color,))
    if len(vals) == 3:
        vals.append(1.0)
    return tuple(min(1.0, max(0.0, v)) for v in vals)


def _mesh_verts(mesh):
    """Vertex list of a mesh (supports ``verts`` and ``vertices``)."""
    verts = getattr(mesh, 'verts', None)
    if verts is None:
        verts = getattr(mesh, 'vertices', [])
    return verts


def _mesh_triangles(mesh):
    """Triangle index triples (``triangulate()`` or fan of ``faces``)."""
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


def _vertex_normals(mesh):
    """Per-vertex normals as ``(nx, ny, nz)`` tuples.

    Uses ``mesh.vertex_normals()`` when available; otherwise accumulates
    area-weighted face normals (cross products) and normalizes.
    """
    method = getattr(mesh, 'vertex_normals', None)
    if callable(method):
        normals = method()
        return [(float(n[0]), float(n[1]), float(n[2])) for n in normals]
    verts = _mesh_verts(mesh)
    acc = [[0.0, 0.0, 0.0] for _ in verts]
    for (i, j, k) in _mesh_triangles(mesh):
        vi, vj, vk = verts[i], verts[j], verts[k]
        ux, uy, uz = vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2]
        wx, wy, wz = vk[0] - vi[0], vk[1] - vi[1], vk[2] - vi[2]
        nx, ny, nz = (uy * wz - uz * wy, uz * wx - ux * wz,
                      ux * wy - uy * wx)
        for idx in (i, j, k):
            acc[idx][0] += nx
            acc[idx][1] += ny
            acc[idx][2] += nz
    out = []
    for n in acc:
        length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        if length < 1e-12:
            out.append((0.0, 1.0, 0.0))
        else:
            out.append((n[0] / length, n[1] / length, n[2] / length))
    return out


def _make_mesh(verts, faces, name='mesh'):
    """Build a core Mesh, tolerating ``vertices``/``verts`` constructors."""
    try:
        return Mesh(vertices=verts, faces=faces, name=name)
    except TypeError:
        return Mesh(verts=verts, faces=faces, name=name)


def _unpack_bbox(bbox):
    """Return ``(min_x, min_y, min_z, max_x, max_y, max_z)`` for a mesh
    bounding box, accepting either a (min, max) pair or a flat 6-tuple."""
    try:
        lo, hi = bbox
        if len(lo) == 3 and len(hi) == 3:
            return (float(lo[0]), float(lo[1]), float(lo[2]),
                    float(hi[0]), float(hi[1]), float(hi[2]))
    except (TypeError, ValueError):
        pass
    vals = [float(v) for v in bbox]
    if len(vals) != 6:
        raise ValueError('Unexpected bounding box shape: %r' % (bbox,))
    return tuple(vals)


def _planar_top_down_uv(mesh):
    """Default UVs: planar top-down projection, ``u = x/sx + 0.5``,
    ``v = z/sz + 0.5`` where ``sx``/``sz`` are the bounding-box sizes."""
    sx, _, sz = _bbox_sizes(mesh)
    uv = []
    for v in _mesh_verts(mesh):
        uv.append((float(v[0]) / sx + 0.5, float(v[2]) / sz + 0.5))
    return uv


def _normalize_uv(uv, vert_count):
    """Normalize a uv spec into a per-vertex ``[(u, v), ...]`` list.

    Accepts either a list of ``(u, v)`` pairs (one per vertex) or a flat
    ``[u0, v0, u1, v1, ...]`` list with exactly ``2 * vert_count`` numbers.
    """
    if len(uv) == vert_count and all(
            isinstance(p, (tuple, list)) and len(p) == 2 for p in uv):
        return [(float(p[0]), float(p[1])) for p in uv]
    flat = []
    for p in uv:
        if isinstance(p, (tuple, list)) and len(p) == 2:
            flat.extend((float(p[0]), float(p[1])))
        elif isinstance(p, (int, float)):
            flat.append(float(p))
        else:
            raise ValueError('Bad uv entry: %r' % (p,))
    if len(flat) == 2 * vert_count:
        return [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]
    raise ValueError('uv must provide 2 values per vertex (%d vertices, '
                     'got %d values)' % (vert_count, len(flat)))


def _bbox_sizes(mesh):
    bbox_method = getattr(mesh, 'bounding_box', None)
    if callable(bbox_method):
        bbox = bbox_method()
    else:
        bbox = mesh.bounds()
    min_x, _min_y, min_z, max_x, _max_y, max_z = _unpack_bbox(bbox)
    sx = max_x - min_x
    sz = max_z - min_z
    if sx == 0:
        sx = 1.0
    if sz == 0:
        sz = 1.0
    return sx, sz, sz


def _safe_filename(name):
    out = []
    for ch in str(name):
        if ch.isalnum() or ch in ('-', '_', '.'):
            out.append(ch)
        else:
            out.append('_')
    return ''.join(out) or 'asset'


def _fnum(value):
    """Manifest-safe float text (locale independent)."""
    return '%.6g' % float(value)


class RX3Package(object):
    """Ordered registries of materials, textures and meshes + binary IO."""

    def __init__(self, name='Asset'):
        self.name = str(name)
        self.materials = {}      # name -> {'rgba': (r,g,b,a), 'roughness': f, 'metalness': f}
        self.textures = {}       # name -> (width, height, dds_bytes)
        self.meshes = {}         # name -> modelforge.core.mesh.Mesh
        self.mesh_uv = {}        # name -> list[(u, v)]
        self.mesh_materials = {}  # name -> material name or None
        self.manifest_xml = ''

    # ------------------------------------------------------------------
    # population
    # ------------------------------------------------------------------
    def add_material(self, name, base_color='#ffffff', roughness=0.7,
                     metalness=0.0):
        """Register a material.  ``base_color`` is a hex string or tuple."""
        rgba = _color_to_rgba01(base_color)
        self.materials[str(name)] = {
            'rgba': rgba,
            'roughness': float(roughness),
            'metalness': float(metalness),
        }
        return self

    def add_mesh(self, name, mesh, material=None, uv=None):
        """Register a mesh (a :class:`modelforge.core.mesh.Mesh`).

        ``uv`` may be ``None`` (planar top-down projection from the bounding
        box), a per-vertex list of ``(u, v)`` pairs, or a flat ``[u0, v0, u1,
        v1, ...]`` list.  ``material`` references a previously/any registered
        material name (stored in the manifest).
        """
        name = str(name)
        verts = _mesh_verts(mesh)
        if uv is None:
            uv_pairs = _planar_top_down_uv(mesh)
        else:
            uv_pairs = _normalize_uv(uv, len(verts))
        self.meshes[name] = mesh
        self.mesh_uv[name] = uv_pairs
        self.mesh_materials[name] = str(material) if material else None
        return self

    def add_texture(self, name, rows, width, height):
        """Register a texture from top-down ``(r,g,b[,a])`` rows.

        The rows are converted to an uncompressed BGRA8 DDS payload via
        :func:`modelforge.rx3.dds.dds_bytes_from_rows`.
        """
        dds = dds_bytes_from_rows(int(width), int(height), rows)
        return self.add_texture_dds(name, dds, width, height)

    def add_texture_dds(self, name, dds_bytes, width, height):
        """Register a texture from pre-built DDS bytes."""
        self.textures[str(name)] = (int(width), int(height), bytes(dds_bytes))
        return self

    # ------------------------------------------------------------------
    # manifest
    # ------------------------------------------------------------------
    def build_manifest_xml(self):
        """Build the ``MANI`` utf-8 XML manifest for the current registries."""
        root = ET.Element('rx3_manifest', {'name': self.name})
        mats = ET.SubElement(root, 'materials')
        for name, mat in self.materials.items():
            r, g, b, a = mat['rgba']
            ET.SubElement(mats, 'material', {
                'name': name,
                'roughness': _fnum(mat['roughness']),
                'metalness': _fnum(mat['metalness']),
                'r': _fnum(r),
                'g': _fnum(g),
                'b': _fnum(b),
                'a': _fnum(a) if a != 1.0 else '1.0',
            })
        texs = ET.SubElement(root, 'textures')
        for name, (w, h, _dds) in self.textures.items():
            ET.SubElement(texs, 'texture', {
                'name': name,
                'width': str(w),
                'height': str(h),
                'format': 'bgra8',
            })
        meshes_el = ET.SubElement(root, 'meshes')
        for name in self.meshes:
            attrs = {'name': name}
            mat = self.mesh_materials.get(name)
            if mat:
                attrs['material'] = mat
            ET.SubElement(meshes_el, 'mesh', attrs)
        return ET.tostring(root, encoding='unicode')

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def _materials_payload(self):
        chunks = []
        for name, mat in self.materials.items():
            nb = name.encode('utf-8')
            chunk = _U16.pack(len(nb)) + nb
            chunk += _RGBA.pack(*mat['rgba'])
            chunk += _PROP.pack(mat['roughness'], mat['metalness'])
            chunks.append(chunk)
        return b''.join(chunks)

    def _meshes_payload(self):
        chunks = []
        for name, mesh in self.meshes.items():
            nb = name.encode('utf-8')
            chunk = _U16.pack(len(nb)) + nb
            verts = _mesh_verts(mesh)
            normals = _vertex_normals(mesh)
            uvs = self.mesh_uv.get(name) or _planar_top_down_uv(mesh)
            chunk += _U32.pack(len(verts))
            for i, v in enumerate(verts):
                n = normals[i] if i < len(normals) else (0.0, 1.0, 0.0)
                u, w = uvs[i] if i < len(uvs) else (0.0, 0.0)
                chunk += _VERT.pack(float(v[0]), float(v[1]), float(v[2]),
                                    float(n[0]), float(n[1]), float(n[2]),
                                    float(u), float(w))
            tris = _mesh_triangles(mesh)
            indices = []
            for tri in tris:
                indices.extend(int(t) for t in tri)
            chunk += _U32.pack(len(indices))
            if indices:
                chunk += struct.pack('<%dI' % len(indices), *indices)
            chunks.append(chunk)
        return b''.join(chunks)

    def _textures_payload(self):
        chunks = []
        for name, (w, h, dds) in self.textures.items():
            nb = name.encode('utf-8')
            chunk = _U16.pack(len(nb)) + nb
            chunk += _U32.pack(w) + _U32.pack(h)
            chunk += _U8.pack(0)  # format 0 = BGRA8
            chunk += _U32.pack(len(dds)) + dds
            chunks.append(chunk)
        return b''.join(chunks)

    def save(self, path):
        """Serialize this package to ``path``.  Returns ``path``."""
        blocks = [(_TAG_MANI, self.build_manifest_xml().encode('utf-8'))]
        if self.materials:
            blocks.append((_TAG_MATS, self._materials_payload()))
        if self.meshes:
            blocks.append((_TAG_MESH, self._meshes_payload()))
        if self.textures:
            blocks.append((_TAG_TEXS, self._textures_payload()))
        out = bytearray()
        out += _MAGIC
        out += struct.pack('<HH', _VERSION, 0)
        for tag, payload in blocks:
            out += _U32_BE.pack(len(payload))
            out += tag
            out += payload
        with open(path, 'wb') as f:
            f.write(bytes(out))
        return path

    # ------------------------------------------------------------------
    # deserialization
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path):
        """Load an ``.rx3`` file written by :meth:`save`.

        Returns an :class:`RX3Package` whose ``meshes`` dict holds real
        :class:`modelforge.core.mesh.Mesh` objects (faces re-triangulated
        from the flat index buffer), ``textures`` maps name -> ``(w, h,
        dds_bytes)``, ``materials`` maps name -> property dict, and
        ``manifest_xml`` holds the manifest string.  Raises ``ValueError``
        on bad magic or truncated blocks.
        """
        with open(path, 'rb') as f:
            data = f.read()
        if len(data) < 8 or data[:4] != _MAGIC:
            raise ValueError('Not a ModelForge RX3 file: bad magic')
        version, flags = struct.unpack_from('<HH', data, 4)
        if version != _VERSION:
            raise ValueError('Unsupported RX3 version %d' % version)
        pkg = cls(name='Asset')
        pkg._rx3_flags = flags
        offset = 8
        while offset < len(data):
            if offset + 8 > len(data):
                raise ValueError('Truncated RX3 block header')
            (plen,) = _U32_BE.unpack_from(data, offset)
            offset += 4
            tag = data[offset:offset + 4]
            offset += 4
            if len(tag) != 4:
                raise ValueError('Truncated RX3 block tag')
            if offset + plen > len(data):
                raise ValueError('Truncated RX3 block payload (tag %r, '
                                 'declared %d bytes)' % (tag, plen))
            payload = data[offset:offset + plen]
            offset += plen
            if tag == _TAG_MANI:
                pkg.manifest_xml = payload.decode('utf-8')
            elif tag == _TAG_MATS:
                pkg._load_materials_payload(payload)
            elif tag == _TAG_MESH:
                pkg._load_meshes_payload(payload)
            elif tag == _TAG_TEXS:
                pkg._load_textures_payload(payload)
            # Unknown tags are skipped for forward compatibility.
        pkg._apply_manifest_links()
        return pkg

    def _load_materials_payload(self, payload):
        off = 0
        total = len(payload)
        while off < total:
            if off + 2 > total:
                raise ValueError('Truncated MATS record')
            (nl,) = _U16.unpack_from(payload, off)
            off += 2
            if off + nl + 24 > total:
                raise ValueError('Truncated MATS record')
            name = payload[off:off + nl].decode('utf-8')
            off += nl
            r, g, b, a = _RGBA.unpack_from(payload, off)
            off += 16
            rough, metal = _PROP.unpack_from(payload, off)
            off += 8
            self.materials[name] = {
                'rgba': (r, g, b, a),
                'roughness': rough,
                'metalness': metal,
            }

    def _load_meshes_payload(self, payload):
        off = 0
        total = len(payload)
        while off < total:
            if off + 2 > total:
                raise ValueError('Truncated MESH record')
            (nl,) = _U16.unpack_from(payload, off)
            off += 2
            if off + nl + 4 > total:
                raise ValueError('Truncated MESH record')
            name = payload[off:off + nl].decode('utf-8')
            off += nl
            (vert_count,) = _U32.unpack_from(payload, off)
            off += 4
            verts = []
            uvs = []
            for _i in range(vert_count):
                if off + _VERT.size > total:
                    raise ValueError('Truncated MESH vertex data')
                x, y, z, nx, ny, nz, u, v = _VERT.unpack_from(payload, off)
                off += _VERT.size
                verts.append([x, y, z])
                uvs.append((u, v))
            if off + 4 > total:
                raise ValueError('Truncated MESH index count')
            (index_count,) = _U32.unpack_from(payload, off)
            off += 4
            if off + 4 * index_count > total:
                raise ValueError('Truncated MESH indices')
            if index_count:
                indices = struct.unpack_from('<%dI' % index_count, payload,
                                             off)
            else:
                indices = ()
            off += 4 * index_count
            faces = [list(indices[i:i + 3])
                     for i in range(0, len(indices) - len(indices) % 3, 3)]
            mesh = _make_mesh(verts, faces, name=name)
            self.meshes[name] = mesh
            self.mesh_uv[name] = uvs
            self.mesh_materials.setdefault(name, None)

    def _load_textures_payload(self, payload):
        off = 0
        total = len(payload)
        while off < total:
            if off + 2 > total:
                raise ValueError('Truncated TEXS record')
            (nl,) = _U16.unpack_from(payload, off)
            off += 2
            if off + nl + 13 > total:
                raise ValueError('Truncated TEXS record')
            name = payload[off:off + nl].decode('utf-8')
            off += nl
            w, h = struct.unpack_from('<2I', payload, off)
            off += 8
            (fmt,) = _U8.unpack_from(payload, off)
            off += 1
            (dds_len,) = _U32.unpack_from(payload, off)
            off += 4
            if off + dds_len > total:
                raise ValueError('Truncated TEXS dds payload')
            dds = payload[off:off + dds_len]
            off += dds_len
            if fmt != 0:
                raise ValueError('Unsupported texture format %d for %r'
                                 % (fmt, name))
            self.textures[name] = (w, h, dds)

    def _apply_manifest_links(self):
        if not self.manifest_xml:
            return
        try:
            root = ET.fromstring(self.manifest_xml)
        except ET.ParseError:
            return
        pkg_name = root.get('name')
        if pkg_name:
            self.name = pkg_name
        for mesh_el in root.findall('./meshes/mesh'):
            mname = mesh_el.get('name')
            if mname in self.meshes:
                self.mesh_materials[mname] = mesh_el.get('material')

    # ------------------------------------------------------------------
    # extraction
    # ------------------------------------------------------------------
    def export_extract(self, dirpath):
        """Write manifest.xml, one ``.dds`` per texture and one ``.obj`` per
        mesh into ``dirpath``.  Returns the list of written paths."""
        os.makedirs(dirpath, exist_ok=True)
        paths = []
        manifest = self.manifest_xml or self.build_manifest_xml()
        manifest_path = os.path.join(dirpath, 'manifest.xml')
        with open(manifest_path, 'w', encoding='utf-8') as f:
            f.write(manifest)
            f.write('\n')
        paths.append(manifest_path)
        for name, (_w, _h, dds) in self.textures.items():
            tex_path = os.path.join(dirpath, _safe_filename(name) + '.dds')
            with open(tex_path, 'wb') as f:
                f.write(dds)
            paths.append(tex_path)
        for name, mesh in self.meshes.items():
            obj_path = os.path.join(dirpath, _safe_filename(name) + '.obj')
            export_obj(mesh, obj_path, mtl=True)
            paths.append(obj_path)
        return paths
