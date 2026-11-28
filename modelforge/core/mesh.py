"""Mesh container and topology kernel (pure Python).

``Mesh`` stores a vertex list (mutable ``[x, y, z]`` lists) and a face
list (mutable index lists; triangles, quads and n-gons are all valid).
On top of the plain container this module implements the BMesh-style
tool-set AI agents need: transforms, welding, triangulation, normals,
extrude / inset / bevel / bridge / solidify, Catmull-Clark-style
subdivision and Laplacian smoothing.

All mutating helpers return ``self`` so calls can be chained; all
"modifier style" helpers (``extrude_region`` and friends) operate in
place as well.  Nothing here needs anything beyond the standard library.
"""

import math

__all__ = ['Mesh', 'merge_meshes']


def _as_vec3(value):
    return [float(value[0]), float(value[1]), float(value[2])]


def _as_face(value):
    return [int(v) for v in value]


class Mesh(object):
    """Triangle/quad/n-gon soup with a full editing tool-set."""

    def __init__(self, verts=None, faces=None, name='mesh', vertices=None):
        if verts is None:
            verts = vertices
        self.name = str(name)
        self.verts = []
        self.faces = []
        for v in (verts or ()):
            self.verts.append(_as_vec3(v))
        for f in (faces or ()):
            self.faces.append(_as_face(f))

    # -- compatibility alias ------------------------------------------------
    @property
    def vertices(self):
        """Alias of :attr:`verts` (kept for renderer/exporter code)."""
        return self.verts

    # -- constructors --------------------------------------------------------
    @classmethod
    def from_quads(cls, vertices, quads, name='mesh'):
        """Build a mesh from vertices plus quad index loops."""
        mesh = cls(vertices=vertices, name=name)
        for quad in quads:
            a, b, c, d = quad
            mesh.faces.append([a, b, c])
            mesh.faces.append([a, c, d])
        return mesh

    def copy(self):
        return Mesh([list(v) for v in self.verts],
                    [list(f) for f in self.faces], self.name)

    def transformed(self, location=(0, 0, 0), rotation=(0, 0, 0),
                    scale=(1, 1, 1), name=None):
        """Return a static copy with the TRS transform baked in."""
        from . import transforms
        verts = transforms.apply_transform(self.verts, rotation, location,
                                           scale)
        return Mesh([list(v) for v in verts], [list(f) for f in self.faces],
                    name or self.name)

    # -- queries -------------------------------------------------------------
    def vertex_count(self):
        return len(self.verts)

    def face_count(self):
        return len(self.faces)

    def __len__(self):
        return len(self.faces)

    def __repr__(self):
        return 'Mesh(name=%r, vertices=%d, faces=%d)' % (
            self.name, len(self.verts), len(self.faces))

    def bounds(self):
        """Return ``((minx, miny, minz), (maxx, maxy, maxz))``."""
        if not self.verts:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        xs = [v[0] for v in self.verts]
        ys = [v[1] for v in self.verts]
        zs = [v[2] for v in self.verts]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def bounding_box(self):
        """Alias of :meth:`bounds` (pair-of-corners form)."""
        return self.bounds()

    def center(self):
        """Bounding-box mid-point as ``(x, y, z)``."""
        (mnx, mny, mnz), (mxx, mxy, mxz) = self.bounds()
        return ((mnx + mxx) / 2.0, (mny + mxy) / 2.0, (mnz + mxz) / 2.0)

    def size(self):
        """Bounding-box extent as ``(sx, sy, sz)``."""
        (mnx, mny, mnz), (mxx, mxy, mxz) = self.bounds()
        return (mxx - mnx, mxy - mny, mxz - mnz)

    def get_edges(self):
        """Unique undirected edges as sorted ``(a, b)`` tuples."""
        edges = set()
        for face in self.faces:
            n = len(face)
            for i in range(n):
                a, b = face[i], face[(i + 1) % n]
                edges.add((a, b) if a < b else (b, a))
        return sorted(edges)

    def _edge_face_counts(self):
        counts = {}
        for face in self.faces:
            n = len(face)
            for i in range(n):
                a, b = face[i], face[(i + 1) % n]
                key = (a, b) if a < b else (b, a)
                counts[key] = counts.get(key, 0) + 1
        return counts

    def boundary_edges(self):
        """Edges used by exactly one face, as ``(a, b)`` tuples."""
        return [e for e, c in self._edge_face_counts().items() if c == 1]

    def is_manifold(self):
        """True when every undirected edge is shared by exactly 2 faces."""
        if not self.faces:
            return False
        return all(c == 2 for c in self._edge_face_counts().values())

    def triangulate(self):
        """Fan-triangulate every face; returns ``[(i, j, k), ...]``."""
        tris = []
        for face in self.faces:
            f = [int(v) for v in face]
            for i in range(1, len(f) - 1):
                tris.append((f[0], f[i], f[i + 1]))
        return tris

    # -- normals -------------------------------------------------------------
    def face_normals(self):
        """Unit normal per face (Newell's method; robust for n-gons)."""
        normals = []
        for face in self.faces:
            nx = ny = nz = 0.0
            n = len(face)
            for i in range(n):
                p = self.verts[face[i]]
                q = self.verts[face[(i + 1) % n]]
                nx += (p[1] - q[1]) * (p[2] + q[2])
                ny += (p[2] - q[2]) * (p[0] + q[0])
                nz += (p[0] - q[0]) * (p[1] + q[1])
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            if length < 1e-12:
                normals.append((0.0, 0.0, 0.0))
            else:
                normals.append((nx / length, ny / length, nz / length))
        return normals

    def vertex_normals(self):
        """Area-weighted unit normal per vertex (zero for isolated verts)."""
        acc = [[0.0, 0.0, 0.0] for _ in self.verts]
        for face in self.faces:
            # Newell normal (unnormalized magnitude == 2 * area)
            nx = ny = nz = 0.0
            n = len(face)
            for i in range(n):
                p = self.verts[face[i]]
                q = self.verts[face[(i + 1) % n]]
                nx += (p[1] - q[1]) * (p[2] + q[2])
                ny += (p[2] - q[2]) * (p[0] + q[0])
                nz += (p[0] - q[0]) * (p[1] + q[1])
            for vi in face:
                acc[vi][0] += nx
                acc[vi][1] += ny
                acc[vi][2] += nz
        normals = []
        for n in acc:
            length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
            if length < 1e-12:
                normals.append((0.0, 0.0, 0.0))
            else:
                normals.append((n[0] / length, n[1] / length, n[2] / length))
        return normals

    # -- transforms (in place, chainable) -------------------------------------
    def translate(self, dx, dy, dz):
        for v in self.verts:
            v[0] += dx
            v[1] += dy
            v[2] += dz
        return self

    def scale(self, sx, sy=None, sz=None):
        if sy is None and sz is None:
            sy = sz = sx
        for v in self.verts:
            v[0] *= sx
            v[1] *= sy
            v[2] *= sz
        return self

    def rotate_x(self, rad):
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        for v in self.verts:
            y, z = v[1], v[2]
            v[1] = cos_a * y - sin_a * z
            v[2] = sin_a * y + cos_a * z
        return self

    def rotate_y(self, rad):
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        for v in self.verts:
            x, z = v[0], v[2]
            v[0] = cos_a * x + sin_a * z
            v[2] = -sin_a * x + cos_a * z
        return self

    def rotate_z(self, rad):
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        for v in self.verts:
            x, y = v[0], v[1]
            v[0] = cos_a * x - sin_a * y
            v[1] = sin_a * x + cos_a * y
        return self

    def transform(self, m4, around_center=False):
        """Apply a 4x4 row-major matrix; optionally pivot about the centre."""
        if around_center:
            cx, cy, cz = self.center()
            self.translate(-cx, -cy, -cz)
        for v in self.verts:
            x, y, z = v[0], v[1], v[2]
            w = (m4[3][0] * x + m4[3][1] * y + m4[3][2] * z + m4[3][3])
            if abs(w) < 1e-12:
                w = 1.0
            v[0] = (m4[0][0] * x + m4[0][1] * y + m4[0][2] * z + m4[0][3]) / w
            v[1] = (m4[1][0] * x + m4[1][1] * y + m4[1][2] * z + m4[1][3]) / w
            v[2] = (m4[2][0] * x + m4[2][1] * y + m4[2][2] * z + m4[2][3]) / w
        if around_center:
            self.translate(cx, cy, cz)
        return self

    # -- merging -------------------------------------------------------------
    def concat(self, other):
        """Append every vertex/face of *other*; returns ``self``."""
        base = len(self.verts)
        for v in other.verts:
            self.verts.append([float(v[0]), float(v[1]), float(v[2])])
        for f in other.faces:
            self.faces.append([base + int(vi) for vi in f])
        return self

    def merge_vertices(self, eps=1e-6):
        """Weld vertices closer than *eps* (eps-grid hashing); drops dupes."""
        if eps <= 0:
            return self
        inv = 1.0 / eps
        remap = {}
        new_verts = []
        face_map = [0] * len(self.verts)
        for i, v in enumerate(self.verts):
            key = (int(round(v[0] * inv)), int(round(v[1] * inv)),
                   int(round(v[2] * inv)))
            if key in remap:
                face_map[i] = remap[key]
            else:
                new_index = len(new_verts)
                remap[key] = new_index
                face_map[i] = new_index
                new_verts.append(v)
        self.verts = new_verts
        seen = set()
        new_faces = []
        for face in self.faces:
            mapped = [face_map[int(vi)] for vi in face]
            unique = []
            for vi in mapped:
                if not unique or unique[-1] != vi:
                    unique.append(vi)
            if len(unique) > 1 and unique[0] == unique[-1]:
                unique.pop()
            if len(unique) < 3:
                continue
            key = tuple(sorted(set(unique)))
            if key in seen:
                continue
            seen.add(key)
            new_faces.append(unique)
        self.faces = new_faces
        return self

    # -- orientation ---------------------------------------------------------
    def flip_normals(self):
        for face in self.faces:
            face.reverse()
        return self

    def recalc_normals(self):
        """Globally orient the shell outward via the signed-volume heuristic."""
        volume = 0.0
        for (i, j, k) in self.triangulate():
            p, q, r = self.verts[i], self.verts[j], self.verts[k]
            volume += (
                p[0] * (q[1] * r[2] - q[2] * r[1])
                - p[1] * (q[0] * r[2] - q[2] * r[0])
                + p[2] * (q[0] * r[1] - q[1] * r[0])
            ) / 6.0
        if volume < 0.0:
            self.flip_normals()
        return self

    def delete_faces(self, indices):
        """Remove the faces whose indices appear in *indices*."""
        drop = set(int(i) for i in indices)
        self.faces = [f for i, f in enumerate(self.faces) if i not in drop]
        return self

    # -- topology tools --------------------------------------------------------
    def extrude_region(self, face_indices, offset=0.5):
        """Extrude the faces in *face_indices* along their average normal.

        The region is duplicated and pushed outward; the boundary of the
        region is bridged with new wall faces.  Returns ``self``.
        """
        region = set(int(i) for i in face_indices)
        if not region:
            return self
        normals = self.face_normals()
        sx = sy = sz = 0.0
        for i in region:
            n = normals[i]
            sx += n[0]
            sy += n[1]
            sz += n[2]
        length = math.sqrt(sx * sx + sy * sy + sz * sz)
        if length < 1e-12:
            direction = (0.0, 1.0, 0.0)
        else:
            direction = (sx / length, sy / length, sz / length)

        used = sorted({vi for i in region for vi in self.faces[i]})
        dup = {}
        for vi in used:
            v = self.verts[vi]
            dup[vi] = len(self.verts)
            self.verts.append([
                v[0] + direction[0] * offset,
                v[1] + direction[1] * offset,
                v[2] + direction[2] * offset,
            ])

        # count edges *within* the region to find the boundary
        edge_count = {}
        oriented = {}
        for i in region:
            face = self.faces[i]
            n = len(face)
            for k in range(n):
                a, b = face[k], face[(k + 1) % n]
                key = (a, b) if a < b else (b, a)
                edge_count[key] = edge_count.get(key, 0) + 1
                oriented[key] = (a, b)

        new_faces = []
        for i in region:
            new_faces.append([dup[vi] for vi in self.faces[i]])
        for key, count in edge_count.items():
            if count != 1:
                continue
            a, b = oriented[key]
            new_faces.append([a, b, dup[b]])
            new_faces.append([a, dup[b], dup[a]])
        for i in sorted(region, reverse=True):
            del self.faces[i]
        self.faces.extend(new_faces)
        return self

    def _inset_one(self, face, thickness):
        """Shrink one face toward its centroid; returns new inner face."""
        n = len(face)
        cx = sum(self.verts[vi][0] for vi in face) / n
        cy = sum(self.verts[vi][1] for vi in face) / n
        cz = sum(self.verts[vi][2] for vi in face) / n
        dists = [math.sqrt((self.verts[vi][0] - cx) ** 2 +
                           (self.verts[vi][1] - cy) ** 2 +
                           (self.verts[vi][2] - cz) ** 2) for vi in face]
        avg = sum(dists) / n
        ratio = 1.0 - min(0.95, max(0.01, thickness / avg if avg > 1e-9
                                    else 0.5))
        inner = []
        for vi in face:
            v = self.verts[vi]
            inner.append(len(self.verts))
            self.verts.append([
                cx + (v[0] - cx) * ratio,
                cy + (v[1] - cy) * ratio,
                cz + (v[2] - cz) * ratio,
            ])
        return inner

    def inset_faces(self, face_indices, thickness=0.2):
        """Inset the given faces toward their centroid and add side walls."""
        new_faces = []
        for i in face_indices:
            face = [int(vi) for vi in self.faces[i]]
            n = len(face)
            inner = self._inset_one(face, thickness)
            for k in range(n):
                a, b = face[k], face[(k + 1) % n]
                ia, ib = inner[k], inner[(k + 1) % n]
                new_faces.append([a, b, ib])
                new_faces.append([a, ib, ia])
            new_faces.append(list(inner))
        self.delete_faces(face_indices)
        self.faces.extend(new_faces)
        return self

    def bevel_faces(self, face_indices, width=0.1, depth=0.05):
        """Inset faces by *width*, then lift the inner face by *depth*."""
        normals = self.face_normals()
        before = len(self.faces)
        keep = [i for i in range(before) if i in set(
            int(x) for x in face_indices)]
        self.inset_faces(face_indices, width)
        # after inset_faces the inner faces are appended last, in order
        inserted_start = len(self.faces) - len(keep)
        for k, i in enumerate(keep):
            inner_face = self.faces[inserted_start + k]
            n = normals[i]
            for vi in inner_face:
                v = self.verts[vi]
                v[0] += n[0] * depth
                v[1] += n[1] * depth
                v[2] += n[2] * depth
        return self

    def bridge(self, loop_a, loop_b):
        """Connect two ordered vertex loops with a quad strip (as tris)."""
        a = [int(vi) for vi in loop_a]
        b = [int(vi) for vi in loop_b]

        def resample(loop, count):
            n = len(loop)
            if n == count:
                return list(loop)
            out = []
            for i in range(count):
                t = i * n / float(count)
                i0 = int(math.floor(t)) % n
                i1 = (i0 + 1) % n
                frac = t - math.floor(t)
                p = self.verts[loop[i0]]
                q = self.verts[loop[i1]]
                out.append(len(self.verts))
                self.verts.append([
                    p[0] + (q[0] - p[0]) * frac,
                    p[1] + (q[1] - p[1]) * frac,
                    p[2] + (q[2] - p[2]) * frac,
                ])
            return out

        count = max(len(a), len(b))
        if count < 2:
            return self
        a = resample(a, count)
        b = resample(b, count)
        for i in range(count):
            j = (i + 1) % count
            self.faces.append([a[i], a[j], b[j]])
            self.faces.append([a[i], b[j], b[i]])
        return self

    def solidify(self, thickness=0.1):
        """Shell the surface: inner copy offset along vertex normals."""
        normals = self.vertex_normals()
        base = len(self.verts)
        for v, n in zip(self.verts, normals):
            self.verts.append([
                v[0] - n[0] * thickness,
                v[1] - n[1] * thickness,
                v[2] - n[2] * thickness,
            ])
        inner_faces = []
        for face in self.faces:
            inner_faces.append([base + vi for vi in reversed(face)])

        # oriented boundary edges of the *outer* shell
        oriented = {}
        counts = {}
        for face in self.faces:
            n = len(face)
            for k in range(n):
                a, b = face[k], face[(k + 1) % n]
                key = (a, b) if a < b else (b, a)
                counts[key] = counts.get(key, 0) + 1
                oriented[key] = (a, b)
        walls = []
        for key, count in counts.items():
            if count != 1:
                continue
            a, b = oriented[key]
            walls.append([a, b, base + b])
            walls.append([a, base + b, base + a])
        self.faces.extend(inner_faces)
        self.faces.extend(walls)
        return self

    def subdivide(self, levels=1):
        """Midpoint-subdivide triangles (1 -> 4); n-gons become fans+quads."""
        for _ in range(max(0, int(levels))):
            self._subdivide_once()
        return self

    def _subdivide_once(self):
        midpoint = {}

        def mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key in midpoint:
                return midpoint[key]
            p, q = self.verts[a], self.verts[b]
            index = len(self.verts)
            self.verts.append([
                (p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0,
                (p[2] + q[2]) / 2.0])
            midpoint[key] = index
            return index

        new_faces = []
        for face in self.faces:
            k = len(face)
            if k == 3:
                a, b, c = face
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                new_faces.append([a, ab, ca])
                new_faces.append([ab, b, bc])
                new_faces.append([ca, bc, c])
                new_faces.append([ab, bc, ca])
            else:
                # n-gon: ring midpoints + centre -> quads
                mids = [mid(face[i], face[(i + 1) % k]) for i in range(k)]
                centre = len(self.verts)
                cx = sum(self.verts[vi][0] for vi in face) / k
                cy = sum(self.verts[vi][1] for vi in face) / k
                cz = sum(self.verts[vi][2] for vi in face) / k
                self.verts.append([cx, cy, cz])
                for i in range(k):
                    new_faces.append([face[i], mids[i], mids[(i + 1) % k],
                                      centre])
        self.faces = new_faces
        return self

    def smooth(self, iterations=1, factor=0.5):
        """Laplacian smoothing: pull each vertex toward its edge neighbours."""
        factor = float(factor)
        for _ in range(max(0, int(iterations))):
            adjacency = {}
            for face in self.faces:
                n = len(face)
                for i in range(n):
                    a, b = face[i], face[(i + 1) % n]
                    adjacency.setdefault(a, set()).add(b)
                    adjacency.setdefault(b, set()).add(a)
            new_verts = []
            for i, v in enumerate(self.verts):
                neighbours = adjacency.get(i)
                if not neighbours:
                    new_verts.append(v)
                    continue
                ax = sum(self.verts[j][0] for j in neighbours) / len(neighbours)
                ay = sum(self.verts[j][1] for j in neighbours) / len(neighbours)
                az = sum(self.verts[j][2] for j in neighbours) / len(neighbours)
                new_verts.append([
                    v[0] + (ax - v[0]) * factor,
                    v[1] + (ay - v[1]) * factor,
                    v[2] + (az - v[2]) * factor,
                ])
            self.verts = new_verts
        return self


def merge_meshes(meshes):
    """Concatenate *meshes* into one new :class:`Mesh` (inputs untouched)."""
    out = Mesh(name='merged')
    for mesh in meshes:
        out.concat(mesh)
    return out
