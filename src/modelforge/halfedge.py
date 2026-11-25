"""Half-edge (BMesh-style) topological mesh kernel.

This is the heart of ModelForge: a full Euler topology with vertices, edges
(running a list of their half-edge ``Loop`` uses), faces and per-corner loops
(so UVs / vertex colors are stored per face corner, like Blender).

Conventions
-----------
* Faces are polygons of any size (tri/quads/ngons), stored CCW around their
  outward normal (right-handed, Z-up world).
* ``Loop`` is a half-edge: ``(v, e, f, next, prev)``; ``e.loops`` lists every
  use of the edge (length <= 2 on manifold meshes).
* Structural edits call :meth:`Mesh._touch` to invalidate position caches.

The kernel is intentionally introspectable and debugger-friendly: topology
lives in plain Python objects, while bulk numeric work (normals, welding,
raycasts, exports) goes through NumPy and the optional native kernels.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .mathutils import EPS, newell_normal, normalize, polygon_area, transform_points


class MeshError(ValueError):
    """Raised for invalid mesh construction requests."""


class Vert:
    __slots__ = ("co", "index", "edges", "smooth", "data")

    def __init__(self, co: Sequence[float], index: int) -> None:
        self.co = np.asarray(co, dtype=np.float64)
        self.index = index
        self.edges: List["Edge"] = []
        self.smooth = True
        self.data: dict = {}

    @property
    def faces(self) -> List["Face"]:
        seen = []
        for e in self.edges:
            for l in e.loops:
                if l.f is not None and l.f not in seen:
                    seen.append(l.f)
        return seen

    def linked_edges(self) -> List["Edge"]:
        return list(self.edges)

    @property
    def is_boundary(self) -> bool:
        return any(len(e.loops) == 1 for e in self.edges)

    def neighbors(self) -> List["Vert"]:
        out = []
        for e in self.edges:
            o = e.other_vert(self)
            if o is not None and o not in out:
                out.append(o)
        return out

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Vert {self.index} {np.round(self.co, 4).tolist()}>"


class Edge:
    __slots__ = ("v0", "v1", "loops", "crease", "sharp", "seam", "data")

    def __init__(self, v0: Vert, v1: Vert) -> None:
        self.v0 = v0
        self.v1 = v1
        self.loops: List["Loop"] = []
        self.crease = 0.0
        self.sharp = False
        self.seam = False
        self.data: dict = {}

    @property
    def verts(self) -> Tuple[Vert, Vert]:
        return (self.v0, self.v1)

    def other_vert(self, v: Vert) -> Optional[Vert]:
        if v is self.v0:
            return self.v1
        if v is self.v1:
            return self.v0
        return None

    @property
    def faces(self) -> List["Face"]:
        return [l.f for l in self.loops if l.f is not None]

    @property
    def is_boundary(self) -> bool:
        return len(self.loops) == 1

    @property
    def is_wire(self) -> bool:
        return len(self.loops) == 0

    @property
    def is_manifold(self) -> bool:
        return len(self.loops) <= 2

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.v1.co - self.v0.co))

    def midpoint(self) -> np.ndarray:
        return (self.v0.co + self.v1.co) * 0.5

    def direction_from(self, v: Vert) -> np.ndarray:
        """Unit direction pointing away from ``v`` along this edge."""
        o = self.other_vert(v)
        d = o.co - v.co
        n = float(np.linalg.norm(d))
        return d / n if n > EPS else np.zeros(3)

    def key(self) -> Tuple[int, int]:
        return (min(self.v0.index, self.v1.index), max(self.v0.index, self.v1.index))

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Edge ({self.v0.index},{self.v1.index}) loops={len(self.loops)}>"


class Loop:
    """A half-edge: one use of an edge by a face (owns that corner's UV)."""

    __slots__ = ("v", "e", "f", "next", "prev", "uv", "data")

    def __init__(self, v: Vert, e: Edge, f: "Face") -> None:
        self.v = v
        self.e = e
        self.f = f
        self.next: Optional["Loop"] = None
        self.prev: Optional["Loop"] = None
        self.uv: Optional[np.ndarray] = None
        self.data: dict = {}

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Loop v{self.v.index} e({self.e.v0.index},{self.e.v1.index})>"


class Face:
    __slots__ = ("loop", "index", "smooth", "mat", "select", "data")

    def __init__(self, loop: Loop, index: int) -> None:
        self.loop = loop
        self.index = index
        self.smooth = True
        self.mat = 0
        self.select = False
        self.data: dict = {}

    def loops(self) -> List[Loop]:
        out = [self.loop]
        cur = self.loop.next
        while cur is not None and cur is not self.loop:
            out.append(cur)
            cur = cur.next
        return out

    def verts(self) -> List[Vert]:
        return [l.v for l in self.loops()]

    def edges(self) -> List[Edge]:
        return [l.e for l in self.loops()]

    @property
    def size(self) -> int:
        return len(self.loops())

    def normal(self) -> np.ndarray:
        return newell_normal([l.v.co for l in self.loops()])

    def center(self) -> np.ndarray:
        return np.mean([l.v.co for l in self.loops()], axis=0)

    def area(self) -> float:
        return polygon_area([l.v.co for l in self.loops()])

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Face {self.index} [{','.join(str(v.index) for v in self.verts())}]>"


class Mesh:
    """Half-edge polygon mesh.

    Parameters
    ----------
    name: optional label used by the scene graph and exporters.
    """

    def __init__(self, name: str = "Mesh") -> None:
        self.name = name
        self.verts: List[Optional[Vert]] = []
        self.edges: List[Optional[Edge]] = []
        self.faces: List[Optional[Face]] = []
        self._edge_map: Dict[Tuple[int, int], Edge] = {}
        self._version = 0
        self._pos_cache: Optional[np.ndarray] = None
        self._pos_cache_version = -1
        self.custom: dict = {}

    # -- bookkeeping --------------------------------------------------------

    def _touch(self) -> None:
        self._version += 1

    def _next_vert_index(self) -> int:
        return len(self.verts)

    def update_indices(self) -> None:
        for i, v in enumerate(self.verts):
            if v is not None:
                v.index = i

    # -- element creation ---------------------------------------------------

    def new_vert(self, co: Union[Sequence[float], np.ndarray]) -> Vert:
        v = Vert(co, len(self.verts))
        self.verts.append(v)
        self._touch()
        return v

    def get_or_new_edge(self, v0: Vert, v1: Vert) -> Edge:
        if v0 is v1:
            raise MeshError("cannot create an edge from identical vertices")
        key = (min(v0.index, v1.index), max(v0.index, v1.index))
        e = self._edge_map.get(key)
        if e is None:
            e = Edge(v0, v1)
            self.edges.append(e)
            self._edge_map[key] = e
            v0.edges.append(e)
            v1.edges.append(e)
            self._touch()
        return e

    def new_face(self, verts: Sequence[Vert], mat: int = 0, uv: Optional[Sequence] = None,
                 smooth: bool = True) -> Face:
        """Create a polygon face from an ordered vert loop (winding = outward normal)."""
        if len(verts) < 3:
            raise MeshError(f"face needs >= 3 verts, got {len(verts)}")
        seen = set()
        for v in verts:
            if id(v) in seen:
                raise MeshError("repeated vertex in face loop (bowtie)")
            seen.add(id(v))
        face = Face(None, len(self.faces))  # type: ignore[arg-type]
        loops: List[Loop] = []
        n = len(verts)
        for i in range(n):
            va, vb = verts[i], verts[(i + 1) % n]
            e = self.get_or_new_edge(va, vb)
            l = Loop(va, e, face)
            loops.append(l)
            e.loops.append(l)
        for i in range(n):
            loops[i].next = loops[(i + 1) % n]
            loops[i].prev = loops[(i - 1) % n]
        if uv is not None:
            if len(uv) != n:
                raise MeshError("uv sequence length must match verts")
            for l, u in zip(loops, uv):
                if u is not None:
                    l.uv = np.asarray(u, dtype=np.float64)
        face.loop = loops[0]
        face.mat = mat
        face.smooth = smooth
        self.faces.append(face)
        self._touch()
        return face

    def new_face_checked(self, verts: Sequence[Vert], mat: int = 0) -> Face:
        """Like :meth:`new_face` but refuses to create duplicate faces."""
        fset = {id(v) for v in verts}
        for e in verts[0].edges:
            for l in e.loops:
                if l.f is not None and {id(x) for x in l.f.verts()} == fset:
                    raise MeshError("duplicate face")
        return self.new_face(verts, mat=mat)

    # -- element deletion ---------------------------------------------------

    def remove_face(self, face: Face) -> None:
        for l in face.loops():
            try:
                l.e.loops.remove(l)
            except ValueError:
                pass
        face.loop = None  # type: ignore[assignment]
        self.faces[face.index] = None
        self._touch()

    def remove_faces(self, faces: Iterable[Face]) -> None:
        for f in list(faces):
            self.remove_face(f)

    def remove_edge(self, edge: Edge, with_faces: bool = False) -> None:
        if edge.loops:
            if not with_faces:
                raise MeshError("remove_edge: edge still has faces (pass with_faces=True)")
            for f in edge.faces:
                self.remove_face(f)
        v0, v1 = edge.v0, edge.v1
        if edge in v0.edges:
            v0.edges.remove(edge)
        if edge in v1.edges:
            v1.edges.remove(edge)
        self._edge_map.pop(edge.key(), None)
        try:
            self.edges.remove(edge)
        except ValueError:
            pass
        self._touch()

    def remove_edge_keep_verts(self, edge: Edge) -> None:
        """Delete a wire/boundary edge, deleting any faces it bounds."""
        self.remove_edge(edge, with_faces=True)

    def remove_vert(self, vert: Vert) -> None:
        """Delete a vertex with all its edges and faces (cascading)."""
        for e in list(vert.edges):
            self.remove_edge(e, with_faces=True)
        # drop the slot
        for i, v in enumerate(self.verts):
            if v is vert:
                self.verts[i] = None
                break
        self._touch()

    def garbage_collect(self) -> Tuple[int, int, int]:
        """Compact internal lists after deletions; returns ``(V, E, F)`` counts."""
        nv = [v for v in self.verts if v is not None]
        ne = [e for e in self.edges if e is not None and not e.is_wire]
        # wire edges (no loops) that connect two still-existing verts are kept
        wire = [e for e in self.edges if e is not None and e.is_wire]
        ne = ne + wire
        nf = [f for f in self.faces if f is not None]
        self.verts = nv
        self.edges = ne
        self.faces = nf
        self.update_indices()
        for i, f in enumerate(self.faces):
            f.index = i
        self._edge_map = {}
        for e in self.edges:
            self._edge_map[e.key()] = e
        self._touch()
        return (len(nv), len(ne), len(nf))

    # -- connectivity edits (used by higher-level ops) -----------------------

    def split_edge(self, edge: Edge, t: float = 0.5) -> Vert:
        """Split ``edge`` at parameter ``t``; all adjacent faces gain a corner.

        Returns the new vertex. The original edge object is replaced by two
        edges sharing the new vertex.
        """
        v0, v1 = edge.v0, edge.v1
        w = self.new_vert(v0.co + (v1.co - v0.co) * float(np.clip(t, 0.0, 1.0)))
        ea = self.get_or_new_edge(v0, w)
        eb = self.get_or_new_edge(w, v1)
        for l in list(edge.loops):
            f = l.f
            nxt = l.next
            if l.v is v0:  # loop traverses v0 -> v1
                l.e = ea
                ea.loops.append(l)
                inner = Loop(w, eb, f)
                eb.loops.append(inner)
                l.next = inner
                inner.prev = l
                inner.next = nxt
                nxt.prev = inner
            elif l.v is v1:  # loop traverses v1 -> v0
                l.e = eb
                eb.loops.append(l)
                inner = Loop(w, ea, f)
                ea.loops.append(inner)
                l.next = inner
                inner.prev = l
                inner.next = nxt
                nxt.prev = inner
            else:  # pragma: no cover - corrupt topology
                raise MeshError("loop on edge does not start at an endpoint")
        edge.loops.clear()
        v0.edges.remove(edge)
        v1.edges.remove(edge)
        self._edge_map.pop(edge.key(), None)
        try:
            self.edges.remove(edge)
        except ValueError:
            pass
        self._touch()
        return w

    def split_face(self, face: Face, va: Vert, vb: Vert) -> Tuple[Face, Face]:
        """Split a face into two by inserting an edge between existing corners
        ``va`` and ``vb``. Returns ``(face_a, face_b)``.
        """
        loops = face.loops()
        try:
            ia = next(i for i, l in enumerate(loops) if l.v is va)
            ib = next(i for i, l in enumerate(loops) if l.v is vb)
        except StopIteration:
            raise MeshError("split_face: verts are not corners of the face")
        n = len(loops)
        if ia == ib:
            raise MeshError("split_face: identical corners")
        d = (ib - ia) % n
        if d == 1 or d == n - 1:
            raise MeshError("split_face: corners are already adjacent")
        # range A: loops[ia..ib) cyclically, range B: the rest
        e_new = self.get_or_new_edge(va, vb)
        if ib > ia:
            rng_a = loops[ia:ib]
            rng_b = loops[ib:] + loops[:ia]
        else:
            rng_a = loops[ia:] + loops[:ib]
            rng_b = loops[ib:ia]
        if len(rng_a) < 2 or len(rng_b) < 2:
            raise MeshError("split_face: ranges degenerate (repeated or adjacent corners)")
        face_b = Face(rng_b[0], len(self.faces))
        face_b.smooth = face.smooth
        face_b.mat = face.mat
        loop_a = Loop(vb, e_new, face)     # closes face A: runs vb -> va
        loop_b = Loop(va, e_new, face_b)   # closes face B: runs va -> vb
        e_new.loops = [loop_a, loop_b]
        for l in rng_a:
            l.f = face
        for l in rng_b:
            l.f = face_b
        # rewire ring A
        rng_a[-1].next = loop_a
        loop_a.prev = rng_a[-1]
        loop_a.next = rng_a[0]
        rng_a[0].prev = loop_a
        face.loop = rng_a[0]
        # rewire ring B
        rng_b[-1].next = loop_b
        loop_b.prev = rng_b[-1]
        loop_b.next = rng_b[0]
        rng_b[0].prev = loop_b
        face_b.loop = rng_b[0]
        self.faces.append(face_b)
        self._touch()
        return (face, face_b)

    def replace_face_verts(self, face: Face, verts: Sequence[Vert], uv: Optional[Sequence] = None) -> Face:
        """Rebuild a face in place with a new (equal-or-different) vert loop."""
        for l in face.loops():
            if l in l.e.loops:
                l.e.loops.remove(l)
        face.loop = None  # type: ignore[assignment]
        loops: List[Loop] = []
        n = len(verts)
        for i in range(n):
            e = self.get_or_new_edge(verts[i], verts[(i + 1) % n])
            l = Loop(verts[i], e, face)
            loops.append(l)
            e.loops.append(l)
        for i in range(n):
            loops[i].next = loops[(i + 1) % n]
            loops[i].prev = loops[(i - 1) % n]
        if uv is not None:
            for l, u in zip(loops, uv):
                if u is not None:
                    l.uv = np.asarray(u, dtype=np.float64)
        face.loop = loops[0]
        self._touch()
        return face

    # -- array views ---------------------------------------------------------

    @property
    def positions(self) -> np.ndarray:
        """``(V, 3)`` float64 view of vertex coordinates (cached)."""
        if self._pos_cache is None or self._pos_cache_version != self._version:
            self._pos_cache = np.array([v.co for v in self.verts], dtype=np.float64).reshape(len(self.verts), 3)
            self._pos_cache_version = self._version
        return self._pos_cache

    def invalidate_caches(self) -> None:
        self._touch()

    def face_normals(self) -> np.ndarray:
        return np.array([f.normal() for f in self.faces])

    def vertex_normals(self) -> np.ndarray:
        """Smooth area-weighted vertex normals (uses the native kernel if present)."""
        from . import native

        pos, tris = self.triangulated_arrays()
        return native.vertex_normals(pos, tris)

    def _fan_tris(self, loops: List[Loop]) -> List[int]:
        if len(loops) == 3:
            return [loops[0].v.index, loops[1].v.index, loops[2].v.index]
        if len(loops) == 4:
            a, b, c, d = (l.v.index for l in loops)
            return [a, b, c, a, c, d]
        return [loops[i].v.index for i in _ear_clip([l.v.co for l in loops])]

    def triangulated_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(positions (V,3), triangles (T,3))`` with ngons ear-clipped."""
        pos = self.positions
        tris: List[int] = []
        for f in self.faces:
            if f is None or f.loop is None:
                continue
            tris.extend(self._fan_tris(f.loops()))
        return pos, np.asarray(tris, dtype=np.int64).reshape(-1, 3)

    def corner_attributes(self) -> List[Tuple[int, Optional[np.ndarray], int]]:
        """Per-corner ``(vert_index, uv, material)`` in triangulation order."""
        out: List[Tuple[int, Optional[np.ndarray], int]] = []
        for f in self.faces:
            loops = f.loops()
            for tri in _ear_clip_index_groups(loops):
                for li in tri:
                    out.append((loops[li].v.index, loops[li].uv, f.mat))
        return out

    # -- whole-mesh transforms / copies --------------------------------------

    def transform(self, M: np.ndarray) -> "Mesh":
        M = np.asarray(M, dtype=np.float64)
        for v in self.verts:
            v.co = M[:3, :3] @ v.co + M[:3, 3]
        self._touch()
        return self

    def translated(self, vec: Sequence[float]) -> "Mesh":
        from .mathutils import translation_matrix

        return self.copy().transform(translation_matrix(np.asarray(vec, dtype=np.float64)))

    def copy(self, name: Optional[str] = None) -> "Mesh":
        m = Mesh(name or self.name)
        vmap: Dict[Vert, Vert] = {}
        for v in self.verts:
            nv = m.new_vert(v.co)
            nv.smooth = v.smooth
            vmap[v] = nv
        for f in self.faces:
            if f is None or f.loop is None:
                continue
            uvs = [l.uv for l in f.loops()]
            nf = m.new_face([vmap[l.v] for l in f.loops()], mat=f.mat, smooth=f.smooth)
            for l, u in zip(nf.loops(), uvs):
                l.uv = None if u is None else np.array(u, dtype=np.float64)
        for e in self.edges:
            ne = m._edge_map.get(e.key())
            if ne is not None:
                ne.crease = e.crease
                ne.sharp = e.sharp
                ne.seam = e.seam
        return m

    def merge_from(self, other: "Mesh") -> Dict[Vert, Vert]:
        """Append ``other``'s geometry into this mesh. Returns old->new vert map."""
        vmap: Dict[Vert, Vert] = {}
        for v in other.verts:
            vmap[v] = self.new_vert(v.co)
        for f in other.faces:
            self.new_face([vmap[l.v] for l in f.loops()], mat=f.mat, smooth=f.smooth)
        for e in other.edges:
            ne = self._edge_map.get(e.key())
            if ne is not None:
                ne.crease = e.crease
                ne.sharp = e.sharp
                ne.seam = e.seam
        return vmap

    # -- topology queries ----------------------------------------------------

    def edges_between(self, v0: Vert, v1: Vert) -> List[Edge]:
        out = []
        for e in v0.edges:
            if e.other_vert(v0) is v1:
                out.append(e)
        return out

    def boundary_edge_cycles(self) -> List[List[Vert]]:
        """Open boundary loops as ordered vertex cycles (manifold meshes only)."""
        bedges = [e for e in self.edges if e is not None and e.is_boundary]
        adj: Dict[Vert, List[Edge]] = {}
        for e in bedges:
            adj.setdefault(e.v0, []).append(e)
            adj.setdefault(e.v1, []).append(e)
        cycles: List[List[Vert]] = []
        used: Set[Edge] = set()
        for start in bedges:
            if start in used or len(adj.get(start.v0, [])) != 2:
                continue
            cycle = [start.v0, start.v1]
            used.add(start)
            cur = start.v1
            prev_e = start
            while cur is not cycle[0]:
                nxt = [e for e in adj.get(cur, []) if e is not prev_e and e not in used]
                if len(nxt) != 1:
                    cur = cycle[0]  # non-manifold boundary; stop
                    break
                e = nxt[0]
                used.add(e)
                cur = e.other_vert(cur)
                cycle.append(cur)
                prev_e = e
            if cycle[-1] is cycle[0]:
                cycle.pop()
                cycles.append(cycle)
        return cycles

    def boundary_loops(self) -> List[List[Vert]]:
        return self.boundary_edge_cycles()

    def edge_ring(self, edge: Edge, max_edges: int = 4096) -> Tuple[List[Edge], bool]:
        """Blender-style **edge ring** walk: cross each adjacent quad face to
        its opposite edge, in both directions. This is the walk "Loop Cut"
        follows: the cut connects the midpoints of consecutive ring edges
        inside each crossed face. Returns ``(ring_edges, closed)``.
        """
        def step(e: Edge, skip_face: Optional[Face]) -> Tuple[Optional[Edge], Optional[Face]]:
            for f in e.faces:
                if f is skip_face:
                    continue
                if f.size != 4:
                    return (None, None)
                opp = next((e2 for e2 in f.edges()
                            if e2.v0 is not e.v0 and e2.v0 is not e.v1), None)
                return (opp, f)
            return (None, None)

        def walk(start_skip: Optional[Face]) -> Tuple[List[Edge], bool]:
            chain: List[Edge] = []
            seen: Set[int] = {id(edge)}
            cur, skip = edge, start_skip
            closed = False
            for _ in range(max_edges):
                nxt, f = step(cur, skip)
                if nxt is None:
                    break
                if nxt is edge:
                    closed = True
                    break
                if id(nxt) in seen:
                    break
                chain.append(nxt)
                seen.add(id(nxt))
                cur, skip = nxt, f
            return chain, closed

        first_face = edge.faces[0] if edge.faces else None
        fwd, closed = walk(None)
        if closed:
            return ([edge] + fwd), True
        bwd, _ = walk(first_face)
        return (bwd[::-1] + [edge] + fwd), False

    def edge_loop(self, edge: Edge, max_edges: int = 4096) -> Tuple[List[Edge], bool]:
        """Blender-style **edge loop** (Alt-click): a straight chain of edges
        connected end-to-end. The walk "rotates twice" around each end vertex
        (edge -> perpendicular edge -> next edge) and stops at boundaries,
        non-quad fans, or whenever the continuation would turn more than 60
        degrees. Face-crossing chains (e.g. all vertical edges of a cylinder)
        are found by :meth:`edge_ring` instead. Returns ``(loop_edges, closed)``.
        """
        def step_from(e: Edge, v: Vert) -> Tuple[Optional[Edge], Optional[Vert]]:
            """Continue a straight loop arriving at ``v`` along ``e``."""
            for f in e.faces:
                if not any(l.v is v for l in f.loops()):
                    continue
                g = next((e2 for e2 in f.edges() if e2 is not e and (e2.v0 is v or e2.v1 is v)), None)
                if g is None:
                    continue
                f3 = next((f2 for f2 in g.faces if f2 is not f), None)
                if f3 is None:
                    continue
                h = next((e2 for e2 in f3.edges() if e2 is not g and e2 is not e and (e2.v0 is v or e2.v1 is v)), None)
                if h is None:
                    continue
                d = e.direction_from(v)
                dh = h.direction_from(v)
                # straight through v: the continuation leaves v the way e entered
                if float(np.dot(d, dh)) < -0.5:
                    return (h, h.other_vert(v))
            return (None, None)

        def walk(start_vert: Vert) -> Tuple[List[Edge], bool]:
            chain: List[Edge] = []
            seen: Set[int] = {id(edge)}
            cur, cur_v = edge, start_vert
            closed = False
            for _ in range(max_edges):
                nxt, nv = step_from(cur, cur_v)
                if nxt is None:
                    break
                if nxt is edge:
                    closed = True
                    break
                if id(nxt) in seen:
                    break
                chain.append(nxt)
                seen.add(id(nxt))
                cur, cur_v = nxt, nv
            return chain, closed

        fwd, closed = walk(edge.v1)
        if closed:
            return ([edge] + fwd), True
        bwd, _ = walk(edge.v0)
        return (bwd[::-1] + [edge] + fwd), False

    def edge_loop_walk(self, edge: Edge, max_edges: int = 4096) -> Tuple[List[Edge], bool]:
        """Backwards-compatible alias for :meth:`edge_loop`."""
        return self.edge_loop(edge, max_edges)

    def is_manifold(self) -> bool:
        for e in self.edges:
            if e is not None and len(e.loops) > 2:
                return False
        # each vertex: at most 2 boundary edges
        for v in self.verts:
            if v is not None:
                b = sum(1 for e in v.edges if len(e.loops) == 1)
                if b > 2:
                    return False
        return True

    def is_watertight(self) -> bool:
        return self.is_manifold() and all(
            e is not None and len(e.loops) == 2 for e in self.edges)

    def is_orientation_consistent(self) -> bool:
        for e in self.edges:
            if e is not None and len(e.loops) == 2:
                la, lb = e.loops
                # consistent iff the two faces traverse the edge in opposite directions
                if (la.v is e.v0 and lb.v is e.v0) or (la.v is e.v1 and lb.v is e.v1):
                    return False
        return True

    def inconsistent_edges(self) -> List[Edge]:
        """Edges whose two faces traverse them in the same direction."""
        out = []
        for e in self.edges:
            if e is not None and len(e.loops) == 2:
                la, lb = e.loops
                if (la.v is e.v0 and lb.v is e.v0) or (la.v is e.v1 and lb.v is e.v1):
                    out.append(e)
        return out

    def euler_characteristic(self) -> int:
        nv = len(self.verts)
        ne = sum(1 for e in self.edges if e is not None and len(e.loops) > 0)
        nf = len(self.faces)
        return nv - ne + nf

    def genus(self) -> float:
        """Genus of a closed oriented surface (nan for open meshes)."""
        if not self.is_watertight():
            return float("nan")
        return (2 - self.euler_characteristic()) / 2.0

    def volume(self) -> float:
        """Signed volume via divergence theorem (requires closed manifold)."""
        pos, tris = self.triangulated_arrays()
        if len(tris) == 0:
            return 0.0
        p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        return float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)

    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        pos = self.positions
        if len(pos) == 0:
            return (np.zeros(3), np.zeros(3))
        return (pos.min(axis=0), pos.max(axis=0))

    def validate(self) -> List[str]:
        """Return a list of topology problems (empty list = healthy mesh)."""
        issues: List[str] = []
        for e in self.edges:
            if e is not None and len(e.loops) > 2:
                issues.append(f"non-manifold edge ({e.v0.index},{e.v1.index}) has {len(e.loops)} faces")
        for v in self.verts:
            if v is not None:
                b = sum(1 for e in v.edges if len(e.loops) == 1)
                if b > 2:
                    issues.append(f"non-manifold vertex {v.index} has {b} boundary edges")
        for f in self.faces:
            if f is not None:
                vs = f.verts()
                if len(vs) < 3:
                    issues.append(f"face {f.index} has {len(vs)} verts")
                if len(set(id(v) for v in vs)) != len(vs):
                    issues.append(f"face {f.index} repeats a vertex")
        return issues

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict:
        verts = [[float(x) for x in v.co] for v in self.verts]
        faces = [[v.index for v in f.verts()] for f in self.faces]
        uvs = [[None if l.uv is None else [float(l.uv[0]), float(l.uv[1])] for l in f.loops()]
               for f in self.faces]
        edge_creases = {f"{e.v0.index},{e.v1.index}": e.crease for e in self.edges
                        if e is not None and e.crease > 0}
        return {"name": self.name, "verts": verts, "faces": faces, "uvs": uvs,
                "crease": edge_creases}

    @classmethod
    def from_dict(cls, d: dict) -> "Mesh":
        m = cls(d.get("name", "Mesh"))
        for co in d["verts"]:
            m.new_vert(co)
        for fi, fv in enumerate(d["faces"]):
            uvs = d.get("uvs", [None] * len(d["faces"]))[fi]
            m.new_face([m.verts[i] for i in fv], uv=uvs)
        for k, c in d.get("crease", {}).items():
            i0, i1 = (int(x) for x in k.split(","))
            e = m._edge_map.get((min(i0, i1), max(i0, i1)))
            if e is not None:
                e.crease = float(c)
        return m

    # -- construction helpers -------------------------------------------------

    @classmethod
    def from_arrays(cls, verts: np.ndarray, faces: Sequence[Sequence[int]], name: str = "Mesh") -> "Mesh":
        m = cls(name)
        for co in np.asarray(verts, dtype=np.float64):
            m.new_vert(co)
        for fv in faces:
            m.new_face([m.verts[i] for i in fv])
        return m

    @classmethod
    def from_tri_arrays(cls, verts: np.ndarray, tris: np.ndarray, name: str = "Mesh") -> "Mesh":
        return cls.from_arrays(verts, np.asarray(tris).tolist(), name=name)

    @classmethod
    def from_topology(cls, coords: Sequence[Sequence[float]], faces: Sequence[Sequence[int]],
                      name: str = "Mesh") -> "Mesh":
        """Build a mesh from a coordinate list + face index lists (ops rebuild path)."""
        return cls.from_arrays(coords, faces, name=name)

    # -- semantic selection (fluent editing API; see modelforge.selectors) ------

    def select_verts(self, by: str = "all", **kw) -> "Selection":
        v, e, f = _parse_selector(self, by, kw)
        from .selectors import Selection

        return Selection(self, v, e, f)

    def select_edges(self, by: str = "all", **kw) -> "Selection":
        v, e, f = _parse_selector(self, by, kw)
        from .selectors import Selection

        return Selection(self, v, e, f)

    def select_faces(self, by: str = "all", **kw) -> "Selection":
        v, e, f = _parse_selector(self, by, kw)
        from .selectors import Selection

        return Selection(self, v, e, f)

    # -- misc -----------------------------------------------------------------

    def __repr__(self) -> str:
        return f"<Mesh {self.name!r} V={len(self.verts)} E={len([e for e in self.edges if e])} F={len(self.faces)}>"


def _parse_selector(mesh: "Mesh", by: str, kw: dict):
    from .selectors import parse_selector

    seed = kw.pop("seed", None)
    region = kw.pop("region", None)
    return parse_selector(mesh, by, region=region, seed=seed)


def _translation(v: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M


# ---------------------------------------------------------------------------
# polygon triangulation (ear clipping, used for ngons on export/ops)
# ---------------------------------------------------------------------------

def _poly_basis(poly: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    n = newell_normal(np.asarray(poly, dtype=np.float64))
    a = np.array([1.0, 0.0, 0.0])
    if abs(n[0]) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    t = normalize(np.cross(a, n))
    b = np.cross(n, t)
    return t, b


def _point_in_tri2(p, a, b, c, eps=1e-9) -> bool:
    def side(px, ax, bx):
        return (bx[0] - ax[0]) * (px[1] - ax[1]) - (bx[1] - ax[1]) * (px[0] - ax[0])
    d1 = side(p, a, b)
    d2 = side(p, b, c)
    d3 = side(p, c, a)
    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def _is_ear(i: int, pts2: np.ndarray, idx: List[int]) -> bool:
    n = len(idx)
    a, b, c = pts2[idx[(i - 1) % n]], pts2[idx[i]], pts2[idx[(i + 1) % n]]
    ab = b - a
    bc = c - b
    if (ab[0] * bc[1] - ab[1] * bc[0]) <= 1e-12:  # reflex or degenerate corner
        return False
    for j in idx:
        if j in (idx[(i - 1) % n], idx[i], idx[(i + 1) % n]):
            continue
        if _point_in_tri2(pts2[j], a, b, c):
            return False
    return True


def _ear_clip(poly3: Sequence[np.ndarray]) -> List[int]:
    """Ear-clip a 3D polygon; returns flat triangle indices into the polygon."""
    n = len(poly3)
    if n < 3:
        return []
    if n == 3:
        return [0, 1, 2]
    t, b = _poly_basis(poly3)
    pts2 = np.column_stack([np.asarray(poly3) @ t, np.asarray(poly3) @ b])
    idx = list(range(n))
    tris: List[int] = []
    guard = 0
    while len(idx) > 3 and guard < 3 * n:
        guard += 1
        clipped = False
        for i in range(len(idx)):
            if _is_ear(i, pts2, idx):
                tris.extend([idx[(i - 1) % len(idx)], idx[i], idx[(i + 1) % len(idx)]])
                idx.pop(i)
                clipped = True
                break
        if not clipped:
            break
    if len(idx) == 3:
        tris.extend(idx)
    elif len(idx) > 3:  # fallback: fan
        for k in range(1, len(idx) - 1):
            tris.extend([idx[0], idx[k], idx[k + 1]])
    return tris


def _ear_clip_index_groups(loops: List[Loop]) -> List[Tuple[int, int, int]]:
    """Ear-clip a face's loops; returns index TRIPLES into the loop list."""
    flat = _ear_clip([l.v.co for l in loops])
    return [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]  # type: ignore[return-value]
