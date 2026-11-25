"""Topological modeling operations on half-edge meshes.

All operations are **Euler-preserving or documented**: they maintain manifold,
watertight topology when given manifold input (verified by the test suite).
Operations return their newly created elements so agents can chain further
edits onto exactly the geometry they just made.

Design notes
------------
* ``extrude`` duplicates a face region and stitches side quads.
* ``inset`` offsets face boundaries inward with angle-bisector thickness.
* ``bevel`` replaces each beveled edge with a strip (optionally rounded with
  ``segments``/``profile``), shrinks adjacent faces, and closes corners with
  caps - the same structural approach as classic BMesh bevels.
* ``bisect`` splits faces by a plane using edge splitting + face splitting.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..halfedge import Edge, Face, Loop, Mesh, MeshError, Vert, _ear_clip
from ..mathutils import EPS, newell_normal, normalize

__all__ = [
    "weld", "extrude_faces", "inset_faces", "bevel_edges", "loop_cut", "orient_consistent",
    "bridge_edge_loops", "bisect_plane", "dissolve_verts", "dissolve_edges",
    "triangulate_faces", "fill_loop", "delete_faces", "cleanup", "smooth_vertices_laplacian",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rebuild_mesh(mesh: Mesh, coords: Sequence[Sequence[float]],
                  faces: Sequence[Sequence[int]],
                  face_uv: Optional[Sequence] = None,
                  face_mat: Optional[Sequence[int]] = None) -> None:
    """Replace all mesh contents in place (used by rebuild-style ops)."""
    mesh.verts = []
    mesh.edges = []
    mesh.faces = []
    mesh._edge_map = {}
    mesh._pos_cache = None
    for co in coords:
        mesh.new_vert(co)
    for i, fv in enumerate(faces):
        uvs = face_uv[i] if face_uv is not None else None
        mat = int(face_mat[i]) if face_mat is not None else 0
        try:
            mesh.new_face([mesh.verts[j] for j in fv], uv=uvs, mat=mat)
        except MeshError:
            continue
    mesh.garbage_collect()


def cleanup(mesh: Mesh) -> Tuple[int, int]:
    """Remove wire edges and orphan verts; returns ``(removed_edges, removed_verts)``."""
    removed_e = 0
    for e in [e for e in mesh.edges if e is not None and e.is_wire]:
        mesh.remove_edge(e)
        removed_e += 1
    removed_v = 0
    for v in [v for v in mesh.verts if v is not None and not v.edges]:
        mesh.remove_vert(v)
        removed_v += 1
    mesh.garbage_collect()
    return removed_e, removed_v


def _face_corner_offset(v: Vert, face: Face, width: float) -> Tuple[np.ndarray, float]:
    """Bisector offset point of ``face`` at corner ``v`` for inset/bevel.

    Returns ``(point, clamped_width)``.
    """
    loops = face.loops()
    n = len(loops)
    idx = next(i for i, l in enumerate(loops) if l.v is v)
    e_in = loops[idx - 1].e   # incoming edge (prev loop's edge)
    e_out = loops[idx].e      # outgoing edge
    fn = face.normal()
    d_in = e_in.direction_from(e_in.other_vert(v))   # direction along e_in away from the other end (toward v)
    d_out = e_out.direction_from(v)                  # away from v
    # inward perpendiculars (interior is left of each directed loop edge)
    n_in = np.cross(fn, d_in)
    n_in /= max(np.linalg.norm(n_in), EPS)
    n_out = np.cross(fn, d_out)
    n_out /= max(np.linalg.norm(n_out), EPS)
    denom = 1.0 + float(np.dot(n_in, n_out))
    denom = max(denom, 1e-3)
    raw = (n_in + n_out) * (width / denom)
    # clamp against both edge lengths
    max_w = 0.49 * min(e_in.length, e_out.length) / max(math.sqrt(2.0), 1.0)
    eff = min(width, max_w)
    if eff != width:
        raw = (n_in + n_out) * (eff / denom)
    return (v.co + raw), eff


def _edge_offset_in_face(v: Vert, face: Face, edge: Edge, width: float) -> np.ndarray:
    """Perpendicular offset point of ``edge``'s line within ``face`` at corner ``v``.

    The direction is taken from the face's own loop traversal (CCW around the
    face normal), never from the edge object's arbitrary stored orientation.
    """
    fn = face.normal()
    d = None
    for l in face.loops():
        if l.e is edge and l.v is v:            # edge is outgoing at v
            d = l.next.v.co - v.co
            break
        if l.prev.e is edge and l.v is v:       # edge is incoming at v
            d = v.co - l.prev.v.co
            break
    if d is None:
        d = edge.direction_from(v)
    n = np.cross(fn, d)
    n /= max(np.linalg.norm(n), EPS)
    return v.co + n * width


def _faces_around_vert_ordered(v: Vert) -> List[Face]:
    """Faces containing ``v``, sorted by angle around ``v`` (right-hand rule)."""
    faces = v.faces
    if len(faces) <= 2:
        return faces
    center = v.co
    normals = np.array([f.normal() for f in faces])
    avg = normalize(normals.mean(axis=0))
    if np.linalg.norm(avg) < EPS:
        avg = normals[0]
    t = np.cross(avg, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(t) < EPS:
        t = np.cross(avg, np.array([1.0, 0.0, 0.0]))
    t = normalize(t)
    b = np.cross(avg, t)

    def angle_of(f: Face) -> float:
        d = f.center() - center
        return math.atan2(float(np.dot(d, b)), float(np.dot(d, t)))

    return sorted(faces, key=angle_of)


# ---------------------------------------------------------------------------
# weld / merge by distance
# ---------------------------------------------------------------------------

def weld(mesh: Mesh, tol: float = 1e-6) -> int:
    """Merge vertices closer than ``tol`` (in place). Returns removed count."""
    from .. import native

    pos = mesh.positions
    if len(pos) == 0:
        return 0
    merged, remap = native.weld(pos, tol)
    old_faces = [( [l.v.index for l in f.loops()], [l.uv for l in f.loops()], f.mat)
                 for f in mesh.faces]
    new_faces = []
    for fv, uvs, mat in old_faces:
        ids = [int(remap[i]) for i in fv]
        if len(set(ids)) != len(ids):
            continue  # collapsed to a degenerate loop
        new_faces.append((ids, uvs, mat))
    before = len(mesh.verts)
    _rebuild_mesh(mesh, merged, [f[0] for f in new_faces],
                  face_uv=[f[1] for f in new_faces],
                  face_mat=[f[2] for f in new_faces])
    return before - len(mesh.verts)


# ---------------------------------------------------------------------------
# extrude
# ---------------------------------------------------------------------------

def extrude_faces(mesh: Mesh, faces: Iterable[Face], vector: Optional[Sequence[float]] = None,
                  distance: float = 0.0, along_normals: bool = True) -> List[Face]:
    """Extrude a face region along its normals or a vector. Returns new top faces."""
    S = list(dict.fromkeys(faces))
    if not S:
        return []
    sset = set(S)
    verts_s: List[Vert] = []
    seen = set()
    for f in S:
        for v in f.verts():
            if id(v) not in seen:
                seen.add(id(v))
                verts_s.append(v)
    dup: Dict[Vert, Vert] = {v: mesh.new_vert(v.co.copy()) for v in verts_s}

    # per-vertex offset direction
    if vector is not None:
        offset_vec = np.asarray(vector, dtype=np.float64)
        per_vert = {v: offset_vec.copy() for v in verts_s}
    else:
        per_vert = {}
        for f in S:
            fn = f.normal() * (distance if along_normals else 1.0)
            for v in f.verts():
                per_vert[v] = per_vert.get(v, np.zeros(3)) + fn
        for v in verts_s:
            n = np.linalg.norm(per_vert[v])
            if n > EPS:
                per_vert[v] = per_vert[v] / n * distance if along_normals else per_vert[v]

    # boundary edges of the region
    boundary: List[Tuple[Loop, Vert, Vert]] = []  # (loop_in_face, a, b)
    edges_seen: Set[Edge] = set()
    for f in S:
        for l in f.loops():
            e = l.e
            if e in edges_seen:
                continue
            edges_seen.add(e)
            outside = [lf.f for lf in e.loops if lf.f not in sset]
            if outside:  # exactly one face in S (manifold) or non-manifold
                boundary.append((l, l.v, l.next.v))

    new_faces: List[Face] = []
    for f in S:
        nf = mesh.new_face([dup[v] for v in f.verts()], mat=f.mat, smooth=f.smooth)
        for l_old, l_new in zip(f.loops(), nf.loops()):
            l_new.uv = None if l_old.uv is None else np.array(l_old.uv, dtype=np.float64)
        new_faces.append(nf)
    for l, a, b in boundary:
        # consistent orientation: the side quad borders the NEW (dup) face,
        # which traverses (dup[a] -> dup[b]); the quad must traverse the
        # shared edge in the opposite direction and the original edge as a->b
        quad = [a, b, dup[b], dup[a]]
        try:
            mesh.new_face(quad)
        except MeshError:
            pass

    # remove originals and orphaned interior edges
    mesh.remove_faces(S)
    for e in edges_seen:
        if not e.loops:
            try:
                mesh.remove_edge(e)
            except MeshError:
                pass
    for v in verts_s:
        if not v.edges:
            mesh.remove_vert(v)
    cleanup(mesh)

    for v in verts_s:
        dup[v].co = dup[v].co + per_vert[v]
    mesh._touch()
    return new_faces


# ---------------------------------------------------------------------------
# inset
# ---------------------------------------------------------------------------

def inset_faces(mesh: Mesh, faces: Iterable[Face], thickness: float = 0.05,
                depth: float = 0.0, individual: bool = False) -> List[Face]:
    """Inset face region by ``thickness`` (angle-bisector, even offset).

    ``depth`` additionally pushes the inner faces along their normal.
    Returns the new inner faces.
    """
    S = list(dict.fromkeys(faces))
    if not S:
        return []
    sset = set(S)
    inner_faces: List[Face] = []

    if individual:
        for f in S:
            loops = f.loops()
            outer = [l.v for l in loops]
            inner = []
            for l in loops:
                pt, _w = _face_corner_offset(l.v, f, thickness)
                inner.append(mesh.new_vert(pt))
            for i in range(len(outer)):
                a, b = outer[i], outer[(i + 1) % len(outer)]
                ia, ib = inner[i], inner[(i + 1) % len(outer)]
                mesh.new_face([a, b, ib, ia])
            nf = mesh.new_face(inner, mat=f.mat, smooth=f.smooth)
            for l_old, l_new in zip(loops, nf.loops()):
                l_new.uv = None if l_old.uv is None else np.array(l_old.uv, dtype=np.float64)
            inner_faces.append(nf)
            mesh.remove_face(f)
    else:
        # region inset: offset shared boundary verts once
        boundary_edges: List[Tuple[Loop, Vert, Vert]] = []
        edges_seen: Set[Edge] = set()
        verts_s: List[Vert] = []
        vseen = set()
        for f in S:
            for l in f.loops():
                if id(l.v) not in vseen:
                    vseen.add(id(l.v))
                    verts_s.append(l.v)
                e = l.e
                if e not in edges_seen:
                    edges_seen.add(e)
                    if l.next is None:
                        continue
                    if any(lf.f not in sset for lf in e.loops):
                        boundary_edges.append((l, l.v, l.next.v))
        offset_pt: Dict[Vert, Vert] = {}
        for v in verts_s:
            s_faces = [f for f in v.faces if f in sset]
            if len(s_faces) == 1 and any(e.is_boundary or any(lf.f not in sset for lf in e.loops)
                                         for e in v.edges):
                pt, _w = _face_corner_offset(v, s_faces[0], thickness)
                offset_pt[v] = mesh.new_vert(pt)
        if not boundary_edges:
            # whole closed surface selected: nothing to inset against
            return list(S)
        def map_vert(v: Vert) -> Vert:
            return offset_pt.get(v, v)
        for f in S:
            nf = mesh.new_face([map_vert(v) for v in f.verts()], mat=f.mat, smooth=f.smooth)
            for l_old, l_new in zip(f.loops(), nf.loops()):
                l_new.uv = None if l_old.uv is None else np.array(l_old.uv, dtype=np.float64)
            inner_faces.append(nf)
        for l, a, b in boundary_edges:
            ia, ib = map_vert(a), map_vert(b)
            if ia is a and ib is b:
                continue
            if ia is a:          # corner vert kept in place -> degenerate to triangle
                mesh.new_face([a, b, ib], mat=l.f.mat)
            elif ib is b:
                mesh.new_face([a, b, ia], mat=l.f.mat)
            else:
                mesh.new_face([a, b, ib, ia], mat=l.f.mat)
        mesh.remove_faces(S)

    if depth != 0.0:
        created = set(inner_faces)
        for f in inner_faces:
            fn = f.normal() * depth
            for v in f.verts():
                v.co = v.co + fn
    mesh.garbage_collect()
    mesh._touch()
    return inner_faces


# ---------------------------------------------------------------------------
# bevel
# ---------------------------------------------------------------------------

def bevel_edges(mesh: Mesh, edges: Iterable[Edge], width: float = 0.05,
                segments: int = 1, profile: float = 1.0, clamp: bool = True) -> List[Face]:
    """Bevel edges with ``segments`` and ``profile`` (0 = flat, 1 = full round).

    Structurally: adjacent faces are shrunk by width-offset lines, each beveled
    edge becomes a strip of ``segments`` quads (quadratic-Bezier profile), and
    corners are closed with cap polygons that stitch the strip rails.
    Returns the created strip and cap faces.
    """
    B = [e for e in dict.fromkeys(edges) if e is not None and len(e.loops) >= 1]
    bset = set(B)
    if not B or width <= 0:
        return []

    # Shared creation cache: coincident offset points become ONE vertex so
    # strips, caps and shrunk faces stitch into clean manifold topology
    # (adjacent coplanar faces offset to the same location).
    pos_cache: Dict[Tuple[float, float, float], Vert] = {}

    def offset_vert(pos: np.ndarray) -> Vert:
        key = (round(float(pos[0]), 8), round(float(pos[1]), 8), round(float(pos[2]), 8))
        v = pos_cache.get(key)
        if v is None:
            v = mesh.new_vert(np.asarray(pos, dtype=np.float64))
            pos_cache[key] = v
        return v

    def eff_width(f: Face, v: Vert) -> float:
        loops = f.loops()
        idx = next(i for i, l in enumerate(loops) if l.v is v)
        e_in, e_out = loops[idx - 1].e, loops[idx].e
        w = width
        if clamp:
            w = min(w, 0.45 * min(e_in.length, e_out.length))
        return max(w, 1e-6)

    # ---- 1) faces touched by the bevel; offset / bisector verts -------------
    faces_touched: List[Face] = []
    ft_seen = set()
    for e in B:
        for l in e.loops:
            f = l.f
            if f is None or id(f) in ft_seen:
                continue
            ft_seen.add(id(f))
            faces_touched.append(f)

    qpoints: Dict[Tuple[int, int, int], Vert] = {}
    bisectors: Dict[Tuple[int, int], Vert] = {}
    for f in faces_touched:
        for l in f.loops():
            v = l.v
            e_out, e_in = l.e, l.prev.e
            out_b, in_b = e_out in bset, e_in in bset
            if out_b and in_b:
                key = (id(f), id(v))
                if key not in bisectors:
                    pt, _w = _face_corner_offset(v, f, eff_width(f, v))
                    bisectors[key] = offset_vert(pt)
            elif out_b:
                key = (id(f), id(v), id(e_out))
                if key not in qpoints:
                    qpoints[key] = offset_vert(
                        _edge_offset_in_face(v, f, e_out, eff_width(f, v)))
            elif in_b:
                key = (id(f), id(v), id(e_in))
                if key not in qpoints:
                    qpoints[key] = offset_vert(
                        _edge_offset_in_face(v, f, e_in, eff_width(f, v)))

    def att(f: Face, v: Vert, e: Edge) -> Vert:
        if e not in bset:
            return v
        if (id(f), id(v)) in bisectors:
            return bisectors[(id(f), id(v))]
        return qpoints[(id(f), id(v), id(e))]

    # ---- 2) record strips and cap skeletons BEFORE rewiring -----------------
    strip_data = []           # (e, a, b, fL, fR, n_mid, qLa, qLb, qRa, qRb)
    for e in B:
        faces_e = e.faces
        if not faces_e:
            continue
        a, b = e.v0, e.v1
        fL = faces_e[0]
        fR = faces_e[1] if len(faces_e) > 1 else None
        qLa, qLb = att(fL, a, e), att(fL, b, e)
        if fR is not None:
            qRa, qRb = att(fR, a, e), att(fR, b, e)
        else:
            qRa, qRb = a, b   # boundary edge: strip collapses onto the edge
        n_mid = fL.normal() + (fR.normal() if fR is not None else np.zeros(3))
        n_mid = normalize(n_mid) if np.linalg.norm(n_mid) > EPS else fL.normal()
        strip_data.append((e, a, b, fL, fR, n_mid, qLa, qLb, qRa, qRb))

    cap_skeletons: List[Tuple[Vert, List[Tuple[Face, Face, Edge]]]] = []
    vert_ids = set()
    for e in B:
        vert_ids.add(id(e.v0)); vert_ids.add(id(e.v1))
    for v in list(mesh.verts):
        if v is None or id(v) not in vert_ids:
            continue
        faces = _faces_around_vert_ordered(v)
        transitions = []
        ok = len(faces) >= 2
        for i in range(len(faces)):
            f_i = faces[i]
            f_j = faces[(i + 1) % len(faces)]
            shared = next((e2 for e2 in f_i.edges()
                           if (e2.v0 is v or e2.v1 is v) and e2 in f_j.edges()), None)
            if shared is None:
                ok = False
                break
            transitions.append((f_i, f_j, shared))
        if ok and transitions:
            cap_skeletons.append((v, transitions))

    # ---- 3) shrink touched faces --------------------------------------------
    for f in faces_touched:
        loops = f.loops()
        new_pts: List[Vert] = []
        for l in loops:
            v = l.v
            e_out, e_in = l.e, l.prev.e
            out_b, in_b = e_out in bset, e_in in bset
            if out_b and in_b:
                new_pts.append(att(f, v, e_out))
            elif out_b:
                new_pts.append(v)
                new_pts.append(att(f, v, e_out))
            elif in_b:
                new_pts.append(att(f, v, e_in))
                new_pts.append(v)
            else:
                new_pts.append(v)
        dedup = [new_pts[0]]
        for p in new_pts[1:]:
            if p is not dedup[-1]:
                dedup.append(p)
        if dedup[0] is dedup[-1]:
            dedup.pop()
        if len(dedup) >= 3:
            mesh.replace_face_verts(f, dedup, uv=None)

    # ---- 4) the beveled edges are loopless now; remove them ------------------
    for e in B:
        try:
            mesh.remove_edge(e, with_faces=False)
        except MeshError:
            mesh.remove_edge(e, with_faces=True)

    # ---- 5) build strips; remember rows per (edge, endpoint) -----------------
    strip_faces: List[Face] = []
    seg = max(int(segments), 1)
    strip_rows: Dict[Tuple[int, int], List[Vert]] = {}   # (edge id, vert id) -> fL->fR
    strip_face_fl: Dict[int, Face] = {}
    for e, a, b, fL, fR, n_mid, qLa, qLb, qRa, qRb in strip_data:
        rows: List[Tuple[Vert, Vert]] = []
        for s in range(seg + 1):
            if s == 0:
                rows.append((qLa, qLb))
            elif s == seg:
                rows.append((qRa, qRb))
            else:
                t = s / seg
                va = offset_vert(_strip_point(qLa, qRa, a, b, 0.0, t, profile))
                vb = offset_vert(_strip_point(qLb, qRb, a, b, 1.0, t, profile))
                rows.append((va, vb))
        p0 = np.array([rows[0][0].co, rows[1][0].co, rows[1][1].co, rows[0][1].co])
        flip = (float(np.dot(newell_normal(p0), n_mid)) < 0
                if np.linalg.norm(n_mid) > EPS else False)
        for s in range(seg):
            (a0, b0), (a1, b1) = rows[s], rows[s + 1]
            quad = [a0, b0, b1, a1] if flip else [a0, a1, b1, b0]
            try:
                strip_faces.append(mesh.new_face(quad))
            except MeshError:
                pass
        if fR is not None:
            strip_rows[(id(e), id(a))] = [r[0] for r in rows]
            strip_rows[(id(e), id(b))] = [r[1] for r in rows]
            strip_face_fl[id(e)] = fL

    # ---- 6) build caps --------------------------------------------------------
    for v, transitions in cap_skeletons:
        pts: List[Tuple[Vert, bool]] = []   # (vert, is_original_v_placeholder)
        for f_i, f_j, e_t in transitions:
            row_list = strip_rows.get((id(e_t), id(v))) if e_t in bset else None
            if row_list:
                # orient rows from f_i side to f_j side
                if strip_face_fl.get(id(e_t)) is not f_i:
                    row_list = list(reversed(row_list))
                pts.extend((p, False) for p in row_list)
            else:
                pts.append((v, True))
        # drop v placeholders whose cyclic neighbours coincide (the adjacent
        # faces already meet at a shared merged attachment vertex)
        changed = True
        while changed and len(pts) > 3:
            changed = False
            m = len(pts)
            for k in range(m):
                if not pts[k][1]:
                    continue
                a = pts[(k - 1) % m][0]
                c = pts[(k + 1) % m][0]
                if a is c:
                    pts.pop(k)
                    changed = True
                    break
        pts = [p for p, _is_v in pts]
        dedup: List[Vert] = []
        for p in pts:
            if not dedup or p is not dedup[-1]:
                dedup.append(p)
        if len(dedup) > 1 and dedup[0] is dedup[-1]:
            dedup.pop()
        uniq: List[Vert] = []
        seen = set()
        for p in dedup:
            if id(p) not in seen:
                seen.add(id(p))
                uniq.append(p)
        if len(uniq) < 3:
            continue
        nrm = newell_normal([p.co for p in uniq])
        vnorm = np.zeros(3)
        for f in v.faces:
            vnorm += f.normal()
        if np.linalg.norm(vnorm) > EPS and float(np.dot(nrm, normalize(vnorm))) < 0:
            uniq = list(reversed(uniq))
        try:
            strip_faces.append(mesh.new_face(uniq))
        except MeshError:
            pass
    orient_consistent(mesh)
    cleanup(mesh)
    return strip_faces



def _flip_face(mesh: Mesh, f: Face) -> None:
    verts = f.verts()
    uvs = [l.uv for l in f.loops()]
    mesh.replace_face_verts(f, list(reversed(verts)),
                            uv=list(reversed(uvs)) if uvs and all(u is not None for u in uvs) else None)


def orient_consistent(mesh: Mesh, make_outward: bool = True) -> int:
    """Make face winding consistent across each connected component (BFS
    propagation over shared edges), then orient closed components outward by
    signed volume. Returns the number of faces flipped. Safe to run after any
    topological operation; requires manifold topology to fully succeed."""
    import collections

    faces = [f for f in mesh.faces if f is not None and f.loop is not None]
    live_ids = {id(f) for f in faces}
    visited = set()
    flips = 0
    for seed in faces:
        if id(seed) in visited:
            continue
        stack = [seed]
        visited.add(id(seed))
        while stack:
            f = stack.pop()
            for l in f.loops():
                e = l.e
                for l2 in e.loops:
                    g = l2.f
                    if (g is None or g is f or id(g) in visited
                            or id(g) not in live_ids):
                        continue  # stale loop from a removed face
                    # inconsistent if both faces traverse the edge from the
                    # same endpoint
                    if l2.v is l.v:
                        _flip_face(mesh, g)
                        flips += 1
                        l2 = next(l3 for l3 in e.loops if l3.f is g)  # refreshed
                    visited.add(id(g))
                    stack.append(g)
    if make_outward:
        # connected components via face adjacency
        adj: Dict[int, List[Face]] = {}
        for f in faces:
            adj[id(f)] = []
        for e in mesh.edges:
            fs = [l.f for l in e.loops if l.f is not None and id(l.f) in live_ids]
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    adj[id(fs[i])].append(fs[j])
                    adj[id(fs[j])].append(fs[i])
        seen = set()
        for seed in faces:
            if id(seed) in seen:
                continue
            comp = []
            dq = collections.deque([seed])
            seen.add(id(seed))
            while dq:
                f = dq.popleft()
                comp.append(f)
                for g in adj[id(f)]:
                    if id(g) not in seen:
                        seen.add(id(g))
                        dq.append(g)
            # signed volume contribution of this component
            vol6 = 0.0
            for f in comp:
                vs = [l.v.co for l in f.loops()]
                tris = _ear_clip(vs)
                vsa = np.asarray(vs, dtype=np.float64)
                for k in range(0, len(tris), 3):
                    p0, p1, p2 = vsa[tris[k]], vsa[tris[k + 1]], vsa[tris[k + 2]]
                    vol6 += float(np.dot(p0, np.cross(p1, p2)))
            if vol6 < 0.0:
                for f in comp:
                    _flip_face(mesh, f)
                flips += len(comp)
    return flips


def _strip_point(qL: Vert, qR: Vert, a: Vert, b: Vert, t_end: float, s: float,
                 profile: float) -> np.ndarray:
    """Point inside a bevel strip row.

    Quadratic Bezier across the width: endpoints are the two face offset
    lines, the control point slides from the chord midpoint toward the
    original edge spine by ``profile`` (0 = flat chamfer, 1 = full round).
    The curve hull is the triangle (qL, ctrl, qR), so it can never overshoot
    the adjacent faces.
    """
    pL = qL.co
    pR = qR.co
    spine = a.co + (b.co - a.co) * t_end
    mid = (pL + pR) * 0.5
    ctrl = mid + (spine - mid) * float(np.clip(profile, 0.0, 1.0))
    u = 1.0 - s
    return u * u * pL + 2 * u * s * ctrl + s * s * pR


def _cap_polygon(mesh: Mesh, v: Vert, bset: Set[Edge], att) -> List[Vert]:
    """Corner cap polygon around ``v`` formed by offset attachment points."""
    faces = _faces_around_vert_ordered(v)
    if not faces:
        return []
    pts: List[Vert] = []
    for f in faces:
        loops = f.loops()
        try:
            idx = next(i for i, l in enumerate(loops) if l.v is v)
        except StopIteration:
            continue
        e_out = loops[idx].e
        e_in = loops[idx - 1].e
        pts.append(att(f, v, e_out))
        if e_out not in bset:
            pts.append(v)
        else:
            pts.append(att(f, v, e_in))
    # dedupe consecutive (and wrap)
    dedup: List[Vert] = []
    for p in pts:
        if not dedup or p is not dedup[-1]:
            dedup.append(p)
    if len(dedup) > 1 and dedup[0] is dedup[-1]:
        dedup.pop()
    # unique by identity, keep first occurrences in order
    seen = set()
    uniq: List[Vert] = []
    for p in dedup:
        if id(p) not in seen:
            seen.add(id(p))
            uniq.append(p)
    if len(uniq) < 3:
        return []
    # orient: normal should agree with the average vertex normal
    poly = np.array([p.co for p in uniq])
    nrm = newell_normal(poly)
    vnorm = np.zeros(3)
    for f in faces:
        vnorm += f.normal()
    if np.linalg.norm(vnorm) > EPS and float(np.dot(nrm, normalize(vnorm))) < 0:
        uniq = list(reversed(uniq))
    return uniq


# ---------------------------------------------------------------------------
# loop cut & slide
# ---------------------------------------------------------------------------

def loop_cut(mesh: Mesh, edge: Edge, slide: float = 0.0) -> List[Vert]:
    """Cut across the edge ring of ``edge``; ``slide`` in [-0.95, 0.95] moves
    the new loop along the cut. Returns the new mid-line vertices."""
    ring, closed = mesh.edge_ring(edge)
    if len(ring) < 1:
        return []
    t = float(np.clip(0.5 + slide / 2.0, 0.02, 0.98))
    # crossed faces must be found BEFORE splitting (split_edge destroys edges)
    crossed: List[Tuple[Face, Edge, Edge]] = []
    n = len(ring)
    for i in range(n):
        if not closed and i == n - 1:
            break
        e0, e1 = ring[i], ring[(i + 1) % n]
        shared = [f for f in e0.faces if f in e1.faces]
        if shared:
            crossed.append((shared[0], e0, e1))
    mids: Dict[Edge, Vert] = {}
    for e in ring:
        mids[e] = mesh.split_edge(e, t)
    for f, e0, e1 in crossed:
        try:
            if f.size >= 4:
                mesh.split_face(f, mids[e0], mids[e1])
        except MeshError:
            pass
    return [mids[e] for e in ring]


# ---------------------------------------------------------------------------
# bridge edge loops
# ---------------------------------------------------------------------------

def bridge_edge_loops(mesh: Mesh, loop_a: Sequence[Vert], loop_b: Sequence[Vert],
                      cap: bool = False) -> List[Face]:
    """Bridge two closed vertex loops with a quad strip (optionally capping).

    Loops are resampled to a common vertex count, rotated for the best match,
    and wound consistently. Returns the created faces.
    """
    A = list(loop_a)
    B = list(loop_b)
    if len(A) < 2 or len(B) < 2:
        raise MeshError("bridge loops need >= 2 verts each")
    if len(A) != len(B):
        if len(B) > len(A):
            A = _refine_loop(mesh, A, len(B))
        else:
            B = _refine_loop(mesh, B, len(A))
    n = len(A)
    pa = np.array([v.co for v in A])
    pb = np.array([v.co for v in B])
    # best cyclic rotation
    best_off, best_d = 0, np.inf
    for off in range(n):
        d = float(np.linalg.norm(pa - np.roll(pb, -off, axis=0)))
        if d < best_d:
            best_d, best_off = d, off
    B = [B[(i + best_off) % n] for i in range(n)]
    pb = np.roll(pb, -best_off, axis=0)
    # consistent winding: quads (A_i, A_i+1, B_i+1, B_i) should face away from
    # the loop axis; test against the radial direction and flip B if needed
    ca = pa.mean(axis=0)
    test_i = int(np.argmax(np.linalg.norm(pa - ca, axis=1)))
    e1 = pa[(test_i + 1) % n] - pa[test_i]
    e2 = pb[test_i] - pa[test_i]
    nrm = np.cross(e1, e2)
    radial = pa[test_i] - ca
    if float(np.dot(nrm, radial)) < 0:
        B = list(reversed(B))
        pb = pb[::-1]
    faces: List[Face] = []
    for i in range(n):
        j = (i + 1) % n
        try:
            faces.append(mesh.new_face([A[i], A[j], B[j], B[i]]))
        except MeshError:
            pass
    orient_consistent(mesh)
    if cap:
        axis = pb.mean(axis=0) - pa.mean(axis=0)
        for loop in (A, B):
            pts = list(loop)
            nrm = newell_normal([v.co for v in pts])
            # cap faces outward: away from the other loop
            outward = (pa.mean(axis=0) - pb.mean(axis=0)) if loop is A else (pb.mean(axis=0) - pa.mean(axis=0))
            if np.linalg.norm(axis) > EPS and float(np.dot(nrm, outward)) < 0:
                pts = list(reversed(pts))
            try:
                faces.append(mesh.new_face(pts))
            except MeshError:
                pass
    return faces


def _refine_loop(mesh: Mesh, loop: List[Vert], target: int) -> List[Vert]:
    """Subdivide a vertex loop in place (splitting edges) to ``target`` verts."""
    n = len(loop)
    if target <= n:
        return loop
    pos = np.array([v.co for v in loop])
    seglen = np.linalg.norm(np.roll(pos, -1, axis=0) - pos, axis=1)
    total = float(seglen.sum()) or 1.0
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    targets = [total * k / target for k in range(target)]
    out: List[Vert] = []
    for i in range(n):
        v0 = loop[i]
        v1 = loop[(i + 1) % n]
        start, L = float(cum[i]), float(seglen[i])
        fracs = sorted({round((t - start) / L, 9) for t in targets
                        if start + 1e-7 < t < start + L - 1e-7})
        cur = v0
        prev_f = 0.0
        for f in fracs:
            t_local = (f - prev_f) / (1.0 - prev_f)
            conn = mesh.edges_between(cur, v1)
            if conn:
                mid = mesh.split_edge(conn[0], float(np.clip(t_local, 0.02, 0.98)))
            else:
                # naked vert loop (no faces yet): interpolate a new vert
                mid = mesh.new_vert(cur.co + (v1.co - cur.co) * float(np.clip(t_local, 0.02, 0.98)))
            out.append(cur)
            out.append(mid)
            prev_f = f
            cur = mid
        out.append(cur)
    if len(out) > 1 and out[0] is out[-1]:
        out.pop()
    return out


# ---------------------------------------------------------------------------
# bisect (knife by plane)
# ---------------------------------------------------------------------------

def bisect_plane(mesh: Mesh, point: Sequence[float], normal: Sequence[float],
                 fill: bool = False, clear_outer: bool = False,
                 clear_inner: bool = False) -> List[Face]:
    """Split all faces by the plane (point, normal).

    ``clear_outer`` / ``clear_inner`` delete the faces on that side of the
    plane (outer = positive normal side); ``fill`` caps the resulting hole.
    Returns created cap faces (when filled).
    """
    point = np.asarray(point, dtype=np.float64)
    normal = normalize(np.asarray(normal, dtype=np.float64))

    def dist(co: np.ndarray) -> float:
        return float(np.dot(co - point, normal))

    # 1) split edges that cross the plane
    crossing_edges = []
    for e in list(mesh.edges):
        if e is None or not e.loops:
            continue
        d0, d1 = dist(e.v0.co), dist(e.v1.co)
        if (d0 > EPS and d1 < -EPS) or (d0 < -EPS and d1 > EPS):
            t = d0 / (d0 - d1)
            crossing_edges.append((e, float(np.clip(t, 0.0, 1.0))))
    for e, t in crossing_edges:
        try:
            mesh.split_edge(e, t)
        except MeshError:
            pass

    def face_crossed(f: Face) -> bool:
        ds = [dist(l.v.co) for l in f.loops()]
        return (min(ds) < -EPS and max(ds) > EPS)

    # 2) split crossed faces at their plane verts (recursively)
    def split_face_once(f: Face) -> List[Face]:
        loops = f.loops()
        plane_loops = [l for l in loops if abs(dist(l.v.co)) <= 1e-7]
        if len(plane_loops) < 2:
            return [f]
        va, vb = plane_loops[0].v, plane_loops[1].v
        try:
            fa, fb = mesh.split_face(f, va, vb)
        except MeshError:
            return [f]
        return [fa, fb]

    done = set()
    changed = True
    while changed:
        changed = False
        for f in list(mesh.faces):
            if f is None or id(f) in done:
                continue
            if not face_crossed(f):
                continue
            result = split_face_once(f)
            done.add(id(f))
            for nf in result:
                if face_crossed(nf):
                    changed = True
                else:
                    done.add(id(nf))

    caps: List[Face] = []
    if clear_outer or clear_inner:
        for f in list(mesh.faces):
            if f is None:
                continue
            d = dist(f.center())
            if clear_outer and d > EPS:
                mesh.remove_face(f)
            if clear_inner and d < -EPS:
                mesh.remove_face(f)
        cleanup(mesh)
        if fill:
            for cycle in mesh.boundary_edge_cycles():
                if all(abs(dist(v.co)) <= 1e-6 for v in cycle):
                    caps.append(fill_loop(mesh, cycle, normal=-normal if clear_outer else normal))
    elif fill:
        # fill planar boundary cycles on both sides
        for cycle in mesh.boundary_edge_cycles():
            if all(abs(dist(v.co)) <= 1e-6 for v in cycle):
                caps.append(fill_loop(mesh, cycle, normal=normal))
    orient_consistent(mesh)
    mesh._touch()
    return caps


# ---------------------------------------------------------------------------
# dissolve
# ---------------------------------------------------------------------------

def dissolve_verts(mesh: Mesh, verts: Iterable[Vert]) -> int:
    """Dissolve vertices: merge their surrounding faces into single polygons.

    Returns the number of verts dissolved. Non-manifold fans are skipped.
    """
    count = 0
    for v in list(dict.fromkeys(verts)):
        if v is None or not v.edges:
            continue
        faces = v.faces
        if not faces:
            continue
        boundary_edges = [e for e in v.edges if len(e.loops) == 1]
        if len(boundary_edges) > 2:
            continue  # non-manifold fan
        if len(faces) == 1:
            # pole inside a single face: just remove the vert from the face
            f = faces[0]
            loops = f.loops()
            if len(loops) <= 3:
                continue
            idx = next(i for i, l in enumerate(loops) if l.v is v)
            new_cycle = [loops[(idx + k) % len(loops)].v for k in range(1, len(loops))]
            mesh.replace_face_verts(f, new_cycle)
            for e in list(v.edges):
                try:
                    mesh.remove_edge(e)
                except MeshError:
                    pass
            mesh.remove_vert(v)
            count += 1
            continue
        # fan of several faces: boundary cycle = other verts of boundary edges,
        # ordered by angle around v
        if len(boundary_edges) != 2 and not mesh.is_watertight():
            pass  # allow interior verts of closed meshes (0 boundary edges)
        avg_n = normalize(np.mean([f.normal() for f in faces], axis=0))
        ring_edges = [e for e in v.edges
                      if all(l.f in faces for l in e.loops)]
        # boundary of the fan: edges with a face NOT containing v, or boundary edges
        fan_boundary = []
        for e in v.edges:
            fs = e.faces
            if len(fs) == 1 or any(f not in faces for f in fs):
                fan_boundary.append(e)
        if len(fan_boundary) == 0:
            continue  # v is fully interior in a closed fan -> creates a hole; skip
        # order by angle around v
        t = np.cross(avg_n, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(t) < EPS:
            t = np.cross(avg_n, np.array([1.0, 0.0, 0.0]))
        t = normalize(t)
        b = np.cross(avg_n, t)

        def ang(e: Edge) -> float:
            d = e.other_vert(v).co - v.co
            return math.atan2(float(np.dot(d, b)), float(np.dot(d, t)))

        ordered = sorted(fan_boundary, key=ang)
        cycle = [e.other_vert(v) for e in ordered]
        # remove all faces around v, interior edges, then v
        for f in faces:
            mesh.remove_face(f)
        for e in list(v.edges):
            try:
                mesh.remove_edge(e)
            except MeshError:
                pass
        mesh.remove_vert(v)
        try:
            nf = mesh.new_face(cycle)
            nrm = newell_normal([p.co for p in cycle])
            if float(np.dot(nrm, avg_n)) < 0:
                mesh.remove_face(nf)
                mesh.new_face(list(reversed(cycle)))
            count += 1
        except MeshError:
            pass
    cleanup(mesh)
    return count


def dissolve_edges(mesh: Mesh, edges: Iterable[Edge]) -> int:
    """Merge the two faces of each edge into one polygon. Returns count."""
    count = 0
    for e in list(dict.fromkeys(edges)):
        if e is None or len(e.loops) != 2:
            continue
        la, lb = e.loops
        fa, fb = la.f, lb.f
        if fa is None or fb is None or fa is fb:
            continue
        a, b = la.v, la.next.v          # A traverses a -> b
        # B must traverse b -> a (consistent orientation)
        if not (lb.v is b and lb.next.v is a):
            lb2 = next((l for l in e.loops if l is not la), None)
            if lb2 is None:
                continue
            a, b = lb2.v, lb2.next.v    # ensure ordering from B's perspective
        cycle = []
        l = la.next
        guard = 0
        while l is not la and guard < 10000:
            cycle.append(l.v)
            l = l.next
            guard += 1
        l = lb.next
        guard = 0
        while l is not lb and guard < 10000:
            cycle.append(l.v)
            l = l.next
            guard += 1
        ids = [id(v) for v in cycle]
        if len(set(ids)) != len(ids) or len(cycle) < 3:
            continue
        mesh.remove_face(fa)
        mesh.remove_face(fb)
        try:
            mesh.remove_edge(e)
        except MeshError:
            pass
        try:
            mesh.new_face(cycle)
            count += 1
        except MeshError:
            pass
    cleanup(mesh)
    return count


# ---------------------------------------------------------------------------
# triangulate / fill / delete
# ---------------------------------------------------------------------------

def triangulate_faces(mesh: Mesh, faces: Optional[Iterable[Face]] = None) -> int:
    """Ear-clip faces into triangles. Returns number of faces processed."""
    targets = list(mesh.faces) if faces is None else list(dict.fromkeys(faces))
    count = 0
    for f in targets:
        if f is None or f.size <= 3:
            continue
        loops = f.loops()
        uvs = [l.uv for l in loops]
        verts = [l.v for l in loops]
        mat, smooth = f.mat, f.smooth
        tris = _ear_clip([v.co for v in verts])
        mesh.remove_face(f)
        for k in range(0, len(tris), 3):
            tri = [verts[tris[k]], verts[tris[k + 1]], verts[tris[k + 2]]]
            uv = None
            if all(u is not None for u in uvs):
                uv = [uvs[tris[k]], uvs[tris[k + 1]], uvs[tris[k + 2]]]
            try:
                mesh.new_face(tri, mat=mat, smooth=smooth, uv=uv)
            except MeshError:
                pass
        count += 1
    return count


def fill_loop(mesh: Mesh, cycle: Sequence[Vert], normal: Optional[Sequence[float]] = None) -> Face:
    """Fill a closed vertex loop with an ngon face (oriented by ``normal``)."""
    cycle = list(cycle)
    if len(cycle) < 3:
        raise MeshError("fill needs >= 3 verts")
    f = mesh.new_face(cycle)
    if normal is not None:
        nrm = newell_normal([v.co for v in cycle])
        if float(np.dot(nrm, np.asarray(normal, dtype=np.float64))) < 0:
            mesh.remove_face(f)
            f = mesh.new_face(list(reversed(cycle)))
    return f


def delete_faces(mesh: Mesh, faces: Iterable[Face], cleanup_orphans: bool = True) -> None:
    mesh.remove_faces(list(dict.fromkeys(faces)))
    if cleanup_orphans:
        cleanup(mesh)


# ---------------------------------------------------------------------------
# laplacian smoothing (used by the smooth modifier and sculpt tools)
# ---------------------------------------------------------------------------

def smooth_vertices_laplacian(mesh: Mesh, factor: float = 0.5, iterations: int = 1,
                              verts: Optional[Iterable[Vert]] = None,
                              pin_boundary: bool = True) -> None:
    """Explicit uniform Laplacian smoothing (per iteration: v += f * (avg_nb - v))."""
    target = list(mesh.verts) if verts is None else list(dict.fromkeys(verts))
    ids = set(id(v) for v in target)
    for _ in range(max(int(iterations), 0)):
        new_co: Dict[int, np.ndarray] = {}
        for v in target:
            if v is None or not v.edges:
                continue
            if pin_boundary and v.is_boundary:
                continue
            nbs = v.neighbors()
            if not nbs:
                continue
            avg = np.mean([b.co for b in nbs], axis=0)
            new_co[id(v)] = v.co + (avg - v.co) * factor
        for v in target:
            c = new_co.get(id(v))
            if c is not None:
                v.co = c
        mesh._touch()
