"""Semantic selection and fluent editing operations (the AI-facing API).

Meshes gain ``select_verts / select_edges / select_faces`` returning a
:class:`Selection` that supports Blender-style chained edits:

    mesh.select_faces(by="z>0.5").extrude(distance=0.2).inset(0.05)
    mesh.select_edges(by="boundary", region="top").bevel(width=0.02, segments=3)

Selector DSL (``by=``):
  * ``"all"``, ``"boundary"``, ``"sharp"`` (crease >= 0.5 or marked sharp)
  * ``"normal:+z"`` (face normal dominance along an axis, |dot| > 0.6)
  * ``"z>0.5"``, ``"x<=-1"``, ``"0<y<2"``  (axis range expressions)
  * ``"top" / "bottom" / "left" / "right" / "front" / "back"`` (bbox bands)
  * ``"near:(x, y, z), r"`` (sphere query)
  * ``"material:2"``, ``"ring"`` (edge ring through the first edge),
    ``"loop"`` (edge loop through the first edge)
Selections also support ``grow()`` / ``shrink()``.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .halfedge import Edge, Face, Loop, Mesh, MeshError, Vert
from . import meshops as _mo
from .mathutils import EPS

__all__ = ["Selection", "parse_selector", "apply_selector"]


# ---------------------------------------------------------------------------
# selector parsing
# ---------------------------------------------------------------------------

_RANGE_RE = re.compile(r"^([xyz])([<>]=?|==)\s*(-?[\d.]+)$")
_BAND_RE = re.compile(r"^([xyz])\s*(<>|-<>)\s*(-?[\d.]+)\s*[,]\s*(-?[\d.]+)$")
_NEAR_RE = re.compile(r"^near:\s*\(?\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)?\s*,?\s*r?=?\s*([\d.]+)?$", re.I)


def _faces_in_region(mesh: Mesh, region: str) -> Set[int]:
    lo, hi = mesh.bounding_box()
    center = (lo + hi) / 2
    span = np.maximum(hi - lo, 1e-9)
    out = set()
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        c = f.center()
        if region == "top" and c[2] > center[2]:
            out.add(id(f))
        elif region == "bottom" and c[2] < center[2]:
            out.add(id(f))
        elif region == "left" and c[0] < center[0]:
            out.add(id(f))
        elif region == "right" and c[0] > center[0]:
            out.add(id(f))
        elif region == "front" and c[1] < center[1]:
            out.add(id(f))
        elif region == "back" and c[1] > center[1]:
            out.add(id(f))
    return out


def _match_scalar(expr: str, values: np.ndarray) -> np.ndarray:
    m = _RANGE_RE.match(expr.strip())
    if not m:
        raise ValueError(f"cannot parse selector expression {expr!r}")
    axis, op, rhs = m.group(1), m.group(2), float(m.group(3))
    col = {"x": 0, "y": 1, "z": 2}[axis]
    v = values[:, col]
    if op == ">":
        return v > rhs
    if op == ">=":
        return v >= rhs
    if op == "<":
        return v < rhs
    if op == "<=":
        return v <= rhs
    return np.isclose(v, rhs)


def parse_selector(mesh: Mesh, by: str, region: Optional[str] = None,
                   seed: Optional[Edge] = None) -> Tuple[Set[int], Set[int], Set[int]]:
    """Parse ``by`` against the mesh; returns ``(vert_ids, edge_ids, face_ids)`` by identity."""
    kind = by.strip().lower()
    vset: Set[int] = set()
    eset: Set[int] = set()
    fset: Set[int] = set()

    if kind == "all":
        fset = {id(f) for f in mesh.faces if f is not None and f.loop is not None}
    elif kind == "boundary":
        for e in mesh.edges:
            if e is not None and e.is_boundary:
                eset.add(id(e))
                fset.add(id(e.faces[0])) if e.faces else None
                for v in e.verts:
                    vset.add(id(v))
    elif kind == "sharp":
        for e in mesh.edges:
            if e is not None and (e.sharp or e.crease >= 0.5):
                eset.add(id(e))
    elif kind.startswith("normal:"):
        ax = kind.split(":", 1)[1].strip().lower()
        sign = 1.0
        if ax[0] in "+-":
            sign = -1.0 if ax[0] == "-" else 1.0
            ax = ax[1:]
        col = "xyz".index(ax)
        for f in mesh.faces:
            if f is None or f.loop is None:
                continue
            n = f.normal()
            if sign * n[col] > 0.6:
                fset.add(id(f))
    elif _NEAR_RE.match(kind):
        m = _NEAR_RE.match(kind)
        p = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))])
        r = float(m.group(4) or 0.1)
        pos = mesh.positions
        for v in mesh.verts:
            if v is not None and np.linalg.norm(v.co - p) <= r:
                vset.add(id(v))
    else:
        # axis range: "z>0.5", "0<y<2", bands: "top"...
        if kind in ("top", "bottom", "left", "right", "front", "back"):
            fset = _faces_in_region(mesh, kind)
        else:
            m = _BAND_RE.match(kind)
            if m:
                ax, _, a, b = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
                col = "xyz".index(ax)
                pos = mesh.positions
                mask = (pos[:, col] > min(a, b)) & (pos[:, col] < max(a, b))
                vset = {id(v) for v, k in zip(mesh.verts, mask) if v is not None and k}
            else:
                mm = re.match(r"^([xyz])\s*(<|<=|>|>=)\s*(-?[\d.]+)$", kind)
                if mm:
                    pos = mesh.positions
                    mask = _match_scalar(kind, pos)
                    vset = {id(v) for v, k in zip(mesh.verts, mask) if v is not None and k}
                elif re.match(r"^([xyz])\s*(<|<=)\s*(-?[\d.]+)\s*<\s*([-\d.]+)$", kind):
                    mm2 = re.match(r"^([xyz])\s*(<|<=)\s*(-?[\d.]+)\s*<\s*([-\d.]+)$", kind)
                    ax, _, a, b = mm2.group(1), mm2.group(2), float(mm2.group(3)), float(mm2.group(4))
                    col = "xyz".index(ax)
                    pos = mesh.positions
                    mask = (pos[:, col] > a) & (pos[:, col] < b)
                    vset = {id(v) for v, k in zip(mesh.verts, mask) if v is not None and k}
                else:
                    raise ValueError(f"unknown selector {by!r}; see AI_SDK_SPEC.md")
        if region:
            reg = _faces_in_region(mesh, region)
            fset &= reg

    if kind == "ring" and seed is not None:
        ring, _closed = mesh.edge_ring(seed)
        eset = {id(e) for e in ring}
        for e in ring:
            for v in e.verts:
                vset.add(id(v))
            for f in e.faces:
                fset.add(id(f))
    if kind == "loop" and seed is not None:
        loop, _closed = mesh.edge_loop(seed)
        eset = {id(e) for e in loop}
        for e in loop:
            for v in e.verts:
                vset.add(id(v))

    return vset, eset, fset


def apply_selector(mesh: Mesh, kind: str, current_v: Set[int], current_e: Set[int],
                   current_f: Set[int], seed: Optional[Edge] = None):
    return parse_selector(mesh, kind, seed=seed)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

class Selection:
    """A mutable subset of a mesh with fluent editing operations."""

    def __init__(self, mesh: Mesh, verts: Optional[Set[int]] = None,
                 edges: Optional[Set[int]] = None, faces: Optional[Set[int]] = None,
                 seed: Optional[Edge] = None) -> None:
        self.mesh = mesh
        self.verts: Set[int] = verts or set()
        self.edges: Set[int] = edges or set()
        self.faces: Set[int] = faces or set()
        self.seed = seed

    # -- introspection -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.verts) + len(self.edges) + len(self.faces)

    def counts(self) -> dict:
        return {"verts": len(self.verts), "edges": len(self.edges), "faces": len(self.faces)}

    def face_objects(self) -> List[Face]:
        return [f for f in self.mesh.faces if f is not None and id(f) in self.faces]

    def edge_objects(self) -> List[Edge]:
        return [e for e in self.mesh.edges if e is not None and id(e) in self.edges]

    def vert_objects(self) -> List[Vert]:
        return [v for v in self.mesh.verts if v is not None and id(v) in self.verts]

    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        pts = [v.co for v in self.vert_objects()]
        if not pts:
            pts = [c for f in self.face_objects() for c in [f.center()]]
        arr = np.asarray(pts) if pts else np.zeros((1, 3))
        return arr.min(axis=0), arr.max(axis=0)

    # -- region filter -------------------------------------------------------

    def region(self, name: str) -> "Selection":
        reg = _faces_in_region(self.mesh, name)
        return Selection(self.mesh, self.verts, self.edges, self.faces & reg, self.seed)

    # -- neighborhood --------------------------------------------------------

    def grow(self, steps: int = 1) -> "Selection":
        for _ in range(max(steps, 1)):
            new_v = set(self.verts)
            for v in self.vert_objects():
                for e in v.edges:
                    o = e.other_vert(v)
                    if o is not None:
                        new_v.add(id(o))
            for f in self.face_objects():
                for l in f.loops():
                    new_v.add(id(l.v))
            new_f = set(self.faces)
            for v in self.vert_objects():
                for f in v.faces:
                    new_f.add(id(f))
            self.verts, self.faces = new_v, new_f
        return self

    def shrink(self, steps: int = 1) -> "Selection":
        for _ in range(max(steps, 1)):
            keep_f = set()
            for f in self.face_objects():
                if all(id(l.v) in self.verts for l in f.loops()):
                    keep_f.add(id(f))
            self.faces = keep_f
            new_v = set()
            for f in self.face_objects():
                for l in f.loops():
                    new_v.add(id(l.v))
            self.verts = new_v
        return self

    # -- editing operations ----------------------------------------------------

    def extrude(self, distance: Optional[float] = None,
                vector: Optional[Sequence[float]] = None) -> "Selection":
        faces = self.face_objects()
        if not faces:
            raise ValueError("extrude needs a face selection")
        new_faces = _mo.extrude_faces(self.mesh, faces, vector=vector,
                                      distance=distance or 0.0)
        sel = Selection(self.mesh)
        for f in new_faces:
            sel.faces.add(id(f))
            for l in f.loops():
                sel.verts.add(id(l.v))
        return sel

    def inset(self, thickness: float = 0.05, depth: float = 0.0,
              individual: bool = False) -> "Selection":
        faces = self.face_objects()
        inner = _mo.inset_faces(self.mesh, faces, thickness=thickness,
                                depth=depth, individual=individual)
        sel = Selection(self.mesh)
        for f in inner:
            sel.faces.add(id(f))
        return sel

    def bevel(self, width: float = 0.02, segments: int = 1, profile: float = 1.0,
              clamp: bool = True) -> "Selection":
        edges = self.edge_objects()
        _mo.bevel_edges(self.mesh, edges, width=width, segments=segments,
                        profile=profile, clamp=clamp)
        return Selection(self.mesh)

    def loop_cut(self, slide: float = 0.0) -> "Selection":
        edges = self.edge_objects()
        if not edges:
            raise ValueError("loop_cut needs an edge selection")
        mids = _mo.loop_cut(self.mesh, edges[0], slide)
        sel = Selection(self.mesh)
        for v in mids:
            sel.verts.add(id(v))
        return sel

    def bridge(self, other: Optional["Selection"] = None, cap: bool = False) -> "Selection":
        if other is not None:
            faces = _mo.bridge_edge_loops(self.mesh, self.vert_objects(),
                                          other.vert_objects(), cap=cap)
        else:
            cycles = self.mesh.boundary_edge_cycles()
            if len(cycles) < 2:
                raise ValueError("bridge needs two boundary loops")
            faces = _mo.bridge_edge_loops(self.mesh, cycles[0], cycles[1], cap=cap)
        sel = Selection(self.mesh)
        for f in faces:
            sel.faces.add(id(f))
        return sel

    def dissolve(self) -> "Selection":
        _mo.dissolve_verts(self.mesh, self.vert_objects())
        _mo.dissolve_edges(self.mesh, self.edge_objects())
        return Selection(self.mesh)

    def delete(self) -> None:
        _mo.delete_faces(self.mesh, self.face_objects())

    def move(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Selection":
        d = np.asarray([dx, dy, dz], dtype=np.float64)
        for v in self.vert_objects():
            v.co = v.co + d
        self.mesh._touch()
        return self

    def flatten(self, axis: str = "z", factor: float = 1.0) -> "Selection":
        col = "xyz".index(axis)
        pts = [v.co[col] for v in self.vert_objects()]
        if not pts:
            return self
        target = float(np.mean(pts))
        for v in self.vert_objects():
            v.co[col] = v.co[col] * (1 - factor) + target * factor
        self.mesh._touch()
        return self

    def merge_by_distance(self, tol: float = 1e-5) -> int:
        return _mo.weld(self.mesh, tol)

    def set_material(self, index: int) -> "Selection":
        for f in self.face_objects():
            f.mat = int(index)
        return self

    def shade_smooth(self, smooth: bool = True) -> "Selection":
        for f in self.face_objects():
            f.smooth = smooth
        return self
