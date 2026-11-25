"""Scene graph: objects, parenting, modifier stacks, grounding helpers, export.

The :class:`Scene` is the top-level container AI agents work with:

    scene = mf.Scene()
    body = scene.add_lathe("Body", profile=[(0,0),(0.5,0.1),(0.5,1.0),(0,1.1)])
    body.add_modifier("SUBSURF", levels=2)
    lid = scene.add_cube("Lid", size=(1, 1, 0.2))
    lid.snap_to(body, face="top", gap=0.01)
    scene.export("model.glb")
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .halfedge import Mesh
from .mathutils import (axis_angle_matrix, mat4_decompose, translation_matrix,
                        transform_points, rot_x, rot_y, rot_z)
from .modifiers import Modifier, apply_modifier
from .materials import Material
from . import primitives as _prim
from . import surfaces as _surf
from . import meshops as _mo


class MeshObject:
    """A scene object: mesh + world transform + modifier stack + materials."""

    def __init__(self, scene: "Scene", name: str, mesh: Mesh,
                 matrix: Optional[np.ndarray] = None,
                 materials: Optional[List[Material]] = None,
                 parent: Optional["MeshObject"] = None) -> None:
        self.scene = scene
        self.name = name
        self.mesh = mesh
        self.matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=np.float64)
        self.modifiers: List[Modifier] = []
        self.materials: List[Material] = materials or [Material(name)]
        self.parent = parent
        self.skin = None  # (Armature, (indices, weights)) set by attach_armature

    # -- transforms ------------------------------------------------------------

    def transform(self, M: np.ndarray) -> "MeshObject":
        self.matrix = np.asarray(M, dtype=np.float64) @ self.matrix
        return self

    def move(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "MeshObject":
        return self.transform(translation_matrix((dx, dy, dz)))

    def rotate(self, axis: str = "z", angle: float = 0.0,
               origin: Optional[Sequence[float]] = None) -> "MeshObject":
        """Rotate by ``angle`` **radians** about ``axis`` (use rotate_deg for degrees)."""
        fn = {"x": rot_x, "y": rot_y, "z": rot_z}[axis.lower()]
        R = fn(angle)
        if origin is not None:
            o = np.asarray(origin, dtype=np.float64)
            return self.transform(translation_matrix(o) @ R @ translation_matrix(-o))
        return self.transform(R)

    def rotate_deg(self, axis: str = "z", angle_deg: float = 0.0,
                   origin: Optional[Sequence[float]] = None) -> "MeshObject":
        """Rotate by ``angle_deg`` degrees (convenience wrapper over rotate)."""
        import math as _math
        return self.rotate(axis, _math.radians(angle_deg), origin=origin)

    def scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None,
              origin: Optional[Sequence[float]] = None) -> "MeshObject":
        sy = sx if sy is None else sy
        sz = sx if sz is None else sz
        S = np.diag([sx, sy, sz, 1.0])
        if origin is not None:
            o = np.asarray(origin, dtype=np.float64)
            return self.transform(translation_matrix(o) @ S @ translation_matrix(-o))
        return self.transform(S)

    # -- queries -----------------------------------------------------------------

    def get_bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """World-space AABB (evaluated mesh)."""
        m = self.evaluated() if self.modifiers else self.mesh
        pos = transform_points(self.matrix_world(), m.positions)
        return pos.min(axis=0), pos.max(axis=0)

    def center(self) -> np.ndarray:
        lo, hi = self.get_bounding_box()
        return (lo + hi) / 2

    def matrix_world(self) -> np.ndarray:
        if self.parent is not None:
            return self.parent.matrix_world() @ self.matrix
        return self.matrix

    # -- spatial grounding ---------------------------------------------------------

    def snap_to(self, target: "MeshObject", face: str = "top", gap: float = 0.0) -> "MeshObject":
        """Place this object flush against ``target`` (e.g. face="top" puts it
        on top with ``gap`` clearance)."""
        tlo, thi = target.get_bounding_box()
        slo, shi = self.get_bounding_box()
        c = self.center() - (slo + shi) / 2  # keep current xy alignment
        if face == "top":
            dz = thi[2] + gap - shi[2]
            d = np.array([c[0], c[1], dz])
        elif face == "bottom":
            dz = tlo[2] - gap - slo[2]
            d = np.array([c[0], c[1], dz])
        elif face == "left":
            d = np.array([tlo[0] - gap - slo[0], c[1], c[2]])
        elif face == "right":
            d = np.array([thi[0] + gap - shi[0], c[1], c[2]])
        elif face == "front":
            d = np.array([c[0], tlo[1] - gap - slo[1], c[2]])
        elif face == "back":
            d = np.array([c[0], thi[1] + gap - shi[1], c[2]])
        else:
            raise ValueError(f"unknown face {face!r}")
        return self.move(*d)

    def sit_on(self, z: float = 0.0, gap: float = 0.0) -> "MeshObject":
        lo, _ = self.get_bounding_box()
        return self.move(0.0, 0.0, z + gap - lo[2])

    # -- modifiers -------------------------------------------------------------------

    def add_modifier(self, kind: str, **params) -> "MeshObject":
        self.modifiers.append(Modifier(kind, dict(params)))
        return self

    def evaluated(self) -> Mesh:
        """Deep copy of the mesh with the modifier stack applied."""
        m = self.mesh.copy()
        for mod in self.modifiers:
            mod.apply(m)
        return m

    # -- skinning -----------------------------------------------------------------

    def attach_armature(self, armature, falloff: float = 2.0,
                        max_influences: int = 4) -> "MeshObject":
        from .armature import auto_weights

        self.skin = (armature, auto_weights(self.mesh, armature, falloff=falloff,
                                            max_influences=max_influences))
        return self

    # -- selection -------------------------------------------------------------

    def select_verts(self, by: str = "all", **kw):
        from .selectors import Selection
        v, e, f = _parse(self.mesh, by, kw)
        return Selection(self.mesh, v, e, f)

    def select_edges(self, by: str = "all", **kw):
        from .selectors import Selection
        v, e, f = _parse(self.mesh, by, kw)
        return Selection(self.mesh, v, e, f)

    def select_faces(self, by: str = "all", **kw):
        from .selectors import Selection
        v, e, f = _parse(self.mesh, by, kw)
        return Selection(self.mesh, v, e, f)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<MeshObject {self.name!r} V={len(self.mesh.verts)} F={len(self.mesh.faces)}>"


def _parse(mesh: Mesh, by: str, kw: dict):
    from .selectors import parse_selector

    seed = kw.pop("seed", None)
    region = kw.pop("region", None)
    v, e, f = parse_selector(mesh, by, region=region, seed=seed)
    return v, e, f


class Scene:
    """Container for objects + materials, with export and snapshot."""

    def __init__(self, name: str = "Scene") -> None:
        self.name = name
        self.objects: Dict[str, MeshObject] = {}
        self.materials: List[Material] = []

    # -- creation ----------------------------------------------------------------

    def add(self, name: str, mesh: Mesh, materials: Optional[List[Material]] = None,
            parent: Optional[MeshObject] = None) -> MeshObject:
        if name in self.objects:
            raise ValueError(f"object {name!r} already exists")
        obj = MeshObject(self, name, mesh, materials=materials, parent=parent)
        self.objects[name] = obj
        return obj

    def add_cube(self, name: str, size=(1, 1, 1), **kw) -> MeshObject:
        return self.add(name, _prim.cube(size), **kw)

    def add_sphere(self, name: str, radius=1.0, segments=32, rings=16, **kw) -> MeshObject:
        return self.add(name, _prim.uv_sphere(segments, rings, radius), **kw)

    def add_icosphere(self, name: str, radius=1.0, subdivisions=2, **kw) -> MeshObject:
        return self.add(name, _prim.ico_sphere(subdivisions, radius), **kw)

    def add_cylinder(self, name: str, radius=0.5, depth=1.0, vertices=32, **kw) -> MeshObject:
        return self.add(name, _prim.cylinder(vertices, radius, depth), **kw)

    def add_torus(self, name: str, major=1.0, minor=0.3, major_segments=32,
                  minor_segments=16, **kw) -> MeshObject:
        return self.add(name, _prim.torus(major_segments, minor_segments, major, minor), **kw)

    def add_lathe(self, name: str, profile, segments=32, **kw) -> MeshObject:
        return self.add(name, _surf.lathe(profile, segments), **kw)

    def add_sweep(self, name: str, profile, path, **kw) -> MeshObject:
        return self.add(name, _surf.sweep(profile, path, **{k: v for k, v in kw.items()
                                                            if k in ("twist", "taper", "closed_path")}), **kw)

    def add_pipe(self, name: str, path, radius=0.1, segments=16, **kw) -> MeshObject:
        return self.add(name, _surf.pipe(path, radius, segments), **kw)

    def add_extruded_polygon(self, name: str, points2d, depth=0.2, **kw) -> MeshObject:
        return self.add(name, _surf.extrude_polygon(points2d, depth), **kw)

    def add_loft(self, name: str, sections, **kw) -> MeshObject:
        return self.add(name, _surf.loft(sections, **{k: v for k, v in kw.items()
                                                      if k in ("cap_start", "cap_end", "closed_path")}), **kw)

    def material(self, name: str = "Material", **kw) -> Material:
        mat = Material(name, **kw)
        self.materials.append(mat)
        return mat

    def parent(self, child: MeshObject, parent: MeshObject) -> None:
        child.parent = parent

    def clear(self) -> None:
        self.objects.clear()

    # -- inspection ------------------------------------------------------------

    def check_intersections(self, a: MeshObject, b: MeshObject) -> bool:
        """True if the evaluated solids of ``a`` and ``b`` actually intersect.

        Uses an exact CSG intersection (manifold3d) when available and falls
        back to a triangle-level test otherwise. Triangle-touching (flush
        faces) counts as intersecting with tolerance.
        """
        from .spatial import mesh_mesh_intersecting

        ma = a.evaluated() if a.modifiers else a.mesh
        mb = b.evaluated() if b.modifiers else b.mesh
        va, ta = ma.triangulated_arrays()
        vb, tb = mb.triangulated_arrays()
        va = transform_points(a.matrix_world(), va)
        vb = transform_points(b.matrix_world(), vb)
        try:
            import manifold3d as _m3d
            from .booleans import _to_triman

            wa = va - a.matrix_world()[:3, 3]  # back to local for weld quality
            ma_ = _m3d.Manifold(_m3d.Mesh(vert_properties=wa.astype("float32"),
                                          tri_verts=ta.astype("uint32")))
            mb_ = _m3d.Manifold(_m3d.Mesh(vert_properties=vb.astype("float32"),
                                          tri_verts=tb.astype("uint32")))
            inter = ma_ ^ mb_
            return bool(inter.volume() > 1e-9) or bool(inter.num_tri() > 0)
        except Exception:
            return bool(mesh_mesh_intersecting(va, ta, vb, tb))

    def summary(self) -> dict:
        out = {"name": self.name, "objects": []}
        for obj in self.objects.values():
            m = obj.evaluated() if obj.modifiers else obj.mesh
            lo, hi = obj.get_bounding_box()
            out["objects"].append({
                "name": obj.name,
                "verts": len(m.verts), "faces": len(m.faces),
                "manifold": m.is_manifold(), "watertight": m.is_watertight(),
                "modifiers": [mod.kind for mod in obj.modifiers],
                "bbox_min": [round(float(x), 4) for x in lo],
                "bbox_max": [round(float(x), 4) for x in hi],
            })
        return out

    # -- export / snapshot ---------------------------------------------------------

    def _export_objects(self) -> List[dict]:
        out = []
        for i, obj in enumerate(self.objects.values()):
            m = obj.evaluated() if obj.modifiers else obj.mesh
            out.append({"name": obj.name, "mesh": m, "matrix": obj.matrix_world(),
                        "materials": obj.materials, "skin": obj.skin, "parent": -1})
        return out

    def export(self, path: str, fmt: Optional[str] = None) -> str:
        """Export the evaluated scene: ``.glb`` / ``.obj`` / ``.stl`` / ``.scene``."""
        from .exporters import export_glb, export_obj, export_stl

        fmt = fmt or path.rsplit(".", 1)[-1].lower()
        if fmt == "glb":
            return export_glb(self._export_objects(), path, scene_name=self.name)
        if fmt == "obj":
            return export_obj(self._merged_mesh(), path)
        if fmt == "stl":
            return export_stl(self._merged_mesh(), path)
        if fmt == "scene":
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=1)
            return path
        raise ValueError(f"unknown export format {fmt!r}")

    # -- game-engine / media exports (v0.2) -----------------------------------

    def export_rbxlx(self, path: str, resolution: int = 20,
                     include_baseplate: bool = True, spawn: bool = True,
                     ui_style: str = "modern_dark",
                     only: Optional[Sequence[str]] = None) -> str:
        """Roblox Studio place file (anchored Parts + modern UI)."""
        from .roblox import export_rbxlx as _rbx

        return _rbx(self, path, resolution=resolution,
                    include_baseplate=include_baseplate, spawn=spawn,
                    ui_style=ui_style, only=only)

    def export_fbx(self, path: str, only: Optional[Sequence[str]] = None,
                   scale: float = 100.0) -> str:
        """ASCII FBX 6.1 (Unity/Unreal/Blender import; cm, Z-up)."""
        from .fbx import export_fbx as _fbx

        return _fbx(self, path, only=only, scale=scale)

    def export_unity_package(self, path: str, model_name: str = "MF_Model",
                             include_ui: bool = True) -> str:
        """Unity .unitypackage: FBX + runtime uGUI HUD + editor menu."""
        from .unity import export_unity_package as _upkg

        return _upkg(self, path, model_name=model_name, include_ui=include_ui)

    def export_unreal(self, out_dir: str, name: str = "MF_Model",
                      include_ui: bool = True,
                      only: Optional[Sequence[str]] = None) -> str:
        """Unreal folder: FBX + editor Python import script + Slate HUD."""
        from .unreal import export_unreal as _ue

        return _ue(self, out_dir, name=name, include_ui=include_ui, only=only)

    def render_video(self, out_path: str, frames: int = 90, fps: int = 30,
                     size: Tuple[int, int] = (1280, 720)) -> Dict:
        """360-degree turntable MP4 (see modelforge.video for full control)."""
        from .video import turntable

        return turntable(self, out_path, frames=frames, fps=fps, size=size)

    def _merged_mesh(self) -> Mesh:
        merged = Mesh(self.name)
        for obj in self.objects.values():
            m = obj.evaluated() if obj.modifiers else obj.mesh
            part = m.copy()
            part.transform(obj.matrix_world())
            merged.merge_from(part)
        return merged

    def snapshot(self, path: str = "snapshot.png", size: int = 512,
                 views: Sequence[str] = ("front", "side", "persp", "wireframe")) -> str:
        from .render.snapshot import scene_snapshot

        return scene_snapshot(self, path, size=size, views=views)

    # -- serialization -------------------------------------------------------------

    def to_dict(self) -> dict:
        d = {"name": self.name, "objects": []}
        for obj in self.objects.values():
            d["objects"].append({
                "name": obj.name,
                "mesh": obj.mesh.to_dict(),
                "matrix": [[float(x) for x in row] for row in obj.matrix],
                "modifiers": [{"kind": m.kind, "params": m.params} for m in obj.modifiers],
                "parent": obj.parent.name if obj.parent else None,
            })
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        s = cls(d.get("name", "Scene"))
        tmp = {}
        for od in d["objects"]:
            m = Mesh.from_dict(od["mesh"])
            tmp[od["name"]] = (m, od)
        for name, (m, od) in tmp.items():
            parent = s.objects.get(od.get("parent")) if od.get("parent") else None
            obj = s.add(name, m, parent=parent)
            obj.matrix = np.asarray(od.get("matrix") or np.eye(4))
            for md in od.get("modifiers", []):
                obj.add_modifier(md["kind"], **md.get("params", {}))
        return s
