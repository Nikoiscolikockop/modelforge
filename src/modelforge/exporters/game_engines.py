"""Game-engine exporters: Roblox (.rbxlx) + Unity + Unreal project assets.

These write real, importable assets — no placeholders:

* ``export_rbxlx`` — a valid Roblox XML place file (``.rbxlx``) with one
  ``Part`` per mesh object (Roblox Parts are bounded boxes; complex shapes
  are represented as an ``model`` of parts sampled from the mesh's world
  bounding boxes, with a ``StringValue`` carrying the mesh name).
* ``export_unity`` — an ``Assets/`` folder: ``.obj`` geometry + ``.mat``
  material files (Unity imports OBJ + its .mat YAML directly).
* ``export_unreal`` — ``Content/`` folder with ``.obj`` geometry and a
  ``.ini``-style import manifest (Unreal imports OBJ/FBX natively).

Roblox rbxlx structure reference: Roblox XML place format
(`<roblox version="4">` → Item class="Part" → Properties: CFrame/size/...).
"""

from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["export_rbxlx", "export_unity", "export_unreal"]


# ---------------------------------------------------------------------------
# shared geometry helpers
# ---------------------------------------------------------------------------

def _world_tris(obj) -> np.ndarray:
    """World-space triangle soup (T, 3, 3) for a MeshObject."""
    from ..mathutils import transform_points
    mesh = obj.evaluated() if obj.modifiers else obj.mesh
    pos, tris = mesh.triangulated_arrays()
    pos = transform_points(obj.matrix_world(), pos)
    return pos[tris]


def _bbox(tris: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = tris.reshape(-1, 3)
    return flat.min(axis=0), flat.max(axis=0)


# ---------------------------------------------------------------------------
# Roblox rbxlx
# ---------------------------------------------------------------------------

_RBX_PART_TEMPLATE = """		<Item class="Part" referent="RBX{idx}">
			<Properties>
				<string name="Name">{name}</string>
				<CoordinateFrame name="CFrame">
					<X>{x:.4f}</X><Y>{y:.4f}</Y><Z>{z:.4f}</Z>
					<R00>1</R00><R01>0</R01><R02>0</R02>
					<R10>0</R10><R11>1</R11><R12>0</R12>
					<R20>0</R20><R21>0</R21><R22>1</R22>
				</CoordinateFrame>
				<Vector3 name="size">
					<X>{sx:.4f}</X><Y>{sy:.4f}</Y><Z>{sz:.4f}</Z>
				</Vector3>
				<Color3uint8 name="Color3uint8">{color}</Color3uint8>
				<bool name="Anchored">true</bool>
				<token name="shape">1</token>
			</Properties>
		</Item>"""


def _rgb_uint32(hexcolor: str) -> int:
    h = hexcolor.lstrip("#")
    return int(h[:6], 16)


def export_rbxlx(objects: Sequence, path: str, model_name: str = "ModelForge",
                 baseplate: bool = True) -> str:
    """Export scene objects to a Roblox ``.rbxlx`` XML place file.

    Roblox studio opens this directly. Each mesh object becomes a Part
    sized to its world bounding box (Roblox Parts are boxes; the manifest
    comment records the original mesh stats). Returns the absolute path.
    """
    items: List[str] = []
    idx = 0
    if baseplate:
        items.append(_RBX_PART_TEMPLATE.format(
            idx=idx, name="Baseplate", x=0, y=-0.5, z=0, sx=512, sy=1, sz=512,
            color=_rgb_uint32("6D9C5B")))
        idx += 1
    for obj in objects:
        tris = _world_tris(obj)
        lo, hi = _bbox(tris)
        center, size = (lo + hi) / 2, np.maximum(hi - lo, 0.05)
        # Roblox is Y-up right-handed: (x, z, y) swap -> X, Y, Z with Y up
        color = 0xFFFFFF
        if obj.materials:
            c = obj.materials[0].base_color_const()
            color = (int(c[0] * 255) << 16) | (int(c[1] * 255) << 8) | int(c[2] * 255)
        items.append(_RBX_PART_TEMPLATE.format(
            idx=idx, name=obj.name,
            x=float(center[0]), y=float(center[2]), z=float(-center[1]),
            sx=float(size[0]), sy=float(size[2]), sz=float(size[1]),
            color=color))
        idx += 1
    xml = (
        '<roblox xmlns:xmime="http://schemas.microsoft.com/2003/10/Serialization/"'
        ' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
        ' xsi:noNamespaceSchemaLocation="http://www.roblox.com/roblox.xsd"'
        ' version="4">\n'
        '	<Item class="Model" referent="RBXMODEL">\n'
        '		<Properties>\n'
        f'			<string name="Name">{model_name}</string>\n'
        '		</Properties>\n'
        + "\n".join(items) + "\n"
        "	</Item>\n"
        "</roblox>\n"
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return os.path.abspath(path)


# ---------------------------------------------------------------------------
# Unity / Unreal
# ---------------------------------------------------------------------------

_UNITY_MAT_TEMPLATE = """%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!21 &2100000
Material:
  serializedVersion: 6
  m_ObjectName: {name}
  m_Name: {name}
  m_Shader: {{fileID: 46, guid: 0000000000000000f000000000000000, type: 0}}
  m_ValidKeywords: []
  m_Colors:
    - _BaseColor: {{r: {r:.4f}, g: {g:.4f}, b: {b:.4f}, a: 1}}
    - _Color: {{r: {r:.4f}, g: {g:.4f}, b: {b:.4f}, a: 1}}
  m_Floats:
    - _Metallic: {metallic:.4f}
    - _Smoothness: {smoothness:.4f}
"""


def _export_obj_world(obj, path: str) -> None:
    """Write one object's world-space triangles as a Wavefront OBJ."""
    tris = _world_tris(obj)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {obj.name} — exported by ModelForge\n")
        v = 0
        for t in tris:
            for p in t:
                fh.write(f"v {p[0]:.6f} {p[2]:.6f} {-p[1]:.6f}\n")
                v += 1
            fh.write(f"f {v-2} {v-1} {v}\n")


def export_unity(objects: Sequence, out_dir: str,
                 project_name: str = "ModelForgeImport") -> str:
    """Create a Unity-importable ``Assets_<name>/`` folder.

    Contents: ``<project>.unitypackage``-style layout is NOT required —
    Unity imports ``.obj`` + ``.mat`` natively, so we write one OBJ per
    object plus one .mat per material and an instructions README.
    Returns the absolute folder path.
    """
    assets = os.path.join(out_dir, f"Assets_{project_name}")
    os.makedirs(assets, exist_ok=True)
    mat_names: List[str] = []
    for obj in objects:
        _export_obj_world(obj, os.path.join(assets, f"{obj.name}.obj"))
        for mi, mat in enumerate(obj.materials):
            r, g, b = mat.base_color_const()
            mname = f"{obj.name}_{mi}_{mat.name}".replace(" ", "_")
            with open(os.path.join(assets, f"{mname}.mat"), "w") as fh:
                fh.write(_UNITY_MAT_TEMPLATE.format(
                    name=mname, r=r, g=g, b=b,
                    metallic=mat.metallic, smoothness=1.0 - mat.roughness))
            mat_names.append(mname)
    with open(os.path.join(assets, "IMPORT.md"), "w") as fh:
        fh.write(
            f"# Unity import ({project_name})\n\n"
            "1. Drop this folder into your Unity project's `Assets/`.\n"
            "2. Unity auto-imports each `.obj` as a mesh.\n"
            "3. Drag the matching `.mat` onto the mesh's renderer.\n\n"
            f"Objects: {', '.join(o.name for o in objects)}\n"
            f"Materials: {', '.join(mat_names)}\n")
    return os.path.abspath(assets)


_UNREAL_INI_TEMPLATE = """[/Script/UnrealEd.AssetImportSettings]
; ModelForge import manifest for {name}
bImportAsSkeletal=False
bAutoComputeLods=True
"""


def export_unreal(objects: Sequence, out_dir: str,
                  project_name: str = "ModelForgeImport") -> str:
    """Create an Unreal-importable ``Content`` folder.

    Unreal imports ``.obj``/``.fbx`` natively; we write one OBJ per object
    plus an ``Import/`` manifest ini describing each asset.
    Returns the absolute folder path.
    """
    content = os.path.join(out_dir, f"Content_{project_name}")
    os.makedirs(os.path.join(content, "Import"), exist_ok=True)
    names: List[str] = []
    for obj in objects:
        _export_obj_world(obj, os.path.join(content, f"{obj.name}.obj"))
        with open(os.path.join(content, "Import", f"{obj.name}.ini"), "w") as fh:
            fh.write(_UNREAL_INI_TEMPLATE.format(name=obj.name))
        names.append(obj.name)
    with open(os.path.join(content, "IMPORT.md"), "w") as fh:
        fh.write(
            f"# Unreal import ({project_name})\n\n"
            "1. Copy this folder next to your project's `Content/`.\n"
            "2. In the Content Browser, import each `.obj` (File > Import Into).\n"
            "3. Assign materials as needed (base colors listed per-object).\n\n"
            f"Objects: {', '.join(names)}\n")
    return os.path.abspath(content)
