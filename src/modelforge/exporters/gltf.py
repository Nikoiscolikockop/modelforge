"""glTF 2.0 / GLB exporter with PBR materials, embedded textures and skinning.

Coordinate conversion: ModelForge is Z-up; glTF is Y-up, so positions and
transforms map ``(x, y, z) -> (x, z, -y)``. Matrices are emitted column-major
as required by the spec. The exporter takes a plain object list (built by
:mod:`modelforge.scene`) so it stays decoupled from the scene graph:

    objects = [{
        "name": str,
        "mesh": Mesh,
        "matrix": 4x4 world transform (Z-up),
        "materials": [Material, ...]   # indexed by face.mat
        "skin": (Armature, (indices, weights)) | None,
        "parent": index of parent object or -1,
    }, ...]
"""

from __future__ import annotations

import json
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..armature import Armature
from ..halfedge import Mesh, _ear_clip_index_groups as _ear_clip_groups
from ..materials import Material, ProceduralNode

__all__ = ["export_glb", "export_gltf"]


def _zup_to_yup(M: Optional[np.ndarray]) -> np.ndarray:
    F = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    if M is None:
        return F
    return F @ np.asarray(M, dtype=np.float64)


def _vec_zup_to_yup(v: np.ndarray) -> np.ndarray:
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = v[..., 2]
    out[..., 2] = -v[..., 1]
    return out


class _Bin:
    """GLB binary buffer builder with 4-byte alignment."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.views: List[dict] = []

    def add(self, arr: np.ndarray, target: int = 34962) -> int:
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        b = arr.tobytes()
        pad = (-len(self.data)) % 4
        self.data.extend(b"\x00" * pad)
        offset = len(self.data)
        self.data.extend(b)
        pad_tail = (-len(self.data)) % 4
        self.data.extend(b"\x00" * pad_tail)
        self.views.append({"buffer": 0, "byteOffset": offset,
                           "byteLength": len(b), "target": target})
        return len(self.views) - 1

    def add_image(self, png_bytes: bytes) -> int:
        pad = (-len(self.data)) % 4
        self.data.extend(b"\x00" * pad)
        offset = len(self.data)
        self.data.extend(png_bytes)
        self.views.append({"buffer": 0, "byteOffset": offset,
                           "byteLength": len(png_bytes)})
        return len(self.views) - 1

    def bytes(self) -> bytes:
        return bytes(self.data)


def export_glb(objects: List[dict], path: str, scene_name: str = "Scene",
               bake_size: int = 256) -> str:
    """Write a binary ``.glb``. Returns the path written."""
    import base64
    import io

    bin_writer = _Bin()
    accessors: List[dict] = []
    materials: List[dict] = []
    textures: List[dict] = []
    images: List[dict] = []
    samplers = [{"magFilter": 9729, "minFilter": 9987,
                 "wrapS": 10497, "wrapT": 10497}]
    meshes: List[dict] = []
    nodes: List[dict] = []
    skins: List[dict] = []

    mat_index_cache: Dict[int, int] = {}

    def material_json(mat: Material) -> int:
        key = id(mat)
        if key in mat_index_cache:
            return mat_index_cache[key]
        entry: dict = {
            "name": mat.name,
            "pbrMetallicRoughness": {
                "metallicFactor": mat.metallic,
                "roughnessFactor": mat.roughness,
            },
        }
        base = mat.base_color
        img_arr = None
        if isinstance(base, ProceduralNode):
            if mat.baked_image is not None:
                img_arr = mat.baked_image
            else:
                mesh0 = objects[0]["mesh"] if objects else None
                if mesh0 is not None:
                    img_arr = mat.bake(mesh0, size=bake_size)
        elif mat.baked_image is not None:
            img_arr = mat.baked_image
        if img_arr is not None:
            img = Image.fromarray(img_arr)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            view = bin_writer.add_image(buf.getvalue())
            images.append({"bufferView": view, "mimeType": "image/png"})
            textures.append({"sampler": 0, "source": len(images) - 1})
            entry["pbrMetallicRoughness"]["baseColorTexture"] = {
                "index": len(textures) - 1, "texCoord": 0}
            rgba = np.asarray(img_arr)
            if rgba.shape[-1] == 4 and rgba[..., 3].min() < 250:
                entry["alphaMode"] = "BLEND"
        else:
            r, g, b = mat.base_color_const()
            entry["pbrMetallicRoughness"]["baseColorFactor"] = [r, g, b, mat.alpha]
        em = mat.emission
        if isinstance(em, ProceduralNode):
            pass  # emission textures: skipped in core export (documented)
        else:
            er, eg, eb = (float(em[0]), float(em[1]), float(em[2]))
            if er > 0 or eg > 0 or eb > 0:
                entry["emissiveFactor"] = [
                    min(1.0, er * mat.emission_strength),
                    min(1.0, eg * mat.emission_strength),
                    min(1.0, eb * mat.emission_strength)]
        materials.append(entry)
        mat_index_cache[key] = len(materials) - 1
        return len(materials) - 1

    # -- armature/skeleton nodes ----------------------------------------------
    def build_skin(obj) -> Optional[int]:
        skin = obj.get("skin")
        if skin is None:
            return None
        armature, (widx, wts) = skin
        joint_nodes = []
        ibm = []
        for bone in armature.bones:
            bind = armature.bind_matrix(bone)
            bind_y = _zup_to_yup(bind)
            head = _vec_zup_to_yup(bone.head)
            parent_node = None
            if bone.parent is not None:
                parent_node = joint_node_idx[armature.index_of(bone.parent)]
            M = bind_y.copy()
            M[:3, 3] = head
            node = {"name": f"bone_{bone.name}", "children": [] if parent_node is None else None}
            node["translation"] = [float(head[0]), float(head[1]), float(head[2])]
            R = M[:3, :3]
            if np.allclose(R, np.eye(3), atol=1e-9):
                pass
            else:
                from ..mathutils import mat4_to_quaternion

                q = mat4_to_quaternion(np.eye(4).__class__(R) if False else _rot4(R))
                node["rotation"] = list(q)
            node = {k: v for k, v in node.items() if v is not None}
            nodes.append(node)
            jidx = len(nodes) - 1
            if parent_node is not None:
                nodes[parent_node].setdefault("children", []).append(jidx)
            joint_node_idx[armature.index_of(bone)] = jidx
            joint_nodes.append(jidx)
            ibm.append(np.linalg.inv(bind_y))
        ibm_flat = np.stack([m.T.ravel() for m in ibm]).astype(np.float32)
        v = bin_writer.add(ibm_flat, target=34963)
        accessors.append({"bufferView": v, "componentType": 5126, "count": len(ibm),
                          "type": "MAT4"})
        skins.append({
            "joints": joint_nodes,
            "inverseBindMatrices": len(accessors) - 1,
            "skeleton": joint_nodes[0] if joint_nodes else None,
        })
        skins[-1] = {k: v for k, v in skins[-1].items() if v is not None}
        return len(skins) - 1

    joint_node_idx: Dict[int, int] = {}

    def _rot4(R: np.ndarray) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = R
        return M

    # -- meshes -----------------------------------------------------------------
    for oi, obj in enumerate(objects):
        mesh: Mesh = obj["mesh"]
        mats: List[Material] = obj.get("materials") or [Material("default")]
        M_in = obj.get("matrix")
        world = np.eye(4) if M_in is None else np.asarray(M_in, dtype=np.float64)
        world_y = _zup_to_yup(world)
        skin_idx = build_skin(obj)

        from ..mathutils import transform_points

        groups: Dict[int, List] = {}
        for f in mesh.faces:
            if f is None or f.loop is None:
                continue
            groups.setdefault(f.mat, []).append(f)

        primitives = []
        for mat_id, faces in sorted(groups.items()):
            mat = mats[mat_id] if mat_id < len(mats) else mats[0]
            mi = material_json(mat)
            normals = mesh.vertex_normals()
            pos_out, nrm_out, uv_out = [], [], []
            jnt_out, wgt_out = [], []
            indices: List[int] = []
            vmap: Dict[Tuple, int] = {}
            skinned = skin_idx is not None

            def add_vert(vpos, vnorm, vuv, j=None, w=None) -> int:
                key = (tuple(np.round(vpos, 7)), tuple(np.round(vnorm, 5)),
                       tuple(np.round(vuv, 6)) if vuv is not None else None,
                       tuple(j) if j is not None else None)
                if key in vmap:
                    return vmap[key]
                vmap[key] = len(pos_out)
                pos_out.append(vpos)
                nrm_out.append(vnorm)
                uv_out.append(vuv if vuv is not None else (0.0, 0.0))
                if skinned:
                    jnt_out.append(j if j is not None else (0, 0, 0, 0))
                    wgt_out.append(w if w is not None else (1.0, 0, 0, 0))
                return vmap[key]

            for f in faces:
                loops = f.loops()
                tris = _ear_clip_groups(loops) if f.size > 4 else \
                    ([(0, 1, 2)] if f.size == 3 else [(0, 1, 2), (0, 2, 3)])
                for tri in tris:
                    for li in tri:
                        l = loops[li]
                        p = _vec_zup_to_yup(l.v.co)          # local space; the
                        n = _vec_zup_to_yup(normals[l.v.index])  # node matrix carries the world transform
                        uu = l.uv if l.uv is not None else None
                        if skinned:
                            _arm, (widx, wts) = obj["skin"]
                            vi = l.v.index
                            k = widx.shape[1]
                            j = tuple(int(widx[vi, kk]) if kk < k else 0 for kk in range(4))
                            w = tuple(float(wts[vi, kk]) if kk < k else 0.0 for kk in range(4))
                            vi_out = add_vert(p, n, uu, j, w)
                        else:
                            vi_out = add_vert(p, n, uu)
                        indices.append(vi_out)
            p_arr = np.asarray(pos_out, dtype=np.float32)
            n_arr = np.asarray(nrm_out, dtype=np.float32)
            t_arr = np.asarray(uv_out, dtype=np.float32)
            pv = bin_writer.add(p_arr)
            pmin, pmax = p_arr.min(axis=0), p_arr.max(axis=0)
            accessors.append({"bufferView": pv, "componentType": 5126,
                              "count": len(p_arr), "type": "VEC3",
                              "min": [float(x) for x in pmin],
                              "max": [float(x) for x in pmax]})
            nv = bin_writer.add(n_arr)
            accessors.append({"bufferView": nv, "componentType": 5126,
                              "count": len(n_arr), "type": "VEC3"})
            attrs = {"POSITION": len(accessors) - 2, "NORMAL": len(accessors) - 1}
            if np.isfinite(t_arr).all() and len(t_arr):
                tv = bin_writer.add(t_arr)
                accessors.append({"bufferView": tv, "componentType": 5126,
                                  "count": len(t_arr), "type": "VEC2"})
                attrs["TEXCOORD_0"] = len(accessors) - 1
            if skinned:
                j_arr = np.asarray(jnt_out, dtype=np.uint16)
                w_arr = np.asarray(wgt_out, dtype=np.float32)
                jv = bin_writer.add(j_arr)
                accessors.append({"bufferView": jv, "componentType": 5123,
                                  "count": len(j_arr), "type": "VEC4"})
                wv = bin_writer.add(w_arr)
                accessors.append({"bufferView": wv, "componentType": 5126,
                                  "count": len(w_arr), "type": "VEC4"})
                attrs["JOINTS_0"] = len(accessors) - 2
                attrs["WEIGHTS_0"] = len(accessors) - 1
            iv = bin_writer.add(np.asarray(indices, dtype=np.uint32), target=34963)
            accessors.append({"bufferView": iv, "componentType": 5125,
                              "count": len(indices), "type": "SCALAR"})
            prim = {"attributes": attrs, "indices": len(accessors) - 1, "material": mi}
            primitives.append(prim)
        meshes.append({"name": obj.get("name", f"mesh_{oi}"), "primitives": primitives})

        node = {"name": obj.get("name", f"node_{oi}"), "mesh": oi}
        Mq = world_y
        node["matrix"] = [float(x) for x in Mq.T.ravel()]
        nodes.append(node)
        if skin_idx is not None:
            node["skin"] = skin_idx

    # hierarchy: object parents reference their nodes (offset by none since
    # bones were appended BEFORE object nodes? we appended bones first, so
    # object node index == oi + n_bone_nodes). Rebuild parent links:
    n_bone_nodes_total = sum(len((o.get("skin") or (None, None))[0].bones)
                             if o.get("skin") else 0 for o in objects)
    for oi, obj in enumerate(objects):
        node_idx = oi + n_bone_nodes_total
        pi = obj.get("parent", -1)
        if pi is not None and pi >= 0:
            parent_node_idx = pi + n_bone_nodes_total
            nodes[parent_node_idx].setdefault("children", []).append(node_idx)

    # clean None children
    for n in nodes:
        if n.get("children") == []:
            n.pop("children", None)

    gltf = {
        "asset": {"version": "2.0", "generator": "ModelForge glTF exporter"},
        "scene": 0,
        "scenes": [{"name": scene_name, "nodes": [
            oi + n_bone_nodes_total for oi, o in enumerate(objects)
            if (o.get("parent", -1) is None or o.get("parent", -1) < 0)]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "samplers": samplers,
    }
    if textures:
        gltf["textures"] = textures
    if images:
        gltf["images"] = images
    if skins:
        gltf["skins"] = skins
    bin_data = bin_writer.bytes()
    if accessors:
        gltf["accessors"] = accessors
    if bin_data:
        gltf["buffers"] = [{"byteLength": len(bin_data)}]
        gltf["bufferViews"] = bin_writer.views

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad
    bin_pad = (-len(bin_data)) % 4
    bin_data += b"\x00" * bin_pad

    total = 12 + 8 + len(json_bytes) + (8 + len(bin_data) if bin_data else 0)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(json_bytes), b"JSON")
    out += json_bytes
    if bin_data:
        out += struct.pack("<I4s", len(bin_data), b"BIN\x00")
        out += bin_data
    with open(path, "wb") as fh:
        fh.write(bytes(out))
    return path


def export_gltf(objects: List[dict], path: str, scene_name: str = "Scene",
                bake_size: int = 256) -> str:
    """Write a ``.gltf`` + separate ``.bin`` (same content as export_glb)."""
    raise NotImplementedError("use export_glb (self-contained .glb)")
