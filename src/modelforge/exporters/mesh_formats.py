"""Mesh exporters: Wavefront OBJ and binary STL.

The glTF/GLB exporter (PBR materials + skins) and the native ``.scene`` JSON
format are under active development; see docs/ARCHITECTURE.md for the plan.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..halfedge import Mesh

__all__ = ["export_obj", "export_stl"]


def export_obj(mesh: Mesh, path: str, mtl_name: Optional[str] = None) -> str:
    """Write a Wavefront ``.obj`` (vertices, normals, UVs, polygon faces).

    Returns the path written.
    """
    lines = ["# Exported by PolyForge", f"o {mesh.name}"]
    if mtl_name:
        lines.append(f"mtllib {mtl_name}.mtl")
        lines.append(f"usemtl {mtl_name}")
    pos = mesh.positions
    for p in pos:
        lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    normals = mesh.vertex_normals()
    for n in normals:
        lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
    v_uv = 0
    uv_lines = []
    uv_index = {}  # per (face, corner) index
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        for l in f.loops():
            if l.uv is not None:
                v_uv += 1
                uv_lines.append(f"vt {l.uv[0]:.6f} {l.uv[1]:.6f}")
                uv_index[(f.index, id(l))] = v_uv
    lines.extend(uv_lines)
    vn_base = 1
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        chunks = []
        vi = 1
        # OBJ indices are 1-based; count verts seen so far by walking faces
        for l in f.loops():
            vi = l.v.index + 1
            ni = vi  # normals aligned per-vertex
            if id(l) in [k for k in uv_index if k[0] == f.index]:
                pass
            ui = uv_index.get((f.index, id(l)))
            if ui:
                chunks.append(f"{vi}/{ui}/{ni}")
            else:
                chunks.append(f"{vi}//{ni}")
        lines.append("f " + " ".join(chunks))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def export_stl(mesh: Mesh, path: str) -> str:
    """Write a binary STL (triangulated, per-face normals). Returns the path."""
    pos, tris = mesh.triangulated_arrays()
    n_tris = len(tris)
    header = b"PolyForge binary STL".ljust(80, b" ")
    data = np.zeros(n_tris, dtype=np.dtype([
        ("normal", "<f4", 3),
        ("verts", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]))
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(lens < 1e-12, 1.0, lens)
    data["normal"] = n
    data["verts"] = np.stack([v0, v1, v2], axis=1)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.uint32(n_tris).tobytes())
        fh.write(data.tobytes())
    return path
