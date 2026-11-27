"""4-view contact-sheet snapshots for AI visual feedback loops."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from typing import Dict

from ..materials import Material
from ..render.raster import ViewSpec, render_meshes

__all__ = ["scene_snapshot", "mesh_snapshot", "snapshot_to_parts"]


def snapshot_to_parts(scene) -> List[dict]:
    """Convert a scene into rasterizer parts (evaluated meshes, world space)."""
    from ..mathutils import transform_points

    parts = []
    for obj in scene.objects.values():
        m = obj.evaluated() if obj.modifiers else obj.mesh
        pos, tris = m.triangulated_arrays()
        pos = transform_points(obj.matrix_world(), pos)
        corner_attrs = []
        colors = []
        mats = obj.materials or [Material(obj.name)]
        # per-face color from the face's material slot
        tri_face = []
        k = 0
        for f in m.faces:
            if f is None or f.loop is None:
                continue
            mat = mats[f.mat] if f.mat < len(mats) else mats[0]
            col = np.asarray(mat.base_color_const(), dtype=np.float64)
            n_tri = 1 if f.size == 3 else (2 if f.size == 4 else max(f.size - 2, 1))
            colors.extend([col] * n_tri)
        normals = m.vertex_normals()
        metallic = float(mats[0].metallic) if mats else 0.0
        parts.append({"positions": pos, "tris": tris, "colors": np.asarray(colors),
                      "normals": normals, "metallic": metallic})
    return parts


def scene_snapshot(scene, path: str = "snapshot.png", size: int = 512,
                   views: Sequence[str] = ("front", "side", "persp", "wireframe")) -> str:
    """Render a labeled contact sheet of the scene. Returns the path."""
    parts = snapshot_to_parts(scene)
    cells = []
    for name in views:
        direction = ViewSpec.VIEWS.get(name, ViewSpec.VIEWS["persp"])
        mode = "wireframe" if name == "wireframe" else "shaded"
        img = render_meshes(parts, size=size, mode=mode, direction=direction)
        cells.append((name, img))
    sheet = _compose(cells, size)
    sheet.save(path)
    return path


def mesh_snapshot(mesh, path: str = "snapshot.png", size: int = 512,
                  views: Sequence[str] = ("front", "side", "persp", "wireframe"),
                  color=(0.62, 0.65, 0.7), metallic: float = 0.0) -> str:
    """Snapshot a single mesh (standalone helper)."""
    pos, tris = mesh.triangulated_arrays()
    colors = []
    for f in mesh.faces:
        if f is None or f.loop is None:
            continue
        n_tri = 1 if f.size == 3 else (2 if f.size == 4 else max(f.size - 2, 1))
        colors.extend([np.asarray(color)] * n_tri)
    parts = [{"positions": pos, "tris": tris, "colors": np.asarray(colors),
              "normals": mesh.vertex_normals(), "metallic": metallic}]
    cells = []
    for name in views:
        direction = ViewSpec.VIEWS.get(name, ViewSpec.VIEWS["persp"])
        mode = "wireframe" if name == "wireframe" else "shaded"
        cells.append((name, render_meshes(parts, size=size, mode=mode, direction=direction)))
    _compose(cells, size).save(path)
    return path


def _compose(cells, size: int) -> Image.Image:
    n = len(cells)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    label_h = 26
    sheet = Image.new("RGB", (cols * size, rows * (size + label_h)), (12, 12, 14))
    draw = ImageDraw.Draw(sheet)
    for k, (name, img) in enumerate(cells):
        r, c = divmod(k, cols)
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        sheet.paste(im, (c * size, r * (size + label_h) + label_h))
        draw.text((c * size + 8, r * (size + label_h) + 6), name.upper(),
                  fill=(200, 205, 215))
    return sheet
