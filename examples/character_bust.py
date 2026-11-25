"""Stylized character bust: lofted head cross-sections, swept nose and ears,
inset eyes, neck + shoulders, hair cap via shrinkwrap + displacement, finished
with Catmull-Clark subdivision and organic materials.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

import modelforge as mf
from modelforge.materials import TexNoise
from modelforge.mathutils import translation_matrix
from modelforge.curves import circle_points


def _ring(rx, ry, z, n=16, cx=0.0):
    pts = circle_points(1.0, n)
    return np.column_stack([cx + pts[:, 0] * rx, pts[:, 1] * ry, np.full(n, z)])


def main() -> mf.Scene:
    scene = mf.Scene("Bust")

    skin = scene.material("skin",
                          base_color=TexNoise(8, 3, (0.62, 0.42, 0.32), (0.78, 0.55, 0.42)),
                          roughness=0.55, metallic=0.0)
    hair = scene.material("hair", base_color=(0.12, 0.09, 0.07), roughness=0.75)
    eye_w = scene.material("eye_white", base_color=(0.92, 0.92, 0.9), roughness=0.15)
    eye_i = scene.material("iris", base_color=(0.15, 0.25, 0.4), roughness=0.1,
                           metallic=0.1)
    stone = scene.material("plinth", base_color=(0.35, 0.33, 0.30), roughness=0.6)

    # head: lofted elliptical cross-sections (skull -> cheeks -> jaw)
    sections = [
        _ring(0.20, 0.24, 1.60, 20),   # cranium top
        _ring(0.24, 0.26, 1.50, 20),
        _ring(0.26, 0.25, 1.38, 20),   # brow
        _ring(0.24, 0.27, 1.24, 20),   # cheeks
        _ring(0.17, 0.22, 1.10, 20),   # jaw
        _ring(0.09, 0.12, 1.02, 20),   # chin
    ]
    head = mf.surfaces.loft(sections, cap_start=True, cap_end=True, name="Head")
    head.select_faces(by="all").set_material(0)
    # stylized nose: swept teardrop along the face
    nose_path = [(0.0, -0.235, 1.30), (0.0, -0.265, 1.24), (0.0, -0.27, 1.18), (0.0, -0.255, 1.14)]
    nose = mf.surfaces.pipe(nose_path, radius=0.045, segments=10, taper=0.35, caps=True)
    head_merged = mf.halfedge.Mesh("Head")
    head_merged.merge_from(head)
    head_merged.merge_from(nose)
    from modelforge.meshops import weld as _weld
    _weld(head_merged, 1e-4)
    # ears
    for sx in (-1, 1):
        ear_path = [(sx * 0.22, 0.0, 1.30), (sx * 0.27, 0.0, 1.26), (sx * 0.26, 0.0, 1.20)]
        ear = mf.surfaces.pipe(ear_path, radius=0.05, segments=8, taper=0.2, caps=True)
        head_merged.merge_from(ear)
    _weld(head_merged, 1e-4)
    # smooth the fused organic form
    mf.modifiers.catmull_clark(head_merged, levels=1)
    head_obj = scene.add("Head", head_merged, materials=[skin])

    # eyes: two spheres inset in sockets
    for sx in (-1, 1):
        eye = mf.primitives.uv_sphere(16, 8, 0.045)
        eye_obj = scene.add(f"Eye{'L' if sx > 0 else 'R'}", eye,
                            materials=[eye_w] + [eye_i] * 0 or [eye_w])
        eye_obj.move(sx * 0.10, -0.21, 1.30)
        iris = mf.surfaces.lathe([(0.0, 0.0), (0.02, 0.0), (0.02, 0.004), (0.0, 0.006)],
                                 segments=12)
        ir = scene.add(f"Iris{'L' if sx > 0 else 'R'}", iris, materials=[eye_i])
        ir.move(sx * 0.10, -0.253, 1.30).rotate("x", math.pi / 2)

    # neck + shoulders plinth
    neck = mf.surfaces.lathe([(0.0, 0.0), (0.09, 0.0), (0.095, 0.1), (0.10, 0.22), (0.0, 0.24)],
                             segments=24)
    neck_obj = scene.add("Neck", neck, materials=[skin])
    neck_obj.move(0.0, 0.0, 0.72)
    plinth = mf.surfaces.lathe([(0.0, 0.0), (0.30, 0.0), (0.32, 0.05), (0.28, 0.1),
                                (0.30, 0.16), (0.0, 0.16)], segments=32)
    plinth_obj = scene.add("Plinth", plinth, materials=[stone])
    plinth_obj.sit_on(0.0)

    # hair cap: shrunken displaced shell over the cranium
    hair_mesh = mf.surfaces.lathe([(0.0, 1.42), (0.16, 1.48), (0.235, 1.55),
                                   (0.225, 1.62), (0.10, 1.68), (0.0, 1.70)],
                                  segments=24)
    mf.modifiers.displace(hair_mesh, strength=0.015, scale=18, seed=4)
    hair_obj = scene.add("Hair", hair_mesh, materials=[hair])

    print("=== Bust summary ===")
    for o in scene.summary()["objects"]:
        print(f"  {o['name']:<8} V={o['verts']:>5} F={o['faces']:>5} watertight={o['watertight']}")
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "bust.png"), size=640)
    scene.export(os.path.join(out_dir, "bust.glb"))
    scene.export(os.path.join(out_dir, "bust.obj"))
    print("exported to", out_dir)
