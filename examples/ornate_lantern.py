"""Ornate lantern: lathe-turned body, pierced panels (exact booleans),
twisted handle, finial, feet and an emissive glass insert. Demonstrates
lathe profiles, CSG piercing, sweeps, materials and UV unwrapping."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modelforge as mf
from modelforge.materials import TexNoise, TexVoronoi
from modelforge.mathutils import translation_matrix
from modelforge.curves import circle_points


def main() -> mf.Scene:
    scene = mf.Scene("Lantern")

    brass = scene.material("brass",
                           base_color=TexNoise(9, 4, (0.42, 0.28, 0.10), (0.85, 0.68, 0.28)),
                           metallic=0.95, roughness=0.32)
    glass = scene.material("glass", base_color=(1.0, 0.85, 0.45),
                           emission=(1.0, 0.65, 0.25), emission_strength=1.6)

    # lathe body: base foot -> ogee waist -> rim -> crown ring
    profile = [
        (0.00, 0.00), (0.16, 0.00), (0.17, 0.03), (0.10, 0.06), (0.09, 0.10),
        (0.16, 0.16), (0.20, 0.28), (0.20, 0.42), (0.16, 0.50), (0.14, 0.54),
        (0.17, 0.58), (0.17, 0.62), (0.12, 0.64), (0.06, 0.65), (0.00, 0.655),
    ]
    body = mf.surfaces.lathe(profile, segments=48)
    # pierce the lantern sides: 4 boolean window cuts
    for k in range(4):
        a = math.pi / 2 * k
        cutter = mf.primitives.cube(size=(0.5, 0.16, 0.26))
        cutter.transform(mf.mathutils.axis_angle_matrix((0, 0, 1), a)
                         @ translation_matrix((0.14 * math.cos(a), 0.14 * math.sin(a), 0.35)))
        body = mf.booleans.boolean(body, cutter, "difference")
    body_obj = scene.add("Body", body, materials=[brass])
    body_obj.sit_on(0.0)

    # glass insert (emissive) visible through the piercings
    glass_mesh = mf.surfaces.lathe([(0.0, 0.12), (0.13, 0.14), (0.15, 0.28),
                                    (0.15, 0.44), (0.10, 0.56), (0.0, 0.58)],
                                   segments=32)
    glass_obj = scene.add("Glass", glass_mesh, materials=[glass])

    # crown finial
    finial = mf.surfaces.lathe([(0.0, 0.0), (0.05, 0.01), (0.02, 0.05),
                                (0.055, 0.09), (0.0, 0.14)], segments=24)
    fobj = scene.add("Finial", finial, materials=[brass])
    fobj.snap_to(body_obj, face="top", gap=-0.01)

    # twisted handle: swept ring above the crown
    handle_pts = []
    for i in range(25):
        t = i / 24
        a = math.pi * t  # half circle
        handle_pts.append((0.24 * math.cos(a), 0.24 * math.sin(a), 0.68 + 0.10 * math.sin(math.pi * t)))
    handle = mf.surfaces.pipe(handle_pts, radius=0.018, segments=10, caps=True)
    scene.add("Handle", handle, materials=[brass])

    # four feet
    for k in range(4):
        a = math.pi / 2 * k + math.pi / 4
        foot = mf.surfaces.lathe([(0.0, 0.0), (0.045, 0.005), (0.02, 0.05), (0.0, 0.07)],
                                 segments=16)
        f = scene.add(f"Foot{k}", foot, materials=[brass])
        f.move(0.13 * math.cos(a), 0.13 * math.sin(a), 0.0)

    # hanging loop on top
    loop = mf.surfaces.pipe([(0.0, 0.0, 0.82), (0.05, 0.0, 0.90),
                             (0.0, 0.0, 0.98), (-0.05, 0.0, 0.90),
                             (0.0, 0.0, 0.82)], radius=0.012, segments=10, caps=True)
    scene.add("Loop", loop, materials=[brass])

    mf.unwrap.smart_uv_project(body)
    print("=== Lantern summary ===")
    for o in scene.summary()["objects"]:
        print(f"  {o['name']:<8} V={o['verts']:>5} F={o['faces']:>5} watertight={o['watertight']}")
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "lantern.png"), size=640)
    scene.export(os.path.join(out_dir, "lantern.glb"))
    scene.export(os.path.join(out_dir, "lantern.obj"))
    print("exported to", out_dir)
