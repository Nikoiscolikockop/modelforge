"""Mechanical gearbox: two meshing spur gears on shafts with bearings,
mounted on a bolted base plate. Demonstrates booleans, exact CSG, the
mechanical helper kit and precise part placement.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modelforge as mf
from modelforge.helpers import mechanical as M
from modelforge.mathutils import translation_matrix


def main() -> mf.Scene:
    scene = mf.Scene("Gearbox")

    steel = scene.material("steel", base_color=(0.55, 0.58, 0.62), metallic=0.9, roughness=0.35)
    dark = scene.material("cast_iron", base_color=(0.22, 0.23, 0.25), metallic=0.6, roughness=0.55)
    brass = scene.material("brass", base_color=(0.72, 0.55, 0.22), metallic=0.95, roughness=0.3)

    # base plate with corner bolt holes
    plate = mf.primitives.cube(size=(1.4, 0.9, 0.08))
    for sx in (-1, 1):
        for sy in (-1, 1):
            hole = mf.primitives.cylinder(16, 0.035, 0.3)
            hole.transform(translation_matrix((sx * 0.6, sy * 0.35, 0)))
            plate = mf.booleans.boolean(plate, hole, "difference")
    base = scene.add("BasePlate", plate, materials=[dark])
    base.sit_on(0.0)

    # large driver gear with lightening holes
    gear_a = M.gear(teeth=24, module_mm=2.2, thickness=0.09, bore=0.05,
                    lightening_holes=6)
    a = scene.add("GearA", gear_a, materials=[steel])
    a.move(-0.35, 0.0, 0.30)

    # small driven gear, rotated so teeth mesh (half pitch offset)
    gear_b = M.gear(teeth=12, module_mm=2.2, thickness=0.09, bore=0.045)
    b = scene.add("GearB", gear_b, materials=[brass])
    center_dist = 2.2 * 0.1 * (24 + 12) / 2
    b.move(-0.35 + center_dist, 0.0, 0.30)
    b.rotate("z", math.pi / 12)

    # shafts + bearings under each gear
    for i, (x, r) in enumerate(((-0.35, 0.05), (-0.35 + center_dist, 0.045))):
        shaft = mf.primitives.cylinder(20, r, 0.34)
        s = scene.add(f"Shaft{i}", shaft, materials=[steel])
        s.move(x, 0.0, 0.30)
        bearing = M.bearing(outer_r=r * 2.4, inner_r=r * 1.15, ball_r=r * 0.5,
                            balls=8, width=0.08)
        br = scene.add(f"Bearing{i}", bearing, materials=[steel])
        br.move(x, 0.0, 0.115)

    # hex bolts through the plate corners
    for sx in (-1, 1):
        for sy in (-1, 1):
            bolt = M.threaded_bolt(0.07, 0.16)
            bt = scene.add(f"Bolt{sx}{sy}".replace("-", "m"), bolt, materials=[steel])
            bt.move(sx * 0.6, sy * 0.35, 0.16)

    print("=== Gearbox summary ===")
    for o in scene.summary()["objects"]:
        print(f"  {o['name']:<12} V={o['verts']:>5} F={o['faces']:>5} "
              f"watertight={o['watertight']}")
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "gearbox.png"), size=640)
    scene.export(os.path.join(out_dir, "gearbox.glb"))
    scene.export(os.path.join(out_dir, "gearbox.stl"))
    print("exported to", out_dir)
