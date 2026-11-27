"""Battle-worn medieval helmet: displaced dome, visor slit (boolean), brass
trim sweep, rivets (radial array), hinged visor plate and gorget ring.
Demonstrates displacement sculpting, CSG, bevels and an armature rig."""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modelforge as mf
from modelforge.materials import TexNoise, TexVoronoi
from modelforge.mathutils import translation_matrix


def main() -> mf.Scene:
    scene = mf.Scene("Helmet")

    iron = scene.material("iron",
                          base_color=TexNoise(14, 4, (0.28, 0.27, 0.26), (0.45, 0.43, 0.41)),
                          metallic=0.85, roughness=0.45)
    brass = scene.material("brass",
                           base_color=TexVoronoi(30, (0.35, 0.24, 0.10), (0.85, 0.66, 0.25)),
                           metallic=0.95, roughness=0.3)
    leather = scene.material("leather", base_color=(0.30, 0.18, 0.10), roughness=0.8)

    # skull dome: hemisphere shell with battle-worn noise displacement
    dome = mf.primitives.uv_sphere(40, 20, 0.20)
    from modelforge.meshops import bisect_plane
    bisect_plane(dome, (0, 0, 0.02), (0, 0, 1), fill=True, clear_inner=True)
    mf.modifiers.displace(dome, strength=0.005, scale=26, seed=13)
    dome.select_edges(by="bottom").bevel(width=0.006, segments=2)
    dome_obj = scene.add("Dome", dome, materials=[iron])
    dome_obj.sit_on(0.42)
    rim_z = dome_obj.get_bounding_box()[1][2]

    # visor slit: boolean box cut across the face
    slit = mf.primitives.cube(size=(0.34, 0.5, 0.035))
    slit.transform(translation_matrix((0.0, -0.10, 0.52)))
    dome = mf.booleans.boolean(dome, slit, "difference")
    dome_obj.mesh = dome

    # brass trim: swept band around the brow and a center ridge
    brow = []
    for i in range(33):
        a = 2 * math.pi * i / 32
        brow.append((0.185 * math.cos(a), 0.185 * math.sin(a), rim_z - 0.035))
    trim = mf.surfaces.sweep([(0.010, 0.0), (0.0, 0.010)], brow, closed_path=True)
    scene.add("BrowTrim", trim, materials=[brass]).sit_on(0.0)

    ridge_path = [(0.0, 0.0, rim_z - 0.16), (0.0, 0.0, rim_z - 0.08),
                  (0.0, -0.02, rim_z), (0.0, -0.01, rim_z + 0.08),
                  (0.0, 0.0, rim_z + 0.14)]
    ridge = mf.surfaces.pipe(ridge_path, radius=0.016, segments=10, taper=0.6, caps=True)
    scene.add("Ridge", ridge, materials=[brass])

    # rivets: radial array around the lower rim
    for k in range(14):
        a = 2 * math.pi * k / 14
        r = mf.primitives.uv_sphere(10, 5, 0.011)
        rv = scene.add(f"Rivet{k}", r, materials=[brass])
        rv.move(0.172 * math.cos(a), 0.172 * math.sin(a), rim_z - 0.075)

    # hinged visor plate (separate part rigged to a hinge bone)
    visor = mf.primitives.cube(size=(0.30, 0.03, 0.12))
    visor = mf.booleans.boolean(visor, mf.primitives.cube(size=(0.26, 0.2, 0.02)), "difference")
    visor.transform(translation_matrix((0.0, -0.21, rim_z - 0.055)))
    visor_obj = scene.add("VisorPlate", visor, materials=[iron])

    hinge = mf.primitives.cylinder(14, 0.014, 0.1)
    hinge.transform(translation_matrix((0.0, -0.19, rim_z + 0.015))
                    @ mf.mathutils.axis_angle_matrix((1, 0, 0), math.pi / 2))
    scene.add("Hinge", hinge, materials=[brass])

    # gorget ring below
    gorget = mf.surfaces.lathe([(0.16, 0.0), (0.185, 0.03), (0.175, 0.06), (0.16, 0.07)],
                               segments=32)
    scene.add("Gorget", gorget, materials=[leather]).sit_on(0.28)

    # rig: two bones so the visor can be posed in-engine
    arm = mf.armature.Armature("HelmetRig")
    root = arm.new_bone("skull", (0, 0, 0.6), (0, 0, 0.72))
    visor_bone = arm.new_bone("visor", (0, -0.19, 0.58), (0, -0.24, 0.50), parent=root)
    dome_obj.attach_armature(arm)
    visor_obj.attach_armature(arm)

    print("=== Helmet summary ===")
    for o in scene.summary()["objects"]:
        print(f"  {o['name']:<10} V={o['verts']:>5} F={o['faces']:>5} watertight={o['watertight']}")
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "helmet.png"), size=640)
    scene.export(os.path.join(out_dir, "helmet.glb"))
    scene.export(os.path.join(out_dir, "helmet.stl"))
    print("exported to", out_dir)
