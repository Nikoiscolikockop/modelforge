"""Quickstart: the smallest useful ModelForge program (5 lines of modeling)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modelforge as mf


def main() -> mf.Scene:
    scene = mf.Scene("Quickstart")

    mug = mf.primitives.cylinder(32, 0.4, 0.7)
    inner = mf.primitives.cylinder(32, 0.35, 0.74)
    mug = mf.booleans.boolean(mug, inner, "difference")
    handle = mf.surfaces.pipe([(0.4, 0.0, 0.05), (0.55, 0.0, 0.0),
                               (0.55, 0.0, -0.15), (0.42, 0.0, -0.2)],
                              radius=0.035, segments=10, caps=True)
    mug_merged = mf.halfedge.Mesh("Mug")
    mug_merged.merge_from(mug)
    mug_merged.merge_from(handle)
    from modelforge.meshops import weld as _weld
    _weld(mug_merged, 1e-4)

    obj = scene.add("Mug", mug_merged,
                    materials=[scene.material("ceramic", base_color=(0.75, 0.3, 0.25),
                                              roughness=0.35)])
    obj.sit_on(0.0)
    print(obj.get_bounding_box())
    return scene


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    scene = main()
    scene.snapshot(os.path.join(out_dir, "quickstart.png"), size=512)
    scene.export(os.path.join(out_dir, "quickstart.glb"))
    print("exported to", out_dir)
