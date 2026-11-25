"""Sci-fi scanner prop: the detail kit pipeline + game-engine exports.

Run: python examples/scifi_prop.py
"""

import os

import modelforge as mf

OUT = os.path.join(os.path.dirname(__file__), "..", "out")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    scene = mf.Scene("Scanner")

    hull = scene.add_cube("Hull", size=(2, 1.2, 0.8))
    dome = scene.add_icosphere("Dome", radius=0.42, subdivisions=2)
    dome.snap_to(hull, face="top", gap=0.0)
    dome.materials = [scene.material("glass", base_color=(0.2, 0.6, 0.9),
                                     roughness=0.1, metallic=0.2)]

    # detail pipeline — order matters
    mf.detail_kit.panel_lines(hull, axis="x", count=3)
    mf.detail_kit.bolts(hull, face="top", grid=(3, 2), radius=0.02)
    mf.detail_kit.vents(hull, face="front", count=5, width=0.06)
    mf.detail_kit.greeble(hull, face="top", density=0.45, seed=3, max_size=0.12)
    mf.detail_kit.wear(hull, amount=0.35, seed=1)
    mf.detail_kit.superdetail(hull, subdiv=1, noise=0.002)

    hull.materials = [scene.material("shell", base_color=(0.75, 0.76, 0.80),
                                     metallic=0.55, roughness=0.4),
                      scene.material("detail", base_color=(0.12, 0.13, 0.16))]

    print(scene.summary())
    scene.snapshot(os.path.join(OUT, "scanner_preview.png"))
    scene.export(os.path.join(OUT, "scanner.glb"))

    # product shot video
    anim = mf.video.Animator(scene, frames=72, fps=30)
    anim.orbit_camera(az=(-60, 60), elev=(12, 30))
    print("video:", anim.render(os.path.join(OUT, "scanner_shot.mp4"),
                                size=(960, 540)))

    # every game engine in one go
    scene.export_rbxlx(os.path.join(OUT, "scanner_game.rbxlx"),
                       resolution=18, ui_style="neon")
    mf.unity.export_unity_package(scene, os.path.join(OUT, "scanner.unitypackage"))
    mf.unreal.export_unreal(scene, os.path.join(OUT, "unreal_scanner"),
                            name="Scanner")
    mf.fbx.export_fbx(scene, os.path.join(OUT, "scanner.fbx"))
    print("game exports written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
