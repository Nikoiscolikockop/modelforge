"""Detailed character build + turntable video — end to end.

Builds a stylized character bust with a real face, adjusts the expression,
sculpts extra detail, exports .glb and renders a 360° MP4 turntable.
Run: python examples/detailed_character.py
"""

import os

import modelforge as mf

OUT = os.path.join(os.path.dirname(__file__), "..", "out")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    scene = mf.Scene("Hero")

    hero = mf.faces.build_character(
        scene, name="Hero", style="bust",
        skin="#f2c9a0", eye="#3aa0ff", hair="#3a2a1d",
        hair_style="ponytail", expression="smile", detail=2)

    # extra hand-sculpted detail (world-space brushes)
    mf.faces.sculpt(hero["head"], brush="inflate",
                    center=(0.40, -0.35, 1.72), radius=0.22, strength=0.05)
    mf.faces.sculpt(hero["head"], brush="noise",
                    center=(0, -0.6, 1.55), radius=0.5, strength=0.01, seed=4)

    print(scene.summary())
    scene.snapshot(os.path.join(OUT, "hero_preview.png"))
    scene.export(os.path.join(OUT, "hero.glb"))

    # 360 degree turntable video (GIF fallback if ffmpeg is missing)
    anim = mf.video.Animator(scene, frames=90, fps=30)
    anim.orbit_camera(az=(0, 360), elev=(10, 28))
    res = anim.render(os.path.join(OUT, "hero_turntable.mp4"), size=(960, 540))
    print("video:", res)

    # surprise! (rebuilds the parts with a new expression)
    mf.faces.set_expression(scene, hero, "surprised")
    scene.export(os.path.join(OUT, "hero_surprised.glb"))
    print("exports written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
