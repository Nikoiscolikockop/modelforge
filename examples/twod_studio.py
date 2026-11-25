"""2D studio: logos, sprites, UI art, and the 2D-to-3D bridge.

Run: python examples/twod_studio.py
"""

import os

import modelforge as mf
from modelforge.drawing2d import Canvas, sprite_sheet

OUT = os.path.join(os.path.dirname(__file__), "..", "out")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    # --- game logo -----------------------------------------------------------
    logo = Canvas(512, 512, bg="#101018")
    logo.circle(256, 256, 180, fill=("linear", "#ff5252", "#7c4dff", 45))
    logo.rect(120, 120, 272, 272, fill="#161620", radius=24, opacity=0.9)
    logo.star(90, 420, 42, fill="#ffcc00")
    logo.path("M 380 380 C 420 340 460 420 400 450 Z", fill="#3adf9f")
    logo.text(256, 230, "PLAYER ONE", size=30, fill="#ffffff", align="center")
    logo.text(256, 276, "SCORE 1250", size=20, fill="#8fd0ff", align="center")
    logo.to_svg(os.path.join(OUT, "logo.svg"))
    logo.to_png(os.path.join(OUT, "logo.png"), scale=2)

    # --- animated sprite sheet --------------------------------------------------
    frames = []
    for i in range(8):
        f = Canvas(64, 64, bg="#202030")
        x = 18 + i * 2
        f.circle(x, 36, 12, fill="#ff5252")             # bouncing ball body
        f.circle(x + 3, 32, 3, fill="#ffffff", opacity=0.8)
        f.text(2, 2, str(i + 1), size=10, fill="#556")
        frames.append(f)
    meta = sprite_sheet(frames, os.path.join(OUT, "bounce.png"), fps=10)
    print("sprite sheet:", meta["count"], "frames,", meta["cols"], "cols")

    # --- 2D -> 3D: the logo becomes a real mesh ---------------------------------
    scene = mf.Scene("Logo3D")
    mesh = logo.extrude(depth=0.35)
    obj = scene.add("Logo", mesh,
                    materials=[scene.material("neon", base_color=(0.9, 0.3, 0.5),
                                              emission=(0.6, 0.1, 0.3))])
    obj.sit_on(0.0)
    print(scene.summary())
    scene.export(os.path.join(OUT, "logo_3d.glb"))
    print("2D exports written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
