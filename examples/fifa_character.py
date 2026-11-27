"""FIFA-style character built 100% from Python — the casual_female preset.

Run:  python examples/fifa_character.py
Outputs: player.glb, player.obj, player_preview.png (4-view contact sheet),
and a FIFA .rx3 container with a baked diffuse texture.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import modelforge as pf


def main() -> None:
    scene = pf.Scene("FIFA Character")

    # one call builds the whole figure: head, hair, eyes, torso, jacket,
    # collar, belt, arms, hands, legs (jeans), shoes — all watertight parts
    parts = pf.character.build_character(scene, "Player", preset="casual_female")

    # tweak anything after the fact — it is all ordinary MeshObjects:
    parts["torso"].move(dz=0.0)          # (e.g. .rotate, .scale, .move ...)

    scene.snapshot("player_preview.png")
    scene.export("player.glb")
    scene.export("player.obj")
    print(scene.summary())

    # FIFA modding: pack the figure into an .rx3 container
    from modelforge.exporters import export_rx3, Rx3Texture

    img = np.zeros((256, 256, 4), np.uint8)
    img[..., 0] = 120; img[..., 1] = 90; img[..., 2] = 70; img[..., 3] = 255
    tex = Rx3Texture("player_diffuse", img, fmt="DXT1")
    out = export_rx3(list(parts.values()), "player.rx3", textures=[tex])
    print("rx3 written:", out)


if __name__ == "__main__":
    main()
