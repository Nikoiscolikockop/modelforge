"""Detailed face example.

Builds a stylized head with modelforge.detail, sculpts fine detail into it,
lights it with a soft point light, validates the scene and ships a PNG render
plus a GLB.

Run from the repository root:

    python3 examples/example_face.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os

import modelforge

os.makedirs('out', exist_ok=True)

# Build the head (about 2 units tall, centered near the origin) and sculpt it.
head = modelforge.detail.make_head(seed=3)
sculpted = modelforge.detail.sculpt_detail(head, level=1)

b = modelforge.new_scene()
b.add_mesh('Head', sculpted, color='#e8b08c')

# Soft key light from above-front.
b.scene.lights.append(modelforge.Light(kind='point', position=(3, 3, 4), intensity=1.2))

# Self-check: describe the scene, then make sure validate() is empty.
print(b.describe())
print(b.validate())

# Deliver: preview render + portable GLB.
b.render('out/face.png', width=960, height=720)
modelforge.export_glb(b.scene, 'out/face.glb')

print('Saved: out/face.png')
print('Saved: out/face.glb')
