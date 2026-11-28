"""Unity export example.

Builds a small arena scene (ground plane, three colored crates, an orb), a
Canvas HUD description, and exports everything Unity needs: OBJ assets plus a
generated ModelForgeSceneBuilder.cs with a MenuItem that rebuilds the meshes
and the Canvas UI inside the editor.

Run from the repository root:

    python3 examples/example_unity.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os

import modelforge

os.makedirs('out', exist_ok=True)

# Arena scene.
b = modelforge.new_scene()
b.add_plane('Ground', size=12.0, color='#33383f')
b.add_cube('CrateA', size=1.0, color='#c96f2f', location=(-2, 0.5, 0))
b.add_cube('CrateB', size=1.0, color='#3fa66f', location=(0, 0.5, -1.5))
b.add_cube('CrateC', size=1.0, color='#1f6feb', location=(2, 0.5, 0))
b.add_sphere('Orb', r=0.8, color='#f0b429', location=(0, 0.8, 1.5))

b.scene.lights.append(modelforge.Light(kind='sun', position=(6, 8, 9),
                                       direction=(-0.5, -0.6, -0.5), intensity=1.1))

# Canvas HUD description: panel with a title and a start button.
ui = (
    modelforge.unity.UnityUI()
    .canvas()
    .panel('Hud')
    .text('Title', 'Built with ModelForge')
    .button('Btn', 'Start')
)

# Export: OBJs + ModelForgeSceneBuilder.cs + README_UNITY.txt.
paths = modelforge.unity.UnityExporter(b.scene).save_all('out/unity', ui=ui)

print('Unity export written:')
if isinstance(paths, (list, tuple)):
    for p in paths:
        print('  -', p)
else:
    print('  -', paths)
