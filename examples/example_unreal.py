"""Unreal export example.

Builds the same arena scene as example_unity.py (ground plane, three colored
crates, an orb), a UMG HUD description, and exports everything Unreal needs:
OBJ assets plus mf_import.py, an Unreal Python script that imports the meshes,
creates materials and spawns actors with a WidgetBlueprint HUD.

Run from the repository root:

    python3 examples/example_unreal.py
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

# UMG HUD description: canvas panel with a title text block and a button.
umg = (
    modelforge.unreal.UMGSpec()
    .canvas_panel()
    .text_block('Title', 'ModelForge Level')
    .button('Btn', 'Start')
)

# Export: OBJs + mf_import.py + README_UNREAL.txt.
paths = modelforge.unreal.UnrealExporter(b.scene).save_all('out/unreal', umg_spec=umg)

print('Unreal export written:')
if isinstance(paths, (list, tuple)):
    for p in paths:
        print('  -', p)
else:
    print('  -', paths)
