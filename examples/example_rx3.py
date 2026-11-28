"""RX3 (FIFA-style) asset package example.

Builds a complete player kit with modelforge.rx3.make_player_kit (head, body,
shorts and legs meshes plus skin, jersey, number and sock textures), saves it
as an .rx3 archive, extracts every chunk to standalone files, and prints a
summary of the package contents.

Run from the repository root:

    python3 examples/example_rx3.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os

import modelforge

os.makedirs('out', exist_ok=True)

# One call builds the whole kit: meshes + textures, seeded and reproducible.
kit = modelforge.rx3.make_player_kit(
    name='striker',
    jersey_color='#d00000',
    shorts_color='#ffffff',
    skin_tone='#e8b08c',
    sock_color='#ffffff',
    number=9,
    seed=1,
)

# Save the .rx3 archive.
saved = kit.save('out/striker.rx3')
print('RX3 archive saved to:', saved)

# Extract every chunk (meshes, materials, textures) to standalone files.
files = kit.export_extract('out/rx3_extract')
print('Extracted files:')
if isinstance(files, str):
    for root, _dirs, names in os.walk(files):
        for name in sorted(names):
            print('  -', os.path.join(root, name))
elif isinstance(files, (list, tuple)):
    for f in files:
        print('  -', f)
else:
    print('  -', files)

print('Kit contents: head/body/shorts/legs meshes plus skin, jersey,')
print('number and sock textures (jersey #d00000, number 9).')
