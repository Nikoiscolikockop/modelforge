"""2D graphics example.

Uses modelforge.twod for all three 2D systems:
  1. VectorDrawing -> logo SVG + PNG
  2. Tilemap -> noise heightmap SVG + PNG + JSON
  3. Pixel sprites -> front/side/top character sheet PNG

Run from the repository root:

    python3 examples/example_2d.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os

from modelforge.core import noise
from modelforge.twod import (
    Tilemap,
    VectorDrawing,
    export_sprite_png,
    make_character_sprite,
    sprite_sheet,
)

os.makedirs('out/2d', exist_ok=True)

# 1. Vector logo: rounded card + badge + wordmark, chained drawing calls.
logo = VectorDrawing(800, 300, bg='#10131a')
logo.rect(40, 50, 220, 200, fill='#1f6feb')
logo.circle(400, 150, 90, fill='#f0b429')
logo.text(520, 130, 'MODELFORGE', size=56, fill='#e8ecf4')
logo.save_svg('out/2d/logo.svg')
logo.save_png('out/2d/logo.png')
print('Saved: out/2d/logo.svg')
print('Saved: out/2d/logo.png')

# 2. Tilemap generated from seeded simplex fbm heightmap.
tm = Tilemap(40, 30)
tm.from_heightmap(lambda x, y: noise.fbm2(x * 0.08, y * 0.08))
tm.to_svg('out/2d/map.svg')
tm.to_png('out/2d/map.png')
tm.to_json('out/2d/map.json')
print('Saved: out/2d/map.svg')
print('Saved: out/2d/map.png')
print('Saved: out/2d/map.json')

# 3. Character sprite sheet: three views of the same pixel hero.
sprites = [make_character_sprite(style=s) for s in ('front', 'side', 'top')]
sheet = sprite_sheet(sprites, 3)
export_sprite_png(sheet, 'out/2d/hero_sheet.png', scale=4)
print('Saved: out/2d/hero_sheet.png')
