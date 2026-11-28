"""End-to-end showcase: every output ModelForge can produce.

Builds a hero head (GLB + preview render), a Roblox place with a voxelized
hero and modern UI, a Unity and an Unreal arena export, an RX3 player kit
plus stadium banner, 2D logo / tilemap / sprite sheet assets, and an MP4
intro video with a Remotion bundle - then prints a manifest of every file
written under out/.

Run from the repository root:

    python3 examples/example_full_game.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
import os

import modelforge
from modelforge.core import noise
from modelforge.twod import (
    Tilemap,
    VectorDrawing,
    export_sprite_png,
    make_character_sprite,
    sprite_sheet,
)

OUT = 'out'
os.makedirs(OUT, exist_ok=True)

manifest = []


def record(label, path):
    manifest.append((label, path))
    return path


def record_result(label, result, fallback_paths):
    """Record whatever a save_all-style call returned, else the expected paths."""
    if result:
        items = list(result) if isinstance(result, (list, tuple)) else [result]
    else:
        items = list(fallback_paths)
    for p in items:
        record(label, p)
    return items


# ---------------------------------------------------------------------------
# 1. Hero head -> sculpted mesh, GLB export and preview render
# ---------------------------------------------------------------------------
head = modelforge.detail.make_head(style='stylized', seed=7)
head = modelforge.detail.sculpt_detail(head, level=1)

hero = modelforge.new_scene()
hero.add_mesh('Hero', head, color='#e8b08c')
hero.scene.lights.append(modelforge.Light(kind='point', position=(3, 3, 4), intensity=1.2))
hero.scene.lights.append(modelforge.Light(kind='sun', position=(-4, 6, 3),
                                          direction=(0.4, -0.6, -0.4), intensity=0.8))

print('--- hero scene ---')
print(hero.describe())
print('validate:', hero.validate())

hero.render(os.path.join(OUT, 'preview.png'), width=960, height=540)
record('hero preview render', os.path.join(OUT, 'preview.png'))
hero.export(os.path.join(OUT, 'hero.glb'))
record('hero GLB', os.path.join(OUT, 'hero.glb'))

# ---------------------------------------------------------------------------
# 2. Roblox place: starter map + voxelized hero + obby platforms + UI + script
# ---------------------------------------------------------------------------
place = modelforge.roblox.game_template('ModelForge Arena')
modelforge.roblox.add_mesh_to_place(place, head, name='HeroHead', color='#e8b08c',
                                    voxel_size=0.4, position=(0, 6, -8), yaw_deg=180)

for i in range(6):
    place.add_part(
        name='Platform%d' % i,
        size=(6, 1, 6),
        position=(0, 2 + i * 1.5, -(i + 1) * 10),
        color='#1f6feb',
        material='Neon',
    )

gui = (
    modelforge.roblox.ScreenGui('ArenaUI')
    .frame('Menu', position=(20, 20), size=(280, 160), bg='#0f1420', corner_radius=12)
    .textlabel('Title', 'MODELFORGE ARENA', position=(10, 10), size=(260, 44), text_size=26)
    .textbutton('Play', 'PLAY', position=(40, 90), size=(200, 44), corner_radius=10)
)
place.set_gui(gui)

lua_source = """-- ArenaScore: standard Roblox leaderstats + scoring on the final platform
local Players = game:GetService("Players")
local finalPlatform = workspace:WaitForChild("Platform5")

local function setupLeaderstats(player)
    local leaderstats = Instance.new("Folder")
    leaderstats.Name = "leaderstats"
    leaderstats.Parent = player

    local clears = Instance.new("IntValue")
    clears.Name = "Clears"
    clears.Value = 0
    clears.Parent = leaderstats

    local stage = Instance.new("IntValue")
    stage.Name = "Stage"
    stage.Value = 1
    stage.Parent = leaderstats
end

Players.PlayerAdded:Connect(setupLeaderstats)

finalPlatform.Touched:Connect(function(hit)
    local character = hit.Parent
    local player = Players:GetPlayerFromCharacter(character)
    if player then
        local stats = player:FindFirstChild("leaderstats")
        if stats then
            stats.Clears.Value = stats.Clears.Value + 1
        end
    end
end)"""
place.add_script('ArenaScore', lua_source)

place.save(os.path.join(OUT, 'modelforge_arena.rbxlx'))
record('roblox place', os.path.join(OUT, 'modelforge_arena.rbxlx'))

# ---------------------------------------------------------------------------
# 3. Arena scene -> Unity and Unreal exports
# ---------------------------------------------------------------------------
b = modelforge.new_scene()
b.add_plane('Ground', size=20.0, color='#3a3f4a', location=(0, 0, -0.05), scale=(1, 1, 0.1))
for i, x in enumerate((-6.0, -2.0, 2.0, 6.0)):
    b.add_cylinder('Pillar%d' % i, r=0.5, h=4.0, seg=16, color='#8a8f98', location=(x, 0, 2.0))
b.add_cube('Altar', size=2.0, color='#c96f2f', location=(0, 0, 1.0))
b.add_icosphere('Orb', r=0.7, subdiv=2, color='#f0b429', location=(0, 0, 3.2))
b.scene.lights.append(modelforge.Light(kind='sun', position=(8, 10, 12),
                                       direction=(-0.5, -0.6, -0.5), intensity=1.1))

unity_ui = (
    modelforge.unity.UnityUI()
    .canvas()
    .panel('Hud')
    .text('Title', 'ModelForge Arena')
    .button('Btn', 'Start')
)
unity_result = modelforge.unity.UnityExporter(b.scene).save_all(os.path.join(OUT, 'unity'), ui=unity_ui)
record_result('unity export', unity_result,
              [os.path.join(OUT, 'unity', 'README_UNITY.txt')])

umg = (
    modelforge.unreal.UMGSpec()
    .canvas_panel()
    .text_block('Title', 'ModelForge Arena')
    .button('Btn', 'Start')
)
unreal_result = modelforge.unreal.UnrealExporter(b.scene).save_all(os.path.join(OUT, 'unreal'), umg_spec=umg)
record_result('unreal export', unreal_result,
              [os.path.join(OUT, 'unreal', 'README_UNREAL.txt')])

# ---------------------------------------------------------------------------
# 4. RX3 player kit + stadium banner
# ---------------------------------------------------------------------------
kit = modelforge.rx3.make_player_kit(
    name='striker',
    jersey_color='#d00000',
    shorts_color='#ffffff',
    skin_tone='#e8b08c',
    sock_color='#ffffff',
    number=9,
    seed=1,
)
kit.save(os.path.join(OUT, 'striker.rx3'))
record('rx3 player kit', os.path.join(OUT, 'striker.rx3'))

extracted = kit.export_extract(os.path.join(OUT, 'rx3_extract'))
record_result('rx3 extract', extracted, [])

banner = modelforge.rx3.make_stadium_banner('MODELFORGE ARENA', bg='#10131a',
                                           fg='#e8ecf4', width=512, height=128)
banner.save(os.path.join(OUT, 'arena_banner.rx3'))
record('rx3 stadium banner', os.path.join(OUT, 'arena_banner.rx3'))

# ---------------------------------------------------------------------------
# 5. 2D: vector logo, noise tilemap, character sprite sheet
# ---------------------------------------------------------------------------
os.makedirs(os.path.join(OUT, '2d'), exist_ok=True)

logo = VectorDrawing(800, 300, bg='#10131a')
logo.rect(40, 50, 220, 200, fill='#1f6feb')
logo.circle(400, 150, 90, fill='#f0b429')
logo.text(520, 130, 'MODELFORGE', size=56, fill='#e8ecf4')
logo.save_svg(os.path.join(OUT, '2d', 'logo.svg'))
logo.save_png(os.path.join(OUT, '2d', 'logo.png'))
record('2d logo svg', os.path.join(OUT, '2d', 'logo.svg'))
record('2d logo png', os.path.join(OUT, '2d', 'logo.png'))

tm = Tilemap(40, 30)
tm.from_heightmap(lambda x, y: noise.fbm2(x * 0.08, y * 0.08))
tm.to_svg(os.path.join(OUT, '2d', 'map.svg'))
tm.to_png(os.path.join(OUT, '2d', 'map.png'))
tm.to_json(os.path.join(OUT, '2d', 'map.json'))
record('2d tilemap svg', os.path.join(OUT, '2d', 'map.svg'))
record('2d tilemap png', os.path.join(OUT, '2d', 'map.png'))
record('2d tilemap json', os.path.join(OUT, '2d', 'map.json'))

sprites = [make_character_sprite(style=s) for s in ('front', 'side', 'top')]
export_sprite_png(sprite_sheet(sprites, 3), os.path.join(OUT, '2d', 'hero_sheet.png'), scale=4)
record('2d hero sprite sheet', os.path.join(OUT, '2d', 'hero_sheet.png'))

# ---------------------------------------------------------------------------
# 6. Video intro: orbiting Altar Orb, MP4 + Remotion bundle
# ---------------------------------------------------------------------------
anim = modelforge.video.Animation(duration=3.0, fps=30)
ts = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
anim.track('Orb').move(
    [(t, 3.5 * math.cos(2 * math.pi * t / 3.0), 3.2 + 0.8 * math.sin(2 * math.pi * t / 3.0),
      3.5 * math.sin(2 * math.pi * t / 3.0)) for t in ts]
).rotate([(t, 0.0, t * 2.0, 0.0) for t in ts])

video_renderer = modelforge.video.VideoRenderer(b.scene, anim, fps=30, width=640, height=360)
video_renderer.render(os.path.join(OUT, 'intro.mp4'))
record('video mp4', os.path.join(OUT, 'intro.mp4'))

bundle_dir = modelforge.video.remotion_bundle(b.scene, anim, os.path.join(OUT, 'remotion_bundle'))
record('remotion bundle dir', bundle_dir)

# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
print()
print('=' * 66)
print('ModelForge showcase manifest - %d outputs' % len(manifest))
print('=' * 66)
for label, path in manifest:
    status = 'OK' if os.path.exists(path) else 'MISSING'
    print('  [%s] %-22s %s' % (status, label, path))
print('=' * 66)
print('Open out/preview.png first - that is the sculpted hero head render.')
print('Remotion: cd out/remotion_bundle && npm install && npm run render')
