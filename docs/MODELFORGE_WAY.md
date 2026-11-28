# The ModelForge Way

The modeling philosophy for AIs. ModelForge was designed so that a language model can build production-quality 3D/2D content with nothing but Python. This document teaches the four steps of the "ModelForge way" and then walks through three complete, runnable examples: a product render, a detailed character face, and a Roblox game with a modern UI.

## Step 1 - Think in primitives + modifiers

Never sculpt vertex-by-vertex unless the task truly demands it. Almost everything is a primitive transformed by fluent handle operations, or a primitive refined by modifiers and mesh surgery:

- **Primitives**: `b.add_cube`, `add_sphere`, `add_cylinder`, `add_cone`, `add_torus`, `add_plane`, `add_grid`, `add_icosphere`.
- **Handle transforms**: `.move(x, y, z)`, `.rotate(deg, axis)`, `.resize(sx, sy, sz)` - degrees, not radians.
- **Modifiers via handles**: `.subdivide(levels)`, `.smooth(factor, iterations)`, `.solidify(t)`, `.displace(strength, scale)`, `.mirror(axis)`, `.array(count, offset)`.
- **Mesh surgery** (when you need real topology work): `modelforge.core.mesh.Mesh` gives you `extrude_region`, `inset_faces`, `bevel_faces`, `bridge`, `solidify`, Catmull-Clark `subdivide` and `smooth`.
- **Curves for anything round and organic**: `modelforge.core.curves.lathe(profile, seg)` revolves a `(radius, height)` profile into a vase, glass, bottle or bowl; `loft` skins profiles; `sweep` drags a profile along a path.

Rule of thumb: if you can describe the shape as "a X combined with a Y, rounded/arranged like Z", you can build it with primitives + modifiers + one curve operation.

## Step 2 - Compose with new_scene()

One builder, one scene, many objects. Every `add_*` call returns a handle; every handle method returns the handle, so transforms chain. Name objects meaningfully (`'TableTop'`, `'HeroHead'`) - names are what you use in `b.bbox(name)`, in animation tracks (`anim.track('Cube')`) and in exported scenes.

Materials come two ways: quick `color='#rrggbb'` on any add call, or a real `modelforge.Material(name, base_color, metalness, roughness, emission)` assigned with `handle.set_material(m)`. Lights are appended to `b.scene.lights` (see the examples below for a two-light setup that flatters almost anything).

## Step 3 - Ground spatially (bbox / describe / validate)

AIs cannot see the scene - so make the scene talk back:

```python
print(handle.bbox())     # world bounding box: ((min_x, min_y, min_z), (max_x, max_y, max_z))
print(b.describe())      # full scene summary: objects, materials, lights, camera
print(b.validate())      # list of problems; empty list = sane scene
```

Work the loop: place -> print `bbox` -> adjust -> `describe()` -> `validate()` -> fix everything it reports. Objects should rest on floors (bottom of bbox at floor height), not interpenetrate unless intended, and stay inside the camera frustum. `validate()` catches structural problems (missing camera, degenerate meshes, duplicate names); `bbox` catches spatial ones. Do both before every export.

## Step 4 - Export and render

```python
b.render('out/preview.png', width=960, height=540)   # PNG preview the user can see
b.export('out/model.glb')                            # extension picks the format:
                                                     # .obj (+.mtl), .stl, .glb, .json
```

Always create the output folder first (`os.makedirs('out', exist_ok=True)`), always render a preview even when the deliverable is a game asset or a kit - the preview PNG is the fastest way for the user (and for you, in the next turn) to judge the result. For video, `modelforge.video.VideoRenderer(scene, animation).render('out/intro.mp4')` renders every frame; for 2D, `modelforge.twod` writes SVG/PNG/JSON directly.

---

## Worked example A - product render (table + mug + lathe vase)

A studio shot: wooden table (cube slab + cylinder legs), a red mug (cylinder + torus handle) and a vase built with a single `lathe` call.

```python
import os

import modelforge
from modelforge.core import curves

os.makedirs('out', exist_ok=True)

b = modelforge.new_scene()

# Floor
b.add_plane('Floor', size=10.0, color='#3a3f4a', location=(0, 0, -0.05), scale=(1, 1, 0.1))

# Table top: a cube scaled into a slab (spans z 0.94 .. 1.06)
b.add_cube('TableTop', size=1.0, color='#8a5a33', location=(0, 0, 1.0), scale=(3.0, 2.0, 0.12))

# Four legs: cylinders from the floor up to the underside of the slab
legs = [(-1.3, -0.8), (1.3, -0.8), (-1.3, 0.8), (1.3, 0.8)]
for i, (lx, ly) in enumerate(legs):
    b.add_cylinder('Leg%d' % i, r=0.09, h=0.94, seg=16, color='#6e4626', location=(lx, ly, 0.47))

# Mug: cylinder body resting on the tabletop + torus handle on the -x side
b.add_cylinder('MugBody', r=0.28, h=0.55, color='#d64545', location=(-0.9, 0, 1.34))
b.add_torus('MugHandle', R=0.16, r=0.035, seg1=24, seg2=12, color='#d64545',
            location=(-1.30, 0, 1.45), rotation_deg=(0, 90, 0))

# Vase: one lathe profile revolved around the vertical axis
profile = [
    (0.00, 0.00), (0.16, 0.02), (0.22, 0.10), (0.24, 0.26),
    (0.15, 0.44), (0.11, 0.60), (0.14, 0.74), (0.18, 0.86), (0.16, 0.92),
]
vase_mesh = curves.lathe(profile, seg=32)
b.add_mesh('Vase', vase_mesh, color='#4f7fd9', location=(0.9, 0, 1.06))

# Two lights: warm sun key + soft fill
b.scene.lights.append(modelforge.Light(kind='sun', position=(6, 8, 9),
                                       direction=(-0.5, -0.6, -0.5), intensity=1.1))
b.scene.lights.append(modelforge.Light(kind='point', position=(-4, 2, 5),
                                       color=(255, 214, 170), intensity=0.5))

print(b.describe())
print(b.validate())

b.render('out/product.png', width=1280, height=720)
b.export('out/product.glb')
print('Saved out/product.png and out/product.glb')
```

Why it works: every object rests exactly where it should (legs 0..0.94 meet the slab bottom at 0.94; the mug bottom at 1.065 sits on the slab top at 1.06; the vase base at 1.06). The handle torus is rotated 90 degrees around Y so its loop faces sideways, and its center sits just outside the mug wall so the ring visually merges with the body. Nothing was hand-placed blind - each position was derived from the previous object's dimensions.

## Worked example B - character with a detailed face

`modelforge.detail` builds a complete stylized head - eyes/iris, nose, lips, brows, ears, hair - and then sculpts fine detail into it. Two lights (a key and a warm fill) make the face read clearly.

```python
import os

import modelforge
from modelforge.detail import make_head, sculpt_detail, add_wrinkles, skin_texture, rows_to_png

os.makedirs('out', exist_ok=True)

# 1. Build and refine the head
head = make_head(style='stylized', seed=3)
head = sculpt_detail(head, level=1)
head = add_wrinkles(head, intensity=0.2)

# 2. Procedural skin texture (rows of RGB pixels) - prove the texture pipeline too
w, h, rows = skin_texture(size=256, tone=(224, 172, 140))
rows_to_png('out/skin.png', w, h, rows)

# 3. Scene, lights, self-check, render
b = modelforge.new_scene()
b.add_mesh('Head', head, color='#e8b08c')

b.scene.lights.append(modelforge.Light(kind='sun', position=(4, 6, 5),
                                       direction=(-0.45, -0.65, -0.55), intensity=1.15))
b.scene.lights.append(modelforge.Light(kind='point', position=(-3, 2.5, 2),
                                       color=(255, 196, 160), intensity=0.55))

print(b.describe())
print(b.validate())

b.render('out/face.png', width=960, height=720)
b.export('out/face.glb')
print('Saved out/face.png, out/face.glb and out/skin.png')
```

Notes: `seed` makes heads reproducible - same seed, same face; try several seeds and keep the best. `sculpt_detail(head, level=1)` subdivides and adds localized detail bumps; raise the level for close-up renders. The head is about 2 units tall and centered near the origin, so the builder's default camera frames it without any setup.

## Worked example C - Roblox game with a modern UI

A complete starter obby: `game_template` gives the baseplate, walls, spawn, welcome UI and a leaderstats script; we add six neon platforms, a hero head voxelized from the detail module, a dark rounded menu (`ScreenGui` -> `Frame` -> `TextLabel` + `TextButton`), and a real leaderstats scoring script.

```python
import os

import modelforge

os.makedirs('out', exist_ok=True)

# Starter place: baseplate + walls + spawn + welcome UI + leaderstats script
place = modelforge.roblox.game_template('Obby Demo')

# Hero head from the detail module, voxelized into Roblox parts
head = modelforge.detail.make_head(seed=5)
modelforge.roblox.add_mesh_to_place(place, head, name='HeroHead', color='#e8b08c',
                                    voxel_size=0.35, position=(0, 6, -8), yaw_deg=180)

# Six floating neon platforms marching away from the spawn
for i in range(6):
    place.add_part(
        name='Platform%d' % i,
        size=(6, 1, 6),
        position=(0, 2 + i * 1.5, -(i + 1) * 10),
        color='#1f6feb',
        material='Neon',
    )

# Modern menu UI: dark rounded panel, title, play button
gui = (
    modelforge.roblox.ScreenGui('ObbyUI')
    .frame('Menu', position=(20, 20), size=(260, 140), bg='#0f1420', corner_radius=12)
    .textlabel('Title', 'OBBY DEMO', position=(10, 10), size=(240, 40), text_size=28)
    .textbutton('Play', 'PLAY', position=(30, 70), size=(200, 44), corner_radius=10)
)
place.set_gui(gui)

# Real leaderstats scoring: +1 Clear when the player touches the last platform
lua_source = """-- ObbyScore: standard Roblox leaderstats + scoring on the final platform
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
place.add_script('ObbyScore', lua_source)

path = place.save('out/obby_demo.rbxlx')
print('Saved', path)
```

Open `out/obby_demo.rbxlx` in Roblox Studio: you get the starter map, the obby, the voxelized hero head, the rounded dark menu, and working leaderstats (`Clears` + `Stage`) in the player list.

---

## Final checklist

Before you hand results back to the user, verify all of these:

1. `b.validate()` returned an empty list on the final run.
2. Key objects' `bbox` values make sense: things rest on floors, nothing floats or overlaps unintentionally.
3. Every output went to `out/` and the folder existed before writing.
4. A preview PNG (`b.render('out/preview.png')`) was produced even when the deliverable is a `.glb`, `.rbxlx`, `.rx3`, MP4 or 2D asset.
5. The closest `examples/` script was used as the template, so the code shape matches the rest of the repo.
