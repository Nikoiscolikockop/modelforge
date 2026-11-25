# The ModelForge Way — cookbook for AI agents (and their humans)

> **What ModelForge is:** the *Blender* — a Python modeling engine.
> **What it is not:** the artist. An AI in any chatbot (ChatGPT, Claude, AI
> Studio, Gemini, your own bot) writes the Python; ModelForge turns it into
> real geometry, UI, video and game-ready files.
>
> Give the AI three things and it can build anything: `AI_SDK_SPEC.md`
> (the API contract), `docs/COOKBOOK.md` (this file — patterns), and one
> example close to the target. That's the whole onboarding.

## The Method (how ModelForge code is written)

Every ModelForge script follows the same five beats. Learn the beats, not
the API — the API is in `AI_SDK_SPEC.md`.

```python
import modelforge as mf

# 1) ONE scene per script
scene = mf.Scene("Thing")

# 2) BUILD with generators + topology, never by stacking primitives
body = scene.add_lathe("Body", profile=[(0,0),(0.32,0.05),(0.36,0.5),(0.30,0.9),(0.0,1.0)])
neck = scene.add_pipe(path=[(0,0,1.0),(0,0,1.25)], radius=0.09)
neck.snap_to(body, face="top", gap=0.02)          # 3) GROUND every part

# 4) VERIFY numerically + visually (the AI self-check loop)
print(scene.summary())
scene.check_intersections(body, neck)
scene.snapshot("preview.png")                      # 4-view contact sheet

# 5) EXPORT to the target format
scene.export("thing.glb")
```

**Why this shape:** LLMs cannot judge geometry by eye, so the engine does
grounding (`sit_on`, `snap_to`), numeric checks (`summary`,
`check_intersections`, `is_watertight`) and a headless render
(`snapshot`) — the AI reads the numbers and the contact sheet, fixes its
code, and re-runs. Build → verify → adjust → export is the loop.

### The five rules
1. **Generators first.** Round things: `lathe` / `sweep` / `pipe` / `loft`.
   Flat-sided things: `cube` + `bevel`/`inset`. Complex cuts: booleans.
2. **Ground everything.** `obj.sit_on(z)`, `obj.snap_to(other, face=...)`.
   Nothing floats; verify with `get_bounding_box()`.
3. **Materials are one-liners.** `scene.material("brass", base_color=(0.72,0.55,0.22), metallic=0.95, roughness=0.3)` then `obj.materials = [mat]`.
4. **Angles: use `rotate_deg`.** `obj.rotate` takes radians; `rotate_deg`
   takes degrees. Mixing them up is the #1 AI bug.
5. **End with `print(scene.summary())` and an export** so the caller (human
   or bot) can see what was built and open the file.

---

## Recipe — detailed character with a real face

```python
import modelforge as mf

scene = mf.Scene("Hero")
hero = mf.faces.build_character(
    scene, name="Hero", style="bust",
    skin="#f2c9a0", eye="#3aa0ff", hair="#3a2a1d",
    hair_style="ponytail", expression="smile", detail=2)

# push detail further with sculpt brushes (world-space, cosine falloff)
mf.faces.sculpt(hero["head"], brush="inflate",
                center=(0.40, -0.35, 1.72), radius=0.22, strength=0.05)  # cheek
mf.faces.sculpt(hero["head"], brush="noise",
                center=(0, -0.6, 1.55), radius=0.5, strength=0.01, seed=4)

mf.faces.set_expression(scene, hero, "surprised")   # rebuild with new expression
print(scene.summary())
scene.export("hero.glb")
```

What you get: a head with jaw shaping, **cut eye sockets** holding eyeballs
with iris + pupil, bent brows, nose + nostrils, bent lip tori, ears, a
strand-noise hair shell (bald/buzz/cap/ponytail), neck and shoulders — about
20 named parts you can animate (`hero["eyeL"].move(...)`). Expressions
(smile/frown/angry/surprised/wink) re-derive brow tilt, lip bend and eye
separation. `detail=2` adds cheekbone/brow/chin sculpting + skin pores.

## Recipe — sci-fi prop with the detail kit

```python
import modelforge as mf

scene = mf.Scene("Scanner")
hull = scene.add_cube("Hull", size=(2, 1.2, 0.8))

mf.detail_kit.panel_lines(hull, axis="x", count=3)          # seams first
mf.detail_kit.bolts(hull, face="top", grid=(3, 2), radius=0.02)
mf.detail_kit.vents(hull, face="front", count=5, width=0.06)
mf.detail_kit.greeble(hull, face="top", density=0.4, seed=3, max_size=0.12)
mf.detail_kit.wear(hull, amount=0.4, seed=1)
mf.detail_kit.superdetail(hull, subdiv=1, noise=0.002)       # always last

hull.materials = [scene.material("shell", base_color=(0.75, 0.76, 0.80),
                                 metallic=0.6, roughness=0.35),
                  scene.material("detail", base_color=(0.12, 0.13, 0.16))]
print(scene.summary())
scene.export("scanner.glb")
```

Order matters: **panel_lines → bolts/vents/greeble → wear → superdetail**.
Detail geometry lands in material slot 1 — style it after the fact.

## Recipe — MP4 video of your model (ffmpeg / Remotion)

```python
import modelforge as mf

scene = mf.Scene("Gearbox")
scene.add("Gear", mf.helpers.gear(teeth=18, module_mm=3, thickness=0.12))
anim = mf.video.Animator(scene, frames=120, fps=30)
anim.spin("Gear", axis="z", turns=2)
anim.orbit_camera(az=(0, 360), elev=(18, 28))
res = anim.render("gearbox.mp4", size=(1280, 720))
print(res)   # {"mp4": "gearbox.mp4", "frames": "gearbox_frames"}
```

* Frame directory is a **Hyperframes** bundle (`frame_0001.png…` +
  `.hyperframes.json` manifest). Everything consumes it.
* ffmpeg present → H.264 MP4. Missing → animated GIF fallback.
* Want React-quality output with title cards?

```python
mf.video.export_remotion("gearbox_frames/", "remotion_proj/",
                         title="My Gearbox", subtitle="made with ModelForge")
# then: cd remotion_proj && npm install && npx remotion render src/index.ts MFMain out.mp4
```

Other shots: `mf.video.turntable(scene, "spin.mp4")`,
`mf.video.orbit(...)`, `mf.video.flythrough(scene, "fly.mp4", eye_keyframes)`.
Custom motion: `anim.custom(fn)` where `fn(t)` moves objects; `anim.camera_track(fn)` for dolly moves.

## Recipe — Roblox: model + modern UI in one .rbxlx

```python
import modelforge as mf

scene = mf.Scene("Lobby")
crate = scene.add_cube("Crate", size=(2, 2, 2)); crate.move(0, 0, 1)
crate.materials[0].base_color = (0.75, 0.45, 0.20)
tower = scene.add_cylinder("Tower", radius=1.2, depth=6, vertices=16)
tower.move(6, 0, 3); tower.materials[0].base_color = (0.4, 0.5, 0.65)

scene.export_rbxlx("lobby.rbxlx", resolution=20,
                   include_baseplate=True, spawn=True,
                   ui_style="modern_dark")     # modern_dark | neon | clean_light
```

Open `lobby.rbxlx` in Roblox Studio. You get: models converted to anchored
**Parts** (solid voxelization + greedy box merge — no asset uploads), a
spawn pad, lighting, and a **modern ScreenGui**: top bar with coins, health
bar, 5-slot hotbar, MENU modal (M key), toast notifications — rounded
corners (UICorner), outlines (UIStroke), and a LocalScript that adds
gradients, hover/press tweens and menu behaviour at runtime. Press ▶ Play
to see it live; restyle colors in `_style_palette` inside `mf/roblox.py`.

## Recipe — Unity package (model + uGUI HUD)

```python
scene.export("model.glb")                      # for the web viewer
mf.unity.export_unity_package(scene, "asset.unitypackage")
```

Unity: **Assets ▸ Import Package ▸ Custom Package** → menu
**ModelForge ▸ Setup Demo Scene** → Play. The package contains the FBX,
`MFModernUI.cs` (runtime-built uGUI: rounded panels, health bar, hotbar,
menu; `MFModernUI.SetHealth(80, 100)` from any script), the editor scene
builder and the nine-slice skin sprite.

## Recipe — Unreal Engine (model + Slate HUD)

```python
mf.unreal.export_unreal(scene, "unreal_out/", name="Crate")
```

Folder contains `Crate.fbx` (cm, Z-up — native UE units), `MFImport.py`
(run via **Tools ▸ Execute Python Script**: imports, spawns, makes a
base-color material) and `MFModernUI.h/.cpp` — a ready-to-compile Slate
widget (top bar, health bar, menu). Push it with
`GEngine->GameViewport->AddViewportWidgetContent(SNew(SMFModernHUD));`.

## Recipe — 2D: sprites, logos, and 2D→3D

```python
import modelforge as mf

c = mf.drawing2d.Canvas(512, 512, bg="#101018")
c.circle(256, 256, 180, fill=("linear", "#ff5252", "#7c4dff", 45))
c.rect(120, 120, 272, 272, fill="#161620", radius=24, opacity=0.9)
c.text(256, 480, "PLAYER ONE", size=28, fill="#ffffff", align="center")
c.to_svg("logo.svg")           # editable vector
c.to_png("logo.png", scale=2)  # crisp raster (supersampled)
logo_mesh = c.extrude(depth=0.4)   # the drawing becomes real geometry
scene.add("Logo", logo_mesh)

# sprite sheets for 2D games
frames = [mf.drawing2d.Canvas(64, 64, bg="#202030") for _ in range(6)]
for i, f in enumerate(frames):
    f.circle(32, 32, 10 + i * 3, fill="#ff5252")
mf.drawing2d.sprite_sheet(frames, "walk.png", fps=8)   # + walk.json metadata
```

Text uses the built-in 5×7 pixel font (no system fonts required) — perfect
for HUD mockups and sprite text. `extrude()` fits the canvas into one world
unit and turns every filled shape into a watertight mesh.

## Recipe — the full pipeline (what a chatbot backend does)

```python
# 1) load the spec once, when the bot boots
spec = open("AI_SDK_SPEC.md", encoding="utf-8").read()

# 2) give the LLM: spec + this cookbook + the user request → get Python code
# 3) run it safely, capture exports
from modelforge.tools.sandbox import run_build_script
result = run_build_script(bot_code, timeout=120, out_dir="out/")

# 4) show the user: out/*.glb + preview.png (contact sheet)
# 5) or expose it as tools: modelforge serve-mcp   (MCP stdio server)
```

`python -m modelforge.tools.agent_chat "a brass lantern"` runs the whole
loop offline (mock backend) so you can watch build → snapshot → export
without any API keys.

---

## Files every format can produce (cheat sheet)

| Target | Call | Opens in |
| --- | --- | --- |
| Web / AI Studio | `scene.export("m.glb")` | three.js, glTF viewers |
| Roblox | `scene.export_rbxlx("g.rbxlx", ui_style=...)` | Roblox Studio |
| Unity | `mf.unity.export_unity_package(scene, "a.unitypackage")` | Unity Hub |
| Unreal | `mf.unreal.export_unreal(scene, "dir/", name="X")` | Unreal Editor 5 |
| Raw FBX | `mf.fbx.export_fbx(scene, "m.fbx")` | any DCC |
| Video | `mf.video.turntable(scene, "v.mp4")` | any player |
| Vector 2D | `mf.drawing2d.Canvas(...).to_svg(...)` | Illustrator / Figma |
| Raster 2D | `...to_png(...)`, `sprite_sheet(...)` | any engine |
