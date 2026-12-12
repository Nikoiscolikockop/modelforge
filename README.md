# ModelForge

**The AI writes Python. ModelForge IS the Blender.**

ModelForge is an AI-native 3D/2D modeling engine as a pure-Python package. Chatbot AIs `import modelforge` and build complete models, scenes, renders, videos and games purely with Python code - no GUI, no heavyweight deps, no plugin installs. You get a full BMesh-style mesh kernel, a fluent scene builder, a software renderer, exporters and a family of "ship it anywhere" modules (Roblox, Unity, Unreal, FIFA-style RX3, MP4 video, 2D graphics).

## Feature highlights

1. **Core 3D engine** - BMesh-style kernel: `extrude_region`, `inset_faces`, `bevel_faces`, `bridge`, `solidify`, Catmull-Clark subdivision, Laplacian smooth, manifold checks; curves with `loft`/`lathe`/`sweep`; a non-destructive modifier stack (`Subdivide`, `Smooth`, `Mirror`, `Array`, `Solidify`, `Displace`); armature + linear-blend skinning; 4x4 matrix math and seeded simplex noise.
2. **High-detail modeling & detailed faces** - `modelforge.detail`: `make_head` builds a full stylized head (~2 units tall, eyes/iris, nose, lips, brows, ears, hair), plus `sculpt_detail`, `add_wrinkles`, `add_face` and procedural skin/iris/jersey textures.
3. **MP4 video output** - `modelforge.video`: keyframe `Animation` tracks, a pure-Python MJPEG MP4 muxer (Pillow) with a PPM + ffmpeg fallback, and a `remotion_bundle` pipeline (writes a ready-to-run React/Remotion project for programmatic video).
4. **Roblox places + modern UI** - `modelforge.roblox`: programmatic `.rbxlx` places with parts, spawn points, lights, Lua scripts, a `ScreenGui`/`Frame`/`TextLabel`/`TextButton`/`UICorner`/`UIGradient` UI builder, a mesh-to-parts voxelizer and a complete `game_template`.
5. **Unity export** - `modelforge.unity`: OBJ assets plus a generated `ModelForgeSceneBuilder.cs` (a `MenuItem` that rebuilds the whole scene and Canvas UI inside the editor) and a README.
6. **Unreal export** - `modelforge.unreal`: OBJ assets plus an Unreal Python import script (`AssetImportTask`, `spawn_actor_from_object`, `MaterialEditingLibrary`, UMG WidgetBlueprint HUD) and a README.
7. **RX3 (FIFA-style) asset packages** - `modelforge.rx3`: mesh/material/texture chunk archives, raw DDS read/write, one-call `make_player_kit` (head/body/shorts/legs + skin/jersey/number/sock textures) and `make_stadium_banner`.
8. **2D graphics** - `modelforge.twod`: `VectorDrawing` (SVG + PNG), pixel `Sprite`s, `make_character_sprite` with front/side/top styles, `sprite_sheet`, and `Tilemap` with heightmap generation and SVG/PNG/JSON output.
9. **MFScript - the dedicated .mf scripting language** - `modelforge.script`: a compact, line-based, deterministic language built for AI-assisted creation. One statement per line, keyword args, `as "Name"` to create, `on "Name"` to edit, `let` variables, `repeat`/`for`/`if`/`fn` blocks, `{i}` string interpolation, plus `terrain` and `scatter` verbs. Same scenes cost 3-6x fewer tokens than Python and typos fail fast with line numbers.
10. **Procedural terrain & instancing** - `modelforge.terrain` (seeded heightfields, water planes, height bands) and `modelforge.scatter` (deterministic scatter on surfaces/rings/grids with rock/tree/pine/bush/pillar/gem prototypes, merged or per-instance).
11. **Organic mesh deformers (Tripo-style stretched meshes)** - `modelforge.core.deform` plus 8 MFScript verbs: `bend` (true arc bending - a cylinder bent 360 degrees closes into a ring), `twist`, `taper`, `stretch` (volume-compensating squash-and-stretch), `bulge`, `wave`, `spherify` and `shear`. They are pure, deterministic, topology-preserving and stack freely, so a trained AI can compose primitives + deformers into organic creatures, tentacles, hooks, muscles and stylized characters instead of rigid shapes - no new training required, the knowledge is in the vocabulary. Give primitives axial resolution first (`cylinder rings=10`, `cone rings=8`, or `subdiv`).

Everything renders and exports headlessly: run the code, get files in `out/`.

## Install

```bash
pip install git+https://github.com/Nikoiscolikockop/modelforge.git
```

or download the repository ZIP and install locally:

```bash
pip install modelforge-main.zip
```

Optional extras enable PNG textures and MP4 video (recommended):

```bash
pip install "modelforge[render] @ git+https://github.com/Nikoiscolikockop/modelforge.git"
```

The core engine is standard-library only; without Pillow the renderer falls back to PPM output and the video module writes ffmpeg-ready frame scripts instead of MP4.

## Quickstart

```python
import os

import modelforge

os.makedirs('out', exist_ok=True)

b = modelforge.new_scene()

b.add_plane('Floor', size=8.0, color='#2f3542', location=(0, 0, -0.05), scale=(1, 1, 0.1))
b.add_cylinder('MugBody', r=0.35, h=0.8, color='#e05555', location=(0, 0, 0.4))
b.add_torus('MugHandle', R=0.18, r=0.05, color='#e05555',
            location=(-0.47, 0, 0.45), rotation_deg=(0, 90, 0))

print(b.describe())        # human-readable scene summary
print(b.validate())        # [] means the scene is sane

b.render('out/quickstart.png', width=960, height=540)
b.export('out/quickstart.glb')
```

Two files appear in `out/`: a shaded preview PNG and a GLB any 3D app can open. Every fluent call returns a handle you can keep editing:

```python
mug = b.add_cylinder('Mug2', r=0.35, h=0.8, color='#cccccc', location=(2, 0, 0.4))
mug.move(2.5, 1.0, 0.4).rotate(30).paint('#4f7fd9').subdivide(1).smooth()
print(mug.bbox())
```

## The self-check loop (how AIs should use ModelForge)

1. Build with the fluent API: `b = modelforge.new_scene()`, then `b.add_cube('Box', size=1.0)` and chain on the returned handle: `handle.move(1, 0, 0)`, `handle.rotate(30)`, `handle.resize(2, 1, 1)`, `handle.subdivide(1)`.
2. Ground spatially: inspect `handle.bbox()` after placing objects.
3. Check: `print(b.describe())` and `problems = b.validate()` - fix everything until the list is empty.
4. Deliver: `b.export('out/model.glb')` (extension picks `.obj`/`.stl`/`.glb`/`.json`) and `b.render('out/render.png')`.

## For AI agents

If you are an LLM integrating with ModelForge, ingest these in order:

- [`llms.txt`](llms.txt) - LLM ingestion index: module map, golden rules, doc links.
- [`AI_SDK_SPEC.md`](AI_SDK_SPEC.md) - complete token-efficient API reference (signatures + one-line descriptions for every module).
- [`docs/MODELFORGE_WAY.md`](docs/MODELFORGE_WAY.md) - the modeling philosophy tutorial with three fully worked examples (product render, detailed character face, Roblox game with UI).
- [`docs/MFSCRIPT.md`](docs/MFSCRIPT.md) - the MFScript language reference: one page of tokens that lets an AI describe whole scenes in `.mf` scripts.
- [`docs/CHATBOT_INTEGRATION.md`](docs/CHATBOT_INTEGRATION.md) - how any chatbot website adds ModelForge as a plugin (system prompt, sandboxed execution, self-repair loop, export cheat sheet).
- [`docs/GOOGLE_AI_STUDIO.md`](docs/GOOGLE_AI_STUDIO.md) - run the single-file `bundle/modelforge_bundle.py` in Google AI Studio or any notebook.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - data flow and module responsibilities.

Golden rules in one line: `import modelforge`, build with `new_scene()`, always call `b.describe()` and `b.validate()` before export, ground placements with `handle.bbox`, and copy the closest `examples/` script as your template.

## Examples

| Script | What it produces |
|---|---|
| `examples/example_face.py` | Sculpted stylized head with lights: PNG render + GLB. |
| `examples/example_roblox_game.py` | Obby place (`.rbxlx`) with neon platforms, modern menu UI and a leaderstats Lua script. |
| `examples/example_unity.py` | Arena scene + Canvas HUD: OBJs + generated C# scene builder. |
| `examples/example_unreal.py` | Same arena + UMG HUD: OBJs + Unreal Python import script. |
| `examples/example_rx3.py` | FIFA-style player kit `.rx3` plus extracted chunk files. |
| `examples/example_2d.py` | Vector logo (SVG/PNG), noise heightmap tilemap (SVG/PNG/JSON), character sprite sheet. |
| `examples/example_video.py` | Orbiting-cube MP4 intro + Remotion bundle. |
| `examples/example_full_game.py` | End-to-end showcase producing every output type plus a printed manifest. |
| `examples/castle.mf` + `examples/example_script.py` | MFScript demo: hillside castle with terrain, towers, palisade, forest scatter. |
| `examples/vase.mf` | MFScript demo: lathe vase with swept handle, PBR materials, beads. |
| `examples/creature.mf` | MFScript demo: stylized creature built entirely with the deformer verbs (bend/twist/taper/stretch/bulge/wave/spherify/shear). |

Run any of them from the repository root:

```bash
python3 examples/example_face.py
```

## MFScript in one minute

The dedicated `.mf` language is the fastest path from prompt to model:

```mf
scene "Vase"
lathe as "Body" profile=[(0,0),(0.35,0.02),(0.42,0.25),(0.3,0.6),(0.22,0.95),(0.3,1.25),(0.42,1.45)] seg=40 color="#c96f4a"
repeat 8 as i:
    sphere as "bead_{i}" r=0.035 at=(cos(45 * i) * 0.42, 0.62, sin(45 * i) * 0.42)
light kind=sun from=(-4, 6, -5)
camera at=(2.6, 1.8, 2.6) look=(0, 0.8, 0)
render "vase.png"
export "vase.glb"
```

```bash
python -m modelforge.script examples/vase.mf --out out
```

Organic shapes come from the deformer verbs - resolution first, then
stack deformers:

```mf
cylinder as "Tail" r=0.16 h=2.4 seg=16 rings=14
bend on "Tail" axis="y" angle=210 toward="z"
taper on "Tail" start=1.0 end=0.2
```

Full grammar and verb table: [docs/MFSCRIPT.md](docs/MFSCRIPT.md).

## Tests

```bash
python -m pytest tests/ -q
```

## License

MIT - see [LICENSE](LICENSE).
