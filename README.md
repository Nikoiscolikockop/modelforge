# ModelForge — AI-native 3D modeling engine & Python SDK

<p align="center">
  <img src="docs/images/helmet.png" width="49%" alt="battle-worn helmet — generated and rendered by ModelForge"/>
  <img src="docs/images/gearbox.png" width="49%" alt="gearbox assembly — generated and rendered by ModelForge"/>
</p>

**ModelForge** lets AI agents build *production-quality* 3D assets from Python
code — not stacks of primitives. It is a half-edge (BMesh-style) topology
kernel with real modeling operations, non-destructive modifiers, exact CSG
booleans, procedural materials, rigging, and AI tooling (MCP server, sandboxed
script execution, headless render feedback loops) so any chatbot can produce a
downloadable `.glb`/`.obj`/`.stl`.

```bash
pip install git+https://github.com/YOUR_USERNAME/modelforge.git
```

**And it runs in the browser with zero install** — the same engine exists as
`js/modelforge.js` (dependency-free), with a three.js adapter and a first-person
**game kit** so any chatbot (ChatGPT canvas, Claude artifacts, Google AI Studio,
your own site) can output a playable game in one HTML file:

```html
<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js"></script>
<script>
  ModelForgePlay.game("#app", ModelForgePlay.examples.gemTemple, { gemsNeeded: 6 });
  // WASD + mouse look, gravity, AABB collision, gem pickups, torch lights, win screen
</script>
```

Open `web/game.html` for the reference playable level (Gem Temple). Guides:
[Google AI Studio](docs/AI_STUDIO.md) · [chatbot plugin](docs/CHATBOT_PLUGIN.md) ·
[how to run](docs/RUN.md) · [publish to GitHub](docs/GITHUB_SETUP.md).

## What's new in v0.2 — full AI-creation toolkit

| I want the AI to make... | One call |
| --- | --- |
| Detailed characters with real faces | `mf.faces.build_character(scene, expression="smile", hair_style="ponytail")` |
| Production detail (panels, bolts, greebles) | `mf.detail_kit.panel_lines / bolts / greeble / superdetail` |
| MP4 videos of models | `mf.video.turntable(scene, "spin.mp4")` (+ Remotion emitter) |
| Roblox places with modern UI | `scene.export_rbxlx("game.rbxlx", ui_style="modern_dark")` |
| Unity packages (model + uGUI HUD) | `mf.unity.export_unity_package(scene, "a.unitypackage")` |
| Unreal imports (FBX + Slate HUD) | `mf.unreal.export_unreal(scene, "out/", name="X")` |
| 2D sprites / logos / UI art | `mf.drawing2d.Canvas(...).to_svg / to_png / extrude` |
| Raw FBX for any DCC | `mf.fbx.export_fbx(scene, "m.fbx")` |

**ModelForge is the Blender; your AI is the artist.** The AI writes the
Python above — start it with `AI_SDK_SPEC.md` (API contract) and
**docs/COOKBOOK.md** ("The ModelForge Way": patterns + copy-adapt recipes).

## Why it's different

| Typical "LLM makes 3D" | ModelForge |
| --- | --- |
| Stacks cubes/spheres | Half-edge topology: extrude, inset, **bevel (segments/profile)**, loop cut & slide, bridge, bisect/knife, weld, dissolve |
| No checks | `is_manifold / is_watertight / volume / genus`, `scene.check_intersections`, bbox grounding (`snap_to`, `sit_on`) |
| No eyes | **Headless 4-view contact sheets** (front/side/persp/wireframe) for visual self-correction, plus an MCP `render_snapshot` tool returning images |
| One-shot | Sandbox with import whitelist + timeout, error-fix loops, pluggable LLM backends (`agent_chat.py`) |

## 30-second tour

```python
import modelforge as pf

scene = pf.Scene("Lantern")
body = pf.surfaces.lathe([(0,0),(0.16,0),(0.20,0.28),(0.20,0.42),(0.0,0.655)], segments=48)
for k in range(4):                                   # pierce the sides
    import math
    cutter = pf.primitives.cube(size=(0.5,0.16,0.26))
    cutter.transform(pf.mathutils.axis_angle_matrix((0,0,1), math.pi/2*k)
                     @ pf.mathutils.translation_matrix((0.14*math.cos(math.pi/2*k), 0, 0.35)))
    body = pf.booleans.boolean(body, cutter, "difference")
obj = scene.add("Body", body, materials=[
    scene.material("brass", base_color=(0.72,0.55,0.22), metallic=0.95, roughness=0.3)])
obj.sit_on(0.0)
scene.snapshot("preview.png")   # AI visual feedback
scene.export("lantern.glb")     # PBR glTF (Y-up, trimesh-validated)
```

## Feature map

* **Kernel** (`modelforge/halfedge.py`): verts/edges/faces/per-corner UVs, edge
  creases, manifold/watertight validation, Euler characteristic & genus,
  edge-loop and edge-ring walks, ear-clip triangulation, JSON round-trip.
* **Operations** (`modelforge/meshops`): region extrude (normals/vector), inset
  (individual + region), bevel (segments + quadratic-Bézier profile + clamping),
  loop cut & slide, bridge edge loops (resample + align + cap), plane bisect
  with caps, merge-by-distance, dissolve verts/edges, triangulate, orientation
  repair.
* **Surfaces** (`modelforge/surfaces`, `modelforge/curves`): Bézier (auto
  handles) and NURBS, parallel-transport frames, lathe/revolve with poles,
  lofting with resampling, sweeping with twist/taper, pipes, polygon extrusion.
* **Modifiers** (`modelforge/modifiers`): Catmull-Clark (crease-aware, verified
  convergent), mirror, linear/radial/curve arrays, solidify, shrinkwrap,
  lattice FFD, Laplacian/Taubin smoothing, noise displacement.
* **Booleans & remesh** (`modelforge/booleans`): exact CSG via `manifold3d`,
  voxel fallback + surface-nets remesher with SDF vertex placement.
* **Materials/UV/Rig** (`modelforge/materials`, `unwrap`, `armature`): PBR
  metallic-roughness graph with procedural nodes (noise/voronoi/checker/mix)
  baked to embedded glTF textures; smart UV projection with island packing;
  bones with automatic distance-falloff weights.
* **Exporters**: glTF/GLB (materials, textures, skins — validated by trimesh),
  OBJ, binary STL, native `.scene` JSON.
* **AI tooling** (`modelforge/tools`): MCP stdio server, sandboxed script
  runner, `agent_chat.py` with openai/anthropic/ollama/z-ai/mock backends,
  repo loader, CLI (`modelforge render|serve-mcp|spec|examples`).
* **Optional native kernels** (`native/modelforge_native.cpp`): C++17/pybind11
  weld/normals/raycast/closest-point; pure-NumPy fallbacks always available.

## Chatbot integration

Paste [`docs/AI_SYSTEM_PROMPT.md`](docs/AI_SYSTEM_PROMPT.md) into any chatbot,
or wire it programmatically:

```bash
python -m modelforge.tools.agent_chat "make a battle-worn medieval helmet with brass trim" \
    --backend openai --model gpt-4o --out ./out --loops 2
modelforge serve-mcp
```

Agents that read files should fetch [`AI_SDK_SPEC.md`](AI_SDK_SPEC.md) — the
complete, token-efficient API contract with 5 worked recipes.

## Examples (all build, render, export — see `examples/`)

| Example | Techniques |
| --- | --- |
| `mechanical_gearbox.py` | meshing gears (half-pitch offset), threaded bolts, bearings, bolted plate, exact CSG |
| `ornate_lantern.py` | lathe body, boolean piercings, emissive glass, twisted handle, feet, hanging loop |
| `character_bust.py` | lofted head, swept nose/ears, fused + subdivided, inset eyes, displaced hair |
| `medieval_helmet.py` | bisected dome, battle-wear displacement, visor slit CSG, swept trim, rivet array, rig |
| `pavilion.py` | fluted columns, capitals, crown molding, pediment, roof tiles, balustrade, stairs |
| `quickstart.py` | boolean mug with swept handle |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -q          # kernel invariants, ops, booleans, exports
```

## Repository layout

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full stack
justification, data-structure diagrams and the AI feedback loop.

## Known limitations

Beveling rim edges that meet ngon caps can leave non-manifold edges (quad
bevels are fully verified); booleans require closed manifolds; the voxel
remesher is ~3-7% volumetrically low at resolutions 32-64; `edge_loop` walks
stop at non-quad fans. All are documented and test-marked.

## License

MIT — see [LICENSE](LICENSE).
