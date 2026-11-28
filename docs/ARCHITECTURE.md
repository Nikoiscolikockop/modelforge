# Architecture

How ModelForge is put together and why.

## Data flow

```
                        +------------------------+
                        |   Chatbot AI (LLM)     |
                        |  writes Python code    |
                        +-----------+------------+
                                    |
                                    v
+-------------------------------------------------------------------------------+
|                          Python process (sandbox)                             |
|                                                                               |
|   import modelforge                                                           |
|   b = modelforge.new_scene()                                                  |
|        |                                                                      |
|        v                                                                      |
|   +------------------+   add_cube() -> Handle        +--------------------+      |
|   |  SceneBuilder    | ----------------------------> |      Scene         |      |
|   |  (fluent SDK)    |   handle.move/.rotate/.scale   | Object/Camera/     |      |
|   +------------------+        |                        | Light/Material     |      |
|           |                   |                        +---------+----------+      |
|           v                   v                                  |             |
|   +------------------------------------------------+             |             |
|   |               modelforge.core                  |             |             |
|   |  primitives -> Mesh kernel -> curves ->        |             |             |
|   |  modifiers -> matrix/noise -> armature         |             |             |
|   +------------------------+-----------------------+             |             |
|                            |                                     |             |
|     describe()/validate()  |  meshes                             |             |
|                            v                                     v             |
|   +----------+  +----------+  +--------+  +------+  +-----+  +---------+     |
|   | render   |  | export   |  | detail |  | twod |  |video|  | roblox/ |     |
|   | renderer |  | obj/stl/ |  | heads/ |  | svg/ |  |mp4/ |  | unity/  |     |
|   | png/rgb  |  | glb/json |  | faces/ |  |png/  |  |remo-|  | unreal/ |     |
|   |          |  |          |  |textures|  |json  |  |tion |  | rx3     |     |
|   +----+-----+  +----+-----+  +---+----+  +--+---+  +--+--+  +----+----+     |
|        |             |            |          |         |          |          |
|        v             v            v          v         v          v          |
|   render.png    model.glb    face.glb    logo.svg  intro.mp4  game.rbxlx      |
|   frames/       model.obj    skin.png    map.json  bundle/    kit.rx3         |
|                 part.stl     sheet.png              (npm)      unity/ unreal/  |
|                                                                               |
+-------------------------------------------------------------------------------+
                                    |
                                    v
                     out/  ->  files shown to the user
                     (render.png first, then the deliverables)
```

The AI never touches the renderer, exporters or feature modules directly - it composes a `Scene` through the fluent SDK, and the scene fans out to every output pipeline. `describe()` and `validate()` close the loop by letting the AI "see" what it built before shipping files.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `modelforge` (top level) | Fluent SDK: `new_scene()` builder, handle objects, re-exports of `Scene`/`Object`/`Camera`/`Light`/`Material`/`export_*`. The only API most AIs need. |
| `modelforge.core.matrix` | 4x4 matrices: identity/translate/scale/rotate, multiply, apply, look_at, perspective. |
| `modelforge.core.noise` | Seeded simplex and fbm noise used by displacement, sculpting, textures and heightmaps. |
| `modelforge.core.mesh` | The BMesh-style kernel: `Mesh(verts, faces)` with extrude/inset/bevel/bridge/solidify, Catmull-Clark subdivision, Laplacian smooth, normals, welding, manifold checks, merging. |
| `modelforge.core.primitives` | Nine ready-made meshes (cube, plane, grid, circle, sphere, icosphere, cylinder, cone, torus). |
| `modelforge.core.curves` | `BezierCurve`, `NURBSCurve` and the `loft`/`lathe`/`sweep` surface builders that return meshes. |
| `modelforge.core.modifiers` | Non-destructive stack objects (`Subdivide`, `Smooth`, `Mirror`, `Array`, `Solidify`, `Displace`); `.apply(mesh)` returns a new mesh. |
| `modelforge.core.material` | PBR-style `Material` (base color, metalness, roughness, emission). |
| `modelforge.core.scene` | Document model: `Object`, `Camera`, `Light`, `Scene` with `describe()`, `validate()`, JSON round trip. |
| `modelforge.core.armature` | `Bone`/`Armature` with pose matrices and linear-blend-skinning deformation. |
| `modelforge.export` | `export_obj` / `export_stl` / `export_glb` / `export_json`, each accepting Scene, Object or Mesh. |
| `modelforge.render.renderer` | Software renderer: `render()` to PNG and `render_to_rgb_array()` for embedding. |
| `modelforge.detail` | High-detail modeling: `make_head`, `add_face`, `sculpt_detail`, `add_wrinkles`, `displace`, procedural skin/iris/jersey textures, `rows_to_png`. |
| `modelforge.twod` | 2D: `VectorDrawing` (SVG/PNG), pixel `Sprite`, character sprites, sprite sheets, `Tilemap` with heightmap generation. |
| `modelforge.video` | `Animation`/`Track` keyframes, `VideoRenderer` (MJPEG MP4 via Pillow, PPM + ffmpeg script fallback), `remotion_bundle`, low-level `MP4Writer`. |
| `modelforge.roblox` | `.rbxlx` places: parts/spawn/lights/scripts, `ScreenGui` UI tree, `mesh_to_parts` voxelizer, `game_template`. |
| `modelforge.unity` | OBJ assets + generated `ModelForgeSceneBuilder.cs` (`MenuItem` rebuilds meshes and Canvas UI) + `UnityUI` description. |
| `modelforge.unreal` | OBJ assets + Unreal Python import script (AssetImportTask, spawn_actor_from_object, MaterialEditingLibrary, UMG HUD) + `UMGSpec` description. |
| `modelforge.rx3` | FIFA-style `.rx3` chunk archives, `DDSWriter`/`DDSReader`, `make_player_kit`, `make_stadium_banner`. |

## Design principles

1. **Stdlib-only core.** `modelforge.core`, `modelforge.export` and the fluent SDK import nothing outside the standard library, so `import modelforge` is instant, sandbox-safe and bundle-friendly. Pillow only unlocks PNG textures and MP4 muxing; without it every feature degrades to a stdlib fallback (PPM frames + generated ffmpeg script) instead of failing.
2. **Lazy feature imports.** `modelforge.detail`, `.twod`, `.video`, `.roblox`, `.unity`, `.unreal` and `.rx3` load only when touched. Plain `import modelforge` stays fast for chatbot sandboxes, and the single-file bundle stays small enough to paste into notebooks.
3. **Non-destructive modifiers.** Modifier objects and handle modifier calls return new meshes; the input geometry is never silently mutated. In-place transforms exist only where they read naturally (`mesh.translate(dx, dy, dz)` chains and returns `self`), and `Mesh.copy()` gives explicit control.
4. **Spatial grounding everywhere.** `handle.bbox`, `b.bbox(name)`, `b.describe()` and `b.validate()` exist so an AI that cannot see the scene can still verify sizes, placements and structural sanity before export. The intended loop is run -> describe -> validate -> fix -> export.
5. **Everything is Python.** No GUI, no hidden state files, no daemon. A scene is a Python object graph serializable with `Scene.to_dict()` / `Scene.from_dict()`, so chatbots can store, diff and regenerate scenes the same way they handle any other code.
6. **Output through files.** Every pipeline (renderer, exporters, roblox/unity/unreal/rx3, video, 2D) writes into the user-chosen path, conventionally `out/`. That single convention is what makes sandbox collection, UI galleries and CI checks trivial.
