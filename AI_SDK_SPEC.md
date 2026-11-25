# AI_SDK_SPEC.md — ModelForge engine contract for AI agents

> Single-file, token-efficient reference. A chatbot/agent only needs this file
> (plus the system prompt) to write correct ModelForge scripts. Fetch raw:
> `https://raw.githubusercontent.com/YOUR_USERNAME/modelforge/main/AI_SDK_SPEC.md`

ModelForge is a half-edge (BMesh-style) 3D modeling engine in Python. **Z-up,
meters, right-handed.** Meshes are polygon soups of real topology (not
triangle soup); ngons are allowed. Export via `.glb` (PBR), `.obj`, `.stl`.

## Golden rules

1. **Never stack primitives to fake shapes.** Build with topology ops,
   surface generators, booleans, modifiers and the helper kits.
2. **One script = one scene.** Start with `scene = pf.Scene("<Name>")`,
   finish with `scene.export("model.glb")` and `print(scene.summary())`.
3. **Ground every part.** Use `obj.sit_on(z)`, `obj.snap_to(other, face=...)`,
   and verify with `obj.get_bounding_box()` and
   `scene.check_intersections(a, b)`.
4. **Materials on everything.** `scene.material(name, ...)`; assign with
   `obj.materials = [mat]`. Unwrap UVs (`pf.unwrap.smart_uv_project(mesh)`)
   before procedural materials.
5. Check topology: `mesh.is_manifold()`, `mesh.is_watertight()`.

## Quickstart

```python
import modelforge as pf

scene = pf.Scene("Mug")
mug = pf.primitives.cylinder(32, 0.4, 0.7)
mug = pf.booleans.boolean(mug, pf.primitives.cylinder(32, 0.35, 0.74), "difference")
handle = pf.surfaces.pipe([(0.4, 0, 0.05), (0.55, 0, 0), (0.55, 0, -0.15), (0.42, 0, -0.2)],
                          radius=0.035, caps=True)
merged = pf.halfedge.Mesh("Mug"); merged.merge_from(mug); merged.merge_from(handle)
pf.meshops.weld(merged, 1e-4)
obj = scene.add("Mug", merged, materials=[scene.material("ceramic", base_color=(0.75, 0.3, 0.25))])
obj.sit_on(0.0)
scene.snapshot("preview.png")      # 4-view contact sheet for visual checks
scene.export("model.glb")
```

## API surface

### Scene / objects (`pf.Scene`, `pf.MeshObject`)
```python
scene = pf.Scene("Name")
obj = scene.add(name, mesh, materials=[...], parent=None)
scene.add_cube/add_sphere/add_icosphere/add_cylinder/add_torus/add_lathe/
        add_sweep/add_pipe/add_extruded_polygon/add_loft(name, ...)
scene.material(name, base_color=..., metallic=..., roughness=..., emission=...)
obj.move(dx, dy, dz).rotate(axis, angle, origin=None).scale(sx, sy, sz)
obj.sit_on(z, gap=0.0)                     # rest on height z
obj.snap_to(other, face="top|bottom|left|right|front|back", gap=0.0)
obj.get_bounding_box() -> (min(3,), max(3,))     # world space
obj.center(); obj.matrix_world()
obj.add_modifier(kind, **params)           # non-destructive stack
obj.evaluated() -> Mesh                    # mesh with stack applied
obj.attach_armature(armature)              # auto weight painting
scene.check_intersections(a, b) -> bool    # exact triangle-level test
scene.summary() -> dict                    # names, V/F, watertight, bboxes
scene.snapshot("preview.png")              # front/side/persp/wireframe sheet
scene.export("model.glb")                  # .glb/.obj/.stl/.scene
```

### Primitives (`pf.primitives.*`) — all quad-correct, watertight
`cube(size)`, `grid(size, res)`, `plane(size)`, `circle(vertices, radius, fill)`,
`cylinder(vertices, radius, depth)`, `cone(vertices, r1, r2, depth)`,
`uv_sphere(segments, rings, radius)`, `ico_sphere(subdivisions, radius)`,
`torus(major_segments, minor_segments, R, r)`, `wedge(size)`.

### Curves & surfaces (`pf.curves`, `pf.surfaces`)
```python
c = pf.curves.BezierCurve(points)            # auto smooth handles
c = pf.curves.NurbsCurve(points, degree=3, weights=None)
pts = c.sample(n); c.length(); c.frames(n)   # parallel-transport frames
m = pf.surfaces.lathe(profile2d, segments, cap_bottom, cap_top)
    # profile = [(radius, z), ...] bottom->top; radius 0 = pole
m = pf.surfaces.loft(sections3d, cap_start, cap_end, closed_path)
m = pf.surfaces.sweep(profile2d, path3d_or_curve, twist=rad, taper=float|fn)
m = pf.surfaces.pipe(path, radius, segments, taper, caps)
m = pf.surfaces.extrude_polygon(points2d_ccw, depth)
```

### Selection & fluent editing (the core of good modeling)
```python
sel = mesh.select_faces(by="z>0.5")          # or "top"/"bottom"/.../ "all"
mesh.select_edges(by="boundary", region="top")
mesh.select_edges(by="normal:+z")
mesh.select_verts(by="near:(0,0,1),0.2")
mesh.select_edges(by="ring", seed=edge)      # edge ring through a seed
sel.grow(2).shrink(1)
top = mesh.select_faces(by="top")
top.extrude(distance=0.2)                    # -> new Selection (new faces)
top.inset(thickness=0.05, depth=0.01, individual=False)
mesh.select_edges(by="boundary").bevel(width=0.02, segments=3, profile=1.0)
mesh.select_edges(by="ring").loop_cut(slide=0.2)
mesh.select_edges(by="boundary").bridge(cap=True)   # bridge 2 boundary loops
sel.move(dx, dy, dz); sel.flatten("z"); sel.delete(); sel.dissolve()
sel.set_material(1); sel.shade_smooth(False); sel.merge_by_distance(1e-5)
```

### Topological operations (`pf.meshops.*`) — all keep meshes manifold
`extrude_faces(mesh, faces, vector=None, distance=)`, `inset_faces(..., individual=)`,
`bevel_edges(mesh, edges, width, segments, profile, clamp)`, `loop_cut(mesh, edge, slide)`,
`bridge_edge_loops(mesh, loop_a, loop_b, cap)`, `bisect_plane(mesh, point, normal, fill, clear_outer, clear_inner)`,
`weld(mesh, tol)`, `dissolve_verts/edges`, `triangulate_faces`, `fill_loop`,
`delete_faces`, `cleanup`, `orient_consistent`, `smooth_vertices_laplacian`.

### Modifiers (`pf.modifiers.*` / `obj.add_modifier`)
```python
obj.add_modifier("SUBSURF", levels=2)          # Catmull-Clark, crease-aware
obj.add_modifier("MIRROR", axis=2)             # welds across plane
obj.add_modifier("ARRAY", count=5, offset=(0.3,0,0))
obj.add_modifier("ARRAY_RADIAL", count=8, axis=2, radius=1.5)
obj.add_modifier("SOLIDIFY", thickness=0.05)
obj.add_modifier("SMOOTH", factor=0.5, iterations=3, taubin=True)
obj.add_modifier("DISPLACE", strength=0.02, scale=8, kind="perlin", seed=1)
obj.add_modifier("TRIANGULATE")
pf.modifiers.catmull_clark(mesh, levels=2)     # direct, edge-crease aware
pf.modifiers.displace(mesh, strength, scale)   # sculpting noise
```
Creases: `edge.crease = 1.0` (infinite sharp) or 0..1; `edge.sharp = True`.

### Booleans & remesh (`pf.booleans.*`) — closed manifold meshes only
```python
result = pf.booleans.boolean(a, b, "union" | "difference" | "intersect")
mesh = pf.booleans.voxel_remesh(mesh, resolution=48)   # fuse organic parts
```
Exact CSG via manifold3d; voxel fallback + surface nets when not installed.

### Helpers (`pf.helpers.*`) — parametric assembly kits
```python
pf.helpers.gear(teeth=24, module_mm=2.0, thickness=0.1, bore=0.05, lightening_holes=6)
pf.helpers.threaded_bolt(diameter, length, head_d, head_h)
pf.helpers.hex_nut(width, thickness, bore)
pf.helpers.hinge(length, width, knuckles); pf.helpers.spring(...); pf.helpers.knob(...)
pf.helpers.bearing(outer_r, inner_r, ball_r, balls)
pf.helpers.fluted_column(height, radius, flutes); pf.helpers.column_capital(...)
pf.helpers.crown_molding(length); pf.helpers.wall_with_opening(...); pf.helpers.stair(...)
pf.helpers.roof_tiles(...); pf.helpers.balustrade(...); pf.helpers.pediment(...)
pf.helpers.rock(radius, seed); pf.helpers.tree(height, seed); pf.helpers.branch(...)
pf.helpers.leaf(...); pf.helpers.tentacle(...); pf.helpers.coral(...); pf.helpers.pebble_pile(...)
```

### Materials & UVs (`pf.materials`, `pf.unwrap`)
```python
mat = scene.material("brass", base_color=(0.72,0.55,0.22), metallic=0.95, roughness=0.3)
mat = pf.materials.Material("noise", base_color=pf.materials.TexNoise(8, 4, c1, c2))
#  nodes: TexNoise(scale, detail, color1, color2), TexVoronoi(scale, c1, c2),
#         TexChecker(scale, c1, c2), MixRGB(factor, a, b)
mat.bake(mesh, size=256)                # procedural -> image (glTF export auto-bakes)
pf.unwrap.smart_uv_project(mesh)        # axis-cluster islands + atlas packing
pf.unwrap.cylinder_project(mesh); pf.unwrap.sphere_project(mesh)
```

### Armature (`pf.armature`)
```python
arm = pf.armature.Armature("Rig")
root = arm.new_bone("root", (0,0,0), (0,0,0.5))
child = arm.new_bone("arm", (0,0,0.5), (0.3,0,0.8), parent=root)
obj.attach_armature(arm)                # automatic distance-falloff weights
```
Exported to glTF (joints + weights + inverse bind matrices).

### Inspection & debugging
```python
mesh.is_manifold(); mesh.is_watertight(); mesh.is_orientation_consistent()
mesh.volume(); mesh.genus(); mesh.euler_characteristic()
mesh.validate() -> [issues]; mesh.bounding_box()
mesh.edge_ring(edge) / mesh.edge_loop(edge) -> (edges, closed)
mesh.boundary_edge_cycles() -> [vertex loops]
scene.summary(); scene.check_intersections(a, b)
```

## Recipes (copy-adapt)

**Helmet (battle-worn):** hemisphere via `bisect_plane(sphere, fill=True, clear_inner=True)`
-> `pf.modifiers.displace(strength=0.005, scale=26)` for battle wear ->
`select_edges(by="bottom").bevel(width=0.006, segments=2)` -> visor slit with a
boolean box -> swept brass trim ring -> radial rivet array -> attach armature
for the pivoting visor. See `examples/medieval_helmet.py`.

**Gear assembly:** `pf.helpers.gear(...)` (boolean bore + lightening holes),
mesh a second gear at `center_dist = m*(t1+t2)/2` with a half-pitch rotation,
shafts + `pf.helpers.bearing(...)`, bolted base plate. See
`examples/mechanical_gearbox.py`.

**Ornate lantern:** lathe profile body -> boolean window piercings -> emissive
glass insert -> swept handle/loop -> finial + feet -> smart UV + noise brass.
See `examples/ornate_lantern.py`.

**Character bust:** loft elliptical cross-sections -> swept nose/ears -> weld +
Catmull-Clark -> sphere eyes + lathe iris -> displaced hair shell -> stone
plinth. See `examples/character_bust.py`.

**Pavilion:** fluted columns + capitals -> entablature + crown molding ->
pediment + roof tiles -> balustrade + stairs. See `examples/pavilion.py`.

## Capabilities v0.2 — characters, detail, video, game engines, 2D

### Detailed characters & faces (`pf.faces`)
```python
hero = pf.faces.build_character(scene, name="Hero", style="bust",      # "head"|"bust"
                                skin="#f2c9a0", eye="#3aa0ff", hair="#2b1d16",
                                hair_style="cap",                       # bald|buzz|cap|ponytail
                                expression="smile",                     # neutral|smile|frown|angry|surprised|wink
                                asymmetry=0.15, seed=0, detail=2)       # detail 0 fast / 2 sculpt+pores
pf.faces.set_expression(scene, hero, "surprised")   # rebuilds parts
pf.faces.sculpt(obj_or_mesh, brush="inflate",       # inflate|deflate|pinch|move|smooth|flatten|noise
                center=(0.4,-0.3,1.7), radius=0.25, strength=0.06, direction=None, seed=0)
pf.faces.add_pores(mesh, strength=0.004, scale=22, seed=1)
```
Parts returned: `hero["head","eyeL/R","irisL/R","pupilL/R","browL/R","nose",
"nostrilL/R","lip_upper","lip_lower","mouth","earL/R","ear_innerL/R","hair",
"ponytail","neck","shoulders"]` — separate objects, already placed; animate
them individually. Character faces **-Y**; head center ≈ (0, 0, 1.55).

### Mechanical detail kit (`pf.detail_kit`) — operate on a MeshObject, local space
```python
pf.detail_kit.panel_lines(hull, axis="x", count=3)          # dark seam plates, do FIRST
pf.detail_kit.bolts(hull, face="top", grid=(3, 2), radius=0.03)
pf.detail_kit.bolt_circle(hull, face="front", count=8, radius=0.25)
pf.detail_kit.vents(hull, face="front", count=5, width=0.08)
pf.detail_kit.greeble(hull, face="top", density=0.4, seed=3,     # random boxes/domes/antennas
                      min_size=0.05, max_size=0.18, max_height=0.12)
pf.detail_kit.wear(hull, amount=0.5, seed=1)                # dents + soften sharp edges
pf.detail_kit.superdetail(hull, subdiv=1, noise=0.003)      # CC subdivide + micro noise, LAST
```
`face` ∈ top|bottom|front|back|left|right.  Detail geometry merges into the
mesh with material slot 1 (auto-created darker; restyle `hull.materials[1]`).
Order: panel_lines → bolts/vents/greeble → wear → superdetail.

### Video / MP4 (`pf.video`) — frames ("Hyperframes") → MP4 via ffmpeg, GIF, Remotion
```python
anim = pf.video.Animator(scene, frames=120, fps=30)
anim.spin("Gear", axis="z", turns=2).bob("Body", height=0.2, cycles=2)
anim.orbit_camera(az=(0, 360), elev=(18, 30), zoom=(1.0, 0.85))
res = anim.render("out.mp4", size=(1280, 720))   # -> {"mp4" or "gif", "frames"}
# one-liners
pf.video.turntable(scene, "spin.mp4", frames=90, fps=30, elev=20)
pf.video.orbit(scene, "shot.mp4", az=(-60, 60), elev=(12, 32))
pf.video.flythrough(scene, "fly.mp4", eye_keyframes=[(0,(8,-8,3)),(1,(6,7,2))])
# Remotion project (npm render -> MP4 with React title overlays)
pf.video.export_remotion("out_frames/", "remotion_proj/", title="Demo", subtitle="MF")
```
Frame dirs carry `.hyperframes.json` (fps/size/count). No ffmpeg on PATH →
automatic GIF fallback. Custom camera: `anim.camera_track(fn)` with
`fn(t) -> {"eye":..., "target":...}` or `{"direction":...}`.

### Game-engine exports
```python
scene.export_rbxlx("game.rbxlx", resolution=20,        # Roblox Studio place file
                   include_baseplate=True, spawn=True,
                   ui_style="modern_dark")             # modern_dark|neon|clean_light
mf.unity.export_unity_package(scene, "asset.unitypackage")   # FBX + MFModernUI.cs + editor menu
mf.unreal.export_unreal(scene, "unreal_out/", name="Crate")  # FBX + MFImport.py + Slate HUD .h/.cpp
mf.fbx.export_fbx(scene, "model.fbx")                  # raw ASCII FBX 6.1 (cm, Z-up)
```
Roblox: models become anchored Parts (voxel + greedy box merge, no asset
upload needed) grouped into Models; the place ships a modern ScreenGui
(top bar, health bar, hotbar, menu, toasts; UICorner/UIStroke) plus a
LocalScript with gradients + hover tweens (M key = menu).  Unity: import via
Assets ▸ Import Package; menu **ModelForge ▸ Setup Demo Scene**; HUD builds
at runtime (`MFModernUI.SetHealth(80,100)`).  Unreal: run `MFImport.py` in
the editor (Tools ▸ Execute Python Script); compile `MFModernUI.h/.cpp`
(Slate) into your game module.

### 2D generation (`pf.drawing2d`) — vector canvas → SVG/PNG/sprites, and 2D→3D
```python
c = pf.drawing2d.Canvas(512, 512, bg="#101018")
c.rect(120, 120, 272, 272, fill="#161620", radius=24, opacity=0.9)
c.circle(256, 256, 180, fill=("linear", "#ff5252", "#7c4dff", 45))
c.star(90, 420, 42, fill="#ffcc00")
c.path("M 380 380 C 420 340 460 420 400 450 Z", fill="#3adf9f")
c.text(256, 480, "PLAYER ONE", size=28, fill="#ffffff", align="center")  # built-in 5x7 font
c.to_svg("logo.svg"); c.to_png("logo.png", scale=2)
mesh = c.extrude(depth=0.4)                 # every filled shape -> real 3D mesh
meta = pf.drawing2d.sprite_sheet(frames_list, "walk.png", fps=8)  # + .json meta
```
Fill: `"#rrggbb"` or `("linear", color1, color2, angle_deg)`.

### Rotation note
`obj.rotate(axis, angle)` takes **radians**; `obj.rotate_deg(axis, 30)` takes
degrees. Prefer `rotate_deg` — it avoids the classic 57×-over-rotation bug.

## Known limitations (be honest in output)

* Beveling rim edges that meet **ngon caps** can produce non-manifold edges
  (quad-dominant bevels are safe). `pf.booleans.boolean` requires closed
  manifold inputs; threaded-bolt cuts fall back to a smooth shank if the
  boolean cannot seal. Voxel remesh volume is accurate to ~3-7% at resolution
  32-64 (surface-nets approximation). `mesh.edge_loop` stops at non-quad fans
  (poles); use `edge_ring` for the loop-cut walk.

## Chatbot integration

* `modelforge serve-mcp` — MCP stdio server (tools: run_modelforge_script,
  get_scene_state, render_snapshot, export_model, clear_scene).
* `python -m modelforge.tools.agent_chat "prompt" --backend openai|anthropic|ollama|zai|mock`
  — full generate -> sandbox -> snapshot -> export pipeline.
* `python -m modelforge.tools.loaders --url https://github.com/YOU/modelforge`
  — fetch this spec + llms.txt for a chatbot's context.


---

# JS edition — ModelForge.js (browser / chatbot / games)

Load order: three.js → `modelforge.js` → `mf-three.js` → `game_kit.js` →
`chatbot_bridge.js` (jsDelivr URLs in `docs/CHATBOT_PLUGIN.md`). Y-up,
meters, right-handed (three.js conventions).

## Core (`mf` = window.ModelFormorge)

```js
const scene = mf.build((s, mf) => {          // or new mf.Scene("Name")
  s.add("Name", mesh, { position: [x,y,z], rotation: [0,ry,0],
                        material: mf.material({ color: "#c8a24a", metalness: .9,
                          roughness: .3, emissive: "#a5770f", emissiveIntensity: .5,
                          texture: { kind: "checker|noise|brick|grass|stone|wood",
                                     color1, color2, repeat: [u,v] } }) });
});

mf.prim.box(w,h,d)  cylinder(rTop,rBottom,h,seg,capped)  sphere(r,seg,rings)
mf.prim.torus(R,r,seg,ring)  lathe([[radius,y]...], seg)   // radius 0 = pole
mf.prim.tube(pathPts, r, seg, caps)  plane(w,d,seg)

mesh.extrude(faceIdxs, [dx,dy,dz], dist)     // region extrude, keeps watertight
mesh.catmullClark(levels)  mesh.smooth(f, it)  mesh.displace(strength, scale, seed)
mesh.mirror(axis)  mesh.weld(eps)  mesh.merge(other, m4)  mesh.transform(m4)
mesh.isClosed()  mesh.volume()  mesh.stats()  mesh.bbox()  mesh.triArrays()
mf.ops.* are the same functions taking (mesh, ...) explicitly.
mf.M4.translate/rotX/rotY/rotZ/scale/compose/apply  ·  mf.fbm3 / mf.valueNoise3

mf.props.pillar(h,r) arch(w,h,t) wallWithDoor(w,h,t,doorW,doorH,doorX)
mf.props.stairs(steps,w,sh,sd) tower(h,r) tree(scale) rock(r,seed)
mf.props.crate(s) barrel(h,r) gem(r) torch(h)
```

## Viewer & games (`MFThree`, `MFGame`, `ModelForgePlay`)

```js
const v = new MFThree.Viewer("#box"); v.setScene(scene);   // orbit viewer
ModelForgePlay.mount("#box", ModelForgePlay.examples.gearTower);

ModelForgePlay.game("#app", sceneCode, { gemsNeeded: 6, start: [0,1.2,11.5],
  yaw: 0, sky, ground, fog: [near, far], speed, jump });
// gameplay via naming: Gem*/Coin* = collectibles, Torch*/Brazier* = flickering
// point lights, Goal*/Portal*/Exit* = win trigger, *nocollide* = walk-through
```

Guarantees (tested in `tests/js/`): box/cylinder/sphere/torus/lathe/tube are
closed with correct volumes; extrude keeps meshes closed (region faces are
replaced, Blender-style); CC subdivision converges; mirror of a half restores
a whole; colliders match placed/rotated objects.
