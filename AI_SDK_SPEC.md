# ModelForge AI SDK Specification

Version 0.2.0. This is the complete, token-efficient API reference for AI agents. Every entry matches the engine contract exactly. Start with section 1 (fluent SDK); drop to the `core` modules only when you need matrix math, raw mesh surgery or custom primitives.

Conventions used throughout:

- All angles in the fluent SDK are **degrees** (`rotation_deg=(0,0,0)`); the core API uses **radians**.
- Colors are `'#rrggbb'` hex strings; `Material.base_color` also accepts `(r, g, b)` floats in 0..1. Renderer/2D RGB tuples are integers 0..255.
- 3D coordinates are world-space meters, Z is up. Vectors are plain Python tuples `(x, y, z)`.
- Meshes are `modelforge.core.mesh.Mesh(verts, faces)` where `verts` is a list of `(x, y, z)` and `faces` is a list of index lists (triangles or quads).
- Write all generated files into a relative `out/` folder (`os.makedirs('out', exist_ok=True)` first) so the host application can show them to the user.

## 1. Fluent SDK - the primary AI-facing API

```python
import modelforge

b = modelforge.new_scene()
pawn = b.add_cylinder('Pawn', r=0.4, h=1.2, color='#cccccc', location=(0, 0, 0.6))
pawn.move(2, 0, 0).rotate(30).paint('#e05555')   # handles chain, all return the handle
print(pawn.bbox())
print(b.describe())
print(b.validate())
b.render('out/render.png', width=960, height=540)
b.export('out/pawn.glb')
```

### SceneBuilder - returned by `modelforge.new_scene()`

| Call | Description |
|---|---|
| `b.add_cube(name=None, size=1.0, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Add a cube; returns handle. |
| `b.add_sphere(name=None, r=1.0, seg=32, rings=16, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | UV sphere. |
| `b.add_cylinder(name=None, r=0.5, h=1.0, seg=24, capped=True, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Cylinder. |
| `b.add_cone(name=None, r=0.5, h=1.0, seg=24, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Cone. |
| `b.add_torus(name=None, R=1.0, r=0.3, seg1=32, seg2=16, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Torus. |
| `b.add_plane(name=None, size=2.0, subdiv=1, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Flat plane in XY. |
| `b.add_grid(name=None, size=2.0, subdiv=8, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Subdivided grid in XY. |
| `b.add_icosphere(name=None, r=1.0, subdiv=1, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc', material=None)` | Subdivided icosahedron. |
| `b.add_mesh(name, mesh, location=(0,0,0), rotation_deg=(0,0,0), scale=(1,1,1), color='#cccccc')` | Add any `Mesh` you built yourself. |
| `b.export(path)` | Export scene by extension: `.obj` (with `.mtl`), `.stl`, `.glb`, `.json`. |
| `b.render(path='render.png', width=1280, height=720, bg=(24,26,34), mode='shaded')` | Software render; `mode` is `'shaded'`, `'flat'` or `'wireframe'`. |
| `b.describe()` | Human-readable scene summary string - always print it before exporting. |
| `b.validate()` | List of problem strings; empty list means the scene is sane. |
| `b.bbox(name)` | World bounding box of a named object. |
| `b.objects` | List of core `Object`s currently in the scene. |
| `b.scene` | The core `Scene` (for lights, camera, materials, serialization). |

The trailing keyword arguments `location`, `rotation_deg`, `scale`, `color` and `material` are shared by every `add_*` call (they are spelled out once here rather than repeated in each row of the primitives tables below); `color` and `material` are alternative ways to give the object a surface.

### Handle - returned by every `b.add_*` call

| Call | Description |
|---|---|
| `h.move(x, y, z)` | Set world location. |
| `h.rotate(deg, axis='z')` | Rotate by degrees around `'x'`, `'y'` or `'z'`. |
| `h.resize(sx, sy=None, sz=None)` | Set scale (scalar or per-axis). |
| `h.paint(c)` | Set the display color ('#rrggbb' or tuple). |
| `h.set_material(m)` | Assign a `Material` object. |
| `h.mirror(axis)` | Mirror the mesh across an axis plane and merge. |
| `h.array(count, offset=(1,0,0))` | Array duplicates along an offset vector. |
| `h.smooth(factor=0.5, iterations=1)` | Laplacian smooth the mesh. |
| `h.subdivide(levels=1)` | Catmull-Clark subdivide the mesh. |
| `h.solidify(t=0.1)` | Give flat mesh thickness. |
| `h.displace(strength, scale)` | Noise-displace the surface. |
| `h.bend(...)` / `h.twist(...)` / `h.taper(...)` / `h.stretch(...)` / `h.bulge(...)` / `h.wave(...)` / `h.spherify(...)` / `h.shear(...)` / `h.deform(kind, **params)` | Organic deformers - signatures in section 7. |
| `h.obj` | The underlying core `Object`. |
| `h.bbox` | World-space bounding box of this object. |

Every method returns the handle, so chains like `h.move(1,2,3).rotate(45).subdivide(2)` work.

## 2. modelforge.core.matrix

| Call | Description |
|---|---|
| `mat_identity()` | 4x4 identity matrix (4 row tuples of 4 floats). |
| `mat_translate(x, y, z)` | Translation matrix. |
| `mat_scale(sx, sy, sz)` | Scale matrix. |
| `mat_rot_x(rad)` / `mat_rot_y(rad)` / `mat_rot_z(rad)` | Rotation matrices, radians. |
| `mat_mul(a, b)` | Matrix product `a * b` (apply `b` first, then `a`). |
| `mat_apply(m, p)` | Transform point `p=(x,y,z)`; returns `(x, y, z)`. |
| `mat_look_at(eye, target, up=(0,1,0))` | Camera view matrix. |
| `mat_perspective(fov_deg, aspect, near, far)` | Perspective projection matrix. |

```python
from modelforge.core.matrix import mat_translate, mat_rot_z, mat_mul, mat_apply
m = mat_mul(mat_translate(2, 0, 0), mat_rot_z(0.785398))
print(mat_apply(m, (1, 0, 0)))
```

## 3. modelforge.core.noise

| Call | Description |
|---|---|
| `simplex2(x, y)` | 2D simplex noise, roughly -1..1. |
| `simplex3(x, y, z)` | 3D simplex noise. |
| `fbm2(x, y, octaves=4, lac=2.0, gain=0.5)` | Fractal Brownian motion over `simplex2`. |

```python
from modelforge.core import noise
heights = [noise.fbm2(x * 0.1, y * 0.1) for x in range(8) for y in range(8)]
```

## 4. modelforge.core.mesh.Mesh

Constructor: `Mesh(verts, faces)`; all in-place transforms return `self` so calls chain.

| Call | Description |
|---|---|
| `m.copy()` | Deep copy. |
| `m.vertex_count()` / `m.face_count()` | Counts. |
| `m.bounding_box()` | `((min_x, min_y, min_z), (max_x, max_y, max_z))`. |
| `m.center()` | Center of the bounding box. |
| `m.size()` | Extents `(sx, sy, sz)`. |
| `m.translate(dx, dy, dz)` / `m.scale(sx, sy, sz)` / `m.rotate_x/y/z(rad)` | In-place transforms. |
| `m.transform(m4, around_center=False)` | Apply a 4x4 matrix; optionally pivot around the bbox center. |
| `m.concat(other)` | Append another mesh's geometry in place. |
| `m.triangulate()` | Convert all faces to triangles in place. |
| `m.face_normals()` / `m.vertex_normals()` | Normal lists. |
| `m.merge_vertices(eps=1e-6)` | Weld coincident vertices. |
| `m.flip_normals()` / `m.recalc_normals()` | Fix winding/normals. |
| `m.delete_faces(list)` | Remove faces by index (list may be empty). |
| `m.extrude_region(face_indices, offset=0.5)` | BMesh-style extrude of the selected faces. |
| `m.inset_faces(face_indices, thickness=0.2)` | Inset face regions. |
| `m.bevel_faces(face_indices, width=0.1, depth=0.05)` | Bevel selected faces. |
| `m.bridge(loop_a, loop_b)` | Bridge two edge loops with faces. |
| `m.solidify(thickness=0.1)` | Shell the surface into a solid. |
| `m.subdivide(levels=1)` | Catmull-Clark subdivision. |
| `m.smooth(iterations=1, factor=0.5)` | Laplacian smoothing. |
| `m.is_manifold()` | True if every edge has exactly two adjacent faces. |
| `m.get_edges()` / `m.boundary_edges()` | Edge index pairs. |
| `modelforge.core.mesh.merge_meshes(list)` | Static helper merging many meshes into one. |

```python
from modelforge.core.primitives import cube
m = cube(1.0)
top = [i for i, n in enumerate(m.face_normals()) if abs(n[2] - 1.0) < 1e-6]
m.extrude_region(top, offset=0.3).subdivide(1).smooth(iterations=2, factor=0.4)
print(m.vertex_count(), m.is_manifold())
```

## 5. modelforge.core.primitives

| Call | Description |
|---|---|
| `cube(size=1.0)` | Centered box. |
| `plane(size=2.0, subdiv=1)` | Flat XY plane. |
| `grid(size=2.0, subdiv=8)` | Subdivided XY grid. |
| `circle(r=1.0, seg=24)` | Flat ngon circle (fill or boundary per implementation). |
| `sphere(r=1.0, seg=32, rings=16)` | UV sphere. |
| `icosphere(r=1.0, subdiv=1)` | Icosahedron subdivided. |
| `cylinder(r=0.5, h=1.0, seg=24, rings=1, capped=True)` | Cylinder along Y; `rings` adds axial rows for deformers. |
| `cone(r=0.5, h=1.0, seg=24, rings=1)` | Cone along Y; `rings` adds axial rows for deformers. |
| `torus(R=1.0, r=0.3, seg1=32, seg2=16)` | Torus around Z. |

## 6. modelforge.core.curves

| Call | Description |
|---|---|
| `BezierCurve(points).evaluate(t)` | Point on the curve at `t` in 0..1. |
| `BezierCurve(points).to_polyline(n)` | Approximate with `n` segments as a `Mesh` polyline / point list. |
| `NURBSCurve(points, degree=3, weights=None)` | Non-uniform rational B-spline. |
| `loft(profiles, close=False)` | Skin a list of same-length 2D/3D profile loops into a mesh. |
| `lathe(profile2d, seg=24)` | Revolve a `(radius, height)` profile around the vertical axis. |
| `sweep(profile2d, path3d, seg=24)` | Sweep a closed 2D profile along a 3D path. |

```python
from modelforge.core import curves
profile = [(0.0, 0.0), (0.2, 0.05), (0.25, 0.3), (0.12, 0.6), (0.16, 0.8)]
vase = curves.lathe(profile, seg=32)
```

## 7. modelforge.core.modifiers

Each modifier is an object with `.apply(mesh)` returning a **new** `Mesh` (the input is not mutated).

| Call | Description |
|---|---|
| `Subdivide(levels=1)` | Catmull-Clark subdivision. |
| `Smooth(factor=0.5, iterations=1)` | Laplacian smoothing. |
| `Mirror(axis='x', merge_dist=1e-4)` | Mirror across the axis plane and weld. |
| `Array(count=3, offset=(1.0,0,0))` | Duplicate count times along the offset. |
| `Solidify(thickness=0.1)` | Shell into a solid. |
| `Displace(noise_fn=None, strength=0.1, scale=1.0)` | Displace along normals with a noise function. |

```python
from modelforge.core import modifiers
from modelforge.core.primitives import plane
mesh = modifiers.Array(count=6, offset=(1.5, 0, 0)).apply(plane(1.0, subdiv=4))
```

### modelforge.core.deform - the organic-shape vocabulary

Pure `mesh -> new Mesh` deformers that turn primitives into stretched,
organic, image-to-3D style meshes (creatures, tentacles, hooks,
muscles, blobs).  Topology is preserved, so they stack in any order;
all are deterministic; `axis=` is the travel direction (default `y`).

| Call | Description |
|---|---|
| `bend(mesh, axis='y', angle=90, toward='x', origin=None, length=None)` | True arc bend; `angle=360` closes a cylinder into a ring. |
| `twist(mesh, axis='y', angle=180, origin=None, length=None)` | Progressive twist of cross-sections. |
| `taper(mesh, axis='y', start=1.0, end=0.0, power=1.0, ...)` | Scale cross-sections start to end. |
| `stretch(mesh, axis='y', factor=2.0, keep_volume=True)` | Squash-and-stretch; thickness auto-compensates. |
| `bulge(mesh, axis='y', factor=1.4, at=0.5, radius=0.35, ...)` | Gaussian bulge - muscles, bellies. |
| `wave(mesh, axis='y', amp=0.15, freq=3.0, phase=0.0, toward='x', ...)` | Sine ripple perpendicular to axis. |
| `spherify(mesh, factor=0.6)` | Blend toward enclosing sphere (soft blobs). |
| `shear(mesh, axis='y', factor=0.5)` | Skew - cartoon lean. |
| `deform(mesh, 'bend', **params)` | Dispatch by name; `DEFORMERS` maps all kinds. |

The same ops exist as fluent `Object` methods: `handle.bend(...)`,
`handle.twist(...)`, `handle.taper(...)`, `handle.stretch(...)`,
`handle.bulge(...)`, `handle.wave(...)`, `handle.spherify(...)`,
`handle.shear(...)`, `handle.deform('twist', angle=90)`.
Give primitives axial resolution first (`cylinder rings=10` or
`handle.subdivide(1)`) so deformers have geometry to move.

```python
from modelforge.core.primitives import cylinder
from modelforge.core.deform import bend, taper
mesh = taper(bend(cylinder(r=0.3, h=2.4, seg=16, rings=14),
                  axis='y', angle=210.0, toward='z'), end=0.2)
```

## 8. modelforge.core.material

| Call | Description |
|---|---|
| `Material(name, base_color=(1,1,1), metalness=0.0, roughness=0.5, emission=(0,0,0))` | PBR-style material. `base_color` accepts `(r,g,b)` floats 0..1 or `'#rrggbb'`. `emission` accepts floats 0..1 or hex. |

```python
from modelforge.core.material import Material
gold = Material('Gold', base_color='#d4af37', metalness=0.9, roughness=0.25)
```

## 9. modelforge.core.scene

| Call | Description |
|---|---|
| `Object(name, mesh=None, location=(0,0,0), rotation=(0,0,0), scale=(1,1,1), material=None, modifiers=None, parent=None)` | Scene object; `rotation` is radians, `modifiers` is a list of modifier objects. |
| `obj.evaluated()` | Mesh with the modifier stack applied. |
| `obj.world_matrix()` | Composed 4x4 world matrix (parent chain included). |
| `obj.bounding_box_world()` | World-space bbox `((min),(max))`. |
| `Camera(location=(0,-5,2), look_at=(0,0,0), fov=45)` | Perspective camera. |
| `Light(kind='sun'|'point', position, direction, color, intensity)` | Light; sun uses `direction`, point uses `position`. |
| `Scene(name)` | Document root: `.add(obj)`, `.objects`, `.camera`, `.lights`, `.materials`, `.add_material(mat)`. |
| `scene.describe()` | Readable summary string. |
| `scene.validate()` | List of problem strings (missing camera, empty object names, degenerate meshes, etc.). |
| `scene.to_dict()` / `Scene.from_dict(d)` | JSON-serializable round trip. |

```python
import modelforge
from modelforge.core.material import Material

scene = modelforge.Scene('Demo')
mat = Material('Plastic', base_color='#1f6feb')
scene.add_material(mat)
obj = modelforge.Object('Cube', mesh=modelforge.core.primitives.cube(1.0), material=mat, location=(0, 0, 0.5))
scene.add(obj)
scene.lights.append(modelforge.Light(kind='sun', position=(4, 6, 5), direction=(-0.4, -0.6, -0.4), intensity=1.1))
print(scene.describe(), scene.validate())
```

## 10. modelforge.core.armature

| Call | Description |
|---|---|
| `Bone(name, head, tail, parent=None)` | One bone segment. |
| `Armature().add_bone(name, head, tail, parent)` | Register a bone, returns the `Bone`. |
| `arm.pose(bone_name, m4)` | Set a pose matrix for a bone (radians-free, pure matrix). |
| `arm.apply(mesh, weights)` | Deform a mesh with linear blend skinning; `weights` holds the per-vertex bone influences. |

## 11. modelforge.export

All four accept a `Scene`, `Object` or `Mesh`.

| Call | Description |
|---|---|
| `export_obj(x, path, mtl=True)` | Wavefront OBJ plus optional MTL. |
| `export_stl(x, path, binary=True)` | STL (binary by default). |
| `export_glb(x, path)` | Binary glTF 2.0. |
| `export_json(x, path)` | ModelForge JSON scene format. |

```python
import modelforge
b = modelforge.new_scene()
b.add_sphere('Ball', r=0.5, location=(0, 0, 0.5))
modelforge.export_glb(b.scene, 'out/ball.glb')
```

## 12. modelforge.render.renderer

| Call | Description |
|---|---|
| `render(scene, path='render.png', width=1280, height=720, bg=(24,26,34), mode='shaded')` | Software render to PNG; `mode` in `'shaded'|'flat'|'wireframe'`. Returns the path. |
| `render_to_rgb_array(scene, width, height, bg, mode)` | Returns `(bytes, w, h)` RGB pixel buffer for UI embedding. |

## 13. modelforge.detail - high-detail modeling and faces

| Call | Description |
|---|---|
| `make_head(style='stylized', seed=0)` | Full stylized head mesh (about 2 units tall) with eyes/iris, nose, lips, brows, ears and hair. |
| `add_face(head_mesh, eye_color=None)` | Add or refresh the face features on a head mesh. |
| `displace(mesh, strength=0.05, scale=2.0, noise_fn=None)` | Noise displace a mesh (defaults to the core simplex noise). |
| `add_wrinkles(mesh, intensity=0.5)` | Age/detail wrinkles around eyes, mouth and forehead. |
| `sculpt_detail(mesh, level=1)` | Multi-pass sculpt: subdivision plus localized detail bumps. |
| `skin_texture(size=256, tone=(224,172,140))` | Procedural skin rows `(w, h, rows)`. |
| `iris_texture(size=128, color=(60,120,200))` | Procedural eye iris rows. |
| `jersey_texture(size=256, primary='#d00000', secondary='#ffffff')` | Procedural fabric rows. |
| `rows_to_png(path, w, h, rows)` | Save a rows texture as PNG (needs Pillow). |
| `hex_to_rgb('#rrggbb')` | Convert to `(r, g, b)` integers. |

```python
import modelforge
head = modelforge.detail.make_head(seed=3)
head = modelforge.detail.sculpt_detail(head, level=1)
b = modelforge.new_scene()
b.add_mesh('Head', head, color='#e8b08c')
b.scene.lights.append(modelforge.Light(kind='point', position=(3, 3, 4), intensity=1.2))
b.render('out/face.png', width=960, height=720)
```

## 14. modelforge.twod - vector and pixel graphics

| Call | Description |
|---|---|
| `VectorDrawing(width, height, bg)` | SVG-first canvas; shape methods return the drawing so calls chain. |
| `d.rect(x, y, w, h, fill, stroke)` / `d.circle(x, y, r, fill)` / `d.ellipse(x, y, rx, ry, fill)` / `d.polygon(points, fill)` / `d.line(x1, y1, x2, y2, color, width)` / `d.path(d, fill)` / `d.text(x, y, text, size, fill)` | Draw primitives. |
| `d.to_svg()` / `d.save_svg(path)` / `d.save_png(path, scale=1)` | Output (PNG needs Pillow). |
| `Sprite(w, h)` | Pixel canvas: `.set_px(x, y, color)`, `.fill_rect(x, y, w, h, color)`, `.draw_circle(cx, cy, r, color)`. |
| `make_character_sprite(palette=None, style='side', size=16)` | Pixel character; `style` in `'front'`, `'side'`, `'top'`. |
| `sprite_sheet(sprites, columns)` | Pack sprites into one sheet `Sprite`. |
| `export_sprite_png(sprite, path, scale=4)` | Save sprite/sheet as upscaled PNG. |
| `Tilemap(w=40, h=30, tile_size=32)` | Grid tilemap: `.set(x, y, tile)`, `.fill(tile)`, `.border(tile)`, `.from_heightmap(fn)` (maps a height function over the grid; optional mapping arguments default sensibly), `.to_svg(path)`, `.to_png(path)`, `.to_json(path)`, `Tilemap.from_json(path)`. |

```python
from modelforge.twod import VectorDrawing, Tilemap
from modelforge.core import noise

logo = VectorDrawing(400, 120, bg='#10131a')
logo.rect(20, 20, 80, 80, fill='#1f6feb').text(120, 50, 'MODELFORGE', size=32, fill='#e8ecf4')
logo.save_svg('out/logo.svg')

tm = Tilemap(40, 30)
tm.from_heightmap(lambda x, y: noise.fbm2(x * 0.08, y * 0.08))
tm.to_svg('out/map.svg')
```

## 15. modelforge.video - animation and MP4

| Call | Description |
|---|---|
| `Animation(duration=5.0, fps=30, ease='linear', loop=False)` | Animation container; `.duration_frames` gives the total frame count. |
| `anim.track(object_name)` | Get/create a `Track` bound to an object by scene name. |
| `track.move(keys)` | Position keys: a list of `(t, x, y, z)` tuples; `t` in seconds. |
| `track.rotate(keys)` | Rotation keys in **radians**: a list of `(t, rx, ry, rz)` tuples. |
| `track.scale(keys)` | Scale keys: a list of `(t, sx, sy, sz)` tuples. |
| `anim.evaluate(t, scene)` | Apply the animation state at time `t` onto the scene. |
| `VideoRenderer(scene, animation=None, fps=30, width=960, height=540, bg=(24,26,34), mode='shaded')` | Frame-by-frame renderer. |
| `vr.render(out='out.mp4', quality=88)` | Pure-Python MJPEG MP4 when Pillow is present; otherwise writes PPM frames plus a `render.sh` ffmpeg script. Returns the path. |
| `vr.render_frames_dir(out_dir)` | Render numbered PNG/PPM frames only. |
| `remotion_bundle(scene, animation=None, out_dir='remotion_bundle', fps=30, width=960, height=540)` | Writes `package.json`, `tsconfig.json`, `src/index.ts`, `src/Root.tsx`, `src/Scene.tsx`, `public/frames/*.png` and a README; the user runs `npm install && npm run render` to produce an MP4. Returns `out_dir`. |
| `MP4Writer(path, fps, width, height)` | Low-level muxer: `.add_jpeg_frame(bytes)`, `.close()`. |

```python
import math
import modelforge

b = modelforge.new_scene()
b.add_cube('Cube', size=1.0, color='#1f6feb')
anim = modelforge.video.Animation(duration=3.0, fps=30)
ts = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
anim.track('Cube').move(
    [(t, 3.0 * math.cos(2 * math.pi * t / 3.0), 0.5, 3.0 * math.sin(2 * math.pi * t / 3.0)) for t in ts]
)
modelforge.video.VideoRenderer(b.scene, anim, fps=30, width=640, height=360).render('out/orbit.mp4')
```

## 16. modelforge.roblox - places and UI

| Call | Description |
|---|---|
| `RobloxPlace(name)` | `.rbxlx` document builder. |
| `p.add_part(name, size=(4,1,2), position, yaw_deg, color, material='Plastic', shape='Block', anchored=True, transparency=0.0, can_collide=True)` | Add a part; `shape` in `'Block'|'Ball'|'Cylinder'|'Wedge'`. |
| `p.add_spawn(position)` | Spawn location. |
| `p.add_point_light(part_name, brightness, range_)` | Light inside a part. |
| `p.add_script(name, source, kind='Script')` | Lua script; `kind` in `'Script'|'LocalScript'`. |
| `p.set_gui(gui)` | Attach a `ScreenGui` tree. |
| `p.save(path)` | Write the `.rbxlx` file; returns the path. |
| `ScreenGui(name)` | UI root; `.frame(name, position, size, bg, transparency, corner_radius)` returns a `Frame`. |
| `Frame.textlabel(name, text, position, size, bg, text_color, text_size, font, text_x_alignment)` | Label child. |
| `Frame.textbutton(name, text, position, size, bg, text_color, text_size, corner_radius)` | Button child. |
| `Frame.image(name, position, size, image_id)` | Image child. |
| `Frame.uigradient(colors, rotation)` / `Frame.corner(radius)` | Decorators attached to the last child. |
| `mesh_to_parts(mesh, voxel_size=1.0, max_parts=2000)` | Voxelize a mesh into a list of `dict(size, position)` part specs. |
| `add_mesh_to_place(place, mesh, name, color, voxel_size, position, yaw_deg)` | Voxelize and add as parts in one call. |
| `game_template(name='MyGame', width=64, length=64)` | Complete starter place: baseplate, walls, spawn, welcome UI and a leaderstats script. |

UI builder methods return the parent so calls chain: `ScreenGui('UI').frame('Menu', position=(20, 20), size=(260, 140), bg='#0f1420', corner_radius=12).textlabel('Title', 'OBBY DEMO', position=(10, 10), size=(240, 40), text_size=28).textbutton('Play', 'PLAY', position=(30, 70), size=(200, 44), corner_radius=10)`.

```python
import modelforge
place = modelforge.roblox.game_template('Obby Demo')
for i in range(3):
    place.add_part(name='P%d' % i, size=(6, 1, 6), position=(0, 2 + i * 1.5, -(i + 1) * 10), color='#1f6feb', material='Neon')
place.save('out/obby.rbxlx')
```

## 17. modelforge.unity - Unity export

| Call | Description |
|---|---|
| `UnityExporter(scene)` | Wraps a `Scene`. |
| `ue.save_obj(dirpath)` | Write one OBJ per object. |
| `ue.save_builder_csharp(path, namespace, ui=None)` | Write `ModelForgeSceneBuilder.cs` with a `MenuItem` that rebuilds all meshes and optionally a Canvas UI. |
| `ue.save_all(dirpath, ui=None)` | OBJs + builder C# + `README_UNITY.txt`; returns the written paths. |
| `UnityUI()` | UI description builder: `.canvas()`, `.panel(name)`, `.text(name, text)`, `.button(name, text)`, `.image(name)`, `.to_json(path)`; methods return the builder for chaining. |

```python
import modelforge
b = modelforge.new_scene()
b.add_cube('Crate', size=1.0, color='#c96f2f', location=(0, 0.5, 0))
ui = modelforge.unity.UnityUI().canvas().panel('Hud').text('Title', 'Built with ModelForge').button('Btn', 'Start')
modelforge.unity.UnityExporter(b.scene).save_all('out/unity', ui=ui)
```

## 18. modelforge.unreal - Unreal export

| Call | Description |
|---|---|
| `UnrealExporter(scene)` | Wraps a `Scene`. |
| `ue.save_obj(dirpath)` | Write one OBJ per object. |
| `ue.save_import_script(path, umg_spec=None)` | Write `mf_import.py`, an Unreal Python script using `AssetImportTask`, `spawn_actor_from_object`, `MaterialEditingLibrary` and optionally a WidgetBlueprint HUD. |
| `ue.save_all(dirpath, umg_spec=None)` | OBJs + import script + `README_UNREAL.txt`; returns the written paths. |
| `UMGSpec()` | UMG HUD description builder: `.canvas_panel()`, `.text_block(name, text)`, `.button(name, text)`, `.image(name)`, `.to_json(path)`. |

## 19. modelforge.rx3 - FIFA-style asset packages

| Call | Description |
|---|---|
| `RX3Package(name)` | Container for mesh/material/texture chunks. |
| `pkg.add_material(name, base_color, roughness, metalness)` | Material chunk. |
| `pkg.add_mesh(name, mesh, material=None, uv=None)` | Mesh chunk with optional UVs. |
| `pkg.add_texture(name, rows, width, height)` | Texture chunk from pixel rows. |
| `pkg.add_texture_dds(name, dds_bytes, width, height)` | Texture chunk from raw DDS bytes. |
| `pkg.save(path)` | Write the `.rx3` archive. |
| `RX3Package.load(path)` | Class method: read an `.rx3` archive back. |
| `pkg.export_extract(dirpath)` | Dump every chunk as standalone files; returns the file list. |
| `DDSWriter.write(path, width, height, rows)` / `DDSReader.read(path)` | Raw DDS texture IO; reader returns `(w, h, rows)`. |
| `make_player_kit(name='player', jersey_color='#d00000', shorts_color='#ffffff', skin_tone='#e8b08c', sock_color='#ffffff', number=9, seed=1)` | Complete player: head/body/shorts/legs meshes plus skin/jersey/number/sock textures. |
| `make_stadium_banner(text, bg, fg, width, height)` | Texture banner package. |

```python
import modelforge
kit = modelforge.rx3.make_player_kit(name='striker', jersey_color='#d00000', number=9)
kit.save('out/striker.rx3')
```

## 20. MFScript - the dedicated .mf scripting language

For whole scenes, write an MFScript program instead of Python: it is
token-efficient, deterministic and fails fast with line numbers.

```python
from modelforge.script import run_script, run_file

manifest = run_file('examples/castle.mf', out_dir='out')
# or: manifest = run_script(source_text, out_dir='out')
manifest['objects'], manifest['renders'], manifest['exports'], manifest['warnings']
```

CLI: `python -m modelforge.script script.mf --out out` (prints the JSON
manifest).  Full reference: `docs/MFSCRIPT.md`.  Language summary:

- Statements (one per line): `scene "N"`, `let x = expr`,
  `VERB as "Name" ...`, `VERB on "Name" ...`, `print expr`,
  `repeat N as i:` / `for i in range(a, b, s):` / `if c:` / `else:`
  blocks, `fn name(p):` + `call name(args)`, `return`, `# comments`.
- Create verbs: `box sphere icosphere cylinder cone torus plane grid
  circle lathe sweep terrain scatter merge` (cylinder/cone take
  `rings=` for axial resolution).
- Edit verbs (target via `on "Name"` or last created):
  `move rotate resize paint material subdiv smooth solidify mirror
  array displace extrude inset bevel`.
- Deformer verbs (organic shapes; stack freely, preserve topology):
  `bend twist taper stretch bulge wave spherify shear` - e.g.
  `cylinder as "Tail" rings=14` then `bend on "Tail" angle=210` then
  `taper on "Tail" end=0.2`.  See `docs/MFSCRIPT.md` for recipes.
- Scene/output verbs: `light camera render export`.
- Common kwargs: `at= rot= scale= color= r= R= h= seg= rings= size=
  subdiv= strength= level= thickness= faces= kind= count= seed=
  layout= axis= angle= toward= factor= amp= freq= radius=`.
- String interpolation `"post_{i}"`; expressions `+ - * / ( ) [ ]`,
  math builtins `abs min max floor ceil round sqrt sin cos tan atan
  pow int float`, scene queries `count() verts("N") faces("N")
  exists("N") bbox("N")`, `rand()` (seeded, default 1337).
- Caps: 500 iterations per loop, 900 objects, recursion depth 24.
  Errors: `MFScriptSyntaxError` / `MFScriptRuntimeError` (both subclass
  `MFScriptError`); the manifest is JSON-safe and includes `objects`,
  `verts`, `faces`, `renders`, `exports`, `log`, `warnings`.

## 21. Self-check loop

Never export blind. Follow this loop every time you generate ModelForge code:

1. **Run** your code.
2. **Describe**: `print(b.describe())` and confirm the scene contains the objects, materials and lights you intended.
3. **Validate**: `problems = b.validate()`; fix your code until the list is empty.
4. **Ground**: print `handle.bbox()` for key objects and confirm sizes and positions match your intent (no accidental interpenetration or floating).
5. **Deliver**: only then `b.render('out/render.png')` and `b.export('out/model.glb')` into `out/`.

```python
import os

import modelforge

os.makedirs('out', exist_ok=True)

b = modelforge.new_scene()
crate = b.add_cube('Crate', size=1.0, color='#c96f2f', location=(0, 0, 0.5))
ball = b.add_sphere('Ball', r=0.5, color='#1f6feb', location=(2, 0, 0.5))

print(b.describe())
problems = b.validate()
for p in problems:
    print('FIX ME:', p)

if not problems:
    print('bbox Crate:', crate.bbox())
    print('bbox Ball :', ball.bbox())
    b.render('out/check.png', width=640, height=360)
    b.export('out/check.glb')
    print('Delivered out/check.png and out/check.glb')
else:
    print('Self-check failed - fix the problems and run again.')
```

If an exception is raised, read the traceback, fix the code and run the loop again. The full philosophy and three worked examples are in `docs/MODELFORGE_WAY.md`.
