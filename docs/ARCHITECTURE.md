# Architecture

> Stack justification, data-structure diagrams and the AI feedback loop.

## 1. Technology stack: what shipped and why

| Layer | Choice | Why |
| --- | --- | --- |
| Geometry kernel | **Python + NumPy, half-edge topology** | AI sandboxes are ephemeral and often have **no compiler**; the engine must `pip install` and run anywhere (verified: pure-Python install works without gcc). Topology also lives where agents can introspect it. |
| Numeric hot kernels | **C++17 + pybind11** (optional, `native/modelforge_native.cpp`) | Welding grid, area-weighted normals, batched Möller–Trumbore raycasts and closest-point queries are 10–100× faster in C++. C++ was chosen over Rust/PyO3 because a C++ toolchain is universally present (gcc/clang preinstalled everywhere; verified here on gcc 14.2), needs no cargo, and the kernels are **stateless** (raw spans in, arrays out) which keeps the ABI surface safe. The kernel ships with identical NumPy fallbacks (`modelforge/native.py` dispatches automatically). |
| Exact CSG | **manifold3d** (pure wheel, no deps) | Industry-grade exact booleans on manifold meshes; a voxel surface-nets fallback ships in-repo for environments without it. |
| Headless rendering | **NumPy z-buffer rasterizer** | AI feedback loop must run CPU-only with zero GPU/display. Renders shaded 4-view contact sheets in ~0.2 s. |
| Interactive preview | **self-contained HTML/three.js** (roadmap item) + the contact sheet | glTF is the interchange format; any three.js viewer consumes our `.glb`. |
| Tests | pytest; exporter round-trips validated with **trimesh** | Independent implementation checks our GLB/OBJ/STL. |

**Why not a Rust-only or C++-only core?** The #1 deployment target is a
chatbot sandbox: `pip install git+https://github.com/...` must never require a
toolchain. The Python kernel is canonical; the native extension is a
best-effort accelerator that degrades silently. This is the reverse of the
classic game-engine tradeoff, and it is the right one for an AI-native tool.

## 2. Half-edge (BMesh-style) data structure

```
Mesh
 ├── verts: [Vert]            Vert
 │      each: co, index,       ├── co (np,3), index
 │      edges[], smooth       ├── edges: [Edge]   (fan)
 ├── edges: [Edge]            └── is_boundary (derived)
 │      each: v0, v1,
 │      loops: [Loop]  ───────┐ every half-edge use of this edge (≤2 = manifold)
 │      crease, sharp, seam   │
 ├── faces: [Face]            Loop (half-edge)
 │      each: loop,           ├── v (corner vertex), e (edge), f (face)
 │      mat, smooth, select   ├── next, prev   (walk the face ring)
 └── _edge_map (v0,v1)->Edge  ├── uv (per-corner UVs)
                              └── radial: e.loops list  (walk around the edge)

Face.normal()  = Newell normal (works for ngons)
Edge.is_boundary = len(loops) == 1
Mesh.is_manifold = all edges ≤ 2 loops ∧ no vertex > 2 boundary edges
Mesh.is_watertight = manifold ∧ every edge has exactly 2 faces
Mesh.volume = Σ dot(p0, p1×p2)/6 over fan triangles   (positive = outward)
```

Two low-level edits power most high-level ops:

* `split_edge(e, t)` — inserts a vertex, rewires **all** adjacent face rings.
* `split_face(f, va, vb)` — cyclic-range polygon split into two faces.
* `replace_face_verts(f, verts)` — rebuilds a face's ring in place (bevels).

## 3. Modifier stack (non-destructive)

```
MeshObject
 ├── mesh (base geometry, destructively edited via Selection ops)
 ├── modifiers: [Modifier(kind, params)]      ordered
 │     SUBSURF      Catmull-Clark, edge creases (1.0 = infinitely sharp),
 │     MIRROR       half → weld plane, drops interior plane faces
 │     ARRAY        linear / radial / curve distribution
 │     SOLIDIFY     inner shell + rim stitching
 │     SMOOTH       Laplacian / Taubin λ|μ
 │     DISPLACE     procedural noise along smooth normals
 │     SHRINKWRAP   closest-point snap onto a target
 │     LATTICE      tricubic-Bezier FFD
 │     TRIANGULATE  ear clipping
 └── evaluated() = deep copy → apply stack in order → export/render
```

Catmull-Clark: face points = centroid; edge points = (a+b+f₁+f₂)/4 (midpoint
when boundary or crease ≥ 1); vertex points = **(Q + 2R + (n−3)v)/n** (weights
sum to 1 — affine invariant; child creases halve unless 1.0).

## 4. The AI feedback loop

```
          ┌────────────────────────────────────────────────┐
          │  LLM (+ AI_SDK_SPEC.md context, system prompt) │
          └───────────────┬────────────────────────────────┘
                          │ writes ONE python build script
                          ▼
             ┌────────────────────────┐
             │ sandbox.run_build_script│  import whitelist, SIGALRM timeout,
             │ (tools/sandbox.py)     │  stdout capture, Scene adoption
             └───────────┬────────────┘
                         │ Scene
        ┌────────────────┼─────────────────────────┐
        ▼                ▼                         ▼
  scene.summary()  scene.snapshot()        scene.export("model.glb")
  (V/F, manifold,  (front/side/persp/       (PBR glTF → trimesh-validated)
   bboxes)          wireframe contact sheet)
        │                │
        └───────┬────────┘
                ▼
   agent critiques text + image → fixes script → loops
```

The same loop is exposed three ways:

1. **MCP server** (`modelforge serve-mcp`): `run_modelforge_script`,
   `get_scene_state`, `render_snapshot` (returns base64 PNG), `export_model`,
   `clear_scene` — any MCP client can drive a live scene step-by-step.
2. **Chatbot CLI** (`python -m modelforge.tools.agent_chat "..."`) with pluggable
   backends (openai-compatible / anthropic / ollama / z-ai / offline mock),
   error-fix loops and optional vision critique.
3. **Plain scripts**: agents that execute code simply `import modelforge`.

## 5. Module map

```
src/modelforge/
├── halfedge.py        # the kernel (this is the product)
├── primitives.py      # quad-correct primitive generators
├── curves.py          # Bezier / NURBS / poly curves, frames
├── surfaces.py        # lathe / loft / sweep / pipe / extrude_polygon
├── meshops/topo.py    # extrude inset bevel loop_cut bridge bisect weld dissolve ...
├── modifiers.py       # non-destructive stack
├── booleans.py        # manifold3d CSG + voxel fallback + voxel remesh
├── unwrap.py          # smart UV (axis clusters + atlas packing)
├── materials.py       # PBR materials + procedural node graph + baking
├── armature.py        # bones + automatic skin weights
├── scene.py           # scene graph, grounding helpers, export/snapshot
├── selectors.py       # semantic selection DSL + fluent editing
├── native.py          # optional C++ kernel dispatch (fallbacks included)
├── spatial.py         # grids, raycasts, closest points, mesh-mesh tests
├── noise.py           # value / perlin / fbm / voronoi / checker
├── mathutils.py       # vec/mat, frames, decompose, ear-clip helpers
├── render/            # numpy z-buffer rasterizer + contact sheets
├── exporters/         # glTF/GLB (PBR+skin), OBJ, STL
├── tools/             # cli, sandbox, mcp_server, agent_chat, loaders
└── helpers/           # mechanical / architectural / organic kits
native/modelforge_native.cpp   # optional C++17/pybind11 accelerator
tests/                        # kernel + ops + export round-trip suite
examples/                     # 6 end-to-end builds (see docs/images)
```

## 6. Verified invariants (test suite)

* Primitives: watertight, orientation-consistent, positive signed volume,
  correct genus (torus = 1).
* Ops: extrude/inset/bevel/loop-cut/bridge/bisect preserve manifoldness and
  watertightness on quad-dominant inputs; volumes match analytic values
  (cube extrude → 1.5, bisect → 0.5, frustum, sphere, ...).
* Catmull-Clark: convergent volumes, hull-respecting, crease 1.0 stays sharp.
* Booleans: exact volumes (0.216 intersect of overlapping cubes), watertight
  results, organic sphere fusion.
* glTF: parsed back with trimesh — vertex/face counts, materials, embedded
  texture, skin joints + inverse bind matrices.
