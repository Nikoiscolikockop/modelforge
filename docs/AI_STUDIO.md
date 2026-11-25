# AI_STUDIO.md — using ModelForge in Google AI Studio

Two integration paths, both verified by the repo's own tests and the rendered
preview in `docs/images/`.

## Path A — Playground (Python code execution): generate downloadable models

Google AI Studio's Playground can run Python. Paste a prompt like this:

```text
You are a 3D modeling agent. Run this command first and read its output to
learn the engine API:

!pip install git+https://github.com/YOUR_USERNAME/modelforge.git -q
!python -c "import urllib.request; print(urllib.request.urlopen('https://raw.githubusercontent.com/YOUR_USERNAME/modelforge/main/AI_SDK_SPEC.md').read().decode())"

Then write a Python script that uses `modelforge as mf` to build:
<paste your request, e.g. "a battle-worn medieval helmet with brass trim">
Finish with scene.snapshot("preview.png") and scene.export("model.glb").
```

What you get: a real `.glb` you can download, plus a 4-view contact-sheet PNG
rendered by the built-in headless rasterizer (works in AI Studio's sandbox —
no GPU needed). If AI Studio blocks outbound pip, upload the zip from this
repo via the file attachment and `pip install ./modelforge.zip` instead, or
have the model print the build script and run it locally.

## Path B — Build mode / apps (JS edition): live interactive 3D and games

AI Studio "Build" apps are web apps — give it this one-shot prompt:

```text
Create a single-page web app that includes these scripts (in this order):

<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js"></script>

Add a full-screen div #app. Then add this script:

ModelForgePlay.game("#app", `
  // ---- level code: uses the ModelForge.js API (scene, mf) ----
  scene.add("Floor", mf.prim.plane(20, 20), { material: mf.material({ color: "#8b8b80", roughness: .9 }) });
  for (const [x,z,ry] of [[0,-9,0],[0,9,Math.PI],[-9,0,Math.PI/2],[9,0,-Math.PI/2]])
    scene.add("Wall", mf.props.wallWithDoor(19,3,0.5,2.4,2.6,0), { position:[x,0,z], rotation:[0,ry,0],
      material: mf.material({ color:"#8a8074", roughness:.85 }) });
  scene.add("Gem1", mf.props.gem(0.16), { position:[-4,0.9,-4],
    material: mf.material({ color:"#4fd7ff", emissive:"#2fa8ff" }) });
  scene.add("Gem2", mf.props.gem(0.16), { position:[4,0.9,4],
    material: mf.material({ color:"#4fd7ff", emissive:"#2fa8ff" }) });
  scene.add("GoalArch", mf.props.arch(2,2.4,0.3), { position:[0,0,8],
    material: mf.material({ color:"#ffd76b", emissive:"#a5770f" }) });
`, { gemsNeeded: 2, start: [0, 1.2, 12], yaw: 0 });

It must be playable: WASD + mouse look (click to lock), gravity, jumping,
gem pickup with HUD, win screen at the arch.
```

Swap the level code for anything the user wants — the API is documented in
`AI_SDK_SPEC.md` (section "JS edition") and in
`ModelForgePlay.examples` (open the browser console to list them).

## Verified building blocks

* `js/modelforge.js` — mesh kernel + primitives + props: tested by
  `tests/js/smoke.js` (18 checks: closure, volumes, extrude/subdiv/weld/mirror).
* `js/mf-three.js` + `js/game_kit.js` — tested by `tests/js/three_test.js`
  (geometry arrays, colliders, rotated-wall AABBs).
* `web/game.html` — the reference playable level (Gem Temple), manually
  verified in Chromium: loads, renders, HUD, collectibles, goal arch.
