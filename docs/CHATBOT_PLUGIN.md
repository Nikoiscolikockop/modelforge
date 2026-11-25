# CHATBOT_PLUGIN.md — ModelForge as a chatbot-website plugin

Any chatbot that can output an HTML preview (ChatGPT canvas, Claude artifacts,
Gemini/AI Studio apps, Poe, HuggingChat, your own site) can run ModelForge
games and 3D viewers with **zero build step** — everything is 4 script tags
plus scene code.

## The plugin contract

```html
<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js"></script>
```

`chatbot_bridge.js` exposes **`ModelForgePlay`**:

| API | What it does |
| --- | --- |
| `ModelForgePlay.mount(selector, code)` | orbitable 3D viewer of the built model |
| `ModelForgePlay.game(selector, code, opts?)` | **playable first-person game** (WASD + mouse look, gravity/jump, AABB collision, gem collectibles, torch lights, HUD, win screen) |
| `ModelForgePlay.snapshot(code, size)` | PNG data-URL thumbnail of a model |
| `ModelForgePlay.examples` | 4 ready scene codes: `gemTemple`, `gearTower`, `crystalCave`, `gemHuntGame` |

Scene `code` is JS evaluated as `function(scene, mf)`: build with
`mf.prim.*` (box, cylinder, sphere, torus, lathe, tube, plane), `mf.props.*`
(pillar, arch, wallWithDoor, stairs, tower, tree, rock, crate, barrel, gem,
torch), `mf.ops.*` (extrude, catmullClark, mirror, displace, weld, smooth),
`mf.material(...)` (PBR + procedural canvas textures: checker, noise, brick,
grass, stone, wood).

**Naming conventions drive gameplay:** objects named `gem…`/`coin…` are
collectibles, `torch…`/`brazier…` get flickering lights, `goal…`/`portal…`/`exit…`
are win triggers, names containing `nocollide` are walk-through.

## Copy-paste prompt for any chatbot

```text
Make me a playable browser game using the ModelForge plugin. Output ONE
complete HTML file that includes:

<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js"></script>

Then in a <script> tag call:
  ModelForgePlay.game("#app", `...level code...`, { gemsNeeded: N, start: [x,y,z], yaw: 0 });
The level code runs as function(scene, mf) and uses:
  mf.prim.box(w,h,d) / cylinder(rTop,rBottom,h,seg) / sphere(r,seg,rings) /
    torus(R,r) / lathe([[radius,y]...], seg) / tube(pathPts, r, seg) / plane(w,d)
  mf.props.pillar(h,r) / arch / wallWithDoor(w,h,t,doorW,doorH,doorX) / stairs /
    tower / tree / rock(r,seed) / crate / barrel / gem(r) / torch(h)
  mf.ops.extrude(mesh, faceIdxs, [x,y,z], dist) / catmullClark(mesh, n) /
    mirror(mesh, axis) / displace(mesh, strength, scale, seed) / weld(mesh, eps)
  mf.material({ color, metalness, roughness, emissive, emissiveIntensity,
                texture: { kind: "checker|noise|brick|grass|stone|wood", repeat:[u,v] } })
Rules: name collectibles "Gem1..", name the win trigger "Goal...", put at least
one "Torch..." for light, ground the level so the player can walk everywhere,
and make the game winnable. Theme: <YOUR THEME>.
```

The chatbot's HTML preview then runs the game immediately. Example themes that
work well: dungeon gem hunt, parkour towers over lava, museum of generated
sculptures, crystal cave, medieval village.

## Self-hosting sites

If the site can't load jsDelivr, paste the four `js/*.js` files into the HTML
inline (they are dependency-free except three.js) — order matters.

## Programmatic use (your own chatbot backend)

If your chatbot executes JS server-side or in a sandboxed iframe:

```js
const MF = require("modelforge/js/modelforge.js");   // node, no three needed
const scene = MF.build((s, mf) => s.add("Crate", mf.props.crate(0.6)));
console.log(scene.stats());                          // verts/faces/closed/volume
```

Trust note: `ModelForgePlay` evaluates the scene code you give it (like any
game scripting). Only run scenes you wrote or got from your own model.
