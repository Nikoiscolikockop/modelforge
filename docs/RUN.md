# RUN.md — how ModelForge runs

ModelForge ships **two engines with one API philosophy**:

| | Python engine (`modelforge`) | JS edition (`js/`) |
| --- | --- | --- |
| Where | terminal, scripts, MCP servers, AI code-execution | browser, chatbot canvas/apps, games |
| Strengths | full op set (bevel, bisect, bridge, booleans, modifiers, GLB export, armature) | zero-install, instant visuals, playable games |
| Renders | headless 4-view contact sheets (PNG) | three.js live WebGL |

## 1. Python engine (full modeling)

```bash
# from the repo
pip install -e .            # + optional native kernels (needs g++ + pybind11)
python examples/quickstart.py          # builds, renders 4 views, exports .glb/.obj/.stl
pytest tests/ -q                       # 42 tests
```

Programmatic use:

```python
import modelforge as mf

scene = mf.Scene("Mug")
mug = mf.primitives.cylinder(32, 0.4, 0.7)
mug = mf.booleans.boolean(mug, mf.primitives.cylinder(32, 0.35, 0.74), "difference")
obj = scene.add("Mug", mug, materials=[mf.materials.Material("ceramic", base_color=(0.75, 0.3, 0.25))])
obj.sit_on(0.0)
scene.snapshot("preview.png")   # 4-view contact sheet (front/side/persp/wireframe)
scene.export("mug.glb")         # PBR glTF, obj, stl, .scene JSON
```

Chatbot/agent entry points:

```bash
python -m modelforge.tools.mcp_server        # MCP stdio server (5 tools)
python -m modelforge.tools.agent_chat "make a battle-worn helmet" --backend mock
python -m modelforge.tools.cli render examples/quickstart.py
```

## 2. JS edition (browser, no install)

```bash
# repo checkout: open the playable demo directly
xdg-open web/game.html          # or double-click — loads ../js + CDN fallback

# node tests
npm install && npm test
```

In your own page:

```html
<script src="https://cdn.jsdelivr.net/npm/three@0.158.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js"></script>
<script src="https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js"></script>
<script>
  ModelForgePlay.mount("#box", ModelForgePlay.examples.gearTower);   // orbit viewer
  ModelForgePlay.game("#app", ModelForgePlay.examples.gemHuntGame);  // playable game
</script>
```

## 3. Which one when?

* "Generate a downloadable model file" → **Python** (glTF/GLB with PBR + skins).
* "Show me / let me play with it in the chat" → **JS edition**.
* Both read the same conventions (see `AI_SDK_SPEC.md` — Python + JS sections).
