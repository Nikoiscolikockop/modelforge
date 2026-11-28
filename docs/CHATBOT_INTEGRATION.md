# Chatbot Integration

How any chatbot website adds ModelForge as a plugin so its AI can generate real 3D/2D content: models, renders, videos, Roblox games, Unity/Unreal assets and FIFA-style kits - all from Python the model writes.

The architecture in one sentence: the chatbot LLM writes Python that calls the ModelForge fluent API, your backend runs that Python in a short-lived sandbox, and every file the code writes to `out/` is shown to the user (with `render.png` first).

## 1. Install ModelForge in your backend

Either install from GitHub:

```bash
pip install git+https://github.com/Nikoiscolikockop/modelforge.git
```

or vendor the single-file bundle (zero package management, ideal for locked-down hosts and notebooks - see `docs/GOOGLE_AI_STUDIO.md`):

```bash
python3 scripts/make_bundle.py     # generates bundle/modelforge_bundle.py
```

and make it available to your sandbox runtime:

```python
exec(open('modelforge_bundle.py').read())
import modelforge  # ready
```

Optional: `pip install pillow` in the sandbox enables PNG renders and MP4 video; without it the renderer still works (PPM fallback) and the video module emits an ffmpeg script.

## 2. System-prompt snippet (paste into your chatbot)

```text
You can build 3D/2D content with the Python library "modelforge" (preinstalled in the sandbox).
Rules:
1. Always start with: import modelforge, then b = modelforge.new_scene().
2. Build with the fluent API: b.add_cube('Box', size=1.0), b.add_sphere('Ball', r=1.0),
   b.add_cylinder('Rod', r=0.5, h=1.0), b.add_cone('Tip', r=0.5, h=1.0), b.add_torus('Ring',
   R=1.0, r=0.3), b.add_plane('Floor', size=2.0), b.add_grid('Grid', size=2.0, subdiv=8),
   b.add_icosphere('Gem', r=1.0), b.add_mesh('Part', mesh, location=(0,0,0),
   rotation_deg=(0,0,0), scale=(1,1,1), color='#rrggbb'). Every call also accepts
   location=(x,y,z), rotation_deg=(dx,dy,dz), scale=(sx,sy,sz) and color='#rrggbb'.
   Every call returns a handle with
   .move(x,y,z) .rotate(deg,axis='z') .resize(sx,sy,sz) .paint(c) .set_material(m) .mirror(axis)
   .array(count,offset=(1,0,0)) .smooth(factor,iterations) .subdivide(levels) .solidify(t)
   .displace(strength,scale) - all chainable and all returning the handle. Check placements with
   handle.bbox.
3. Angles in the fluent SDK are DEGREES; the low-level core API uses radians.
4. Before exporting: print(b.describe()) and fix every problem in b.validate() (empty list = OK).
5. Write ALL output files to the relative folder out/ (create it with
   os.makedirs('out', exist_ok=True)). Export with b.export('out/model.glb') - the extension
   picks .obj/.stl/.glb/.json - and render with b.render('out/render.png').
6. Feature modules (use only when needed): modelforge.detail (heads/faces/textures),
   modelforge.roblox (.rbxlx places + UI), modelforge.unity, modelforge.unreal, modelforge.rx3
   (FIFA-style kits), modelforge.video (MP4), modelforge.twod (SVG/PNG sprites, tilemaps).
7. Prefer adapting the closest example from examples/ instead of inventing code.
8. The user sees every file you wrote to out/ - always produce a render.png preview.
```

## 3. Execution sandbox pattern

Run each generated script in a **fresh subprocess** with a timeout, capture stdout and the exception traceback, and collect everything under `out/`. The complete, runnable runner below is the whole pattern:

```python
"""ModelForge chatbot sandbox runner (complete, runnable)."""
import os
import shutil
import subprocess
import sys
import tempfile


class ModelForgeSandbox:
    """Runs AI-generated ModelForge code in an isolated temporary directory."""

    def __init__(self, timeout=60.0, python=sys.executable):
        self.timeout = timeout
        self.python = python

    def run(self, code):
        workdir = tempfile.mkdtemp(prefix='mf_sandbox_')
        script = os.path.join(workdir, 'user_code.py')
        with open(script, 'w', encoding='utf-8') as fh:
            fh.write(code)
        try:
            proc = subprocess.run(
                [self.python, script],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            ok = proc.returncode == 0
            return {
                'ok': ok,
                'stdout': proc.stdout.strip(),
                'error': None if ok else (proc.stderr.strip() or 'unknown error'),
                'files': self._collect(workdir),
                'workdir': workdir,
            }
        except subprocess.TimeoutExpired:
            return {
                'ok': False,
                'stdout': '',
                'error': 'TimeoutExpired: code exceeded %.0f seconds' % self.timeout,
                'files': [],
                'workdir': workdir,
            }

    def _collect(self, workdir):
        out_dir = os.path.join(workdir, 'out')
        produced = []
        if os.path.isdir(out_dir):
            for root, _dirs, names in os.walk(out_dir):
                for name in names:
                    full = os.path.join(root, name)
                    produced.append(os.path.relpath(full, workdir))
        produced.sort()
        return produced

    def copy_outputs(self, result, dest_dir):
        """Copy out/ artifacts into your static/user file area; returns copied paths."""
        os.makedirs(dest_dir, exist_ok=True)
        copied = []
        for rel in result['files']:
            src = os.path.join(result['workdir'], rel)
            rel_inside_out = os.path.relpath(rel, 'out') if rel.startswith('out') else rel
            dst = os.path.join(dest_dir, rel_inside_out)
            parent = os.path.dirname(dst)
            if parent:
                os.makedirs(parent, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(dst)
        return copied


if __name__ == '__main__':
    sandbox = ModelForgeSandbox(timeout=60.0)
    demo_code = '''import os
import modelforge

os.makedirs("out", exist_ok=True)
b = modelforge.new_scene()
b.add_sphere("Ball", r=0.5, color="#1f6feb", location=(0, 0, 0.5))
print(b.describe())
print(b.validate())
b.render("out/render.png", width=640, height=360)
b.export("out/ball.glb")
'''
    result = sandbox.run(demo_code)
    print('ok:', result['ok'])
    print('stdout:', result['stdout'][:500])
    print('error:', result['error'])
    print('files:', result['files'])
```

Key properties of the pattern:

- **Fresh subprocess per request** - a crashed or `import`-heavy script cannot poison your server process; the timeout kills runaway loops.
- **stdout + traceback capture** - you show `stdout` (which contains `b.describe()`) to the user and feed `error` back to the model.
- **`out/` is the only output channel** - after a successful run, collect `result['files']`, copy them with `copy_outputs` into your static file hosting, and render `out/render.png` inline in the chat as the preview.

## 4. Self-repair loop

Feed failures back to the model so it fixes its own code - the same loop human developers use:

```python
REPAIR_PROMPT = """Your previous Python code failed.

Code:
```python
{code}
```

Error:
```
{error}
```

Fix the code and return ONLY the complete corrected Python script.
Remember: build with modelforge.new_scene(), write outputs to out/, call
b.describe() and b.validate() before exporting, and keep b.validate() empty.
"""


def self_repair_loop(code, sandbox, llm, max_attempts=3):
    """Run AI code, feed errors back to the LLM, retry.

    llm: callable(prompt: str) -> str returning a complete Python script.
    """
    history = []
    for attempt in range(1, max_attempts + 1):
        result = sandbox.run(code)
        history.append({'attempt': attempt, 'ok': result['ok']})
        if result['ok']:
            return result
        code = llm(REPAIR_PROMPT.format(code=code, error=result['error']))
    raise RuntimeError('Code failed after %d attempts: %s' % (max_attempts, history[-1]))
```

Wire it into your existing chat completion call as the `llm` callable; `max_attempts=3` covers virtually all first-run mistakes (typos, missing `os.makedirs`, wrong argument order). If a run succeeds but `b.validate()` printed problems, you can also trigger the loop by scanning `stdout` for non-empty validation lists.

## 5. Export cheat sheet

| The user asks for | The AI should call | You show the user |
|---|---|---|
| A 3D model (any app) | `b.export('out/model.glb')` or `modelforge.export_glb(b.scene, 'out/model.glb')` | `render.png` + `model.glb` |
| A 3D-printable part | `b.export('out/part.stl')` | `part.stl` |
| Blender/CAD interchange | `b.export('out/model.obj')` | `model.obj` + `model.mtl` |
| A Roblox game | `modelforge.roblox.game_template('MyGame').save('out/game.rbxlx')` or `RobloxPlace('Game').add_part('Block', size=(4, 1, 2), position=(0, 0, 0)).save('out/game.rbxlx')` | `game.rbxlx` (open in Roblox Studio) |
| A Unity scene | `modelforge.unity.UnityExporter(b.scene).save_all('out/unity', ui=ui)` | the `out/unity` folder |
| An Unreal level | `modelforge.unreal.UnrealExporter(b.scene).save_all('out/unreal', umg_spec=umg)` | the `out/unreal` folder |
| A FIFA-style kit | `modelforge.rx3.make_player_kit(name='player', jersey_color='#d00000', number=9).save('out/kit.rx3')` | `kit.rx3` + extracted chunks |
| An animated video | `modelforge.video.VideoRenderer(scene, anim).render('out/video.mp4')` | `video.mp4` (or a Remotion bundle) |
| 2D graphics / sprites / maps | `modelforge.twod.VectorDrawing(800, 300).rect(20, 20, 100, 80, fill='#1f6feb').save_svg('out/logo.svg')` / `modelforge.twod.Tilemap(40, 30).from_heightmap(fn).to_png('out/map.png')` / `make_character_sprite(style='front')` | SVG/PNG/JSON files |
| Just a look | `b.render('out/render.png', width=960, height=540)` | `render.png` |

## 6. Presentation tips

- Show `out/render.png` inline as the chat's "attachment" - it is the fastest confirmation that the generation worked.
- List remaining artifacts with file sizes; GLB and STL files are typically tens of KB, so inline download buttons are cheap.
- Surface `stdout` (the `describe()` dump) in a collapsible "engine log" section - power users love it, and it gives you free observability.
- Keep the sandbox timeout at 60 seconds for single scenes; raise to 180 seconds only when the user asks for video, which renders frame by frame.
