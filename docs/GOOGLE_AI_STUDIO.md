# Google AI Studio

Two ways to make ModelForge available inside Google AI Studio (or any notebook sandbox: Colab, Jupyter, Kaggle). Option A is the one-file bundle - recommended. Option B is pure prompt ingestion - useful when you cannot upload files.

## Option A (recommended): upload the single-file bundle

`bundle/modelforge_bundle.py` is a generated, self-contained file that embeds the whole `modelforge` package. When it is `exec()`'d it unpacks the package into a temporary directory, puts that directory first on `sys.path`, and imports ModelForge - after that, plain `import modelforge` works for the rest of the session.

1. Generate the bundle (done once, from the repository root):

   ```bash
   python3 scripts/make_bundle.py
   ```

2. Upload `bundle/modelforge_bundle.py` to the AI Studio run's file area.

3. Run this cell exactly once, before any ModelForge code:

   ```python
   exec(open('modelforge_bundle.py').read())
   ```

   You should see the banner: `ModelForge v0.1.0 ready (bundle dir: /tmp/modelforge_bundle_tmpXXXX)`.

4. From now on use the library normally:

   ```python
   import modelforge

   b = modelforge.new_scene()
   b.add_sphere('Ball', r=1.0, color='#1f6feb', location=(0, 0, 1.0))
   b.add_plane('Floor', size=6.0, color='#2f3542')
   b.scene.lights.append(modelforge.Light(kind='point', position=(3, 3, 4), intensity=1.2))

   print(b.describe())
   print(b.validate())

   b.render('render.png', width=640, height=360)
   print('Rendered -> render.png')
   ```

   Download `render.png` from the notebook's file panel to view it.

Enable PNG/MP4 support in the notebook if it is not already present:

```python
!pip install pillow
```

With Pillow installed the renderer writes real PNGs and `modelforge.video.VideoRenderer` writes true MJPEG MP4 files; without it the renderer falls back to PPM frames and the video module emits PPM frames plus a `render.sh` ffmpeg script. The core engine never needs Pillow - it is standard-library only, which is exactly why the bundle approach works in locked-down sandboxes.

If you re-run the bundle cell in a session where `modelforge` was already imported, the bundle purges stale `sys.modules` entries first, so it always wins over any previously imported copy.

## Option B: paste the docs into system instructions

When you cannot upload files, feed the two AI documents as system instructions (or as the first user message):

1. Paste `llms.txt` - the 3-sentence overview, the one-line-per-module map, and the golden rules.
2. Paste `AI_SDK_SPEC.md` - the complete token-efficient API reference.

Both files are intentionally compact so together they fit comfortably in a system prompt. Then the model writes ModelForge code exactly as it would in production:

```python
import modelforge

b = modelforge.new_scene()
b.add_cube('Crate', size=1.0, color='#c96f2f', location=(0, 0.5, 0))
b.add_sphere('Ball', r=0.5, color='#1f6feb', location=(2, 0.5, 0.5))

print(b.describe())
print(b.validate())

b.render('render.png', width=960, height=540)
b.export('scene.glb')
```

Ask the model to follow the self-check loop from the spec: run, `describe()`, `validate()`, fix, then export. `docs/MODELFORGE_WAY.md` can be pasted too when you want the full philosophy and worked examples in the prompt.

## Troubleshooting

- `ModuleNotFoundError: modelforge` - the bundle cell was not run, or it ran after an earlier failed `import modelforge` cached the failure; restart the kernel or re-run the bundle cell (it clears stale module entries).
- `ImportError: Pillow is required` - the task needs PNG/MP4 output; run `!pip install pillow` and retry.
- Renders look dark - add a second light (`modelforge.Light(kind='point', position=(-3, 2, 3), color=(255, 214, 170), intensity=0.5)`), the default camera plus one light is intentionally moody.
- Long renders - drop width/height (640x360 renders fast) and keep `mode='flat'` for quick blocking passes.
