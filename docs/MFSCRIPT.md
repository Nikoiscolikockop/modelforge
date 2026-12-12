# MFScript — the ModelForge scripting language

MFScript is ModelForge's dedicated scripting language for AI-assisted
model creation.  Instead of emitting full Python programs, an AI writes
a compact `.mf` script: one statement per line, keyword arguments, no
imports, no boilerplate.  The constrained grammar fails fast on typos
(with line numbers) instead of silently producing wrong geometry, and
the same scene usually costs **3-6x fewer tokens** than the equivalent
Python.

Run a script:

```bash
python -m modelforge.script examples/castle.mf --out out
```

or from Python:

```python
import modelforge

manifest = modelforge.script.run_file('examples/castle.mf', out_dir='out')
print(manifest['objects'], manifest['renders'], manifest['exports'])
```

or from another program:

```python
from modelforge.script import run_script

manifest = run_script('box as "Crate" size=1\nrender "crate.png"',
                      out_dir='out')
```

## Design rules (why the language looks like this)

1. **Deterministic** — every run of the same script produces the same
   model.  `rand()` is seeded (default `1337`, override with
   `run_script(..., rand_seed=...)` or `--seed`).
2. **Line-based with Python-style indentation** — `repeat`/`for`/`if`/
   `fn` open blocks with `:` and an indented body.  AI models that write
   Python write valid MFScript on the first try.
3. **Everything is a keyword argument** — verbs never rely on argument
   order; `at=`, `color=`, `r=`, `h=` read like a spec sheet.
4. **Fail fast, fail loud** — syntax errors carry the line number;
   runtime errors name the offending verb, object or parameter.
5. **Bounded** — loops are capped at 500 iterations, scenes at 900
   objects, functions at 24 recursion levels, so a runaway script ends
   quickly with a clear error instead of exhausting memory.

## The 30-second tour

```mf
scene "Hillside Castle"

terrain as "Hills" size=16 subdiv=32 amplitude=0.9 seed=11 water=0.25

fn tower(name, x):
    cylinder as "{name}_base" r=0.55 h=1.6 at=(x, 0.85, 0)
    cone as "{name}_roof" r=0.7 h=1.0 at=(x, 1.9, 0) color="#7a4a3a"

call tower("T1", 2.6)
call tower("T2", -2.6)

repeat 6 as i:
    cylinder as "post_{i}" r=0.05 h=1.0 at=(-3.2 + i * 1.28, 0.5, 2.6)

merge as "Palisade" from=["post_0", "post_1", "post_2"]

scatter on "Hills" as "Forest" kind=pine count=26 seed=7

light kind=sun from=(5, 8, -4) color="#fff2dd"
camera at=(10, 6.5, 12) look=(0, 0.8, 0) fov=48
render "castle.png" width=1280 height=720
export "castle.glb"
```

## Statements

| Statement | Meaning |
|---|---|
| `scene "Name"` | Start a fresh scene (discards any earlier one). |
| `let NAME = expr` | Bind a variable (`set` is an alias). |
| `VERB as "Name" ...` | Create / act, naming the result. |
| `VERB on "Name" ...` | Act on an existing object. |
| `repeat N as i:` ... | Loop `N` times with counter `i` (0-based). |
| `for i in range(a, b, s):` ... | Python-style range loop. |
| `if expr:` / `else:` | Conditional block. |
| `fn NAME(p1, p2):` ... | Define a function (call with `call NAME(args)`). |
| `call NAME(args, key=value)` | Call a defined function. |
| `return expr` | Return from the current function. |
| `print expr` | Append to the run manifest's `log`. |
| `# ...` | Comment (rest of the line). |

## Verbs

### Create objects (`as "Name"` names the object; `at=`, `rot=`, `scale=`, `color=` work on every creator)

| Verb | Key parameters |
|---|---|
| `box` | `size=` scalar or `(sx, sy, sz)` |
| `sphere` | `r=`, `seg=`, `rings=` |
| `icosphere` | `r=`, `subdiv=` |
| `cylinder` | `r=`, `h=`, `seg=`, `rings=` (axial rows for deformers) |
| `cone` | `r=`, `h=`, `seg=`, `rings=` (axial rows for deformers) |
| `torus` | `R=`, `r=`, `seg1=`, `seg2=` |
| `plane` | `size=` |
| `grid` | `size=`, `subdiv=` |
| `circle` | `r=`, `seg=` |
| `lathe` | `profile=[(u, v), ...]` (radius, height), `seg=` |
| `sweep` | `profile=[(u, v), ...]`, `path=[(x, y, z), ...]`, `seg=` |
| `terrain` | `size=`, `subdiv=`, `amplitude=`, `seed=`, `octaves=`, `ridged=`, `water=`, `water_color=`, `color=` |
| `scatter` | `kind=`, `count=`, `seed=`, `on "Object"` or `layout=ring/grid/random`, `radius=`, `cols=`, `rows=`, `spacing=`, `extent=`, `min_dist=`, `scale_min=`, `scale_max=`, `rotate=`, `merge=`, `color=` |
| `merge` | `from=["A", "B", ...]` — welds the objects into one and removes the sources |

Scatter kinds: `rock`, `tree`, `pine`, `bush`, `pillar`, `gem`.
With `on "Terrain"` the props are placed exactly on that object's
upward-facing surface; without it they land on the ground plane inside
`extent=` (or on a ring / grid).

### Edit objects (`on "Name"` targets; omit it to act on the last created object)

| Verb | Key parameters |
|---|---|
| `move` | `to=(x, y, z)` (absolute) or `by=(dx, dy, dz)` (relative) |
| `rotate` | `deg=`, `axis=x/y/z` |
| `resize` | `scale=(sx, sy, sz)` or `uniform=s` |
| `paint` | `color=`, optional `metalness=`, `roughness=`, `material=` |
| `material` | `as "Name"`, `color=`, `metalness=`, `roughness=`, `emission=` — registers a reusable PBR material |
| `subdiv` | `level=` |
| `smooth` | `factor=`, `iterations=` |
| `solidify` | `thickness=` |
| `mirror` | `axis=` |
| `array` | `count=`, `offset=(dx, dy, dz)` |
| `displace` | `strength=`, `scale=` (deterministic noise) |
| `extrude` | `faces=[i, ...]`, `offset=` |
| `inset` | `faces=[i, ...]`, `thickness=` |
| `bevel` | `faces=[i, ...]`, `width=`, `depth=` |

### Deform objects — the organic-shape vocabulary

These verbs bend, twist and inflate meshes so plain primitives become
the stretched, organic shapes of stylized image-to-3D output (creatures,
tentacles, hooks, muscles, blobs).  They never change vertex or face
count, so they stack in any order.  `axis=` picks the direction the
deformation travels along (default `y`); low-poly primitives need
`subdiv` or `rings=` first so the deformer has geometry to move.

| Verb | Key parameters |
|---|---|
| `bend` | `angle=` (degrees over the region; 360 closes a cylinder into a ring), `toward=` (x/y/z, perpendicular to `axis`), `origin=`, `length=` |
| `twist` | `angle=` (total degrees along the region), `origin=`, `length=` |
| `taper` | `start=`, `end=` (cross-section multipliers), `power=` (falloff shape), `origin=`, `length=` |
| `stretch` | `factor=` (elongation; thickness compensates automatically so limbs stay rubbery), `keep_volume=` (default `True`) |
| `bulge` | `factor=`, `at=` (0..1 along the region), `radius=` (half-width) — muscles, bellies, cheeks |
| `wave` | `amp=`, `freq=`, `phase=` (radians), `toward=` — flags, hair, tentacle ripple |
| `spherify` | `factor=` (0..1; 1 turns a cube into a ball, ~0.5 gives the soft inflated look) |
| `shear` | `factor=` (lean per unit length along `axis=`) — cartoon poses, wind-blown trunks |

Deformer recipes:

```
# curled tail: resolution first, then bend + taper
cylinder as "Tail" r=0.16 h=2.4 seg=16 rings=14
bend on "Tail" axis="y" angle=210 toward="z"
taper on "Tail" start=1.0 end=0.2

# cute character body: soft blob from an icosphere
icosphere as "Body" r=1.0 subdiv=2
stretch on "Body" axis="y" factor=1.3
bulge on "Body" axis="y" factor=1.2 at=0.4 radius=0.35
spherify on "Body" factor=0.3

# wavy flag/leaf from a thin box
box as "Flag" size=(0.05, 1.6, 0.9)
subdiv on "Flag" level=3
wave on "Flag" axis="y" amp=0.2 freq=2 toward="z"
```

The same deformers are available from Python: `obj.bend(...)`,
`obj.twist(...)`, `obj.taper(...)`, `obj.stretch(...)`, `obj.bulge(...)`,
`obj.wave(...)`, `obj.spherify(...)`, `obj.shear(...)` and the generic
`obj.deform('bend', angle=120)` — all live in
`modelforge.core.deform`.

### Scene furniture and output

| Verb | Key parameters |
|---|---|
| `light` | `kind=sun/point/directional`, `from=(x, y, z)` (sun direction), `at=` (point position), `color=`, `intensity=` |
| `camera` | `at=`, `look=`, `fov=` |
| `render` | `"path.png"` or `path=`, `width=`, `height=`, `mode=shaded/wireframe` |
| `export` | `"path.glb/.obj/.stl/.json"` or `path=` |

Relative render/export paths resolve against the run's `out_dir`
(`--out` on the CLI, or `run_file(..., out_dir=...)`); parent
directories are created automatically.

## Expressions

* Numbers (`2`, `1.5`), strings (`"wall"`), booleans (`True`, `False`),
  `None`, tuples `(x, y, z)`, lists `[a, b]`.
* Arithmetic `+ - * /`, unary `-`, comparisons `== != < <= > >=`,
  `and`, `or`, `not`.
* Variables by name (`let wall_h = 2.4` then `size=wall_h`), plus
  `pi`.
* Function calls: `count()`, `verts("Name")`, `faces("Name")`,
  `exists("Name")`, `bbox("Name")`, `rand()`, and the math helpers
  `abs min max floor ceil round sqrt sin cos tan atan pow int float`.
* **String interpolation**: any string evaluates `{...}` slots against
  the current scope — `"post_{i}"`, `"{name}_roof"`, `"x_{1 + 1}"`.

A small set of bare words may appear unquoted after `key=`:
`sun point directional shaded wireframe flat random ring grid rock tree
pine bush pillar gem x y z`.  A variable with the same name always wins.

## The run manifest

`run_script` / `run_file` return a JSON-safe dict — this is what a
chatbot AI quotes back to its user:

```json
{
  "language": "MFScript",
  "scene": "Hillside Castle",
  "objects": ["Hills", "Hills_Water", "T1_base", "..."],
  "object_count": 15,
  "verts": 3633,
  "faces": 5658,
  "renders": ["out/castle.png"],
  "exports": ["out/castle.glb"],
  "log": ["...prints..."],
  "warnings": ["...advisory validation notes..."]
}
```

`warnings` are advisory (bounding-box overlaps are normal in assembled
scenes, non-manifold grids are fine for rendering).  An empty list
means a watertight, non-overlapping scene.

## Error handling

* `MFScriptSyntaxError` — lexing/parsing (includes the line number).
* `MFScriptRuntimeError` — unknown verb/object/variable, bad parameter,
  caps exceeded, division by zero, unknown material, bad export format.
* Both subclass `MFScriptError`, so callers can catch one type.

## Prompting an AI to write MFScript

Give the model `docs/MFSCRIPT.md` (this file) plus one example script;
the whole language fits in roughly one page of tokens.  The ModelForge
system prompt pattern is:

> Write a ModelForge MFScript (.mf) program.  One statement per line,
> keyword arguments, `as "Name"` to name objects, `on "Name"` to edit
> them, `let` for variables, `repeat`/`fn` for repetition, `{i}` inside
> strings for counters.  Finish with `render` and `export`.  Keep loops
> under 500 iterations and the object count under 900.

## See also

* `examples/castle.mf`, `examples/vase.mf`, `examples/creature.mf` —
  fully worked scripts (creature.mf exercises every deformer verb).
* `tests/test_script.py`, `tests/test_terrain_scatter.py` — executable
  specification of every verb.
* `modelforge.terrain` / `modelforge.scatter` — the Python APIs behind
  the `terrain` and `scatter` verbs.
