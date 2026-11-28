"""Tests for the v0.2 capability modules: faces, detail_kit, video, fbx,
roblox, unity, unreal, drawing2d."""

import os
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import modelforge as mf


# ----------------------------------------------------------------- faces ----

def test_build_character_parts_and_manifold():
    scene = mf.Scene("T")
    hero = mf.faces.build_character(scene, name="H", hair_style="cap",
                                    expression="smile", detail=1)
    for key in ("head", "eyeL", "eyeR", "irisL", "pupilR", "browL", "nose",
                "lip_upper", "lip_lower", "earL", "hair", "neck", "shoulders"):
        assert key in hero and hero[key] is not None, key
    assert len(scene.objects) >= 15
    assert all(o.mesh.is_manifold() for o in scene.objects.values())


def test_set_expression_rebuilds():
    scene = mf.Scene("T")
    hero = mf.faces.build_character(scene, name="H", hair_style="bald",
                                    expression="neutral", detail=1)
    n_before = len(scene.objects)
    hero2 = mf.faces.set_expression(scene, hero, "angry")
    assert hero2["_params"]["expression"] == "angry"
    assert len(scene.objects) == n_before  # replaced, not stacked


def test_sculpt_brushes():
    m = mf.primitives.uv_sphere(24, 16, 1.0)
    n_before = len(m.verts)
    count = mf.faces.sculpt(m, brush="inflate", center=(0.9, 0, 0),
                            radius=0.4, strength=0.05)
    assert count > 0 and len(m.verts) == n_before
    # sphere deformed => some verts moved
    pos = m.positions
    assert float(np.abs(pos[:, 0]).max()) > 1.0


# ------------------------------------------------------------- detail_kit ----

def test_detail_kit_pipeline():
    scene = mf.Scene("D")
    hull = scene.add_cube("Hull", size=(2, 1.2, 0.8))
    assert mf.detail_kit.panel_lines(hull, axis="x", count=3) == 3
    assert mf.detail_kit.bolts(hull, face="top", grid=(3, 2)) == 6
    assert mf.detail_kit.vents(hull, face="front", count=5) == 5
    assert mf.detail_kit.greeble(hull, face="top", density=0.5, seed=3) > 0
    assert mf.detail_kit.bolt_circle(hull, face="front", count=8, radius=0.25) == 8
    assert hull.mesh.is_manifold()
    stats = mf.detail_kit.superdetail(hull, subdiv=1, noise=0.0)
    assert stats["faces"] > 100
    mf.detail_kit.wear(hull, amount=0.3, seed=1)
    assert hull.mesh.is_manifold()
    assert len(hull.materials) == 2  # base + auto detail slot


# ------------------------------------------------------------------ video ----

def test_video_animator_render_and_remotion(tmp_path):
    scene = mf.Scene("V")
    gear = scene.add_cylinder("Gear", vertices=18, radius=1.0, depth=0.3)
    anim = mf.video.Animator(scene, frames=6, fps=6)
    anim.spin("Gear", axis="z", turns=1.0).orbit_camera(az=(0, 90))
    res = anim.render(str(tmp_path / "gear.mp4"), size=(320, 180))
    man = mf.video.read_manifest(res["frames"])
    assert man["frames"] == 6 and man["fps"] == 6
    ext = os.path.splitext(list(res.values())[0])[1]
    assert ext in (".mp4", ".gif")
    proj = tmp_path / "remotion"
    mf.video.export_remotion(res["frames"], str(proj), title="T", subtitle="S")
    for f in ("package.json", "tsconfig.json", "remotion.config.ts",
              "src/index.ts", "src/Root.tsx", "src/MFComposition.tsx",
              "README.md"):
        assert (proj / f).exists(), f
    assert "remotion" in (proj / "package.json").read_text()


def test_flythrough_and_gif(tmp_path):
    scene = mf.Scene("F")
    scene.add_cube("B", size=(1, 1, 1)).move(0, 0, 0.5)
    res = mf.video.flythrough(scene, str(tmp_path / "fly.mp4"),
                              eye_keyframes=[(0, (5, -5, 3)), (1, (5, 5, 2))],
                              frames=4, fps=4)
    gif = mf.video.frames_to_gif(res["frames"], str(tmp_path / "fly.gif"),
                                 fps=4, width=120)
    assert os.path.getsize(gif) > 1000


# -------------------------------------------------------------------- fbx ----

def test_fbx_structure():
    scene = mf.Scene("F")
    box = scene.add_cube("Crate", size=(1, 1, 1))
    box.materials[0].base_color = (0.8, 0.5, 0.2)
    with tempfile.TemporaryDirectory() as td:
        out = mf.fbx.export_fbx(scene, os.path.join(td, "m.fbx"))
        txt = open(out, encoding="utf-8").read()
    assert txt.count("{") == txt.count("}")
    for key in ("FBXVersion: 6100", "UpAxis", "Model::Crate",
                "PolygonVertexIndex", "LayerElementNormal", "LayerElementUV",
                'C: "OO"'):
        assert key in txt
    import re

    m = re.search(r"PolygonVertexIndex: \*(\d+) \{\s*a: ([^}]+)\}", txt)
    idxs = [int(x) for x in m.group(2).split(",")]
    assert len([i for i in idxs if i < 0]) == 6  # cube = 6 quads


# ------------------------------------------------------------------ roblox ----

def test_rbxlx_models_and_ui():
    scene = mf.Scene("R")
    crate = scene.add_cube("Crate", size=(2, 2, 2))
    crate.move(0, 0, 1)
    crate.materials[0].base_color = (0.75, 0.45, 0.2)
    with tempfile.TemporaryDirectory() as td:
        out = mf.roblox.export_rbxlx(scene, os.path.join(td, "g.rbxlx"),
                                     resolution=12, ui_style="neon")
        root = ET.parse(out).getroot()
    assert root.tag == "roblox" and root.get("version") == "4"
    classes = [it.get("class") for it in root.findall(".//Item")]
    for cls in ("Part", "SpawnLocation", "ScreenGui", "Frame", "UICorner",
                "TextButton", "UIStroke", "LocalScript", "Lighting"):
        assert cls in classes, cls
    names = [e.text for e in root.findall(".//Item/Properties/string[@name='Name']")]
    for want in ("TopBar", "HealthBack", "Hotbar", "MenuPanel", "Toast"):
        assert want in names, want
    ls = root.find(".//Item[@class='LocalScript']/Properties/ProtectedString")
    assert "UIGradient" in ls.text and "TweenService" in ls.text
    # anchored part with size + CFrame + color
    part = [it for it in root.findall(".//Item[@class='Part']")][0]
    ptxt = ET.tostring(part, encoding="unicode")
    assert 'name="size"' in ptxt and "CoordinateFrame" in ptxt and "Color3uint8" in ptxt


# ----------------------------------------------------------- unity/unreal ----

def test_unity_package_layout():
    scene = mf.Scene("U")
    scene.add_cube("Crate", size=(1, 1, 1)).move(0, 0, 0.5)
    with tempfile.TemporaryDirectory() as td:
        pkg = mf.unity.export_unity_package(scene, os.path.join(td, "a.unitypackage"))
        paths = {}
        with tarfile.open(pkg) as tar:
            for n in tar.getnames():
                if n.endswith("/pathname"):
                    paths[n.split("/")[0]] = tar.extractfile(n).read().decode()
        targets = list(paths.values())
        assert "Assets/ModelForge/MF_Model.fbx" in targets
        assert "Assets/ModelForge/MFModernUI.cs" in targets
        assert "Assets/ModelForge/Editor/MFSceneSetup.cs" in targets
        guids = set(paths.keys())
        assert len(guids) == len(paths)  # unique guid folders


def test_unreal_export_files():
    scene = mf.Scene("U")
    crate = scene.add_cube("Crate", size=(1, 1, 1))
    crate.materials[0].base_color = (0.8, 0.5, 0.2)
    with tempfile.TemporaryDirectory() as td:
        out = mf.unreal.export_unreal(scene, os.path.join(td, "ue"), name="Crate")
        files = sorted(os.listdir(out))
        for f in ("Crate.fbx", "MFImport.py", "MFModernUI.h", "MFModernUI.cpp",
                  "README.md"):
            assert f in files, f
        import py_compile

        py_compile.compile(os.path.join(out, "MFImport.py"), doraise=True)
        cpp = open(os.path.join(out, "MFModernUI.cpp"), encoding="utf-8").read()
        assert cpp.count("{") == cpp.count("}")
        assert "(0.8, 0.5, 0.2)" in open(os.path.join(out, "MFImport.py")).read()


# -------------------------------------------------------------- drawing2d ----

def test_canvas_svg_png_text_sprites():
    from PIL import Image

    c = mf.drawing2d.Canvas(256, 256, bg="#101018")
    c.circle(128, 128, 90, fill=("linear", "#ff5252", "#7c4dff", 45))
    c.rect(64, 64, 128, 128, fill="#161620", radius=12, opacity=0.9)
    c.text(128, 118, "HELLO 123", size=20, fill="#ffffff", align="center")
    c.star(50, 210, 26, fill="#ffcc00")
    with tempfile.TemporaryDirectory() as td:
        svg = c.to_svg(os.path.join(td, "a.svg"))
        png = c.to_png(os.path.join(td, "a.png"), scale=1)
        s = open(svg, encoding="utf-8").read()
        assert "<svg" in s and "linearGradient" in s and "polygon" in s
        arr = np.asarray(Image.open(png).convert("RGB"))
        # gradient visible: bottom of the circle is purple-ish
        assert int(arr[200, 128].astype(int).max()) > 120
        frames = [mf.drawing2d.Canvas(32, 32, bg="#202030") for _ in range(4)]
        for i, f in enumerate(frames):
            f.circle(16, 16, 6 + i, fill="#ff5252")
        meta = mf.drawing2d.sprite_sheet(frames, os.path.join(td, "sheet.png"),
                                         fps=8)
        assert meta["count"] == 4 and os.path.exists(os.path.join(td, "sheet.json"))


def test_canvas_extrude():
    c = mf.drawing2d.Canvas(256, 256, bg="#ffffff")
    c.rect(64, 64, 128, 128, fill="#222222")
    m = c.extrude(depth=0.25)
    assert len(m.verts) > 0 and len(m.faces) > 0
    assert m.is_manifold()
