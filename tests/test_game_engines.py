"""Tests for game-engine exporters (rbxlx / Unity / Unreal) and the 2D module."""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import modelforge as pf  # noqa: E402
from modelforge.exporters import export_rbxlx, export_unity, export_unreal  # noqa: E402
from modelforge.twod import (export_svg, export_svg_views, rect2d, circle2d,  # noqa: E402
                             star2d, gear_profile2d, poly2d_to_svg)

tmp = "/tmp/mf_engine_test"
os.makedirs(tmp, exist_ok=True)


def _scene():
    sc = pf.Scene("engines")
    a = sc.add_cube("Crate", size=(0.5, 0.5, 0.5))
    a.move(dz=0.25)
    b = sc.add_sphere("Ball", radius=0.3, segments=16, rings=8)
    b.move(dx=1.5, dz=0.3)
    b.materials[0].base_color = (0.9, 0.2, 0.2)
    return sc, [a, b]


def test_rbxlx():
    sc, objs = _scene()
    path = export_rbxlx(objs, os.path.join(tmp, "place.rbxlx"),
                        model_name="Props")
    tree = ET.parse(path)                      # must be valid XML
    root = tree.getroot()
    assert root.tag == "roblox" and root.get("version") == "4"
    parts = [i for i in root.iter("Item") if i.get("class") == "Part"]
    names = [p.find(".//string[@name='Name']").text for p in parts]
    assert names[0] == "Baseplate" and "Crate" in names and "Ball" in names
    sizes = [p.find(".//Vector3[@name='size']") for p in parts]
    crate = sizes[1]
    assert abs(float(crate.find("X").text) - 0.5) < 1e-3
    print("rbxlx OK:", names)


def test_unity():
    sc, objs = _scene()
    folder = export_unity(objs, tmp, project_name="Demo")
    files = os.listdir(folder)
    assert "Crate.obj" in files and "Ball.obj" in files
    assert any(f.endswith(".mat") for f in files) and "IMPORT.md" in files
    obj_txt = open(os.path.join(folder, "Ball.obj")).read()
    n_v = sum(1 for line in obj_txt.splitlines() if line.startswith("v "))
    n_f = sum(1 for line in obj_txt.splitlines() if line.startswith("f "))
    assert n_v == n_f * 3 and n_f > 100  # every tri emitted, verts referenced
    print("unity OK:", files)


def test_unreal():
    sc, objs = _scene()
    folder = export_unreal(objs, tmp, project_name="Demo")
    files = os.listdir(folder)
    assert "Crate.obj" in files and "Import" in files and "IMPORT.md" in files
    assert os.path.exists(os.path.join(folder, "Import", "Crate.ini"))
    print("unreal OK:", files)


def test_svg():
    sc, objs = _scene()
    for view in ("front", "side", "top"):
        p = export_svg(objs, os.path.join(tmp, f"{view}.svg"), view=view)
        txt = open(p).read()
        assert "<polygon" in txt and "rgb(" in txt
    sheet = export_svg_views(objs, os.path.join(tmp, "sheet.svg"))
    txt = open(sheet).read()
    assert txt.count("<svg") == 1 and "<g transform" in txt
    print("svg OK")


def test_shape2d():
    r = rect2d(1, 2)
    assert r.shape == (4, 2)
    c = circle2d(1.0, 24)
    assert abs(np.abs(c).max() - 1.0) < 1e-9
    s = star2d(5, 1.0, 0.45)
    assert s.shape == (10, 2)
    g = gear_profile2d(teeth=12, module=0.08)
    assert g.shape == (12 * 7, 2)
    # flat shapes extrude into real solids via the existing scene API
    p = poly2d_to_svg([g], os.path.join(tmp, "gear.svg"))
    assert os.path.getsize(p) > 100
    gear = sc_gear = None
    sc = pf.Scene("g")
    gear = sc.add_extruded_polygon("Gear", g, depth=0.1)
    s = sc.summary()["objects"][0]
    assert s["manifold"] and s["watertight"]
    print("shape2d OK: gear", s["verts"], "verts")


if __name__ == "__main__":
    test_rbxlx()
    test_unity()
    test_unreal()
    test_svg()
    test_shape2d()
    print("ALL GAME-ENGINE + 2D TESTS PASSED")
