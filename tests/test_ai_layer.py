"""Tests for the AI-facing layer: scene/SDK, glTF export, helpers, tools."""
import json
import math
import os
import struct

import numpy as np
import pytest

import modelforge as mf
from modelforge import primitives as P
from modelforge.mathutils import translation_matrix


def test_scene_build_snap_export(tmp_path):
    scene = mf.Scene("SmokeTest")
    base = scene.add_lathe("Base", [(0, 0), (0.6, 0), (0.6, 0.12), (0.45, 0.15), (0, 0.18)],
                           segments=24)
    stem = scene.add_cylinder("Stem", radius=0.12, depth=0.5)
    base.sit_on(0.0)
    stem.snap_to(base, face="top", gap=0.0)
    top = stem.mesh.select_faces(by="top")
    assert len(top.face_objects()) > 0
    inner = top.inset(0.03)
    assert len(inner.face_objects()) > 0
    png = scene.snapshot(str(tmp_path / "sheet.png"), size=256)
    assert os.path.getsize(png) > 5000
    glb = scene.export(str(tmp_path / "s.glb"))
    assert os.path.getsize(glb) > 5000
    stl = scene.export(str(tmp_path / "s.stl"))
    assert os.path.getsize(stl) > 5000
    sd = scene.export(str(tmp_path / "s.scene"))
    back = mf.Scene.from_dict(json.load(open(sd)))
    assert "Base" in back.objects


def test_scene_intersections():
    scene = mf.Scene("X")
    a = scene.add("A", P.cube(size=(1, 1, 1)))
    b = scene.add("B", P.cube(size=(0.4, 0.4, 0.4)))
    b.move(0.2, 0.2, 0.2)
    assert scene.check_intersections(a, b) is True
    c = scene.add("C", P.cube(size=(0.4, 0.4, 0.4)))
    c.move(3.0, 0, 0)
    assert scene.check_intersections(a, c) is False


def test_gltf_export_valid(tmp_path):
    import trimesh
    from modelforge.materials import Material
    from modelforge.armature import Armature, auto_weights
    from modelforge.unwrap import smart_uv_project
    from modelforge.materials import TexNoise

    cube = P.cube()
    mats = [Material("steel", base_color=(0.6, 0.62, 0.65), metallic=0.9, roughness=0.3)]
    objs = [{"name": "Cube", "mesh": cube, "matrix": translation_matrix((0, 0, 0.5)),
             "materials": mats, "parent": -1}]
    p = mf.exporters.export_glb(objs, str(tmp_path / "cube.glb"))
    tm = trimesh.load(p)
    assert sum(len(g.faces) for g in tm.geometry.values()) == 12
    assert abs(tm.bounds[1][1] - 1.0) < 1e-6  # Z-up -> Y-up

    sk = P.cube(size=(0.2, 0.2, 1.5))
    sk.transform(translation_matrix((0, 0, 0.75)))
    arm = Armature()
    b0 = arm.new_bone("root", (0, 0, 0), (0, 0, 0.75))
    b1 = arm.new_bone("top", (0, 0, 0.75), (0, 0, 1.5), parent=b0)
    widx, wts = auto_weights(sk, arm)
    smart_uv_project(sk)
    matp = Material("noise", base_color=TexNoise(6, 4, (0.5, 0.2, 0.1), (0.9, 0.6, 0.3)))
    objs2 = [{"name": "Skinned", "mesh": sk, "matrix": None, "materials": [matp],
              "skin": (arm, (widx, wts)), "parent": -1}]
    p2 = mf.exporters.export_glb(objs2, str(tmp_path / "skin.glb"))
    raw = open(p2, "rb").read()
    ln = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20:20 + ln])
    assert len(gltf.get("skins", [])) == 1
    assert len(gltf.get("images", [])) == 1
    assert "inverseBindMatrices" in gltf["skins"][0]


def test_helpers_watertight():
    from modelforge.helpers import mechanical as M, architectural as A, organic as O
    g = M.gear(teeth=18, module_mm=2.0, thickness=0.12, bore=0.05)
    assert g.is_watertight() and g.is_orientation_consistent() and g.volume() > 0
    for part in (M.hex_nut(), M.hinge(), M.spring(), M.knob(), M.bearing()):
        assert part.is_watertight(), part.name
    for part in (A.fluted_column(), A.wall_with_opening(), A.stair(), A.balustrade(),
                 A.pediment(), A.crown_molding(), A.column_capital()):
        assert part.is_watertight(), part.name
    for part in (O.rock(seed=1), O.tree(seed=2), O.tentacle(), O.coral(), O.leaf(),
                 O.pebble_pile()):
        assert part.is_watertight(), part.name


def test_sandbox_runs_script():
    from modelforge.tools.sandbox import run_build_script
    code = """
import modelforge as mf
scene = mf.Scene("Sandbox")
m = mf.helpers.organic.rock(0.2, seed=1)
scene.add("Rock", m)
scene.export("/tmp/sandbox_test.glb")
print("built", len(m.faces))
"""
    res = run_build_script(code, timeout=60)
    assert res["ok"], res["error"]
    assert "Rock" in res["objects"]
    assert os.path.getsize("/tmp/sandbox_test.glb") > 1000


def test_sandbox_blocks_imports():
    from modelforge.tools.sandbox import run_build_script
    res = run_build_script("import os\nos.system('echo hi')", timeout=10)
    assert not res["ok"] and "not allowed" in (res["error"] or "")


def test_agent_chat_mock_pipeline(tmp_path):
    from modelforge.tools.agent_chat import generate
    report = generate("make a battle-worn medieval helmet with brass trim",
                      out_dir=str(tmp_path), backend="mock", loops=0, timeout=60)
    assert report["attempts"] and report["attempts"][0]["ok"]
    assert any("glb" in e for e in report["exports"])
    assert os.path.exists(report["snapshot"])


def test_mcp_server_roundtrip():
    import subprocess

    proc = subprocess.Popen([__import__("sys").executable, "-m",
                             "modelforge.tools.mcp_server"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(msg):
        data = json.dumps(msg).encode()
        proc.stdin.write(f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        proc.stdin.flush()

    def recv():
        length = None
        while True:
            line = proc.stdout.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                if length is not None:
                    break
                continue
            k, _, v = line.decode().partition(":")
            if k.lower() == "content-length":
                length = int(v.strip())
        return json.loads(proc.stdout.read(length))

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        r = recv()
        assert r["result"]["protocolVersion"] == "2024-11-05"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        r = recv()
        names = [t["name"] for t in r["result"]["tools"]]
        assert "run_modelforge_script" in names and "render_snapshot" in names
        code = ("import modelforge as mf\n"
                "scene = mf.Scene('MCPSession')\n"
                "b = scene.add_lathe('Vase', [(0,0),(0.4,0.1),(0.5,0.5),(0.3,0.9),(0.35,1.1)], segments=24)\n")
        send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
              "params": {"name": "run_modelforge_script", "arguments": {"code": code}}})
        r = recv()
        assert r["result"]["content"][0]["type"] == "text"
        send({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
              "params": {"name": "get_scene_state", "arguments": {}}})
        r = recv()
        state = json.loads(r["result"]["content"][0]["text"])
        assert state["objects"] and state["objects"][0]["name"] == "Vase"
        send({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
              "params": {"name": "render_snapshot", "arguments": {"size": 192}}})
        r = recv()
        assert any(c["type"] == "image" for c in r["result"]["content"])
    finally:
        proc.terminate()
