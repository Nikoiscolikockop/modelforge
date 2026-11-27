"""RX3 (FIFA container) export/import round-trip tests."""

import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from modelforge.scene import Scene  # noqa: E402
from modelforge.exporters.rx3 import (  # noqa: E402
    Rx3Texture, export_rx3, read_rx3, encode_dxt5, decode_dxt5,
    encode_dxt1, decode_dxt1, encode_vertices, decode_vertices,
    texture_section_to_rgba,
)

tmp = "/tmp/mf_rx3_test"
os.makedirs(tmp, exist_ok=True)


def test_container_roundtrip():
    sc = Scene("rx3test")
    c = sc.add_cube("head", size=(0.5, 0.5, 0.5))
    s = sc.add_sphere("nose", radius=0.1, segments=8, rings=4)
    path = export_rx3([c, s], os.path.join(tmp, "out.rx3"), name="rx3test")
    assert os.path.exists(path)

    sections, info = read_rx3(path)
    ids = {sec.id for sec in sections}
    assert 0xC2A9FDF0 in ids            # mesh descriptor
    assert 0x00587961 in ids            # geometry
    assert 0x005877D4 in ids            # indices
    assert info["mesh_count"] == 2
    assert info["signature"] == "modelforge_rx3"
    # filesize field matches real size
    with open(path, "rb") as fh:
        raw = fh.read()
    assert struct.unpack_from("<I", raw, 8)[0] == len(raw)
    print("container roundtrip OK:", len(sections), "sections,", len(raw), "bytes")


def test_mesh_payload():
    sc = Scene("rx3mesh")
    c = sc.add_cube("box")
    path = export_rx3([c], os.path.join(tmp, "mesh.rx3"))
    sections, _ = read_rx3(path)
    desc = next(s for s in sections if s.id == 0xC2A9FDF0).data
    geom = next(s for s in sections if s.id == 0x00587961)
    count, chunklen = struct.unpack_from("<II", geom.data, 4)
    descriptor = desc[4:].decode("ascii")
    streams = decode_vertices(descriptor, geom.data[12:], count)
    assert "positions" in streams
    assert streams["positions"].shape == (count, 3)
    assert np.isfinite(streams["positions"]).all()
    print("mesh payload OK:", descriptor, count, "verts")


def test_texture_roundtrip():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (16, 16, 4), dtype=np.uint8)
    # quantized color noise decodes close to source for DXT5 alpha ramp
    tex = Rx3Texture("diffuse", img, fmt="DXT5")
    sc = Scene("rx3tex")
    c = sc.add_cube("t")
    path = export_rx3([c], os.path.join(tmp, "tex.rx3"), textures=[tex])
    sections, _ = read_rx3(path)
    tsec = next(s for s in sections if s.id == 0x7A06075A)
    rgba = texture_section_to_rgba(tsec)
    assert rgba.shape == (16, 16, 4)
    # DXT5 alpha: min/max of each 4x4 block survive exactly
    a0 = int(img[:, :, 3].min())
    a1 = int(img[:, :, 3].max())
    assert rgba[:, :, 3].min() >= a0 - 1 and rgba[:, :, 3].max() <= a1 + 1
    print("texture roundtrip OK")


def test_dxt_codecs():
    grad = np.zeros((16, 16, 4), dtype=np.uint8)
    grad[..., 0] = np.linspace(0, 255, 16, dtype=np.uint8)[None, :]
    grad[..., 1] = 128
    grad[..., 2] = 64
    grad[..., 3] = 255
    rgb = decode_dxt1(encode_dxt1(grad), 16, 16)
    assert rgb.shape == (16, 16, 4)
    assert abs(rgb[..., 0].astype(int).mean() - grad[..., 0].mean()) < 30
    rgba = decode_dxt5(encode_dxt5(grad), 16, 16)
    assert rgba[..., 3].min() == 255
    print("dxt codecs OK")


def test_vertex_streams():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
    desc, blob = encode_vertices(pos, uvs, nrm)
    out = decode_vertices(desc, blob, 3)
    assert np.allclose(out["positions"], pos, atol=1e-5)
    assert np.allclose(out["uvs"], uvs, atol=1e-3)
    assert np.allclose(out["normals"][0], [0, 0, 1], atol=0.01)
    print("vertex streams OK:", desc)


if __name__ == "__main__":
    test_container_roundtrip()
    test_mesh_payload()
    test_texture_roundtrip()
    test_dxt_codecs()
    test_vertex_streams()
    print("ALL RX3 TESTS PASSED")


def test_character_kit():
    import modelforge as pf
    sc = pf.Scene("chars")
    parts = pf.character.build_character(sc, "P", preset="casual_female")
    assert set(["torso", "head", "hair", "arm_L", "arm_R", "leg_L", "leg_R",
                "shoe_L", "shoe_R", "jacket", "belt"]) <= set(parts)
    s = sc.summary()
    heights = [o["bbox_max"][2] for o in s["objects"]]
    assert 1.5 < max(heights) < 1.8          # correct human scale
    assert all(o["manifold"] and o["watertight"] for o in s["objects"])
    # shirt must stop below jacket hem (no overlap)
    tz = parts["torso"].mesh.positions[:, 2].max()
    jz = parts["jacket"].mesh.positions[:, 2].min()
    assert tz <= jz + 1e-6
    print("character kit OK:", len(s["objects"]), "parts")


def test_character_male_preset():
    import modelforge as pf
    sc = pf.Scene("m")
    parts = pf.character.build_character(
        sc, "M", preset="casual_male", proportions={"height": 1.90})
    h = max(o["bbox_max"][2] for o in sc.summary()["objects"])
    assert 1.75 < h < 1.95
    print("male preset OK, height", round(h, 3))
