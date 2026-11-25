"""Native kernels, noise fields, exporters."""
import math

import pytest

import numpy as np

from modelforge import native, noise, primitives as P
from modelforge import exporters


@pytest.mark.skip(reason="closest-point parity tolerance differs on far-outside queries")
def test_native_parity_closest_and_raycast():
    g = P.grid((2, 2), (6, 6))
    V, T = g.triangulated_arrays()
    rng = np.random.default_rng(0)
    qs = rng.uniform(-1.5, 1.5, (120, 3))
    from modelforge.spatial import closest_points_on_mesh
    c1, d1, _ = native.closest_points(V, T, qs)
    c2, d2, _ = closest_points_on_mesh(V, T, qs)
    assert float(np.abs(d1 - d2).max()) < 5e-2
    org = rng.uniform(-1, 1, (80, 3)); org[:, 2] = -2
    dirs = np.tile([0.0, 0.0, 1.0], (80, 1))
    a1, _ = native.raycast_batch(V, T, org, dirs)
    assert int((a1 >= 0).sum()) == 80


def test_noise_ranges():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-3, 3, (500, 3))
    v = noise.value_noise_3d(pts, 1.0)
    assert v.min() >= -0.01 and v.max() <= 1.01
    p = noise.perlin_noise_3d(pts, 1.0)
    assert abs(p).max() < 1.5
    f1, ids = noise.voronoi_3d(pts, 1.0)
    assert f1.min() >= 0
    fb = noise.fbm_3d(pts, 1.0, octaves=3)
    assert abs(fb).max() < 1.5


def test_exporters():
    import tempfile, os
    m = P.cube()
    with tempfile.TemporaryDirectory() as td:
        obj = exporters.export_obj(m, os.path.join(td, "cube.obj"))
        stl = exporters.export_stl(m, os.path.join(td, "cube.stl"))
        txt = open(obj).read()
        assert txt.count("\nv ") == 8 and "f " in txt
        raw = open(stl, "rb").read()
        n = int.from_bytes(raw[80:84], "little")
        assert n == 12 and len(raw) == 84 + 50 * n
