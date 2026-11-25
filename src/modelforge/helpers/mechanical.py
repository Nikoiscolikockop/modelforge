"""Parametric mechanical parts: gears, threaded bolts, hinges, springs,
knobs and bearings - the reusable assembly kit AI agents compose scenes from.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..curves import circle_points
from ..halfedge import Mesh
from .. import surfaces as _surf
from .. import booleans as _bool
from .. import primitives as _prim

__all__ = ["gear", "threaded_bolt", "hex_nut", "hinge", "spring", "knob", "bearing",
           "thread_profile_mesh"]


def gear(teeth: int = 18, module_mm: float = 2.0, thickness: float = 0.12,
         bore: float = 0.06, hub: bool = True, lightening_holes: int = 0) -> Mesh:
    """Spur gear with trapezoid teeth, center bore, optional hub and
    lightening holes. Metric module (m) -> pitch radius = m * teeth / 2 (in
    cm-ish units; 1 unit = 1 dm here, so module is scaled by 0.1)."""
    m = module_mm * 0.1
    r_pitch = m * teeth / 2.0
    r_root = r_pitch - 1.1 * m
    r_tip = r_pitch + 1.0 * m
    pts: List[Tuple[float, float]] = []
    # per tooth: root -> rise -> tip -> fall -> root, strictly monotonic angles
    # (tooth occupies the first half of the pitch, root gap the second half)
    for i in range(teeth):
        base = 2 * math.pi * i / teeth
        half = math.pi / teeth
        marks = [(r_root, 0.00), (r_root, 0.15), (r_tip, 0.35),
                 (r_tip, 0.65), (r_root, 0.85), (r_root, 1.00)]
        for r, f in marks:
            a = base + half * f
            pts.append((r * math.cos(a), r * math.sin(a)))
    mesh = _surf.extrude_polygon(pts, thickness, name="Gear")
    # bore
    bore_mesh = _prim.cylinder(24, bore, thickness * 4)
    bore_mesh.translated((0, 0, 0))  # centered like the gear
    mesh = _bool.boolean(mesh, bore_mesh, "difference")
    if lightening_holes > 0:
        holes = _prim.cylinder(16, r_root * 0.22, thickness * 4)
        rings = []
        for k in range(lightening_holes):
            a = 2 * math.pi * k / lightening_holes
            hr = (r_root + bore) / 2
            h = _prim.cylinder(16, r_root * 0.18, thickness * 4)
            h.transform(_translation((hr * math.cos(a), hr * math.sin(a), 0)))
            rings.append(h)
        for h in rings:
            mesh = _bool.boolean(mesh, h, "difference")
    if hub:
        hub_mesh = _prim.cylinder(24, bore * 1.9, thickness + 0.08)
        part = _bool.boolean(hub_mesh, _prim.cylinder(24, bore, thickness * 6), "difference")
        part.transform(_translation((0, 0, (thickness + 0.08) / 2 - thickness / 2)))
        mesh = _bool.boolean(mesh, part, "union")  # exact CSG fuse
    return mesh


def _translation(v) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M


def _from_topo_weld(mesh: Mesh, tol: float) -> None:
    from ..meshops.topo import weld as _weld

    _weld(mesh, tol)


def thread_profile_mesh(major_r: float = 0.05, pitch: float = 0.02, turns: float = 6.0,
                        depth: float = 0.012, segments_per_turn: int = 24) -> Mesh:
    """A helical V-thread solid (cut into bolts/nuts as a boolean tool).

    The V profile lives in the frame transverse to the path: profile (u, v)
    with u radial-inward, v along the binormal.
    """
    path = []
    n = int(turns * segments_per_turn)
    for i in range(n + 1):
        a = 2 * math.pi * turns * i / n
        z = pitch * turns * i / n
        path.append((major_r * math.cos(a), major_r * math.sin(a), z))
    profile = [(0.0, 0.0), (-depth, depth * 0.55), (-depth, -depth * 0.55)]
    return _surf.sweep(profile, path, closed_path=False, cap_start=True, cap_end=True,
                       name="Thread")


def threaded_bolt(diameter: float = 0.1, length: float = 0.5, head_d: float = 0.16,
                  head_h: float = 0.08, turns: float = 8.0) -> Mesh:
    """Hex-head bolt with a real helical thread (boolean-cut V thread)."""
    r = diameter / 2
    shank = _prim.cylinder(24, r, length)
    # hex head: extruded polygon
    pts = [(head_d / 2 * math.cos(2 * math.pi * k / 6 + math.pi / 6),
            head_d / 2 * math.sin(2 * math.pi * k / 6 + math.pi / 6)) for k in range(6)]
    head = _surf.extrude_polygon(pts, head_h)
    head.transform(_translation((0, 0, head_h / 2 + length / 2 - 0.001)))
    bolt = Mesh("Bolt")
    bolt.merge_from(shank)
    bolt.merge_from(head)
    _from_topo_weld(bolt, 1e-6)
    pitch = diameter * 0.18
    thread = thread_profile_mesh(r * 0.99, pitch, turns, diameter * 0.11)
    thread.transform(_translation((0, 0, -length / 2 + turns * pitch / 2)))
    try:
        cut = _bool.boolean(bolt, thread, "difference")
        if cut.is_watertight():
            bolt = cut
        # non-watertight thread cut -> keep the smooth shank (documented fallback)
    except Exception:
        pass  # booleans unavailable: smooth shank fallback
    return bolt


def hex_nut(width: float = 0.16, thickness: float = 0.08, bore: float = 0.052,
            turns: float = 3.0) -> Mesh:
    pts = [(width / 2 * math.cos(2 * math.pi * k / 6 + math.pi / 6),
            width / 2 * math.sin(2 * math.pi * k / 6 + math.pi / 6)) for k in range(6)]
    nut = _surf.extrude_polygon(pts, thickness)
    hole = _prim.cylinder(20, bore, thickness * 4)
    nut = _bool.boolean(nut, hole, "difference")
    try:
        thread = thread_profile_mesh(bore * 1.02, bore * 0.35, turns, bore * 0.18)
        cut = _bool.boolean(nut, thread, "difference")
        if cut.is_watertight():
            nut = cut
    except Exception:
        pass
    return nut


def hinge(length: float = 0.5, width: float = 0.12, knuckles: int = 3,
          pin_r: float = 0.02, thickness: float = 0.02) -> Mesh:
    """Door hinge: alternating knuckles + pin + two leaves."""
    out = Mesh("Hinge")
    kl = length / knuckles
    for k in range(knuckles):
        h = kl * (1.05 if k % 2 == 0 else 0.7)
        zc = -length / 2 + kl * (k + 0.5)
        knuckle = _prim.cylinder(16, pin_r * 1.8, h)
        knuckle.transform(_translation((0, 0, zc)))
        out.merge_from(knuckle)
    pin = _prim.cylinder(12, pin_r, length * 1.1)
    cap_top = _prim.uv_sphere(12, 6, pin_r * 1.15)
    cap_top.transform(_translation((0, 0, length * 0.55)))
    cap_bot = _prim.uv_sphere(12, 6, pin_r * 1.15)
    cap_bot.transform(_translation((0, 0, -length * 0.55)))
    out.merge_from(pin)
    out.merge_from(cap_top)
    out.merge_from(cap_bot)
    for side, x_sign in ((0, -1), (1, 1)):
        leaf_len = length / knuckles * (knuckles // 2 + (knuckles % 2))
        leaf = _surf.extrude_polygon(
            [(0, 0), (width, 0), (width, leaf_len), (0, leaf_len)], thickness)
        leaf.transform(_rotation_z(math.pi / 2) @ _translation(
            (x_sign * (pin_r * 1.8), 0, 0)))
        out.merge_from(leaf)
    _from_topo_weld(out, 1e-5)
    return out


def _rotation_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def spring(coil_r: float = 0.15, wire_r: float = 0.02, turns: float = 6.0,
           height: float = 0.6, segments_per_turn: int = 20) -> Mesh:
    path = []
    n = int(turns * segments_per_turn)
    for i in range(n + 1):
        a = 2 * math.pi * turns * i / n
        z = height * i / n
        path.append((coil_r * math.cos(a), coil_r * math.sin(a), z))
    return _surf.pipe(path, wire_r, segments=10, caps=True, name="Spring")


def knob(radius: float = 0.12, height: float = 0.1, grip_count: int = 12) -> Mesh:
    """Control knob: cylinder with radial grip flutes cut around the rim."""
    body = _prim.cylinder(48, radius, height)
    for k in range(grip_count):
        a = 2 * math.pi * k / grip_count
        cutter = _prim.cylinder(10, radius * 0.10, height * 3)
        cutter.transform(_translation((radius * 0.98 * math.cos(a), radius * 0.98 * math.sin(a), 0)))
        try:
            body = _bool.boolean(body, cutter, "difference")
        except Exception:
            break
    return body


def bearing(outer_r: float = 0.2, inner_r: float = 0.12, ball_r: float = 0.032,
            balls: int = 9, width: float = 0.1) -> Mesh:
    """Ball bearing: outer race, inner race, radial array of balls."""
    outer_ring = _prim.cylinder(48, outer_r, width)
    hole = _prim.cylinder(48, (outer_r + inner_r) / 2 + ball_r * 0.9, width * 4)
    outer_ring = _bool.boolean(outer_ring, hole, "difference")
    inner_ring = _prim.cylinder(48, (inner_r + outer_r) / 2 - ball_r * 0.9, width * 4)
    inner_hole = _prim.cylinder(48, inner_r, width * 4)
    inner_ring = _bool.boolean(inner_ring, inner_hole, "difference")
    out = Mesh("Bearing")
    out.merge_from(outer_ring)
    out.merge_from(inner_ring)
    rr = (outer_r + inner_r) / 2
    for k in range(balls):
        a = 2 * math.pi * k / balls
        ball = _prim.uv_sphere(12, 6, ball_r)
        ball.transform(_translation((rr * math.cos(a), rr * math.sin(a), 0)))
        out.merge_from(ball)
    return out
