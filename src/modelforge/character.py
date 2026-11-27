"""Parametric humanoid character kit.

Lets an agent build stylized rigged-style human characters (FIFA-game
look: head + hair + torso layer + jacket + limbs + pants + shoes) purely
from Python, with sane 1.75 m default proportions and material slots.

Example
-------
>>> from modelforge.scene import Scene
>>> from modelforge.character import build_character
>>> scene = Scene("demo")
>>> parts = build_character(scene, "Player", preset="casual_female")
>>> scene.export("player.glb")
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .materials import Material
from .meshops.topo import weld
from .modifiers import catmull_clark
from .primitives import uv_sphere
from .scene import MeshObject, Scene
from .surfaces import loft

__all__ = [
    "DEFAULT_PROPORTIONS", "CHARACTER_PRESETS", "build_character",
    "ellipse_ring", "limb_mesh", "torso_mesh", "head_mesh",
]

# proportions are absolute meters for the 1.75 m reference figure
# (Z-up, feet on the ground at z=0); build_character rescales them to any height
DEFAULT_PROPORTIONS: Dict[str, float] = {
    "height": 1.75,
    "hip_z": 0.84, "hip_w": 0.155, "hip_d": 0.11,
    "waist_z": 1.08, "waist_w": 0.14, "waist_d": 0.10,
    "chest_z": 1.30, "chest_w": 0.17, "chest_d": 0.12,
    "shoulder_z": 1.44, "shoulder_w": 0.19, "neck_z": 1.47,
    "head_r": 0.11, "arm_len": 0.30, "arm_r": 0.045,
    "forearm_len": 0.26, "forearm_r": 0.035,
    "leg_len": 0.80, "leg_r": 0.085, "ankle_r": 0.045,
    "pose_spread": 12.0,  # degrees arms spread from vertical (A-pose)
}

CHARACTER_PRESETS: Dict[str, Dict[str, object]] = {
    "casual_female": {
        "skin": (0.49, 0.35, 0.27), "hair": (0.10, 0.07, 0.05),
        "shirt": (0.88, 0.84, 0.82), "jacket": (0.28, 0.42, 0.62),
        "pants": (0.16, 0.17, 0.20), "shoes": (0.92, 0.92, 0.90),
        "belt": (0.72, 0.62, 0.45), "jacket_on": True,
        "hair_style": "long", "height_scale": 0.95,
    },
    "casual_male": {
        "skin": (0.55, 0.40, 0.30), "hair": (0.08, 0.06, 0.04),
        "shirt": (0.80, 0.30, 0.25), "jacket": (0.22, 0.24, 0.28),
        "pants": (0.20, 0.24, 0.32), "shoes": (0.15, 0.15, 0.15),
        "belt": (0.30, 0.22, 0.15), "jacket_on": True,
        "hair_style": "short", "height_scale": 1.0,
    },
}


# ---------------------------------------------------------------------------
# ring / limb primitives
# ---------------------------------------------------------------------------

def ellipse_ring(z: float, rx: float, ry: float, cx: float = 0.0,
                 cy: float = 0.0, n: int = 24) -> np.ndarray:
    """Horizontal ellipse cross-section at height *z* (n, 3)."""
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a),
                     np.full(n, z)], axis=1)


def limb_mesh(sections: Sequence[np.ndarray], name: str = "Limb",
              cap_start: bool = True, cap_end: bool = True,
              smooth: bool = True) -> "object":
    """Loft a tapered limb through cross-sections and smooth it."""
    m = loft(sections, cap_start=cap_start, cap_end=cap_end, name=name)
    if smooth:
        catmull_clark(m, levels=1)
    weld(m, tol=1e-6)
    return m


def torso_mesh(p: Dict[str, float], n: int = 28, name: str = "Torso",
               z0: Optional[float] = None, z1: Optional[float] = None) -> "object":
    """Body torso: elliptical rings with a human silhouette.

    Spans ``z0`` (default: hips) up to ``z1`` (default: shoulders). Pass
    other bounds to build garment shells (e.g. a shirt ending at a jacket
    hem, or a jacket starting at the waist).
    """
    prof: List[Tuple[float, float, float, float]] = [
        # z fraction, width, depth
        (0.00, p["hip_w"], p["hip_d"]),
        (0.35, p["waist_w"], p["waist_d"]),
        (0.70, p["chest_w"], p["chest_d"]),
        (0.88, p["chest_w"] * 0.92, p["chest_d"] * 0.9),
        (1.00, p["shoulder_w"] * 0.55, p["chest_d"] * 0.75),
    ]
    z0 = p["hip_z"] if z0 is None else z0
    z1 = p["shoulder_z"] + 0.02 if z1 is None else z1
    span = z1 - z0
    sections = [ellipse_ring(z0 + f * span, w, d, 0.0, 0.0, n)
                for (f, w, d) in prof]
    return limb_mesh(sections, name=name)


def head_mesh(p: Dict[str, float], name: str = "Head") -> "object":
    """Stylized head: cranium ellipsoid + jaw taper, ears and nose bumps."""
    h = MeshBuilder(name)
    r = p["head_r"]
    cranium = uv_sphere(segments=24, rings=12, radius=r)
    # scale to ellipsoid and elongate jaw: y-narrow, z slight
    for v in cranium.verts:
        if v is not None:
            x, y, z = v.co
            v.co = np.array([x * 0.82, y * 0.92,
                             z * 1.0 if z >= 0 else z * 1.12])
    h.add(cranium)
    nose = uv_sphere(segments=12, rings=8, radius=r * 0.22)
    for v in nose.verts:
        if v is not None:
            v.co = v.co + np.array([0.0, -r * 0.88, -r * 0.10])
    h.add(nose)
    for side in (-1, 1):
        ear = uv_sphere(segments=10, rings=6, radius=r * 0.18)
        for v in ear.verts:
            if v is not None:
                v.co = v.co + np.array([side * r * 0.80, 0.0, 0.0])
        h.add(ear)
    return h.finish()


def hair_mesh(p: Dict[str, float], style: str = "short",
              name: str = "Hair") -> "object":
    """Hair shell: scaled cranium cap; 'long' extends down the back/sides."""
    r = p["head_r"]
    if style == "long":
        sections = [
            ellipse_ring(-r * 0.55, r * 0.60, r * 0.62, 0.0, r * 0.10, 24),
            ellipse_ring(-r * 0.10, r * 0.92, r * 0.95, 0.0, r * 0.05, 24),
            ellipse_ring(r * 0.55, r * 0.98, r * 1.02, 0.0, 0.0, 24),
            ellipse_ring(r * 1.15, r * 0.80, r * 0.85, 0.0, 0.0, 24),
        ]
        return limb_mesh(sections, name=name)
    # short: hemisphere-ish shell
    sections = [
        ellipse_ring(0.0, r * 1.00, r * 1.06, 0.0, 0.0, 24),
        ellipse_ring(r * 0.65, r * 0.82, r * 0.85, 0.0, 0.0, 24),
        ellipse_ring(r * 1.15, r * 0.45, r * 0.50, 0.0, 0.0, 24),
    ]
    return limb_mesh(sections, name=name)


# ---------------------------------------------------------------------------
# small helper: multi-part union into one mesh (no booleans needed)
# ---------------------------------------------------------------------------

class MeshBuilder:
    """Concatenate several meshes into one (vertex/index merge + weld)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.meshes: List[object] = []

    def add(self, mesh) -> "MeshBuilder":
        self.meshes.append(mesh)
        return self

    def finish(self):
        base = self.meshes[0]
        for m in self.meshes[1:]:
            _merge(base, m)
        weld(base, tol=1e-6)
        return base


def _merge(dst, src) -> None:
    """Append *src*'s geometry into *dst* (positions only, no UV merge)."""
    remap: Dict[int, object] = {}
    for v in src.verts:
        if v is not None:
            remap[v.index] = dst.new_vert(v.co)
    for f in src.faces:
        if f is None or f.loop is None:
            continue
        loop = f.loops()
        dst.new_face([remap[l.v.index] for l in loop])


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def _arm_sections(p: Dict[str, float], side: int, n: int = 16
                  ) -> List[np.ndarray]:
    """Shoulder -> wrist rings along a slightly spread A-pose."""
    ang = math.radians(p["pose_spread"])
    sy = p["shoulder_z"] + 0.01
    sh_x = side * (p["shoulder_w"] * 0.92)
    def pt(t: float, z_off: float) -> Tuple[float, float, float]:
        # t: 0 shoulder .. 1 wrist; droop outward and down
        z = sy - t * (p["arm_len"] + p["forearm_len"]) * 0.98 + z_off
        x = sh_x + side * math.sin(ang) * t * (p["arm_len"] + p["forearm_len"])
        return (x, 0.0, z)
    r0, r1 = p["arm_r"], p["forearm_r"]
    keys = [(0.00, r0 * 1.25, 0.0), (0.30, r0, 0.0),
            (0.55, r0 * 0.8, 0.0), (0.72, r1 * 1.15, 0.0),
            (1.00, r1 * 0.8, 0.0)]
    secs = []
    for t, rr, zo in keys:
        x, y, z = pt(t, zo)
        secs.append(ellipse_ring(z, rr, rr, x, y, n))
    return secs


def _leg_sections(p: Dict[str, float], side: int, n: int = 18
                  ) -> List[np.ndarray]:
    hip_x = side * p["hip_w"] * 0.45
    knee_z = p["hip_z"] - p["leg_len"] * 0.52
    keys = [(p["hip_z"] + 0.02, p["leg_r"] * 1.15),
            (p["hip_z"] - p["leg_len"] * 0.22, p["leg_r"]),
            (knee_z, p["leg_r"] * 0.72),
            (knee_z - p["leg_len"] * 0.26, p["leg_r"] * 0.5),
            (p["hip_z"] - p["leg_len"] + 0.06, p["ankle_r"])]
    secs = []
    for z, rr in keys:
        secs.append(ellipse_ring(z, rr * 0.86, rr, hip_x, 0.0, n))
    return secs


def _shoe_mesh(p: Dict[str, float], side: int, name: str = "Shoe"):
    """Foot: loft from heel (origin) to toe along -Y (character forward)."""
    r = p["ankle_r"]
    secs = []
    for x, y, z, rx, ry in [
        (0.0, 0.0, 0.0, r * 1.15, r * 0.85),
        (0.0, 0.0, 0.05, r * 1.3, r * 0.9),
        (0.0, -r * 1.0, 0.05, r * 1.3, r * 0.9),
        (0.0, -r * 1.9, 0.09, r * 1.05, r * 0.7),
    ]:
        secs.append(ellipse_ring(z, rx, ry, x, y, 16))
    return limb_mesh(secs, name=name)


def build_character(scene: Scene, name: str = "Character",
                    preset: Optional[str] = None,
                    proportions: Optional[Dict[str, float]] = None,
                    skin: Tuple[float, float, float] = (0.5, 0.36, 0.28),
                    hair: Tuple[float, float, float] = (0.1, 0.07, 0.05),
                    shirt: Tuple[float, float, float] = (0.85, 0.83, 0.8),
                    jacket: Optional[Tuple[float, float, float]] = (0.3, 0.45, 0.65),
                    pants: Tuple[float, float, float] = (0.18, 0.19, 0.22),
                    shoes: Tuple[float, float, float] = (0.9, 0.9, 0.88),
                    belt: Optional[Tuple[float, float, float]] = None,
                    hair_style: str = "short", segments: int = 24
                    ) -> Dict[str, MeshObject]:
    """Build a stylized humanoid character into *scene*.

    Returns a dict of the created parts: ``{"torso", "head", "hair",
    "arm_L", "arm_R", "hand_L", "hand_R", "leg_L", "leg_R", "shoe_L",
    "shoe_R"}`` plus ``"jacket_L"/"jacket_R"`` and ``"belt"`` when enabled.
    All parts share the character's height scale so you can reposition the
    whole figure via the returned objects.
    """
    p = dict(DEFAULT_PROPORTIONS)
    if preset:
        pres = CHARACTER_PRESETS[preset]
        skin = pres["skin"]; hair = pres["hair"]; shirt = pres["shirt"]
        jacket = pres["jacket"] if pres["jacket_on"] else None
        pants = pres["pants"]; shoes = pres["shoes"]; belt = pres["belt"]
        hair_style = pres["hair_style"]
        p["height"] *= pres["height_scale"]
    if proportions:
        p.update(proportions)

    H = p["height"]
    # scale the fractional skeleton to the requested height
    ref_h = 1.75
    k = H / ref_h
    for key in ("hip_z", "waist_z", "chest_z", "shoulder_z", "neck_z",
                "arm_len", "forearm_len", "leg_len"):
        p[key] *= k
    for key in ("hip_w", "hip_d", "waist_w", "waist_d", "chest_w",
                "chest_d", "shoulder_w", "head_r", "arm_r", "forearm_r",
                "leg_r", "ankle_r"):
        p[key] *= k

    mats = {
        "skin": scene.material(f"{name}_skin", base_color=skin, roughness=0.55),
        "hair": scene.material(f"{name}_hair", base_color=hair, roughness=0.4),
        "shirt": scene.material(f"{name}_shirt", base_color=shirt, roughness=0.7),
        "pants": scene.material(f"{name}_pants", base_color=pants, roughness=0.75),
        "shoes": scene.material(f"{name}_shoes", base_color=shoes, roughness=0.6),
    }
    if jacket is not None:
        mats["jacket"] = scene.material(f"{name}_jacket", base_color=jacket,
                                        roughness=0.65)
    if belt is not None:
        mats["belt"] = scene.material(f"{name}_belt", base_color=belt,
                                      roughness=0.5, metallic=0.2)

    parts: Dict[str, MeshObject] = {}
    n = max(int(segments), 12)

    # torso (shirt). With a jacket, the shirt only spans hip -> jacket hem so
    # the two garments never overlap (clean occlusion in any renderer).
    shirt_z1 = p["waist_z"] + 0.05 if jacket is not None else None
    parts["torso"] = scene.add(f"{name}_torso", torso_mesh(p, n=n, z1=shirt_z1),
                               materials=[mats["shirt"]])

    # head + hair
    head_z = p["neck_z"] + p["head_r"] * 0.85
    head = head_mesh(p)
    for v in head.verts:
        if v is not None:
            v.co = v.co + np.array([0.0, 0.0, head_z])
    parts["head"] = scene.add(f"{name}_head", head, materials=[mats["skin"]])

    hairm = hair_mesh(p, style=hair_style)
    for v in hairm.verts:
        if v is not None:
            v.co = v.co + np.array([0.0, 0.0, head_z])
    parts["hair"] = scene.add(f"{name}_hair", hairm, materials=[mats["hair"]])

    # eyes
    eye = scene.material(f"{name}_eyes", base_color=(0.05, 0.05, 0.07),
                         roughness=0.2)
    for side, tag in ((-1, "L"), (1, "R")):
        em = uv_sphere(segments=10, rings=6, radius=p["head_r"] * 0.12)
        for v in em.verts:
            if v is not None:
                v.co = v.co + np.array([side * p["head_r"] * 0.34,
                                        -p["head_r"] * 0.95, head_z + p["head_r"] * 0.05])
        parts[f"eye_{tag}"] = scene.add(f"{name}_eye_{tag}", em,
                                        materials=[eye])

    # arms + hands
    for side, tag in ((-1, "L"), (1, "R")):
        arm = limb_mesh(_arm_sections(p, side, n=16), name=f"Arm{tag}")
        parts[f"arm_{tag}"] = scene.add(f"{name}_arm_{tag}", arm,
                                        materials=[mats["shirt"] if jacket is None else mats["jacket"]])
        wrist_z = p["shoulder_z"] - (p["arm_len"] + p["forearm_len"]) * 0.98
        wx = side * (p["shoulder_w"] * 0.92 + math.sin(math.radians(p["pose_spread"])) * (p["arm_len"] + p["forearm_len"]))
        hand = uv_sphere(segments=14, rings=8, radius=p["forearm_r"] * 1.25)
        for v in hand.verts:
            if v is not None:
                v.co = v.co * np.array([0.8, 1.4, 1.0]) + np.array([wx, 0.0, wrist_z - p["forearm_r"]])
        parts[f"hand_{tag}"] = scene.add(f"{name}_hand_{tag}", hand,
                                         materials=[mats["skin"]])

    # jacket shell (slightly larger torso + sleeves are the arms' material)
    if jacket is not None:
        jp = dict(p)
        for key in ("hip_w", "waist_w", "chest_w", "shoulder_w"):
            jp[key] = p[key] * 1.28
        for key in ("hip_d", "waist_d", "chest_d"):
            jp[key] = p[key] * 1.32
        # shorter shell: hem at mid-waist so the shirt shows below it
        jacket_mesh = torso_mesh(jp, n=n, name="Jacket",
                                 z0=p["waist_z"] + 0.05)
        for v in jacket_mesh.verts:
            if v is not None:
                z = v.co[2]
                if z < p["waist_z"] + 0.08:  # hem flare
                    v.co[0] *= 1.03
        parts["jacket"] = scene.add(f"{name}_jacket", jacket_mesh,
                                    materials=[mats["jacket"]])
        # lapel hint: thin collar ring
        collar = ellipse_ring(p["neck_z"] - p["head_r"] * 0.9,
                              p["shoulder_w"] * 0.42, p["chest_d"] * 0.85,
                              0.0, 0.0, n)
        collar2 = ellipse_ring(p["neck_z"] - p["head_r"] * 0.55,
                               p["shoulder_w"] * 0.40, p["chest_d"] * 0.85,
                               0.0, 0.0, n)
        parts["collar"] = scene.add(f"{name}_collar",
                                    limb_mesh([collar, collar2],
                                              name="Collar"),
                                    materials=[mats["jacket"]])

    # belt
    if belt is not None:
        b0 = ellipse_ring(p["hip_z"] + 0.01, p["hip_w"] * 1.12, p["hip_d"] * 1.15, 0.0, 0.0, n)
        b1 = ellipse_ring(p["hip_z"] + 0.045, p["hip_w"] * 1.12, p["hip_d"] * 1.15, 0.0, 0.0, n)
        parts["belt"] = scene.add(f"{name}_belt",
                                  limb_mesh([b0, b1], name="Belt"),
                                  materials=[mats["belt"]])

    # legs (pants) + shoes
    for side, tag in ((-1, "L"), (1, "R")):
        leg = limb_mesh(_leg_sections(p, side, n=n), name=f"Leg{tag}")
        parts[f"leg_{tag}"] = scene.add(f"{name}_leg_{tag}", leg,
                                        materials=[mats["pants"]])
        shoe = _shoe_mesh(p, side)
        for v in shoe.verts:
            if v is not None:
                v.co = v.co + np.array([side * p["hip_w"] * 0.45, 0.0, 0.02])
        parts[f"shoe_{tag}"] = scene.add(f"{name}_shoe_{tag}", shoe,
                                         materials=[mats["shoes"]])

    return parts
