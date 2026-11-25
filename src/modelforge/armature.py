"""Armature (bone skeleton) with automatic distance-falloff weight painting.

Bones are straight segments ``(head, tail)`` with an optional parent. Skinning
weights are computed per vertex by inverse-distance falloff to each bone
segment (heat-map approximation), keeping the top 4 influences. The glTF
exporter consumes :class:`Armature` + the returned weight arrays directly.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .mathutils import EPS, normalize

__all__ = ["Bone", "Armature", "auto_weights", "closest_point_on_segment"]


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < EPS else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return a + ab * t, t


class Bone:
    __slots__ = ("name", "head", "tail", "parent", "roll")

    def __init__(self, name: str, head: Sequence[float], tail: Sequence[float],
                 parent: Optional["Bone"] = None, roll: float = 0.0) -> None:
        self.name = name
        self.head = np.asarray(head, dtype=np.float64)
        self.tail = np.asarray(tail, dtype=np.float64)
        self.parent = parent
        self.roll = float(roll)

    def length(self) -> float:
        return float(np.linalg.norm(self.tail - self.head))

    def direction(self) -> np.ndarray:
        return normalize(self.tail - self.head)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Bone {self.name!r} {self.head.round(3).tolist()}->{self.tail.round(3).tolist()}>"


class Armature:
    """A flat bone list with parent links (export order = definition order)."""

    def __init__(self, name: str = "Armature") -> None:
        self.name = name
        self.bones: List[Bone] = []

    def new_bone(self, name: str, head: Sequence[float], tail: Sequence[float],
                 parent: Optional[Bone] = None, roll: float = 0.0) -> Bone:
        if any(b.name == name for b in self.bones):
            raise ValueError(f"bone {name!r} already exists")
        b = Bone(name, head, tail, parent, roll)
        self.bones.append(b)
        return b

    def index_of(self, bone: Bone) -> int:
        return self.bones.index(bone)

    def roots(self) -> List[Bone]:
        return [b for b in self.bones if b.parent is None]

    def bind_matrix(self, bone: Bone) -> np.ndarray:
        """Rest-pose transform of the bone (origin at head, +Y along the bone)."""
        fwd = bone.direction()
        a = np.array([1.0, 0.0, 0.0])
        if abs(fwd[0]) > 0.9:
            a = np.array([0.0, 0.0, 1.0])
        x = normalize(np.cross(a, fwd))
        z = np.cross(fwd, x)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2] = x, fwd, z
        M[:3, 3] = bone.head
        return M


def auto_weights(mesh, armature: Armature, falloff: float = 2.0,
                 max_influences: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Compute skinning weights for every mesh vertex.

    Returns ``(indices (V, k) int, weights (V, k) float)`` where ``k`` is
    ``max_influences`` (zero-padded). Weights use inverse-distance falloff to
    each bone segment, normalized per vertex.

    This is a heat-map *approximation*: for typical robotic/character rigs
    with segments near their geometry it produces clean, smooth deformation.
    """
    pos = mesh.positions
    n_bones = len(armature.bones)
    k = int(np.clip(max_influences, 1, n_bones))
    scores = np.zeros((len(pos), n_bones))
    for bi, bone in enumerate(armature.bones):
        # vectorized segment distance
        ab = bone.tail - bone.head
        denom = float(ab @ ab) or EPS
        t = np.clip(((pos - bone.head) @ ab) / denom, 0.0, 1.0)
        proj = bone.head[None, :] + t[:, None] * ab[None, :]
        dist = np.linalg.norm(pos - proj, axis=1)
        scores[:, bi] = 1.0 / np.power(np.maximum(dist, 1e-4), falloff)
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(scores, idx, axis=1)
    total = w.sum(axis=1, keepdims=True)
    total[total < EPS] = 1.0
    w = w / total
    return idx.astype(np.int64), w.astype(np.float64)
