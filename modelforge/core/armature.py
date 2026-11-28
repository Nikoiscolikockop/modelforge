"""Armature: bones, poses and linear-blend skinning (pure Python).

The binding model is intentionally simple and documented as such: each
bone's rest transform is a pure translation from the world origin to the
bone head; ``pose(bone_name, m4)`` replaces that transform when
:meth:`Armature.apply` skins a mesh.  A vertex influenced by bones
``[(name, weight), ...]`` is mapped through the weight-normalized sum of
the bone matrices (classic linear blend skinning).
"""

import math

__all__ = ['Bone', 'Armature']


def _identity():
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def _mat_apply(m, p):
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    w = (m[3][0] * x + m[3][1] * y + m[3][2] * z + m[3][3])
    if abs(w) < 1e-12:
        w = 1.0
    return (
        (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) / w,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) / w,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) / w,
    )


def _mat_translate(x, y, z):
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


class Bone(object):
    """A single bone: head/tail rest positions plus optional parent."""

    def __init__(self, name, head=(0.0, 0.0, 0.0), tail=(0.0, 1.0, 0.0),
                 parent=None):
        self.name = str(name)
        self.head = (float(head[0]), float(head[1]), float(head[2]))
        self.tail = (float(tail[0]), float(tail[1]), float(tail[2]))
        self.parent = parent  # Bone or None
        self.length = math.sqrt(
            (self.tail[0] - self.head[0]) ** 2 +
            (self.tail[1] - self.head[1]) ** 2 +
            (self.tail[2] - self.head[2]) ** 2)

    def rest_matrix(self):
        """Rest transform: translation to the bone head."""
        return _mat_translate(self.head[0], self.head[1], self.head[2])

    def __repr__(self):
        return 'Bone(name=%r, parent=%r)' % (self.name,
                                             self.parent.name if
                                             self.parent else None)


class Armature(object):
    """Named bone collection with pose overrides and LBS skinning."""

    def __init__(self, name='Armature'):
        self.name = str(name)
        self.bones = {}          # name -> Bone (insertion order)
        self.poses = {}          # name -> 4x4 pose matrix (or None)

    def add_bone(self, name, head=(0.0, 0.0, 0.0), tail=(0.0, 1.0, 0.0),
                 parent=None):
        """Add a bone; *parent* may be a Bone or a bone name."""
        if isinstance(parent, str):
            parent = self.bones.get(parent)
        bone = Bone(name, head, tail, parent)
        self.bones[bone.name] = bone
        self.poses[bone.name] = None
        return bone

    def pose(self, bone_name, matrix):
        """Set (or replace) the posed 4x4 matrix of a bone."""
        if str(bone_name) not in self.bones:
            raise KeyError('unknown bone %r' % (bone_name,))
        self.poses[str(bone_name)] = matrix
        return self

    def clear_pose(self):
        for name in self.poses:
            self.poses[name] = None
        return self

    def _bone_transform(self, bone):
        """Composed world transform of a bone including its chain."""
        matrix = self.poses.get(bone.name)
        if matrix is None:
            matrix = bone.rest_matrix()
        parent = bone.parent
        while parent is not None:
            parent_pose = self.poses.get(parent.name)
            if parent_pose is None:
                parent_pose = parent.rest_matrix()
            matrix = _mat_mul(parent_pose, matrix)
            parent = parent.parent
        return matrix

    def apply(self, mesh, weights):
        """Skin *mesh* with ``weights = {vert_index: [(bone, w), ...]}``.

        Returns a new :class:`~modelforge.core.mesh.Mesh`; the input is
        not modified.  Unlisted vertices pass through unchanged.
        """
        transforms = {}
        for name in self.bones:
            transforms[name] = self._bone_transform(self.bones[name])
        out = mesh.copy()
        for index, influences in (weights or {}).items():
            index = int(index)
            if index < 0 or index >= len(out.verts) or not influences:
                continue
            v = out.verts[index]
            x = y = z = 0.0
            total_weight = 0.0
            for (bone_name, weight) in influences:
                matrix = transforms.get(str(bone_name))
                if matrix is None:
                    continue
                p = _mat_apply(matrix, v)
                w = max(0.0, float(weight))
                x += p[0] * w
                y += p[1] * w
                z += p[2] * w
                total_weight += w
            if total_weight > 1e-12:
                v[0] = x / total_weight
                v[1] = y / total_weight
                v[2] = z / total_weight
        return out
