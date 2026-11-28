"""Small vector/matrix helpers for the core package (stdlib only)."""

import math

__all__ = ['rotation_matrix', 'apply_transform', 'normalize', 'cross',
           'dot', 'sub', 'add', 'scale_vec', 'length']


def rotation_matrix(euler_xyz):
    """Compose the XYZ-order rotation matrix (row-major, 3x3)."""
    rx, ry, rz = float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Rx
    rx_m = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    # Ry
    ry_m = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    # Rz
    rz_m = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    return _mat_mul(rz_m, _mat_mul(ry_m, rx_m))


def _mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3))


def _mat_vec(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(3)) for i in range(3))


def apply_transform(vertices, rotation, location, scale):
    """Scale, then rotate, then translate *vertices*."""
    rot = rotation_matrix(rotation) if any(rotation) else None
    lx, ly, lz = location
    sx, sy, sz = scale
    out = []
    for v in vertices:
        p = (v[0] * sx, v[1] * sy, v[2] * sz)
        if rot is not None:
            p = _mat_vec(rot, p)
        out.append((p[0] + lx, p[1] + ly, p[2] + lz))
    return out


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale_vec(a, factor):
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def length(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def normalize(a):
    l = length(a)
    if l <= 0:
        return (0.0, 0.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)
