"""4x4 row-major matrix helpers (pure Python).

Matrices are 4x4 lists of lists in row-major order.  Points are column
vectors: ``mat_apply(m, p)`` treats *p* as ``(x, y, z)`` with an implicit
``w = 1`` and returns the transformed ``(x, y, z)`` tuple.
"""

import math

__all__ = ['mat_identity', 'mat_translate', 'mat_scale', 'mat_rot_x',
           'mat_rot_y', 'mat_rot_z', 'mat_mul', 'mat_apply', 'mat_look_at',
           'mat_perspective']


def mat_identity():
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_translate(x, y, z):
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_scale(sx, sy, sz):
    return [
        [float(sx), 0.0, 0.0, 0.0],
        [0.0, float(sy), 0.0, 0.0],
        [0.0, 0.0, float(sz), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_rot_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c, -s, 0.0],
        [0.0, s, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_rot_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    return [
        [c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_rot_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    return [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_mul(a, b):
    """Row-major product ``a * b`` (apply *b* first, then *a*)."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def mat_apply(m, p):
    """Transform point *p* = ``(x, y, z)`` by matrix *m* (w implicit 1)."""
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    w = (m[3][0] * x + m[3][1] * y + m[3][2] * z + m[3][3])
    if abs(w) < 1e-12:
        w = 1.0
    return (
        (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) / w,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) / w,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) / w,
    )


def mat_look_at(eye, target, up=(0.0, 1.0, 0.0)):
    """World-to-view matrix (right-handed) looking from *eye* to *target*.

    The camera looks down its local ``-Z`` axis (OpenGL convention).
    """
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    fx, fy, fz = float(target[0]) - ex, float(target[1]) - ey, \
        float(target[2]) - ez
    f_len = math.sqrt(fx * fx + fy * fy + fz * fz)
    if f_len < 1e-12:
        fx, fy, fz = 0.0, 0.0, -1.0
    else:
        fx, fy, fz = fx / f_len, fy / f_len, fz / f_len
    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])
    # side = f x up
    sx = fy * uz - fz * uy
    sy = fz * ux - fx * uz
    sz = fx * uy - fy * ux
    s_len = math.sqrt(sx * sx + sy * sy + sz * sz)
    if s_len < 1e-12:
        sx, sy, sz = 1.0, 0.0, 0.0
    else:
        sx, sy, sz = sx / s_len, sy / s_len, sz / s_len
    # true up = side x f
    nx = sy * fz - sz * fy
    ny = sz * fx - sx * fz
    nz = sx * fy - sy * fx
    return [
        [sx, sy, sz, -(sx * ex + sy * ey + sz * ez)],
        [nx, ny, nz, -(nx * ex + ny * ey + nz * ez)],
        [-fx, -fy, -fz, (fx * ex + fy * ey + fz * ez)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat_perspective(fov_deg, aspect, near, far):
    """OpenGL-style perspective projection (*fov_deg* is vertical)."""
    fov = math.radians(float(fov_deg))
    f = 1.0 / math.tan(fov * 0.5)
    near = float(near)
    far = float(far)
    if abs(aspect) < 1e-12:
        aspect = 1.0
    return [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, (far + near) / (near - far), (2.0 * far * near) /
         (near - far)],
        [0.0, 0.0, -1.0, 0.0],
    ]
