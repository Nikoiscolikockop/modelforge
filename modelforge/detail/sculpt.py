"""Sculpting passes: noise displacement, wrinkle bands, combined detailing.

All functions return new meshes and never mutate their input.  Feature
anchors are imported from :mod:`modelforge.detail.head` so sculpting and
head assembly always agree on where the face is.
"""

from math import exp, sin

from modelforge.core import noise
from modelforge.core.mesh import Mesh

from .head import EYE_CENTERS as _EYE_CENTERS
from .head import MOUTH_CENTER as _MOUTH_CENTER

__all__ = ['displace', 'add_wrinkles', 'sculpt_detail']

_MOUTH_SIGMA = 0.14
_EYE_SIGMA = 0.10
_FALLOFF_CUTOFF = 1e-6  # below this the displacement is exactly zero


def _detach(mesh):
    """Return an independent copy of *mesh* (fresh vert/face list objects)."""
    clone = mesh.copy()
    if clone is mesh:
        clone = Mesh(
            [list(v) for v in mesh.verts],
            [list(f) for f in mesh.faces],
        )
    else:
        clone.verts = [[v[0], v[1], v[2]] for v in clone.verts]
        clone.faces = [list(f) for f in clone.faces]
    return clone


def _apply(mesh, method, *args):
    """Call a core Mesh mutator, tolerating in-place *and* returning styles."""
    result = getattr(mesh, method)(*args)
    return result if isinstance(result, Mesh) else mesh


def _padded_normals(mesh):
    """vertex_normals() padded with zero vectors up to the vertex count."""
    normals = list(mesh.vertex_normals())
    missing = len(mesh.verts) - len(normals)
    if missing > 0:
        normals.extend([(0.0, 0.0, 0.0)] * missing)
    return normals


def displace(mesh, strength=0.05, scale=2.0, noise_fn=None):
    """Offset every vertex along its vertex normal by ``strength * noise``.

    The default noise field is deterministic:
    ``fbm2(x*scale + 11.7, y*scale + 3.1, octaves=3)``.  A custom
    ``noise_fn(x, y, z) -> float`` overrides it entirely.

    Returns a new Mesh; the input is left untouched.
    """
    out = _detach(mesh)
    if noise_fn is None:
        s = float(scale)

        def noise_fn(x, y, z):
            return noise.fbm2(x * s + 11.7, y * s + 3.1, 3)

    normals = _padded_normals(out)
    new_verts = []
    for v, n in zip(out.verts, normals):
        d = noise_fn(v[0], v[1], v[2]) * strength
        new_verts.append([v[0] + n[0] * d, v[1] + n[1] * d, v[2] + n[2] * d])
    out.verts = new_verts
    return out


def add_wrinkles(mesh, intensity=0.5):
    """Carve wrinkle bands around the mouth and eyes; returns a new Mesh.

    Each vertex is pushed along its normal by
    ``intensity * 0.008 * sin(18*y) * falloff`` where *falloff* is a
    Gaussian of the distance to the mouth anchor (front of the face only,
    ``z > 0.3``) and to each eye anchor.  Vertices outside the influence
    radius are left bit-identical.
    """
    out = _detach(mesh)
    normals = _padded_normals(out)
    mx, my, mz = _MOUTH_CENTER
    mouth_inv = 1.0 / (2.0 * _MOUTH_SIGMA * _MOUTH_SIGMA)
    eye_inv = 1.0 / (2.0 * _EYE_SIGMA * _EYE_SIGMA)
    new_verts = []
    for v, n in zip(out.verts, normals):
        vx, vy, vz = v[0], v[1], v[2]
        falloff = 0.0
        if vz > 0.3:
            d2 = (vx - mx) ** 2 + (vy - my) ** 2 + (vz - mz) ** 2
            falloff = exp(-d2 * mouth_inv)
        for ex, ey, ez in _EYE_CENTERS:
            d2 = (vx - ex) ** 2 + (vy - ey) ** 2 + (vz - ez) ** 2
            falloff = max(falloff, exp(-d2 * eye_inv))
        if falloff <= _FALLOFF_CUTOFF:
            new_verts.append([vx, vy, vz])
            continue
        d = intensity * 0.008 * sin(18.0 * vy) * falloff
        new_verts.append([vx + n[0] * d, vy + n[1] * d, vz + n[2] * d])
    out.verts = new_verts
    return out


def sculpt_detail(mesh, level=1):
    """Full detail pass; returns a new Mesh (the input stays untouched).

    ``level >= 1`` subdivides once first, but only while the face count
    stays below 20000 (safety guard against face-count explosions); the
    displacement (strength 0.02, scale 6.0), wrinkle (intensity 0.6) and
    smoothing (1 iteration, factor 0.2) stages always run.
    """
    out = _detach(mesh)
    if level >= 1 and out.face_count() < 20000:
        out = _apply(out, 'subdivide', 1)
    out = displace(out, 0.02, 6.0)
    out = add_wrinkles(out, 0.6)
    out = _apply(out, 'smooth', 1, 0.2)
    return out
