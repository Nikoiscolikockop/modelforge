"""Vertex-level mesh deformers: the organic-shape vocabulary.

These are the operations that turn rigid primitives into the stretched,
curved, bulging meshes you see in AI image-to-3D output (Tripo-style
stylized models): bent tails and tentacles, twisted horns, tapered
legs, bulging muscles, wavy flags, spherified cute characters and
sheared cartoon poses.

Every deformer is a pure function ``mesh -> new Mesh`` (deterministic,
seed-free), operates in the object's LOCAL space and preserves topology
(vertex and face order never change), so deformers stack safely::

    from modelforge.core.deform import bend, twist, spherify

    mesh = spherify(twist(bend(box(), axis='z', angle=120.0)),
                    factor=0.6)

Axis conventions: ``axis`` is the direction the deformation travels
along ('x', 'y' or 'z'); the remaining two axes are the in-plane axes
that get moved.  ``toward`` (bend/wave) must be perpendicular to
``axis``.  Regions default to the mesh bounding box along ``axis``, so
with no explicit ``origin``/``length`` a deformer spans the whole mesh.
"""

from math import cos, sin, radians, sqrt, pi, exp

__all__ = ['bend', 'twist', 'taper', 'stretch', 'bulge', 'wave',
           'spherify', 'shear', 'deform', 'DEFORMERS']

_AXES = {'x': 0, 'y': 1, 'z': 2}


def _mesh_from(mesh, verts):
    from .mesh import Mesh
    return Mesh([list(v) for v in verts],
                [list(f) for f in mesh.faces], name=mesh.name)


def _axis_indices(axis, toward):
    """Return (axial_index, in_plane_index, out_of_plane_index)."""
    axis = str(axis).lower()
    if axis not in _AXES:
        raise ValueError('axis must be x, y or z (got %r)' % (axis,))
    ai = _AXES[axis]
    if toward is not None:
        toward = str(toward).lower()
        if toward not in _AXES:
            raise ValueError('toward must be x, y or z (got %r)'
                             % (toward,))
        ti = _AXES[toward]
        if ti == ai:
            raise ValueError(
                'toward=%r must be perpendicular to axis=%r'
                % (toward, axis))
    else:
        ti = (ai + 1) % 3
    oi = ({0, 1, 2} - {ai, ti}).pop()
    return ai, ti, oi


def _region(mesh, ai, origin, length):
    """Resolve the (lo, length) span along the axial index."""
    lo = min(v[ai] for v in mesh.verts)
    hi = max(v[ai] for v in mesh.verts)
    if origin is not None:
        lo = float(origin)
    if length is None:
        length = hi - lo
    length = float(length)
    if abs(length) < 1e-9:
        length = 1e-9
    return lo, length


def _plane_center(mesh, ui, oi):
    us = [v[ui] for v in mesh.verts]
    os_ = [v[oi] for v in mesh.verts]
    return ((min(us) + max(us)) * 0.5, (min(os_) + max(os_)) * 0.5)


def _permute(v, ai, ui, oi):
    return v[ai], v[ui], v[oi]


def bend(mesh, axis='z', angle=90.0, toward='x', origin=None, length=None):
    """True arc bend: curve the mesh around a circle of curvature.

    ``angle`` is the total bend in degrees across the region (360 bends
    a cylinder into a torus).  The arc preserves axial arc length, so
    cross-sections stay perpendicular to the curve — the same deformers
    DCC tools expose.  ``toward`` picks which side the curve bends to.
    """
    ai, ui, oi = _axis_indices(axis, toward)
    lo, length = _region(mesh, ai, origin, length)
    theta = radians(float(angle))
    if abs(theta) < 1e-9:
        return _mesh_from(mesh, mesh.verts)
    radius = length / theta
    out = []
    for v in mesh.verts:
        a, u, o = _permute(v, ai, ui, oi)
        t = max(0.0, min(float(a) - lo, length))
        phi = t / radius          # one shared angle per cross-section
        r = radius - u            # fiber radius (cross-sections stay rigid)
        a2 = lo + r * sin(phi)
        u2 = radius - r * cos(phi)
        w = [0.0, 0.0, 0.0]
        w[ai] = a2
        w[ui] = u2
        w[oi] = o
        out.append(w)
    return _mesh_from(mesh, out)


def twist(mesh, axis='z', angle=180.0, origin=None, length=None):
    """Progressive twist: rotate cross-sections ``angle`` degrees in
    total across the region, around the axis through the in-plane
    center."""
    ai, ui, oi = _axis_indices(axis, None)
    lo, length = _region(mesh, ai, origin, length)
    uc, oc = _plane_center(mesh, ui, oi)
    theta = radians(float(angle))
    out = []
    for v in mesh.verts:
        a, u, o = _permute(v, ai, ui, oi)
        phi = theta * (float(a) - lo) / length
        ca, sa = cos(phi), sin(phi)
        du, do = u - uc, o - oc
        w = [0.0, 0.0, 0.0]
        w[ai] = a
        w[ui] = uc + du * ca - do * sa
        w[oi] = oc + du * sa + do * ca
        out.append(w)
    return _mesh_from(mesh, out)


def taper(mesh, axis='z', start=1.0, end=0.0, power=1.0, origin=None,
          length=None):
    """Scale the cross-sections from ``start`` to ``end`` (multipliers)
    along the axis; ``power`` shapes the falloff curve (>1 keeps the
    base thick longer)."""
    ai, ui, oi = _axis_indices(axis, None)
    lo, length = _region(mesh, ai, origin, length)
    uc, oc = _plane_center(mesh, ui, oi)
    s0, s1, pw = float(start), float(end), float(power)
    out = []
    for v in mesh.verts:
        a, u, o = _permute(v, ai, ui, oi)
        tn = max(0.0, min((float(a) - lo) / length, 1.0)) ** pw
        s = s0 + (s1 - s0) * tn
        w = [0.0, 0.0, 0.0]
        w[ai] = a
        w[ui] = uc + (u - uc) * s
        w[oi] = oc + (o - oc) * s
        out.append(w)
    return _mesh_from(mesh, out)


def stretch(mesh, axis='z', factor=2.0, keep_volume=True):
    """Stretch (or squash) along the axis.  With ``keep_volume=True``
    the thickness compensates by ``1/sqrt(factor)`` — the classic
    squash-and-stretch animation principle, which is what makes an
    icosphere read as a rubbery limb instead of a scaled ball."""
    ai, ui, oi = _axis_indices(axis, None)
    uc, oc = _plane_center(mesh, ui, oi)
    cs = [(min(v[i] for v in mesh.verts) + max(v[i] for v in mesh.verts))
          * 0.5 for i in range(3)]
    f = float(factor)
    if abs(f) < 1e-9:
        f = 1e-9
    t = 1.0 / sqrt(abs(f)) if keep_volume else 1.0
    out = []
    for v in mesh.verts:
        w = [0.0, 0.0, 0.0]
        for i in range(3):
            val = float(v[i])
            if i == ai:
                w[i] = cs[i] + (val - cs[i]) * f
            elif i in (ui, oi):
                w[i] = cs[i] + (val - cs[i]) * t
            else:
                w[i] = val
        out.append(w)
    return _mesh_from(mesh, out)


def bulge(mesh, axis='z', factor=1.4, at=0.5, radius=0.35, origin=None,
          length=None):
    """Gaussian bulge centered at ``at`` (0..1 along the region) with
    half-width ``radius``: muscles, bellies, cheeks, chests."""
    ai, ui, oi = _axis_indices(axis, None)
    lo, length = _region(mesh, ai, origin, length)
    uc, oc = _plane_center(mesh, ui, oi)
    f, c, w0 = float(factor), float(at), max(float(radius), 1e-6)
    out = []
    for v in mesh.verts:
        a, u, o = _permute(v, ai, ui, oi)
        tn = (float(a) - lo) / length
        s = 1.0 + (f - 1.0) * exp(-((tn - c) / w0) ** 2)
        w = [0.0, 0.0, 0.0]
        w[ai] = a
        w[ui] = uc + (u - uc) * s
        w[oi] = oc + (o - oc) * s
        out.append(w)
    return _mesh_from(mesh, out)


def wave(mesh, axis='z', amp=0.15, freq=3.0, phase=0.0, toward=None,
         origin=None, length=None):
    """Sine ripple perpendicular to the axis — flags, hair, tentacles,
    drapes.  ``freq`` is wave count across the region; ``phase`` in
    radians."""
    ai, ui, oi = _axis_indices(axis, toward)
    lo, length = _region(mesh, ai, origin, length)
    amp, freq, ph = float(amp), float(freq), float(phase)
    out = []
    for v in mesh.verts:
        a = float(v[ai])
        tn = (a - lo) / length
        w = [0.0, 0.0, 0.0]
        for i in range(3):
            w[i] = float(v[i])
        w[ui] += amp * sin(2.0 * pi * freq * tn + ph)
        out.append(w)
    return _mesh_from(mesh, out)


def spherify(mesh, factor=0.6):
    """Blend every vertex toward its spot on the enclosing sphere.
    ``factor=1`` fully rounds a cube into a ball; around 0.5 gives the
    soft, inflated look of stylized AI characters."""
    verts = mesh.verts
    if not verts:
        return _mesh_from(mesh, verts)
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    radius = 0.5 * max(hi[i] - lo[i] for i in range(3))
    f = max(0.0, min(float(factor), 1.0))
    out = []
    for v in verts:
        d = [float(v[i]) - center[i] for i in range(3)]
        dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if dist < 1e-9:
            out.append([float(v[0]), float(v[1]), float(v[2])])
            continue
        w = [center[i] + d[i] / dist * radius for i in range(3)]
        out.append([float(v[i]) + (w[i] - float(v[i])) * f
                    for i in range(3)])
    return _mesh_from(mesh, out)


def shear(mesh, axis='z', factor=0.5):
    """Skew the in-plane coordinates proportionally to the axial
    offset — cartoon lean, wind-blown trees, stylized poses."""
    ai, ui, oi = _axis_indices(axis, None)
    cs = [(min(v[i] for v in mesh.verts) + max(v[i] for v in mesh.verts))
          * 0.5 for i in range(3)]
    f = float(factor)
    out = []
    for v in mesh.verts:
        w = [0.0, 0.0, 0.0]
        for i in range(3):
            w[i] = float(v[i])
        w[ui] += f * (float(v[ai]) - cs[ai])
        out.append(w)
    return _mesh_from(mesh, out)


DEFORMERS = {
    'bend': bend, 'twist': twist, 'taper': taper, 'stretch': stretch,
    'bulge': bulge, 'wave': wave, 'spherify': spherify, 'shear': shear,
}


def deform(mesh, kind, **params):
    """Dispatch a deformer by name::

        deform(mesh, 'bend', axis='z', angle=120.0)
    """
    fn = DEFORMERS.get(str(kind).lower())
    if fn is None:
        raise ValueError('unknown deformer %r (choose from %s)'
                         % (kind, ', '.join(sorted(DEFORMERS))))
    return fn(mesh, **params)
