"""Assembled stylized human head built from ModelForge core primitives.

The head stands roughly two units tall: the neck rim sits at y=0.05 (the
"chin" baseline) and the crown of the hair reaches y~2.06.  The face looks
down +Z with the eyes anchored at (+-0.24, 1.12, 0.42).

Every primitive is explicitly re-centred on its bounding-box mid-point
before being placed, so the assembly is correct regardless of the exact
origin convention (centred vs. corner/base) used by the core builders.
The nose cone's apex direction is probed from its vertex distribution, and
discs/tori are rotated onto a +Z-facing axis by bounding-box probing.

Feature anchors exported here (``EYE_CENTERS``, ``MOUTH_CENTER``) are the
single source of truth shared with :mod:`modelforge.detail.sculpt`.
"""

import random
from math import pi

from modelforge.core import primitives
from modelforge.core.mesh import Mesh, merge_meshes

__all__ = ['make_head', 'add_face', 'EYE_CENTERS', 'MOUTH_CENTER']

# Canonical feature anchors.
EYE_CENTERS = ((-0.24, 1.12, 0.42), (0.24, 1.12, 0.42))
MOUTH_CENTER = (0.0, 0.80, 0.44)

_BROW_Y = 1.28
_BROW_Z = 0.50      # the literal 0.46 leaves the brow flush inside the skull
_LIP_Z = 0.47       # the literal 0.44 buries the lip rings inside the jaw
_IRIS_Z = 0.54      # the literal 0.52 hides the disc inside the 0.115 eyeball
_HAIRLINE_Y = 1.40  # fringe cut: front hair stops above the brows


def _bbox(mesh):
    """Return ((minx, miny, minz), (maxx, maxy, maxz)) for *mesh*."""
    bb = mesh.bounding_box()
    if len(bb) == 2 and len(bb[0]) == 3 and len(bb[1]) == 3:
        return tuple(bb[0]), tuple(bb[1])
    if len(bb) == 6:
        return tuple(bb[:3]), tuple(bb[3:])
    raise ValueError('unexpected bounding_box() shape: %r' % (bb,))


def _apply(mesh, method, *args):
    """Call a core Mesh mutator, tolerating in-place *and* returning styles."""
    result = getattr(mesh, method)(*args)
    return result if isinstance(result, Mesh) else mesh


def _centered(part):
    """Translate *part* so its bounding-box mid-point sits at the origin."""
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(part)
    part.translate(-(mnx + mxx) / 2.0, -(mny + mxy) / 2.0, -(mnz + mxz) / 2.0)
    return part


def _axis_to_z(part):
    """Rotate a disc/torus so its shortest (axial) bbox axis lies along Z.

    The core spec lays ``circle()`` flat in the XZ plane facing +Y; probing
    the bounding box makes the rotation robust even if that ever changes.
    """
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(part)
    thinnest = min(
        (('x', mxx - mnx), ('y', mxy - mny), ('z', mxz - mnz)),
        key=lambda item: item[1],
    )[0]
    if thinnest == 'y':
        _apply(part, 'rotate_x', pi / 2.0)
    elif thinnest == 'x':
        _apply(part, 'rotate_y', pi / 2.0)
    return part


def _cone_apex_up(cone_mesh):
    """Return True when the cone's apex (single polar vertex) points +Y.

    A cone has one vertex at the apex pole and ``seg`` (+1 cap centre) at
    the base pole, so counting near-extreme vertices identifies the apex.
    """
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(cone_mesh)
    tol = max(1e-9, (mxy - mny) * 1e-4)
    near_max = sum(1 for v in cone_mesh.verts if v[1] >= mxy - tol)
    near_min = sum(1 for v in cone_mesh.verts if v[1] <= mny + tol)
    return near_max <= near_min


def _mesh_from(verts, faces):
    """Build a fresh Mesh, copying every vert/face into new list objects."""
    return Mesh([list(v) for v in verts], [list(f) for f in faces])


def _hair_cap():
    """Hair shell: open underside (per spec) plus a front fringe cut.

    Faces whose normal points downward (normal.y < -0.2) are removed to make
    the cap; additionally, lower-front faces (normal.z > 0.4 below the
    hairline) are removed so the brows and eyes stay visible.
    """
    cap = _centered(primitives.sphere(r=0.64, seg=24, rings=14))
    _apply(cap, 'scale', 1.02, 1.0, 0.95)
    cap.translate(0.0, 1.42, -0.02)
    normals = cap.face_normals()
    kept = []
    for i, normal in enumerate(normals):
        if normal[1] < -0.2:
            continue  # spec: drop the underside -> open cap
        face = cap.faces[i]
        centre_y = sum(cap.verts[vi][1] for vi in face) / float(len(face))
        if normal[2] > 0.4 and centre_y < _HAIRLINE_Y:
            continue  # fringe: keep brows and eyes visible
        kept.append(face)
    used = sorted({vi for face in kept for vi in face})
    remap = {old: new for new, old in enumerate(used)}
    verts = [cap.verts[i] for i in used]
    faces = [[remap[vi] for vi in face] for face in kept]
    return _mesh_from(verts, faces)


def make_head(style='stylized', seed=0):
    """Assemble a stylized head (~2 units tall) and return the merged Mesh.

    The chin/neck baseline lands at y~0.05 and the hair crown at y~2.06;
    after merging, vertices are welded (eps=1e-3) and the surface is
    smoothed once.  Being an assembly of overlapping primitives, the result
    is not guaranteed manifold.

    style:
        Only ``'stylized'`` is currently implemented; anything else raises
        ``ValueError``.
    seed:
        Seeds deterministic micro-variation of the secondary features (brow
        tilt, ear size).  Primary anchors (eyes, mouth, nose) never move.
    """
    if style != 'stylized':
        raise ValueError("unsupported head style %r; expected 'stylized'" % (style,))
    rng = random.Random(seed)
    parts = []

    # cranium --------------------------------------------------------------
    cranium = _centered(primitives.sphere(r=0.62, seg=32, rings=20))
    _apply(cranium, 'scale', 1.0, 1.05, 0.92)
    cranium.translate(0.0, 1.38, 0.0)
    parts.append(cranium)

    # jaw ------------------------------------------------------------------
    jaw = _centered(primitives.sphere(r=0.48, seg=24, rings=16))
    _apply(jaw, 'scale', 0.95, 0.72, 0.85)
    jaw.translate(0.0, 0.78, 0.06)
    parts.append(jaw)

    # neck: rim lands at y=0.05 whatever origin convention the core uses ----
    neck = _centered(primitives.cylinder(r=0.28, h=0.5, seg=16))
    neck.translate(0.0, 0.30, -0.08)
    parts.append(neck)

    # nose: cone with the tip along +Z, base embedded in the face ----------
    nose = _centered(primitives.cone(r=0.09, h=0.28, seg=12))
    _apply(nose, 'rotate_x', pi / 2.0 if _cone_apex_up(nose) else -pi / 2.0)
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(nose)
    nose.translate(0.0, 1.02, 0.42 - mnz)  # base ring at z=0.42, tip at 0.70
    parts.append(nose)

    # eyes + irises ----------------------------------------------------------
    for sx in (-1.0, 1.0):
        eyeball = _centered(primitives.sphere(r=0.115, seg=16, rings=10))
        eyeball.translate(sx * 0.24, 1.12, 0.42)
        parts.append(eyeball)
        iris = _centered(primitives.circle(r=0.05, seg=12))
        _axis_to_z(iris)  # core spec: circle lies in XZ facing +Y
        iris.translate(sx * 0.24, 1.12, _IRIS_Z)
        parts.append(iris)

    # brows ------------------------------------------------------------------
    tilt = rng.uniform(0.13, 0.17)
    for sx in (-1.0, 1.0):
        brow = _centered(primitives.cube(0.26))
        _apply(brow, 'scale', 1.0, 0.18, 0.30)
        _apply(brow, 'rotate_z', -sx * tilt)  # mirrored outward arch
        brow.translate(sx * 0.24, _BROW_Y, _BROW_Z)
        parts.append(brow)

    # lips: two flattened tori facing +Z --------------------------------------
    for R, tube, seg1, seg2, sy, sz, y in (
            (0.15, 0.04, 20, 8, 0.5, 0.6, 0.82),
            (0.12, 0.035, 18, 8, 0.45, 0.55, 0.76)):
        lip = _centered(primitives.torus(R, tube, seg1, seg2))
        _axis_to_z(lip)
        _apply(lip, 'scale', 1.0, sy, sz)
        lip.translate(0.0, y, _LIP_Z)
        parts.append(lip)

    # ears --------------------------------------------------------------------
    ear_scale = rng.uniform(0.95, 1.05)
    for sx in (-1.0, 1.0):
        ear = _centered(primitives.sphere(r=0.11, seg=12, rings=8))
        _apply(ear, 'scale', 0.5 * ear_scale, 1.0, 0.7)
        ear.translate(sx * 0.58, 1.02, -0.02)
        parts.append(ear)

    # hair --------------------------------------------------------------------
    parts.append(_hair_cap())

    head = merge_meshes(parts)
    _apply(head, 'merge_vertices', 1e-3)
    _apply(head, 'smooth', 1, 0.2)
    return head


def add_face(head_mesh, eye_color=None):
    """Fine-tune pass over an assembled head, in place; returns *head_mesh*.

    Vertices within radius 0.35 of each eye anchor (:data:`EYE_CENTERS`) are
    scaled by 1.05 about that anchor, gently enlarging the eye region for a
    more expressive face.

    eye_color:
        Reserved for a future material/texture assignment pass.  The Mesh
        API carries no per-vertex colour data, so today it does not alter
        geometry; it is validated (``'#rrggbb'``) to keep the call
        signature stable and surface typos early.
    """
    if eye_color is not None:
        if not (isinstance(eye_color, str) and eye_color.startswith('#')
                and len(eye_color) == 7):
            raise ValueError("eye_color must be a '#rrggbb' string")
    radius_sq = 0.35 * 0.35
    for cx, cy, cz in EYE_CENTERS:
        verts = head_mesh.verts
        for i in range(len(verts)):
            vx, vy, vz = verts[i][0], verts[i][1], verts[i][2]
            dx = vx - cx
            dy = vy - cy
            dz = vz - cz
            if dx * dx + dy * dy + dz * dz <= radius_sq:
                verts[i] = [cx + dx * 1.05, cy + dy * 1.05, cz + dz * 1.05]
    return head_mesh
