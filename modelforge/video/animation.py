"""Keyframe animation for ModelForge video rendering.

Pure standard library.  An :class:`Animation` owns named :class:`Track`
objects (one per animated scene object).  Each track stores sorted
keyframe lists for position, rotation and scale.  ``Animation.evaluate``
writes interpolated values back onto the matching objects of a
:class:`modelforge.core.scene.Scene`.
"""

__all__ = ['Animation', 'Track', 'iter_scene_objects']


def iter_scene_objects(scene):
    """Yield ``(name, object)`` pairs for the objects of *scene*.

    Tolerates several scene layouts: ``scene.objects`` as a dict mapping
    name -> Object (the documented core contract), a list/tuple of
    objects carrying a ``name`` attribute, or dicts whose values are
    lists of objects.  Returns an empty iterator for ``None``/unknown
    layouts.
    """
    objs = None
    for attr in ('objects', 'objs', 'children'):
        value = getattr(scene, attr, None)
        if value:
            objs = value
            break
    if objs is None:
        return []
    pairs = []
    if isinstance(objs, dict):
        items = list(objs.items())
        for key, value in items:
            if isinstance(value, (list, tuple)):
                for sub in value:
                    pairs.append((getattr(sub, 'name', key), sub))
            else:
                pairs.append((getattr(value, 'name', key), value))
    elif isinstance(objs, (list, tuple)):
        for obj in objs:
            pairs.append((getattr(obj, 'name', None), obj))
    return pairs


def _normalize_keys(keys):
    """Validate and sort keyframe tuples ``(time, x, y, z)``."""
    out = []
    for key in keys:
        try:
            t = float(key[0])
            values = tuple(float(v) for v in key[1:])
        except (TypeError, ValueError):
            raise ValueError('keyframe must be (time, x, y, z), got %r' % (key,))
        if len(values) != 3:
            raise ValueError('keyframe must be (time, x, y, z), got %r' % (key,))
        out.append((t,) + values)
    out.sort(key=lambda item: item[0])
    return out


def _smoothstep(u):
    """Classic smoothstep easing: 3u^2 - 2u^3."""
    return u * u * (3.0 - 2.0 * u)


def _interp(keys, t, smooth):
    """Linearly interpolate a key list at time *t*; returns 3-tuple."""
    if not keys:
        return None
    if t <= keys[0][0]:
        return (keys[0][1], keys[0][2], keys[0][3])
    if t >= keys[-1][0]:
        return (keys[-1][1], keys[-1][2], keys[-1][3])
    for idx in range(len(keys) - 1):
        k0 = keys[idx]
        k1 = keys[idx + 1]
        if k0[0] <= t <= k1[0]:
            span = k1[0] - k0[0]
            u = 0.0 if span <= 0.0 else (t - k0[0]) / span
            if smooth:
                u = _smoothstep(u)
            return tuple(a + (b - a) * u for a, b in zip(k0[1:], k1[1:]))
    return (keys[-1][1], keys[-1][2], keys[-1][3])


def _assign_vec3(obj, value, attr_names):
    """Set the first writable attribute of *obj* from *attr_names*."""
    vec = (float(value[0]), float(value[1]), float(value[2]))
    for name in attr_names:
        try:
            setattr(obj, name, vec)
            return True
        except Exception:
            continue
    return False


class Track(object):
    """Keyframe track for a single scene object (fluent API).

    Keys are ``(time, x, y, z)`` tuples; rotation keys are radians.
    ``move``/``rotate``/``scale`` replace that channel's keys, keep them
    sorted by time, and return *self* for chaining.
    """

    def __init__(self, object_name):
        self.object_name = str(object_name)
        self.position_keys = []
        self.rotation_keys = []
        self.scale_keys = []

    def move(self, keys):
        """Set position keyframes ``[(t, x, y, z), ...]``."""
        self.position_keys = _normalize_keys(keys)
        return self

    def rotate(self, keys):
        """Set rotation keyframes ``[(t, rx, ry, rz), ...]`` (radians)."""
        self.rotation_keys = _normalize_keys(keys)
        return self

    def scale(self, keys):
        """Set scale keyframes ``[(t, sx, sy, sz), ...]``."""
        self.scale_keys = _normalize_keys(keys)
        return self


class Animation(object):
    """A named-track keyframe animation evaluated against a core Scene.

    ``duration`` is seconds, ``fps`` frames per second, ``ease`` is
    ``'linear'`` or ``'smooth'`` (smoothstep), ``loop`` wraps time
    modulo the duration instead of clamping.
    """

    VALID_EASE = ('linear', 'smooth')

    def __init__(self, duration=5.0, fps=30, ease='linear', loop=False):
        if float(duration) < 0:
            raise ValueError('duration must be >= 0, got %r' % (duration,))
        if int(fps) <= 0:
            raise ValueError('fps must be > 0, got %r' % (fps,))
        if ease not in self.VALID_EASE:
            raise ValueError("ease must be one of %r, got %r"
                             % (self.VALID_EASE, ease))
        self.duration = float(duration)
        self.fps = int(fps)
        self.ease = ease
        self.loop = bool(loop)
        self.tracks = {}

    def track(self, object_name):
        """Get (or create) the :class:`Track` for *object_name*."""
        name = str(object_name)
        if name not in self.tracks:
            self.tracks[name] = Track(name)
        return self.tracks[name]

    @property
    def duration_frames(self):
        """Total frame count ``int(duration * fps)``."""
        return int(self.duration * self.fps)

    def evaluate(self, t, scene):
        """Sample the animation at time *t* and write poses into *scene*.

        Time is wrapped modulo the duration when ``loop`` is set and then
        clamped to ``[0, duration]``.  Objects tracked by the animation
        but missing from the scene are skipped; channels without keys
        leave the object untouched.  Returns the clamped time.
        """
        t = float(t)
        if self.loop and self.duration > 0.0:
            t = t % self.duration
        t = max(0.0, min(t, self.duration))
        smooth = (self.ease == 'smooth')
        lookup = {}
        for name, obj in iter_scene_objects(scene):
            if name is not None and name not in lookup:
                lookup[name] = obj
        for name, track in self.tracks.items():
            obj = lookup.get(name)
            if obj is None:
                continue
            if track.position_keys:
                _assign_vec3(obj, _interp(track.position_keys, t, smooth),
                             ('location', 'position'))
            if track.rotation_keys:
                _assign_vec3(obj, _interp(track.rotation_keys, t, smooth),
                             ('rotation', 'rot'))
            if track.scale_keys:
                _assign_vec3(obj, _interp(track.scale_keys, t, smooth),
                             ('scale', 'scaling'))
        return t
