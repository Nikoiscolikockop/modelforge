"""High-level video rendering pipeline for ModelForge.

Renders an animated :class:`modelforge.core.scene.Scene` frame by frame
via :func:`modelforge.render.renderer.render_to_rgb_array` and
assembles the result into an MP4 (Pillow available) or a PPM frame
folder with an ffmpeg script (fallback).
"""

import os

try:
    from modelforge.render.renderer import render, render_to_rgb_array
    _HAS_RENDERER = True
except ImportError:  # core renderer still being written / unavailable
    render = None
    render_to_rgb_array = None
    _HAS_RENDERER = False

from .animation import Animation, iter_scene_objects
from .mp4 import FallbackFramesWriter, MP4Writer, HAS_PIL

__all__ = ['VideoRenderer', 'build_default_animation', 'HAS_PIL']

DEFAULT_BG = (24, 26, 34)


def build_default_animation(scene, fps=30, duration=2.0):
    """Build a subtle default animation when none is supplied.

    Rotates the first scene object gently out-and-back about the Y axis
    over *duration* seconds (camera-less, works on any scene).  Returns
    an :class:`Animation` even for an empty scene.
    """
    anim = Animation(duration=duration, fps=fps, ease='smooth', loop=False)
    objects = iter_scene_objects(scene)
    if objects:
        name = objects[0][0]
        if name is not None:
            sway = 0.5235987755982988  # ~30 degrees in radians
            anim.track(name).rotate([
                (0.0, 0.0, 0.0, 0.0),
                (duration * 0.5, 0.0, sway, 0.0),
                (duration, 0.0, 0.0, 0.0),
            ])
    return anim


class VideoRenderer(object):
    """Render *scene* (optionally animated) into a video artifact.

    ``render()`` produces an MP4 when Pillow is installed (JPEG frames
    muxed by :class:`~modelforge.video.mp4.MP4Writer`); otherwise it
    falls back to a PPM frame directory plus ``render.sh``.
    ``render_frames_dir()`` always produces the PPM folder variant.
    """

    def __init__(self, scene, animation=None, fps=30, width=960, height=540,
                 bg=DEFAULT_BG, mode='shaded'):
        if int(fps) <= 0:
            raise ValueError('fps must be > 0, got %r' % (fps,))
        self.scene = scene
        self.animation = animation
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.bg = tuple(bg)
        self.mode = str(mode)

    # -- internals ---------------------------------------------------------

    def _require_renderer(self):
        if not _HAS_RENDERER:
            raise RuntimeError(
                'modelforge.render.renderer is unavailable; the core render '
                'engine must be present to render video frames.')
        if render_to_rgb_array is None:
            raise RuntimeError('render_to_rgb_array is unavailable')

    def _animation_or_default(self):
        if self.animation is None:
            self.animation = build_default_animation(self.scene, self.fps)
        return self.animation

    def _frame_count(self, animation):
        if animation is not None:
            return max(1, animation.duration_frames)
        return 30

    def _render_pass(self, writer, add_frame, animation=None):
        """Common per-frame loop; returns the writer after closing."""
        self._require_renderer()
        anim = animation if animation is not None else self._animation_or_default()
        frames = self._frame_count(anim)
        for i in range(frames):
            t = i / float(self.fps)
            if anim is not None:
                anim.evaluate(t, self.scene)
            rgb, w, h = render_to_rgb_array(self.scene, self.width,
                                            self.height, self.bg, self.mode)
            add_frame(writer, rgb, w, h)
        return writer.close()

    # -- public API ---------------------------------------------------------

    def render(self, out='out.mp4', quality=88):
        """Render every animation frame and assemble *out*.

        Returns the artifact path: the MP4 file when Pillow is available,
        otherwise the fallback frames directory.
        """
        if HAS_PIL:
            mp4_path = str(out)
            writer = MP4Writer(mp4_path, fps=self.fps, width=self.width,
                               height=self.height)

            def add(writer_, rgb, w, h):
                from .mp4 import jpeg_encode
                writer_.add_jpeg_frame(jpeg_encode(rgb, w, h, quality))

            return self._render_pass(writer, add)
        base = os.path.splitext(str(out))[0]
        fallback_dir = base + '_frames'
        writer = FallbackFramesWriter(fallback_dir, fps=self.fps)

        def add_ppm(writer_, rgb, w, h):
            writer_.add_ppm_frame(rgb, w, h)

        return self._render_pass(writer, add_ppm)

    def render_frames_dir(self, out_dir):
        """Render all frames as PPM files plus ``render.sh`` into *out_dir*.

        Requires no Pillow.  Returns the directory path.
        """
        writer = FallbackFramesWriter(str(out_dir), fps=self.fps)

        def add_ppm(writer_, rgb, w, h):
            writer_.add_ppm_frame(rgb, w, h)

        return self._render_pass(writer, add_ppm)
