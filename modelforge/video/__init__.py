"""ModelForge video package: keyframe animation, MP4/PPM output, and
Remotion bundle scaffolding.

Public API::

    from modelforge.video import (Animation, Track, MP4Writer, jpeg_encode,
                                  FallbackFramesWriter, VideoRenderer,
                                  remotion_bundle)
"""

from .animation import Animation, Track
from .mp4 import MP4Writer, jpeg_encode, FallbackFramesWriter, HAS_PIL
from .pipeline import VideoRenderer
from .remotion import remotion_bundle

__all__ = ['Animation', 'Track', 'MP4Writer', 'jpeg_encode',
           'FallbackFramesWriter', 'HAS_PIL', 'VideoRenderer',
           'remotion_bundle']
