"""MP4 video example.

Animates a cube on a circular orbit with a keyframe Animation, renders the
full timeline to a pure-Python MJPEG MP4 (needs Pillow), and also writes a
Remotion bundle for the React/Remotion render pipeline.

Run from the repository root:

    python3 examples/example_video.py
"""


import os as _os, sys as _sys
if __package__ is None and 'modelforge' not in _sys.modules:
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import math
import os

import modelforge

os.makedirs('out', exist_ok=True)

# Scene: one cube.
b = modelforge.new_scene()
cube = b.add_cube('Cube', size=1.0, color='#1f6feb', location=(3, 0.5, 0))

# Animation: 3 seconds at 30 fps.
anim = modelforge.video.Animation(duration=3.0, fps=30)

# Orbit keyframes: the cube circles the origin at radius 3, height 0.5.
ts = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
orbit_keys = [
    (t, 3.0 * math.cos(2 * math.pi * t / 3.0), 0.5, 3.0 * math.sin(2 * math.pi * t / 3.0))
    for t in ts
]
# Spin keyframes (radians): a growing yaw rotation over the same timeline.
spin_keys = [(t, 0.0, t * 2.0, 0.0) for t in ts]

anim.track('Cube').move(orbit_keys).rotate(spin_keys)

# Render every frame to MP4 (Pillow) or PPM frames + render.sh fallback.
renderer = modelforge.video.VideoRenderer(b.scene, anim, fps=30, width=640, height=360)
out = renderer.render('out/intro.mp4')
print('MP4 written to:', out)

# Also emit a Remotion bundle: a ready-to-run React project for the same video.
bundle_dir = modelforge.video.remotion_bundle(b.scene, anim, 'out/remotion_bundle')
print('Remotion bundle written to:', bundle_dir)
print('To render with Remotion: cd out/remotion_bundle && npm install && npm run render')
