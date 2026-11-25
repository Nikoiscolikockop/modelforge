"""Video output: render scenes to PNG frame sequences ("Hyperframes"),
then encode MP4 (ffmpeg), GIF, or emit a ready-to-render Remotion project.

Quick use::

    import modelforge as mf

    scene = mf.Scene()
    gear = scene.add_cylinder("Gear", vertices=16)
    anim = mf.video.Animator(scene, frames=120, fps=30)
    anim.spin("Gear", axis="z", turns=2.0)
    anim.orbit_camera(elev=18)
    anim.render("gear.mp4", size=(1280, 720))

Convenience one-liners::

    mf.video.turntable(scene, "spin.mp4", frames=90, fps=30)
    mf.video.export_remotion("frames/", "remotion_project/")  # npm render → MP4

The frame directory written by every renderer is a *Hyperframes* bundle:
``frame_0001.png ...`` plus a ``.hyperframes.json`` manifest (fps, size,
duration, generator) that the MP4 encoder, the GIF encoder, the Remotion
emitter and any external pipeline all consume.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .render.raster import render_meshes
from .render.snapshot import snapshot_to_parts

__all__ = ["Animator", "render_frames", "frames_to_mp4", "frames_to_gif",
           "export_remotion", "turntable", "orbit", "flythrough",
           "write_manifest", "read_manifest", "ffmpeg_available"]


# ---------------------------------------------------------------- helpers ----

def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def write_manifest(frames_dir: str, fps: int, width: int, height: int,
                   meta: Optional[dict] = None) -> str:
    n = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    man = {
        "format": "modelforge-hyperframes/1",
        "generator": "modelforge",
        "fps": int(fps),
        "width": int(width),
        "height": int(height),
        "frames": n,
        "duration_s": round(n / max(fps, 1), 3),
        "first_frame": "frame_%04d.png",
        "meta": meta or {},
    }
    path = os.path.join(frames_dir, ".hyperframes.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1)
    return path


def read_manifest(frames_dir: str) -> dict:
    with open(os.path.join(frames_dir, ".hyperframes.json"), "r",
              encoding="utf-8") as fh:
        return json.load(fh)


def _save_frame(img: np.ndarray, path: str) -> None:
    from PIL import Image

    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)


def render_frames(scene, frames_dir: str, frames: int = 90, fps: int = 30,
                  size: Tuple[int, int] = (1280, 720),
                  camera: Optional[Callable[[float], dict]] = None,
                  animate: Optional[Callable[[float], None]] = None,
                  floor_grid: bool = True) -> str:
    """Render the scene to ``frames/frame_0001.png``... + hyperframes manifest.

    ``camera(t)`` returns ``{"eye": (x,y,z), "target": (x,y,z)}`` or
    ``{"direction": (x,y,z)}`` (auto-fitted) for frame time ``t`` in [0, 1].
    ``animate(t)`` may reposition objects before each frame.
    """
    os.makedirs(frames_dir, exist_ok=True)
    base = {name: obj.matrix.copy() for name, obj in scene.objects.items()}
    parts0 = None
    for i in range(frames):
        t = i / max(frames - 1, 1)
        if animate is not None:
            animate(t)
        spec = camera(t) if camera else {"direction": (1.0, -1.0, 0.8)}
        kw = dict(size=size, floor_grid=floor_grid)
        if "eye" in spec:
            kw["eye"] = spec["eye"]
        if "target" in spec:
            kw["target"] = spec["target"]
        if "direction" in spec:
            kw["direction"] = spec["direction"]
        img = render_meshes(snapshot_to_parts(scene), **kw)
        _save_frame(img, os.path.join(frames_dir, f"frame_{i + 1:04d}.png"))
        parts0 = img
    w, h = (parts0.shape[1], parts0.shape[0]) if parts0 is not None else size
    write_manifest(frames_dir, fps, w, h)
    return frames_dir


# ---------------------------------------------------------------- encoding ----

def frames_to_mp4(frames_dir: str, out_path: str, fps: int = 30,
                  quality: int = 18) -> str:
    """Encode a frame directory to MP4 (H.264, yuv420p) with ffmpeg."""
    if not ffmpeg_available():
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it (https://ffmpeg.org) or "
            "`pip install imageio-ffmpeg` and re-run, or use frames_to_gif().")
    pat = os.path.join(frames_dir, "frame_%04d.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", pat, "-c:v", "libx264", "-preset", "medium",
           "-crf", str(int(quality)), "-pix_fmt", "yuv420p", out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr[:500]}")
    return out_path


def frames_to_gif(frames_dir: str, out_path: str, fps: int = 30,
                  width: int = 480) -> str:
    """Encode a frame directory to an animated GIF (Pillow, no ffmpeg needed)."""
    from PIL import Image

    names = sorted(f for f in os.listdir(frames_dir)
                   if f.startswith("frame_") and f.endswith(".png"))
    if not names:
        raise ValueError(f"no frames in {frames_dir}")
    imgs = []
    for n in names:
        im = Image.open(os.path.join(frames_dir, n)).convert("RGB")
        if im.width > width:
            im = im.resize((width, max(1, round(im.height * width / im.width))),
                           Image.LANCZOS)
        imgs.append(im)
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / max(fps, 1)), loop=0, optimize=True)
    return out_path


# ---------------------------------------------------------------- Remotion ----

_REMOTION_PACKAGE = {
    "name": "modelforge-video",
    "version": "1.0.0",
    "private": True,
    "scripts": {"render": "remotion render src/index.ts MFMain out/video.mp4"},
    "dependencies": {"@remotion/cli": "^4.0.0", "react": "^18.2.0",
                     "react-dom": "^18.2.0"},
    "devDependencies": {"typescript": "^5.0.0", "@types/react": "^18.0.0"},
}


def export_remotion(frames_dir: str, project_dir: str,
                    title: Optional[str] = None, subtitle: Optional[str] = None,
                    fps: Optional[int] = None,
                    copy_frames: bool = True) -> str:
    """Emit a complete Remotion (React) project that renders the frames to MP4.

    Usage after this call::

        cd <project_dir> && npm install
        npx remotion render src/index.ts MFMain out/video.mp4
    """
    man = read_manifest(frames_dir)
    fps = fps or int(man["fps"])
    w, h, n = int(man["width"]), int(man["height"]), int(man["frames"])
    os.makedirs(os.path.join(project_dir, "src"), exist_ok=True)
    if copy_frames:
        fdst = os.path.join(project_dir, "public", "frames")
        os.makedirs(fdst, exist_ok=True)
        for f in os.listdir(frames_dir):
            if f.endswith(".png"):
                shutil.copy2(os.path.join(frames_dir, f), os.path.join(fdst, f))

    (package_json,) = (_REMOTION_PACKAGE,)
    with open(os.path.join(project_dir, "package.json"), "w") as fh:
        json.dump(package_json, fh, indent=2)
    with open(os.path.join(project_dir, "tsconfig.json"), "w") as fh:
        fh.write('{\n  "compilerOptions": {"target": "ES2018", "module": "ESNext",'
                 '\n    "jsx": "react-jsx", "moduleResolution": "node",'
                 ' "strict": true, "esModuleInterop": true, "skipLibCheck": true},\n'
                 '  "include": ["src"]\n}\n')
    with open(os.path.join(project_dir, "remotion.config.ts"), "w") as fh:
        fh.write('import {Config} from "@remotion/cli/config";\n'
                 'Config.setVideoImageFormat("jpeg");\n'
                 'Config.setOverwriteOutput(true);\n')
    with open(os.path.join(project_dir, "src", "index.ts"), "w") as fh:
        fh.write('import {registerRoot} from "remotion";\n'
                 'import {MFRoot} from "./Root";\n\nregisterRoot(MFRoot);\n')
    title_js = json.dumps(title or "")
    subtitle_js = json.dumps(subtitle or "")
    with open(os.path.join(project_dir, "src", "Root.tsx"), "w") as fh:
        fh.write(
            'import React from "react";\n'
            'import {Composition} from "remotion";\n'
            'import {MFComposition} from "./MFComposition";\n\n'
            'export const MFRoot: React.FC = () => (\n'
            f'  <Composition id="MFMain" durationInFrames={n} fps={fps}'
            f' width={w} height={h}\n'
            '    defaultProps={{title: %s, subtitle: %s}}\n'
            '    component={MFComposition} />\n'
            ');' % (title_js, subtitle_js))
    with open(os.path.join(project_dir, "src", "MFComposition.tsx"), "w") as fh:
        fh.write(
            'import React from "react";\n'
            'import {AbsoluteFill, Img, staticFile, useCurrentFrame,\n'
            '  interpolate, Easing} from "remotion";\n\n'
            'export const MFComposition: React.FC<{title: string; subtitle: string}>'
            ' = ({title, subtitle}) => {\n'
            '  const frame = useCurrentFrame();\n'
            '  const fade = interpolate(frame, [0, 12, %d - 12, %d],\n'
            '    [0, 1, 1, 0], {easing: Easing.out(Easing.ease),\n'
            '     extrapolateLeft: "clamp", extrapolateRight: "clamp"});\n'
            '  return (\n'
            '    <AbsoluteFill style={{opacity: fade}}>\n'
            '      <Img src={staticFile(`frames/frame_${String(frame + 1)'
            '.padStart(4, "0")}.png`)} width="100%%" />\n'
            '      {title ? (\n'
            '        <div style={{position: "absolute", left: 48, bottom: 56,\n'
            '          fontFamily: "Inter, Arial, sans-serif", fontWeight: 800,\n'
            '          fontSize: Math.round(%d * 0.055), color: "white",\n'
            '          textShadow: "0 2px 12px rgba(0,0,0,0.6)"}}>{title}</div>\n'
            '      ) : null}\n'
            '      {subtitle ? (\n'
            '        <div style={{position: "absolute", left: 48, bottom: 24,\n'
            '          fontFamily: "Inter, Arial, sans-serif", fontSize:'
            ' Math.round(%d * 0.028), color: "rgba(255,255,255,0.8)",\n'
            '          textShadow: "0 1px 8px rgba(0,0,0,0.6)"}}>{subtitle}</div>\n'
            '      ) : null}\n'
            '    </AbsoluteFill>\n'
            '  );\n'
            '};\n' % (n, n, h, h))
    with open(os.path.join(project_dir, "README.md"), "w") as fh:
        fh.write(f'# ModelForge → Remotion video ({w}x{h} @ {fps}fps, {n} frames)\n\n'
                 '```bash\nnpm install\n'
                 'npx remotion render src/index.ts MFMain out/video.mp4\n```\n\n'
                 'Customize the title/subtitle via `defaultProps` in `src/Root.tsx`\n'
                 'or pass props at render time: '
                 '`--props=\'{"title":"My render"}\'`.\n')
    return project_dir


# ---------------------------------------------------------------- Animator ----

class Animator:
    """Per-frame object animation + camera path, rendered to a video.

    Object transforms are applied around the object's own bounding-box center
    (or a custom origin), on top of the matrix the object had when the
    Animator was created.
    """

    def __init__(self, scene, frames: int = 90, fps: int = 30) -> None:
        self.scene = scene
        self.frames = int(frames)
        self.fps = int(fps)
        self._base = {n: o.matrix.copy() for n, o in scene.objects.items()}
        self._anims: List[Callable] = []
        self._cam: Optional[Callable[[float], dict]] = None

    # -- object animation -------------------------------------------------------

    def spin(self, name: str, axis: str = "z", turns: float = 1.0) -> "Animator":
        a = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis.lower()]

        def apply(t: float) -> None:
            obj = self.scene.objects[name]
            ang = math.radians(360.0 * turns * t)
            R = _axis_rot(a, ang)
            c0 = _center_of_matrix(self._base[name], obj.mesh)
            T = _translate(c0) @ R @ _translate(-c0)
            obj.matrix = T @ self._base[name]

        self._anims.append(apply)
        return self

    def bob(self, name: str, height: float = 0.2, cycles: float = 2.0) -> "Animator":
        def apply(t: float) -> None:
            obj = self.scene.objects[name]
            dz = height * math.sin(2 * math.pi * cycles * t)
            obj.matrix = _translate((0, 0, dz)) @ self._base[name]

        self._anims.append(apply)
        return self

    def slide(self, name: str, offset: Sequence[float]) -> "Animator":
        off = np.asarray(offset, dtype=np.float64)

        def apply(t: float) -> None:
            obj = self.scene.objects[name]
            obj.matrix = _translate(off * t) @ self._base[name]

        self._anims.append(apply)
        return self

    def custom(self, fn: Callable[[float], None]) -> "Animator":
        """``fn(t)`` with ``t`` in [0, 1]; move objects freely each frame."""
        self._anims.append(fn)
        return self

    # -- camera -----------------------------------------------------------------

    def orbit_camera(self, az: Tuple[float, float] = (0.0, 360.0),
                     elev: Tuple[float, float] = (20.0, 20.0),
                     zoom: Tuple[float, float] = (1.0, 1.0),
                     target: Sequence[float] = (0, 0, 0.6)) -> "Animator":
        def cam(t: float) -> dict:
            azim = math.radians(az[0] + (az[1] - az[0]) * t)
            el = math.radians(elev[0] + (elev[1] - elev[0]) * t)
            z = zoom[0] + (zoom[1] - zoom[0]) * t
            r = 8.0 * z
            tgt = np.asarray(target, dtype=np.float64)
            eye = tgt + r * np.array([math.cos(azim) * math.cos(el),
                                      math.sin(azim) * math.cos(el),
                                      math.sin(el)])
            return {"eye": eye, "target": tgt}

        self._cam = cam
        return self

    def camera_track(self, fn: Callable[[float], dict]) -> "Animator":
        """``fn(t) -> {"eye":..., "target":...}`` or ``{"direction":...}``."""
        self._cam = fn
        return self

    # -- render -------------------------------------------------------------------

    def render(self, out_path: str, size: Tuple[int, int] = (1280, 720),
               floor_grid: bool = True, also_gif: bool = False) -> Dict[str, str]:
        frames_dir = os.path.splitext(out_path)[0] + "_frames"
        base = self._base

        # reset every object each frame, then run the animation callbacks
        def animate(t: float) -> None:
            for n, o in self.scene.objects.items():
                o.matrix = base[n]
            for fn in self._anims:
                fn(t)

        render_frames(self.scene, frames_dir, frames=self.frames, fps=self.fps,
                      size=size, camera=self._cam, animate=animate,
                      floor_grid=floor_grid)
        out = {}
        if ffmpeg_available():
            out["mp4"] = frames_to_mp4(frames_dir, out_path, fps=self.fps)
        else:
            gif = frames_to_gif(frames_dir,
                                os.path.splitext(out_path)[0] + ".gif",
                                fps=self.fps)
            out["gif"] = gif
        if also_gif:
            out["gif"] = frames_to_gif(frames_dir,
                                       os.path.splitext(out_path)[0] + ".gif",
                                       fps=self.fps)
        out["frames"] = frames_dir
        return out


# ---------------------------------------------------------------- camera math ----

def _translate(v: Sequence[float]) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M


def _axis_rot(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _center_of_matrix(base: np.ndarray, mesh) -> np.ndarray:
    from .mathutils import transform_points

    pos = transform_points(base, mesh.positions)
    return (pos.min(axis=0) + pos.max(axis=0)) / 2


# ------------------------------------------------------------ one-liners ----

def turntable(scene, out_path: str, frames: int = 90, fps: int = 30,
              size: Tuple[int, int] = (1280, 720), elev: float = 20.0,
              floor_grid: bool = True) -> Dict[str, str]:
    """Full 360° spin of the camera around the scene, encoded to MP4."""
    anim = Animator(scene, frames=frames, fps=fps)
    anim.orbit_camera(az=(0, 360), elev=(elev, elev), target=_scene_target(scene))
    return anim.render(out_path, size=size, floor_grid=floor_grid)


def orbit(scene, out_path: str, frames: int = 120, fps: int = 30,
          size: Tuple[int, int] = (1280, 720), az: Tuple[float, float] = (-60, 60),
          elev: Tuple[float, float] = (12.0, 32.0), floor_grid: bool = True) -> Dict[str, str]:
    """Partial arc orbit (product-shot style), encoded to MP4."""
    anim = Animator(scene, frames=frames, fps=fps)
    anim.orbit_camera(az=az, elev=elev, target=_scene_target(scene))
    return anim.render(out_path, size=size, floor_grid=floor_grid)


def flythrough(scene, out_path: str, eye_keyframes: Sequence[Tuple[float, Sequence[float]]],
               target: Sequence[float] = (0, 0, 1.0), frames: int = 120,
               fps: int = 30, size: Tuple[int, int] = (1280, 720),
               floor_grid: bool = True) -> Dict[str, str]:
    """Fly the camera through ``eye_keyframes`` = [(t, (x,y,z)), ...]."""
    ts = np.array([k[0] for k in eye_keyframes], dtype=np.float64)
    pts = np.array([k[1] for k in eye_keyframes], dtype=np.float64)

    def cam(t: float) -> dict:
        eye = np.array([np.interp(t, ts, pts[:, i]) for i in range(3)])
        return {"eye": eye, "target": np.asarray(target, dtype=np.float64)}

    def animate(_t: float) -> None:
        pass

    frames_dir = os.path.splitext(out_path)[0] + "_frames"
    render_frames(scene, frames_dir, frames=frames, fps=fps, size=size,
                  camera=cam, animate=animate, floor_grid=floor_grid)
    out: Dict[str, str] = {"frames": frames_dir}
    if ffmpeg_available():
        out["mp4"] = frames_to_mp4(frames_dir, out_path, fps=fps)
    else:
        out["gif"] = frames_to_gif(frames_dir, os.path.splitext(out_path)[0] + ".gif", fps=fps)
    return out


def _scene_target(scene) -> Tuple[float, float, float]:
    lo, hi = _scene_bbox(scene)
    c = (lo + hi) / 2
    return (float(c[0]), float(c[1]), float(c[2]))


def _scene_bbox(scene) -> Tuple[np.ndarray, np.ndarray]:
    from .mathutils import transform_points

    pts = []
    for obj in scene.objects.values():
        m = obj.evaluated() if obj.modifiers else obj.mesh
        pts.append(transform_points(obj.matrix_world(), m.positions))
    allp = np.vstack(pts)
    return allp.min(axis=0), allp.max(axis=0)
