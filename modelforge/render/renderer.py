"""Software renderer for ModelForge (pure Python, no dependencies).

``render_to_rgb_array`` rasterizes a :class:`modelforge.core.scene.Scene`
into raw RGB bytes using a painter's-algorithm triangle filler with
flat Lambert shading.  ``render`` writes the result to disk as PNG when
Pillow is available, otherwise as binary PPM (P6).
"""

import math
import os

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    Image = None
    HAS_PIL = False

from ..core import transforms

__all__ = ['render', 'render_to_rgb_array', 'HAS_PIL', 'DEFAULT_BG']

DEFAULT_BG = (24, 26, 34)
NEAR_CLIP = 0.05


def _color_to_rgb(color, default=(163, 163, 163)):
    """Parse '#rrggbb' or tuple into 0-255 ints."""
    if color is None:
        return tuple(default)
    if isinstance(color, str):
        text = color.strip().lstrip('#')
        if len(text) == 3:
            text = ''.join(ch * 2 for ch in text)
        if len(text) != 6:
            return tuple(default)
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    channels = []
    for value in tuple(color)[:3]:
        value = float(value)
        if value <= 1.0:
            value *= 255.0
        channels.append(max(0, min(255, int(round(value)))))
    while len(channels) < 3:
        channels.append(0)
    return tuple(channels)


def _view_matrix(camera):
    """Rotation matrix mapping world vectors into camera space."""
    return transforms.rotation_matrix(camera.rotation)


def _project_points(points, camera, inv_view, width, height, focal):
    """Transform world points into (screen_x, screen_y, view_z) triples."""
    cx, cy, cz = camera.location
    projected = []
    for p in points:
        rel = (p[0] - cx, p[1] - cy, p[2] - cz)
        v = transforms._mat_vec(inv_view, rel)
        if v[2] <= NEAR_CLIP:
            projected.append(None)
            continue
        sx = width * 0.5 + v[0] * focal / v[2]
        sy = height * 0.5 - v[1] * focal / v[2]
        projected.append((sx, sy, v[2]))
    return projected


def _triangle_shade(normal, centroid, scene, base_rgb, camera):
    """Lambert-shaded RGB for a world-space normal at *centroid*."""
    view_dir = transforms.normalize(transforms.sub(camera.location, centroid))
    if transforms.dot(normal, view_dir) < 0:
        normal = (-normal[0], -normal[1], -normal[2])
    level = 0.35
    for light in scene.lights:
        if light.kind == 'point':
            ldir = transforms.normalize(transforms.sub(light.location,
                                                       centroid))
        else:
            ldir = transforms.normalize(light.location)
        diffuse = max(0.0, transforms.dot(normal, ldir))
        light_rgb = _color_to_rgb(light.color, (255, 255, 255))
        weight = diffuse * light.intensity
        level += weight * 0.65
        base_rgb = tuple(
            min(255, int(base * (0.35 + weight * light_ch / 255.0 * 0.65)))
            for base, light_ch in zip(base_rgb, light_rgb))
    level = min(1.5, level)
    return tuple(min(255, max(0, int(ch * level))) for ch in base_rgb)


def _fill_triangle(buf, width, height, p0, p1, p2, rgb):
    """Scanline-fill a screen-space triangle into *buf* (flat color)."""
    xs = (p0[0], p1[0], p2[0])
    ys = (p0[1], p1[1], p2[1])
    min_x = max(0, int(math.floor(min(xs))))
    max_x = min(width - 1, int(math.ceil(max(xs))))
    min_y = max(0, int(math.floor(min(ys))))
    max_y = min(height - 1, int(math.ceil(max(ys))))
    if min_x > max_x or min_y > max_y:
        return
    ax, ay = p0[0], p0[1]
    bx, by = p1[0], p1[1]
    cx, cy = p2[0], p2[1]
    det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(det) < 1e-12:
        return
    r, g, b = rgb
    for y in range(min_y, max_y + 1):
        py = y + 0.5
        row = y * width
        for x in range(min_x, max_x + 1):
            px = x + 0.5
            w0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            w1 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
            w2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
            if (det > 0 and w0 >= 0 and w1 >= 0 and w2 >= 0) or \
               (det < 0 and w0 <= 0 and w1 <= 0 and w2 <= 0):
                idx = (row + x) * 3
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b


def _draw_line(buf, width, height, p0, p1, rgb):
    """Bresenham line (for wireframe mode)."""
    x0, y0 = int(round(p0[0])), int(round(p0[1]))
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    r, g, b = rgb
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            idx = (y0 * width + x0) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _collect_geometry(scene, camera, width, height, focal):
    """Gather drawable triangles from every visible object."""
    inv_view = _view_matrix(camera)
    inv_view = tuple(tuple(inv_view[j][i] for j in range(3))
                     for i in range(3))  # transpose = inverse rotation
    triangles = []
    for obj in scene:
        if not getattr(obj, 'visible', True):
            continue
        mesh = getattr(obj, 'mesh', None)
        if mesh is None:
            continue
        verts = getattr(mesh, 'vertices', None)
        faces = getattr(mesh, 'faces', None)
        if not verts or not faces:
            continue
        world = transforms.apply_transform(verts, obj.rotation, obj.location,
                                           obj.scale)
        screen = _project_points(world, camera, inv_view, width, height,
                                 focal)
        base_rgb = _color_to_rgb(getattr(obj, 'color', None))
        for face in faces:
            if len(face) < 3:
                continue
            # fan-triangulate (supports quads and n-gons)
            for k in range(1, len(face) - 1):
                i0, i1, i2 = face[0], face[k], face[k + 1]
                s0, s1, s2 = screen[i0], screen[i1], screen[i2]
                if s0 is None or s1 is None or s2 is None:
                    continue  # behind the near plane
                w0, w1, w2 = world[i0], world[i1], world[i2]
                normal = transforms.normalize(transforms.cross(
                    transforms.sub(w1, w0), transforms.sub(w2, w0)))
                centroid = ((w0[0] + w1[0] + w2[0]) / 3.0,
                            (w0[1] + w1[1] + w2[1]) / 3.0,
                            (w0[2] + w1[2] + w2[2]) / 3.0)
                depth = (s0[2] + s1[2] + s2[2]) / 3.0
                triangles.append({
                    'screen': (s0, s1, s2),
                    'normal': normal,
                    'centroid': centroid,
                    'depth': depth,
                    'base': base_rgb,
                })
    triangles.sort(key=lambda t: t['depth'], reverse=True)  # far -> near
    return triangles


def render_to_rgb_array(scene, width, height, bg=DEFAULT_BG, mode='shaded'):
    """Rasterize *scene*; returns ``(rgb_bytes, width, height)``."""
    width = max(1, int(width))
    height = max(1, int(height))
    bg_rgb = tuple(max(0, min(255, int(c))) for c in tuple(bg)[:3])
    while len(bg_rgb) < 3:
        bg_rgb += (0,)
    buf = bytearray(bytes(bg_rgb) * (width * height))

    camera = getattr(scene, 'camera', None) or _default_camera(scene)
    fov = float(getattr(camera, 'fov', 60.0))
    focal = (height * 0.5) / math.tan(math.radians(max(1.0, fov)) * 0.5)
    triangles = _collect_geometry(scene, camera, width, height, focal)

    mode = str(mode).lower()
    if mode == 'wireframe':
        for tri in triangles:
            s0, s1, s2 = tri['screen']
            color = tri['base']
            _draw_line(buf, width, height, s0, s1, color)
            _draw_line(buf, width, height, s1, s2, color)
            _draw_line(buf, width, height, s2, s0, color)
    else:
        shaded = mode != 'flat'
        for tri in triangles:
            s0, s1, s2 = tri['screen']
            if shaded:
                color = _triangle_shade(tri['normal'], tri['centroid'],
                                        scene, tri['base'], camera)
            else:
                color = tri['base']
            _fill_triangle(buf, width, height, s0, s1, s2, color)
    return bytes(buf), width, height


def _default_camera(scene):
    from ..core.scene import Camera
    return Camera()


def render(scene, path, width, height, bg=DEFAULT_BG, mode='shaded'):
    """Render *scene* to *path*: PNG with Pillow, PPM otherwise.

    Returns the path written.
    """
    rgb, w, h = render_to_rgb_array(scene, width, height, bg, mode)
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if HAS_PIL:
        img = Image.frombytes('RGB', (w, h), rgb)
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.jpg', '.jpeg'):
            img.save(path, 'JPEG', quality=92)
        else:
            img.save(path, 'PNG')
    else:
        with open(path, 'wb') as fh:
            fh.write(b'P6\n%d %d\n255\n' % (w, h))
            fh.write(rgb)
    return path
