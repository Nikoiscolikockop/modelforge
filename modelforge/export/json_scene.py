"""JSON scene exporter/importer (ModelForge native format)."""

import json
import os

from ..core.scene import Object, Scene

__all__ = ['export_json', 'import_json']


def _to_scene(source):
    if isinstance(source, Scene):
        return source
    if isinstance(source, Object):
        scene = Scene(name='Scene')
        scene.add(source)
        return scene
    from ..core.mesh import Mesh
    if isinstance(source, Mesh):
        scene = Scene(name='Scene')
        scene.add(Object(name='mesh', mesh=source))
        return scene
    raise TypeError('export_json accepts Scene, Object or Mesh, got %r'
                    % (type(source).__name__,))


def export_json(source, path):
    """Write *source* as a ModelForge JSON scene.  Returns the path."""
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    scene = _to_scene(source)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(scene.to_dict(), f, indent=2)
    return path


def import_json(path):
    """Load a JSON scene written by :func:`export_json` into a Scene."""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return Scene.from_dict(data)
