"""ModelForge — an AI-native 3D/2D modeling engine and Python SDK.

The AI writes Python; ModelForge IS the Blender.  Import the package and
drive everything from a fluent scene builder::

    import modelforge

    b = modelforge.new_scene()
    b.add_cube('Cube', size=1.0, color='#1f6feb').move(0, 0.5, 0)
    print(b.describe())
    print(b.validate())
    b.render('render.png')
    b.export('scene.glb')

Feature modules load lazily on first attribute access, so the base import
stays fast and optional extras never break the core::

    modelforge.detail.make_head()        # detailed faces
    modelforge.roblox.game_template()    # rbxlx places + modern UI
    modelforge.unity.UnityExporter(...)  # Unity OBJ + C# builder
    modelforge.unreal.UnrealExporter(...)  # Unreal OBJ + import script
    modelforge.rx3.make_player_kit()     # FIFA-style RX3 packages
    modelforge.twod / modelforge.video   # 2D assets and MP4 output
    modelforge.script.run_file('x.mf')  # MFScript: the .mf scripting language
    modelforge.terrain.build_terrain(b)  # procedural heightfield terrain
    modelforge.scatter.scatter(b, ...)   # instancing: forests, rocks, gems
"""

import importlib

__version__ = '0.1.0'

from .core.mesh import Mesh, merge_meshes
from .core.scene import Scene, Object, Camera, Light
from .core.material import Material
from .core.armature import Armature, Bone
from .core import (primitives, modifiers, noise, curves, matrix, transforms)
from .render.renderer import render, render_to_rgb_array, HAS_PIL
from .export import export_obj, export_stl, export_glb, export_json
from .sdk import new_scene, SceneBuilder

__all__ = [
    '__version__', 'Mesh', 'merge_meshes', 'Scene', 'Object', 'Camera',
    'Light', 'Material', 'Armature', 'Bone', 'primitives', 'modifiers',
    'noise', 'curves', 'matrix', 'transforms', 'render',
    'render_to_rgb_array', 'export_obj', 'export_stl', 'export_glb',
    'export_json', 'new_scene', 'SceneBuilder',
    # lazy feature modules (see __getattr__)
    'detail', 'twod', 'video', 'roblox', 'unity', 'unreal', 'rx3', 'sdk',
    'script', 'terrain', 'scatter',
]

_LAZY_MODULES = ('detail', 'twod', 'video', 'roblox', 'unity', 'unreal',
                 'rx3', 'sdk', 'script', 'terrain', 'scatter')


def __getattr__(name):
    """PEP 562 lazy import for the heavier feature modules."""
    if name in _LAZY_MODULES:
        module = importlib.import_module('modelforge.' + name)
        globals()[name] = module
        return module
    raise AttributeError('module %r has no attribute %r'
                         % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(_LAZY_MODULES))
