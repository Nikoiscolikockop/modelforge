"""PolyForge: AI-native 3D modeling engine & Python SDK."""

from . import (armature, booleans, curves, detail_kit, drawing2d, exporters,
               faces, fbx, materials, meshops, modifiers, native, noise,
               primitives, render, roblox, scene, selectors, spatial, surfaces,
               unity, unreal, unwrap, video)
from .halfedge import Edge, Face, Loop, Mesh, MeshError, Vert
from .scene import MeshObject, Scene
from .selectors import Selection
from .mathutils import (axis_angle_matrix, look_at, mat4_compose,
                        mat4_decompose, rot_x, rot_y, rot_z, transform_points,
                        translation_matrix)

__version__ = "0.2.0"

__all__ = [
    "Mesh", "MeshError", "Vert", "Edge", "Loop", "Face",
    "Scene", "MeshObject", "Selection",
    "armature", "booleans", "curves", "detail_kit", "drawing2d", "exporters",
    "faces", "fbx", "materials", "meshops", "modifiers", "native", "noise",
    "primitives", "render", "roblox", "scene", "selectors", "spatial",
    "surfaces", "unity", "unreal", "unwrap", "video",
    "axis_angle_matrix", "look_at", "mat4_compose", "mat4_decompose",
    "rot_x", "rot_y", "rot_z", "transform_points", "translation_matrix",
    "__version__",
]
