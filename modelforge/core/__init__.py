"""Core geometry package: mesh kernel, primitives, curves, scene graph."""

from .mesh import Mesh, merge_meshes
from .scene import Scene, Object, Camera, Light
from .material import Material, parse_color
from .armature import Armature, Bone
from . import primitives, transforms, matrix, noise, curves, modifiers

__all__ = ['Mesh', 'merge_meshes', 'Scene', 'Object', 'Camera', 'Light',
           'Material', 'parse_color', 'Armature', 'Bone', 'primitives',
           'transforms', 'matrix', 'noise', 'curves', 'modifiers']
