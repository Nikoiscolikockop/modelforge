"""Exporters: OBJ, STL, glTF 2.0 binary (.glb) and JSON scene files.

Every public function accepts a :class:`~modelforge.core.scene.Scene`, a
single :class:`~modelforge.core.scene.Object` or a bare
:class:`~modelforge.core.mesh.Mesh` (a bare Mesh is wrapped in an Object
automatically) and always returns the path written.
"""

from .obj import export_obj
from .stl import export_stl
from .glb import export_glb
from .json_scene import export_json

__all__ = ['export_obj', 'export_stl', 'export_glb', 'export_json']
