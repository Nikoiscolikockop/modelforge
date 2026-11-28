"""ModelForge detail: stylized head assembly, sculpting passes and textures."""

from .head import make_head, add_face
from .sculpt import displace, add_wrinkles, sculpt_detail
from .textures import (
    hex_to_rgb,
    iris_texture,
    jersey_texture,
    rows_to_png,
    skin_texture,
)

__all__ = [
    'make_head',
    'add_face',
    'displace',
    'add_wrinkles',
    'sculpt_detail',
    'skin_texture',
    'iris_texture',
    'jersey_texture',
    'rows_to_png',
    'hex_to_rgb',
]
