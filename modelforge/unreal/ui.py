"""Fluent recorder for Unreal UMG layouts.

:class:`UMGSpec` records a UMG widget tree (dicts with ``kind``, ``name``,
``params`` and ``parent_index``) that
:class:`modelforge.unreal.builder.UnrealExporter` embeds into the generated
import script as a designer checklist.  The recorder itself is pure Python and
never touches Unreal.
"""

import json
import os


class UMGSpec(object):
    """Fluent builder recording UMG widget specs.

    Example::

        spec = UMGSpec()
        spec.canvas_panel('HUD').text_block('Title', 'MODELFORGE')
        spec.button('StartBtn', 'Start', position=(10, 60), size=(160, 40))
        spec.image('Logo', position=(340, 10), size=(80, 80), color='#ffffff')
        spec.to_json('umg.json')

    Every element is appended to :attr:`elements` as a dict::

        {'kind': 'button', 'name': 'StartBtn',
         'params': {'text': 'Start', 'position': [10.0, 60.0], ...},
         'parent_index': 0}

    ``parent_index`` points at the previously added canvas_panel (the only
    container kind); the root uses ``-1``.
    """

    def __init__(self):
        self.elements = []
        self._last_container = -1

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _add(self, kind, name, params, parent_index):
        self.elements.append({
            'kind': kind,
            'name': name,
            'params': dict(params),
            'parent_index': int(parent_index),
        })
        return len(self.elements) - 1

    # ------------------------------------------------------------------
    # fluent API
    # ------------------------------------------------------------------
    def canvas_panel(self, name='HUD'):
        """Add a root CanvasPanel element (parent index ``-1``). Returns self."""
        idx = self._add('canvas_panel', name, {}, -1)
        self._last_container = idx
        return self

    def text_block(self, name, text, position=(10, 10), size=(300, 40),
                   color='#ffffff', font_size=24):
        """Add a TextBlock parented to the last canvas_panel. Returns self."""
        self._add('text_block', name, {
            'text': str(text),
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'color': color,
            'font_size': int(font_size),
        }, self._last_container)
        return self

    def button(self, name, text, position=(40, 40), size=(160, 40),
               bg='#1f6feb'):
        """Add a Button parented to the last canvas_panel. Returns self."""
        self._add('button', name, {
            'text': str(text),
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'bg': bg,
        }, self._last_container)
        return self

    def image(self, name, position, size, color):
        """Add an Image parented to the last canvas_panel. Returns self."""
        self._add('image', name, {
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'color': color,
        }, self._last_container)
        return self

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def to_json(self, path):
        """Serialize the recorded elements to ``path``.  Returns ``path``."""
        dirpath = os.path.dirname(os.path.abspath(path))
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.elements, f, indent=2)
            f.write('\n')
        return path
