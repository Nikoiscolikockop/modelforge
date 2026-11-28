"""Fluent recorder for Unity uGUI layouts.

:class:`UnityUI` records a list of UI element specs (dicts with ``kind``,
``name``, ``params`` and ``parent_index``) that
:class:`modelforge.unity.export.UnityExporter` later turns into a compilable
C# editor script.  The recorder itself is pure Python and never touches Unity.
"""

import json
import os


class UnityUI(object):
    """Fluent builder recording uGUI elements.

    Example::

        ui = UnityUI()
        ui.canvas().panel('HUD', bg='#101010').text('Title', 'Hello')
        ui.button('Go', 'Start', position=(40, 80), size=(160, 40))
        ui.to_json('ui.json')

    Every element is appended to :attr:`elements` as a dict::

        {'kind': 'panel', 'name': 'HUD',
         'params': {'position': [10.0, 10.0], 'size': [200.0, 60.0], ...},
         'parent_index': 0}

    ``parent_index`` points at the previously added canvas/panel (containers);
    the root canvas uses ``-1``.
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
    def canvas(self, name='Canvas'):
        """Add a root canvas element (parent index ``-1``). Returns self."""
        idx = self._add('canvas', name, {}, -1)
        self._last_container = idx
        return self

    def panel(self, name, position=(10, 10), size=(200, 60), bg='#ffffff',
              alpha=1.0):
        """Add a panel (Image) parented to the last canvas/panel.

        Subsequent panels nest inside this one until another canvas/panel is
        added.  Returns self.
        """
        idx = self._add('panel', name, {
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'bg': bg,
            'alpha': float(alpha),
        }, self._last_container)
        self._last_container = idx
        return self

    def text(self, name, text, position=(0, 0), size=(160, 30),
             color='#ffffff', text_size=24):
        """Add a Text element parented to the last canvas/panel. Returns self."""
        self._add('text', name, {
            'text': str(text),
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'color': color,
            'text_size': int(text_size),
        }, self._last_container)
        return self

    def button(self, name, text, position=(40, 40), size=(160, 40),
               bg='#1f6feb', text_color='#ffffff', text_size=20,
               onClick_log='Clicked'):
        """Add a Button (Image + Button + child Text). Returns self."""
        self._add('button', name, {
            'text': str(text),
            'position': [float(position[0]), float(position[1])],
            'size': [float(size[0]), float(size[1])],
            'bg': bg,
            'text_color': text_color,
            'text_size': int(text_size),
            'onClick_log': str(onClick_log),
        }, self._last_container)
        return self

    def image(self, name, position, size, color):
        """Add a plain Image element parented to the last canvas/panel."""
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
