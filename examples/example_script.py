"""MFScript end-to-end example: run the .mf demo scripts.

Every output lands in ``out/``: rendered PNGs plus a GLB (and an STL for
the vase).  The manifests printed at the end are what chatbot AIs show
back to their users.

Run from the repository root::

    python3 examples/example_script.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import modelforge  # noqa: E402


def run(name):
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(os.path.dirname(here), 'out')
    script_path = os.path.join(here, name)
    manifest = modelforge.script.run_file(script_path, out_dir=out_dir)
    print('== %s ==' % name)
    print('  objects: %d (%d verts, %d faces)' % (
        manifest['object_count'], manifest['verts'], manifest['faces']))
    print('  renders: %s' % (manifest['renders'],))
    print('  exports: %s' % (manifest['exports'],))
    if manifest['warnings']:
        print('  warnings: %s' % (manifest['warnings'],))
    return manifest


def main():
    for script in ('castle.mf', 'vase.mf'):
        run(script)
    print('MFScript examples complete — see the out/ directory.')


if __name__ == '__main__':
    main()
