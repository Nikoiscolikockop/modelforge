"""MFScript: ModelForge's dedicated scripting language (``.mf`` files).

MFScript is a compact, line-based, deterministic language designed for
AI-assisted model creation: an AI can describe an entire scene —
primitives, lathes/sweeps, mesh ops, terrain, scatter, lights, camera,
render and export — in a fraction of the tokens equivalent Python
would need, with a constrained grammar that fails fast on typos instead
of silently producing wrong geometry.

Public API::

    from modelforge.script import run_script, run_file

    manifest = run_file('examples/castle.mf', out_dir='out')
    print(manifest['objects'], manifest['renders'], manifest['exports'])

CLI::

    python -m modelforge.script script.mf --out out/

The language reference lives in ``docs/MFSCRIPT.md``.
"""

from .lexer import MFScriptSyntaxError, tokenize
from .parser import parse, parse_expression_source
from .runtime import (MFScriptError, MFScriptRuntimeError, Interpreter,
                      run_file, run_script)

__all__ = [
    'MFScriptSyntaxError', 'MFScriptError', 'MFScriptRuntimeError',
    'tokenize', 'parse', 'parse_expression_source', 'Interpreter',
    'run_script', 'run_file', 'main',
]


def main(argv=None):
    """CLI entry: ``python -m modelforge.script <script.mf> [--out DIR]``."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog='mfscript',
        description='Run an MFScript (.mf) file through ModelForge.')
    parser.add_argument('script', help='path to the .mf script')
    parser.add_argument('--out', default=None,
                        help='base directory for render/export paths')
    parser.add_argument('--seed', type=int, default=1337,
                        help='seed for rand() (default: 1337)')
    args = parser.parse_args(argv)
    manifest = run_file(args.script, out_dir=args.out,
                        rand_seed=args.seed)
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == '__main__':
    main()
