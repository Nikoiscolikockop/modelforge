"""modelforge command line:

    modelforge render <script.py> [--out dir]   run a build script + snapshot
    modelforge serve-mcp                        start the MCP stdio server
    modelforge spec                             print the AI SDK spec
    modelforge examples                         list bundled examples
"""

from __future__ import annotations

import argparse
import os
import sys


def _cmd_render(args) -> int:
    from .tools.sandbox import run_build_script
    from .tools.agent_chat import generate

    with open(args.script, "r", encoding="utf-8") as fh:
        code = fh.read()
    result = run_build_script(code, timeout=args.timeout)
    print(result.get("stdout") or result.get("error") or "")
    if result["ok"] and result.get("scene") is not None:
        scene = result["scene"]
        out = args.out or os.path.dirname(os.path.abspath(args.script)) or "."
        png = os.path.join(out, "contact_sheet.png")
        try:
            scene.snapshot(png)
            print(f"snapshot: {png}")
        except Exception as exc:  # noqa: BLE001
            print(f"snapshot failed: {exc}")
        glb = os.path.join(out, os.path.splitext(os.path.basename(args.script))[0] + ".glb")
        try:
            scene.export(glb)
            print(f"export: {glb}")
        except Exception as exc:  # noqa: BLE001
            print(f"export failed: {exc}")
        return 0
    return 1


def _cmd_serve_mcp(args) -> int:
    from .tools.mcp_server import serve

    serve()
    return 0


def _cmd_spec(args) -> int:
    from .tools.agent_chat import load_spec

    print(load_spec())
    return 0


def _cmd_examples(args) -> int:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ex_dir = os.path.join(here, "examples")
    if not os.path.isdir(ex_dir):
        print("examples directory not found (installed wheel?)")
        return 1
    for name in sorted(os.listdir(ex_dir)):
        if name.endswith(".py"):
            print(name)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="modelforge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("render", help="run a build script and snapshot/export")
    p1.add_argument("script")
    p1.add_argument("--out", default="")
    p1.add_argument("--timeout", type=float, default=120.0)
    sub.add_parser("serve-mcp", help="start the MCP stdio server")
    sub.add_parser("spec", help="print the AI SDK specification")
    sub.add_parser("examples", help="list bundled example scripts")
    args = ap.parse_args(argv)
    return {"render": _cmd_render, "serve-mcp": _cmd_serve_mcp,
            "spec": _cmd_spec, "examples": _cmd_examples}[args.cmd](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
