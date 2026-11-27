"""MCP (Model Context Protocol) server exposing ModelForge to AI agents.

Run with:  ``modelforge serve-mcp``  (or ``python -m modelforge.tools.mcp_server``)

Implements the stdio transport of the MCP spec (JSON-RPC 2.0, header-framed
messages): ``initialize``, ``tools/list``, ``tools/call``. Session state is a
single live :class:`modelforge.Scene`. Tool results include text plus a
base64 PNG contact sheet so multimodal clients can inspect the model.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
from typing import Any, Dict, List

PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "run_modelforge_script",
        "description": "Execute a Python build script that uses the modelforge SDK "
                       "to construct 3D geometry in the live scene. The script "
                       "should define `scene = modelforge.Scene()` (or reuse the "
                       "imported `mf`), build objects, and print a short report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source"},
                "timeout": {"type": "number", "default": 60},
            },
            "required": ["code"],
        },
    },
    {
        "name": "get_scene_state",
        "description": "Inspect the live scene: object list, vertex/face counts, "
                       "manifoldness, bounding boxes, modifier stacks.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "render_snapshot",
        "description": "Render a 4-view contact sheet (front/side/persp/wireframe) "
                       "of the live scene and return it as a PNG image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "size": {"type": "integer", "default": 512},
                "views": {"type": "array", "items": {"type": "string"},
                          "default": ["front", "side", "persp", "wireframe"]},
            },
        },
    },
    {
        "name": "export_model",
        "description": "Export the live scene to a downloadable model file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "output file path"},
                "format": {"type": "string", "enum": ["glb", "obj", "stl", "scene"]},
            },
            "required": ["path"],
        },
    },
    {
        "name": "clear_scene",
        "description": "Remove all objects from the live scene.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class _Session:
    def __init__(self) -> None:
        import modelforge as mf

        self.mf = mf
        self.scene = mf.Scene("MCPSession")

    def run_script(self, code: str, timeout: float = 60.0) -> Dict[str, Any]:
        from .sandbox import run_build_script

        result = run_build_script(code, timeout=timeout)
        # adopt a scene the script created (named variable `scene`)
        return result

    def scene_state(self) -> Dict[str, Any]:
        return self.scene.summary()

    def snapshot_b64(self, size: int = 512, views=None) -> str:
        import base64

        path = os.path.join(tempfile.gettempdir(), "modelforge_mcp_snapshot.png")
        self.scene.snapshot(path, size=size, views=views or
                            ("front", "side", "persp", "wireframe"))
        with open(path, "rb") as fh:
            return base64.b64encode(fh.read()).decode("ascii")

    def export(self, path: str, fmt: str) -> str:
        return self.scene.export(path, fmt=fmt)

    def adopt(self, env_scene) -> None:
        if env_scene is not None and env_scene.__class__.__name__ == "Scene":
            self.scene = env_scene


def _tool_result(session: _Session, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    if name == "run_modelforge_script":
        from .sandbox import run_build_script

        res = run_build_script(args["code"], timeout=float(args.get("timeout", 60.0)))
        session.adopt(res.get("scene"))
        report = {k: v for k, v in res.items() if k != "scene"}
        text = json.dumps(report, indent=1)[:8000]
        content.append({"type": "text", "text": text})
    elif name == "get_scene_state":
        content.append({"type": "text", "text": json.dumps(session.scene_state(), indent=1)})
    elif name == "render_snapshot":
        b64 = session.snapshot_b64(size=int(args.get("size", 512)),
                                   views=args.get("views"))
        content.append({"type": "text", "text": "contact sheet rendered"})
        content.append({"type": "image", "data": b64, "mimeType": "image/png"})
    elif name == "export_model":
        p = session.export(args["path"], args.get("format") or
                           args["path"].rsplit(".", 1)[-1])
        content.append({"type": "text", "text": f"exported to {p}"})
    elif name == "clear_scene":
        session.scene.clear()
        content.append({"type": "text", "text": "scene cleared"})
    else:
        raise ValueError(f"unknown tool {name}")
    return {"content": content}


def _handle(session: _Session, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    mid = msg.get("id")
    if method.startswith("notifications/"):
        if method == "notifications/initialized":
            pass
        return None
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "modelforge-mcp", "version": "0.1.0"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params", {})
        try:
            result = _tool_result(session, params["name"], params.get("arguments", {}))
            result["isError"] = False
        except Exception as exc:  # noqa: BLE001
            result = {"content": [{"type": "text",
                                   "text": f"{type(exc).__name__}: {exc}"}],
                      "isError": True}
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    return {"jsonrpc": "2.0", "id": mid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve() -> None:
    """Run the MCP stdio server loop (blocking)."""
    session = _Session()
    reader = sys.stdin.buffer
    while True:
        # MCP stdio framing: Content-Length header + body
        headers = {}
        line = reader.readline()
        if not line:
            break
        while line not in (b"\r\n", b"\n", b""):
            try:
                k, _, v = line.decode("ascii", "replace").partition(":")
                headers[k.strip().lower()] = v.strip()
            except Exception:
                break
            line = reader.readline()
        if not line:
            break
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            continue
        if length <= 0:
            continue
        body = reader.read(length)
        try:
            msg = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            continue
        response = _handle(session, msg)
        if response is not None:
            data = json.dumps(response).encode("utf-8")
            sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


if __name__ == "__main__":  # pragma: no cover
    serve()
