"""Sandboxed execution of AI-generated ModelForge build scripts.

 Executes untrusted-ish generated Python with:
  * an import whitelist (modelforge, math, random, json, dataclasses, typing,
    collections, itertools, time, math.inf constants)
  * builtins pruned of file/process/network access
  * a wall-clock timeout (SIGALRM)
  * stdout capture and a machine-readable summary

NOTE: this is a best-effort sandbox for local agent workflows, not a hard
security boundary. For hostile multi-tenant use, run scripts in a container.
"""

from __future__ import annotations

import io
import json
import signal
import sys
import time
from contextlib import contextmanager
from typing import Dict, List, Optional

import numpy as np

__all__ = ["run_build_script", "SandboxError"]

_ALLOWED_MODULES = {
    "modelforge", "math", "random", "json", "dataclasses", "typing",
    "collections", "itertools", "time", "decimal", "fractions", "statistics",
}
_BLOCKED_BUILTINS = {
    "open", "exec", "compile", "input", "breakpoint", "exit", "quit",
    "vars", "globals", "locals", "delattr", "super", "memoryview",
}


class SandboxError(Exception):
    pass


class _ImportGuard:
    def __init__(self, allowed) -> None:
        self.allowed = allowed
        self.violations: List[str] = []

    def find_module(self, name, path=None):  # legacy API
        return self.find_spec(name, path)  # pragma: no cover

    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root in self.allowed:
            return None  # proceed with normal import
        self.violations.append(name)
        raise ImportError(f"sandbox: import {name!r} is not allowed "
                          f"(allowed: {sorted(self.allowed)})")


@contextmanager
def _time_limit(seconds: float):
    def handler(signum, frame):
        raise SandboxError(f"script timed out after {seconds}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(max(int(seconds), 1))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run_build_script(code: str, timeout: float = 60.0,
                     out_dir: Optional[str] = None) -> Dict:
    """Execute a ModelForge build script in the sandbox.

    Returns ``{"ok", "stdout", "objects", "summary", "error", "duration_s"}``.
    The script imports ``modelforge`` and builds/exports; anything printed is
    captured for the calling agent.
    """
    import modelforge as mf

    buf = io.StringIO()
    old_stdout = sys.stdout
    guard = _ImportGuard(_ALLOWED_MODULES)
    sys.meta_path.insert(0, guard)
    t0 = time.time()
    result: Dict = {"ok": False, "stdout": "", "objects": [], "summary": None,
                    "error": None, "duration_s": 0.0}
    try:
        import builtins as _bi

        real_import = _bi.__import__

        def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
            root = name.split(".")[0]
            if root not in _ALLOWED_MODULES:
                raise ImportError(f"sandbox: import {name!r} is not allowed "
                                  f"(allowed: {sorted(_ALLOWED_MODULES)})")
            return real_import(name, globals, locals, fromlist, level)

        safe_builtins = {k: v for k, v in vars(_bi).items()
                         if k not in _BLOCKED_BUILTINS}
        safe_builtins["__import__"] = _safe_import
        env = {"__builtins__": safe_builtins, "np": np, "json": json,
               "modelforge": mf, "mf": mf, "__name__": "modelforge_sandbox"}
        with _time_limit(timeout):
            sys.stdout = buf
            try:
                exec(compile(code, "<ai_build_script>", "exec"), env)  # noqa: S102
            finally:
                sys.stdout = old_stdout
        scene = env.get("scene")
        if isinstance(scene, mf.Scene):
            result["summary"] = scene.summary()
            result["objects"] = list(scene.objects.keys())
            result["scene"] = scene  # adopted by MCP/chatbot sessions
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - report everything to the agent
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["stdout"] = buf.getvalue()
        result["duration_s"] = round(time.time() - t0, 3)
        return result
    finally:
        sys.stdout = old_stdout
        try:
            sys.meta_path.remove(guard)
        except ValueError:
            pass
    result["stdout"] = buf.getvalue()
    result["duration_s"] = round(time.time() - t0, 3)
    return result
