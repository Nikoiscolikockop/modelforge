"""agent_chat.py — natural-language chatbot wrapper that turns prompts into
real, downloadable 3D models.

Pipeline
--------
1. Load the AI contract (``AI_SDK_SPEC.md`` from the local repo or GitHub raw)
   plus the system prompt.
2. Ask the configured LLM backend for a self-contained Python build script.
3. Execute it in the ModelForge sandbox (import whitelist + timeout).
4. Render a 4-view contact sheet for visual inspection; optionally feed it
   back to a vision-capable model for critique-and-refine loops.
5. Export ``.glb`` (+ ``.obj``/``.stl``) and write a report.

Backends: ``mock`` (offline, deterministic), ``openai`` (any OpenAI-compatible
API via --base-url), ``anthropic``, ``ollama`` (local), ``zai`` (z-ai SDK CLI).

Usage
-----
    python -m modelforge.tools.agent_chat "make a battle-worn medieval helmet" \
        --backend mock --out ./output
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_SPEC_CANDIDATES = [
    "AI_SDK_SPEC.md",
    "docs/AI_SDK_SPEC.md",
]

SYSTEM_PROMPT = """You are a 3D modeling agent that writes Python scripts for the \
ModelForge engine (Z-up, meters). Rules:
1. Write ONE self-contained script. Define `scene = mf.Scene("<name>")`.
2. NEVER stack raw primitives to fake a shape. Use the topological operations
   (extrude/inset/bevel/loop_cut/bridge), surface generators (lathe/loft/sweep),
   modifiers, booleans, and the helper kits (mechanical/architectural/organic).
3. Connect parts precisely with `snap_to` / `sit_on`; verify with
   `scene.check_intersections(a, b)` and `obj.get_bounding_box()`.
4. Give every part a material (mf.Material). Unwrap UVs before procedural
   materials (mf.unwrap.smart_uv_project(mesh)).
5. Finish with `print(scene.summary())` and export:
   `scene.export("model.glb")`.
Return ONLY the Python code in a single ```python code block."""


# ---------------------------------------------------------------------------
# context loading
# ---------------------------------------------------------------------------

def load_spec() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for candidate in DEFAULT_SPEC_CANDIDATES:
        p = os.path.join(here, candidate) if not os.path.isabs(candidate) else candidate
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as fh:
                return fh.read()
    for candidate in DEFAULT_SPEC_CANDIDATES:
        if os.path.isfile(candidate):
            with open(candidate, "r", encoding="utf-8") as fh:
                return fh.read()
    return "(AI_SDK_SPEC.md not found locally; rely on the system prompt)"


# ---------------------------------------------------------------------------
# LLM backends (urllib only; no hard dependencies)
# ---------------------------------------------------------------------------

def _http_json(url: str, payload: Dict, headers: Dict[str, str], timeout: float = 180.0) -> Dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def call_llm(backend: str, messages: List[Dict], model: str,
             base_url: str = "", api_key: str = "", images: Optional[List[str]] = None) -> str:
    if backend == "openai":
        url = (base_url or "https://api.openai.com/v1") + "/chat/completions"
        body: Dict[str, Any] = {"model": model or "gpt-4o-mini", "messages": messages}
        if images:
            # replace the last critique text with an image-bearing message
            content = [{"type": "text", "text": messages[-1]["content"]}]
            for b64 in images:
                content.append({"type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"}})
            body["messages"] = messages[:-1] + [{"role": "user", "content": content}]
        r = _http_json(url, body, {"Authorization": f"Bearer {api_key}"})
        return r["choices"][0]["message"]["content"]
    if backend == "anthropic":
        url = (base_url or "https://api.anthropic.com/v1") + "/messages"
        sys_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        if images:
            content = [{"type": "text", "text": rest[-1]["content"]}]
            for b64 in images:
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": b64}})
            rest = rest[:-1] + [{"role": "user", "content": content}]
        r = _http_json(url, {"model": model or "claude-3-5-sonnet-latest",
                             "max_tokens": 4096, "system": sys_txt, "messages": rest},
                       {"x-api-key": api_key, "anthropic-version": "2023-06-01"})
        return r["content"][0]["text"]
    if backend == "ollama":
        url = (base_url or "http://localhost:11434") + "/api/chat"
        r = _http_json(url, {"model": model or "llama3.1", "messages": messages,
                             "stream": False}, {})
        return r["message"]["content"]
    if backend == "zai":
        # z-ai SDK CLI bridge (installed in the z.ai sandbox)
        import subprocess

        prompt = json.dumps({"messages": messages, "images": images or []})
        out = subprocess.run(["z-ai", "chat", "--stdin"], input=prompt.encode(),
                             capture_output=True, timeout=300)
        return out.stdout.decode("utf-8", "replace").strip()
    raise ValueError(f"unknown backend {backend!r}")


# ---------------------------------------------------------------------------
# mock backend (offline demo): template library by keyword
# ---------------------------------------------------------------------------

_MOCK_TEMPLATES = {
    "helmet": '''import modelforge as mf
scene = mf.Scene("Helmet")
dome = mf.primitives.uv_sphere(32, 16, 0.18)
from modelforge.meshops import bisect_plane
bisect_plane(dome, (0, 0, -0.02), (0, 0, 1), fill=True, clear_inner=True)
dome.select_faces(by="bottom").extrude(distance=0.06).inset(0.02, depth=0.01)
mf.modifiers.displace(dome, strength=0.006, scale=22, seed=7)
rim = mf.surfaces.sweep([(0.012, 0.0), (0.0, 0.012)], [(x, 0, 0) for x in []] or
                        [(0.19 * __import__("math").cos(a), 0.19 * __import__("math").sin(a), 0.02)
                         for a in [i / 32 * 6.28318 for i in range(33)]], closed_path=True)
scene.add("Dome", dome)
scene.add("Rim", rim)
scene.export("model.glb")
print(scene.summary())
''',
    "rock": '''import modelforge as mf
scene = mf.Scene("Rock")
m = mf.helpers.organic.rock(0.3, seed=11)
scene.add("Rock", m)
scene.export("model.glb")
print(scene.summary())
''',
    "tree": '''import modelforge as mf
scene = mf.Scene("Tree")
m = mf.helpers.organtic_tree if False else mf.helpers.organic.tree(1.4, seed=3)
scene.add("Tree", m)
scene.export("model.glb")
print(scene.summary())
''',
    "gear": '''import modelforge as mf
scene = mf.Scene("Gear")
m = mf.helpers.mechanical.gear(24, 2.0, 0.1, 0.05)
scene.add("Gear", m)
scene.export("model.glb")
print(scene.summary())
''',
    "default": '''import modelforge as mf
scene = mf.Scene("Model")
m = mf.primitives.uv_sphere(32, 16, 0.25)
mf.modifiers.displace(m, strength=0.02, scale=4.0)
m.select_edges(by="boundary").bevel(width=0.01)
scene.add("Form", m)
scene.export("model.glb")
print(scene.summary())
''',
}


def mock_llm(messages: List[Dict], loops: int = 0) -> str:
    user = [m for m in messages if m["role"] == "user"][-1]["content"]
    low = user.lower()
    for key, tpl in _MOCK_TEMPLATES.items():
        if key in low:
            return f"```python\n{tpl}\n```"
    return f"```python\n{_MOCK_TEMPLATES['default']}\n```"


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------

def generate(prompt: str, out_dir: str = "output", backend: str = "mock",
             model: str = "", base_url: str = "", api_key: str = "",
             loops: int = 0, timeout: float = 120.0, verbose: bool = True) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    spec = load_spec()
    system = SYSTEM_PROMPT + "\n\n--- API SPEC (context) ---\n" + spec[:24000]
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    report: Dict[str, Any] = {"prompt": prompt, "backend": backend, "out_dir": out_dir,
                              "attempts": [], "exports": []}
    images: List[str] = []
    code = ""
    for attempt in range(max(loops + 1, 1)):
        t0 = time.time()
        if backend == "mock":
            reply = mock_llm(messages, attempt)
        else:
            reply = call_llm(backend, messages, model, base_url, api_key,
                             images=images if attempt > 0 else None)
        code = _extract_code(reply)
        from .sandbox import run_build_script

        result = run_build_script(code, timeout=timeout)
        attempt_info = {"attempt": attempt, "ok": result["ok"],
                        "error": result["error"], "duration_s": result["duration_s"],
                        "llm_seconds": round(time.time() - t0, 1)}
        report["attempts"].append(attempt_info)
        if verbose:
            print(f"[attempt {attempt}] ok={result['ok']} "
                  f"({attempt_info['duration_s']}s) {result['error'] or ''}")
        if result["ok"]:
            scene = result.get("scene")
            if scene is not None:
                png = os.path.join(out_dir, "contact_sheet.png")
                try:
                    scene.snapshot(png, size=512)
                    report["snapshot"] = png
                    with open(png, "rb") as fh:
                        images = [base64.b64encode(fh.read()).decode()]
                except Exception as exc:  # noqa: BLE001
                    report["snapshot_error"] = str(exc)
                for fmt in ("glb", "obj", "stl"):
                    try:
                        p = scene.export(os.path.join(out_dir, f"model.{fmt}"))
                        report["exports"].append(p)
                    except Exception as exc:  # noqa: BLE001
                        report["exports"].append(f"{fmt}: ERROR {exc}")
                report["summary"] = scene.summary()
            script_path = os.path.join(out_dir, "build_script.py")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            report["script"] = script_path
            break
        # critique loop: feed the error back
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content":
                         f"The script failed: {result['error']}\n"
                         f"stdout: {result['stdout'][-800:]}\n"
                         "Fix the script. Return ONLY the corrected ```python block."})
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ModelForge chatbot agent")
    ap.add_argument("prompt", help="natural language request")
    ap.add_argument("--backend", default="mock",
                    choices=["mock", "openai", "anthropic", "ollama", "zai"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--out", default="output")
    ap.add_argument("--loops", type=int, default=1, help="error-fix / vision loops")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args(argv)
    report = generate(args.prompt, out_dir=args.out, backend=args.backend,
                      model=args.model, base_url=args.base_url,
                      api_key=args.api_key, loops=args.loops,
                      timeout=args.timeout)
    print(json.dumps({k: v for k, v in report.items() if k != "attempts"},
                     indent=1)[:2000])
    ok = any("glb" in e for e in report.get("exports", []))
    print(f"\nDONE: exports={report.get('exports')}" if ok else
          f"\nFAILED: see {os.path.join(args.out, 'report.json')}")
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
