"""Repo loader: fetch the AI contract (AI_SDK_SPEC.md) for chatbots.

    python -m modelforge.tools.loaders --url https://github.com/USER/modelforge
    python -m modelforge.tools.loaders --local .

Prints the spec to stdout (chatbots with code execution can capture it) or
writes it to a file with --out.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

FILES = ["AI_SDK_SPEC.md", "llms.txt", "README.md"]


def fetch_raw(repo_url: str, branch: str = "main") -> str:
    base = repo_url.rstrip("/")
    if "github.com" in base:
        base = base.replace("github.com", "raw.githubusercontent.com")
    parts = []
    for name in FILES:
        url = f"{base}/{branch}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                parts.append(f"### {name}\n\n" + resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            parts.append(f"### {name}\n\n(failed to fetch: {exc})")
    return "\n\n---\n\n".join(parts)


def load_local(root: str) -> str:
    parts = []
    for name in FILES:
        p = os.path.join(root, name)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as fh:
                parts.append(f"### {name}\n\n" + fh.read())
    return "\n\n---\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="GitHub repo URL (fetches raw files)")
    ap.add_argument("--local", help="local repo root")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--out", help="write combined context to this file")
    args = ap.parse_args(argv)
    text = fetch_raw(args.url, args.branch) if args.url else load_local(args.local or ".")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {args.out} ({len(text)} chars)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
