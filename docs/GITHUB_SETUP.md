# GITHUB_SETUP.md — publish ModelForge in 5 commands

## 1. Create the repository

Option A — with the `gh` CLI (logged in):

```bash
cd modelforge
gh repo create modelforge --public --source=. --push
```

Option B — manual:
1. Go to <https://github.com/new>, name it `modelforge`, keep it public, do **not** initialize with a README.
2. Then:

```bash
cd modelforge
git init
git add -A
git commit -m "ModelForge v1.0.0 — AI-native 3D engine (Python + JS editions)"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/modelforge.git
git push -u origin main
```

## 2. Verify CI

The repo ships `.github/workflows/ci.yml` (Python 3.9–3.12 × Linux/macOS/Windows,
plus a **pure-Python no-compiler** job). Check the Actions tab — all green means
the kernel invariants, ops, booleans and exporters pass everywhere.

## 3. Activate the free CDN (this is what chatbots load)

jsDelivr serves any GitHub repo automatically — no signup:

```
https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js
https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/mf-three.js
https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/game_kit.js
https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/chatbot_bridge.js
https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/AI_SDK_SPEC.md
```

Test one of these URLs in a browser after pushing (first load may take a minute
to populate the CDN cache). Pin a release tag for stability:

```bash
git tag v1.0.0 && git push --tags
# then use .../@v1.0.0/js/modelforge.js instead of @main
```

## 4. (Optional) PyPI

```bash
pip install build && python -m build && pip install twine
twine upload dist/*
# then: pip install modelforge3d   (anywhere, no git needed)
```

## 5. (Optional) GitHub Pages for the demo

Settings → Pages → Deploy from branch → `main` + `/ (root)`.
Then your playable demo is at `https://YOUR_USERNAME.github.io/modelforge/web/game.html`.
