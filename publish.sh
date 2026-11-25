#!/usr/bin/env bash
# Publish ModelForge to GitHub (macOS / Linux).
# Requires: git + GitHub CLI, logged in once with: gh auth login
set -e
cd "$(dirname "$0")"
git init 2>/dev/null || true
git add -A
git commit -m "ModelForge v1.0.0 - AI-native 3D engine (Python + JS editions)" || echo "(nothing new to commit)"
git branch -M main
gh repo create modelforge --public --source=. --push
echo
echo "Done! jsDelivr CDN (for chatbots) is now live at:"
echo "  https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js"
