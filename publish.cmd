@echo off
REM ============================================================
REM  Publish ModelForge to GitHub (Windows)
REM  Requires: git + GitHub CLI, logged in once with: gh auth login
REM  Double-click this file from the modelforge folder.
REM ============================================================
cd /d "%~dp0"
git init
git add -A
git commit -m "ModelForge v1.0.0 - AI-native 3D engine (Python + JS editions)"
git branch -M main
gh repo create modelforge --public --source=. --push
echo.
echo Done! Your code is on GitHub. jsDelivr CDN (for chatbots) is now live at:
echo   https://cdn.jsdelivr.net/gh/YOUR_USERNAME/modelforge@main/js/modelforge.js
pause
