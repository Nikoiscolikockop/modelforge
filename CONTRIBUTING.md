# Contributing

1. Fork, branch, edit.
2. `pip install -e ".[dev]"` and `pytest tests/ -q` — keep the suite green.
3. Topology-changing code must preserve manifoldness on the reference meshes
   (cube, cylinder, sphere) — add a test proving it.
4. Follow the existing style: typed public functions, docstrings with units
   and conventions, no new dependencies in the core (numpy + pillow only).
