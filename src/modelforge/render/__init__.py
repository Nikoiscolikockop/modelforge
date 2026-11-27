"""Headless rendering (no GPU required)."""

from .raster import render_meshes, ViewSpec
from .snapshot import scene_snapshot, mesh_snapshot

__all__ = ["render_meshes", "ViewSpec", "scene_snapshot", "mesh_snapshot"]
