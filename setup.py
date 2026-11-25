"""Setup for ModelForge.

The pure-Python + NumPy kernel is always installed.  If a C++ compiler and
pybind11 are available at install time, the optional native accelerator
(`modelforge._modelforge_native`) is compiled too; any failure is non-fatal and
ModelForge silently falls back to the NumPy implementations (see
``modelforge/native.py``).

Force the pure-Python build with:  MODELFORGE_NO_NATIVE=1 pip install .
"""

import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _OptionalBuildExt(build_ext):
    """Never let a native build failure break installation."""

    def run(self):
        try:
            super().run()
        except Exception as exc:  # pragma: no cover - toolchain dependent
            self.warn(f"modelforge native extension skipped: {exc}")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:  # pragma: no cover - toolchain dependent
            self.warn(f"modelforge native extension skipped: {exc}")


def _make_ext_modules():
    if os.environ.get("MODELFORGE_NO_NATIVE"):
        return []
    try:
        import pybind11  # noqa: WPS433 (optional at build time)
    except ImportError:
        return []
    return [
        Extension(
            "modelforge._modelforge_native",
            sources=["native/modelforge_native.cpp"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fvisibility=hidden"],
        )
    ]


setup(ext_modules=_make_ext_modules(), cmdclass={"build_ext": _OptionalBuildExt})
