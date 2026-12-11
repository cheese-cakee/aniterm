"""Minimal setuptools wheel hook keeping Makefile / CI native builds as the single C/CUDA build truth.

When prebuilt pure C-ABI `.so`/`.dylib`/`.dll` libraries exist inside `aniterm/` (e.g. built by
`CUDA_FATBIN=1 make all` on manylinux, `make cpu` on macOS, or `clang-cl`/`nvcc` on Windows),
tags the wheel cleanly as `py3-none-<platform>` so one wheel serves Python 3.12+ with zero
PyTorch or NumPy runtime dependencies.
"""

from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

PKG = Path(__file__).resolve().parent / "aniterm"
NATIVE_GLOBS = (
    "_core.*",
    "_audio.*",
    "_infer_cuda.*",
    "_ansi.*",
    "_player.*",
    "_glyph_kernels.*",
    "_features_tc.*",
)


def _has_native_libs():
    return any(PKG.glob(pat) for pat in NATIVE_GLOBS)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return _has_native_libs()


class FilteredBuildPy(_build_py):
    """Apply `[tool.setuptools.exclude-package-data]` to `.py` modules when building wheels."""

    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if self.editable_mode:
            return modules
        kept = set(self.exclude_data_files(package, package_dir, [f for _, _, f in modules]))
        return [(p, m, f) for p, m, f in modules if f in kept]


cmdclass = {"build_py": FilteredBuildPy}
if _bdist_wheel is not None:
    class Py3PlatformWheel(_bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = not _has_native_libs()

        def get_tag(self):
            _, _, plat = super().get_tag()
            if _has_native_libs():
                return "py3", "none", plat
            return "py3", "none", "any"

    cmdclass["bdist_wheel"] = Py3PlatformWheel


setup(distclass=BinaryDistribution, cmdclass=cmdclass)
