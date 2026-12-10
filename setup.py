"""Minimal setuptools wheel hook keeping Makefile as the single C/CUDA build truth.

When prebuilt pure C-ABI `.so`/`.dylib` libraries exist inside `aniterm/` (e.g. built by
`CUDA_FATBIN=1 make all` on manylinux or `make cpu` on macOS), tags the wheel cleanly as
`py3-none-<platform>` so one wheel serves Python 3.12+ across all PyTorch versions.
"""

from pathlib import Path
from setuptools import setup
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

PKG = Path(__file__).resolve().parent / "aniterm"
NATIVE_GLOBS = ("_ansi.*", "_player.*", "_audio.*", "_glyph_kernels.*", "_features_tc.*")


def _has_native_libs():
    return any(PKG.glob(pat) for pat in NATIVE_GLOBS)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return _has_native_libs()


cmdclass = {}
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
