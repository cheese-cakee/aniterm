"""Setuptools build hook keeping Makefile / CI native builds as the single C/CUDA build truth.

- When prebuilt pure C-ABI `.so`/`.dylib`/`.dll` libraries already exist inside `aniterm/`
  (CI wheels built via `CUDA_FATBIN=1 make all`, `make cpu`, or `clang-cl`/`nvcc`), packages
  them directly without recompiling.
- When building a wheel from a source distribution (`pip install --no-binary aniterm-cli` or
  platforms without a prebuilt wheel), automatically compiles `_core` and `_audio` (plus
  `_infer_cuda` when `nvcc` is available) so installs never succeed silently without native libs.
- Tags platform wheels cleanly as `py3-none-<platform>` so one wheel serves Python 3.12+ with
  zero PyTorch or NumPy runtime dependencies.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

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

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "aniterm"
NATIVE_GLOBS = (
    "_core.*",
    "_audio.*",
    "_infer_cuda.*",
    "_ansi.*",
    "_player.*",
    "_glyph_kernels.*",
    "_features_tc.*",
)


def _has_core_lib():
    return any((PKG / f"_core.{ext}").is_file() for ext in ("so", "dylib", "dll"))


def _has_native_libs():
    return any(PKG.glob(pat) for pat in NATIVE_GLOBS)


def _can_auto_build_native():
    if os.environ.get("ANITERM_BUILD_NATIVE", "1").strip().lower() in ("0", "false", "no"):
        return False
    return (ROOT / "csrc" / "infer_cpu.c").is_file() and (ROOT / "Makefile").is_file()


def _find_nvcc_env():
    env = os.environ.copy()
    if shutil.which("nvcc", path=env.get("PATH")):
        return True, env
    cuda_bin = Path("/usr/local/cuda/bin")
    if (cuda_bin / "nvcc").is_file():
        env["PATH"] = f"{cuda_bin}{os.pathsep}{env.get('PATH', '')}"
        return True, env
    return False, env


def _build_native_windows():
    cc = shutil.which("clang-cl") or shutil.which("cl")
    if not cc:
        raise RuntimeError(
            "Building aniterm from source on Windows requires `clang-cl` or MSVC `cl` on PATH "
            "(or install a prebuilt wheel from PyPI)."
        )
    is_clang = os.path.splitext(os.path.basename(cc.replace("\\", "/")))[0].lower() == "clang-cl"
    core_cmd = [cc, "/O2", "/MD", "/LD"]
    audio_cmd = [cc, "/Os", "/MD", "/LD"]
    if is_clang:
        audio_cmd.append("-Wno-unused-function")
    else:
        # MSVC cl.exe requires explicit C11 + experimental C11 atomics for <stdatomic.h> in csrc/audio.c.
        core_cmd.append("/std:c11")
        audio_cmd += ["/std:c11", "/experimental:c11atomics"]
    core_cmd += ["/Fe:aniterm/_core.dll", "csrc/ansi.c", "csrc/infer_cpu.c"]
    audio_cmd += ["/Fe:aniterm/_audio.dll", "csrc/audio.c", "ole32.lib"]
    subprocess.check_call(core_cmd, cwd=str(ROOT))
    subprocess.check_call(audio_cmd, cwd=str(ROOT))
    for pattern in ("*.lib", "*.exp"):
        for sidecar in PKG.glob(pattern):
            sidecar.unlink(missing_ok=True)
    for obj in ROOT.glob("*.obj"):
        obj.unlink(missing_ok=True)


def _build_native_libs():
    if _has_core_lib():
        return
    if sys.platform == "win32":
        _build_native_windows()
    else:
        make_bin = shutil.which("make") or shutil.which("gmake")
        if not make_bin:
            raise RuntimeError(
                "Building aniterm from source requires `make` and a C compiler (`gcc` or `clang`), "
                "or install a prebuilt wheel from PyPI."
            )
        cuda_pref = os.environ.get("ANITERM_CUDA", "auto").strip().lower()
        has_nvcc, env = _find_nvcc_env()
        want_cuda = cuda_pref not in ("0", "false", "no") and has_nvcc
        if want_cuda:
            try:
                subprocess.check_call([make_bin, "all"], cwd=str(ROOT), env=env)
            except subprocess.CalledProcessError:
                if cuda_pref in ("1", "true", "yes"):
                    raise
                sys.stderr.write(
                    "[aniterm] Warning: CUDA source build failed; falling back to CPU SIMD engine (`make cpu`).\n"
                )
                subprocess.check_call([make_bin, "cpu"], cwd=str(ROOT), env=env)
        else:
            subprocess.check_call([make_bin, "cpu"], cwd=str(ROOT), env=env)
    if not _has_core_lib():
        raise RuntimeError(
            f"Native library build finished without producing {PKG / '_core.*'}. "
            "Install a C compiler (`gcc`/`clang` + `make`) or use a prebuilt wheel."
        )


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return _has_native_libs() or _can_auto_build_native()


class FilteredBuildPy(_build_py):
    """Compile native C/CUDA libraries on sdist builds and exclude dev-only `.py` modules."""

    def run(self):
        if not self.editable_mode and not _has_core_lib() and _can_auto_build_native():
            _build_native_libs()
        super().run()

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
            self.root_is_pure = not (_has_native_libs() or _can_auto_build_native())

        def get_tag(self):
            _, _, plat = super().get_tag()
            if _has_native_libs() or _can_auto_build_native():
                return "py3", "none", plat
            return "py3", "none", "any"

    cmdclass["bdist_wheel"] = Py3PlatformWheel


setup(distclass=BinaryDistribution, cmdclass=cmdclass)
