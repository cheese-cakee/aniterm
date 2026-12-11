"""Zero-dependency native shared-library loader and CUDA driver/device prober for aniterm.

Rules:
- Pure Python stdlib only (NEVER imports torch or numpy).
- Probes ONLY the platform-native extension (`.dll` on Windows, `.dylib` on macOS, `.so` elsewhere).
- Wraps Windows `ctypes.CDLL` in `os.add_dll_directory(str(pkg_dir))`.
- Pre-probes NVIDIA driver (`nvcuda.dll` / `libcuda.so.1` / WSL2 `/usr/lib/wsl/lib/libcuda.so.1`)
  before loading `_infer_cuda` with `RTLD_LOCAL`.
"""

import ctypes
import functools
import os
from pathlib import Path
import sys

_PKG_DIR = Path(__file__).resolve().parent
_CUDA_DRIVER_HANDLE = None


class AnitermInferInfo(ctypes.Structure):
    """Exact ctypes mirror of `aniterm_infer_info_t` in `csrc/aniterm_infer.h`."""

    _fields_ = [
        ("version", ctypes.c_int),
        ("width", ctypes.c_int),
        ("unet_width", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("n_glyphs", ctypes.c_int),
        ("use_rerank", ctypes.c_int),
        ("use_film", ctypes.c_int),
        ("has_tc", ctypes.c_int),
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("vram_bytes", ctypes.c_size_t),
        ("backend", ctypes.c_char * 64),
    ]


class AnitermCudaProbe(ctypes.Structure):
    """Exact ctypes mirror of `aniterm_cuda_probe_t` in `csrc/aniterm_infer.h`."""

    _fields_ = [
        ("available", ctypes.c_int),
        ("device_count", ctypes.c_int),
        ("major", ctypes.c_int),
        ("minor", ctypes.c_int),
        ("has_tc", ctypes.c_int),
        ("driver_ver", ctypes.c_int),
        ("runtime_ver", ctypes.c_int),
        ("total_vram", ctypes.c_size_t),
        ("name", ctypes.c_char * 256),
    ]


def native_ext() -> str:
    """Return ONLY the platform-native shared-library extension."""
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def native_lib_path(stem: str) -> Path:
    """Return the expected path of a compiled native library inside the `aniterm` package."""
    return _PKG_DIR / f"{stem}{native_ext()}"


def _load_cdll(path: Path, *, use_errno: bool = False, mode: int | None = None) -> ctypes.CDLL:
    """Load a compiled shared library at `path`, handling Windows DLL search paths cleanly."""
    if not path.is_file():
        raise OSError(f"Native library not found: {path}")
    kwargs = {"use_errno": bool(use_errno)}
    if os.name == "nt":
        if hasattr(os, "add_dll_directory"):
            with os.add_dll_directory(str(path.parent)):
                return ctypes.CDLL(str(path), **kwargs)
        return ctypes.CDLL(str(path), **kwargs)
    if mode is not None:
        kwargs["mode"] = mode
    return ctypes.CDLL(str(path), **kwargs)


@functools.cache
def load_core_lib() -> ctypes.CDLL:
    """Load unified `_core{ext}` with graceful fallback to legacy `_ansi{ext}`."""
    core_path = native_lib_path("_core")
    core_err = None
    if core_path.is_file():
        try:
            return _load_cdll(core_path, use_errno=True)
        except OSError as exc:
            core_err = exc
    ansi_path = native_lib_path("_ansi")
    if ansi_path.is_file():
        return _load_cdll(ansi_path, use_errno=True)
    if core_err is not None:
        raise core_err
    raise OSError(f"Native library not found: {core_path}")


@functools.cache
def load_player_lib() -> ctypes.CDLL:
    """Load player reader symbols from unified `_core{ext}` if present, else legacy `_player{ext}`."""
    try:
        core = load_core_lib()
        if hasattr(core, "aniterm_reader_create_ex"):
            return core
    except OSError:
        pass
    return _load_cdll(native_lib_path("_player"), use_errno=True)


@functools.cache
def load_audio_lib() -> ctypes.CDLL:
    """Load `_audio{ext}` (native miniaudio playback engine)."""
    return _load_cdll(native_lib_path("_audio"), use_errno=True)


def _probe_cuda_driver() -> None:
    """Verify an NVIDIA CUDA driver library is loadable before opening `_infer_cuda`."""
    global _CUDA_DRIVER_HANDLE
    if _CUDA_DRIVER_HANDLE is not None:
        return
    if sys.platform == "darwin":
        raise OSError("CUDA is not supported on macOS")
    if sys.platform == "win32":
        _CUDA_DRIVER_HANDLE = ctypes.WinDLL("nvcuda.dll")
        return
    try:
        _CUDA_DRIVER_HANDLE = ctypes.CDLL("libcuda.so.1")
    except OSError:
        wsl_lib = "/usr/lib/wsl/lib/libcuda.so.1"
        if os.path.isfile(wsl_lib):
            _CUDA_DRIVER_HANDLE = ctypes.CDLL(wsl_lib, mode=ctypes.RTLD_GLOBAL)
        else:
            raise


@functools.cache
def load_cuda_lib() -> ctypes.CDLL:
    """Pre-probe the NVIDIA driver and load `_infer_cuda{ext}` with `RTLD_LOCAL`."""
    _probe_cuda_driver()
    mode = getattr(ctypes, "RTLD_LOCAL", None) if os.name != "nt" else None
    lib = _load_cdll(native_lib_path("_infer_cuda"), use_errno=False, mode=mode)
    if hasattr(lib, "aniterm_cuda_probe"):
        lib.aniterm_cuda_probe.argtypes = [ctypes.c_int, ctypes.POINTER(AnitermCudaProbe)]
        lib.aniterm_cuda_probe.restype = ctypes.c_int
    return lib


def probe_cuda(device_id: int = 0) -> dict:
    """Probe native CUDA availability and device capabilities via `aniterm_cuda_probe` (zero PyTorch)."""
    empty = {
        "available": False,
        "name": "",
        "major": 0,
        "minor": 0,
        "has_tc": False,
        "total_vram": 0,
        "driver_ver": 0,
        "runtime_ver": 0,
    }
    try:
        lib = load_cuda_lib()
        fn = getattr(lib, "aniterm_cuda_probe", None)
        if fn is None:
            return empty
        info = AnitermCudaProbe()
        rc = fn(int(device_id), ctypes.byref(info))
    except OSError:
        return empty

    avail = bool(rc == 0 and info.available)
    if not avail:
        return {
            **empty,
            "driver_ver": int(info.driver_ver),
            "runtime_ver": int(info.runtime_ver),
        }
    raw_name = bytes(info.name).split(b"\0", 1)[0]
    return {
        "available": True,
        "name": raw_name.decode("utf-8", errors="replace"),
        "major": int(info.major),
        "minor": int(info.minor),
        "has_tc": bool(info.has_tc),
        "total_vram": int(info.total_vram),
        "driver_ver": int(info.driver_ver),
        "runtime_ver": int(info.runtime_ver),
    }
