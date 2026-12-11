"""Zero-PyTorch, zero-NumPy native GlyphNetV3 inference wrapper (`NativeRenderer`).

Wraps the unified C ABI in `csrc/aniterm_infer.h`:
  - CUDA backend (`_infer_cuda{ext}`): Tensor Core WMMA / SIMT + pinned double-buffered host slots
  - CPU backend (`_core{ext}`): AVX2 / NEON / Apple Accelerate + 64B-aligned double-buffered host slots
"""

import ctypes
import functools
import os
from pathlib import Path

from aniterm._native import (
    AnitermInferInfo,
    load_core_lib,
    load_cuda_lib,
    probe_cuda,
)
from aniterm.weights import inspect_safetensors_header, resolve_net_path

CELL_H = 12
CELL_W = 6
CELL_PIXELS = CELL_H * CELL_W

_ERR_NAMES = {
    0: "ANITERM_OK",
    -1: "ANITERM_ERR_INVALID",
    -2: "ANITERM_ERR_OOM",
    -3: "ANITERM_ERR_IO",
    -4: "ANITERM_ERR_FORMAT",
    -5: "ANITERM_ERR_NO_CUDA",
    -6: "ANITERM_ERR_CUDA_RUNTIME",
    -7: "ANITERM_ERR_UNSUPPORTED",
}

_LEGACY_PT_ERROR = (
    "Legacy .pt checkpoint requires PyTorch (`pip install aniterm-cli[train]`) "
    "or convert once to .safetensors"
)


class _CtypesData:
    __slots__ = ("data",)

    def __init__(self, data: int):
        self.data = int(data)


class _Flags:
    __slots__ = ()
    c_contiguous = True


_C_FLAGS = _Flags()

_DTYPE_META = {
    ctypes.c_uint8: ("uint8", "B"),
    ctypes.c_int64: ("int64", "q"),
    ctypes.c_float: ("float32", "f"),
}


@functools.lru_cache(maxsize=64)
def _nd_ctypes_cls(ctype, shape: tuple[int, ...]):
    """Build a cached multi-dimensional ctypes.Array subclass with ndarray-like metadata & PEP-3118 buffer support."""
    shape_t = tuple(int(d) for d in shape)
    base = ctype
    for d in reversed(shape_t):
        base = base * d
    dt_name, fmt = _DTYPE_META[ctype]
    size_v = 1
    for d in shape_t:
        size_v *= d
    itemsize_v = ctypes.sizeof(ctype)
    nbytes_v = size_v * itemsize_v
    ndim_v = len(shape_t)

    class _NativeArray(base):
        __slots__ = ("_owner", "_ctypes_proxy")
        shape = shape_t
        ndim = ndim_v
        size = size_v
        nbytes = nbytes_v
        dtype = dt_name
        itemsize = itemsize_v
        flags = _C_FLAGS

        @property
        def ctypes(self):
            proxy = getattr(self, "_ctypes_proxy", None)
            if proxy is None:
                proxy = _CtypesData(ctypes.addressof(self))
                self._ctypes_proxy = proxy
            return proxy

        def data_ptr(self) -> int:
            return ctypes.addressof(self)

        def memoryview(self) -> memoryview:
            return memoryview(self).cast("B").cast(fmt, shape=shape_t)

        def tobytes(self) -> bytes:
            return bytes(memoryview(self).cast("B"))

        def tolist(self):
            return self.memoryview().tolist()

        def copy(self):
            out = type(self)()
            ctypes.memmove(ctypes.addressof(out), ctypes.addressof(self), nbytes_v)
            return out

        def reshape(self, *new_shape):
            if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
                new_shape = tuple(new_shape[0])
            dims = [int(d) for d in new_shape]
            neg = [i for i, d in enumerate(dims) if d == -1]
            if len(neg) > 1:
                raise ValueError("can only specify one unknown dimension")
            if neg:
                known = 1
                for i, d in enumerate(dims):
                    if i != neg[0]:
                        known *= d
                if known <= 0 or size_v % known != 0:
                    raise ValueError(f"cannot reshape array of size {size_v} into shape {tuple(dims)}")
                dims[neg[0]] = size_v // known
            prod = 1
            for d in dims:
                prod *= d
            if prod != size_v:
                raise ValueError(f"cannot reshape array of size {size_v} into shape {tuple(dims)}")
            view_cls = _nd_ctypes_cls(ctype, tuple(dims))
            view = view_cls.from_address(ctypes.addressof(self))
            view._owner = self
            return view

    return _NativeArray


def _alloc_array(ctype, shape: tuple[int, ...]):
    return _nd_ctypes_cls(ctype, shape)()


def _view_array(ctype, shape: tuple[int, ...], ptr: int, owner):
    arr = _nd_ctypes_cls(ctype, shape).from_address(int(ptr))
    arr._owner = owner
    return arr


def _err_desc(code: int) -> str:
    return _ERR_NAMES.get(int(code), f"ANITERM_ERR({code})")


def _bind_cpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_aniterm_cpu_bound", False):
        return lib
    lib.aniterm_cpu_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.aniterm_cpu_create.restype = ctypes.c_void_p
    lib.aniterm_cpu_destroy.argtypes = [ctypes.c_void_p]
    lib.aniterm_cpu_destroy.restype = None
    lib.aniterm_cpu_resize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.aniterm_cpu_resize.restype = ctypes.c_int
    lib.aniterm_cpu_get_input_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.aniterm_cpu_get_input_slots.restype = ctypes.c_int
    lib.aniterm_cpu_set_params.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.aniterm_cpu_set_params.restype = None
    lib.aniterm_cpu_reset.argtypes = [ctypes.c_void_p]
    lib.aniterm_cpu_reset.restype = None
    lib.aniterm_cpu_render_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aniterm_cpu_render_slot.restype = ctypes.c_int
    lib.aniterm_cpu_render_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aniterm_cpu_render_host.restype = ctypes.c_int
    lib.aniterm_cpu_sync_shown.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.aniterm_cpu_sync_shown.restype = ctypes.c_int
    lib.aniterm_cpu_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AnitermInferInfo)]
    lib.aniterm_cpu_get_info.restype = ctypes.c_int
    lib.aniterm_cpu_get_masks.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_cpu_get_masks.restype = ctypes.c_int
    lib._aniterm_cpu_bound = True
    return lib


def _bind_cuda_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_aniterm_cuda_bound", False):
        return lib
    lib.aniterm_cuda_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.aniterm_cuda_create.restype = ctypes.c_void_p
    lib.aniterm_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.aniterm_cuda_destroy.restype = None
    lib.aniterm_cuda_resize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.aniterm_cuda_resize.restype = ctypes.c_int
    lib.aniterm_cuda_get_input_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.aniterm_cuda_get_input_slots.restype = ctypes.c_int
    lib.aniterm_cuda_set_params.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.aniterm_cuda_set_params.restype = None
    lib.aniterm_cuda_reset.argtypes = [ctypes.c_void_p]
    lib.aniterm_cuda_reset.restype = None
    lib.aniterm_cuda_render_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aniterm_cuda_render_slot.restype = ctypes.c_int
    lib.aniterm_cuda_render_host.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.aniterm_cuda_render_host.restype = ctypes.c_int
    lib.aniterm_cuda_sync_shown.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.aniterm_cuda_sync_shown.restype = ctypes.c_int
    lib.aniterm_cuda_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(AnitermInferInfo)]
    lib.aniterm_cuda_get_info.restype = ctypes.c_int
    lib.aniterm_cuda_get_masks.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_cuda_get_masks.restype = ctypes.c_int
    lib._aniterm_cuda_bound = True
    return lib


def native_cuda_available(device_id: int = 0) -> bool:
    """Return True if the zero-PyTorch native CUDA inference engine and an NVIDIA GPU are available."""
    try:
        return bool(probe_cuda(device_id=device_id).get("available", False))
    except Exception:
        return False


def native_cpu_available() -> bool:
    """Return True if the zero-PyTorch native CPU/Accelerate inference engine (`_core`) is available."""
    try:
        lib = load_core_lib()
        return hasattr(lib, "aniterm_cpu_create")
    except OSError:
        return False


def _dtype_matches(dt, expected_dtype: str) -> bool:
    if dt is None or expected_dtype is None:
        return True
    s = str(dt)
    return s == expected_dtype or s == f"torch.{expected_dtype}"


def _buf_ptr_keepalive(buf, *, expected_dtype: str | None = None, expected_nbytes: int | None = None):
    """Extract (raw_ptr_int, keepalive_obj) from a ctypes array, memoryview, bytes/bytearray, ndarray, or Tensor."""
    if isinstance(buf, ctypes.Array):
        if expected_dtype is not None and not _dtype_matches(getattr(buf, "dtype", None), expected_dtype):
            raise ValueError(f"Expected dtype {expected_dtype}, got {getattr(buf, 'dtype', None)}")
        nbytes = ctypes.sizeof(buf)
        if expected_nbytes is not None and nbytes != expected_nbytes:
            raise ValueError(f"Expected {expected_nbytes} bytes, got {nbytes}")
        return ctypes.addressof(buf), buf

    if hasattr(buf, "ctypes") and hasattr(buf.ctypes, "data"):
        dt = getattr(buf, "dtype", None)
        if dt is None:
            dt = getattr(buf, "dtype_name", None)
        if expected_dtype is not None and not _dtype_matches(dt, expected_dtype):
            raise ValueError(f"Expected dtype {expected_dtype}, got {dt}")
        flags = getattr(buf, "flags", None)
        if flags is not None and not getattr(flags, "c_contiguous", True):
            raw = buf.tobytes(order="C")
            if expected_nbytes is not None and len(raw) != expected_nbytes:
                raise ValueError(f"Expected {expected_nbytes} bytes, got {len(raw)}")
            return ctypes.cast(raw, ctypes.c_void_p).value, raw
        nbytes = getattr(buf, "nbytes", None)
        if expected_nbytes is not None and nbytes is not None and int(nbytes) != expected_nbytes:
            raise ValueError(f"Expected {expected_nbytes} bytes, got {nbytes}")
        return int(buf.ctypes.data), buf

    if callable(getattr(buf, "data_ptr", None)):
        if expected_dtype is not None and not _dtype_matches(getattr(buf, "dtype", None), expected_dtype):
            raise ValueError(f"Expected dtype {expected_dtype}, got {getattr(buf, 'dtype', None)}")
        dev = getattr(buf, "device", None)
        if dev is not None and getattr(dev, "type", "cpu") != "cpu":
            buf = buf.cpu()
        if hasattr(buf, "is_contiguous") and not buf.is_contiguous():
            buf = buf.contiguous()
        if hasattr(buf, "numel") and hasattr(buf, "element_size"):
            nbytes = int(buf.numel()) * int(buf.element_size())
            if expected_nbytes is not None and nbytes != expected_nbytes:
                raise ValueError(f"Expected {expected_nbytes} bytes, got {nbytes}")
        return int(buf.data_ptr()), buf

    if isinstance(buf, bytes):
        if expected_nbytes is not None and len(buf) != expected_nbytes:
            raise ValueError(f"Expected {expected_nbytes} bytes, got {len(buf)}")
        return ctypes.cast(buf, ctypes.c_void_p).value, buf

    if isinstance(buf, (bytearray, memoryview)):
        mv = memoryview(buf)
        if expected_nbytes is not None and mv.nbytes != expected_nbytes:
            raise ValueError(f"Expected {expected_nbytes} bytes, got {mv.nbytes}")
        if mv.c_contiguous and not mv.readonly:
            mv_b = mv.cast("B")
            arr = (ctypes.c_uint8 * len(mv_b)).from_buffer(mv_b)
            return ctypes.addressof(arr), (arr, mv_b, buf)
        raw = mv.tobytes()
        return ctypes.cast(raw, ctypes.c_void_p).value, raw

    raise TypeError(f"Unsupported buffer type {type(buf).__name__}")


def _buf_ptr(buf) -> int:
    """Return the raw host memory address of `buf` (zero-copy for ctypes, memoryview, ndarray, Tensor)."""
    ptr, _ = _buf_ptr_keepalive(buf)
    return ptr


def _shape_to_grid(shape) -> tuple[int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame shape, got {shape!r}")
    h, w, c = int(shape[0]), int(shape[1]), int(shape[2])
    if c != 3 or h <= 0 or w <= 0 or (h % CELL_H) != 0 or (w % CELL_W) != 0:
        raise ValueError(
            f"Frame shape {(h, w, c)} must have 3 channels and be divisible by cell size ({CELL_H}, {CELL_W})"
        )
    return h // CELL_H, w // CELL_W


def _parse_device(device: str, default_device_id: int) -> tuple[str, int]:
    dev = (device or "auto").strip().lower()
    if dev in ("auto", "cpu", "cuda"):
        return dev, int(default_device_id)
    if dev.startswith("cuda:"):
        idx_s = dev.split(":", 1)[1]
        if idx_s.isdigit():
            return "cuda", int(idx_s)
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cuda', 'cuda:N', or 'cpu'")


def _sniff_legacy_pt(path: Path) -> bool:
    if path.suffix.lower() in (".pt", ".pth"):
        return True
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"PK\x03\x04"
    except OSError:
        return False


def _alloc_cells(rows: int, cols: int):
    from aniterm.cells import Cells

    if hasattr(Cells, "alloc"):
        return Cells.alloc(rows, cols)
    return Cells(
        _alloc_array(ctypes.c_int64, (rows, cols)),
        _alloc_array(ctypes.c_uint8, (rows, cols, 3)),
        _alloc_array(ctypes.c_uint8, (rows, cols, 3)),
    )


class NativeRenderer:
    """Zero-PyTorch, zero-NumPy native GlyphNetV3 renderer (CUDA Tensor Cores/SIMT or CPU/Accelerate)."""

    def __init__(
        self,
        ckpt_path,
        *,
        glyph_tier: str = "auto",
        lam: float = 0.0,
        keep_bias: float = 0.0,
        device: str = "auto",
        env=None,
        offline: bool = False,
        device_id: int = 0,
        n_threads: int = 0,
    ):
        # Initialize handle state first so close()/__del__() are always safe if __init__ raises.
        self._ctx = None
        self._lib = None
        self._backend_kind = None
        self._fn_destroy = None
        self._fn_resize = None
        self._fn_get_input_slots = None
        self._fn_set_params = None
        self._fn_reset = None
        self._fn_render_slot = None
        self._fn_render_host = None
        self._fn_sync_shown = None
        self._fn_get_info = None
        self._fn_get_masks = None
        self._shape = None
        self._grid = None
        self._slot_ptrs = (0, 0)
        self._slot_gen = 0

        path = resolve_net_path(ckpt_path, offline=offline)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        if _sniff_legacy_pt(path):
            raise RuntimeError(_LEGACY_PT_ERROR)

        header, metadata, _data_base, _file_size = inspect_safetensors_header(path)
        masks_entry = header.get("masks")
        if masks_entry is None or len(masks_entry["shape"]) < 1:
            raise RuntimeError(f"Checkpoint {path} is missing a valid 'masks' tensor (v3 .safetensors required)")
        raw_glyphs = int(masks_entry["shape"][0])

        from aniterm.glyphs import resolve_glyph_tier

        resolved_tier, reason, keep_indices, glyph_chars = resolve_glyph_tier(raw_glyphs, glyph_tier, env=env)

        subset_arr = None
        n_subset = 0
        if keep_indices is not None and not (
            len(keep_indices) == raw_glyphs and all(int(v) == i for i, v in enumerate(keep_indices))
        ):
            n_subset = len(keep_indices)
            subset_arr = (ctypes.c_int32 * n_subset)(*(int(i) for i in keep_indices))

        dev_mode, dev_id = _parse_device(device, device_id)
        path_bytes = os.fsencode(path)
        lam_f = float(lam)
        kb_f = float(keep_bias)
        cuda_err = None

        if dev_mode in ("auto", "cuda"):
            probe = probe_cuda(device_id=dev_id)
            if probe.get("available"):
                try:
                    cuda_lib = _bind_cuda_lib(load_cuda_lib())
                    err = ctypes.c_int(0)
                    ctx = cuda_lib.aniterm_cuda_create(
                        path_bytes,
                        int(dev_id),
                        subset_arr,
                        int(n_subset),
                        ctypes.c_float(lam_f),
                        ctypes.c_float(kb_f),
                        ctypes.byref(err),
                    )
                    if ctx:
                        self._ctx = ctx
                        self._lib = cuda_lib
                        self._backend_kind = "cuda"
                        self._fn_destroy = cuda_lib.aniterm_cuda_destroy
                        self._fn_resize = cuda_lib.aniterm_cuda_resize
                        self._fn_get_input_slots = cuda_lib.aniterm_cuda_get_input_slots
                        self._fn_set_params = cuda_lib.aniterm_cuda_set_params
                        self._fn_reset = cuda_lib.aniterm_cuda_reset
                        self._fn_render_slot = cuda_lib.aniterm_cuda_render_slot
                        self._fn_render_host = cuda_lib.aniterm_cuda_render_host
                        self._fn_sync_shown = cuda_lib.aniterm_cuda_sync_shown
                        self._fn_get_info = cuda_lib.aniterm_cuda_get_info
                        self._fn_get_masks = cuda_lib.aniterm_cuda_get_masks
                    else:
                        cuda_err = f"aniterm_cuda_create failed (err={err.value}: {_err_desc(err.value)})"
                except OSError as exc:
                    cuda_err = str(exc)
            else:
                cuda_err = "no usable NVIDIA CUDA GPU or `_infer_cuda` library found"

            if self._ctx is None and dev_mode == "cuda":
                raise RuntimeError(f"CUDA device requested but failed to initialize: {cuda_err}")

        if self._ctx is None:
            try:
                core_lib = load_core_lib()
            except OSError as exc:
                raise RuntimeError(f"Native CPU inference library `_core` could not be loaded: {exc}") from exc
            if not hasattr(core_lib, "aniterm_cpu_create"):
                raise RuntimeError("Loaded `_core` library does not export `aniterm_cpu_create`; rebuild with `make`")
            _bind_cpu_lib(core_lib)
            err = ctypes.c_int(0)
            ctx = core_lib.aniterm_cpu_create(
                path_bytes,
                subset_arr,
                int(n_subset),
                ctypes.c_float(lam_f),
                ctypes.c_float(kb_f),
                int(n_threads),
                ctypes.byref(err),
            )
            if not ctx:
                raise RuntimeError(
                    f"aniterm_cpu_create failed for {path} (err={err.value}: {_err_desc(err.value)})"
                )
            self._ctx = ctx
            self._lib = core_lib
            self._backend_kind = "cpu"
            self._fn_destroy = core_lib.aniterm_cpu_destroy
            self._fn_resize = core_lib.aniterm_cpu_resize
            self._fn_get_input_slots = core_lib.aniterm_cpu_get_input_slots
            self._fn_set_params = core_lib.aniterm_cpu_set_params
            self._fn_reset = core_lib.aniterm_cpu_reset
            self._fn_render_slot = core_lib.aniterm_cpu_render_slot
            self._fn_render_host = core_lib.aniterm_cpu_render_host
            self._fn_sync_shown = core_lib.aniterm_cpu_sync_shown
            self._fn_get_info = core_lib.aniterm_cpu_get_info
            self._fn_get_masks = core_lib.aniterm_cpu_get_masks

        try:
            info = AnitermInferInfo()
            rc = self._fn_get_info(self._ctx, ctypes.byref(info))
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_get_info failed ({_err_desc(rc)})")

            self.version = int(info.version)
            self.width = int(info.width)
            self.unet_width = int(info.unet_width)
            self.depth = int(info.depth)
            self.n_glyphs = int(info.n_glyphs)
            self.use_rerank = bool(info.use_rerank)
            self.use_film = bool(info.use_film)
            self.has_tc = bool(info.has_tc)
            self.vram_bytes = int(info.vram_bytes)
            self.backend = bytes(info.backend).split(b"\0", 1)[0].decode("utf-8", errors="replace")
            self.device = "cuda" if self._backend_kind == "cuda" else "cpu"
            self.ckpt_path = path
            self.metadata = metadata
            self.lam = lam_f
            self.keep_bias = kb_f
            self.glyph_tier = resolved_tier
            self.glyph_tier_reason = reason
            self.glyph_chars = tuple(glyph_chars) if glyph_chars is not None else None

            masks_arr = _alloc_array(ctypes.c_float, (self.n_glyphs, CELL_H, CELL_W))
            rc = self._fn_get_masks(self._ctx, masks_arr.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_get_masks failed ({_err_desc(rc)})")
            self.masks = masks_arr
            self.masks_flat = masks_arr.reshape(self.n_glyphs * CELL_PIXELS)
            self.masks_f32_bytes = masks_arr.tobytes()
        except BaseException:
            self.close()
            raise

    def _check_open(self) -> None:
        if self._ctx is None:
            raise RuntimeError("NativeRenderer has been closed")

    def _frame_nbytes(self) -> int:
        if self._shape is None:
            raise RuntimeError("staging_buffer(shape) must be called before rendering")
        h, w, c = self._shape
        return h * w * c

    def _stamp_slot_view(self, ptr: int):
        v = _view_array(ctypes.c_uint8, self._shape, ptr, self)
        v._slot_gen = self._slot_gen
        return v

    @property
    def staging(self):
        """Return a fresh view over slot 0 without holding a self->view->_owner->self reference cycle."""
        if self._ctx is None or self._shape is None or not self._slot_ptrs[0]:
            return None
        return self._stamp_slot_view(self._slot_ptrs[0])

    def _make_slot_views(self):
        return (
            self._stamp_slot_view(self._slot_ptrs[0]),
            self._stamp_slot_view(self._slot_ptrs[1]),
        )

    def _ensure_size(self, shape):
        shape_t = tuple(int(d) for d in shape)
        rows, cols = _shape_to_grid(shape_t)
        if self._shape == shape_t and self._slot_ptrs[0] and self._slot_ptrs[1]:
            return self._make_slot_views()
        # Invalidate cached geometry & slot pointers BEFORE resize because C frees old slabs first.
        self._shape = None
        self._grid = None
        self._slot_ptrs = (0, 0)
        self._slot_gen += 1
        rc = self._fn_resize(self._ctx, rows, cols)
        if rc != 0:
            raise RuntimeError(
                f"aniterm_{self._backend_kind}_resize({rows}, {cols}) failed ({_err_desc(rc)})"
            )
        p0 = ctypes.c_void_p()
        p1 = ctypes.c_void_p()
        fbytes = ctypes.c_size_t()
        rc = self._fn_get_input_slots(self._ctx, ctypes.byref(p0), ctypes.byref(p1), ctypes.byref(fbytes))
        if rc != 0 or not p0.value or not p1.value:
            raise RuntimeError(
                f"aniterm_{self._backend_kind}_get_input_slots failed ({_err_desc(rc)})"
            )
        expected = shape_t[0] * shape_t[1] * 3
        if int(fbytes.value) != expected:
            raise RuntimeError(
                f"Input slot size mismatch: C reported {fbytes.value} bytes, expected {expected}"
            )
        self._shape = shape_t
        self._grid = (rows, cols)
        self._slot_ptrs = (int(p0.value), int(p1.value))

        info = AnitermInferInfo()
        if self._fn_get_info(self._ctx, ctypes.byref(info)) == 0:
            self.vram_bytes = int(info.vram_bytes)
        return self._make_slot_views()

    def staging_buffer(self, shape):
        """Allocate/resize to (H, W, 3) and return slot-0 uint8 host buffer (supports .ctypes.data & memoryview)."""
        self._check_open()
        return self._ensure_size(shape)[0]

    def alloc_staging_pair(self, shape):
        """Allocate/resize to (H, W, 3) and return (slot0, slot1) backed by pinned CUDA / 64B-aligned CPU RAM."""
        self._check_open()
        return self._ensure_size(shape)

    def _alloc_owned_cells(self):
        rows, cols = self._grid
        return _alloc_cells(rows, cols)

    def _check_not_stale_view(self, buf) -> None:
        if getattr(buf, "_owner", None) is self:
            ptr = ctypes.addressof(buf) if isinstance(buf, ctypes.Array) else int(buf.ctypes.data)
            bshape = getattr(buf, "shape", None)
            shape_mismatch = bshape is not None and tuple(int(d) for d in bshape) != self._shape
            if (
                ptr not in self._slot_ptrs
                or shape_mismatch
                or getattr(buf, "_slot_gen", None) != self._slot_gen
            ):
                raise RuntimeError(
                    "Stale staging buffer from a previous NativeRenderer grid size; "
                    "call staging_buffer()/alloc_staging_pair() again"
                )

    def render_staged(self, frame=None):
        """Render slot 0 (if frame is None), zero-copy slot s (if frame matches slot ptr), or host buffer."""
        self._check_open()
        if frame is None:
            if self._shape is None or not self._slot_ptrs[0]:
                raise RuntimeError("staging_buffer(shape) must be called before render_staged()")
            cells = self._alloc_owned_cells()
            rc = self._fn_render_slot(
                self._ctx, 0, cells.glyph.ctypes.data, cells.fg.ctypes.data, cells.bg.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_render_slot(0) failed ({_err_desc(rc)})")
            return cells

        self._check_not_stale_view(frame)
        if hasattr(frame, "shape"):
            fshape = tuple(int(d) for d in frame.shape)
            if self._shape != fshape:
                self._ensure_size(fshape)
        elif self._shape is None:
            raise ValueError("frame must expose .shape or staging_buffer(shape) must be called first")

        ptr, _keepalive = _buf_ptr_keepalive(
            frame, expected_dtype="uint8", expected_nbytes=self._frame_nbytes()
        )
        cells = self._alloc_owned_cells()
        g_ptr, fg_ptr, bg_ptr = cells.glyph.ctypes.data, cells.fg.ctypes.data, cells.bg.ctypes.data
        if ptr == self._slot_ptrs[0]:
            rc = self._fn_render_slot(self._ctx, 0, g_ptr, fg_ptr, bg_ptr)
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_render_slot(0) failed ({_err_desc(rc)})")
        elif ptr == self._slot_ptrs[1]:
            rc = self._fn_render_slot(self._ctx, 1, g_ptr, fg_ptr, bg_ptr)
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_render_slot(1) failed ({_err_desc(rc)})")
        else:
            rc = self._fn_render_host(self._ctx, ptr, g_ptr, fg_ptr, bg_ptr)
            if rc != 0:
                raise RuntimeError(f"aniterm_{self._backend_kind}_render_host failed ({_err_desc(rc)})")
        return cells

    def __call__(self, image):
        """Resize if shape changed and render an (H, W, 3) uint8 RGB image into owned Cells."""
        self._check_open()
        self._check_not_stale_view(image)
        if hasattr(image, "shape"):
            shape = tuple(int(d) for d in image.shape)
            if self._shape != shape:
                self._ensure_size(shape)
        elif self._shape is None:
            raise ValueError("image must expose .shape or staging_buffer(shape) must be called first")

        ptr, _keepalive = _buf_ptr_keepalive(
            image, expected_dtype="uint8", expected_nbytes=self._frame_nbytes()
        )
        cells = self._alloc_owned_cells()
        rc = self._fn_render_host(
            self._ctx, ptr, cells.glyph.ctypes.data, cells.fg.ctypes.data, cells.bg.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"aniterm_{self._backend_kind}_render_host failed ({_err_desc(rc)})")
        return cells

    def sync_shown(self, shown_cells) -> None:
        """Push terminal-shown (tolerance-snapped) Cells back into native temporal state."""
        if self._ctx is None or shown_cells is None or self._grid is None:
            return
        rows, cols = self._grid
        g = getattr(shown_cells, "glyph", None)
        fg = getattr(shown_cells, "fg", None)
        bg = getattr(shown_cells, "bg", None)
        if g is None or fg is None or bg is None:
            return
        if (
            tuple(getattr(g, "shape", ())) != (rows, cols)
            or tuple(getattr(fg, "shape", ())) != (rows, cols, 3)
            or tuple(getattr(bg, "shape", ())) != (rows, cols, 3)
        ):
            return
        g_ptr, _g_ka = _buf_ptr_keepalive(g, expected_dtype="int64", expected_nbytes=rows * cols * 8)
        fg_ptr, _fg_ka = _buf_ptr_keepalive(fg, expected_dtype="uint8", expected_nbytes=rows * cols * 3)
        bg_ptr, _bg_ka = _buf_ptr_keepalive(bg, expected_dtype="uint8", expected_nbytes=rows * cols * 3)
        rc = self._fn_sync_shown(self._ctx, g_ptr, fg_ptr, bg_ptr, rows, cols)
        if rc != 0:
            raise RuntimeError(f"aniterm_{self._backend_kind}_sync_shown failed ({_err_desc(rc)})")

    def set_keep_bias(self, val: float) -> None:
        self.keep_bias = float(val)
        if self._ctx is not None:
            self._fn_set_params(self._ctx, ctypes.c_float(self.lam), ctypes.c_float(self.keep_bias))

    def set_lambda(self, val: float) -> None:
        self.lam = float(val)
        if self._ctx is not None:
            self._fn_set_params(self._ctx, ctypes.c_float(self.lam), ctypes.c_float(self.keep_bias))

    def reset(self) -> None:
        if self._ctx is not None:
            self._fn_reset(self._ctx)

    def close(self) -> None:
        ctx = getattr(self, "_ctx", None)
        if ctx is not None:
            self._ctx = None
            self._slot_ptrs = (0, 0)
            self._shape = None
            self._grid = None
            destroy = getattr(self, "_fn_destroy", None)
            if destroy is not None:
                destroy(ctx)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
