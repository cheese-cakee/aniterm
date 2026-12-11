"""Convert cells to and from truecolor ANSI text."""

from array import array
import ctypes
import functools
import re

from aniterm.cells import Cells, _GridBuf, _render_numpy
from aniterm.glyphs import (
    ALPHA_MASKS_F32_BYTES,
    CELL_H,
    CELL_W,
    CHARS,
    INDEX,
    MASK_BITS_BYTES,
    _MaskView,
)

SGR = re.compile(r"\x1b\[([0-9;]*)m")
DEFAULT_FG = (255, 255, 255)
DEFAULT_BG = (0, 0, 0)

COLOUR_CODE = "\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm"
FG_CODE = "\x1b[38;2;%d;%d;%dm"
BG_CODE = "\x1b[48;2;%d;%d;%dm"

GLYPH_UTF8 = b"".join(char.encode().ljust(4, b"\0") for char in CHARS)
GLYPH_LEN = bytes(len(char.encode()) for char in CHARS)
GLYPH_BYTE_LEN = [len(char.encode()) for char in CHARS]
_SIZE_MAX = ctypes.c_size_t(-1).value
_BOOL_TO_U8 = bytes([0] + [255] * 255)
_INV_U8 = bytes(range(255, -1, -1))


def _bytes_ptr(data: bytes) -> int:
    return ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p).value or 0


@functools.cache
def _stock_alpha_f32_array() -> array:
    arr = array("f")
    arr.frombytes(ALPHA_MASKS_F32_BYTES)
    return arr


@functools.cache
def _sorted_glyph_lookup():
    pairs = sorted((int.from_bytes(char.encode().ljust(4, b"\0"), "big"), i) for i, char in enumerate(CHARS))
    keys = _GridBuf.from_sequence([k for k, _ in pairs], (len(pairs),), "uint32")
    idx = _GridBuf.from_sequence([i for _, i in pairs], (len(pairs),), "int32")
    return keys, idx


@functools.cache
def c_encoder():
    """The C encoder from csrc/ansi.c (loaded via aniterm._native.load_core_lib)."""
    from aniterm._native import load_core_lib

    lib = load_core_lib()
    lib.aniterm_ansi_capacity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.aniterm_ansi_capacity.restype = ctypes.c_size_t
    lib.aniterm_ansi.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_char_p] * 2 + [ctypes.c_char_p]
    lib.aniterm_ansi.restype = ctypes.c_size_t
    lib.aniterm_ansi_diff_capacity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.aniterm_ansi_diff_capacity.restype = ctypes.c_size_t
    lib.aniterm_ansi_diff.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 10 + [ctypes.c_char_p] * 2
                                      + [ctypes.c_void_p] * 7)
    lib.aniterm_ansi_diff.restype = ctypes.c_size_t
    lib.aniterm_ansi_diff_batch.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 9 + [ctypes.c_char_p] * 2
                                            + [ctypes.c_void_p] * 7)
    lib.aniterm_ansi_diff_batch.restype = ctypes.c_int
    lib.aniterm_parse_ansi.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_parse_ansi.restype = ctypes.c_int
    lib.aniterm_write_all.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_read_exact.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_write_frame.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    if hasattr(lib, "aniterm_write_frame_ext"):
        lib.aniterm_write_frame_ext.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
        ]
        lib.aniterm_write_frame_ext.restype = ctypes.c_int
    if hasattr(lib, "aniterm_render_cells_rgb"):
        lib.aniterm_render_cells_rgb.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.aniterm_render_cells_rgb.restype = ctypes.c_int
    if hasattr(lib, "aniterm_invalidate_rows"):
        lib.aniterm_invalidate_rows.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.aniterm_invalidate_rows.restype = None
    return lib


def c_encoder_available():
    """Return True if the compiled C ANSI encoder shared library exists and loads."""
    try:
        c_encoder()
        return True
    except (OSError, AttributeError):
        return False


def _prepare_masks_f32_ptr(masks):
    """Return (ptr, n_masks, keepalive_obj) for contiguous float32 (N, 12, 6) masks."""
    cell_pix = CELL_H * CELL_W
    if masks is None:
        return _bytes_ptr(ALPHA_MASKS_F32_BYTES), len(CHARS), ALPHA_MASKS_F32_BYTES
    if isinstance(masks, bytes):
        return _bytes_ptr(masks), len(masks) // (cell_pix * 4), masks
    if isinstance(masks, bytearray):
        c_arr = (ctypes.c_uint8 * len(masks)).from_buffer(masks)
        return ctypes.addressof(c_arr), len(masks) // (cell_pix * 4), (masks, c_arr)
    if isinstance(masks, memoryview):
        mv = masks.cast("B") if masks.c_contiguous else memoryview(masks.tobytes())
        if not mv.readonly:
            c_arr = (ctypes.c_uint8 * mv.nbytes).from_buffer(mv)
            return ctypes.addressof(c_arr), mv.nbytes // (cell_pix * 4), (mv, c_arr)
        raw = mv.tobytes()
        return _bytes_ptr(raw), len(raw) // (cell_pix * 4), raw
    if isinstance(masks, _MaskView):
        if masks.dtype_name == "float32":
            raw = masks.tobytes()
            return _bytes_ptr(raw), int(masks.shape[0]), raw
        raw = array("f", (1.0 if b else 0.0 for b in masks.tobytes())).tobytes()
        return _bytes_ptr(raw), int(masks.shape[0]), raw
    if isinstance(masks, _GridBuf):
        if masks.dtype_name == "float32":
            return masks.ctypes.data, int(masks.shape[0]), masks
        raw = array("f", (float(v) for v in masks._flat_mv())).tobytes()
        return _bytes_ptr(raw), int(masks.shape[0]), raw
    if (
        str(getattr(masks, "dtype", "")) == "float32"
        and getattr(getattr(masks, "flags", None), "c_contiguous", False)
        and hasattr(masks, "ctypes")
        and hasattr(masks, "shape")
    ):
        return int(masks.ctypes.data), int(masks.shape[0]), masks
    import numpy as np

    m_f = np.ascontiguousarray(masks, dtype=np.float32)
    return m_f.ctypes.data, int(m_f.shape[0]), m_f


def _resolve_out_rgb(cells, rows, cols, out):
    """Return (out_obj, out_ptr_or_None, keepalive) matching caller container type."""
    img_shape = (rows * CELL_H, cols * CELL_W, 3)
    img_nbytes = img_shape[0] * img_shape[1] * 3
    if out is None:
        if isinstance(cells.glyph, _GridBuf):
            buf = _GridBuf(img_shape, "uint8")
            return buf, buf.ctypes.data, buf
        try:
            import numpy as np

            arr = np.empty(img_shape, dtype=np.uint8)
            return arr, arr.ctypes.data, arr
        except ImportError:
            buf = _GridBuf(img_shape, "uint8")
            return buf, buf.ctypes.data, buf

    if isinstance(out, _GridBuf):
        if out.dtype_name == "uint8" and out.shape == img_shape:
            return out, out.ctypes.data, out
        return out, None, out
    if isinstance(out, bytearray):
        if len(out) == img_nbytes:
            c_arr = (ctypes.c_uint8 * img_nbytes).from_buffer(out)
            return out, ctypes.addressof(c_arr), (out, c_arr)
        return out, None, out
    if isinstance(out, memoryview):
        if not out.readonly and out.c_contiguous and out.nbytes == img_nbytes:
            mv = out.cast("B")
            c_arr = (ctypes.c_uint8 * img_nbytes).from_buffer(mv)
            return out, ctypes.addressof(c_arr), (mv, c_arr)
        return out, None, out
    dtype_str = str(getattr(out, "dtype", ""))
    flags = getattr(out, "flags", None)
    if (
        dtype_str == "uint8"
        and flags is not None
        and getattr(flags, "c_contiguous", False)
        and tuple(getattr(out, "shape", ())) == img_shape
    ):
        return out, out.ctypes.data, out
    return out, None, out


def _render_cells_rgb_c(cells, masks=None, out=None):
    """C-only fast path for cell rasterization; returns output buffer on success or None."""
    rows, cols = cells.glyph.shape
    out_obj, out_ptr, _out_keep = _resolve_out_rgb(cells, int(rows), int(cols), out)
    if out_ptr is None:
        return None
    try:
        lib = c_encoder()
        if not hasattr(lib, "aniterm_render_cells_rgb"):
            return None
        glyph, fg, bg = c_arrays(cells, check_glyphs=False)
        m_ptr, n_masks, _m_keep = _prepare_masks_f32_ptr(masks)
        rc = lib.aniterm_render_cells_rgb(
            glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
            m_ptr, int(n_masks), int(rows), int(cols),
            out_ptr,
        )
        if rc == 0:
            return out_obj
    except (OSError, AttributeError):
        pass
    return None


def render_cells_rgb_fast(cells, masks=None, out=None):
    """Bit-exact C float32 cell rasterizer (0-LSB match with cells.render, ~15-30x faster)."""
    res = _render_cells_rgb_c(cells, masks=masks, out=out)
    if res is not None:
        return res

    rows, cols = cells.glyph.shape
    img_shape = (int(rows) * CELL_H, int(cols) * CELL_W, 3)
    m_for_np = masks
    if isinstance(masks, (bytes, bytearray, memoryview)):
        import numpy as np

        raw = masks if isinstance(masks, bytes) else (bytes(masks) if isinstance(masks, bytearray) else masks.tobytes())
        m_for_np = np.frombuffer(raw, dtype=np.float32).reshape(-1, CELL_H, CELL_W)
    rendered = _render_numpy(cells, alpha=True, masks=m_for_np)
    if out is None:
        return rendered
    if isinstance(out, bytearray):
        out[:] = rendered.tobytes()
    elif isinstance(out, memoryview):
        out.cast("B")[:] = rendered.tobytes()
    elif isinstance(out, _GridBuf):
        if out.shape != img_shape or out.dtype_name != "uint8":
            raise ValueError(f"out buffer shape/dtype mismatch: {out.shape} {out.dtype_name}")
        raw_out = rendered.tobytes()
        ctypes.memmove(out.ctypes.data, raw_out, len(raw_out))
    else:
        import numpy as np

        np.copyto(out, rendered)
    return out


def _buf_dtype_name(x) -> str:
    if isinstance(x, _GridBuf):
        return x.dtype_name
    return str(getattr(x, "dtype", ""))


def _is_c_contiguous_buf(x, expected_dtype: str) -> bool:
    if isinstance(x, _GridBuf):
        return x.dtype_name == expected_dtype
    return (
        str(getattr(x, "dtype", "")) == expected_dtype
        and bool(getattr(getattr(x, "flags", None), "c_contiguous", False))
        and hasattr(x, "ctypes")
        and hasattr(x, "shape")
    )


def _buf_min_max(x):
    if hasattr(x, "min") and hasattr(x, "max"):
        return x.min(), x.max()
    mv = memoryview(x).cast("B").cast("q")
    return min(mv), max(mv)


def c_arrays(cells, shape=None, check_glyphs=True, n_glyphs=None):
    """Contiguous int64 glyphs and uint8 colours, checked so the C side cannot read or write past any array:
    glyph indices inside the table (when check_glyphs is True), colours (rows, cols, 3), and the grid equal
    to shape when given."""
    g_in, fg_in, bg_in = cells.glyph, cells.fg, cells.bg
    if _is_c_contiguous_buf(g_in, "int64") and _is_c_contiguous_buf(fg_in, "uint8") and _is_c_contiguous_buf(bg_in, "uint8"):
        glyph, fg, bg = g_in, fg_in, bg_in
    else:
        import numpy as np

        glyph = g_in if _is_c_contiguous_buf(g_in, "int64") else np.ascontiguousarray(g_in, dtype=np.int64)
        fg = fg_in if _is_c_contiguous_buf(fg_in, "uint8") else np.ascontiguousarray(fg_in, dtype=np.uint8)
        bg = bg_in if _is_c_contiguous_buf(bg_in, "uint8") else np.ascontiguousarray(bg_in, dtype=np.uint8)
    if len(glyph.shape) != 2 or tuple(fg.shape) != tuple(glyph.shape) + (3,) or tuple(bg.shape) != tuple(fg.shape):
        raise ValueError(f"cells must be (rows, cols) glyphs with (rows, cols, 3) colours, got {glyph.shape}, "
                         f"{fg.shape}, {bg.shape}")
    if shape is not None and tuple(glyph.shape) != tuple(shape):
        raise ValueError(f"expected a {tuple(shape)} grid, got {glyph.shape}")
    limit = len(CHARS) if n_glyphs is None else int(n_glyphs)
    if check_glyphs and glyph.size:
        gmin, gmax = _buf_min_max(glyph)
        if not (0 <= gmin <= gmax < limit):
            raise ValueError("glyph index out of range")
    return glyph, fg, bg


def _to_gridbuf_1d(vals, dtype_name: str) -> _GridBuf:
    if isinstance(vals, _GridBuf) and vals.dtype_name == dtype_name and vals.ndim == 1:
        return vals
    if hasattr(vals, "tolist"):
        seq = vals.tolist()
    else:
        seq = list(vals)
    return _GridBuf.from_sequence(seq, (len(seq),), dtype_name)


class GlyphTables:
    """Custom ANSI encoding tables (UTF-8 strings, byte lengths, complement map, fg/bg visibility) for custom fonts."""

    def __init__(self, chars, utf8, lens, comp, shows):
        self.chars = tuple(chars)
        self.utf8 = bytes(utf8)
        self.lens = bytes(lens)
        self.byte_len = tuple(self.lens)
        self.comp = _to_gridbuf_1d(comp, "int32")
        self.shows = _to_gridbuf_1d(shows, "uint8")
        self.comp_list = self.comp.tolist()
        self.shows_list = self.shows.tolist()
        self.n_glyphs = len(self.chars)


def _extract_mask_spec(masks):
    """Normalize any mask container into (n_glyphs, pixels_per_glyph, kind, payload).

    kind is `"bool_bytes"` (payload is `bytes` of 0/1) or `"f32_bytes"` (payload is native float32 `bytes`).
    Zero NumPy and zero PyTorch imports required unless a PyTorch Tensor is explicitly passed.
    """
    cell_pix = CELL_H * CELL_W
    if masks is None:
        return len(CHARS), cell_pix, "bool_bytes", MASK_BITS_BYTES
    if hasattr(masks, "detach") and hasattr(masks, "cpu"):
        t = masks.detach().float().cpu().contiguous()
        shape = tuple(int(d) for d in t.shape)
        n = shape[0] if len(shape) >= 2 else (t.numel() // cell_pix)
        pix = (t.numel() // n) if n else cell_pix
        return n, pix, "f32_bytes", t.numpy().tobytes()
    if isinstance(masks, _MaskView):
        n = masks.shape[0]
        pix = (masks.size // n) if n else cell_pix
        kind = "bool_bytes" if masks.dtype_name == "bool" else "f32_bytes"
        return n, pix, kind, masks.tobytes()
    if isinstance(masks, _GridBuf):
        n = masks.shape[0] if masks.ndim >= 2 else (masks.size // cell_pix)
        pix = (masks.size // n) if n else cell_pix
        if masks.dtype_name == "bool":
            return n, pix, "bool_bytes", masks.tobytes()
        if masks.dtype_name == "float32":
            return n, pix, "f32_bytes", masks.tobytes()
        return n, pix, "f32_bytes", array("f", (float(v) for v in masks._flat_mv())).tobytes()
    if isinstance(masks, bytes):
        n = len(masks) // (cell_pix * 4)
        return n, cell_pix, "f32_bytes", masks
    if isinstance(masks, bytearray):
        raw = bytes(masks)
        n = len(raw) // (cell_pix * 4)
        return n, cell_pix, "f32_bytes", raw
    if isinstance(masks, memoryview):
        fmt = masks.format
        raw = masks.tobytes()
        if fmt == "?":
            shape = masks.shape
            n = shape[0] if len(shape) >= 2 else (len(raw) // cell_pix)
            pix = (len(raw) // n) if n else cell_pix
            return n, pix, "bool_bytes", raw
        if fmt in ("f", "<f", "=f"):
            shape = masks.shape
            total = len(raw) // 4
            n = shape[0] if len(shape) >= 2 else (total // cell_pix)
            pix = (total // n) if n else cell_pix
            return n, pix, "f32_bytes", raw
        n = len(raw) // (cell_pix * 4)
        return n, cell_pix, "f32_bytes", raw
    if isinstance(masks, array) and masks.typecode == "f":
        n = len(masks) // cell_pix
        return n, cell_pix, "f32_bytes", masks.tobytes()
    if hasattr(masks, "dtype") and hasattr(masks, "shape") and hasattr(masks, "tobytes"):
        shape = tuple(int(d) for d in masks.shape)
        dtype_str = str(masks.dtype)
        total = 1
        for dim in shape:
            total *= dim
        n = shape[0] if len(shape) >= 2 else (total // cell_pix)
        pix = (total // n) if n else cell_pix
        flags = getattr(masks, "flags", None)
        is_c = True if flags is None else bool(getattr(flags, "c_contiguous", True))
        if dtype_str == "bool":
            raw = masks.tobytes() if is_c else masks.copy().tobytes()
            return n, pix, "bool_bytes", raw
        if dtype_str == "float32":
            raw = masks.tobytes() if is_c else masks.copy().tobytes()
            return n, pix, "f32_bytes", raw
        arr_f = masks.astype("float32", copy=False)
        flags_f = getattr(arr_f, "flags", None)
        is_cf = True if flags_f is None else bool(getattr(flags_f, "c_contiguous", True))
        raw = arr_f.tobytes() if is_cf else arr_f.copy().tobytes()
        return n, pix, "f32_bytes", raw
    # Generic nested Python sequence fallback
    seq = list(masks)
    n = len(seq)
    flat = []

    def _collect(x):
        if isinstance(x, (list, tuple)):
            for item in x:
                _collect(item)
        else:
            flat.append(float(x))

    _collect(seq)
    pix = (len(flat) // n) if n else cell_pix
    return n, pix, "f32_bytes", array("f", flat).tobytes()


def _glyph_tables_from_spec(n: int, pix: int, kind: str, payload: bytes):
    rows_q = []
    index = {}
    shows = bytearray(n)
    if kind == "bool_bytes":
        u8_all = payload.translate(_BOOL_TO_U8)
        for i in range(n):
            off = i * pix
            q = u8_all[off:off + pix]
            rows_q.append(q)
            index[q] = i
            has_fg = 1 if any(q) else 0
            has_bg = 2 if (pix > 0 and min(q) < 255) else 0
            shows[i] = has_fg | has_bg
    else:
        floats = array("f")
        floats.frombytes(payload)
        _round = round
        for i in range(n):
            off = i * pix
            q = bytes(max(0, min(255, int(_round(v * 255.0)))) for v in floats[off:off + pix])
            rows_q.append(q)
            index[q] = i
            has_fg = 1 if any(q) else 0
            has_bg = 2 if (pix > 0 and min(q) < 255) else 0
            shows[i] = has_fg | has_bg
    comp_list = [index.get(q.translate(_INV_U8), -1) for q in rows_q]
    return (
        _GridBuf.from_sequence(comp_list, (n,), "int32"),
        _GridBuf.from_bytes(bytes(shows), (n,), "uint8"),
    )


def glyph_tables(masks=None):
    """Per glyph: its complement's index (-1 if the table has none), and which colours it shows (bit 0: fg pixels,
    bit 1: bg pixels). Supports bool masks, float32 [0, 1] masks, raw float32 bytes, _MaskView, and _GridBuf."""
    n, pix, kind, payload = _extract_mask_spec(masks)
    return _glyph_tables_from_spec(n, pix, kind, payload)


GLYPH_COMP, GLYPH_SHOWS = _glyph_tables_from_spec(len(CHARS), CELL_H * CELL_W, "f32_bytes", ALPHA_MASKS_F32_BYTES)
_GLYPH_COMP_LIST = GLYPH_COMP.tolist()
_GLYPH_SHOWS_LIST = GLYPH_SHOWS.tolist()


def custom_glyph_tables(masks, pua_base=0xE000):
    """Build GlyphTables for a custom (N, H, W) mask array (e.g. VQ-1024 PUA), or None if it matches stock ALPHA_MASKS."""
    n, pix, kind, payload = _extract_mask_spec(masks)
    # Tolerate fp16/bf16 rounding (~2.5e-4) from GraphRenderer(half=True) so stock nets never emit PUA codepoints!
    if n <= len(CHARS) and pix == CELL_H * CELL_W:
        if kind == "f32_bytes" and payload == ALPHA_MASKS_F32_BYTES[: n * pix * 4]:
            return None
        if kind == "bool_bytes":
            floats = array("f", (1.0 if b else 0.0 for b in payload))
        else:
            floats = array("f")
            floats.frombytes(payload)
        stock_f = _stock_alpha_f32_array()
        matches = True
        for a, b in zip(floats, stock_f):
            if abs(a - b) > 2e-3:
                matches = False
                break
        if matches:
            return None
    comp, shows = _glyph_tables_from_spec(n, pix, kind, payload)
    chars = [" " if (i == 0 and int(shows[0]) == 2) else chr(pua_base + i) for i in range(n)]
    utf8 = b"".join(c.encode("utf-8").ljust(4, b"\0") for c in chars)
    lens = bytes(len(c.encode("utf-8")) for c in chars)
    return GlyphTables(chars, utf8, lens, comp, shows)


def glyph_tables_for_chars(chars, masks):
    """Build explicit GlyphTables for any subset of stock Unicode characters (never falling back to PUA)."""
    comp, shows = glyph_tables(masks)
    chars_t = tuple(chars)
    utf8 = b"".join(c.encode("utf-8").ljust(4, b"\0") for c in chars_t)
    lens = bytes(len(c.encode("utf-8")) for c in chars_t)
    return GlyphTables(chars_t, utf8, lens, comp, shows)


def _looks_like_mask_buffer(obj) -> bool:
    return (
        isinstance(obj, (bytes, bytearray, memoryview, _GridBuf, _MaskView, array))
        or (hasattr(obj, "dtype") and hasattr(obj, "shape") and hasattr(obj, "tobytes"))
        or (hasattr(obj, "detach") and hasattr(obj, "cpu"))
    )


def tables_for_net(net_or_renderer, glyph_chars=None):
    """Return custom GlyphTables if net/renderer uses a custom font (VQ-1024) or explicit glyph subset, else None.

    Accepts a NativeRenderer, PyTorch nn.Module, GraphRenderer, or raw float32 mask buffer.
    """
    if net_or_renderer is None:
        return None

    obj = net_or_renderer
    explicit_chars = glyph_chars if glyph_chars is not None else getattr(obj, "glyph_chars", None)

    masks_src = None
    if hasattr(obj, "masks"):
        m = getattr(obj, "masks")
        masks_src = m() if callable(m) else m
    elif _looks_like_mask_buffer(obj):
        masks_src = obj
    elif hasattr(obj, "net") and getattr(obj, "net") is not None:
        inner = getattr(obj, "net")
        if explicit_chars is None:
            explicit_chars = getattr(inner, "glyph_chars", None)
        if hasattr(inner, "masks"):
            m = getattr(inner, "masks")
            masks_src = m() if callable(m) else m

    if masks_src is None:
        if explicit_chars is None:
            return None
        if len(explicit_chars) == len(CHARS) and tuple(explicit_chars) == tuple(CHARS):
            return None
        if all(c in INDEX for c in explicit_chars):
            stride = CELL_H * CELL_W * 4
            masks_src = b"".join(
                ALPHA_MASKS_F32_BYTES[INDEX[c] * stride:(INDEX[c] + 1) * stride]
                for c in explicit_chars
            )
        else:
            return None

    if explicit_chars is not None:
        if len(explicit_chars) == len(CHARS) and tuple(explicit_chars) == tuple(CHARS):
            return None
        return glyph_tables_for_chars(explicit_chars, masks_src)
    return custom_glyph_tables(masks_src)


class DiffWriter:
    """Encodes each frame as a diff against the last one in C and writes it to fd, with no Python bytes."""

    def __init__(self, fd, rows, cols, top=0, left=0, tolerance=0, perceptual=False, use_rep=True,
                 use_reverse=True, canon_solid=True, custom_tables=None):
        if not (0 < rows and 0 < cols and 0 <= top and 0 <= left and top + rows < 1000 and left + cols < 1000):
            raise ValueError("picture must fit inside a 999x999-cell screen")
        self.fd, self.lib, self.prev = fd, c_encoder(), None
        self.shape, self.rows, self.cols = (rows, cols), rows, cols
        self.top, self.left, self.tolerance = top, left, tolerance
        self.perceptual, self.use_rep = bool(perceptual), bool(use_rep)
        self.use_reverse, self.canon_solid = bool(use_reverse), bool(canon_solid)
        self.custom_tables = custom_tables
        if custom_tables is None:
            self._n_glyphs = len(CHARS)
            self._glyph_utf8 = GLYPH_UTF8
            self._glyph_len = GLYPH_LEN
            self._glyph_comp = GLYPH_COMP
            self._glyph_shows = GLYPH_SHOWS
        else:
            self._n_glyphs = custom_tables.n_glyphs
            self._glyph_utf8 = custom_tables.utf8
            self._glyph_len = custom_tables.lens
            self._glyph_comp = custom_tables.comp
            self._glyph_shows = custom_tables.shows
        self._glyph_comp_ptr = self._glyph_comp.ctypes.data
        self._glyph_shows_ptr = self._glyph_shows.ctypes.data
        self.buffer = ctypes.create_string_buffer(self.lib.aniterm_ansi_diff_capacity(rows, cols))
        shown_cells = Cells.alloc(rows, cols)
        self._shown_buf = (shown_cells.glyph, shown_cells.fg, shown_cells.bg)
        self._shown_ptrs = shown_cells.ptrs()

    def encode(self, cells, cell_bytes=None):
        """Encode cells against what the screen shows into the buffer; returns the byte count. cell_bytes, an
        int32 array of the grid's shape, receives each cell's share of it."""
        # The buffer was sized for this writer's grid, so any other shape would overflow it in C.
        glyph, fg, bg = c_arrays(cells, self.shape, check_glyphs=False)
        if cell_bytes is not None:
            if isinstance(cell_bytes, _GridBuf):
                cb_ok = cell_bytes.dtype_name == "int32" and cell_bytes.shape == self.shape
            else:
                import numpy as np

                cb_ok = (cell_bytes.dtype == np.int32 and cell_bytes.shape == self.shape
                         and cell_bytes.flags.c_contiguous)
            if not cb_ok:
                raise ValueError(f"cell_bytes must be a contiguous int32 array of shape {self.shape}")
        # Safe in-place aliasing ONLY when self.prev is our own internal buffer (never mutates caller-owned prev!).
        if self.prev is self._shown_buf:
            prev_ptrs = self._shown_ptrs
        elif self.prev is not None:
            prev_ptrs = (self.prev[0].ctypes.data, self.prev[1].ctypes.data, self.prev[2].ctypes.data)
        else:
            prev_ptrs = (None, None, None)
        sg_ptr, sf_ptr, sb_ptr = self._shown_ptrs
        size = self.lib.aniterm_ansi_diff(
            glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
            prev_ptrs[0], prev_ptrs[1], prev_ptrs[2],
            self.shape[0], self.shape[1], self.top, self.left, self.tolerance, self._n_glyphs,
            int(self.perceptual), int(self.use_rep), int(self.use_reverse), int(self.canon_solid),
            self._glyph_utf8, self._glyph_len,
            self._glyph_comp_ptr, self._glyph_shows_ptr, self.buffer,
            sg_ptr, sf_ptr, sb_ptr,
            None if cell_bytes is None else cell_bytes.ctypes.data,
        )
        if size == _SIZE_MAX:
            raise ValueError("glyph index out of range")
        self.prev = self._shown_buf
        return size

    def repaint(self):
        """Forget what the screen shows, so the next frame is sent in full (after a resize or clear)."""
        self.prev = None

    def invalidate_rows(self, rows):
        """Mark specific grid rows dirty so the next diff repaints only those rows (no full-screen flash)."""
        if self.prev is None:
            return
        row_list = [int(r) for r in rows]
        if not row_list:
            return
        prev_glyph = self.prev[0]
        max_r, cols = int(prev_glyph.shape[0]), int(prev_glyph.shape[1])
        if hasattr(self.lib, "aniterm_invalidate_rows"):
            idx_arr = (ctypes.c_int32 * len(row_list))(*row_list)
            self.lib.aniterm_invalidate_rows(
                prev_glyph.ctypes.data, max_r, cols, idx_arr, len(row_list)
            )
            return
        for r in row_list:
            if 0 <= r < max_r:
                prev_glyph[r, :] = -1

    def write(self, cells, overlay=b""):
        """Write the diff for cells (plus optional HUD/subtitle overlay) as one synchronized update."""
        size = self.encode(cells)
        if overlay and hasattr(self.lib, "aniterm_write_frame_ext"):
            rc = self.lib.aniterm_write_frame_ext(self.fd, self.buffer, size, overlay, len(overlay))
        elif overlay:
            if self.lib.aniterm_write_frame(self.fd, self.buffer, size) != 0:
                raise OSError(ctypes.get_errno(), "write to terminal failed")
            rc = self.lib.aniterm_write_all(self.fd, overlay, len(overlay))
        else:
            rc = self.lib.aniterm_write_frame(self.fd, self.buffer, size)
        if rc != 0:
            raise OSError(ctypes.get_errno(), "write to terminal failed")
        return size


class PyDiffWriter:
    """Pure-Python fallback DiffWriter (oracle path) when compiled C `_ansi` library is unavailable."""

    def __init__(self, fd, rows, cols, top=0, left=0, tolerance=0, perceptual=False, use_rep=True,
                 use_reverse=True, canon_solid=True, custom_tables=None):
        if not (0 < rows and 0 < cols and 0 <= top and 0 <= left and top + rows < 1000 and left + cols < 1000):
            raise ValueError("picture must fit inside a 999x999-cell screen")
        self.fd, self.prev = fd, None
        self.shape, self.rows, self.cols = (rows, cols), rows, cols
        self.top, self.left, self.tolerance = top, left, tolerance
        self.perceptual, self.use_rep = bool(perceptual), bool(use_rep)
        self.use_reverse, self.canon_solid = bool(use_reverse), bool(canon_solid)
        self.custom_tables = custom_tables
        self._n_glyphs = len(CHARS) if custom_tables is None else custom_tables.n_glyphs

    def repaint(self):
        self.prev = None

    def invalidate_rows(self, rows):
        if self.prev is None:
            return
        prev_glyph = self.prev[0]
        max_r = prev_glyph.shape[0]
        for r in rows:
            if 0 <= r < max_r:
                prev_glyph[r, :] = -1

    def write(self, cells, overlay=b""):
        import os as _os

        if tuple(cells.glyph.shape) != self.shape:
            raise ValueError(f"cells grid shape {tuple(cells.glyph.shape)} does not match writer shape {self.shape}")
        prev_cells = Cells(*self.prev) if self.prev is not None else None
        text, shown = to_ansi_diff(
            cells, prev=prev_cells, top=self.top, left=self.left, tolerance=self.tolerance,
            perceptual=self.perceptual, use_rep=self.use_rep, use_reverse=self.use_reverse,
            canon_solid=self.canon_solid, custom_tables=self.custom_tables,
        )
        self.prev = (shown.glyph.copy(), shown.fg.copy(), shown.bg.copy())
        body = text.encode("utf-8")
        if body or overlay:
            payload = b"\x1b[?2026h" + body + overlay + b"\x1b[0m\x1b[?2026l"
            view = memoryview(payload)
            sent = 0
            while sent < len(payload):
                w = _os.write(self.fd, view[sent:])
                if w <= 0:
                    raise OSError("short write to terminal")
                sent += w
        return len(body)


def to_ansi_diff_bytes(cells, prev=None, top=0, left=0, tolerance=0, perceptual=False, use_rep=True,
                       use_reverse=True, canon_solid=True, custom_tables=None):
    """The same as to_ansi_diff, with the text as UTF-8 bytes from the C encoder (or Python oracle fallback)."""
    if not c_encoder_available():
        text, shown = to_ansi_diff(
            cells, prev=prev, top=top, left=left, tolerance=tolerance, perceptual=perceptual,
            use_rep=use_rep, use_reverse=use_reverse, canon_solid=canon_solid, custom_tables=custom_tables,
        )
        return text.encode("utf-8"), shown
    writer = DiffWriter(-1, *cells.glyph.shape, top, left, tolerance, perceptual=perceptual, use_rep=use_rep,
                        use_reverse=use_reverse, canon_solid=canon_solid, custom_tables=custom_tables)
    if prev is not None:
        writer.prev = c_arrays(prev, cells.glyph.shape, n_glyphs=writer._n_glyphs)
    size = writer.encode(cells)
    if isinstance(cells.glyph, _GridBuf):
        shown = Cells(*(a.copy() for a in writer.prev))
    else:
        try:
            import numpy as np

            shown = Cells(*(np.array(a, copy=True) for a in writer.prev))
        except ImportError:
            shown = Cells(*(a.copy() for a in writer.prev))
    return writer.buffer.raw[:size], shown


def ansi_diff_batch(glyph, fg, bg, prev_glyph=None, prev_fg=None, prev_bg=None,
                    tolerance=2, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                    glyph_utf8=None, glyph_len=None, glyph_comp=None, glyph_shows=None,
                    n_glyphs=None):
    """Exact batch C ANSI diff for Stage-2 RL.

    Takes contiguous (B, R, C) int64 glyphs and (B, R, C, 3) uint8 colours; returns
    (shown_glyph, shown_fg, shown_bg, cell_bytes, frame_bytes).
    """
    import numpy as np

    if glyph_utf8 is None:
        glyph_utf8 = GLYPH_UTF8
    if glyph_len is None:
        glyph_len = GLYPH_LEN
    if glyph_comp is None:
        glyph_comp = GLYPH_COMP
    if glyph_shows is None:
        glyph_shows = GLYPH_SHOWS
    glyph = np.ascontiguousarray(glyph, dtype=np.int64)
    fg = np.ascontiguousarray(fg, dtype=np.uint8)
    bg = np.ascontiguousarray(bg, dtype=np.uint8)
    batch, rows, cols = glyph.shape
    if n_glyphs is None:
        n_glyphs = len(glyph_len)
    if prev_glyph is not None:
        prev_glyph = np.ascontiguousarray(prev_glyph, dtype=np.int64)
        prev_fg = np.ascontiguousarray(prev_fg, dtype=np.uint8)
        prev_bg = np.ascontiguousarray(prev_bg, dtype=np.uint8)
    shown_glyph = np.empty_like(glyph)
    shown_fg = np.empty_like(fg)
    shown_bg = np.empty_like(bg)
    cell_bytes = np.empty((batch, rows, cols), dtype=np.int32)
    frame_bytes = np.empty((batch,), dtype=np.int64)
    rc = c_encoder().aniterm_ansi_diff_batch(
        glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
        None if prev_glyph is None else prev_glyph.ctypes.data,
        None if prev_fg is None else prev_fg.ctypes.data,
        None if prev_bg is None else prev_bg.ctypes.data,
        batch, rows, cols, int(tolerance), int(n_glyphs),
        int(perceptual), int(use_rep), int(use_reverse), int(canon_solid),
        glyph_utf8, glyph_len, glyph_comp.ctypes.data, glyph_shows.ctypes.data,
        shown_glyph.ctypes.data, shown_fg.ctypes.data, shown_bg.ctypes.data,
        cell_bytes.ctypes.data, frame_bytes.ctypes.data,
    )
    if rc != 0:
        raise ValueError("aniterm_ansi_diff_batch failed (invalid glyph index or OOM)")
    return shown_glyph, shown_fg, shown_bg, cell_bytes, frame_bytes


def to_ansi_bytes(cells):
    """The same text as to_ansi, as UTF-8 bytes from the C encoder."""
    lib = c_encoder()
    glyph, fg, bg = c_arrays(cells)
    rows, cols = glyph.shape
    out = ctypes.create_string_buffer(lib.aniterm_ansi_capacity(rows, cols))
    size = lib.aniterm_ansi(glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data, rows, cols, GLYPH_UTF8, GLYPH_LEN, out)
    return out.raw[:size]


def to_ansi(cells):
    """Full-frame ANSI text, emitting a colour code only when it changes."""
    glyph_rows = cells.glyph.tolist()
    fg_rows = cells.fg.tolist()
    bg_rows = cells.bg.tolist()
    lines = []
    for g_row, f_row, b_row in zip(glyph_rows, fg_rows, bg_rows):
        parts = []
        prev_colour = None
        for g, f, b in zip(g_row, f_row, b_row):
            colour = (f[0], f[1], f[2], b[0], b[1], b[2])
            if colour != prev_colour:
                parts.append(COLOUR_CODE % colour)
                prev_colour = colour
            parts.append(CHARS[g])
        lines.append("".join(parts) + "\x1b[0m")
    return "\n".join(lines) + "\n"


def within_colour(a, b, tolerance, perceptual=False):
    if not perceptual:
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tolerance
    dr = a[0] - b[0]
    dg = a[1] - b[1]
    db = a[2] - b[2]
    rm = (a[0] + b[0]) >> 1
    d2 = ((512 + rm) * dr * dr + 1024 * dg * dg + (767 - rm) * db * db) >> 8
    return d2 <= 9 * tolerance * tolerance


def within(a, b, tolerance, perceptual=False):
    return within_colour(a, b, tolerance, perceptual)


def colour_code(send_fg, send_bg, f, b):
    if send_fg and send_bg:
        return COLOUR_CODE % (*f, *b)
    if send_fg:
        return FG_CODE % tuple(f)
    return BG_CODE % tuple(b) if send_bg else ""


def sgr_code(send_rev, send_fg, send_bg, f, b):
    parts = []
    if send_rev:
        parts.append("7" if send_rev == 1 else "27")
    if send_fg:
        parts.append("38;2;%d;%d;%d" % tuple(f))
    if send_bg:
        parts.append("48;2;%d;%d;%d" % tuple(b))
    return ("\x1b[" + ";".join(parts) + "m") if parts else ""


def _sgr_code_bytes(send_rev, send_fg, send_bg, f, b):
    n = 0
    total = 0
    if send_rev:
        total += send_rev
        n += 1
    if send_fg:
        total += (5 + (3 if f[0] >= 100 else 2 if f[0] >= 10 else 1)
                  + (3 if f[1] >= 100 else 2 if f[1] >= 10 else 1)
                  + (3 if f[2] >= 100 else 2 if f[2] >= 10 else 1) + 2)
        n += 1
    if send_bg:
        total += (5 + (3 if b[0] >= 100 else 2 if b[0] >= 10 else 1)
                  + (3 if b[1] >= 100 else 2 if b[1] >= 10 else 1)
                  + (3 if b[2] >= 100 else 2 if b[2] >= 10 else 1) + 2)
        n += 1
    return (3 + total + (n - 1)) if n else 0


def _colour_ok(cand, target, is_canon, orig_f, orig_b, tolerance, perceptual):
    if is_canon:
        return (within_colour(cand, orig_f, tolerance, perceptual)
                and within_colour(cand, orig_b, tolerance, perceptual))
    return within_colour(cand, target, tolerance, perceptual)


def _emit_move(cursor, r, c, top, left):
    if cursor == (r, c):
        return ""
    if cursor is not None:
        cur_r, cur_c = cursor
        if r == cur_r + 1 and left + c == 0:
            return "\r\n"
        if cur_r == r and c > cur_c:
            d = c - cur_c
            return f"\x1b[{d if d > 1 else ''}C"
        if cur_r == r and c < cur_c:
            col1 = left + c + 1
            return f"\x1b[{col1 if col1 > 1 else ''}G"
        if cur_c == c and r > cur_r:
            d = r - cur_r
            return f"\x1b[{d if d > 1 else ''}B"
    return f"\x1b[{top + r + 1};{left + c + 1}H"


def _cells_from_lists(shown_glyph, shown_fg, shown_bg, rows, cols, prefer_gridbuf=False):
    if not prefer_gridbuf:
        try:
            import numpy as np

            return Cells(
                np.array(shown_glyph, np.int64),
                np.array(shown_fg, np.uint8).reshape(rows, cols, 3),
                np.array(shown_bg, np.uint8).reshape(rows, cols, 3),
            )
        except ImportError:
            pass
    out = Cells.alloc(rows, cols)
    out.glyph[:] = [g for row in shown_glyph for g in row]
    out.fg[:] = [ch for row in shown_fg for px in row for ch in px]
    out.bg[:] = [ch for row in shown_bg for px in row for ch in px]
    return out


def to_ansi_diff(cells, prev=None, top=0, left=0, tolerance=0, perceptual=False, use_rep=True,
                 use_reverse=True, canon_solid=True, custom_tables=None):
    """(ANSI text, cells as shown) turning a screen that shows prev into cells: changed cells only, with cursor moves.

    The picture's top-left cell sits at screen (top, left), zero-based; prev None means nothing is shown yet.
    Uses shortest ECMA-48/VT cursor moves, optional canon_solid (fg ~= bg -> space), 2-state or 4-state
    (orientation, reverse 7m/27m) row Viterbi DP, and optional REP (\x1b[{k}b) run-length compression.
    Byte-identical to aniterm_ansi_diff in C.
    """
    rows, cols = cells.glyph.shape
    if prev is not None and tuple(prev.glyph.shape) != (rows, cols):
        raise ValueError(f"prev grid shape {tuple(prev.glyph.shape)} does not match cells shape {(rows, cols)}")
    glyph, fg, bg = cells.glyph.tolist(), cells.fg.tolist(), cells.bg.tolist()
    shown_glyph, shown_fg, shown_bg = [row[:] for row in glyph], [row[:] for row in fg], [row[:] for row in bg]
    if prev is not None:
        prev_glyph, prev_fg, prev_bg = prev.glyph.tolist(), prev.fg.tolist(), prev.bg.tolist()
    parts, cursor, cur_fg, cur_bg, cur_rev = [], None, None, None, 0
    if custom_tables is None:
        chars_table, comp_list, shows_list, glen_list = CHARS, _GLYPH_COMP_LIST, _GLYPH_SHOWS_LIST, GLYPH_BYTE_LEN
    else:
        chars_table = custom_tables.chars
        comp_list = custom_tables.comp_list
        shows_list = custom_tables.shows_list
        glen_list = custom_tables.byte_len
    n_states = 4 if use_reverse else 2
    can_canon = canon_solid and (shows_list[0] == 2)

    for r in range(rows):
        changed_cols = []
        changed_canon = []
        for c in range(cols):
            g = glyph[r][c]
            fi, bi = fg[r][c], bg[r][c]
            is_canon = can_canon and shows_list[g] == 3 and within_colour(fi, bi, tolerance, perceptual)
            unchanged = False
            if prev is not None:
                pg, pf, pb = prev_glyph[r][c], prev_fg[r][c], prev_bg[r][c]
                options = [(g, fi, bi)]
                cg = comp_list[g]
                if cg >= 0:
                    options.append((cg, bi, fi))
                unchanged = any(
                    og == pg
                    and (not (shows_list[og] & 1) or within_colour(of, pf, tolerance, perceptual))
                    and (not (shows_list[og] & 2) or within_colour(ob, pb, tolerance, perceptual))
                    for og, of, ob in options
                )
                if not unchanged and is_canon:
                    sc = comp_list[0]
                    if pg == 0:
                        unchanged = (within_colour(pb, fi, tolerance, perceptual)
                                     and within_colour(pb, bi, tolerance, perceptual))
                    elif sc >= 0 and pg == sc:
                        unchanged = (within_colour(pf, fi, tolerance, perceptual)
                                     and within_colour(pf, bi, tolerance, perceptual))
            if unchanged:
                shown_glyph[r][c], shown_fg[r][c], shown_bg[r][c] = prev_glyph[r][c], prev_fg[r][c], prev_bg[r][c]
            else:
                changed_cols.append(c)
                changed_canon.append(is_canon)

        m = len(changed_cols)
        if m == 0:
            continue

        # 2-state or 4-state row Viterbi DP over (orientation o, reverse rev).
        dp = [None] * n_states
        back = [[0] * n_states for _ in range(m)]
        for t, (c, is_canon) in enumerate(zip(changed_cols, changed_canon)):
            fi, bi = fg[r][c], bg[r][c]
            if is_canon:
                mid = [(fi[0] + bi[0]) >> 1, (fi[1] + bi[1]) >> 1, (fi[2] + bi[2]) >> 1]
                options = [(0, mid, mid)]
                if comp_list[0] >= 0:
                    options.append((comp_list[0], mid, mid))
            else:
                g = glyph[r][c]
                options = [(g, fi, bi)]
                cg = comp_list[g]
                if cg >= 0:
                    options.append((cg, bi, fi))
            next_dp = [None] * n_states
            for s in range(n_states):
                o, rev = s & 1, (s >> 1) & 1
                if o >= len(options):
                    continue
                og, of, ob = options[o]
                shows = shows_list[og]
                glen = glen_list[og]
                req_f, req_b = (ob, of) if rev else (of, ob)
                req_sf = bool(shows & (2 if rev else 1))
                req_sb = bool(shows & (1 if rev else 2))
                if t == 0:
                    sfg = req_sf and not (cur_fg is not None and _colour_ok(cur_fg, req_f, is_canon, fi, bi, tolerance, perceptual))
                    sbg = req_sb and not (cur_bg is not None and _colour_ok(cur_bg, req_b, is_canon, fi, bi, tolerance, perceptual))
                    srev = 0 if rev == cur_rev else (1 if rev else 2)
                    cost = _sgr_code_bytes(srev, sfg, sbg, req_f, req_b) + glen
                    next_dp[s] = ((cost, o, rev, s), req_f if sfg else cur_fg, req_b if sbg else cur_bg)
                    back[0][s] = 0
                else:
                    best = None
                    best_prev = 0
                    for ps in range(n_states):
                        if dp[ps] is None:
                            continue
                        (pcost, pcomp, prev_rcnt, pfirst), pfg, pbg = dp[ps]
                        prev_rev = (ps >> 1) & 1
                        sfg = req_sf and not (pfg is not None and _colour_ok(pfg, req_f, is_canon, fi, bi, tolerance, perceptual))
                        sbg = req_sb and not (pbg is not None and _colour_ok(pbg, req_b, is_canon, fi, bi, tolerance, perceptual))
                        srev = 0 if rev == prev_rev else (1 if rev else 2)
                        cand_key = (pcost + _sgr_code_bytes(srev, sfg, sbg, req_f, req_b) + glen,
                                    pcomp + o, prev_rcnt + rev, pfirst)
                        if best is None or cand_key < best[0]:
                            best = (cand_key, req_f if sfg else pfg, req_b if sbg else pbg)
                            best_prev = ps
                    next_dp[s] = best
                    back[t][s] = best_prev
            dp = next_dp

        cur_s = 0
        for s in range(1, n_states):
            if dp[s] is not None and (dp[cur_s] is None or dp[s][0] < dp[cur_s][0]):
                cur_s = s
        chosen_s = [0] * m
        for t in range(m - 1, -1, -1):
            chosen_s[t] = cur_s
            cur_s = back[t][cur_s]

        # Replay chosen states to populate emitted records and terminal/shown state.
        em = []
        for t, (c, is_canon) in enumerate(zip(changed_cols, changed_canon)):
            s = chosen_s[t]
            o, rev = s & 1, (s >> 1) & 1
            fi, bi = fg[r][c], bg[r][c]
            if is_canon:
                mid = [(fi[0] + bi[0]) >> 1, (fi[1] + bi[1]) >> 1, (fi[2] + bi[2]) >> 1]
                og, f, b = (0 if o == 0 else comp_list[0]), mid, mid
            else:
                g = glyph[r][c]
                og, f, b = (g, fi, bi) if o == 0 else (comp_list[g], bi, fi)
            shows = shows_list[og]
            req_f, req_b = (b, f) if rev else (f, b)
            req_sf = bool(shows & (2 if rev else 1))
            req_sb = bool(shows & (1 if rev else 2))
            sfg = req_sf and not (cur_fg is not None and _colour_ok(cur_fg, req_f, is_canon, fi, bi, tolerance, perceptual))
            sbg = req_sb and not (cur_bg is not None and _colour_ok(cur_bg, req_b, is_canon, fi, bi, tolerance, perceptual))
            srev = 0 if rev == cur_rev else (1 if rev else 2)
            if sfg:
                cur_fg = req_f
            if sbg:
                cur_bg = req_b
            cur_rev = rev
            eff_fg = (cur_bg if rev else cur_fg) if (shows & 1) else f
            eff_bg = (cur_fg if rev else cur_bg) if (shows & 2) else b
            shown_glyph[r][c], shown_fg[r][c], shown_bg[r][c] = og, eff_fg, eff_bg
            em.append((c, og, shows, rev, srev, sfg, sbg, req_f, req_b, eff_fg, eff_bg))

        # Emit row cells with optional REP (\x1b[{k}b) run-length compression.
        t = 0
        while t < m:
            c0, og0, shows0, rev0, srev0, sfg0, sbg0, req_f0, req_b0, eff_fg0, eff_bg0 = em[t]
            run_len = 1
            if use_rep:
                while t + run_len < m:
                    cn, ogn, _, revn, srevn, sfgn, sbgn, _, _, eff_fgn, eff_bgn = em[t + run_len]
                    if cn != em[t + run_len - 1][0] + 1:
                        break
                    if ogn != og0 or srevn or sfgn or sbgn or revn != rev0:
                        break
                    if (shows0 & 1) and eff_fgn != eff_fg0:
                        break
                    if (shows0 & 2) and eff_bgn != eff_bg0:
                        break
                    run_len += 1

            k = run_len - 1
            glen = glen_list[og0]
            rep_cost = 3 if k == 1 else 3 + (4 if k >= 1000 else 3 if k >= 100 else 2 if k >= 10 else 1)
            do_rep = use_rep and run_len >= 2 and rep_cost < k * glen

            parts.append(_emit_move(cursor, r, c0, top, left))
            parts.append(sgr_code(srev0, sfg0, sbg0, req_f0, req_b0))
            parts.append(chars_table[og0])
            if do_rep:
                parts.append(f"\x1b[{k if k > 1 else ''}b")
                end_col = c0 + run_len - 1
                cursor = (r, end_col + 1) if end_col + 1 < cols else None
                t += run_len
            else:
                cursor = (r, c0 + 1) if c0 + 1 < cols else None
                t += 1

    if cur_rev:
        parts.append("\x1b[27m")

    shown = _cells_from_lists(
        shown_glyph, shown_fg, shown_bg, rows, cols, prefer_gridbuf=isinstance(cells.glyph, _GridBuf)
    )
    return "".join(parts), shown


def _parse_ansi_py(text, rows, cols):
    """Python oracle: parse SGR-coloured text into cells, resolving reverse video to the colours shown."""
    import numpy as np

    glyph = np.zeros((rows, cols), dtype=np.int64)
    fg_out = np.zeros((rows, cols, 3), dtype=np.uint8)
    bg_out = np.zeros((rows, cols, 3), dtype=np.uint8)
    fg, bg, reverse = DEFAULT_FG, DEFAULT_BG, False
    r = c = 0
    pos = 0
    while pos < len(text):
        match = SGR.match(text, pos)
        if match:
            fg, bg, reverse = apply_sgr(match.group(1), fg, bg, reverse)
            pos = match.end()
            continue
        char = text[pos]
        pos += 1
        if char == "\n":
            r, c = r + 1, 0
            continue
        shown_fg, shown_bg = (bg, fg) if reverse else (fg, bg)
        glyph[r, c] = INDEX[char]
        fg_out[r, c], bg_out[r, c] = shown_fg, shown_bg
        c += 1
    return Cells(glyph, fg_out, bg_out)


def parse_ansi(text, rows, cols):
    """Parse SGR-coloured text into cells, resolving reverse video to the colours shown (C fast path)."""
    import numpy as np

    data = text.encode("utf-8")
    glyph = np.empty((rows, cols), dtype=np.int64)
    fg_out = np.empty((rows, cols, 3), dtype=np.uint8)
    bg_out = np.empty((rows, cols, 3), dtype=np.uint8)
    sorted_keys, sorted_idx = _sorted_glyph_lookup()
    try:
        rc = c_encoder().aniterm_parse_ansi(
            data, len(data), rows, cols,
            sorted_keys.ctypes.data, sorted_idx.ctypes.data, len(CHARS),
            glyph.ctypes.data, fg_out.ctypes.data, bg_out.ctypes.data,
        )
        if rc == 0:
            return Cells(glyph, fg_out, bg_out)
    except (OSError, AttributeError):
        pass
    return _parse_ansi_py(text, rows, cols)


def apply_sgr(params, fg, bg, reverse):
    """Apply one SGR sequence's parameters to the current colour state."""
    codes = [int(p) for p in params.split(";")] if params else [0]
    i = 0
    while i < len(codes):
        code = codes[i]
        if code == 0:
            fg, bg, reverse = DEFAULT_FG, DEFAULT_BG, False
        elif code == 7:
            reverse = True
        elif code == 27:
            reverse = False
        elif code == 39:
            fg = DEFAULT_FG
        elif code == 49:
            bg = DEFAULT_BG
        elif code in (38, 48):
            if i + 4 >= len(codes) or codes[i + 1] != 2:
                raise ValueError(f"unsupported or truncated SGR colour code {code}")
            color = tuple(codes[i + 2:i + 5])
            fg, bg = (color, bg) if code == 38 else (fg, color)
            i += 4
        else:
            raise ValueError(f"unsupported SGR code {code}")
        i += 1
    return fg, bg, reverse
