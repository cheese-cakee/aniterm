"""A frame of terminal cells and its rendering back to pixels."""

import ctypes
from dataclasses import dataclass
from typing import Any

from aniterm.glyphs import CELL_H, CELL_W

_DTYPE_SPEC = {
    "int64": (ctypes.c_int64, "q", 8),
    "int32": (ctypes.c_int32, "i", 4),
    "uint32": (ctypes.c_uint32, "I", 4),
    "uint8": (ctypes.c_uint8, "B", 1),
    "float32": (ctypes.c_float, "f", 4),
    "bool": (ctypes.c_bool, "?", 1),
}


class _CtypesView:
    __slots__ = ("data",)

    def __init__(self, data: int):
        self.data = data


class _FlagsView:
    __slots__ = ("c_contiguous",)

    def __init__(self, c_contiguous: bool = True):
        self.c_contiguous = c_contiguous


class _BoolResult:
    """Lightweight elementwise boolean comparison result supporting .all(), .any(), and NumPy interop."""

    __slots__ = ("_values", "shape")

    def __init__(self, values: list[bool], shape: tuple[int, ...]):
        self._values = values
        self.shape = shape

    def all(self) -> bool:
        return all(self._values)

    def any(self) -> bool:
        return any(self._values)

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __iter__(self):
        return iter(self._values)

    def __getitem__(self, idx):
        return self._values[idx]

    def __bool__(self) -> bool:
        if len(self._values) == 1:
            return bool(self._values[0])
        raise ValueError("The truth value of an array with more than one element is ambiguous. Use .any() or .all()")

    def tolist(self):
        return _unflatten(self._values, self.shape)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        arr = np.array(self._values, dtype=np.bool_).reshape(self.shape)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return arr


def _unflatten(flat: list, shape: tuple[int, ...]):
    if len(shape) <= 1:
        return list(flat)
    stride = 1
    for dim in shape[1:]:
        stride *= dim
    return [_unflatten(flat[i * stride:(i + 1) * stride], shape[1:]) for i in range(shape[0])]


class _GridBuf:
    """Zero-dependency contiguous ctypes-backed N-D buffer with PEP 688 memoryview and NumPy interop."""

    __slots__ = (
        "_owner",
        "_offset",
        "_ctype",
        "_fmt",
        "_itemsize",
        "_ptr",
        "shape",
        "ndim",
        "size",
        "dtype_name",
        "nbytes",
        "ctypes",
        "flags",
    )

    def __init__(self, shape: tuple[int, ...], dtype_name: str, *, _owner=None, _offset: int = 0):
        ctype, fmt, itemsize = _DTYPE_SPEC[dtype_name]
        shape_t = tuple(int(d) for d in shape)
        size = 1
        for dim in shape_t:
            size *= dim
        if _owner is None:
            owner = (ctype * size)()
            offset = 0
        else:
            owner = _owner
            offset = int(_offset)
        ptr = ctypes.addressof(owner) + offset * itemsize
        self._owner = owner
        self._offset = offset
        self._ctype = ctype
        self._fmt = fmt
        self._itemsize = itemsize
        self._ptr = ptr
        self.shape = shape_t
        self.ndim = len(shape_t)
        self.size = size
        self.dtype_name = dtype_name
        self.nbytes = size * itemsize
        self.ctypes = _CtypesView(ptr)
        self.flags = _FlagsView(True)

    @classmethod
    def from_sequence(cls, values, shape: tuple[int, ...], dtype_name: str) -> "_GridBuf":
        buf = cls(shape, dtype_name)
        if buf.size:
            buf._owner[:] = values
        return buf

    @classmethod
    def from_bytes(cls, data: bytes, shape: tuple[int, ...], dtype_name: str) -> "_GridBuf":
        buf = cls(shape, dtype_name)
        if len(data) != buf.nbytes:
            raise ValueError(f"expected {buf.nbytes} bytes for shape {shape} {dtype_name}, got {len(data)}")
        if buf.nbytes:
            ctypes.memmove(buf._ptr, data, buf.nbytes)
        return buf

    def copy(self) -> "_GridBuf":
        out = _GridBuf(self.shape, self.dtype_name)
        if self.nbytes:
            ctypes.memmove(out._ptr, self._ptr, self.nbytes)
        return out

    def _flat_mv(self) -> memoryview:
        raw = memoryview(self._owner).cast("B")
        start = self._offset * self._itemsize
        return raw[start:start + self.nbytes].cast(self._fmt)

    def __buffer__(self, flags):
        raw = memoryview(self._owner).cast("B")
        start = self._offset * self._itemsize
        sub = raw[start:start + self.nbytes]
        if self.size == 0:
            return sub.cast(self._fmt)
        return sub.cast(self._fmt, shape=self.shape)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        arr = np.frombuffer(
            self._owner,
            dtype=np.dtype(self.dtype_name),
            count=self.size,
            offset=self._offset * self._itemsize,
        ).reshape(self.shape)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy:
            arr = arr.copy()
        return arr

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def tobytes(self) -> bytes:
        return memoryview(self).tobytes()

    def tolist(self):
        if self.size == 0:
            return _unflatten([], self.shape)
        return memoryview(self).tolist()

    def min(self):
        return min(self._flat_mv())

    def max(self):
        return max(self._flat_mv())

    def all(self) -> bool:
        return all(self._flat_mv())

    def any(self) -> bool:
        return any(self._flat_mv())

    def _compare(self, other, op):
        if other is None:
            return False
        mv = self._flat_mv()
        if isinstance(other, _GridBuf):
            if other.shape != self.shape:
                return False
            return _BoolResult([op(a, b) for a, b in zip(mv, other._flat_mv())], self.shape)
        if isinstance(other, (int, float, bool)):
            return _BoolResult([op(a, other) for a in mv], self.shape)
        return NotImplemented

    def __eq__(self, other):
        return self._compare(other, lambda a, b: a == b)

    def __ne__(self, other):
        if other is None:
            return True
        return self._compare(other, lambda a, b: a != b)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if not key:
                return self
            if len(key) > self.ndim:
                raise IndexError(f"too many indices for array of ndim {self.ndim}")
            head, rest = key[0], key[1:]
            if not rest:
                return self[head]
            if isinstance(head, int):
                return self[head][rest]
            if isinstance(head, slice):
                indices = range(*head.indices(self.shape[0]))
                if not indices:
                    sub_shape = self[0][rest].shape if self.shape[0] > 0 and self.ndim > len(rest) else ()
                    return _GridBuf((0,) + (sub_shape if isinstance(sub_shape, tuple) else ()), self.dtype_name)
                parts = [self[i][rest] for i in indices]
                first = parts[0]
                if isinstance(first, _GridBuf):
                    out = _GridBuf((len(parts),) + first.shape, self.dtype_name)
                    elem_bytes = first.size * self._itemsize
                    for dst_i, part in enumerate(parts):
                        ctypes.memmove(out._ptr + dst_i * elem_bytes, part._ptr, elem_bytes)
                    return out
                out = _GridBuf((len(parts),), self.dtype_name)
                out._owner[0:len(parts)] = parts
                return out
            raise TypeError(f"unsupported index type: {type(head).__name__}")
        if isinstance(key, int):
            n = self.shape[0]
            if key < 0:
                key += n
            if key < 0 or key >= n:
                raise IndexError(key)
            if self.ndim == 1:
                return self._owner[self._offset + key]
            stride = (self.size // n) if n else 0
            return _GridBuf(
                self.shape[1:], self.dtype_name, _owner=self._owner, _offset=self._offset + key * stride
            )
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            stride = (self.size // self.shape[0]) if self.shape[0] else 0
            if step == 1:
                count = max(0, stop - start)
                return _GridBuf(
                    (count,) + self.shape[1:],
                    self.dtype_name,
                    _owner=self._owner,
                    _offset=self._offset + start * stride,
                )
            indices = range(start, stop, step)
            out = _GridBuf((len(indices),) + self.shape[1:], self.dtype_name)
            row_bytes = stride * self._itemsize
            for dst_i, src_i in enumerate(indices):
                ctypes.memmove(
                    out._ptr + dst_i * row_bytes,
                    self._ptr + src_i * row_bytes,
                    row_bytes,
                )
            return out
        raise TypeError(f"unsupported index type: {type(key).__name__}")

    def _fill_range(self, start: int, count: int, value):
        if count == 0:
            return
        if isinstance(value, (int, float, bool)):
            self._owner[start:start + count] = [value] * count
        elif isinstance(value, _GridBuf):
            if value.size != count:
                raise ValueError(f"cannot assign {value.size} elements into slice of size {count}")
            if value.dtype_name == self.dtype_name:
                ctypes.memmove(
                    ctypes.addressof(self._owner) + start * self._itemsize,
                    value._ptr,
                    count * self._itemsize,
                )
            else:
                self._owner[start:start + count] = list(value._flat_mv())
        else:
            flat = _flatten_assign(value)
            if len(flat) == 1:
                self._owner[start:start + count] = flat * count
            elif len(flat) == count:
                self._owner[start:start + count] = flat
            else:
                raise ValueError(f"cannot assign {len(flat)} elements into slice of size {count}")

    def __setitem__(self, key, value):
        if isinstance(key, slice) and key == slice(None):
            self._fill_range(self._offset, self.size, value)
            return
        if isinstance(key, int):
            n = self.shape[0]
            if key < 0:
                key += n
            if key < 0 or key >= n:
                raise IndexError(key)
            if self.ndim == 1:
                self._owner[self._offset + key] = value
                return
            stride = self.size // n
            self._fill_range(self._offset + key * stride, stride, value)
            return
        if isinstance(key, tuple):
            if not key:
                self._fill_range(self._offset, self.size, value)
                return
            if len(key) > self.ndim:
                raise IndexError(f"too many indices for array of ndim {self.ndim}")
            head, rest = key[0], key[1:]
            if not rest:
                self[head] = value
                return
            if isinstance(head, int):
                self[head][rest] = value
                return
            if isinstance(head, slice):
                indices = list(range(*head.indices(self.shape[0])))
                if isinstance(value, (int, float, bool)):
                    for r in indices:
                        self[r][rest] = value
                    return
                if isinstance(value, _GridBuf) or hasattr(value, "__len__"):
                    if len(value) != len(indices):
                        raise ValueError(f"cannot broadcast length {len(value)} into axis length {len(indices)}")
                    for i, r in enumerate(indices):
                        self[r][rest] = value[i]
                    return
                raise TypeError(f"unsupported value type for slice assignment: {type(value).__name__}")
            raise TypeError(f"unsupported assignment index: {key!r}")
        if isinstance(key, slice):
            sub = self[key]
            if isinstance(sub, _GridBuf) and sub._owner is self._owner:
                sub._fill_range(sub._offset, sub.size, value)
                return
        raise TypeError(f"unsupported assignment index: {key!r}")


def _flatten_assign(val) -> list:
    if isinstance(val, (int, float, bool)):
        return [val]
    if hasattr(val, "tolist"):
        val = val.tolist()
    out = []
    for item in val:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten_assign(item))
        else:
            out.append(item)
    return out


@dataclass
class Cells:
    glyph: Any  # (rows, cols) int64 _GridBuf or np.ndarray, index into glyphs.CHARS
    fg: Any  # (rows, cols, 3) uint8 _GridBuf or np.ndarray
    bg: Any  # (rows, cols, 3) uint8 _GridBuf or np.ndarray

    @classmethod
    def alloc(cls, rows: int, cols: int, *, use_numpy: bool = False) -> "Cells":
        """Allocate an uninitialized/zeroed (rows, cols) Cells frame (zero-dep _GridBuf by default)."""
        if use_numpy:
            import numpy as np

            return cls(
                np.empty((rows, cols), dtype=np.int64),
                np.empty((rows, cols, 3), dtype=np.uint8),
                np.empty((rows, cols, 3), dtype=np.uint8),
            )
        return cls(
            _GridBuf((rows, cols), "int64"),
            _GridBuf((rows, cols, 3), "uint8"),
            _GridBuf((rows, cols, 3), "uint8"),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.glyph.shape[0]), int(self.glyph.shape[1]))

    @property
    def rows(self) -> int:
        return int(self.glyph.shape[0])

    @property
    def cols(self) -> int:
        return int(self.glyph.shape[1])

    def copy(self) -> "Cells":
        return Cells(self.glyph.copy(), self.fg.copy(), self.bg.copy())

    def ptrs(self) -> tuple[int, int, int]:
        return (int(self.glyph.ctypes.data), int(self.fg.ctypes.data), int(self.bg.ctypes.data))


def split_cells(image):
    """(rows*12, cols*6, 3) image -> (rows, cols, 12, 6, 3) blocks."""
    h, w, _ = image.shape
    if h % CELL_H or w % CELL_W:
        raise ValueError(f"image size {(h, w)} must be divisible by cell size {(CELL_H, CELL_W)}")
    rows, cols = h // CELL_H, w // CELL_W
    return image.reshape(rows, CELL_H, cols, CELL_W, 3).transpose(0, 2, 1, 3, 4)


def to_uint8(values):
    """Round and clamp float colour values in [0, 255] to uint8."""
    import numpy as np

    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def join_cells(blocks):
    """(rows, cols, 12, 6, 3) blocks -> (rows*12, cols*6, 3) image."""
    rows, cols = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, cols * CELL_W, 3)


def _render_numpy(cells, alpha=True, masks=None):
    """Pure-NumPy cell rasterizer oracle (lazy NumPy import)."""
    import numpy as np
    from aniterm.glyphs import ALPHA_MASKS, MASKS

    glyph = np.asarray(cells.glyph)
    fg_arr = np.asarray(cells.fg)
    bg_arr = np.asarray(cells.bg)
    if not alpha:
        m_src = MASKS if masks is None else np.asarray(masks)
        mask = m_src[glyph][..., None]
        blocks = np.where(mask, fg_arr[:, :, None, None, :], bg_arr[:, :, None, None, :])
        return join_cells(blocks)
    m_src = ALPHA_MASKS if masks is None else np.asarray(masks, dtype=np.float32)
    m = m_src[glyph][..., None]
    fg = fg_arr[:, :, None, None, :].astype(np.float32)
    bg = bg_arr[:, :, None, None, :].astype(np.float32)
    blocks = np.clip(np.rint(m * fg + (1.0 - m) * bg), 0, 255).astype(np.uint8)
    return join_cells(blocks)


def render(cells, alpha=True, masks=None):
    """Draw cells as an ideal terminal would: alpha-blended via ALPHA_MASKS (or custom masks) when alpha=True."""
    if alpha:
        try:
            from aniterm.ansi import _render_cells_rgb_c

            out = _render_cells_rgb_c(cells, masks=masks)
            if out is not None:
                return out
        except Exception:
            pass
    return _render_numpy(cells, alpha=alpha, masks=masks)
