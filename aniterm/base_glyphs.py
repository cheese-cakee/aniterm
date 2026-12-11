"""The 76 glyphs defined by hand: space, blocks, quadrants and sextants, as 12x6 pixel masks (True = foreground)."""

import struct

CELL_H = 12
CELL_W = 6

QUADRANT_CHARS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"

_MASK_FMT = {
    "bool": ("?", 1),
    "float32": ("f", 4),
}


class _MaskView:
    """Lightweight zero-dependency read-only view over contiguous bool or float32 mask bytes."""

    __slots__ = ("_raw", "_offset", "shape", "dtype_name", "_fmt", "_itemsize", "size", "nbytes", "ndim")

    def __init__(self, raw: bytes, shape: tuple[int, ...], dtype_name: str, _offset: int = 0):
        fmt, itemsize = _MASK_FMT[dtype_name]
        size = 1
        for dim in shape:
            size *= dim
        self._raw = raw
        self._offset = _offset
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype_name = dtype_name
        self._fmt = fmt
        self._itemsize = itemsize
        self.size = size
        self.nbytes = size * itemsize

    def tobytes(self) -> bytes:
        if self._offset == 0 and self.nbytes == len(self._raw):
            return self._raw
        return self._raw[self._offset:self._offset + self.nbytes]

    def __bytes__(self) -> bytes:
        return self.tobytes()

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __buffer__(self, flags):
        sub = memoryview(self._raw)[self._offset:self._offset + self.nbytes]
        if self.size == 0:
            return sub.cast(self._fmt)
        return sub.cast(self._fmt, shape=self.shape)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        np_dtype = np.bool_ if self.dtype_name == "bool" else np.float32
        arr = np.frombuffer(self._raw, dtype=np_dtype, count=self.size, offset=self._offset).reshape(self.shape)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy:
            arr = arr.copy()
        return arr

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
                    return _MaskView(b"", (0,), self.dtype_name, 0)
                parts = [self[i][rest] for i in indices]
                first = parts[0]
                if isinstance(first, _MaskView):
                    raw = b"".join(p._raw[p._offset:p._offset + p.nbytes] for p in parts)
                    return _MaskView(raw, (len(parts),) + first.shape, self.dtype_name, 0)
                fmt = "B" if self.dtype_name == "bool" else "<f"
                raw = b"".join(struct.pack(fmt, int(v) if self.dtype_name == "bool" else float(v)) for v in parts)
                return _MaskView(raw, (len(parts),), self.dtype_name, 0)
            raise TypeError(f"unsupported index type: {type(head).__name__}")
        if isinstance(key, int):
            n = self.shape[0]
            if key < 0:
                key += n
            if key < 0 or key >= n:
                raise IndexError(key)
            if self.ndim == 1:
                off = self._offset + key * self._itemsize
                if self.dtype_name == "bool":
                    return bool(self._raw[off])
                return struct.unpack_from("<f", self._raw, off)[0]
            stride_bytes = (self.nbytes // n) if n else 0
            return _MaskView(self._raw, self.shape[1:], self.dtype_name, self._offset + key * stride_bytes)
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step == 1:
                stride_bytes = (self.nbytes // self.shape[0]) if self.shape[0] else 0
                count = max(0, stop - start)
                return _MaskView(
                    self._raw, (count,) + self.shape[1:], self.dtype_name, self._offset + start * stride_bytes
                )
            stride_bytes = (self.nbytes // self.shape[0]) if self.shape[0] else 0
            indices = range(start, stop, step)
            chunks = b"".join(
                self._raw[self._offset + i * stride_bytes:self._offset + (i + 1) * stride_bytes]
                for i in indices
            )
            return _MaskView(chunks, (len(indices),) + self.shape[1:], self.dtype_name, 0)
        raise TypeError(f"unsupported index type: {type(key).__name__}")

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def tolist(self):
        return memoryview(self).tolist()


def sextant_char(bits):
    """Unicode character for a 2x3 sextant pattern; bit k is row k//2, column k%2."""
    named = {0: " ", 21: "▌", 42: "▐", 63: "█"}
    if bits in named:
        return named[bits]
    # The Unicode block skips the four patterns that already exist as older characters.
    return chr(0x1FB00 + bits - 1 - (bits > 21) - (bits > 42))


def grid_mask_bytes(bits, rows, cols):
    """72-byte (12x6 row-major) mask of 0/1 values for a rows x cols sub-cell pattern."""
    mask = bytearray(CELL_H * CELL_W)
    sub_h, sub_w = CELL_H // rows, CELL_W // cols
    for k in range(rows * cols):
        if bits >> k & 1:
            r, c = divmod(k, cols)
            y0, x0 = r * sub_h, c * sub_w
            ones = b"\x01" * sub_w
            for y in range(y0, y0 + sub_h):
                row_off = y * CELL_W + x0
                mask[row_off:row_off + sub_w] = ones
    return bytes(mask)


def grid_mask(bits, rows, cols):
    """Mask for a rows x cols sub-cell pattern; bit k is row k//cols, column k%cols."""
    raw = grid_mask_bytes(bits, rows, cols)
    try:
        import numpy as np

        return np.frombuffer(raw, dtype=np.bool_).reshape(CELL_H, CELL_W).copy()
    except ImportError:
        return _MaskView(raw, (CELL_H, CELL_W), "bool")


def _build_base_glyphs():
    """Return (chars, mask_bytes_tuple) for blocks, quadrants and sextants, without duplicates."""
    chars, masks = [], []
    for bits in range(64):
        chars.append(sextant_char(bits))
        masks.append(grid_mask_bytes(bits, rows=3, cols=2))
    for bits, char in enumerate(QUADRANT_CHARS):
        if char not in chars:
            chars.append(char)
            masks.append(grid_mask_bytes(bits, rows=2, cols=2))
    return chars, tuple(masks)


BASE_CHARS, BASE_MASK_BYTES = _build_base_glyphs()
_BASE_MASK_FLAT = b"".join(BASE_MASK_BYTES)
_BASE_MASKS_NP = None


def build_glyphs():
    """Return (chars, masks) for blocks, quadrants and sextants, without duplicates."""
    return list(BASE_CHARS), __getattr__("BASE_MASKS")


def __getattr__(name):
    global _BASE_MASKS_NP
    if name == "BASE_MASKS":
        try:
            import numpy as np
        except ImportError:
            return _MaskView(_BASE_MASK_FLAT, (len(BASE_CHARS), CELL_H, CELL_W), "bool")
        if _BASE_MASKS_NP is None:
            _BASE_MASKS_NP = np.frombuffer(_BASE_MASK_FLAT, dtype=np.bool_).reshape(
                len(BASE_CHARS), CELL_H, CELL_W
            ).copy()
        return _BASE_MASKS_NP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
