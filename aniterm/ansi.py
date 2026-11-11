"""Convert cells to and from truecolor ANSI text."""

import ctypes
import functools
import re
from pathlib import Path

import numpy as np

from aniterm.cells import Cells
from aniterm.glyphs import CHARS, INDEX

SGR = re.compile(r"\x1b\[([0-9;]*)m")
DEFAULT_FG = (255, 255, 255)
DEFAULT_BG = (0, 0, 0)


COLOUR_CODE = "\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm"
FG_CODE = "\x1b[38;2;%d;%d;%dm"
BG_CODE = "\x1b[48;2;%d;%d;%dm"
C_LIBRARY = Path(__file__).with_name("_ansi.so")
GLYPH_UTF8 = b"".join(char.encode().ljust(4, b"\0") for char in CHARS)
GLYPH_LEN = bytes(len(char.encode()) for char in CHARS)


@functools.cache
def c_encoder():
    """The C encoder from csrc/ansi.c; build it with `make`."""
    lib = ctypes.CDLL(str(C_LIBRARY), use_errno=True)
    lib.aniterm_ansi_capacity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.aniterm_ansi_capacity.restype = ctypes.c_size_t
    lib.aniterm_ansi.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_char_p] * 2 + [ctypes.c_char_p]
    lib.aniterm_ansi.restype = ctypes.c_size_t
    lib.aniterm_ansi_diff_capacity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.aniterm_ansi_diff_capacity.restype = ctypes.c_size_t
    lib.aniterm_ansi_diff.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_char_p] * 2
                                     + [ctypes.c_void_p] * 4)
    lib.aniterm_ansi_diff.restype = ctypes.c_size_t
    lib.aniterm_write_all.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_read_exact.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_write_frame.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    return lib


def c_arrays(cells, shape=None):
    """Contiguous int64 glyphs and uint8 colours, checked so the C side cannot read or write past any array:
    glyph indices inside the table, colours (rows, cols, 3), and the grid equal to shape when given."""
    glyph = np.ascontiguousarray(cells.glyph, dtype=np.int64)
    fg = np.ascontiguousarray(cells.fg, dtype=np.uint8)
    bg = np.ascontiguousarray(cells.bg, dtype=np.uint8)
    if glyph.ndim != 2 or fg.shape != glyph.shape + (3,) or bg.shape != fg.shape:
        raise ValueError(f"cells must be (rows, cols) glyphs with (rows, cols, 3) colours, got {glyph.shape}, "
                         f"{fg.shape}, {bg.shape}")
    if shape is not None and glyph.shape != tuple(shape):
        raise ValueError(f"expected a {tuple(shape)} grid, got {glyph.shape}")
    if glyph.size and not 0 <= glyph.min() <= glyph.max() < len(CHARS):
        raise ValueError("glyph index out of range")
    return glyph, fg, bg


class DiffWriter:
    """Encodes each frame as a diff against the last one in C and writes it to fd, with no Python bytes."""

    def __init__(self, fd, rows, cols, top=0, left=0, tolerance=0):
        if not (0 < rows and 0 < cols and 0 <= top and 0 <= left and top + rows < 1000 and left + cols < 1000):
            raise ValueError("picture must fit inside a 999x999-cell screen")
        self.fd, self.lib, self.prev = fd, c_encoder(), None
        self.shape, self.top, self.left, self.tolerance = (rows, cols), top, left, tolerance
        self.buffer = ctypes.create_string_buffer(self.lib.aniterm_ansi_diff_capacity(rows, cols))

    def encode(self, cells, cell_bytes=None):
        """Encode cells against what the screen shows into the buffer; returns the byte count. cell_bytes, an
        int32 array of the grid's shape, receives each cell's share of it."""
        # The buffer was sized for this writer's grid, so any other shape would overflow it in C.
        glyph, fg, bg = c_arrays(cells, self.shape)
        if cell_bytes is not None and (cell_bytes.dtype != np.int32 or cell_bytes.shape != self.shape
                                       or not cell_bytes.flags.c_contiguous):
            raise ValueError(f"cell_bytes must be a contiguous int32 array of shape {self.shape}")
        shown_fg, shown_bg = np.empty_like(fg), np.empty_like(bg)
        prev = self.prev or (None, None, None)
        size = self.lib.aniterm_ansi_diff(glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
                                          *(None if a is None else a.ctypes.data for a in prev),
                                          *glyph.shape, self.top, self.left, self.tolerance, GLYPH_UTF8, GLYPH_LEN,
                                          self.buffer, shown_fg.ctypes.data, shown_bg.ctypes.data,
                                          None if cell_bytes is None else cell_bytes.ctypes.data)
        self.prev = (glyph.copy(), shown_fg, shown_bg)
        return size

    def repaint(self):
        """Forget what the screen shows, so the next frame is sent in full (after a resize or clear)."""
        self.prev = None

    def write(self, cells):
        """Write the diff for cells to fd as one synchronized update; returns the byte count."""
        size = self.encode(cells)
        if self.lib.aniterm_write_frame(self.fd, self.buffer, size) != 0:
            raise OSError(ctypes.get_errno(), "write to terminal failed")
        return size


def to_ansi_diff_bytes(cells, prev=None, top=0, left=0, tolerance=0):
    """The same as to_ansi_diff, with the text as UTF-8 bytes from the C encoder."""
    writer = DiffWriter(-1, *cells.glyph.shape, top, left, tolerance)
    if prev is not None:
        writer.prev = c_arrays(prev, cells.glyph.shape)
    size = writer.encode(cells)
    return writer.buffer.raw[:size], Cells(*writer.prev)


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
    colours = np.concatenate([cells.fg, cells.bg], -1)
    changed = np.ones(cells.glyph.shape, dtype=bool)
    changed[:, 1:] = (colours[:, 1:] != colours[:, :-1]).any(-1)
    # Plain Python ints and strs: per-cell work on NumPy scalars is what made this slow.
    chars = np.array(CHARS, dtype=object)[cells.glyph].tolist()
    lines = []
    for row_colours, row_changed, row_chars in zip(colours.tolist(), changed.tolist(), chars):
        parts = [COLOUR_CODE % tuple(colour) + char if change else char
                 for colour, change, char in zip(row_colours, row_changed, row_chars)]
        lines.append("".join(parts) + "\x1b[0m")
    return "\n".join(lines) + "\n"


def within(a, b, tolerance):
    return max(abs(x - y) for x, y in zip(a, b)) <= tolerance


def to_ansi_diff(cells, prev=None, top=0, left=0, tolerance=0):
    """(ANSI text, cells as shown) turning a screen that shows prev into cells: changed cells only, with cursor moves.

    The picture's top-left cell sits at screen (top, left), zero-based; prev None means nothing is shown yet. A
    colour within tolerance per channel of what the screen or the terminal already holds is reused instead of
    sent, so the shown colours stay within tolerance of cells. Only the colour halves that differ from the
    terminal's current ones are emitted (fg, bg or both); each frame sets them from scratch.
    """
    fg, bg = cells.fg.tolist(), cells.bg.tolist()
    prev_fg = prev.fg.tolist() if prev is not None else None
    prev_bg = prev.bg.tolist() if prev is not None else None
    shown_fg, shown_bg = [row[:] for row in fg], [row[:] for row in bg]
    rows, cols = cells.glyph.shape
    parts, cursor, cur_fg, cur_bg = [], None, None, None
    for r in range(rows):
        for c in range(cols):
            f, b = fg[r][c], bg[r][c]
            if (prev is not None and cells.glyph[r, c] == prev.glyph[r, c] and within(f, prev_fg[r][c], tolerance)
                    and within(b, prev_bg[r][c], tolerance)):
                shown_fg[r][c], shown_bg[r][c] = prev_fg[r][c], prev_bg[r][c]
                continue
            if cur_fg is not None and within(f, cur_fg, tolerance):
                f = cur_fg
            if cur_bg is not None and within(b, cur_bg, tolerance):
                b = cur_bg
            shown_fg[r][c], shown_bg[r][c] = f, b
            if cursor != (r, c):
                parts.append(f"[{top + r + 1};{left + c + 1}H")
            if cur_fg is None or (f != cur_fg and b != cur_bg):
                parts.append(COLOUR_CODE % (*f, *b))
            elif f != cur_fg:
                parts.append(FG_CODE % tuple(f))
            elif b != cur_bg:
                parts.append(BG_CODE % tuple(b))
            cur_fg, cur_bg = f, b
            parts.append(CHARS[cells.glyph[r, c]])
            # Writing the last column leaves the cursor in the terminal's pending-wrap state; always move.
            cursor = (r, c + 1) if c + 1 < cols else None
    shown = Cells(cells.glyph, np.array(shown_fg, np.uint8).reshape(cells.fg.shape),
                  np.array(shown_bg, np.uint8).reshape(cells.bg.shape))
    return "".join(parts), shown


def parse_ansi(text, rows, cols):
    """Parse SGR-coloured text into cells, resolving reverse video to the colours shown."""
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
        elif code in (38, 48) and codes[i + 1] == 2:
            color = tuple(codes[i + 2:i + 5])
            fg, bg = (color, bg) if code == 38 else (fg, color)
            i += 4
        else:
            raise ValueError(f"unsupported SGR code {code}")
        i += 1
    return fg, bg, reverse
