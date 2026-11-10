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
C_LIBRARY = Path(__file__).with_name("_ansi.so")
GLYPH_UTF8 = b"".join(char.encode().ljust(4, b"\0") for char in CHARS)
GLYPH_LEN = bytes(len(char.encode()) for char in CHARS)


@functools.cache
def c_encoder():
    """The C encoder from csrc/ansi.c; build it with `make`."""
    lib = ctypes.CDLL(str(C_LIBRARY))
    lib.aniterm_ansi_capacity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.aniterm_ansi_capacity.restype = ctypes.c_size_t
    lib.aniterm_ansi.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_char_p] * 2 + [ctypes.c_char_p]
    lib.aniterm_ansi.restype = ctypes.c_size_t
    return lib


def to_ansi_bytes(cells):
    """The same text as to_ansi, as UTF-8 bytes from the C encoder."""
    lib = c_encoder()
    glyph = np.ascontiguousarray(cells.glyph, dtype=np.int64)
    fg = np.ascontiguousarray(cells.fg, dtype=np.uint8)
    bg = np.ascontiguousarray(cells.bg, dtype=np.uint8)
    rows, cols = glyph.shape
    # The C side indexes its glyph table directly, so an out-of-range index would read past it.
    if glyph.size and not 0 <= glyph.min() <= glyph.max() < len(CHARS):
        raise ValueError("glyph index out of range")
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
