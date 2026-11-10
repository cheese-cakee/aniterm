"""Convert cells to and from truecolor ANSI text."""

import re

import numpy as np

from aniterm.cells import Cells
from aniterm.glyphs import CHARS, INDEX

SGR = re.compile(r"\x1b\[([0-9;]*)m")
DEFAULT_FG = (255, 255, 255)
DEFAULT_BG = (0, 0, 0)


def to_ansi(cells):
    """Full-frame ANSI text, emitting a colour code only when it changes."""
    lines = []
    for r in range(cells.glyph.shape[0]):
        parts, last = [], None
        for c in range(cells.glyph.shape[1]):
            colors = (*cells.fg[r, c], *cells.bg[r, c])
            if colors != last:
                parts.append("\x1b[38;2;{};{};{};48;2;{};{};{}m".format(*colors))
                last = colors
            parts.append(CHARS[cells.glyph[r, c]])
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
