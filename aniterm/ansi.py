"""Convert cells to and from truecolor ANSI text."""

import ctypes
import functools
import re
from pathlib import Path

import numpy as np

from aniterm.cells import Cells
from aniterm.glyphs import CHARS, INDEX, MASKS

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
                                     + [ctypes.c_void_p] * 7)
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
        shown_glyph, shown_fg, shown_bg = np.empty_like(glyph), np.empty_like(fg), np.empty_like(bg)
        prev = self.prev or (None, None, None)
        size = self.lib.aniterm_ansi_diff(glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
                                          *(None if a is None else a.ctypes.data for a in prev),
                                          *glyph.shape, self.top, self.left, self.tolerance, GLYPH_UTF8, GLYPH_LEN,
                                          GLYPH_COMP.ctypes.data, GLYPH_SHOWS.ctypes.data, self.buffer,
                                          shown_glyph.ctypes.data, shown_fg.ctypes.data, shown_bg.ctypes.data,
                                          None if cell_bytes is None else cell_bytes.ctypes.data)
        self.prev = (shown_glyph, shown_fg, shown_bg)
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


def glyph_tables(masks=MASKS):
    """Per glyph: its complement's index (-1 if the table has none), and which colours it shows (bit 0: fg pixels,
    bit 1: bg pixels)."""
    flat = masks.reshape(len(masks), -1)
    index = {m.tobytes(): i for i, m in enumerate(flat)}
    complement = np.array([index.get((~m).tobytes(), -1) for m in flat], np.int32)
    shows = (flat.any(1) * 1 + (~flat).any(1) * 2).astype(np.uint8)
    return complement, shows


GLYPH_COMP, GLYPH_SHOWS = glyph_tables()


def colour_code(send_fg, send_bg, f, b):
    if send_fg and send_bg:
        return COLOUR_CODE % (*f, *b)
    if send_fg:
        return FG_CODE % tuple(f)
    return BG_CODE % tuple(b) if send_bg else ""


def to_ansi_diff(cells, prev=None, top=0, left=0, tolerance=0):
    """(ANSI text, cells as shown) turning a screen that shows prev into cells: changed cells only, with cursor moves.

    The picture's top-left cell sits at screen (top, left), zero-based; prev None means nothing is shown yet.
    Losslessly cheaper: a colour a glyph does not show is never sent, and each cell may be drawn as its complement
    glyph with fg and bg swapped, whichever needs fewer bytes. A colour within tolerance per channel of what the
    screen or the terminal already holds is reused instead of sent, so what is shown stays within tolerance.
    """
    rows, cols = cells.glyph.shape
    glyph, fg, bg = cells.glyph.tolist(), cells.fg.tolist(), cells.bg.tolist()
    shown_glyph, shown_fg, shown_bg = [row[:] for row in glyph], [row[:] for row in fg], [row[:] for row in bg]
    if prev is not None:
        prev_glyph, prev_fg, prev_bg = prev.glyph.tolist(), prev.fg.tolist(), prev.bg.tolist()
    parts, cursor, cur_fg, cur_bg = [], None, None, None
    for r in range(rows):
        for c in range(cols):
            g = glyph[r][c]
            # Orientation 0 is the cell as given, 1 its complement with fg and bg swapped.
            options = [(g, fg[r][c], bg[r][c])]
            if GLYPH_COMP[g] >= 0:
                options.append((int(GLYPH_COMP[g]), bg[r][c], fg[r][c]))
            if prev is not None and any(
                    og == prev_glyph[r][c] and (not GLYPH_SHOWS[og] & 1 or within(of, prev_fg[r][c], tolerance))
                    and (not GLYPH_SHOWS[og] & 2 or within(ob, prev_bg[r][c], tolerance)) for og, of, ob in options):
                shown_glyph[r][c], shown_fg[r][c], shown_bg[r][c] = prev_glyph[r][c], prev_fg[r][c], prev_bg[r][c]
                continue
            choices = []
            for og, of, ob in options:
                send_fg = bool(GLYPH_SHOWS[og] & 1) and not (cur_fg is not None and within(of, cur_fg, tolerance))
                send_bg = bool(GLYPH_SHOWS[og] & 2) and not (cur_bg is not None and within(ob, cur_bg, tolerance))
                cost = len(colour_code(send_fg, send_bg, of, ob)) + len(CHARS[og].encode())
                choices.append((cost, og, of, ob, send_fg, send_bg))
            _, og, of, ob, send_fg, send_bg = min(choices, key=lambda choice: choice[0])
            if cursor is not None and cursor[0] == r and cursor[1] < c:
                # Same row: "move forward n" is shorter than an absolute move; n 1 is implied.
                parts.append(f"\x1b[{c - cursor[1] if c - cursor[1] > 1 else ''}C")
            elif cursor != (r, c):
                parts.append(f"\x1b[{top + r + 1};{left + c + 1}H")
            parts.append(colour_code(send_fg, send_bg, of, ob))
            parts.append(CHARS[og])
            # A shown colour within tolerance stays the terminal's; one the glyph doesn't show is kept as given.
            shown_glyph[r][c] = og
            shown_fg[r][c] = cur_fg if GLYPH_SHOWS[og] & 1 and not send_fg else of
            shown_bg[r][c] = cur_bg if GLYPH_SHOWS[og] & 2 and not send_bg else ob
            cur_fg, cur_bg = (of if send_fg else cur_fg), (ob if send_bg else cur_bg)
            # Writing the last column leaves the cursor in the terminal's pending-wrap state; always move.
            cursor = (r, c + 1) if c + 1 < cols else None
    shown = Cells(np.array(shown_glyph, np.int64), np.array(shown_fg, np.uint8).reshape(cells.fg.shape),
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
