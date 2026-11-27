"""Convert cells to and from truecolor ANSI text."""

import ctypes
import functools
import re
from pathlib import Path

import numpy as np

from aniterm.cells import Cells
from aniterm.glyphs import ALPHA_MASKS, CHARS, INDEX, MASKS

SGR = re.compile(r"\x1b\[([0-9;]*)m")
DEFAULT_FG = (255, 255, 255)
DEFAULT_BG = (0, 0, 0)


COLOUR_CODE = "\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm"
FG_CODE = "\x1b[38;2;%d;%d;%dm"
BG_CODE = "\x1b[48;2;%d;%d;%dm"
C_LIBRARY = Path(__file__).with_name("_ansi.so")
GLYPH_UTF8 = b"".join(char.encode().ljust(4, b"\0") for char in CHARS)
GLYPH_LEN = bytes(len(char.encode()) for char in CHARS)
GLYPH_BYTE_LEN = [len(char.encode()) for char in CHARS]
_SIZE_MAX = ctypes.c_size_t(-1).value


def _build_sorted_glyph_lookup():
    pairs = sorted((int.from_bytes(char.encode().ljust(4, b"\0"), "big"), i) for i, char in enumerate(CHARS))
    keys = np.array([k for k, _ in pairs], dtype=np.uint32)
    idx = np.array([i for _, i in pairs], dtype=np.int32)
    return keys, idx


_GLYPH_SORTED_KEYS, _GLYPH_SORTED_IDX = _build_sorted_glyph_lookup()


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
    lib.aniterm_ansi_diff.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 8 + [ctypes.c_char_p] * 2
                                      + [ctypes.c_void_p] * 7)
    lib.aniterm_ansi_diff.restype = ctypes.c_size_t
    lib.aniterm_parse_ansi.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_parse_ansi.restype = ctypes.c_int
    lib.aniterm_write_all.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_read_exact.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    lib.aniterm_write_frame.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    return lib


def c_arrays(cells, shape=None, check_glyphs=True):
    """Contiguous int64 glyphs and uint8 colours, checked so the C side cannot read or write past any array:
    glyph indices inside the table (when check_glyphs is True), colours (rows, cols, 3), and the grid equal
    to shape when given."""
    glyph = cells.glyph if cells.glyph.dtype == np.int64 and cells.glyph.flags.c_contiguous else np.ascontiguousarray(cells.glyph, dtype=np.int64)
    fg = cells.fg if cells.fg.dtype == np.uint8 and cells.fg.flags.c_contiguous else np.ascontiguousarray(cells.fg, dtype=np.uint8)
    bg = cells.bg if cells.bg.dtype == np.uint8 and cells.bg.flags.c_contiguous else np.ascontiguousarray(cells.bg, dtype=np.uint8)
    if glyph.ndim != 2 or fg.shape != glyph.shape + (3,) or bg.shape != fg.shape:
        raise ValueError(f"cells must be (rows, cols) glyphs with (rows, cols, 3) colours, got {glyph.shape}, "
                         f"{fg.shape}, {bg.shape}")
    if shape is not None and glyph.shape != tuple(shape):
        raise ValueError(f"expected a {tuple(shape)} grid, got {glyph.shape}")
    if check_glyphs and glyph.size and not 0 <= glyph.min() <= glyph.max() < len(CHARS):
        raise ValueError("glyph index out of range")
    return glyph, fg, bg


class DiffWriter:
    """Encodes each frame as a diff against the last one in C and writes it to fd, with no Python bytes."""

    def __init__(self, fd, rows, cols, top=0, left=0, tolerance=0, perceptual=False, use_rep=True):
        if not (0 < rows and 0 < cols and 0 <= top and 0 <= left and top + rows < 1000 and left + cols < 1000):
            raise ValueError("picture must fit inside a 999x999-cell screen")
        self.fd, self.lib, self.prev = fd, c_encoder(), None
        self.shape, self.top, self.left, self.tolerance = (rows, cols), top, left, tolerance
        self.perceptual, self.use_rep = bool(perceptual), bool(use_rep)
        self.buffer = ctypes.create_string_buffer(self.lib.aniterm_ansi_diff_capacity(rows, cols))
        self._shown_bufs = [
            (np.empty((rows, cols), dtype=np.int64),
             np.empty((rows, cols, 3), dtype=np.uint8),
             np.empty((rows, cols, 3), dtype=np.uint8))
            for _ in range(2)
        ]
        self._buf_idx = 0

    def encode(self, cells, cell_bytes=None):
        """Encode cells against what the screen shows into the buffer; returns the byte count. cell_bytes, an
        int32 array of the grid's shape, receives each cell's share of it."""
        # The buffer was sized for this writer's grid, so any other shape would overflow it in C.
        glyph, fg, bg = c_arrays(cells, self.shape, check_glyphs=False)
        if cell_bytes is not None and (cell_bytes.dtype != np.int32 or cell_bytes.shape != self.shape
                                       or not cell_bytes.flags.c_contiguous):
            raise ValueError(f"cell_bytes must be a contiguous int32 array of shape {self.shape}")
        if self.prev is self._shown_bufs[self._buf_idx]:
            self._buf_idx ^= 1
        shown_glyph, shown_fg, shown_bg = self._shown_bufs[self._buf_idx]
        prev = self.prev or (None, None, None)
        size = self.lib.aniterm_ansi_diff(
            glyph.ctypes.data, fg.ctypes.data, bg.ctypes.data,
            *(None if a is None else a.ctypes.data for a in prev),
            *glyph.shape, self.top, self.left, self.tolerance, len(CHARS),
            int(self.perceptual), int(self.use_rep), GLYPH_UTF8, GLYPH_LEN,
            GLYPH_COMP.ctypes.data, GLYPH_SHOWS.ctypes.data, self.buffer,
            shown_glyph.ctypes.data, shown_fg.ctypes.data, shown_bg.ctypes.data,
            None if cell_bytes is None else cell_bytes.ctypes.data,
        )
        if size == _SIZE_MAX:
            raise ValueError("glyph index out of range")
        self._buf_idx ^= 1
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


def to_ansi_diff_bytes(cells, prev=None, top=0, left=0, tolerance=0, perceptual=False, use_rep=True):
    """The same as to_ansi_diff, with the text as UTF-8 bytes from the C encoder."""
    writer = DiffWriter(-1, *cells.glyph.shape, top, left, tolerance, perceptual=perceptual, use_rep=use_rep)
    if prev is not None:
        writer.prev = c_arrays(prev, cells.glyph.shape)
    size = writer.encode(cells)
    return writer.buffer.raw[:size], Cells(*(a.copy() for a in writer.prev))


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


def glyph_tables(masks=MASKS):
    """Per glyph: its complement's index (-1 if the table has none), and which colours it shows (bit 0: fg pixels,
    bit 1: bg pixels). Supports both bool masks and float32 [0, 1] masks."""
    if masks.dtype == np.bool_:
        q = np.where(masks, np.uint8(255), np.uint8(0))
    else:
        q = np.round(masks * 255).astype(np.uint8)
    flat = q.reshape(len(q), -1)
    index = {m.tobytes(): i for i, m in enumerate(flat)}
    complement = np.array([index.get((255 - m).tobytes(), -1) for m in flat], np.int32)
    shows = ((flat > 0).any(1) * 1 + (flat < 255).any(1) * 2).astype(np.uint8)
    return complement, shows


GLYPH_COMP, GLYPH_SHOWS = glyph_tables(ALPHA_MASKS)
_GLYPH_COMP_LIST = GLYPH_COMP.tolist()
_GLYPH_SHOWS_LIST = GLYPH_SHOWS.tolist()


def colour_code(send_fg, send_bg, f, b):
    if send_fg and send_bg:
        return COLOUR_CODE % (*f, *b)
    if send_fg:
        return FG_CODE % tuple(f)
    return BG_CODE % tuple(b) if send_bg else ""


def _colour_code_bytes(send_fg, send_bg, f, b):
    if send_fg and send_bg:
        return (7 + (3 if f[0] >= 100 else 2 if f[0] >= 10 else 1)
                + (3 if f[1] >= 100 else 2 if f[1] >= 10 else 1)
                + (3 if f[2] >= 100 else 2 if f[2] >= 10 else 1) + 2
                + 6 + (3 if b[0] >= 100 else 2 if b[0] >= 10 else 1)
                + (3 if b[1] >= 100 else 2 if b[1] >= 10 else 1)
                + (3 if b[2] >= 100 else 2 if b[2] >= 10 else 1) + 2 + 1)
    if send_fg or send_bg:
        c = f if send_fg else b
        return (7 + (3 if c[0] >= 100 else 2 if c[0] >= 10 else 1)
                + (3 if c[1] >= 100 else 2 if c[1] >= 10 else 1)
                + (3 if c[2] >= 100 else 2 if c[2] >= 10 else 1) + 2 + 1)
    return 0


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


def to_ansi_diff(cells, prev=None, top=0, left=0, tolerance=0, perceptual=False, use_rep=True):
    """(ANSI text, cells as shown) turning a screen that shows prev into cells: changed cells only, with cursor moves.

    The picture's top-left cell sits at screen (top, left), zero-based; prev None means nothing is shown yet.
    Uses shortest ECMA-48/VT cursor moves, 2-state row Viterbi DP over {orientation 0, complement 1}, and optional
    REP (\x1b[{k}b) run-length compression. Byte-identical to aniterm_ansi_diff in C.
    """
    rows, cols = cells.glyph.shape
    glyph, fg, bg = cells.glyph.tolist(), cells.fg.tolist(), cells.bg.tolist()
    shown_glyph, shown_fg, shown_bg = [row[:] for row in glyph], [row[:] for row in fg], [row[:] for row in bg]
    if prev is not None:
        prev_glyph, prev_fg, prev_bg = prev.glyph.tolist(), prev.fg.tolist(), prev.bg.tolist()
    parts, cursor, cur_fg, cur_bg = [], None, None, None
    comp_list, shows_list, glen_list = _GLYPH_COMP_LIST, _GLYPH_SHOWS_LIST, GLYPH_BYTE_LEN

    for r in range(rows):
        changed_cols = []
        for c in range(cols):
            g = glyph[r][c]
            options = [(g, fg[r][c], bg[r][c])]
            cg = comp_list[g]
            if cg >= 0:
                options.append((cg, bg[r][c], fg[r][c]))
            if prev is not None and any(
                    og == prev_glyph[r][c]
                    and (not (shows_list[og] & 1) or within_colour(of, prev_fg[r][c], tolerance, perceptual))
                    and (not (shows_list[og] & 2) or within_colour(ob, prev_bg[r][c], tolerance, perceptual))
                    for og, of, ob in options):
                shown_glyph[r][c], shown_fg[r][c], shown_bg[r][c] = prev_glyph[r][c], prev_fg[r][c], prev_bg[r][c]
            else:
                changed_cols.append(c)

        m = len(changed_cols)
        if m == 0:
            continue

        # 2-state row Viterbi DP over {orientation 0, complement 1}.
        dp = [None, None]
        back = [[0, 0] for _ in range(m)]
        for t, c in enumerate(changed_cols):
            g = glyph[r][c]
            options = [(g, fg[r][c], bg[r][c])]
            cg = comp_list[g]
            if cg >= 0:
                options.append((cg, bg[r][c], fg[r][c]))
            next_dp = [None, None]
            for s, (og, of, ob) in enumerate(options):
                shows = shows_list[og]
                glen = glen_list[og]
                if t == 0:
                    sfg = bool(shows & 1) and not (cur_fg is not None and within_colour(of, cur_fg, tolerance, perceptual))
                    sbg = bool(shows & 2) and not (cur_bg is not None and within_colour(ob, cur_bg, tolerance, perceptual))
                    cost = _colour_code_bytes(sfg, sbg, of, ob) + glen
                    next_dp[s] = ((cost, s, s), of if sfg else cur_fg, ob if sbg else cur_bg)
                    back[0][s] = 0
                else:
                    best = None
                    best_prev = 0
                    for ps in (0, 1):
                        if dp[ps] is None:
                            continue
                        (pcost, pcomp, pfirst), pfg, pbg = dp[ps]
                        sfg = bool(shows & 1) and not (pfg is not None and within_colour(of, pfg, tolerance, perceptual))
                        sbg = bool(shows & 2) and not (pbg is not None and within_colour(ob, pbg, tolerance, perceptual))
                        cand_key = (pcost + _colour_code_bytes(sfg, sbg, of, ob) + glen, pcomp + s, pfirst)
                        if best is None or cand_key < best[0]:
                            best = (cand_key, of if sfg else pfg, ob if sbg else pbg)
                            best_prev = ps
                    next_dp[s] = best
                    back[t][s] = best_prev
            dp = next_dp

        cur_s = 1 if (dp[1] is not None and (dp[0] is None or dp[1][0] < dp[0][0])) else 0
        chosen_o = [0] * m
        for t in range(m - 1, -1, -1):
            chosen_o[t] = cur_s
            cur_s = back[t][cur_s]

        # Replay chosen orientations to populate emitted records and terminal/shown state.
        em = []
        for t, c in enumerate(changed_cols):
            o = chosen_o[t]
            g = glyph[r][c]
            og, f, b = (g, fg[r][c], bg[r][c]) if o == 0 else (comp_list[g], bg[r][c], fg[r][c])
            shows = shows_list[og]
            sfg = bool(shows & 1) and not (cur_fg is not None and within_colour(f, cur_fg, tolerance, perceptual))
            sbg = bool(shows & 2) and not (cur_bg is not None and within_colour(b, cur_bg, tolerance, perceptual))
            eff_fg = cur_fg if (shows & 1) and not sfg else f
            eff_bg = cur_bg if (shows & 2) and not sbg else b
            shown_glyph[r][c], shown_fg[r][c], shown_bg[r][c] = og, eff_fg, eff_bg
            if sfg:
                cur_fg = f
            if sbg:
                cur_bg = b
            em.append((c, og, shows, sfg, sbg, f, b, eff_fg, eff_bg))

        # Emit row cells with optional REP (\x1b[{k}b) run-length compression.
        t = 0
        while t < m:
            c0, og0, shows0, sfg0, sbg0, f0, b0, eff_fg0, eff_bg0 = em[t]
            run_len = 1
            if use_rep:
                while t + run_len < m:
                    cn, ogn, _, sfgn, sbgn, _, _, eff_fgn, eff_bgn = em[t + run_len]
                    if cn != em[t + run_len - 1][0] + 1:
                        break
                    if ogn != og0 or sfgn or sbgn:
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
            parts.append(colour_code(sfg0, sbg0, f0, b0))
            parts.append(CHARS[og0])
            if do_rep:
                parts.append(f"\x1b[{k if k > 1 else ''}b")
                end_col = c0 + run_len - 1
                cursor = (r, end_col + 1) if end_col + 1 < cols else None
                t += run_len
            else:
                cursor = (r, c0 + 1) if c0 + 1 < cols else None
                t += 1

    shown = Cells(np.array(shown_glyph, np.int64), np.array(shown_fg, np.uint8).reshape(cells.fg.shape),
                  np.array(shown_bg, np.uint8).reshape(cells.bg.shape))
    return "".join(parts), shown


def _parse_ansi_py(text, rows, cols):
    """Python oracle: parse SGR-coloured text into cells, resolving reverse video to the colours shown."""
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
    data = text.encode("utf-8")
    glyph = np.empty((rows, cols), dtype=np.int64)
    fg_out = np.empty((rows, cols, 3), dtype=np.uint8)
    bg_out = np.empty((rows, cols, 3), dtype=np.uint8)
    rc = c_encoder().aniterm_parse_ansi(
        data, len(data), rows, cols,
        _GLYPH_SORTED_KEYS.ctypes.data, _GLYPH_SORTED_IDX.ctypes.data, len(CHARS),
        glyph.ctypes.data, fg_out.ctypes.data, bg_out.ctypes.data,
    )
    if rc == 0:
        return Cells(glyph, fg_out, bg_out)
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
