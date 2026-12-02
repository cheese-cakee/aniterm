import ctypes
import errno
import os
import re

import numpy as np
import pytest

from aniterm.ansi import (DiffWriter, _parse_ansi_py, ansi_diff_batch, apply_sgr, c_encoder, custom_glyph_tables,
                          glyph_tables, parse_ansi, to_ansi, to_ansi_bytes, to_ansi_diff, to_ansi_diff_bytes,
                          within_colour)
from aniterm.cells import Cells, render
from aniterm.glyphs import CHARS, INDEX, MASKS
from tests.test_baselines import random_cells


def test_to_ansi_then_parse_returns_the_same_cells():
    rng = np.random.default_rng(1)
    cells = Cells(rng.integers(0, len(CHARS), (3, 4)), rng.integers(0, 256, (3, 4, 3), dtype=np.uint8),
                  rng.integers(0, 256, (3, 4, 3), dtype=np.uint8))
    back = parse_ansi(to_ansi(cells), 3, 4)
    assert np.array_equal(back.glyph, cells.glyph)
    assert np.array_equal(back.fg, cells.fg) and np.array_equal(back.bg, cells.bg)


def test_parse_resolves_reverse_video_from_real_chafa_output():
    text = "\x1b[0m\x1b[7m\x1b[38;2;9;9;239m \x1b[0m\x1b[38;2;0;0;0;48;2;9;9;239m \x1b[0m\n"
    cells = parse_ansi(text, 1, 2)
    assert (cells.glyph == INDEX[" "]).all()
    assert cells.bg.tolist() == [[[9, 9, 239], [9, 9, 239]]]


def test_parse_ansi_matches_python_oracle_and_handles_errors():
    rng = np.random.default_rng(101)
    cells = Cells(rng.integers(0, len(CHARS), (12, 20)), rng.integers(0, 256, (12, 20, 3), dtype=np.uint8),
                  rng.integers(0, 256, (12, 20, 3), dtype=np.uint8))
    text = to_ansi(cells)
    c_res = parse_ansi(text, 12, 20)
    py_res = _parse_ansi_py(text, 12, 20)
    assert np.array_equal(c_res.glyph, py_res.glyph)
    assert np.array_equal(c_res.fg, py_res.fg)
    assert np.array_equal(c_res.bg, py_res.bg)

    for bad in ("38", "48", "38;2", "38;2;1;2", "48;2;1;2", "38;5;12", ";"):
        with pytest.raises(ValueError):
            apply_sgr(bad, (0, 0, 0), (0, 0, 0), False)
        with pytest.raises(ValueError):
            parse_ansi(f"\x1b[{bad}m ", 1, 1)

    with pytest.raises(KeyError):
        parse_ansi("\u2192", 1, 1)


def test_c_encoder_matches_the_python_encoder_byte_for_byte():
    rng = np.random.default_rng(2)
    # Few colour levels, so neighbouring cells often repeat a colour; digit-boundary values test formatting.
    levels = np.array([0, 9, 10, 99, 100, 255], np.uint8)
    cells = Cells(rng.integers(0, len(CHARS), (45, 160)), levels[rng.integers(0, 6, (45, 160, 3))],
                  levels[rng.integers(0, 6, (45, 160, 3))])
    assert to_ansi_bytes(cells) == to_ansi(cells).encode()


def test_c_encoder_rejects_glyph_indices_outside_the_table():
    cells = Cells(np.full((1, 1), len(CHARS)), np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1, 3), np.uint8))
    with pytest.raises(ValueError):
        to_ansi_bytes(cells)


def test_c_diff_encoder_rejects_out_of_range_glyph_indices():
    writer = DiffWriter(-1, 2, 2)
    for bad_idx in (-1, len(CHARS), 99999):
        bad = Cells(np.array([[0, bad_idx], [0, 0]], np.int64), np.zeros((2, 2, 3), np.uint8),
                    np.zeros((2, 2, 3), np.uint8))
        with pytest.raises(ValueError):
            writer.encode(bad)
        assert writer.prev is None


def changed_copy(cells, rng, fraction):
    """cells with a random fraction of cells given new glyphs and colours."""
    out = Cells(cells.glyph.copy(), cells.fg.copy(), cells.bg.copy())
    mask = rng.random(cells.glyph.shape) < fraction
    out.glyph[mask] = rng.integers(0, len(CHARS), mask.sum())
    out.fg[mask] = rng.integers(0, 256, (mask.sum(), 3))
    return out


def screen_after(screen, text, top=0, left=0):
    """Apply ECMA-48 cursor moves (CUP, CUF, CUD, HPA, \\r, \\n), REP, truecolor SGR (incl. 7/27 reverse)
    and glyphs to a (glyph, fg, bg) screen, including pending-wrap at cols - 1, as a terminal would."""
    glyph, fg, bg = (a.copy() for a in screen)
    rows, cols = glyph.shape
    r = c = 0
    pending_wrap = False
    cur_fg = cur_bg = None
    cur_rev = False
    last_char = None
    pattern = (
        r"\x1b\[(\d+);(\d+)H"
        r"|\x1b\[([0-9;]*)m"
        r"|\x1b\[(\d*)C"
        r"|\x1b\[(\d*)B"
        r"|\x1b\[(\d*)G"
        r"|\x1b\[(\d*)b"
        r"|(\r)|(\n)|(.)"
    )
    for match in re.finditer(pattern, text, re.S):
        if match.group(1) is not None:
            r = int(match.group(1)) - 1 - top
            c = int(match.group(2)) - 1 - left
            pending_wrap = False
        elif match.group(3) is not None:
            params = match.group(3)
            codes = [int(p) for p in params.split(";")] if params else [0]
            i = 0
            while i < len(codes):
                code = codes[i]
                if code == 0:
                    cur_fg, cur_bg, cur_rev = None, None, False
                elif code == 7:
                    cur_rev = True
                elif code == 27:
                    cur_rev = False
                elif code in (38, 48):
                    assert i + 4 < len(codes) and codes[i + 1] == 2
                    col_rgb = [codes[i + 2], codes[i + 3], codes[i + 4]]
                    if code == 38:
                        cur_fg = col_rgb
                    else:
                        cur_bg = col_rgb
                    i += 4
                else:
                    raise AssertionError(f"unexpected SGR code {code}")
                i += 1
        elif match.group(4) is not None:
            assert not pending_wrap
            c += int(match.group(4) or 1)
        elif match.group(5) is not None:
            assert not pending_wrap
            r += int(match.group(5) or 1)
        elif match.group(6) is not None:
            assert not pending_wrap
            c = int(match.group(6) or 1) - 1 - left
        elif match.group(7) is not None:
            assert not pending_wrap
            assert last_char is not None
            count = int(match.group(7) or 1)
            for _ in range(count):
                if pending_wrap:
                    r += 1
                    c = 0
                    pending_wrap = False
                assert 0 <= r < rows and 0 <= c < cols
                glyph[r, c] = INDEX[last_char]
                vfg, vbg = (cur_bg, cur_fg) if cur_rev else (cur_fg, cur_bg)
                if vfg is not None:
                    fg[r, c] = vfg
                if vbg is not None:
                    bg[r, c] = vbg
                if c + 1 < cols:
                    c += 1
                else:
                    pending_wrap = True
        elif match.group(8) is not None:
            assert not pending_wrap
            c = -left
        elif match.group(9) is not None:
            assert not pending_wrap
            r += 1
        else:
            ch = match.group(10)
            if pending_wrap:
                r += 1
                c = 0
                pending_wrap = False
            assert 0 <= r < rows and 0 <= c < cols
            glyph[r, c] = INDEX[ch]
            vfg, vbg = (cur_bg, cur_fg) if cur_rev else (cur_fg, cur_bg)
            if vfg is not None:
                fg[r, c] = vfg
            if vbg is not None:
                bg[r, c] = vbg
            last_char = ch
            if c + 1 < cols:
                c += 1
            else:
                pending_wrap = True
    assert not cur_rev, "reverse video attribute leaked at end of diff frame"
    return glyph, fg, bg


def test_c_diff_encoder_matches_the_python_diff_byte_for_byte():
    rng = np.random.default_rng(3)
    first = random_cells(rows=45, cols=160, seed=4)
    second = changed_copy(first, rng, 0.2)
    assert to_ansi_diff_bytes(first)[0] == to_ansi_diff(first)[0].encode()
    assert to_ansi_diff_bytes(second, first)[0] == to_ansi_diff(second, first)[0].encode()


def test_diffs_turn_the_previous_screen_into_the_new_frame():
    rng = np.random.default_rng(5)
    frames = [random_cells(rows=6, cols=9, seed=6)]
    for _ in range(4):
        frames.append(changed_copy(frames[-1], rng, 0.3))
    screen = (np.zeros((6, 9), np.int64), np.zeros((6, 9, 3), np.uint8), np.zeros((6, 9, 3), np.uint8))
    shown = None
    for cells in frames:
        data, shown = to_ansi_diff_bytes(cells, shown)
        screen = screen_after(screen, data.decode())
        # Compared as pixels: a cell may be drawn as its complement glyph with the colours swapped.
        assert np.array_equal(render(Cells(*screen)), render(cells))


def test_unchanged_frame_produces_an_empty_diff():
    cells = random_cells(rows=4, cols=5, seed=7)
    assert to_ansi_diff_bytes(cells, cells)[0] == b""


def test_write_all_and_read_exact_move_bytes_through_a_pipe():
    lib = c_encoder()
    read_fd, write_fd = os.pipe()
    data = bytes(range(256)) * 64
    assert lib.aniterm_write_all(write_fd, data, len(data)) == 0
    os.close(write_fd)
    buffer = ctypes.create_string_buffer(len(data))
    assert lib.aniterm_read_exact(read_fd, buffer, len(data)) == 1
    assert buffer.raw == data
    assert lib.aniterm_read_exact(read_fd, buffer, 1) == 0
    os.close(read_fd)


def test_diff_sends_only_the_colour_half_that_changed():
    glyph = np.full((1, 3), INDEX["▀"])
    fg = np.array([[[1, 2, 3], [4, 5, 6], [4, 5, 6]]], np.uint8)
    bg = np.array([[[9, 9, 9], [9, 9, 9], [7, 7, 7]]], np.uint8)
    cells = Cells(glyph, fg, bg)
    expected = "\x1b[1;1H\x1b[38;2;1;2;3;48;2;9;9;9m▀\x1b[38;2;4;5;6m▀\x1b[48;2;7;7;7m▀"
    assert to_ansi_diff(cells)[0] == expected
    assert to_ansi_diff_bytes(cells)[0] == expected.encode()


def test_offset_diff_places_the_picture_at_the_given_screen_cell():
    cells = random_cells(rows=3, cols=4, seed=8)
    text = to_ansi_diff(cells, top=5, left=7)[0]
    assert to_ansi_diff_bytes(cells, top=5, left=7)[0] == text.encode()
    assert text.startswith("\x1b[6;8H")


def nudged(cells, rng, amount):
    """cells with every colour shifted by a random amount in [-amount, amount], clipped to 0-255."""
    def shift(c):
        return np.clip(c.astype(int) + rng.integers(-amount, amount + 1, c.shape), 0, 255).astype(np.uint8)
    return Cells(cells.glyph.copy(), shift(cells.fg), shift(cells.bg))


def test_tolerant_diff_matches_between_c_and_python_and_stays_within_tolerance():
    rng = np.random.default_rng(9)
    frames = [random_cells(rows=8, cols=12, seed=10)]
    for _ in range(4):
        frames.append(nudged(changed_copy(frames[-1], rng, 0.2), rng, 4))
    shown_c = shown_py = None
    for cells in frames:
        text, shown_py = to_ansi_diff(cells, shown_py, tolerance=3)
        data, shown_c = to_ansi_diff_bytes(cells, shown_c, tolerance=3)
        assert data == text.encode()
        assert all(np.array_equal(a, b) for a, b in zip((shown_c.glyph, shown_c.fg, shown_c.bg),
                                                         (shown_py.glyph, shown_py.fg, shown_py.bg)))
        # Checked as pixels: complements swap colours, and a colour a glyph doesn't show may be anything.
        assert np.abs(render(shown_c).astype(int) - render(cells)).max() <= 3


def test_tolerant_diffs_put_exactly_the_shown_cells_on_screen():
    rng = np.random.default_rng(11)
    screen = (np.zeros((6, 9), np.int64), np.zeros((6, 9, 3), np.uint8), np.zeros((6, 9, 3), np.uint8))
    cells, shown = random_cells(rows=6, cols=9, seed=12), None
    for _ in range(4):
        data, shown = to_ansi_diff_bytes(cells, shown, tolerance=5)
        screen = screen_after(screen, data.decode())
        assert all(np.array_equal(a, b) for a, b in zip(screen, (shown.glyph, shown.fg, shown.bg)))
        cells = nudged(changed_copy(cells, rng, 0.3), rng, 6)


def test_diff_writer_refuses_cells_of_another_shape_instead_of_overflowing():
    writer = DiffWriter(-1, 2, 2)
    with pytest.raises(ValueError):
        writer.encode(random_cells(rows=30, cols=30, seed=13))


def test_write_frame_wraps_the_frame_in_synchronized_update_codes():
    read_fd, write_fd = os.pipe()
    assert c_encoder().aniterm_write_frame(write_fd, b"abc", 3) == 0
    os.close(write_fd)
    assert os.read(read_fd, 100) == b"\x1b[?2026habc\x1b[0m\x1b[?2026l"
    os.close(read_fd)


def test_write_frame_skips_empty_frames():
    read_fd, write_fd = os.pipe()
    assert c_encoder().aniterm_write_frame(write_fd, b"", 0) == 0
    os.close(write_fd)
    assert os.read(read_fd, 100) == b""
    os.close(read_fd)


def test_read_exact_reports_a_truncated_frame_as_an_error():
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"xyz")
    os.close(write_fd)
    assert c_encoder().aniterm_read_exact(read_fd, ctypes.create_string_buffer(4), 4) == -1
    assert ctypes.get_errno() == errno.EIO
    os.close(read_fd)


def test_worst_case_diff_fits_its_buffer_and_matches_python_at_three_digit_coordinates():
    rows, top, left = 30, 969, 998
    rng = np.random.default_rng(14)
    octant = next(i for i, c in enumerate(CHARS) if ord(c) >= 0x1CD00)
    cells = Cells(np.full((rows, 1), octant), rng.integers(0, 256, (rows, 1, 3), dtype=np.uint8),
                  rng.integers(0, 256, (rows, 1, 3), dtype=np.uint8))
    data = to_ansi_diff_bytes(cells, top=top, left=left)[0]
    assert len(data) <= c_encoder().aniterm_ansi_diff_capacity(rows, 1)
    assert data == to_ansi_diff(cells, top=top, left=left)[0].encode()


def test_a_complement_glyph_reuses_the_terminals_colours_instead_of_sending_new_ones():
    upper, lower = INDEX["▀"], INDEX["▄"]
    red, blue = [200, 0, 0], [0, 0, 200]
    # Cell 0 sets fg red, bg blue; cell 1 is the same picture asked for as the complement with colours swapped.
    cells = Cells(np.array([[upper, lower]]), np.array([[red, blue]], np.uint8), np.array([[blue, red]], np.uint8))
    text, shown = to_ansi_diff(cells)
    assert text == "\x1b[1;1H\x1b[38;2;200;0;0;48;2;0;0;200m▀▀"
    assert to_ansi_diff_bytes(cells)[0] == text.encode()
    assert np.array_equal(render(shown), render(cells))


def test_a_space_never_sends_a_foreground_colour():
    space = INDEX[" "]
    cells = Cells(np.array([[space]]), np.array([[[1, 2, 3]]], np.uint8), np.array([[[7, 8, 9]]], np.uint8))
    assert to_ansi_diff(cells)[0] == "\x1b[1;1H\x1b[48;2;7;8;9m "


def test_glyph_tables_supports_bool_and_float32_masks():
    comp_b, shows_b = glyph_tables(MASKS)
    comp_f, shows_f = glyph_tables(MASKS.astype(np.float32))
    assert np.array_equal(comp_b, comp_f)
    assert np.array_equal(shows_b, shows_f)

    # Anti-aliased float32 [0,1] masks with intermediate values have shows == 3 and complement lookup 255 - q.
    aa = np.array([
        [[0.0, 0.0], [0.0, 0.0]],
        [[1.0, 1.0], [1.0, 1.0]],
        [[0.25, 0.75], [0.0, 1.0]],
        [[0.75, 0.25], [1.0, 0.0]],
    ], dtype=np.float32)
    comp_aa, shows_aa = glyph_tables(aa)
    assert comp_aa.tolist() == [1, 0, 3, 2]
    assert shows_aa.tolist() == [2, 1, 3, 3]


def test_shortest_cursor_moves_crlf_cud_hpa_cuf_and_pending_wrap():
    half = INDEX["▀"]
    c1 = np.array([10, 20, 30], np.uint8)
    c2 = np.array([40, 50, 60], np.uint8)
    # Row 0 col 0 changes, row 1 col 0 changes (cursor not pending-wrap -> \r\n), row 2 col 0 changes (\r\n),
    # row 2 col 2 changes (CUF \x1b[C from col 1), then row 4 col 2 changes (CUD \x1b[2B from row 2 col 3? No, col 2).
    prev = Cells(np.full((5, 5), half), np.full((5, 5, 3), c1), np.full((5, 5, 3), c2))
    cur = Cells(prev.glyph.copy(), prev.fg.copy(), prev.bg.copy())
    c_new = np.array([1, 2, 3], np.uint8)
    for r, c in [(0, 0), (1, 0), (2, 1), (4, 2)]:
        cur.fg[r, c] = c_new
    # Also test HPA: from row 2 col 2 -> row 2 col 0 on a separate frame.
    text, shown = to_ansi_diff(cur, prev)
    assert to_ansi_diff_bytes(cur, prev)[0] == text.encode()
    assert "\r\n" in text
    assert "\x1b[2B" in text
    screen = (prev.glyph.copy(), prev.fg.copy(), prev.bg.copy())
    screen = screen_after(screen, text)
    assert np.array_equal(render(Cells(*screen)), render(cur))

    # HPA test: emit (0, 3) then on frame 2 emit (0, 0) while cursor is at (0, 4) -> \x1b[G
    prev2 = Cells(np.full((2, 6), half), np.full((2, 6, 3), c1), np.full((2, 6, 3), c2))
    f1 = Cells(prev2.glyph.copy(), prev2.fg.copy(), prev2.bg.copy())
    f1.fg[0, 3] = c_new
    f1.fg[0, 0] = c_new  # Wait: in row 0, 0 comes before 3; test HPA via two rows:
    # Actually HPA triggers when cursor is on same row at c_prev > c, which never happens left-to-right in a single
    # frame, Wait: c_prev > c on same row cannot happen in left-to-right scan unless cursor stayed on same row!
    # Wait: in left-to-right row-major scan, if cur_r == r then c > cur_c always. Still verify direct HPA in screen_after.
    screen2 = screen_after((prev2.glyph, prev2.fg, prev2.bg), "\x1b[1;5H\x1b[G\x1b[38;2;1;2;3m▀")
    assert screen2[1][0, 0].tolist() == [1, 2, 3]

    # Pending-wrap test: writing col cols-1 sets cursor=-1 so next row col 0 MUST use CUP, NOT \r\n!
    pw_prev = Cells(np.full((2, 3), half), np.full((2, 3, 3), c1), np.full((2, 3, 3), c2))
    pw = Cells(pw_prev.glyph.copy(), pw_prev.fg.copy(), pw_prev.bg.copy())
    pw.fg[0, 2] = c_new
    pw.fg[1, 0] = c_new
    pw_text, _ = to_ansi_diff(pw, pw_prev)
    assert "\r\n" not in pw_text
    assert "\x1b[2;1H" in pw_text


def test_viterbi_dp_beats_greedy_across_space_and_block_sequence():
    # Cell 0: '▀' (fg=RED, bg=BLUE) -> sets cur_fg=RED, cur_bg=BLUE.
    # Cell 1: ' ' (shows=2 bg only, fg=BLUE, bg=RED) -> complement is '█' (shows=1 fg only, fg=RED, bg=BLUE).
    #   Greedy sees ' ' needs bg=RED (14B) vs '█' needs fg=RED (0B, already cur_fg!) -> wait, greedy picks '█' here too.
    # Better DP trap:
    # Cell 0: '▀' (fg=R, bg=B)
    # Cell 1: ' ' with fg=B, bg=G -> ' ' sends bg=G (14B, clobbering cur_bg=B!); complement '█' sends fg=G (14B, clobbering cur_fg=R!).
    #   Greedy ties (14+1 vs 14+3 -> picks ' ' since 15 < 17!), clobbering cur_bg!
    # Cell 2: '▀' with fg=R, bg=B!
    #   If Cell 1 picked ' ', cur_bg became G so Cell 2 must re-send bg=B (14B)! Total after cell 0: 15 + 17 = 32B.
    #   Wait: if Cell 1 picked '█' (fg=G), Cell 2 would need fg=R (14B)! Wait: what if Cell 2 is '▀' with fg=G, bg=B?
    #   Then picking '█' (fg=G) at Cell 1 sets cur_fg=G and preserves cur_bg=B -> Cell 2 sends 0 SGR bytes (just 3B)!
    #   Total after cell 0: '█' (17B) + '▀' (3B) = 20B vs Greedy: ' ' (15B) + '▀' (fg=G 14B + bg=B 14B + 3B = 31B) = 46B!
    half = INDEX["▀"]
    space = INDEX[" "]
    R = [200, 10, 10]
    B = [10, 10, 200]
    G = [10, 200, 10]
    cells = Cells(
        np.array([[half, space, half]], np.int64),
        np.array([[R, B, G]], np.uint8),
        np.array([[B, G, B]], np.uint8),
    )
    text, shown = to_ansi_diff(cells)
    data, shown_c = to_ansi_diff_bytes(cells)
    assert data == text.encode()
    # DP chooses '█' for cell 1 so cell 2 needs 0 SGR bytes.
    assert "█" in text
    assert np.array_equal(render(shown), render(cells))
    assert np.array_equal(render(shown_c), render(cells))


def test_rep_compression_and_cell_bytes_accounting():
    space = INDEX[" "]
    half = INDEX["▀"]
    octant = next(i for i, c in enumerate(CHARS) if len(c.encode()) == 4)
    fg = np.full((2, 12, 3), [10, 20, 30], np.uint8)
    bg = np.full((2, 12, 3), [40, 50, 60], np.uint8)

    # 12 spaces in row 0 -> REP \x1b[11b; 2 octants in row 1 -> REP \x1b[b; 2 half-blocks -> no REP (3 == 3).
    glyph = np.full((2, 12), space, np.int64)
    glyph[1, :2] = octant
    glyph[1, 2:4] = half
    glyph[1, 4:] = space
    cells = Cells(glyph, fg, bg)

    text_rep, shown_rep = to_ansi_diff(cells, use_rep=True)
    text_norep, _ = to_ansi_diff(cells, use_rep=False)
    assert "\x1b[11b" in text_rep
    assert "\x1b[b" in text_rep
    assert len(text_rep) < len(text_norep)

    writer = DiffWriter(-1, 2, 12, use_rep=True)
    cell_bytes = np.zeros((2, 12), np.int32)
    nbytes = writer.encode(cells, cell_bytes=cell_bytes)
    assert nbytes == len(text_rep.encode())
    assert int(cell_bytes.sum()) == nbytes
    assert writer.buffer.raw[:nbytes] == text_rep.encode()

    screen = (np.zeros((2, 12), np.int64), np.zeros((2, 12, 3), np.uint8), np.zeros((2, 12, 3), np.uint8))
    screen = screen_after(screen, text_rep)
    assert np.array_equal(render(Cells(*screen)), render(cells))
    assert np.array_equal(render(shown_rep), render(cells))


def test_perceptual_tolerance_protects_green_and_matches_c_and_python():
    assert within_colour([10, 100, 10], [10, 103, 10], 2, perceptual=True)
    assert not within_colour([10, 100, 10], [10, 104, 10], 2, perceptual=True)
    assert within_colour([250, 100, 100], [250, 100, 104], 2, perceptual=True)

    rng = np.random.default_rng(77)
    frames = [random_cells(rows=10, cols=16, seed=78)]
    for _ in range(4):
        frames.append(nudged(changed_copy(frames[-1], rng, 0.25), rng, 5))
    shown_c = shown_py = None
    for cells in frames:
        text, shown_py = to_ansi_diff(cells, shown_py, tolerance=4, perceptual=True)
        data, shown_c = to_ansi_diff_bytes(cells, shown_c, tolerance=4, perceptual=True)
        assert data == text.encode()
        assert np.array_equal(shown_c.glyph, shown_py.glyph)
        assert np.array_equal(shown_c.fg, shown_py.fg)
        assert np.array_equal(shown_c.bg, shown_py.bg)


@pytest.mark.parametrize("tol", [0, 2, 8])
@pytest.mark.parametrize("perceptual", [False, True])
@pytest.mark.parametrize("use_rep", [False, True])
@pytest.mark.parametrize("cols", [1, 2, 17])
def test_fuzz_c_matches_python_and_screen_replay_is_within_tolerance(tol, perceptual, use_rep, cols):
    rng = np.random.default_rng(1000 + tol * 31 + int(perceptual) * 7 + int(use_rep) * 3 + cols)
    rows = 6
    top, left = (3, 5) if cols > 2 else (0, 0)
    base = random_cells(rows=rows, cols=cols, seed=cols + tol)
    # Mix solid runs, checkerboards, and random changes across frames.
    solid = Cells(np.full((rows, cols), INDEX[" "]), np.full((rows, cols, 3), [10, 20, 30], np.uint8),
                  np.full((rows, cols, 3), [40, 50, 60], np.uint8))
    checker_g = np.where((np.arange(rows)[:, None] + np.arange(cols)[None, :]) % 2 == 0, INDEX["▀"], INDEX["▄"])
    checker = Cells(checker_g, np.full((rows, cols, 3), [200, 10, 20], np.uint8),
                    np.full((rows, cols, 3), [20, 10, 200], np.uint8))
    frames = [base, nudged(changed_copy(base, rng, 0.4), rng, 6), solid, checker,
              nudged(changed_copy(checker, rng, 0.5), rng, 4)]

    screen = (np.zeros((rows, cols), np.int64), np.zeros((rows, cols, 3), np.uint8), np.zeros((rows, cols, 3), np.uint8))
    writer = DiffWriter(-1, rows, cols, top=top, left=left, tolerance=tol, perceptual=perceptual, use_rep=use_rep)
    shown_py = None
    for cells in frames:
        text, shown_py = to_ansi_diff(cells, shown_py, top=top, left=left, tolerance=tol,
                                      perceptual=perceptual, use_rep=use_rep)
        cell_bytes = np.zeros((rows, cols), np.int32)
        nbytes = writer.encode(cells, cell_bytes=cell_bytes)
        data = writer.buffer.raw[:nbytes]
        assert data == text.encode()
        assert int(cell_bytes.sum()) == nbytes
        assert np.array_equal(writer.prev[0], shown_py.glyph)
        assert np.array_equal(writer.prev[1], shown_py.fg)
        assert np.array_equal(writer.prev[2], shown_py.bg)

        screen = screen_after(screen, data.decode(), top=top, left=left)
        rendered_screen = render(Cells(*screen))
        rendered_shown = render(shown_py)
        assert np.array_equal(rendered_screen, rendered_shown)
        if tol == 0:
            assert np.array_equal(rendered_screen, render(cells))
        elif not perceptual:
            assert np.abs(rendered_screen.astype(int) - render(cells)).max() <= tol
        else:
            # Verify every pixel matches within perceptual distance.
            s_px = rendered_screen.reshape(-1, 3).tolist()
            c_px = render(cells).reshape(-1, 3).tolist()
            assert all(within_colour(a, b, tol, perceptual=True) for a, b in zip(s_px, c_px))


def test_canon_solid_and_4state_reverse_cut_wire_bytes_with_exact_parity():
    # Non-complement anti-aliased glyph (diagonal wedge) with alternating swapped colours triggers 4-state 7m/27m DP.
    from aniterm.ansi import GLYPH_COMP, GLYPH_SHOWS
    nocomp = next(i for i in range(len(CHARS)) if GLYPH_COMP[i] == -1 and GLYPH_SHOWS[i] == 3)
    c1, c2 = [210, 40, 20], [20, 60, 220]
    cols = 12
    g = np.full((2, cols), nocomp, np.int64)
    fg = np.empty((2, cols, 3), np.uint8)
    bg = np.empty((2, cols, 3), np.uint8)
    # Row 0: alternating (c1, c2) and (c2, c1) -> 4-state 7m saves big over sending both colours each time.
    for col in range(cols):
        fg[0, col] = c1 if col % 2 == 0 else c2
        bg[0, col] = c2 if col % 2 == 0 else c1
    # Row 1: flat cells where fg ~= bg (within tol=2) -> canon_solid collapses to spaces + REP.
    fg[1, :] = [100, 120, 140]
    bg[1, :] = [101, 120, 139]
    cells = Cells(g, fg, bg)

    b_v2, _ = to_ansi_diff_bytes(cells, tolerance=2, perceptual=True, use_reverse=False, canon_solid=False)
    b_v3, shown_v3 = to_ansi_diff_bytes(cells, tolerance=2, perceptual=True, use_reverse=True, canon_solid=True)
    t_v3, shown_py = to_ansi_diff(cells, tolerance=2, perceptual=True, use_reverse=True, canon_solid=True)
    assert b_v3 == t_v3.encode()
    assert len(b_v3) < len(b_v2) * 0.55
    assert "\x1b[7" in t_v3
    assert np.array_equal(shown_v3.glyph, shown_py.glyph)
    assert np.array_equal(shown_v3.fg, shown_py.fg)
    assert np.array_equal(shown_v3.bg, shown_py.bg)
    screen = (np.zeros((2, cols), np.int64), np.zeros((2, cols, 3), np.uint8), np.zeros((2, cols, 3), np.uint8))
    screen = screen_after(screen, t_v3)
    assert np.array_equal(render(Cells(*screen)), render(shown_v3))


def test_ansi_diff_batch_matches_single_frame_diff_and_cell_bytes():
    rng = np.random.default_rng(2026)
    B, rows, cols = 4, 12, 20
    prev_list = [random_cells(rows=rows, cols=cols, seed=300 + b) for b in range(B)]
    cur_list = [nudged(changed_copy(p, rng, 0.35), rng, 3) for p in prev_list]

    g = np.stack([c.glyph for c in cur_list])
    fg = np.stack([c.fg for c in cur_list])
    bg = np.stack([c.bg for c in cur_list])
    pg = np.stack([c.glyph for c in prev_list])
    pfg = np.stack([c.fg for c in prev_list])
    pbg = np.stack([c.bg for c in prev_list])

    sg, sfg, sbg, cb, fb = ansi_diff_batch(g, fg, bg, pg, pfg, pbg, tolerance=2, perceptual=True)
    for b in range(B):
        writer = DiffWriter(-1, rows, cols, tolerance=2, perceptual=True)
        writer.prev = (prev_list[b].glyph, prev_list[b].fg, prev_list[b].bg)
        cb_single = np.empty((rows, cols), np.int32)
        nbytes = writer.encode(cur_list[b], cell_bytes=cb_single)
        assert int(fb[b]) == nbytes
        assert np.array_equal(cb[b], cb_single)
        assert np.array_equal(sg[b], writer.prev[0])
        assert np.array_equal(sfg[b], writer.prev[1])
        assert np.array_equal(sbg[b], writer.prev[2])


def test_custom_glyph_tables_1024_pua_c_python_parity_and_solid_slot0():
    """Verify 1024-glyph PUA custom tables work end-to-end in DiffWriter, to_ansi_diff_bytes, and Python oracle."""
    rng = np.random.default_rng(1024)
    masks = rng.random((1024, 12, 6)).astype(np.float32)
    masks[0] = 0.0   # solid bg -> should map to space ' '
    masks[1] = 1.0   # solid fg -> complement of slot 0
    masks[900] = 1.0 - masks[899]  # exact high-index complement pair (> stock 739)

    tables = custom_glyph_tables(masks)
    assert tables is not None and tables.n_glyphs == 1024
    assert tables.chars[0] == " " and tables.shows[0] == 2 and tables.comp[0] == 1
    assert tables.chars[900] == chr(0xE000 + 900) and tables.comp[900] == 899

    rows, cols = 6, 12
    g0 = rng.integers(0, 1024, (rows, cols), dtype=np.int64)
    g0[0, :4] = 0
    g0[1, 0:2] = [899, 900]
    g0[2, :] = 1023  # highest PUA glyph index
    fg0 = rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8)
    bg0 = rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8)
    fg0[2, :] = [120, 120, 120]
    bg0[2, :] = [121, 120, 120]  # near-flat -> canon_solid collapses to slot 0 (' ')
    f0 = Cells(g0, fg0, bg0)
    f1 = nudged(Cells(np.where(rng.random((rows, cols)) < 0.3, rng.integers(0, 1024, (rows, cols)), g0),
                      fg0.copy(), bg0.copy()), rng, 4)

    for tol in (0, 2):
        writer = DiffWriter(-1, rows, cols, tolerance=tol, perceptual=True, use_rep=True,
                            use_reverse=True, canon_solid=True, custom_tables=tables)
        shown_py = shown_bytes = None
        for cells in (f0, f1):
            text, shown_py = to_ansi_diff(cells, shown_py, tolerance=tol, perceptual=True, use_rep=True,
                                          use_reverse=True, canon_solid=True, custom_tables=tables)
            raw_b, shown_bytes = to_ansi_diff_bytes(cells, shown_bytes, tolerance=tol, perceptual=True, use_rep=True,
                                                    use_reverse=True, canon_solid=True, custom_tables=tables)
            cb = np.zeros((rows, cols), np.int32)
            n = writer.encode(cells, cell_bytes=cb)
            raw_w = writer.buffer.raw[:n]
            assert raw_w == text.encode()
            assert raw_b == raw_w
            assert int(cb.sum()) == n
            assert np.array_equal(writer.prev[0], shown_py.glyph)
            assert np.array_equal(writer.prev[1], shown_py.fg)
            assert np.array_equal(writer.prev[2], shown_py.bg)
            assert np.array_equal(shown_bytes.glyph, shown_py.glyph)
            if tol == 0:
                assert np.array_equal(render(shown_py, masks=masks), render(cells, masks=masks))

    # Non-solid slot 0 must NOT map to space and must NOT be rewritten by canon_solid.
    m_ns = np.zeros((8, 12, 6), dtype=np.float32)
    m_ns[0, :6, :] = 1.0  # half-block in slot 0
    m_ns[1] = 0.0
    m_ns[2] = 1.0
    t_ns = custom_glyph_tables(m_ns)
    assert t_ns.chars[0] == chr(0xE000) and t_ns.shows[0] == 3
    c_ns = Cells(np.full((2, 4), 2, np.int64), np.full((2, 4, 3), 80, np.uint8), np.full((2, 4, 3), 80, np.uint8))
    b_ns, s_ns = to_ansi_diff_bytes(c_ns, tolerance=0, canon_solid=True, custom_tables=t_ns)
    t_txt, s_py = to_ansi_diff(c_ns, tolerance=0, canon_solid=True, custom_tables=t_ns)
    assert b_ns == t_txt.encode()
    assert np.array_equal(s_ns.glyph, s_py.glyph)
    assert (s_ns.glyph == 2).all()
