import ctypes
import errno
import os
import re

import numpy as np
import pytest

from aniterm.ansi import DiffWriter, c_encoder, parse_ansi, to_ansi, to_ansi_bytes, to_ansi_diff, to_ansi_diff_bytes
from aniterm.cells import Cells, render
from aniterm.glyphs import CHARS, INDEX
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


def changed_copy(cells, rng, fraction):
    """cells with a random fraction of cells given new glyphs and colours."""
    out = Cells(cells.glyph.copy(), cells.fg.copy(), cells.bg.copy())
    mask = rng.random(cells.glyph.shape) < fraction
    out.glyph[mask] = rng.integers(0, len(CHARS), mask.sum())
    out.fg[mask] = rng.integers(0, 256, (mask.sum(), 3))
    return out


def screen_after(screen, text):
    """Apply cursor moves, truecolor SGR and glyphs to a (glyph, fg, bg) screen, as a terminal would."""
    glyph, fg, bg = (a.copy() for a in screen)
    r = c = 0
    cur_fg = cur_bg = None
    # Cursor-forward comes before the single-character catch-all, which would otherwise take its escape byte.
    pattern = (r"\x1b\[(\d+);(\d+)H|\x1b\[(38|48);2;(\d+);(\d+);(\d+)(?:;48;2;(\d+);(\d+);(\d+))?m"
               r"|\x1b\[(\d*)C|(.)")
    for match in re.finditer(pattern, text, re.S):
        if match.group(10) is not None:
            c += int(match.group(10) or 1)
        elif match.group(1):
            r, c = int(match.group(1)) - 1, int(match.group(2)) - 1
        elif match.group(3):
            first = [int(v) for v in match.group(4, 5, 6)]
            if match.group(7):
                cur_fg, cur_bg = first, [int(v) for v in match.group(7, 8, 9)]
            elif match.group(3) == "38":
                cur_fg = first
            else:
                cur_bg = first
        else:
            glyph[r, c] = INDEX[match.group(11)]
            # A colour never set yet is unknown; the encoder only leaves it unset where the glyph doesn't show it.
            if cur_fg is not None:
                fg[r, c] = cur_fg
            if cur_bg is not None:
                bg[r, c] = cur_bg
            c += 1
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
    assert os.read(read_fd, 100) == b"\x1b[?2026habc\x1b[?2026l"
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
