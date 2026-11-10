import numpy as np
import pytest

from aniterm.ansi import parse_ansi, to_ansi, to_ansi_bytes
from aniterm.cells import Cells
from aniterm.glyphs import INDEX


def test_to_ansi_then_parse_returns_the_same_cells():
    rng = np.random.default_rng(1)
    cells = Cells(rng.integers(0, 76, (3, 4)), rng.integers(0, 256, (3, 4, 3), dtype=np.uint8),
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
    cells = Cells(rng.integers(0, 76, (45, 160)), levels[rng.integers(0, 6, (45, 160, 3))],
                  levels[rng.integers(0, 6, (45, 160, 3))])
    assert to_ansi_bytes(cells) == to_ansi(cells).encode()


def test_c_encoder_rejects_glyph_indices_outside_the_table():
    cells = Cells(np.full((1, 1), 76), np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1, 3), np.uint8))
    with pytest.raises(ValueError):
        to_ansi_bytes(cells)
