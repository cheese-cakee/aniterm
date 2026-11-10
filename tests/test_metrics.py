import numpy as np

from aniterm.metrics import edge_counts, edge_f1, flicker_sums, ignore_mask

NO_IGNORE = np.zeros((48, 48), bool)


def square(offset=0):
    image = np.zeros((48, 48, 3), np.uint8)
    image[12 + offset:36 + offset, 12:36] = 255
    return image


def test_edge_f1_is_one_for_identical_frames():
    assert edge_f1(edge_counts(square(), square(), NO_IGNORE)) == 1.0


def test_edge_f1_drops_when_edges_move_beyond_tolerance():
    assert edge_f1(edge_counts(square(), square(offset=6), NO_IGNORE)) < 0.8


def test_edge_counts_skip_ignored_pixels():
    assert edge_counts(square(), square(), ignore_mask([(0, 0, 48, 48)], 48, 48)).sum() == 0


def test_flicker_counts_rendered_change_only_on_static_source_cells():
    src = square()
    out_prev = np.zeros_like(src)
    out = out_prev.copy()
    out[:12, :6] = 60
    total, visible, static = flicker_sums(src, src, out_prev, out, NO_IGNORE)
    assert static == 32  # every 12x6 cell of a 48x48 frame
    assert (total, visible) == (60, 1)


def test_flicker_ignores_changes_below_the_visible_threshold():
    src = square()
    out = np.zeros_like(src)
    out[:12, :6] = 3
    total, visible, static = flicker_sums(src, src, np.zeros_like(src), out, NO_IGNORE)
    assert (total, visible) == (3, 0)


def test_flicker_skips_cells_touching_the_ignore_mask():
    src = square()
    out = np.zeros_like(src)
    out[:12, :6] = 60
    total, visible, static = flicker_sums(src, src, np.zeros_like(src), out, ignore_mask([(0, 0, 1, 1)], 48, 48))
    assert (total, visible, static) == (0, 0, 31)
