import numpy as np

from aniterm.metrics import edge_counts, edge_f1, ignore_mask, temporal_sums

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


def one_cell(value):
    image = np.zeros((48, 48, 3), np.uint8)
    image[:12, :6] = value
    return image


BLACK = one_cell(0)


def test_temporal_sums_compare_rendered_to_subtle_source_change():
    assert temporal_sums(BLACK, one_cell(4), BLACK, one_cell(12), NO_IGNORE).tolist() == [4, 12, 1, 1]


def test_temporal_sums_skip_unchanged_and_strongly_moving_cells():
    assert temporal_sums(BLACK, one_cell(20), BLACK, one_cell(20), NO_IGNORE).tolist() == [0, 0, 0, 0]


def test_temporal_sums_skip_cells_touching_the_ignore_mask():
    ignore = ignore_mask([(0, 0, 1, 1)], 48, 48)
    assert temporal_sums(BLACK, one_cell(4), BLACK, one_cell(12), ignore).tolist() == [0, 0, 0, 0]
