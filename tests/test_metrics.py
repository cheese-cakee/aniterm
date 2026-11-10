import numpy as np

from aniterm.metrics import edge_counts, edge_f1, flicker_sums


def square(offset=0):
    image = np.zeros((48, 48, 3), np.uint8)
    image[12 + offset:36 + offset, 12:36] = 255
    return image


def test_edge_f1_is_one_for_identical_frames():
    assert edge_f1(edge_counts(square(), square())) == 1.0


def test_edge_f1_drops_when_edges_move_beyond_tolerance():
    assert edge_f1(edge_counts(square(), square(offset=6))) < 0.8


def test_flicker_counts_rendered_change_only_on_static_source_cells():
    src = square()
    out_prev = np.zeros_like(src)
    out = out_prev.copy()
    out[:12, :6] = 60
    total, static = flicker_sums(src, src, out_prev, out)
    assert static == 32  # every 12x6 cell of a 48x48 frame
    assert total == 60
