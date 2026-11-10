import numpy as np
import pytest
import torch

from aniterm.baselines import chafa_cells, exact_cells, halfblock_cells
from aniterm.cells import Cells, render
from aniterm.glyphs import MASKS


def random_cells(rows=5, cols=7, seed=0):
    rng = np.random.default_rng(seed)
    return Cells(
        rng.integers(0, len(MASKS), (rows, cols)),
        rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8),
        rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_exact_solver_reproduces_an_image_drawn_from_glyphs():
    image = render(random_cells())
    assert np.array_equal(render(exact_cells(image)), image)


def test_halfblock_is_exact_for_two_colour_halves():
    image = np.zeros((12, 6, 3), np.uint8)
    image[:6] = (10, 20, 30)
    image[6:] = (200, 100, 0)
    assert np.array_equal(render(halfblock_cells(image)), image)


def test_chafa_returns_a_full_grid():
    image = render(random_cells(rows=4, cols=8))
    cells = chafa_cells(image)
    assert cells.glyph.shape == (4, 8)
