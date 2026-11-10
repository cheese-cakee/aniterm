import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aniterm.baselines import exact_cells
from aniterm.cells import render
from aniterm.glyphs import MASKS
from aniterm.soft_render import glyph_errors, glyph_masks, render_weighted, to_blocks
from tests.test_baselines import random_cells


def noise_image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (36, 42, 3), dtype=np.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_one_hot_weights_match_the_exact_solver_up_to_colour_rounding():
    image = noise_image()
    cells = exact_cells(image)
    weights = F.one_hot(torch.from_numpy(cells.glyph), len(MASKS)).float()[None]
    out = render_weighted(torch.from_numpy(image).float()[None], weights)[0]
    assert (out - torch.from_numpy(render(cells)).float()).abs().max() < 0.51


def test_straight_through_weights_pass_gradients_to_every_cell():
    image = torch.from_numpy(noise_image()).float()[None] / 255
    logits = torch.zeros(1, 3, 7, len(MASKS), requires_grad=True)
    weights = F.gumbel_softmax(logits, tau=1.0, hard=True)
    ((render_weighted(image, weights) - image) ** 2).mean().backward()
    assert (logits.grad.abs().sum(-1) > 0).all()


def test_glyph_errors_are_zero_for_the_glyphs_an_image_was_drawn_with():
    cells = random_cells()
    blocks = to_blocks(torch.from_numpy(render(cells)).float()[None] / 255)
    errors = glyph_errors(blocks, glyph_masks("cpu"))[0]
    drawn = torch.from_numpy(cells.glyph)[..., None]
    assert errors.gather(-1, drawn).max() < 1e-6
