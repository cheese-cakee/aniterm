import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aniterm.baselines import exact_cells
from aniterm.cells import Cells, render, split_cells
from aniterm.glyphs import ALPHA_MASKS, INDEX, MASKS
from aniterm.oklab import oklab_delta_e_np
from aniterm.soft_render import (
    glyph_colours,
    glyph_errors,
    glyph_masks,
    glyph_solve,
    glyph_solve_oklab,
    render_weighted,
    to_blocks,
)
from tests.test_baselines import random_cells


def noise_image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (36, 42, 3), dtype=np.uint8)


def _legacy_binary_colours_and_errors(blocks, masks):
    """Legacy binary sRGB oracle for regression checking against glyph_solve on {0, 1} masks."""
    n_in = masks.sum(1)[:, None]
    n_out = masks.shape[1] - n_in
    sum_in = torch.einsum("gp,brcpk->brcgk", masks, blocks)
    sum_out = blocks.sum(3, keepdim=True) - sum_in
    fg = torch.where(n_in == 0, sum_out / n_out.clamp(min=1), sum_in / n_in.clamp(min=1))
    bg = torch.where(n_out == 0, sum_in / n_in.clamp(min=1), sum_out / n_out.clamp(min=1))
    energy = (blocks**2).sum((3, 4))[..., None]
    explained = masks.sum(1) * (fg**2).sum(-1) + (masks.shape[1] - masks.sum(1)) * (bg**2).sum(-1)
    errors = (energy - explained).clamp(min=0) / masks.shape[1]
    return fg, bg, errors


def test_divisibility_guards_in_to_blocks_and_split_cells():
    with pytest.raises(ValueError):
        to_blocks(torch.zeros(1, 13, 12, 3))
    with pytest.raises(ValueError):
        to_blocks(torch.zeros(1, 12, 7, 3))
    with pytest.raises(ValueError):
        split_cells(np.zeros((13, 12, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        split_cells(np.zeros((12, 7, 3), dtype=np.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_one_hot_weights_match_the_exact_solver_up_to_colour_rounding():
    image = noise_image()
    cells = exact_cells(image, oklab=False, alpha=False)
    weights = F.one_hot(torch.from_numpy(cells.glyph), len(MASKS)).float()[None]
    out = render_weighted(torch.from_numpy(image).float()[None], weights, alpha=False)[0]
    assert (out - torch.from_numpy(render(cells, alpha=False)).float()).abs().max() < 0.51


def test_cells_render_alpha_matches_binary_on_base_glyphs_and_blends_fractional():
    rng = np.random.default_rng(1)
    cells = Cells(
        rng.integers(0, 76, (3, 4)),
        rng.integers(0, 256, (3, 4, 3), dtype=np.uint8),
        rng.integers(0, 256, (3, 4, 3), dtype=np.uint8),
    )
    assert np.array_equal(render(cells, alpha=True), render(cells, alpha=False))

    wedge_cells = Cells(
        np.array([[INDEX["\U0001FB3C"]]]),
        np.array([[[255, 255, 255]]], dtype=np.uint8),
        np.array([[[0, 0, 0]]], dtype=np.uint8),
    )
    alpha_img = render(wedge_cells, alpha=True)
    bin_img = render(wedge_cells, alpha=False)
    assert not np.array_equal(alpha_img, bin_img)
    assert ((alpha_img > 0) & (alpha_img < 255)).any()


def test_straight_through_weights_pass_gradients_to_every_cell():
    image = torch.from_numpy(noise_image()).float()[None] / 255
    logits = torch.zeros(1, 3, 7, len(MASKS), requires_grad=True)
    weights = F.gumbel_softmax(logits, tau=1.0, hard=True)
    ((render_weighted(image, weights) - image) ** 2).mean().backward()
    assert (logits.grad.abs().sum(-1) > 0).all()


def test_glyph_errors_are_zero_for_the_glyphs_an_image_was_drawn_with():
    cells = random_cells()
    blocks = to_blocks(torch.from_numpy(render(cells, alpha=False)).float()[None] / 255)
    errors = glyph_errors(blocks, glyph_masks("cpu", alpha=False))[0]
    drawn = torch.from_numpy(cells.glyph)[..., None]
    assert errors.gather(-1, drawn).max() < 1e-6


def test_binary_glyph_solve_matches_legacy_oracle():
    torch.manual_seed(42)
    blocks = torch.rand(2, 3, 4, 72, 3)
    masks = glyph_masks("cpu", alpha=False)
    fg, bg, err = glyph_solve(blocks, masks)
    ref_fg, ref_bg, ref_err = _legacy_binary_colours_and_errors(blocks, masks)
    assert (fg - ref_fg).abs().max() < 5e-6
    assert (bg - ref_bg).abs().max() < 5e-6
    assert (err - ref_err).abs().max() < 1e-6
    fg2, bg2 = glyph_colours(blocks, masks)
    assert torch.equal(fg, fg2) and torch.equal(bg, bg2)


def test_fractional_alpha_least_squares_reproduces_blended_glyphs_exactly():
    masks = glyph_masks("cpu", alpha=True)
    # Test non-binary fractional glyphs: wedge, 1/8th interior line, hourglass, diagonal, shade.
    test_indices = [INDEX[c] for c in ("\U0001FB3C", "\U0001FB71", "\U0001FB9A", "\u2571", "\u2591")]
    fg_true = torch.tensor([0.85, 0.25, 0.60])
    bg_true = torch.tensor([0.15, 0.70, 0.30])
    blocks = torch.stack(
        [masks[g][:, None] * fg_true + (1.0 - masks[g][:, None]) * bg_true for g in test_indices]
    )[None, None]  # (1, 1, len, 72, 3)
    fg, bg, err = glyph_solve(blocks, masks)
    for cell_i, g in enumerate(test_indices):
        assert err[0, 0, cell_i, g].item() < 5e-8
        assert (fg[0, 0, cell_i, g] - fg_true).abs().max().item() < 1e-5
        assert (bg[0, 0, cell_i, g] - bg_true).abs().max().item() < 1e-5


def test_zero_catastrophic_cancellation_at_high_brightness():
    masks = glyph_masks("cpu", alpha=True)
    g = INDEX["\U0001FB3C"]
    fg_hi = torch.full((3,), 240.0 / 255.0)
    bg_hi = torch.full((3,), 242.0 / 255.0)
    block = (masks[g][:, None] * fg_hi + (1.0 - masks[g][:, None]) * bg_hi)[None, None, None]
    fg, bg, err = glyph_solve(block, masks)
    assert err[0, 0, 0, g].item() < 1e-9
    assert (fg[0, 0, 0, g] - fg_hi).abs().max().item() < 1e-5
    assert (bg[0, 0, 0, g] - bg_hi).abs().max().item() < 1e-5


def test_degenerate_constant_mask_returns_cell_mean():
    blocks = torch.rand(1, 2, 2, 72, 3)
    const_masks = torch.tensor([[0.0] * 72, [0.25] * 72, [1.0] * 72], dtype=torch.float32)
    fg, bg, err = glyph_solve(blocks, const_masks)
    mean = blocks.mean(3, keepdim=True)
    assert torch.isfinite(fg).all() and torch.isfinite(bg).all() and torch.isfinite(err).all()
    assert (fg - mean).abs().max().item() < 1e-6
    assert (bg - mean).abs().max().item() < 1e-6


def test_oklab_solver_beats_srgb_solver_on_rim_light_over_dark_hair():
    # 1px white rim light on row 0 over dark hair [15, 10, 10]
    cell = torch.full((1, 12, 6, 3), 15.0 / 255.0)
    cell[0, :, :, 1] = 10.0 / 255.0
    cell[0, :, :, 2] = 10.0 / 255.0
    cell[0, 0, :, :] = 1.0
    blocks = to_blocks(cell)
    masks = glyph_masks("cpu", alpha=True)

    fg_s, bg_s, err_s = glyph_solve(blocks, masks)
    best_s = err_s.argmin(-1).item()
    rec_s = (
        masks[best_s][:, None] * fg_s[0, 0, 0, best_s].clamp(0, 1)
        + (1 - masks[best_s][:, None]) * bg_s[0, 0, 0, best_s].clamp(0, 1)
    ).reshape(12, 6, 3)

    fg_o, bg_o, err_o, fg_lab, bg_lab = glyph_solve_oklab(blocks, masks)
    assert fg_lab.shape == fg_s.shape and bg_lab.shape == bg_s.shape
    best_o = err_o.argmin(-1).item()
    rec_o = (
        masks[best_o][:, None] * fg_o[0, 0, 0, best_o]
        + (1 - masks[best_o][:, None]) * bg_o[0, 0, 0, best_o]
    ).reshape(12, 6, 3)

    de_s = oklab_delta_e_np(cell[0].numpy(), rec_s.numpy()).mean()
    de_o = oklab_delta_e_np(cell[0].numpy(), rec_o.numpy()).mean()
    assert de_o < de_s
