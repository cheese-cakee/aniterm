import ctypes

import numpy as np
import pytest
import torch

from aniterm.fast import features, glyph_bits
from aniterm.features_tc import features_tc, library, oklab_masks, oklab_solve, oklab_tc_masks, tc_masks
from aniterm.glyphs import ALPHA_MASKS, MASKS
from aniterm.soft_render import glyph_errors, glyph_masks, glyph_solve_oklab, to_blocks

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
PIXEL_CHANNELS = 3 * MASKS[0].size * 3


def random_frames(seed, n=2, rows=23, cols=29):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randint(0, 256, (n, rows * 12, cols * 6, 3), dtype=torch.uint8, device="cuda", generator=g)
            for _ in range(3)]


def structured_frame(seed, rows=23, cols=29):
    """Cells that are flat, exactly two colours on a glyph's mask, or flat with +-1 noise."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    kind = torch.randint(0, 3, (rows, cols, 1, 1), device="cuda", generator=g)
    c1, c2 = (torch.randint(0, 256, (rows, cols, 1, 3), device="cuda", generator=g) for _ in range(2))
    masks = torch.from_numpy(MASKS.reshape(len(MASKS), -1)).cuda()
    glyph = masks[torch.randint(0, len(MASKS), (rows, cols), device="cuda", generator=g)][..., None]
    noise = torch.randint(-1, 2, (rows, cols, 72, 3), device="cuda", generator=g)
    flat, exact, near = c1.expand(-1, -1, 72, -1), torch.where(glyph, c1, c2), (c1 + noise).clamp(0, 255)
    cells = torch.where(kind == 0, flat, torch.where(kind == 1, exact, near))
    image = cells.reshape(rows, cols, 12, 6, 3).permute(0, 2, 1, 3, 4).reshape(1, rows * 12, cols * 6, 3)
    return image.to(torch.uint8).contiguous(), kind[..., 0, 0]


def both(cur, prev, shown, half_features=False):
    expected = features(cur, prev, shown, glyph_bits("cuda"))
    return expected, features_tc(cur, prev, shown, *tc_masks("cuda"), half_features=half_features)


@needs_cuda
def test_relative_errors_match_the_scalar_kernel_on_random_frames():
    (_, expected), (_, relative) = both(*random_frames(0))
    assert (relative - expected).abs().max().item() <= 1e-4


@needs_cuda
def test_relative_errors_match_on_flat_exact_and_near_flat_cells_and_flat_cells_are_zero():
    image, kind = structured_frame(1)
    (_, expected), (_, relative) = both(image, image, image)
    assert (relative - expected).abs().max().item() <= 1e-4
    assert torch.all(relative[0][kind == 0] == 0)


@needs_cuda
def test_best_glyph_matches_the_scalar_kernel_in_every_cell():
    image, _ = structured_frame(2)
    for cur in random_frames(3) + [image]:
        (_, expected), (_, relative) = both(cur, cur, cur)
        assert torch.equal(relative.argmin(-1), expected.argmin(-1))


@needs_cuda
def test_pixel_features_equal_the_scalar_kernel_in_fp32_and_round_to_it_in_fp16():
    frames = random_frames(4)
    (expected, _), (feats, _) = both(*frames)
    assert torch.equal(feats[:, :PIXEL_CHANNELS], expected[:, :PIXEL_CHANNELS])
    assert (feats[:, PIXEL_CHANNELS:] - expected[:, PIXEL_CHANNELS:]).abs().max().item() <= 1e-4 / 5
    (_, _), (half, _) = both(*frames, half_features=True)
    assert half.dtype == torch.float16
    assert torch.equal(half[:, :PIXEL_CHANNELS], expected[:, :PIXEL_CHANNELS].half())
    assert torch.allclose(half[:, PIXEL_CHANNELS:].float(), expected[:, PIXEL_CHANNELS:], atol=1e-3, rtol=1e-3)


@needs_cuda
def test_odd_and_even_glyph_counts_2_to_512_work_and_invalid_counts_are_rejected():
    cur, prev, shown = random_frames(5, n=2, rows=3, cols=4)
    rng = np.random.default_rng(0)
    for count in (2, 3, 17, 413, len(MASKS)):
        sub = MASKS[:count]
        for half in (False, True):
            feats, relative = features_tc(cur, prev, shown, *tc_masks("cuda", sub), half_features=half)
            assert feats.shape == (2, PIXEL_CHANNELS + count, 3, 4)
            assert relative.shape == (2, 3, 4, count)
            assert torch.all(relative.amin(-1) == 0)
            ref_err = glyph_errors(to_blocks(cur.float() / 255.0), glyph_masks("cuda", alpha=False)[:count])
            ref_rel = (ref_err - ref_err.amin(-1, keepdim=True)) / (ref_err.std(-1, keepdim=True) + 1e-4)
            assert (relative - ref_rel).abs().max().item() <= 2e-4
    for count in (1, 1025, 1026):
        masks = rng.integers(0, 2, (count, 12, 6)).astype(bool)
        with pytest.raises(RuntimeError):
            features_tc(cur, cur, cur, *tc_masks("cuda", masks))


@needs_cuda
def test_rmse_mode_matches_pytorch_rmse_normalization():
    cur, prev, shown = random_frames(6, n=2, rows=12, cols=16)
    feats, relative = features_tc(cur, prev, shown, *tc_masks("cuda"), half_features=False, rmse_mode=True)
    ref_err = glyph_errors(to_blocks(cur.float() / 255.0), glyph_masks("cuda", alpha=False))
    ref_rmse = ref_err.clamp(min=0.0).sqrt()
    ref_rel = (ref_rmse - ref_rmse.amin(-1, keepdim=True)) / (ref_rmse.std(-1, keepdim=True) + 1e-3)
    assert (relative - ref_rel).abs().max().item() <= 1e-4
    assert (feats[:, PIXEL_CHANNELS:] - ref_rel.clamp(max=10).permute(0, 3, 1, 2) / 5).abs().max().item() <= 1e-4


@needs_cuda
def test_oklab_solve_matches_pytorch_glyph_solve_oklab_and_stats():
    cur = random_frames(7, n=2, rows=20, cols=24)[0]
    struct, _ = structured_frame(8, rows=20, cols=24)
    for img in (cur, struct):
        tables = oklab_masks("cuda", ALPHA_MASKS)
        rel, stats, errs = oklab_solve(img, *tables, return_errors=True)
        _, _, ref_errs, _, _ = glyph_solve_oklab(to_blocks(img.float() / 255.0), glyph_masks("cuda", alpha=True))
        ref_rmse = ref_errs.clamp(min=0.0).sqrt()
        sorted_rmse, _ = ref_rmse.sort(dim=-1)
        ref_min = sorted_rmse[..., 0]
        ref_gap = sorted_rmse[..., 1] - sorted_rmse[..., 0]
        ref_std = ref_rmse.std(-1)
        ref_rel = (ref_rmse - ref_min[..., None]) / (ref_std[..., None] + 1e-3)

        assert (errs - ref_errs).abs().max().item() < 1e-4
        assert (stats[..., 1] - ref_std).abs().max().item() < 1e-4
        non_singular = ref_min > 5e-3
        if non_singular.any():
            assert torch.allclose(rel[non_singular], ref_rel[non_singular], atol=1e-3, rtol=1e-3)
            assert (stats[..., 0][non_singular] - ref_min[non_singular]).abs().max().item() < 1e-4
            assert (stats[..., 2][non_singular] - ref_gap[non_singular]).abs().max().item() < 1e-4

        gap_thresh = 1e-5 if img is cur else 5e-4
        non_tied = ref_gap > gap_thresh
        agree = (rel.argmin(-1)[non_tied] == ref_rel.argmin(-1)[non_tied]).float().mean().item()
        assert agree > 0.999


@needs_cuda
def test_oklab_solve_supports_odd_glyphs_and_guards_int_overflow():
    cur = random_frames(9, n=1, rows=2, cols=3)[0]
    tables = oklab_masks("cuda", ALPHA_MASKS[:413])
    tc = oklab_tc_masks("cuda", ALPHA_MASKS[:413])
    rel, stats = oklab_solve(cur, *tables, masks_fp16=tc)
    assert rel.shape == (1, 2, 3, 413) and stats.shape == (1, 2, 3, 3)

    rc = library().aniterm_oklab_solve(
        cur.data_ptr(), tables[0].data_ptr(), tables[1].data_ptr(), tables[2].data_ptr(), tables[3].data_ptr(),
        tables[4].data_ptr(), 413, rel.data_ptr(), stats.data_ptr(), 0, 10000, 1200, 600, ctypes.c_void_p(0),
    )
    assert rc == 1  # cudaErrorInvalidValue

    rc_tc = library().aniterm_oklab_solve_tc(
        cur.data_ptr(), tc.data_ptr(), tables[1].data_ptr(), tables[2].data_ptr(), tables[3].data_ptr(),
        tables[4].data_ptr(), 413, rel.data_ptr(), stats.data_ptr(), 0, 10000, 1200, 600, ctypes.c_void_p(0),
    )
    assert rc_tc == 1  # cudaErrorInvalidValue
