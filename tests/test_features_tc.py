import numpy as np
import pytest
import torch

from aniterm.fast import features, glyph_bits
from aniterm.features_tc import features_tc, tc_masks
from aniterm.glyphs import MASKS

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
    # Exact ties (a mask and its complement score the same) give bit-equal errors in both kernels, so the lowest
    # index wins in both; only a rounding-made tie could differ.
    image, _ = structured_frame(2)
    for cur in random_frames(3) + [image]:
        (_, expected), (_, relative) = both(cur, cur, cur)
        assert torch.equal(relative.argmin(-1), expected.argmin(-1))


@needs_cuda
def test_pixel_features_equal_the_scalar_kernel_in_fp32_and_round_to_it_in_fp16():
    frames = random_frames(4)
    (expected, expected_rel), (feats, _) = both(*frames)
    assert torch.equal(feats[:, :PIXEL_CHANNELS], expected[:, :PIXEL_CHANNELS])
    assert (feats[:, PIXEL_CHANNELS:] - expected[:, PIXEL_CHANNELS:]).abs().max().item() <= 1e-4 / 5
    (_, _), (half, _) = both(*frames, half_features=True)
    assert half.dtype == torch.float16
    assert torch.equal(half[:, :PIXEL_CHANNELS], expected[:, :PIXEL_CHANNELS].half())
    assert torch.allclose(half[:, PIXEL_CHANNELS:].float(), expected[:, PIXEL_CHANNELS:], atol=1e-3, rtol=1e-3)


@needs_cuda
def test_two_glyphs_work_and_one_odd_or_more_than_512_are_rejected():
    cur = random_frames(5, n=1, rows=2, cols=3)[0]
    rng = np.random.default_rng(0)
    _, relative = features_tc(cur, cur, cur, *tc_masks("cuda", MASKS[:2]))
    assert relative.shape == (1, 2, 3, 2) and torch.all(relative.amin(-1) == 0)
    for count in (1, 3, 514):
        masks = rng.integers(0, 2, (count, 12, 6)).astype(bool)
        with pytest.raises(RuntimeError):
            features_tc(cur, cur, cur, *tc_masks("cuda", masks))
