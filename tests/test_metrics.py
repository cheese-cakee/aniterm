import numpy as np
import pytest

from aniterm.metrics import (
    edge_counts,
    edge_f1,
    ignore_mask,
    oklab_delta_e,
    psnr,
    ssim,
    summarize_temporal,
    temporal_regime_sums,
    temporal_sums,
    warped_temporal_error,
)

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


def test_edge_counts_prevent_overlay_bleed_across_ignore_border():
    # Bright overlay sits strictly inside the ignore box [12, 36); rendered has no overlay.
    ignore = ignore_mask([(12, 12, 36, 36)], 48, 48)
    src = square()
    out = np.zeros((48, 48, 3), np.uint8)
    assert edge_counts(src, out, ignore).tolist() == [0, 0, 0, 0]


def one_cell(value, row=0, col=0):
    image = np.zeros((48, 48, 3), np.uint8)
    image[row * 12:(row + 1) * 12, col * 6:(col + 1) * 6] = value
    return image


BLACK = one_cell(0)


def test_temporal_sums_compare_rendered_to_subtle_source_change():
    assert temporal_sums(BLACK, one_cell(4), BLACK, one_cell(12), NO_IGNORE).tolist() == [4, 12, 1, 1]


def test_temporal_sums_skip_unchanged_and_strongly_moving_cells():
    assert temporal_sums(BLACK, one_cell(20), BLACK, one_cell(20), NO_IGNORE).tolist() == [0, 0, 0, 0]


def test_temporal_sums_skip_cells_touching_the_ignore_mask():
    ignore = ignore_mask([(0, 0, 1, 1)], 48, 48)
    assert temporal_sums(BLACK, one_cell(4), BLACK, one_cell(12), ignore).tolist() == [0, 0, 0, 0]


def test_temporal_regime_catches_static_drift_and_fast_motion_ghosting():
    # Cell (0,0) is static in source (0->0) but drifts by 6 in rendered -> static flicker.
    # Cell (0,1) moves fast in source (0->20) but stays frozen in rendered (0->0) -> fast lag error 20.
    prev_src = np.zeros((48, 48, 3), np.uint8)
    src = one_cell(20, row=0, col=1)
    prev_out = np.zeros((48, 48, 3), np.uint8)
    out = one_cell(6, row=0, col=0)
    reg = temporal_regime_sums(prev_src, src, prev_out, out, NO_IGNORE)
    summary = summarize_temporal(reg)
    assert reg["static_flicker"] == 1
    assert reg["fast_cells"] == 1
    assert reg["fast_error"] == pytest.approx(20.0)
    assert summary["static_flicker_pct"] > 0.0
    assert summary["fast_lag_error"] == pytest.approx(20.0)


def test_temporal_regime_resolves_excess_change_threshold_paradox():
    # Case A: faithful fast edge 7.9->8.1 -> legacy pop fires, but excess_change is 0 and rel_amp ~1.03.
    prev = np.zeros((12, 6, 3), np.uint8)
    src_a = np.full((12, 6, 3), 8, np.uint8)
    src_a[:1, :1] = 7  # mean change = (8*71 + 7)/72 = 7.986 < 8.0
    out_a = np.full((12, 6, 3), 8, np.uint8)
    out_a[:1, :1] = 9  # mean change = (8*71 + 9)/72 = 8.014 > 8.0
    reg_a = temporal_regime_sums(prev, src_a, prev, out_a)

    # Case B: amplified jump 1.1->7.9 -> legacy pop is 0, but excess_change is 1 and rel_amp ~7.18.
    src_b = np.zeros((12, 6, 3), np.uint8)
    src_b[:8] = 1
    src_b[8, :5] = 2  # mean ~1.125
    out_b = np.full((12, 6, 3), 8, np.uint8)
    out_b[:1, :1] = 7  # mean ~7.986
    reg_b = temporal_regime_sums(prev, src_b, prev, out_b)

    assert reg_a["subtle_pops"] == 1 and reg_a["excess_change"] == 0
    assert reg_b["subtle_pops"] == 0 and reg_b["excess_change"] == 1
    assert reg_b["amp_samples"][0] > 5.0 * reg_a["amp_samples"][0]


def test_oklab_delta_e_is_zero_for_identical_and_weights_green_above_blue():
    base = np.full((24, 24, 3), 128, np.uint8)
    assert oklab_delta_e(base, base) == pytest.approx(0.0, abs=1e-7)
    plus_green = base.copy()
    plus_green[..., 1] += 20
    plus_blue = base.copy()
    plus_blue[..., 2] += 20
    assert oklab_delta_e(base, plus_green) > 1.5 * oklab_delta_e(base, plus_blue)


def test_psnr_and_ssim_on_identical_and_masked_frames():
    img = square()
    assert psnr(img, img) == float("inf")
    assert ssim(img, img) == pytest.approx(1.0, abs=1e-9)

    noisy = img.copy()
    noisy[16:32, 16:32] = 100
    assert 10.0 < psnr(img, noisy) < 40.0
    assert 0.5 < ssim(img, noisy) < 1.0

    # Differences strictly inside ignore must not degrade PSNR or SSIM.
    ignore = ignore_mask([(16, 16, 32, 32)], 48, 48)
    assert psnr(img, noisy, ignore) == float("inf")
    assert ssim(img, noisy, ignore) == pytest.approx(1.0, abs=1e-9)


def test_warped_temporal_error_low_for_clean_shift_and_high_for_shimmer():
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    tex = lambda dx: np.stack([
        (127.5 + 100.0 * np.sin((xx - dx) * 0.25) * np.cos(yy * 0.25)),
        (127.5 + 100.0 * np.cos((xx - dx) * 0.20) * np.sin(yy * 0.20)),
        (127.5 + 80.0 * np.sin((xx - dx + yy) * 0.18)),
    ], axis=-1).clip(0, 255).astype(np.uint8)

    prev_src = tex(0.0)
    src = tex(2.0)
    clean_err = warped_temporal_error(prev_src, src, prev_src, src)

    rng = np.random.default_rng(0)
    shimmer_out = np.clip(src.astype(np.int16) + rng.integers(-35, 36, src.shape), 0, 255).astype(np.uint8)
    shimmer_err = warped_temporal_error(prev_src, src, prev_src, shimmer_out)

    assert clean_err < 2.0
    assert shimmer_err > 15.0
