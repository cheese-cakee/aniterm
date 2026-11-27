import os
import select
import shutil
import threading
import tty

import numpy as np
import pytest
import torch

from aniterm import harness
from aniterm.baselines import (
    EmaExactRenderer,
    HysteresisRenderer,
    ViterbiExactRenderer,
    chafa_cells,
    chafa_wedge_cells,
    exact_cells,
    exact_cells_srgb,
    halfblock_cells,
    notcurses_cells,
    read_answering_queries,
    screen_cells,
    timg_cells,
)
from aniterm.cells import Cells, render
from aniterm.glyphs import ALPHA_MASKS, INDEX, MASKS
from aniterm.metrics import oklab_delta_e, temporal_regime_sums
from aniterm.soft_render import glyph_masks, glyph_solve_oklab, to_blocks

RIVALS = [
    pytest.param(method, marks=pytest.mark.skipif(not shutil.which(tool), reason=f"needs {tool}"), id=method.__name__)
    for method, tool in [(chafa_cells, "chafa"), (chafa_wedge_cells, "chafa"), (timg_cells, "timg"),
                         (notcurses_cells, "ncplayer")]
]

BINARY_GLYPHS = np.where(((ALPHA_MASKS == 0) | (ALPHA_MASKS == 1)).all(axis=(1, 2)))[0]

EXPECTED_SCORE_KEYS = {
    "edge_f1",
    "lpips",
    "oklab_de",
    "ssim",
    "psnr",
    "pop_pct",
    "amplification",
    "static_drift",
    "static_flicker_pct",
    "fast_error",
    "excess_change_pct",
    "rel_amp_p99",
    "tof",
    "bytes_per_cell",
}


def random_cells(rows=5, cols=7, seed=0, binary_only=False):
    rng = np.random.default_rng(seed)
    glyphs = rng.choice(BINARY_GLYPHS, (rows, cols)) if binary_only else rng.integers(0, len(MASKS), (rows, cols))
    return Cells(
        glyphs,
        rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8),
        rng.integers(0, 256, (rows, cols, 3), dtype=np.uint8),
    )


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_exact_srgb_oracle_reproduces_binary_glyph_image():
    image = render(random_cells(), alpha=False)
    assert np.array_equal(render(exact_cells_srgb(image, device=_device()), alpha=False), image)


def test_exact_solver_reproduces_images_and_oklab_preserves_rim_light():
    dev = _device()
    # Oklab solver reproduces binary-glyph renders pixel-exactly.
    bin_image = render(random_cells(binary_only=True))
    assert np.array_equal(render(exact_cells(bin_image, device=dev, oklab=True)), bin_image)

    # sRGB alpha solver reproduces full 414-glyph alpha-blended renders within 1-LSB rounding.
    alpha_image = render(random_cells(binary_only=False), alpha=True)
    reconstructed = render(exact_cells(alpha_image, device=dev, oklab=False, alpha=True), alpha=True)
    assert np.abs(reconstructed.astype(int) - alpha_image.astype(int)).max() <= 1

    # Highlight rim light (1px bright white strand at row 3 over dark hair): Oklab preserves rim-light energy far better.
    rim_image = np.full((12, 6, 3), (15, 10, 10), dtype=np.uint8)
    rim_image[3, :, :] = 255
    out_srgb = render(exact_cells_srgb(rim_image, device=dev), alpha=False)
    out_oklab = render(exact_cells(rim_image, device=dev, oklab=True), alpha=True)
    assert oklab_delta_e(rim_image, out_oklab) < oklab_delta_e(rim_image, out_srgb)
    assert out_oklab[3].mean() > out_srgb[3].mean() + 40.0


def test_halfblock_is_exact_for_two_colour_halves():
    image = np.zeros((12, 6, 3), np.uint8)
    image[:6] = (10, 20, 30)
    image[6:] = (200, 100, 0)
    assert np.array_equal(render(halfblock_cells(image)), image)


@pytest.mark.parametrize("method", RIVALS)
def test_rival_returns_a_full_grid(method):
    image = render(random_cells(rows=5, cols=7))
    assert method(image).glyph.shape == (5, 7)


@pytest.mark.parametrize("method", RIVALS)
def test_rival_keeps_a_flat_colour(method):
    image = np.full((4 * 12, 8 * 6, 3), (10, 120, 200), np.uint8)
    assert np.abs(render(method(image)).astype(int) - image).max() <= 2


@pytest.mark.parametrize("method", RIVALS)
def test_rival_glyphs_are_in_the_vocabulary(method):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (6 * 12, 20 * 6, 3), dtype=np.uint8)
    glyph = method(image).glyph
    assert 0 <= glyph.min() and glyph.max() < len(MASKS)


@pytest.mark.skipif(not shutil.which("chafa"), reason="needs chafa")
def test_chafa_wedge_supports_hourglass_glyphs_without_parse_errors():
    # Build a synthetic image containing an hourglass pattern (top-bottom black vs left-right white).
    cells = Cells(
        np.array([[INDEX["\U0001FB9A"], INDEX["\U0001FB9B"]]], dtype=np.int64),
        np.array([[[255, 255, 255], [255, 255, 255]]], dtype=np.uint8),
        np.array([[[0, 0, 0], [0, 0, 0]]], dtype=np.uint8),
    )
    image = render(cells, alpha=False)
    out = chafa_wedge_cells(image)
    assert out.glyph.shape == (1, 2)
    assert 0 <= out.glyph.min() and out.glyph.max() < len(MASKS)


def test_screen_cells_rejects_a_character_outside_the_vocabulary():
    with pytest.raises(KeyError):
        screen_cells("\u2192".encode(), 1, 1)


def test_read_answering_queries_replies_to_da1_da2_xtversion_and_cpr():
    master, slave = os.openpty()
    tty.setraw(slave)
    replies = bytearray()

    def peer():
        try:
            # Send queries split across writes as ncplayer does, read replies, then close slave.
            os.write(slave, b"\x1b[6n\x1b[>0")
            os.write(slave, b"q\x1b[>c\x1b[c")
            while len(replies) < 40 and select.select([slave], [], [], 2.0)[0]:
                replies.extend(os.read(slave, 4096))
        finally:
            os.close(slave)

    t = threading.Thread(target=peer, daemon=True)
    t.start()
    try:
        out = read_answering_queries(master)
        t.join(timeout=2.0)
    finally:
        os.close(master)

    reply = bytes(replies)
    assert b"\x1b[6n" in out and b"\x1b[>0q" in out and b"\x1b[>c" in out and b"\x1b[c" in out
    assert b"\x1b[1;1R" in reply
    assert b"\x1bP>|foot(1.16.2)\x1b\\" in reply
    assert b"\x1b[>1;1620;0c" in reply
    assert b"\x1b[?62;22c" in reply


def test_hysteresis_with_no_tolerance_follows_each_new_frame_and_resets():
    dev = _device()
    assert HysteresisRenderer(device=dev, oklab=True).tol == 0.008
    assert HysteresisRenderer(device=dev, oklab=False).tol == 1.5

    renderer_srgb = HysteresisRenderer(tol=0, device=dev, oklab=False, alpha=False)
    for seed in (0, 1):
        image = render(random_cells(seed=seed), alpha=False)
        assert np.array_equal(render(renderer_srgb(image), alpha=False), image)

    renderer_oklab = HysteresisRenderer(tol=0, device=dev, oklab=True)
    for seed in (0, 1):
        image = render(random_cells(seed=seed, binary_only=True))
        assert np.array_equal(render(renderer_oklab(image)), image)

    # .reset() clears prev_glyph so high tol does not stick to pre-reset glyphs.
    sticky = HysteresisRenderer(tol=255, device=dev, oklab=True)
    first = sticky(render(random_cells(seed=0, binary_only=True))).glyph
    assert np.array_equal(sticky(render(random_cells(seed=1, binary_only=True))).glyph, first)
    sticky.reset()
    assert sticky.prev_glyph is None
    after_reset = sticky(render(random_cells(seed=1, binary_only=True))).glyph
    assert not np.array_equal(after_reset, first)


def test_ema_exact_reduces_subtle_pops_and_tracks_fast_motion_and_resets():
    dev = _device()
    # Two-region frame: top cell subtly oscillates by +-4 around a glyph boundary; bottom cell jumps by +120.
    base = np.full((24, 6, 3), 100, dtype=np.uint8)
    base[:6, :] = 120
    frames = []
    for t in range(6):
        f = base.copy()
        f[5:7, :] = 100 + (8 if t % 2 else 0)  # subtle change (cell mean ~2.7 < VISIBLE_CHANGE)
        if t >= 3:
            f[12:, :] = 220  # fast jump (120 >= thresh=12.0)
        frames.append(f)

    ema = EmaExactRenderer(alpha_ema=0.5, thresh=12.0, device=dev)
    exact_outs = [render(exact_cells(f, device=dev)) for f in frames]
    ema_outs = [render(ema(f)) for f in frames]

    exact_subtle = sum(temporal_regime_sums(frames[t - 1], frames[t], exact_outs[t - 1], exact_outs[t])["subtle_out_change"]
                       for t in range(1, len(frames)))
    ema_subtle = sum(temporal_regime_sums(frames[t - 1], frames[t], ema_outs[t - 1], ema_outs[t])["subtle_out_change"]
                     for t in range(1, len(frames)))
    assert ema_subtle < exact_subtle

    # On frame 3 where bottom cell jumps by 120 (>= thresh=12.0), EMA resets immediately with zero lag.
    assert np.abs(ema_outs[3][12:].astype(float) - frames[3][12:].astype(float)).mean() < 1.5

    ema.reset()
    assert ema.prev_filtered is None


def test_viterbi_beats_greedy_on_flickering_sequence_and_matches_bruteforce_dp():
    dev = _device()
    # Synthetic 1-cell, 4-frame sequence oscillating between two distinct non-complement glyphs.
    g_a, g_b = INDEX["▀"], INDEX["▌"]
    img_a = render(Cells(np.array([[g_a]]), np.array([[[108, 108, 108]]], np.uint8), np.array([[[100, 100, 100]]], np.uint8)))
    img_b = render(Cells(np.array([[g_b]]), np.array([[[108, 108, 108]]], np.uint8), np.array([[[100, 100, 100]]], np.uint8)))
    frames = [img_a, img_b, img_b, img_a]

    greedy = [exact_cells(f, device=dev) for f in frames]
    greedy_switches = sum(greedy[t].glyph[0, 0] != greedy[t - 1].glyph[0, 0] for t in range(1, len(frames)))
    assert greedy_switches == 2

    # With switch_cost large enough to hold across the 2-frame dip, Viterbi finds 0 switches.
    viterbi = ViterbiExactRenderer(switch_cost=0.05, top_k=None, device=dev)
    vit_cells = viterbi.render_sequence(frames)
    vit_switches = sum(vit_cells[t].glyph[0, 0] != vit_cells[t - 1].glyph[0, 0] for t in range(1, len(frames)))
    assert vit_switches < greedy_switches

    # Exact DP optimality check against brute force over top-K candidates on a 4-frame sequence.
    switch_cost = 0.015
    viterbi_exact = ViterbiExactRenderer(switch_cost=switch_cost, top_k=4, device=dev)
    vit_seq = viterbi_exact.render_sequence(frames)
    masks = glyph_masks(dev, alpha=True)
    rmses = []
    for f in frames:
        b = to_blocks(torch.from_numpy(f).to(dev, torch.float32)[None] / 255.0)
        _, _, err, _, _ = glyph_solve_oklab(b, masks)
        rmses.append(err[0, 0, 0].sqrt().cpu().numpy())

    vit_cost = sum(rmses[t][vit_seq[t].glyph[0, 0]] for t in range(4)) + switch_cost * sum(
        vit_seq[t].glyph[0, 0] != vit_seq[t - 1].glyph[0, 0] for t in range(1, 4)
    )
    greedy_cost = sum(rmses[t][greedy[t].glyph[0, 0]] for t in range(4)) + switch_cost * greedy_switches
    assert vit_cost <= greedy_cost + 1e-6

    # Brute-force optimum over the union of per-frame top-4 glyphs.
    cands = sorted({int(g) for r in rmses for g in np.argsort(r)[:4]})
    best_bf = min(
        sum(rmses[t][gs[t]] for t in range(4)) + switch_cost * sum(gs[t] != gs[t - 1] for t in range(1, 4))
        for g0 in cands for g1 in cands for g2 in cands for g3 in cands
        for gs in [(g0, g1, g2, g3)]
    )
    assert vit_cost == pytest.approx(best_bf, abs=1e-6)


def test_harness_methods_and_method_score_produce_all_full_regime_metrics():
    assert harness.HYSTERESIS_TOL == 0.008
    for name in ("halfblock", "chafa", "chafa_wedge", "timg", "notcurses", "exact_srgb", "exact", "hysteresis", "ema_exact"):
        assert name in harness.METHODS

    score = harness.MethodScore()
    ignore = np.zeros((24, 24), dtype=bool)
    f0 = render(random_cells(rows=2, cols=4, seed=10))
    f1 = render(random_cells(rows=2, cols=4, seed=11))
    c0 = halfblock_cells(f0)
    c1 = halfblock_cells(f1)
    o0, o1 = render(c0), render(c1)

    score.add_frame(f0, o0, c0, ignore, lpips_fn=lambda s, o: 0.12)
    score.add_frame(f1, o1, c1, ignore, lpips_fn=lambda s, o: 0.14)
    score.add_transition(f0, f1, o0, o1, ignore)

    summary = score.summary()
    assert set(summary) == EXPECTED_SCORE_KEYS
    assert summary["lpips"] == pytest.approx(0.13, abs=1e-4)
    assert summary["bytes_per_cell"] > 0.0
    assert 0.0 <= summary["edge_f1"] <= 1.0
    assert summary["oklab_de"] >= 0.0
    assert 0.0 <= summary["ssim"] <= 1.0
    assert summary["tof"] >= 0.0
