from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aniterm.ansi import to_ansi_diff_bytes
from aniterm.cells import Cells
from aniterm.glyphs import CHARS, HALF_BLOCK, SPACE
from aniterm.net import GlyphNet
from aniterm.soft_render import glyph_masks
from aniterm.train import (RATE_TOLERANCE, cell_bytes, cell_mean, discounted_returns, grpo_loss, group_advantages,
                           straight_through)


def test_straight_through_without_noise_picks_the_argmax_and_passes_gradients():
    logits = torch.randn(2, 3, 76, requires_grad=True)
    weights = straight_through(logits, tau=1.0, noise=0.0)
    assert torch.equal(weights.argmax(-1), logits.argmax(-1))
    assert torch.equal(weights.detach().sum(-1), torch.ones(2, 3))
    (weights * torch.randn(76)).sum().backward()
    assert logits.grad.abs().sum() > 0


def test_discounted_returns_credit_each_step_with_later_rewards():
    rewards = torch.tensor([[1.0], [0.0], [2.0]])
    assert torch.allclose(discounted_returns(rewards, gamma=0.5), torch.tensor([[1.5], [1.0], [2.0]]))


def test_group_advantages_are_zero_when_every_rollout_scores_the_same():
    returns = torch.ones(2, 6, 3, 4)
    assert torch.equal(group_advantages(returns, group=3), torch.zeros(2, 6, 3, 4))


def test_group_advantages_rank_rollouts_within_their_own_group():
    returns = torch.tensor([1.0, 3.0, 10.0, 30.0]).view(1, 4, 1, 1)
    advantages = group_advantages(returns, group=2).flatten()
    assert advantages[0] < 0 < advantages[1] and advantages[2] < 0 < advantages[3]


def test_cell_mean_averages_each_12x6_cell():
    pixel_map = torch.zeros(1, 24, 12)
    pixel_map[0, :12, :6] = 4.0
    assert torch.equal(cell_mean(pixel_map), torch.tensor([[[4.0, 0.0], [0.0, 0.0]]]))


def as_tensors(cells):
    return tuple(torch.from_numpy(a)[None] for a in (cells.glyph, cells.fg.astype(np.float32), cells.bg.astype(np.float32)))


def estimated_and_real_bytes(cells, prev, tolerance=RATE_TOLERANCE):
    estimate = cell_bytes(*as_tensors(cells), *as_tensors(prev), tolerance=tolerance)[0].sum().item()
    return estimate, len(to_ansi_diff_bytes(cells, prev, tolerance=tolerance)[0])


def random_cells(rng, shape=(45, 160)):
    return Cells(rng.integers(0, len(CHARS), shape), rng.integers(0, 256, shape + (3,), dtype=np.uint8),
                 rng.integers(0, 256, shape + (3,), dtype=np.uint8))


def smooth_cells(shift):
    """Slowly varying colours and glyph regions, as an animation frame gives; shift moves the picture by cells."""
    y, x = np.mgrid[:45, :160] + shift
    phase = np.arange(3)
    fg = 128 + 100 * np.sin(x[..., None] / 40 + y[..., None] / 25 + phase)
    bg = 128 + 100 * np.cos(x[..., None] / 50 - y[..., None] / 30 + phase)
    glyph = np.where(np.sin(x / 5) * np.cos(y / 4) > 0.3, HALF_BLOCK, SPACE)
    return Cells(glyph, np.rint(fg).astype(np.uint8), np.rint(bg).astype(np.uint8))


def test_cell_bytes_is_exact_when_every_cell_is_sent_and_no_colour_is_snapped():
    rng = np.random.default_rng(0)
    cells = random_cells(rng)
    prev = Cells((cells.glyph + 1) % len(CHARS), cells.fg, cells.bg)
    estimate, real = estimated_and_real_bytes(cells, prev, tolerance=0)
    assert estimate == real


def test_cell_bytes_matches_the_encoder_on_a_random_partial_diff():
    rng = np.random.default_rng(1)
    prev, new = random_cells(rng), random_cells(rng)
    changed = rng.random(prev.glyph.shape) < 0.3
    cells = Cells(np.where(changed, new.glyph, prev.glyph), np.where(changed[..., None], new.fg, prev.fg),
                  np.where(changed[..., None], new.bg, prev.bg))
    estimate, real = estimated_and_real_bytes(cells, prev)
    # Random colours almost never fall within tolerance of the terminal's, so no colour is snapped.
    assert estimate == pytest.approx(real, rel=0.01)


def test_cell_bytes_stays_close_to_the_encoder_on_smooth_frames():
    estimate, real = estimated_and_real_bytes(smooth_cells(0.3), smooth_cells(0.0))
    # A gradient near the tolerance per cell is where snapping misleads the estimate most: 8% here, 1% on real frames.
    assert estimate == pytest.approx(real, rel=0.1)


def test_cell_bytes_is_zero_for_an_unchanged_frame():
    cells = smooth_cells(0.0)
    assert estimated_and_real_bytes(cells, cells) == (0.0, 0)


def grpo_args(kl=0.1, rate_reward=0.0):
    return SimpleNamespace(group=2, unroll=3, pop_reward=0.3, pop_weight=1.0, gamma=0.5, kl=kl, rate_reward=rate_reward)


def seeded_grpo_loss(args):
    torch.manual_seed(0)
    net = GlyphNet()
    return net, grpo_loss(net, torch.rand(1, 3, 24, 12, 3), glyph_masks("cpu"), args)


def test_grpo_loss_without_a_rate_reward_is_what_it_was_before_the_rate_term():
    # Measured on this seed at the commit before the rate term was added.
    assert seeded_grpo_loss(grpo_args())[1].item() == pytest.approx(0.9126982688903809, rel=1e-6)


def test_grpo_loss_changes_with_a_rate_reward():
    assert seeded_grpo_loss(grpo_args(rate_reward=1.0))[1].item() != seeded_grpo_loss(grpo_args())[1].item()


def grpo_keep_grad(kl):
    net, loss = seeded_grpo_loss(grpo_args(kl=kl))
    loss.backward()
    return net.keep_head.bias.grad.clone()


def test_grpo_gives_the_keep_head_policy_gradient_that_the_kl_term_leaves_alone():
    without_kl, with_kl = grpo_keep_grad(0.0), grpo_keep_grad(0.5)
    assert without_kl.abs().sum() > 0
    assert torch.allclose(without_kl, with_kl)
