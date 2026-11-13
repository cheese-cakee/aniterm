from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aniterm.ansi import to_ansi_diff_bytes
from aniterm.cells import Cells
from aniterm.glyphs import CHARS, HALF_BLOCK, SPACE
from aniterm.net import GlyphNet
from aniterm.soft_render import glyph_masks
from aniterm.train import (RATE_TOLERANCE, cell_mean, discounted_returns, dual_step, encoded_cell_bytes, grpo_loss,
                           group_advantages, straight_through)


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
    arrays = (cells.glyph, cells.fg.astype(np.float32), cells.bg.astype(np.float32))
    return tuple(torch.from_numpy(a)[None] for a in arrays)


def training_and_player_bytes(cells, prev, tolerance=RATE_TOLERANCE):
    counts, shown_glyph, shown_fg, shown_bg = encoded_cell_bytes(*as_tensors(cells), *as_tensors(prev),
                                                                  tolerance=tolerance)
    data, shown = to_ansi_diff_bytes(cells, prev, tolerance=tolerance)
    assert np.array_equal(shown_glyph[0].numpy(), shown.glyph)
    return counts[0], (shown_fg[0], shown_bg[0]), data, shown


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


@pytest.mark.parametrize("shift", [0.3, 1.0])
def test_training_bytes_are_exactly_the_players_on_smooth_gradients_where_colours_snap(shift):
    counts, (shown_fg, shown_bg), data, shown = training_and_player_bytes(smooth_cells(shift), smooth_cells(0.0))
    assert counts.sum().item() == len(data)
    assert np.array_equal(shown_fg.numpy(), shown.fg) and np.array_equal(shown_bg.numpy(), shown.bg)


def test_training_bytes_are_exactly_the_players_on_a_random_partial_diff():
    rng = np.random.default_rng(1)
    prev, new = random_cells(rng), random_cells(rng)
    changed = rng.random(prev.glyph.shape) < 0.3
    cells = Cells(np.where(changed, new.glyph, prev.glyph), np.where(changed[..., None], new.fg, prev.fg),
                  np.where(changed[..., None], new.bg, prev.bg))
    counts, _, data, _ = training_and_player_bytes(cells, prev)
    assert counts.sum().item() == len(data)
    assert (counts[~torch.from_numpy(changed)] == 0).all()


def test_an_unchanged_frame_costs_no_bytes():
    cells = smooth_cells(0.0)
    counts, _, data, _ = training_and_player_bytes(cells, cells)
    assert counts.sum().item() == 0 and data == b""


def grpo_args(kl=0.1, rate_reward=0.0, hold=False):
    return SimpleNamespace(group=2, unroll=3, pop_reward=0.3, pop_weight=1.0, gamma=0.5, kl=kl, rate_reward=rate_reward,
                           hold=hold)


def seeded_grpo_loss(args):
    torch.manual_seed(0)
    net = GlyphNet()
    return net, grpo_loss(net, torch.rand(1, 3, 24, 12, 3), glyph_masks("cpu"), args)[0]


def test_grpo_loss_without_a_rate_reward_is_what_it_was_before_the_rate_term():
    # Re-pinned when the hold head was added: its init draws random numbers, which shifts this seed's net and input.
    # With identical weights, input and seed, the hold-off loss was checked equal to the code before the change.
    assert seeded_grpo_loss(grpo_args())[1].item() == pytest.approx(-0.7291457653045654, rel=1e-6)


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


def test_grpo_with_hold_gives_the_hold_head_policy_gradient():
    net, loss = seeded_grpo_loss(grpo_args(hold=True, rate_reward=1.0))
    loss.backward()
    assert net.hold_head.bias.grad.abs().sum() > 0


def test_the_dual_rate_rises_over_budget_falls_under_and_holds_on_it():
    assert dual_step(0.1, 20.0, 10.0, 0.01) > 0.1 > dual_step(0.1, 5.0, 10.0, 0.01)
    assert dual_step(0.1, 10.0, 10.0, 0.01) == 0.1


def test_grpo_reports_the_bytes_its_rollouts_sent():
    torch.manual_seed(0)
    net = GlyphNet()
    _, sent = grpo_loss(net, torch.rand(1, 3, 24, 12, 3), glyph_masks("cpu"), grpo_args(rate_reward=1.0))
    assert sent > 0
