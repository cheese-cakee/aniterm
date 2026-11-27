import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aniterm.ansi import to_ansi_diff_bytes
from aniterm.cells import Cells
from aniterm.glyphs import CHARS, HALF_BLOCK, SPACE
from aniterm.net import GlyphNet
from aniterm.soft_render import glyph_masks
from aniterm.train import (RATE_TOLERANCE, build_optimizer, build_scheduler, cell_mean, discounted_returns,
                           dual_step, encoded_cell_bytes, grpo_loss, group_advantages, own_cell_update_cost,
                           perceptual_map, random_sequences, straight_through, validate)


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


def test_rloo_advantages_do_not_explode_on_90_percent_calm_cells():
    # 90% calm cells with 0 variance, 10% with tiny 1e-3 noise: std floor 0.05 prevents 50x blowup.
    returns = torch.zeros(2, 4, 10, 10)
    returns[:, :, 0, :] = torch.tensor([0.0, 1e-3, -1e-3, 0.5e-3])[None, :, None]
    adv = group_advantages(returns, group=4)
    assert adv.abs().max().item() < 0.05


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


def grpo_args(kl=0.1, rate_reward=0.0, hold=False, perceptual_reward=0.0,
              perceptual_weight=0.0, oklab_weight=10.0, edge_weight=1.0, pop_weight=1.0, entropy=0.0):
    return SimpleNamespace(
        group=2, unroll=3, pop_reward=0.3, pop_weight=pop_weight, gamma=0.5, kl=kl,
        rate_reward=rate_reward, hold=hold, perceptual_reward=perceptual_reward,
        perceptual_weight=perceptual_weight, oklab_weight=oklab_weight, edge_weight=edge_weight,
        entropy=entropy,
    )


def seeded_grpo_loss(args, ref_net=None):
    torch.manual_seed(0)
    net = GlyphNet(width=32, depth=2)
    return net, grpo_loss(net, torch.rand(1, 3, 24, 12, 3), glyph_masks("cpu"), args, ref_net=ref_net)[0]


def test_frozen_init_kl_anchor_starts_at_zero_kl():
    torch.manual_seed(0)
    net_a = GlyphNet(width=32, depth=2)
    ref_net = copy.deepcopy(net_a).eval().requires_grad_(False)
    net_b = copy.deepcopy(net_a)
    seq = torch.rand(1, 3, 24, 12, 3)
    masks = glyph_masks("cpu")

    torch.manual_seed(42)
    loss_no_kl, _ = grpo_loss(net_a, seq, masks, grpo_args(kl=0.0), ref_net=ref_net)
    torch.manual_seed(42)
    loss_high_kl, _ = grpo_loss(net_b, seq, masks, grpo_args(kl=10.0), ref_net=ref_net)
    assert torch.allclose(loss_no_kl, loss_high_kl, atol=1e-6)


def test_prev_shown_detach_isolates_colour_mlp_from_policy_and_kl_noise():
    args_no_colour = grpo_args(kl=1.0, rate_reward=1.0, oklab_weight=0.0, edge_weight=0.0,
                               perceptual_weight=0.0, pop_weight=0.0, entropy=0.01)
    net, loss = seeded_grpo_loss(args_no_colour)
    loss.backward()
    for p in net.colour_mlp.parameters():
        assert p.grad is None or p.grad.abs().sum().item() == 0.0


def test_pathwise_perceptual_loss_gives_nonzero_gradient_to_colour_mlp():
    torch.manual_seed(0)
    net = GlyphNet(width=32, depth=2)
    loss, _ = grpo_loss(
        net, torch.rand(1, 3, 48, 48, 3), glyph_masks("cpu"),
        grpo_args(kl=0.0, oklab_weight=0.0, edge_weight=0.0, pop_weight=0.0, perceptual_weight=1.0),
    )
    loss.backward()
    assert net.colour_mlp[-1].weight.grad.abs().sum() > 0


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


def test_counterfactual_hold_gives_clean_gradient_to_hold_head():
    net, loss = seeded_grpo_loss(grpo_args(hold=True, rate_reward=1.0))
    loss.backward()
    assert torch.isfinite(net.hold_head.bias.grad).all()
    assert net.hold_head.bias.grad.abs().sum() > 0


def test_own_cell_update_cost_ignores_neighbors_and_respects_tolerance():
    g = torch.tensor([[[HALF_BLOCK, SPACE]]])
    fg = torch.tensor([[[[100, 100, 100], [0, 0, 0]]]], dtype=torch.float32)
    bg = torch.tensor([[[[20, 20, 20], [50, 50, 50]]]], dtype=torch.float32)
    cost_same = own_cell_update_cost(g, fg + 1.0, bg - 1.0, g, fg, bg, tolerance=2)
    assert (cost_same == 0).all()
    fg_changed = fg.clone()
    fg_changed[0, 0, 0, 0] = 200.0
    cost_diff = own_cell_update_cost(g, fg_changed, bg, g, fg, bg, tolerance=2)
    assert cost_diff[0, 0, 0] > 0 and cost_diff[0, 0, 1] == 0


def test_the_dual_rate_rises_over_budget_falls_under_and_holds_on_it():
    assert dual_step(0.1, 20.0, 10.0, 0.01) > 0.1 > dual_step(0.1, 5.0, 10.0, 0.01)
    assert dual_step(0.1, 10.0, 10.0, 0.01) == 0.1


def test_grpo_reports_the_bytes_its_rollouts_sent():
    torch.manual_seed(0)
    net = GlyphNet(width=32, depth=2)
    _, sent = grpo_loss(net, torch.rand(1, 3, 24, 12, 3), glyph_masks("cpu"), grpo_args(rate_reward=1.0))
    assert sent > 0


def test_perceptual_map_is_zero_for_identical_images():
    images = torch.rand(1, 48, 48, 3)
    assert perceptual_map(images, images).abs().max().item() < 1e-6


def test_grpo_loss_changes_with_a_perceptual_reward():
    def loss(args):
        torch.manual_seed(0)
        return grpo_loss(GlyphNet(width=32, depth=2), torch.rand(1, 3, 48, 48, 3), glyph_masks("cpu"), args)[0].item()

    assert loss(grpo_args(perceptual_reward=1.0)) != loss(grpo_args())


def test_optimizer_param_groups_put_zero_weight_decay_on_1d_and_0d_params():
    net = GlyphNet(width=32, depth=2)
    opt = build_optimizer(net, lr=3e-4, weight_decay=0.01)
    assert len(opt.param_groups) == 2
    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.01
    assert no_decay_group["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    assert id(net.prior_scale) in no_decay_ids
    assert id(net.blocks[0].gamma) in no_decay_ids

    sched = build_scheduler(opt, steps=100, warmup_frac=0.05)
    assert opt.param_groups[0]["lr"] < 3e-4
    for _ in range(5):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-4, rel=1e-2)


def test_random_sequences_augmentations_preserve_shapes_and_uint8_ranges():
    rng = np.random.default_rng(7)
    seg = rng.integers(0, 256, size=(20, 320, 320, 3), dtype=np.uint8)
    clips = random_sequences([seg], batch=4, length=6, rng=rng, crop_h=288, crop_w=288, augment=True)
    assert clips.shape == (4, 6, 288, 288, 3)
    assert clips.dtype == np.uint8


def test_validate_scores_t0_and_t2_with_all_required_metrics():
    torch.manual_seed(0)
    net = GlyphNet(width=16, depth=2)
    rng = np.random.default_rng(0)
    clips = [rng.integers(0, 256, size=(3, 48, 48, 3), dtype=np.uint8)]
    summary = validate(net, clips, device="cpu")
    for key in ("net", "net_t2", "exact", "hysteresis"):
        assert key in summary
        for metric in ("oklab_de", "ssim", "edge_f1", "pop_pct", "static_drift", "fast_error", "lpips"):
            assert metric in summary[key]
    for metric in ("bytes_per_cell", "keep_mean", "held_pct", "skipped_pct"):
        assert metric in summary["net"] and metric in summary["net_t2"]
