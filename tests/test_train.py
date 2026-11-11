from types import SimpleNamespace

import torch

from aniterm.net import GlyphNet
from aniterm.soft_render import glyph_masks
from aniterm.train import cell_mean, discounted_returns, grpo_loss, group_advantages, straight_through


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


def grpo_keep_grad(kl):
    torch.manual_seed(0)
    net = GlyphNet()
    seq = torch.rand(1, 3, 24, 12, 3)
    args = SimpleNamespace(group=2, unroll=3, pop_reward=0.3, pop_weight=1.0, gamma=0.5, kl=kl)
    grpo_loss(net, seq, glyph_masks("cpu"), args).backward()
    return net.keep_head.bias.grad.clone()


def test_grpo_gives_the_keep_head_policy_gradient_that_the_kl_term_leaves_alone():
    without_kl, with_kl = grpo_keep_grad(0.0), grpo_keep_grad(0.5)
    assert without_kl.abs().sum() > 0
    assert torch.allclose(without_kl, with_kl)
