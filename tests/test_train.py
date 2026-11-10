import torch

from aniterm.train import cell_mean, discounted_returns, group_advantages, straight_through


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
