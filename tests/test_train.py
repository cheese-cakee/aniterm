import torch

from aniterm.train import straight_through


def test_straight_through_without_noise_picks_the_argmax_and_passes_gradients():
    logits = torch.randn(2, 3, 76, requires_grad=True)
    weights = straight_through(logits, tau=1.0, noise=0.0)
    assert torch.equal(weights.argmax(-1), logits.argmax(-1))
    assert torch.equal(weights.detach().sum(-1), torch.ones(2, 3))
    (weights * torch.randn(76)).sum().backward()
    assert logits.grad.abs().sum() > 0
