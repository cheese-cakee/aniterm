import numpy as np
import pytest
import torch

from aniterm.cells import render
from aniterm.net import GlyphNet, NetRenderer, reference_logits
from tests.test_baselines import random_cells


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_untrained_net_reproduces_images_drawn_from_glyphs_frame_after_frame():
    renderer = NetRenderer(GlyphNet().cuda().eval())
    for seed in (0, 1):
        image = render(random_cells(seed=seed))
        assert np.array_equal(render(renderer(image)), image)


def test_untrained_net_policy_equals_the_reference_policy():
    images = torch.rand(1, 24, 12, 3)
    base, _, _, _, _ = GlyphNet()(images, images, images)
    assert torch.allclose(base, reference_logits(images))
