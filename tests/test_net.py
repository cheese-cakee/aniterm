import numpy as np
import pytest
import torch

from aniterm.cells import render
from aniterm.net import GlyphNet, net_cells
from tests.test_baselines import random_cells


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_untrained_net_reproduces_an_image_drawn_from_glyphs():
    image = render(random_cells())
    net = GlyphNet().cuda().eval()
    assert np.array_equal(render(net_cells(net, image)), image)
