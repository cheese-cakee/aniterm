import numpy as np
import pytest
import torch

from aniterm.cells import render
from aniterm.fast import FastRenderer, GraphRenderer, features, glyph_bits
from aniterm.glyphs import MASKS
from aniterm.net import GlyphNet, relative_errors, to_tensor
from aniterm.soft_render import glyph_errors, glyph_masks, to_blocks
from tests.test_baselines import random_cells

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_glyph_bits_unpack_to_the_glyph_masks():
    words = glyph_bits("cpu").numpy().view(np.uint32).astype(np.uint64)
    pixels = np.arange(MASKS[0].size)
    unpacked = (words[:, pixels // 32] >> (pixels % 32).astype(np.uint64)) & 1
    assert np.array_equal(unpacked.astype(bool), MASKS.reshape(len(MASKS), -1))


@needs_cuda
def test_untrained_fast_renderer_reproduces_images_drawn_from_glyphs_frame_after_frame():
    renderer = FastRenderer(GlyphNet().cuda().eval())
    for seed in (0, 1):
        image = render(random_cells(seed=seed))
        assert np.array_equal(render(renderer(image)), image)


@needs_cuda
def test_feature_kernel_matches_the_pytorch_features():
    rng = np.random.default_rng(0)
    cur, prev = (rng.integers(0, 256, (1, 36, 42, 3), dtype=np.uint8) for _ in range(2))
    gpu = [torch.from_numpy(a).cuda() for a in (cur, prev)]
    feats, relative = features(gpu[0], gpu[1], gpu[0], glyph_bits("cuda"))
    images, prev_images = to_tensor(cur, "cuda"), to_tensor(prev, "cuda")
    pixels = [to_blocks(x).flatten(3) * 2 - 1 for x in (images, prev_images, images)]
    expected_relative = relative_errors(glyph_errors(to_blocks(images), glyph_masks("cuda")))
    expected = torch.cat(pixels + [expected_relative.clamp(max=10) / 5], -1).permute(0, 3, 1, 2)
    pixel_channels = 3 * MASKS[0].size * 3
    assert torch.allclose(feats[:, :pixel_channels], expected[:, :pixel_channels], atol=1e-6)
    # Exact integer sums in the kernel against float sums in PyTorch: close, not identical.
    assert torch.allclose(relative, expected_relative, atol=1e-3)
    assert torch.allclose(feats[:, pixel_channels:], expected[:, pixel_channels:], atol=1e-3)


@needs_cuda
def test_graph_renderer_matches_the_eager_renderer_bit_for_bit_and_after_reset():
    net = GlyphNet().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.1)
    eager, graph = FastRenderer(net), GraphRenderer(net)
    frames = [render(random_cells(seed=s)) for s in range(4)]
    for frame in frames + frames[:2]:
        if frame is frames[0]:
            eager.reset()
            graph.reset()
        a, b = eager(frame), graph(frame)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)
