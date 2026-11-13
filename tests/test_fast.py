import numpy as np
import pytest
import torch

from aniterm.cells import render
from aniterm.fast import N_GLYPHS, FastRenderer, GraphRenderer, features, glyph_bits, pick
from aniterm.glyphs import MASKS
from aniterm.net import GlyphNet, NetRenderer, load_net, relative_errors, to_tensor, with_keep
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
    torch.nn.init.normal_(net.keep_head.weight, std=0.5)
    eager, graph = FastRenderer(net), GraphRenderer(net)
    frames = [render(random_cells(seed=s)) for s in range(4)]
    for frame in frames + frames[:2]:
        if frame is frames[0]:
            eager.reset()
            graph.reset()
        a, b = eager(frame), graph(frame)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)


@needs_cuda
def test_a_large_keep_bonus_holds_last_frames_glyphs_in_every_renderer():
    net = GlyphNet().cuda().eval()
    torch.nn.init.constant_(net.keep_head.bias, 100.0)
    first, second = render(random_cells(seed=0)), render(random_cells(seed=1))
    for make in (NetRenderer, FastRenderer, GraphRenderer):
        renderer = make(net)
        held = renderer(first).glyph
        assert np.array_equal(renderer(second).glyph, held), make.__name__


@needs_cuda
def test_pick_matches_torch_argmax_on_ties_infinities_and_nans():
    cells = 6
    head = torch.randn(1, 1, cells, N_GLYPHS, device="cuda")
    head[0, 0, 0, [5, 133, 261]] = 50.0  # a three-way tie spread over thread strides
    head[0, 0, 1, [300, 44]] = 50.0
    head[0, 0, 2] = float("-inf")
    head[0, 0, 3] = float("nan")
    head[0, 0, 4, 100] = float("nan")
    head[0, 0, 5] = -3.4028e38
    zeros = torch.zeros(1, 1, cells, N_GLYPHS, device="cuda")
    image = torch.zeros(1, 12, 6 * cells, 3, dtype=torch.uint8, device="cuda")
    no_colours = torch.zeros(1, 1, cells, 3, dtype=torch.uint8, device="cuda")
    glyph = pick(image, head.contiguous(), torch.zeros(1, 1, cells, 6, device="cuda"), zeros,
                 torch.zeros(1, 1, cells, device="cuda"), torch.zeros(1, 1, cells, device="cuda"),
                 torch.full((1, 1, cells), -1, device="cuda"), no_colours, no_colours, glyph_bits("cuda"), 0.0, 0.0)[0]
    assert torch.equal(glyph, head.argmax(-1))


@needs_cuda
def test_feature_kernel_gives_exact_zero_relative_error_on_a_flat_cell():
    flat = torch.full((1, 12, 6, 3), 77, dtype=torch.uint8, device="cuda")
    _, relative = features(flat, flat, flat, glyph_bits("cuda"))
    assert torch.equal(relative, torch.zeros_like(relative))


@needs_cuda
def test_graph_renderer_reset_forgets_the_kept_glyphs():
    net = GlyphNet().cuda().eval()
    torch.nn.init.constant_(net.keep_head.bias, 100.0)
    first, second = render(random_cells(seed=2)), render(random_cells(seed=3))
    reused = GraphRenderer(net)
    reused(first)
    reused.reset()
    assert np.array_equal(reused(second).glyph, GraphRenderer(net)(second).glyph)


@needs_cuda
def test_pick_matches_with_keep_argmax_with_prior_relative_errors_and_previous_glyphs():
    rng = torch.Generator(device="cuda").manual_seed(0)
    cells = 64
    head = torch.randn(1, 1, cells, N_GLYPHS, device="cuda", generator=rng)
    relative = torch.rand(1, 1, cells, N_GLYPHS, device="cuda", generator=rng) * 3
    keep = torch.rand(1, 1, cells, device="cuda", generator=rng) * 3
    prev = torch.randint(-1, N_GLYPHS, (1, 1, cells), device="cuda", generator=rng)
    image = torch.zeros(1, 12, 6 * cells, 3, dtype=torch.uint8, device="cuda")
    no_colours = torch.zeros(1, 1, cells, 3, dtype=torch.uint8, device="cuda")
    glyph = pick(image, head, torch.zeros(1, 1, cells, 6, device="cuda"), relative, keep,
                 torch.zeros(1, 1, cells, device="cuda"), prev, no_colours, no_colours, glyph_bits("cuda"), 4.0, 0.0)[0]
    base = head - 4.0 * relative
    expected = torch.where(prev >= 0, with_keep(base, keep, prev.clamp(min=0)).argmax(-1), base.argmax(-1))
    assert torch.equal(glyph, expected)


@needs_cuda
def test_half_precision_renderers_reproduce_images_drawn_from_glyphs_and_agree_with_each_other():
    net = GlyphNet().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.01)
    eager, graph = FastRenderer(net, half=True), GraphRenderer(net, half=True)
    for seed in (0, 1, 2):
        image = render(random_cells(seed=seed))
        a, b = eager(image), graph(image)
        assert np.array_equal(render(a), image)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)


@needs_cuda
def test_a_large_hold_bias_keeps_last_frames_cells_in_every_renderer():
    net = GlyphNet().cuda().eval()
    torch.nn.init.constant_(net.hold_head.bias, 100.0)
    first, second = render(random_cells(seed=4)), render(random_cells(seed=5))
    for make in (NetRenderer, FastRenderer, GraphRenderer):
        renderer = make(net)
        held = renderer(first)
        again = renderer(second)
        assert all(np.array_equal(a, b) for a, b in ((held.glyph, again.glyph), (held.fg, again.fg),
                                                      (held.bg, again.bg))), make.__name__


def test_a_checkpoint_from_before_the_hold_head_loads_as_never_holding(tmp_path):
    state = {k: v for k, v in GlyphNet().state_dict().items() if not k.startswith("hold_head")}
    torch.save(state, tmp_path / "old.pt")
    net = load_net(tmp_path / "old.pt", device="cpu")
    assert net.hold_head.bias.item() < 0
