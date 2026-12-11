import ctypes

import numpy as np
import pytest
import torch

from aniterm.cells import Cells, render
from aniterm.fast import (
    N_GLYPHS,
    FastRenderer,
    GraphRenderer,
    features,
    glyph_bits,
    library,
    oklab_apply_render,
    pack_enc0_weight,
    pack_pix9,
    pick,
    pick_oklab,
    pick_oklab_fused,
    pixel_enc0,
    render_shown_gpu,
)
from aniterm.features_tc import oklab_masks, oklab_solve
from aniterm.glyphs import ALPHA_MASKS, MASKS
from aniterm.net import GlyphNet, GlyphNetV1, NetRenderer, load_net, relative_errors, to_tensor, with_keep
from aniterm.oklab import oklab_to_srgb
from aniterm.soft_render import glyph_errors, glyph_masks, glyph_solve_oklab, to_blocks
from tests.test_baselines import random_cells

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_glyph_bits_unpack_to_the_glyph_masks():
    words = glyph_bits("cpu").numpy().view(np.uint32).astype(np.uint64)
    pixels = np.arange(MASKS[0].size)
    unpacked = (words[:, pixels // 32] >> (pixels % 32).astype(np.uint64)) & 1
    assert np.array_equal(unpacked.astype(bool), MASKS.reshape(len(MASKS), -1))


@needs_cuda
def test_fast_and_graph_renderer_never_mutate_caller_net_inplace():
    for make in (FastRenderer, GraphRenderer):
        net = GlyphNet().cuda().eval()
        orig_strides = {k: (v.dtype, v.stride()) for k, v in net.state_dict().items()}
        orig_ptrs = {k: v.data_ptr() for k, v in net.state_dict().items()}
        for half in (False, True):
            r = make(net, half=half)
            assert r.net is not net
            for k, v in net.state_dict().items():
                assert (v.dtype, v.stride()) == orig_strides[k]
                assert v.data_ptr() == orig_ptrs[k]


@needs_cuda
def test_untrained_fast_renderer_reproduces_images_drawn_from_glyphs_frame_after_frame():
    renderer = FastRenderer(GlyphNetV1().cuda().eval())
    for seed in (0, 1):
        image = render(random_cells(seed=seed), alpha=False)
        assert np.array_equal(render(renderer(image), alpha=False), image)


@needs_cuda
def test_feature_kernel_matches_the_pytorch_features():
    rng = np.random.default_rng(0)
    cur, prev = (rng.integers(0, 256, (1, 36, 42, 3), dtype=np.uint8) for _ in range(2))
    gpu = [torch.from_numpy(a).cuda() for a in (cur, prev)]
    feats, relative = features(gpu[0], gpu[1], gpu[0], glyph_bits("cuda"))
    images, prev_images = to_tensor(cur, "cuda"), to_tensor(prev, "cuda")
    pixels = [to_blocks(x).flatten(3) * 2 - 1 for x in (images, prev_images, images)]
    errs = glyph_errors(to_blocks(images), glyph_masks("cuda", alpha=False))
    expected_relative = (errs - errs.amin(-1, keepdim=True)) / (errs.std(-1, keepdim=True) + 1e-4)
    expected = torch.cat(pixels + [expected_relative.clamp(max=10) / 5], -1).permute(0, 3, 1, 2)
    pixel_channels = 3 * MASKS[0].size * 3
    assert torch.allclose(feats[:, :pixel_channels], expected[:, :pixel_channels], atol=1e-6)
    assert torch.allclose(relative, expected_relative, atol=1e-3)
    assert torch.allclose(feats[:, pixel_channels:], expected[:, pixel_channels:], atol=1e-3)


@needs_cuda
def test_graph_renderer_matches_the_eager_renderer_bit_for_bit_and_after_reset():
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.1)
    torch.nn.init.normal_(net.keep_head.weight, std=0.5)
    eager, graph = FastRenderer(net), GraphRenderer(net)
    frames = [render(random_cells(seed=s), alpha=False) for s in range(5)]
    for i, frame in enumerate(frames + frames[:3]):
        if i == len(frames):
            eager.reset()
            graph.reset()
        a, b = eager(frame), graph(frame)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)


@needs_cuda
def test_a_large_keep_bonus_holds_last_frames_glyphs_in_every_renderer():
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.constant_(net.keep_head.bias, 200.0)
    first, second = render(random_cells(seed=0), alpha=False), render(random_cells(seed=1), alpha=False)
    for make in (NetRenderer, FastRenderer, GraphRenderer):
        renderer = make(net)
        held = renderer(first).glyph
        assert np.array_equal(renderer(second).glyph, held), make.__name__


@needs_cuda
def test_pick_matches_torch_argmax_on_ties_infinities_and_nans():
    cells = 6
    head = torch.randn(1, 1, cells, N_GLYPHS, device="cuda")
    head[0, 0, 0, [5, 133, 261]] = 50.0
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
def test_pick_supports_fp16_colour_keep_and_hold_heads():
    rng = torch.Generator(device="cuda").manual_seed(11)
    rows, cols = 4, 5
    cur = torch.randint(0, 256, (1, rows * 12, cols * 6, 3), dtype=torch.uint8, device="cuda", generator=rng)
    head = torch.randn(1, rows, cols, N_GLYPHS, device="cuda", generator=rng).half()
    colour = torch.randn(1, rows, cols, 6, device="cuda", generator=rng).half()
    relative = torch.rand(1, rows, cols, N_GLYPHS, device="cuda", generator=rng)
    keep = torch.rand(1, rows, cols, device="cuda", generator=rng).half()
    hold = torch.randn(1, rows, cols, device="cuda", generator=rng).half()
    prev_glyph = torch.randint(-1, N_GLYPHS, (1, rows, cols), device="cuda", generator=rng)
    prev_fg = torch.randint(0, 256, (1, rows, cols, 3), dtype=torch.uint8, device="cuda", generator=rng)
    prev_bg = torch.randint(0, 256, (1, rows, cols, 3), dtype=torch.uint8, device="cuda", generator=rng)
    bits = glyph_bits("cuda")

    g1, fg1, bg1, sh1 = pick(cur, head, colour, relative, keep, hold, prev_glyph, prev_fg, prev_bg, bits, 4.0, 32 / 255)
    g2, fg2, bg2, sh2 = pick(cur, head, colour.float(), relative, keep.float(), hold.float(),
                             prev_glyph, prev_fg, prev_bg, bits, 4.0, 32 / 255)
    assert torch.equal(g1, g2) and torch.equal(fg1, fg2) and torch.equal(bg1, bg2) and torch.equal(sh1, sh2)


@needs_cuda
def test_feature_kernel_gives_exact_zero_relative_error_on_a_flat_cell():
    flat = torch.full((1, 12, 6, 3), 77, dtype=torch.uint8, device="cuda")
    _, relative = features(flat, flat, flat, glyph_bits("cuda"))
    assert torch.equal(relative, torch.zeros_like(relative))


@needs_cuda
def test_graph_renderer_reset_forgets_the_kept_glyphs():
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.constant_(net.keep_head.bias, 200.0)
    first, second = render(random_cells(seed=2), alpha=False), render(random_cells(seed=3), alpha=False)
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
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.01)
    eager, graph = FastRenderer(net, half=True), GraphRenderer(net, half=True)
    for seed in (0, 1, 2):
        image = render(random_cells(seed=seed), alpha=False)
        a, b = eager(image), graph(image)
        assert np.array_equal(render(a, alpha=False), image)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)


@needs_cuda
def test_a_large_hold_bias_keeps_last_frames_cells_in_every_renderer():
    for net in (GlyphNetV1().cuda().eval(), GlyphNet(width=16, depth=2).cuda().eval()):
        torch.nn.init.constant_(net.hold_head.bias, 100.0)
        first, second = render(random_cells(seed=4), alpha=False), render(random_cells(seed=5), alpha=False)
        for make in (NetRenderer, FastRenderer, GraphRenderer):
            renderer = make(net)
            held = renderer(first)
            again = renderer(second)
            assert all(np.array_equal(a, b) for a, b in ((held.glyph, again.glyph), (held.fg, again.fg),
                                                          (held.bg, again.bg))), f"{type(net).__name__}:{make.__name__}"


@needs_cuda
def test_sync_shown_updates_gpu_state_without_invalidating_ping_pong_graphs():
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.05)
    torch.nn.init.constant_(net.hold_head.bias, 100.0)
    eager, graph = FastRenderer(net, half=True), GraphRenderer(net, half=True)
    f0 = render(random_cells(seed=10, rows=5, cols=7), alpha=False)
    f1 = render(random_cells(seed=11, rows=5, cols=7), alpha=False)
    eager(f0)
    graph(f0)
    captured_graphs = graph.graphs

    snapped = random_cells(seed=99, rows=5, cols=7)
    eager.sync_shown(snapped)
    graph.sync_shown(snapped)
    assert graph.graphs is captured_graphs

    out_e, out_g = eager(f1), graph(f1)
    assert np.array_equal(out_e.glyph, snapped.glyph)
    assert np.array_equal(out_e.fg, snapped.fg) and np.array_equal(out_e.bg, snapped.bg)
    assert np.array_equal(out_g.glyph, snapped.glyph)
    assert np.array_equal(out_g.fg, snapped.fg) and np.array_equal(out_g.bg, snapped.bg)

    # Also verify non-held path uses redrawn prev_shown identically between FastRenderer and GraphRenderer.
    net2 = GlyphNetV1().cuda().eval()
    torch.nn.init.normal_(net2.glyph_head.weight, std=0.1)
    e2, g2 = FastRenderer(net2, half=True), GraphRenderer(net2, half=True)
    e2(f0)
    g2(f0)
    e2.sync_shown(snapped)
    g2.sync_shown(snapped)
    a, b = e2(f1), g2(f1)
    assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)


@needs_cuda
def test_pick_oklab_and_oklab_apply_render_match_pytorch_and_cells_render():
    img_np = render(random_cells(seed=12, rows=6, cols=8), alpha=True)
    cur = torch.from_numpy(img_np).cuda()[None]
    tables = oklab_masks("cuda", ALPHA_MASKS)
    rel, _ = oklab_solve(cur, *tables)

    rng = torch.Generator(device="cuda").manual_seed(13)
    head = torch.zeros(1, 6, 8, N_GLYPHS, device="cuda")
    keep = torch.zeros(1, 6, 8, device="cuda")
    hold = torch.zeros(1, 6, 8, device="cuda")
    prev_glyph = torch.full((1, 6, 8), -1, dtype=torch.int64, device="cuda")
    no_c = torch.zeros(1, 6, 8, 3, dtype=torch.uint8, device="cuda")

    glyph, fg, bg, shown, fg_lab, bg_lab = pick_oklab(
        cur, head, rel, keep, hold, prev_glyph, no_c, no_c, *tables, 4.0, return_lab=True
    )
    ref_fg, ref_bg, _, ref_fg_lab, ref_bg_lab = glyph_solve_oklab(
        to_blocks(cur.float() / 255.0), glyph_masks("cuda", alpha=True)
    )
    idx = glyph[..., None, None].expand(*glyph.shape, 1, 3)
    exp_fg_lab = ref_fg_lab.gather(3, idx)[..., 0, :]
    exp_bg_lab = ref_bg_lab.gather(3, idx)[..., 0, :]
    assert (fg_lab - exp_fg_lab).abs().max().item() < 1e-5
    assert (bg_lab - exp_bg_lab).abs().max().item() < 1e-5

    exp_fg_u8 = (ref_fg.gather(3, idx)[..., 0, :] * 255.0).round().clamp(0, 255).to(torch.uint8)
    exp_bg_u8 = (ref_bg.gather(3, idx)[..., 0, :] * 255.0).round().clamp(0, 255).to(torch.uint8)
    assert (fg.int() - exp_fg_u8.int()).abs().max().item() <= 1
    assert (bg.int() - exp_bg_u8.int()).abs().max().item() <= 1

    cells_obj = Cells(glyph[0].cpu().numpy(), fg[0].cpu().numpy(), bg[0].cpu().numpy())
    assert np.array_equal(shown[0].cpu().numpy(), render(cells_obj, alpha=True))
    assert torch.equal(render_shown_gpu(glyph, fg, bg, tables[0], alpha=True), shown)

    # Verify oklab_apply_render with bounded Oklab deltas matches PyTorch oklab_to_srgb + cells.render.
    d_lab = (torch.rand(1, 6, 8, 6, device="cuda", generator=rng) - 0.5) * 0.08
    fg2, bg2, shown2 = oklab_apply_render(glyph, fg_lab, bg_lab, d_lab, hold, prev_glyph, no_c, no_c, tables[0])
    ref_fg2 = (oklab_to_srgb(fg_lab + d_lab[..., :3]).clamp(0, 1) * 255.0).round().to(torch.uint8)
    ref_bg2 = (oklab_to_srgb(bg_lab + d_lab[..., 3:]).clamp(0, 1) * 255.0).round().to(torch.uint8)
    assert (fg2.int() - ref_fg2.int()).abs().max().item() <= 1
    assert (bg2.int() - ref_bg2.int()).abs().max().item() <= 1
    cells2 = Cells(glyph[0].cpu().numpy(), fg2[0].cpu().numpy(), bg2[0].cpu().numpy())
    assert np.array_equal(shown2[0].cpu().numpy(), render(cells2, alpha=True))


@needs_cuda
def test_compile_mode_matches_eager_fast_renderer():
    torch.manual_seed(0)
    net = GlyphNetV1().cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.05)
    eager = FastRenderer(net, half=True, compile=False)
    compiled_fast = FastRenderer(net, half=True, compile=True)
    compiled_graph = GraphRenderer(net, half=True, compile=True)
    frames = [render(random_cells(seed=s, rows=6, cols=8), alpha=False) for s in range(4)]
    for f in frames:
        a, b, c = eager(f), compiled_fast(f), compiled_graph(f)
        assert np.array_equal(a.glyph, b.glyph) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg)
        assert np.array_equal(a.glyph, c.glyph) and np.array_equal(a.fg, c.fg) and np.array_equal(a.bg, c.bg)


@needs_cuda
def test_v2_fast_and_graph_renderer_match_net_renderer_and_compile():
    torch.manual_seed(0)
    net = GlyphNet(width=32, depth=2).cuda().eval()
    ref = NetRenderer(net)
    eager = FastRenderer(net, half=False)
    graph = GraphRenderer(net, half=False)
    half_graph = GraphRenderer(net, half=True)
    compiled_graph = GraphRenderer(net, half=True, compile=True)
    frames = [render(random_cells(seed=s, rows=6, cols=8), alpha=True) for s in range(4)]
    for f in frames:
        r_ref, r_eager, r_graph, r_half, r_comp = ref(f), eager(f), graph(f), half_graph(f), compiled_graph(f)
        assert np.array_equal(r_eager.glyph, r_graph.glyph)
        assert np.array_equal(r_eager.fg, r_graph.fg) and np.array_equal(r_eager.bg, r_graph.bg)
        # Exact complement ties (m vs 1-m) have identical Oklab error; random colour_mlp may shift fg/bg slightly on a tie.
        assert np.abs(render(r_eager).astype(float) - render(r_ref).astype(float)).mean() < 0.25
        assert np.abs(render(r_half).astype(int) - render(r_comp).astype(int)).max() <= 2


@needs_cuda
def test_pack_pix9_and_pixel_enc0_match_pytorch():
    rng = torch.Generator(device="cuda").manual_seed(21)
    # Test both small non-128-aligned (1x1 cell = 72 px) and larger multi-warp sizes.
    for rows, cols in ((1, 1), (3, 5), (17, 23)):
        cur, prev, shown = (
            torch.randint(0, 256, (1, rows * 12, cols * 6, 3), dtype=torch.uint8, device="cuda", generator=rng)
            for _ in range(3)
        )
        c_f, p_f, s_f = (t.float() / 255.0 for t in (cur, prev, shown))
        ref_nchw = torch.cat([c_f * 2.0 - 1.0, c_f - p_f, c_f - s_f], dim=-1).permute(0, 3, 1, 2)

        pix_f32 = pack_pix9(cur, prev, shown, half_out=False)
        pix_f16 = pack_pix9(cur, prev, shown, half_out=True)
        assert pix_f32.is_contiguous(memory_format=torch.channels_last)
        assert pix_f16.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(pix_f32, ref_nchw, atol=1e-6)
        assert torch.allclose(pix_f16.float(), ref_nchw, atol=2e-3)

    net = GlyphNet(width=64, depth=2).cuda().eval()
    w_packed = pack_enc0_weight(net.pixel_enc[0])
    for half_out in (False, True):
        b = net.pixel_enc[0].bias.half() if half_out else net.pixel_enc[0].bias.float()
        pix = pack_pix9(cur, prev, shown, half_out=half_out)
        ref_conv = net.pixel_enc[1](
            torch.nn.functional.conv2d(
                pix, net.pixel_enc[0].weight.to(pix.dtype), b, stride=(3, 3),
            )
        )
        got = pixel_enc0(cur, prev, shown, w_packed, b, net.pixel_enc[0].out_channels, half_out=half_out)
        assert got.is_contiguous(memory_format=torch.channels_last)
        assert torch.allclose(got.float(), ref_conv.float(), atol=5e-3, rtol=5e-3)


@needs_cuda
def test_pick_oklab_fused_matches_pytorch_forward_heads_argmax_and_hold():
    torch.manual_seed(7)
    net = GlyphNet(width=64, depth=2).cuda().eval()
    torch.nn.init.normal_(net.glyph_spatial_head.weight, std=0.2)
    torch.nn.init.normal_(net.err_mod_head.weight, std=0.2)
    rows, cols = 6, 8
    cur = torch.from_numpy(render(random_cells(seed=31, rows=rows, cols=cols), alpha=True)).cuda()[None]
    tables = oklab_masks("cuda", ALPHA_MASKS)
    rel, _ = oklab_solve(cur, *tables)

    rng = torch.Generator(device="cuda").manual_seed(32)
    hidden = torch.randn(1, 64, rows, cols, device="cuda", generator=rng)
    prev_glyph = torch.randint(-1, N_GLYPHS, (1, rows, cols), device="cuda", generator=rng)
    prev_fg = torch.randint(0, 256, (1, rows, cols, 3), dtype=torch.uint8, device="cuda", generator=rng)
    prev_bg = torch.randint(0, 256, (1, rows, cols, 3), dtype=torch.uint8, device="cuda", generator=rng)

    with torch.no_grad():
        base, keep, hold = net.forward_heads(hidden, rel)
        hold = torch.where(torch.rand_like(hold) > 0.85, torch.ones_like(hold), -torch.ones_like(hold))
        pg_arg = prev_glyph.clamp(min=0)
        logits_ref = torch.where(prev_glyph[..., None] >= 0, with_keep(base, keep, pg_arg), base)
        expected_glyph = torch.where((prev_glyph >= 0) & (hold > 0), prev_glyph, logits_ref.argmax(-1))

        # Test both fp32 and fp16 head inputs against exact fp32 PyTorch argmax.
        for use_half in (False, True):
            s_emb = net.glyph_spatial_head(hidden).permute(0, 2, 3, 1).contiguous()
            e_mod = net.err_mod_head(hidden).permute(0, 2, 3, 1).contiguous()
            mb = net.mask_basis
            k_t, h_t = keep, hold
            if use_half:
                s_emb, e_mod, mb, k_t, h_t = (t.half() for t in (s_emb, e_mod, mb, k_t, h_t))
            glyph, fg, bg, shown, fg_lab, bg_lab = pick_oklab_fused(
                cur, s_emb, e_mod, mb, rel, k_t, h_t, prev_glyph, prev_fg, prev_bg,
                *tables, float(net.prior_scale.item()), return_lab=True,
            )
            if not use_half:
                assert torch.equal(glyph, expected_glyph)
            else:
                # fp16 inputs may only differ on near-tied cells (< 1% tolerated, typically 100%).
                assert (glyph == expected_glyph).float().mean().item() > 0.995
            held_mask = (prev_glyph >= 0) & (hold > 0)
            assert torch.equal(fg[held_mask], prev_fg[held_mask])
            assert torch.equal(bg[held_mask], prev_bg[held_mask])
            assert fg_lab.shape == (1, rows, cols, 3) and bg_lab.shape == (1, rows, cols, 3)
            assert shown.shape == cur.shape


@needs_cuda
def test_glyph_kernels_guard_int_max_overflow():
    cur = torch.zeros(1, 12, 6, 3, dtype=torch.uint8, device="cuda")
    bits = glyph_bits("cuda")
    dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
    rc = library().aniterm_features(
        cur.data_ptr(), cur.data_ptr(), cur.data_ptr(), bits.data_ptr(), N_GLYPHS,
        dummy.data_ptr(), dummy.data_ptr(), 10000, 1200, 600, ctypes.c_void_p(0),
    )
    assert rc == 1  # cudaErrorInvalidValue
    assert library().aniterm_pack_pix9(
        cur.data_ptr(), cur.data_ptr(), cur.data_ptr(), dummy.data_ptr(), 10000, 1200, 600, 1, ctypes.c_void_p(0),
    ) == 1
    assert library().aniterm_pixel_enc0(
        cur.data_ptr(), cur.data_ptr(), cur.data_ptr(), dummy.data_ptr(), 0, 0, dummy.data_ptr(),
        10000, 1200, 600, 32, 1, ctypes.c_void_p(0),
    ) == 1


def test_a_checkpoint_from_before_the_hold_head_loads_as_never_holding(tmp_path):
    state = {k: v for k, v in GlyphNetV1().state_dict().items() if not k.startswith("hold_head")}
    torch.save(state, tmp_path / "old.pt")
    net = load_net(tmp_path / "old.pt", device="cpu")
    assert net.hold_head.bias.item() < 0


@needs_cuda
def test_v1_358_glyph_checkpoint_works_in_fast_and_graph_renderers():
    torch.manual_seed(0)
    net = GlyphNetV1(width=32, depth=2, n_glyphs=358).cuda().eval()
    torch.nn.init.normal_(net.glyph_head.weight, std=0.05)
    torch.nn.init.normal_(net.keep_head.weight, std=0.2)
    ref = NetRenderer(net)
    eager = FastRenderer(net, half=False)
    graph = GraphRenderer(net, half=False)
    half_graph = GraphRenderer(net, half=True)
    frames = [render(random_cells(rows=4, cols=6, seed=s), alpha=False) for s in (0, 1, 2)]
    for f in frames:
        r_ref, r_eager, r_graph, r_half = ref(f), eager(f), graph(f), half_graph(f)
        assert r_eager.glyph.max() < 358 and r_graph.glyph.max() < 358 and r_half.glyph.max() < 358
        assert np.array_equal(r_eager.glyph, r_graph.glyph)
        assert np.array_equal(r_eager.fg, r_graph.fg) and np.array_equal(r_eager.bg, r_graph.bg)
        mae = np.abs(render(r_eager, alpha=False).astype(float) - render(r_ref, alpha=False).astype(float)).mean()
        assert mae < 2.0
