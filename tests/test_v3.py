"""Unit and parity tests for aniterm v3: GlyphNetV3, Top-64 CUDA kernels, data.py, and train_v3.py."""

import numpy as np
import pytest
import torch

from aniterm.cells import render
from aniterm.data import generate_procedural_anime_clips
from aniterm.fast import FastRenderer, GraphRenderer
from aniterm.net import GlyphNetV3, NetRenderer, load_net
from aniterm.train_v3 import (build_ansi_tables_for_masks, pick_dither_probes, stage1_ste_step,
                              stage2_lattice_rl_step)


def test_procedural_anime_generator_shapes_and_quantization():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = generate_procedural_anime_clips(batch=3, length=4, crop_h=72, crop_w=72, device=device)
    assert clips.shape == (3, 4, 72, 72, 3)
    assert float(clips.min()) >= 0.0 and float(clips.max()) <= 1.0
    # Verify exact uint8-quantized levels.
    diff = (clips * 255.0 - torch.round(clips * 255.0)).abs().max().item()
    assert diff < 1e-4


def test_glyphnet_v3_save_load_and_film_roundtrip(tmp_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = GlyphNetV3(width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1, basis_dim=24, use_film=True).to(device).eval()
    ckpt = tmp_path / "v3_test.pt"
    torch.save(net.state_dict(), ckpt)
    loaded = load_net(ckpt, device=device)
    assert loaded.version == 3
    assert loaded.width == 32 and loaded.unet_width == 48 and loaded.basis_dim == 24 and loaded.use_film is True
    assert loaded.n_glyphs == net.n_glyphs

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (72, 72, 3), dtype=np.uint8)
    c1 = NetRenderer(net, lam=0.2)(img)
    c2 = NetRenderer(loaded, lam=0.2)(img)
    assert np.array_equal(c1.glyph, c2.glyph)
    assert np.array_equal(c1.fg, c2.fg) and np.array_equal(c1.bg, c2.bg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_glyphnet_v3_fast_and_graph_renderer_parity_and_custom_vq_masks():
    torch.manual_seed(0)
    net = GlyphNetV3(width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1, basis_dim=32, use_film=True).cuda().eval()
    rng = np.random.default_rng(123)
    # Smooth gradient + crisp diagonal edge (realistic anime cell distribution)
    yy, xx = np.mgrid[0:144, 0:144]
    f0 = np.stack([
        ((xx * 1.5) % 255).astype(np.uint8),
        ((yy * 1.5) % 255).astype(np.uint8),
        np.where(xx > yy, 220, 30).astype(np.uint8),
    ], axis=-1)
    f1 = np.roll(f0, shift=3, axis=1)

    ref_r = NetRenderer(net, lam=0.0)
    fast_r = FastRenderer(net, half=False, lam=0.0)
    graph_r = GraphRenderer(net, half=True, lam=0.0)

    for frame in (f0, f1):
        c_ref = ref_r(frame)
        c_fast = fast_r(frame)
        c_gr = graph_r(frame)
        mae_fast = np.abs(render(c_ref).astype(float) - render(c_fast).astype(float)).mean()
        mae_gr = np.abs(render(c_ref).astype(float) - render(c_gr).astype(float)).mean()
        assert mae_fast < 1.0, f"FastRenderer fp32 pixel MAE too high: {mae_fast}"
        assert mae_gr < 1.5, f"GraphRenderer fp16 pixel MAE too high: {mae_gr}"

    # Verify live set_lambda works without recapturing CUDA Graph.
    graph_r.set_lambda(0.35)
    c_lam = graph_r(f1)
    assert c_lam.glyph.shape == (12, 24)

    # Verify custom 1024-glyph alpha masks work end-to-end.
    custom = rng.random((1024, 12, 6)).astype(np.float32)
    custom[0] = 0.0
    net_vq = GlyphNetV3(width=32, unet_width=48, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=32,
                        custom_masks=custom).cuda().eval()
    gr_vq = GraphRenderer(net_vq, half=True)
    c_vq = gr_vq(f0)
    assert c_vq.glyph.shape == (12, 24) and 0 <= c_vq.glyph.min() <= c_vq.glyph.max() < 1024


def test_train_v3_stage1_ste_and_stage2_lattice_rl_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    net = GlyphNetV3(width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=16, use_film=True).to(device)
    clips = generate_procedural_anime_clips(batch=2, length=3, crop_h=72, crop_w=72, device=device)
    masks = net.masks
    masks_np = masks.detach().cpu().numpy().reshape(-1, 12, 6)
    probe_ids = pick_dither_probes(masks)
    ansi_tables = build_ansi_tables_for_masks(masks_np)

    class Args:
        glyph_weight = 1.0
        oracle_temp = 0.02
        glyph_pix_weight = 4.0
        glyph_blur_weight = 2.0
        glyph_ink_weight = 6.0
        glyph_vgg_weight = 0.0  # avoid downloading/running VGG in fast unit test
        col_pix_weight = 10.0
        col_blur_weight = 2.0
        col_ink_weight = 4.0
        col_vgg_weight = 0.0
        pop_weight = 0.0
        oos_weight = 0.5
        kl_s1 = 0.0
        pop_reward = 0.25
        colour_anchor = 0.20
        kl = 0.03
        entropy = 0.002
        gamma = 0.9
        group = 2
        film_lambda = True
        fixed_lambda = 0.0
        hold = True

    # Stage 1 STE backward through glyph head, Flow2x, DWConvGRU, and colour_mlp!
    loss1, st1 = stage1_ste_step(net, clips, masks, probe_ids, step_frac=0.3, args=Args)
    assert torch.isfinite(loss1)
    loss1.backward()
    assert net.glyph_spatial_head.weight.grad is not None and net.glyph_spatial_head.weight.grad.abs().sum() > 0
    assert net.gru.pw_gates.weight.grad is not None and net.gru.pw_gates.weight.grad.abs().sum() > 0
    assert net.flow.net[-1].weight.grad is not None
    assert net.colour_mlp[-1].weight.grad is not None and net.colour_mlp[-1].weight.grad.abs().sum() > 0

    # Stage 2 Lattice RLOO + exact C ansi_diff_batch + FiLM lambda + hold head!
    net.zero_grad(set_to_none=True)
    ref_net = GlyphNetV3(width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=16, use_film=True).to(device).eval()
    ref_net.load_state_dict(net.state_dict())
    loss2, st2 = stage2_lattice_rl_step(net, ref_net, clips, masks, ansi_tables, np.random.default_rng(0), Args)
    assert torch.isfinite(loss2)
    loss2.backward()
    assert net.hold_head.weight.grad is not None
    assert net.film_lambda.mlp[-1].weight.grad is not None
    assert st2["bytes_per_cell"] >= 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_train_v3_checkpoint_gradient_parity(monkeypatch):
    """Verify Stage-1 and Stage-2 checkpointed gradients match uncheckpointed gradients (cos > 0.999)."""
    device = torch.device("cuda")
    clips = generate_procedural_anime_clips(batch=2, length=4, crop_h=72, crop_w=72, device=device)

    class Args:
        glyph_weight = 1.0
        oracle_temp = 0.02
        glyph_pix_weight = 4.0
        glyph_blur_weight = 2.0
        glyph_ink_weight = 6.0
        glyph_vgg_weight = 0.0
        col_pix_weight = 10.0
        col_blur_weight = 2.0
        col_ink_weight = 4.0
        col_vgg_weight = 0.0
        pop_weight = 0.0
        oos_weight = 0.5
        kl_s1 = 0.0
        pop_reward = 0.25
        colour_anchor = 0.20
        kl = 0.03
        entropy = 0.002
        gamma = 0.9
        group = 2
        film_lambda = True
        fixed_lambda = 0.0
        hold = True

    def _run_grad(stage, use_ckpt):
        torch.manual_seed(42)
        net = GlyphNetV3(width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=16, use_film=True).to(device)
        net.eval()  # freeze BN running stats so forward is identical
        masks = net.masks
        masks_np = masks.detach().cpu().numpy().reshape(-1, 12, 6)
        probe_ids = pick_dither_probes(masks)
        ansi_tables = build_ansi_tables_for_masks(masks_np)

        orig_ckpt = torch.utils.checkpoint.checkpoint
        if not use_ckpt:
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda fn, *a, **kw: fn(*a))
        try:
            torch.manual_seed(99)
            if stage == 1:
                loss, _ = stage1_ste_step(net, clips, masks, probe_ids, step_frac=0.5, args=Args, rng=np.random.default_rng(7))
            else:
                ref_net = GlyphNetV3(width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=16, use_film=True).to(device).eval()
                ref_net.load_state_dict(net.state_dict())
                loss, _ = stage2_lattice_rl_step(net, ref_net, clips, masks, ansi_tables, np.random.default_rng(7), Args)
            loss.backward()
        finally:
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", orig_ckpt)
        return torch.cat([p.grad.detach().float().reshape(-1) for p in net.parameters() if p.grad is not None])

    for stage in (1, 2):
        g_ckpt = _run_grad(stage, use_ckpt=True)
        g_ref = _run_grad(stage, use_ckpt=False)
        cos = float(torch.nn.functional.cosine_similarity(g_ckpt[None], g_ref[None]).item())
        assert cos > 0.999, f"Stage {stage} checkpoint vs uncheckpointed grad cosine too low: {cos:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v3_p1_edge_cases():
    """Regression tests for P1 fixes: small vocab (<32 glyphs), 460-glyph SMEM threshold, and non-solid slot 0 canon_solid."""
    from aniterm.ansi import ansi_diff_batch, glyph_tables
    from aniterm.features_tc import oklab_masks, oklab_solve, oklab_solve_topk, oklab_tc_masks

    rng = np.random.default_rng(5)
    img = torch.from_numpy(rng.integers(0, 256, (1, 72, 72, 3), dtype=np.uint8)).cuda()

    # 1. Small vocab (16 glyphs < TOPK_CANDS=32): no Inf/NaN, valid glyph indices.
    m16 = rng.random((16, 12, 6)).astype(np.float32)
    m16[0] = 0.0
    t16 = oklab_masks("cuda", m16)
    tc16 = oklab_tc_masks("cuda", m16)
    topk_idx, topk_rel, stats, _ = oklab_solve_topk(img, *t16, masks_fp16=tc16)
    assert torch.isfinite(topk_rel).all()
    assert int(topk_idx.int().max()) < 16
    net16 = GlyphNetV3(width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=8, custom_masks=m16).cuda().eval()
    c16 = FastRenderer(net16, half=True)(img[0].cpu().numpy())
    assert 0 <= c16.glyph.min() <= c16.glyph.max() < 16

    # 2. 460 glyphs (previously triggered SMEM > 48KB in aniterm_oklab_solve).
    m460 = rng.random((460, 12, 6)).astype(np.float32)
    m460[0] = 0.0
    t460 = oklab_masks("cuda", m460)
    tc460 = oklab_tc_masks("cuda", m460)
    rel460, st460 = oklab_solve(img, *t460, masks_fp16=tc460)
    assert rel460.shape == (1, 6, 12, 460) and torch.isfinite(rel460).all() and torch.isfinite(st460).all()

    # 3. canon_solid with non-solid slot 0 must NOT rewrite cells to slot 0!
    m_nonsolid0 = np.zeros((4, 12, 6), dtype=np.float32)
    m_nonsolid0[0, :6, :] = 1.0  # slot 0 is half-block (shows both fg & bg, shows=3)
    m_nonsolid0[1] = 0.0         # slot 1 is solid bg
    m_nonsolid0[2] = 1.0         # slot 2 is solid fg
    m_nonsolid0[3, :, :3] = 1.0
    comp, shows = glyph_tables(m_nonsolid0)
    assert shows[0] == 3
    utf8 = b"".join(chr(0xE000 + i).encode().ljust(4, b"\0") for i in range(4))
    lens = bytes([3] * 4)
    g = np.array([[[2, 2]]], dtype=np.int64)
    fg = np.full((1, 1, 2, 3), 100, dtype=np.uint8)
    bg = np.full((1, 1, 2, 3), 100, dtype=np.uint8)
    sg, _, _, _, _ = ansi_diff_batch(
        g, fg, bg, None, None, None, tolerance=0, canon_solid=True,
        glyph_utf8=utf8, glyph_len=lens, glyph_comp=comp, glyph_shows=shows, n_glyphs=4,
    )
    assert np.array_equal(sg, g), f"canon_solid wrongly rewrote cells to non-solid slot 0: {sg}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v3_keep_bias_set_lambda_sync_shown_and_custom_vocab_diffwriter():
    """Verify keep_bias, live set_keep_bias/set_lambda (no graph recapture), sync_shown, and VQ-1024 DiffWriter."""
    from aniterm.ansi import DiffWriter, tables_for_net, to_ansi_diff_bytes

    torch.manual_seed(11)
    net = GlyphNetV3(width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1, basis_dim=32, use_film=True).cuda().eval()
    assert tables_for_net(net) is None
    assert tables_for_net(GraphRenderer(net, half=True).net) is None  # fp16 cast must still match stock vocab!

    # Build 3 smooth-shifting synthetic frames.
    yy, xx = np.mgrid[0:144, 0:144]
    f0 = np.stack([((xx * 1.5) % 255).astype(np.uint8), ((yy * 1.5) % 255).astype(np.uint8),
                   np.where(xx > yy, 220, 30).astype(np.uint8)], axis=-1)
    f1 = np.roll(f0, shift=2, axis=1)
    f2 = np.roll(f1, shift=2, axis=1)

    # 1. keep_bias parity across NetRenderer, FastRenderer(fp32), and GraphRenderer(fp16).
    ref_kb = NetRenderer(net, keep_bias=1.5)
    fast_kb = FastRenderer(net, half=False, keep_bias=1.5)
    graph_kb = GraphRenderer(net, half=True, keep_bias=1.5)
    for frame in (f0, f1):
        c_ref, c_fast, c_gr = ref_kb(frame), fast_kb(frame), graph_kb(frame)
        assert np.abs(render(c_ref).astype(float) - render(c_fast).astype(float)).mean() < 1.0
        assert np.abs(render(c_ref).astype(float) - render(c_gr).astype(float)).mean() < 1.5

    # 2. Live set_keep_bias + set_lambda must NOT recapture CUDA Graph and must match NetRenderer.
    orig_graph = graph_kb.graph
    assert orig_graph is not None
    ref_kb.set_keep_bias(3.0)
    ref_kb.set_lambda(0.25)
    fast_kb.set_keep_bias(3.0)
    fast_kb.set_lambda(0.25)
    graph_kb.set_keep_bias(3.0)
    graph_kb.set_lambda(0.25)
    c_ref2, c_fast2, c_gr2 = ref_kb(f2), fast_kb(f2), graph_kb(f2)
    assert graph_kb.graph is orig_graph, "live set_keep_bias/set_lambda triggered CUDA Graph recapture"
    assert np.abs(render(c_ref2).astype(float) - render(c_fast2).astype(float)).mean() < 1.0
    assert np.abs(render(c_ref2).astype(float) - render(c_gr2).astype(float)).mean() < 1.5

    # 3. High keep_bias strictly increases/preserves glyph hold rate vs keep_bias=0.
    r0 = GraphRenderer(net, half=True, keep_bias=0.0)
    rhi = GraphRenderer(net, half=True, keep_bias=8.0)
    g0_0, g0_1 = r0(f0).glyph, r0(f1).glyph
    ghi_0, ghi_1 = rhi(f0).glyph, rhi(f1).glyph
    assert (ghi_1 == ghi_0).mean() >= (g0_1 == g0_0).mean()

    # 4. sync_shown parity on v3.
    _, shown0 = to_ansi_diff_bytes(c_ref2, None, tolerance=4, perceptual=True)
    ref_kb.sync_shown(shown0)
    fast_kb.sync_shown(shown0)
    graph_kb.sync_shown(shown0)
    c_ref3, c_fast3, c_gr3 = ref_kb(f1), fast_kb(f1), graph_kb(f1)
    assert np.abs(render(c_ref3).astype(float) - render(c_fast3).astype(float)).mean() < 1.0
    assert np.abs(render(c_ref3).astype(float) - render(c_gr3).astype(float)).mean() < 1.5

    # 5. End-to-end 1024-glyph custom VQ net -> GraphRenderer -> DiffWriter(custom_tables).
    rng = np.random.default_rng(77)
    custom = rng.random((1024, 12, 6)).astype(np.float32)
    custom[0] = 0.0
    net_vq = GlyphNetV3(width=32, unet_width=48, pre_depth=1, unet_depth=1, post_depth=1, basis_dim=32,
                        custom_masks=custom).cuda().eval()
    tables = tables_for_net(net_vq)
    assert tables is not None and tables.n_glyphs == 1024
    gr_vq = GraphRenderer(net_vq, half=True)
    c_vq = gr_vq(f0)
    writer = DiffWriter(-1, c_vq.glyph.shape[0], c_vq.glyph.shape[1], tolerance=2, perceptual=True, custom_tables=tables)
    nbytes = writer.encode(c_vq)
    assert nbytes > 0
    assert np.array_equal(writer.prev[0].shape, c_vq.glyph.shape)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v3_2_reranker_cuda_parity_save_load_and_stage1_pop_hold(tmp_path):
    """Verify v3.2 nonlinear reranker: save/load, CUDA fp32/fp16 Graph parity, true Top-16 recall, and Stage-1 pop+hold."""
    from aniterm.features_tc import oklab_masks, oklab_solve, oklab_solve_topk, oklab_tc_masks
    from aniterm.glyphs import ALPHA_MASKS

    torch.manual_seed(21)
    net = GlyphNetV3(
        width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1,
        use_film=False, use_rerank=True, rerank_dim=32,
    ).cuda().eval()
    with torch.no_grad():
        net.rerank_out.weight.normal_(0, 0.2)
        net.rerank_out.bias.normal_(0, 0.1)
        net.hold_head.bias.fill_(-0.5)

    # 1. Save/load roundtrip preserves use_rerank & rerank_dim.
    ckpt = tmp_path / "v3_2_rerank.pt"
    torch.save(net.state_dict(), ckpt)
    loaded = load_net(ckpt, device="cuda")
    assert loaded.use_rerank is True and loaded.rerank_dim == 32

    # 2. NetRenderer vs FastRenderer(fp32) vs GraphRenderer(fp16) parity across 3 frames + live keep_bias.
    yy, xx = np.mgrid[0:144, 0:144]
    f0 = np.stack([((xx * 1.7) % 255).astype(np.uint8), ((yy * 1.3) % 255).astype(np.uint8),
                   np.where(xx > yy, 220, 30).astype(np.uint8)], axis=-1)
    f1 = np.roll(f0, shift=2, axis=1)
    f2 = np.roll(f1, shift=2, axis=1)

    ref = NetRenderer(loaded, keep_bias=1.5)
    fast = FastRenderer(loaded, half=False, keep_bias=1.5)
    gr = GraphRenderer(loaded, half=True, keep_bias=1.5)
    for f in (f0, f1, f2):
        cr, cf, cg = ref(f), fast(f), gr(f)
        assert np.abs(render(cr).astype(float) - render(cf).astype(float)).mean() < 0.5
        assert np.abs(render(cr).astype(float) - render(cg).astype(float)).mean() < 1.5

    # 3. True Top-16 recall & monotonic sortedness of bitonic Top-32 shortlist kernel.
    x = torch.from_numpy(f0[None]).cuda()
    t = oklab_masks("cuda", ALPHA_MASKS)
    tc = oklab_tc_masks("cuda", ALPHA_MASKS)
    rel_full, _ = oklab_solve(x, *t, masks_fp16=tc)
    tk_idx, tk_rel, _, _ = oklab_solve_topk(x, *t, masks_fp16=tc)
    true_top16 = rel_full.topk(16, dim=-1, largest=False).indices
    recall16 = (true_top16[..., None] == tk_idx.to(torch.int64)[..., None, :]).any(dim=-1).float().mean().item()
    assert recall16 > 0.98, f"True Top-16 recall too low: {recall16:.4f}"
    assert (tk_rel[..., 1:] >= tk_rel[..., :-1] - 1e-4).all()

    # 4. Stage-1 counterfactual pop + hold loss backward flows cleanly to reranker, keep_head, hold_head, and trunk.
    net_tr = GlyphNetV3(
        width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1,
        use_film=False, use_rerank=True, rerank_dim=16,
    ).cuda().train()
    clips = generate_procedural_anime_clips(batch=2, length=3, crop_h=72, crop_w=72, device="cuda")
    probe_ids = pick_dither_probes(net_tr.masks)

    class Args:
        glyph_weight = 1.0
        oracle_temp = 0.02
        glyph_pix_weight = 4.0
        glyph_blur_weight = 2.0
        glyph_ink_weight = 6.0
        glyph_vgg_weight = 0.0
        col_pix_weight = 10.0
        col_blur_weight = 2.0
        col_ink_weight = 4.0
        col_vgg_weight = 0.0
        pop_weight = 0.0
        oos_weight = 0.0
        k_cands = 16
        cand_pop_weight = 2.0
        hold_weight = 0.30
        hold_margin = 0.002
        entropy = 0.002

    loss, st = stage1_ste_step(net_tr, clips, net_tr.masks, probe_ids, step_frac=0.2, args=Args)
    assert torch.isfinite(loss) and st["hold"] >= 0.0
    loss.backward()
    for pname in ("rerank_cell.weight", "rerank_out.weight", "cand_h", "w_rel", "w_inv", "w_prev",
                  "keep_head.weight", "hold_head.weight"):
        p = dict(net_tr.named_parameters())[pname]
        assert p.grad is not None and p.grad.abs().sum() > 0, f"missing/zero grad on {pname}"

    # 5. Stage-2 lattice RL backward on reranker net (guards against index-variable shadowing).
    net_tr.zero_grad(set_to_none=True)
    ref_tr = GlyphNetV3(
        width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1,
        use_film=False, use_rerank=True, rerank_dim=16,
    ).cuda().eval()
    ref_tr.load_state_dict(net_tr.state_dict())
    ansi_tables = build_ansi_tables_for_masks(net_tr.masks.detach().cpu().numpy().reshape(-1, 12, 6))
    Args.pop_reward = 0.35
    Args.colour_anchor = 0.25
    Args.kl = 0.25
    Args.gamma = 0.9
    Args.group = 2
    Args.film_lambda = False
    Args.fixed_lambda = 0.0
    Args.hold = True
    loss2, _ = stage2_lattice_rl_step(net_tr, ref_tr, clips, net_tr.masks, ansi_tables, np.random.default_rng(0), Args)
    assert torch.isfinite(loss2)
    loss2.backward()
    assert net_tr.hold_head.weight.grad is not None and net_tr.rerank_out.weight.grad is not None


def test_build_vq_font_roundtrip_coverage(tmp_path):
    """Verify tools/build_vq_font.py generates a valid monospace PUA TTF matching target alpha masks."""
    from fontTools.ttLib import TTFont
    from tools.build_vq_font import build_font, verify_font_coverage

    rng = np.random.default_rng(42)
    masks = rng.random((16, 12, 6)).astype(np.float32)
    masks[0] = 0.0
    masks[1] = 1.0
    out_ttf = build_font(masks, tmp_path / "test_vq.ttf", family="Test VQ16")
    assert out_ttf.exists() and out_ttf.stat().st_size > 1000
    tt = TTFont(str(out_ttf))
    assert tt["gasp"].gaspRange == {0xFFFF: 0x000A}
    assert set(w for w, _ in tt["hmtx"].metrics.values()) == {600}
    stats = verify_font_coverage(out_ttf, masks, cell_sizes=((12, 24),))
    assert stats["12x24"]["rmse_mean"] < 0.05
