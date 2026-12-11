"""Exhaustive parity, edge-case, fork-safety, and VRAM-leak suite for zero-PyTorch native inference.

Verifies `NativeRenderer` (CPU/Accelerate `_core` and CUDA `_infer_cuda`) against the FP32 PyTorch
`GlyphNetV3` + `NetRenderer` oracle across:
  - Real cached `v3.2` weights (`W=64, U=96, G=739, use_rerank=1`) on full, `blocks` (G=16 < 32), and `octants` (G=306)
  - Synthetic `vq1024`-style spatial-basis models (`use_rerank=0`, custom masks, `G=64` & `G=1024`)
  - Synthetic FiLM models (`use_film=True`) with live `set_lambda(0.25)` and `set_keep_bias(3.0)` (no graph recapture)
  - Non-zero `flow.net[-1].weight` across odd & even grids (`13x17`, `24x40`, `45x80`) exercising
    `Flow2x` pixel-center clamp, `floorf(ix)`, and `DWConvGRU` neighbor-indexed `r_pre`
  - Multi-frame motion sequences with `reset()`, `sync_shown()`, `set_keep_bias()`, and repeated `resize()`
  - CPU fork/subprocess safety (zero deadlock after rendering)
  - C `aniterm_generate_demo_frame` parity against the reference procedural formula
"""

import concurrent.futures
import ctypes
import gc
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from aniterm._native import load_core_lib
from aniterm.cells import Cells, render as render_cells
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, apply_glyph_tier
from aniterm.infer import NativeRenderer, native_cpu_available, native_cuda_available
from aniterm.net import GlyphNetV3, NetRenderer, load_net
from aniterm.weights import cache_dir, save_safetensors


def _reference_demo_frame(frame_idx: int, height: int, width: int, fps: float = 24.0) -> np.ndarray:
    """Reference NumPy formula matching aniterm_generate_demo_frame in csrc/ansi.c."""
    t = frame_idx / float(fps)
    aspect = width / max(1.0, float(height))
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-aspect, aspect, width, dtype=np.float32)[None, :]

    sky_t = np.clip((ys + 1.0) * 0.5, 0.0, 1.0)
    top_col = np.array([14.0, 20.0, 48.0], dtype=np.float32)
    mid_col = np.array([185.0, 56.0, 102.0], dtype=np.float32)
    bot_col = np.array([255.0, 168.0, 76.0], dtype=np.float32)
    img = np.where(
        sky_t[..., None] < 0.58,
        top_col + (mid_col - top_col) * (sky_t[..., None] / 0.58),
        mid_col + (bot_col - mid_col) * ((sky_t[..., None] - 0.58) / 0.42),
    )
    img = np.broadcast_to(img, (height, width, 3)).copy()

    sun_x = 0.25 * math.sin(t * 0.6)
    sun_y = 0.08 + 0.06 * math.cos(t * 0.5)
    r2 = (xs - sun_x) ** 2 + (ys - sun_y) ** 2
    halo = np.exp(-r2 * 4.5)[..., None]
    img = np.clip(img + halo * np.array([120.0, 75.0, 40.0], dtype=np.float32), 0.0, 255.0)
    img[r2 < 0.075] = np.array([255.0, 244.0, 214.0], dtype=np.float32)
    img[(r2 >= 0.075) & (r2 < 0.095)] = np.array([255.0, 210.0, 130.0], dtype=np.float32)

    ang = t * 1.15
    ca, sa = math.cos(ang), math.sin(ang)
    rx = (xs - sun_x) * ca - (ys - sun_y) * sa
    ry = (xs - sun_x) * sa + (ys - sun_y) * ca
    for k in range(3):
        a = k * (math.pi / 3.0)
        ca2, sa2 = math.cos(a), math.sin(a)
        d = np.abs(rx * ca2 + ry * sa2)
        along = rx * (-sa2) + ry * ca2
        blade = (d < 0.032) & (along > 0.14) & (along < 1.35)
        outline = (d >= 0.032) & (d < 0.048) & (along > 0.13) & (along < 1.36)
        img[blade] = np.array([56.0, 215.0, 255.0], dtype=np.float32)
        img[outline] = np.array([12.0, 18.0, 34.0], dtype=np.float32)

    m1 = 0.42 + 0.18 * np.sin(xs * 2.1 + t * 0.45) + 0.07 * np.cos(xs * 5.2 - t * 0.3)
    img[ys > m1] = np.array([24.0, 22.0, 44.0], dtype=np.float32)
    img[(ys > m1 - 0.025) & (ys <= m1 + 0.015)] = np.array([255.0, 122.0, 69.0], dtype=np.float32)

    m2 = 0.64 + 0.12 * np.cos(xs * 3.0 - t * 0.9) + 0.05 * np.sin(xs * 7.5 + t * 0.5)
    img[ys > m2] = np.array([10.0, 12.0, 24.0], dtype=np.float32)
    img[(ys > m2 - 0.022) & (ys <= m2 + 0.012)] = np.array([10.0, 10.0, 18.0], dtype=np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _motion_frames(rows: int, cols: int, count: int = 5, start_idx: int = 0) -> list[np.ndarray]:
    """Generate a deterministic, high-contrast anime motion sequence for grid (rows, cols)."""
    h, w = rows * CELL_H, cols * CELL_W
    return [np.ascontiguousarray(_reference_demo_frame(start_idx + i * 3, h, w, fps=24.0)) for i in range(count)]


def _cells_to_np(cells: Cells, rows: int, cols: int) -> Cells:
    """Convert any Cells (native ctypes-backed or NumPy-backed) into contiguous NumPy Cells."""
    g = np.frombuffer(memoryview(cells.glyph).cast("B"), dtype=np.int64).reshape(rows, cols).copy()
    fg = np.frombuffer(memoryview(cells.fg).cast("B"), dtype=np.uint8).reshape(rows, cols, 3).copy()
    bg = np.frombuffer(memoryview(cells.bg).cast("B"), dtype=np.uint8).reshape(rows, cols, 3).copy()
    return Cells(g, fg, bg)


def _pixel_mae(cells_a: Cells, cells_b: Cells, rows: int, cols: int, masks_np: np.ndarray) -> float:
    """Compare rendered RGB pixels (in uint8 [0, 255]) using exact glyph alpha masks."""
    ca = _cells_to_np(cells_a, rows, cols)
    cb = _cells_to_np(cells_b, rows, cols)
    rgb_a = np.asarray(render_cells(ca, masks=masks_np), dtype=np.float32)
    rgb_b = np.asarray(render_cells(cb, masks=masks_np), dtype=np.float32)
    return float(np.abs(rgb_a - rgb_b).mean())


def _perturb_shown(cells: Cells, rows: int, cols: int, n_glyphs: int) -> Cells:
    """Simulate terminal tolerance-snapped shown cells for closed-loop sync_shown parity."""
    c = _cells_to_np(cells, rows, cols)
    fg = np.clip(c.fg.astype(np.int16) + 4, 0, 255).astype(np.uint8)
    bg = np.clip(c.bg.astype(np.int16) - 4, 0, 255).astype(np.uint8)
    g = c.glyph.copy()
    g[0, 0] = (int(g[0, 0]) + 1) % n_glyphs
    g[rows - 1, cols - 1] = 0
    return Cells(g, fg, bg)


def _cached_v32_path() -> Path | None:
    p = cache_dir() / "aniterm_v32.safetensors"
    return p if p.is_file() else None


def _build_synthetic_v3_checkpoint(
    out_path: Path,
    *,
    width: int = 16,
    unet_width: int = 24,
    pre_depth: int = 1,
    unet_depth: int = 2,
    post_depth: int = 1,
    n_glyphs: int = 64,
    use_rerank: bool = True,
    rerank_dim: int = 16,
    basis_dim: int = 16,
    use_film: bool = False,
    nonzero_flow: bool = False,
    custom_masks: bool = False,
    seed: int = 42,
) -> tuple[Path, GlyphNetV3]:
    """Build a deterministic GlyphNetV3 with non-trivial BN stats, optional FiLM/Flow2x, and save as .safetensors."""
    torch.manual_seed(seed)
    masks_arg = None
    if custom_masks:
        rng = np.random.default_rng(seed)
        m = np.zeros((n_glyphs, CELL_H, CELL_W), dtype=np.float32)
        # Keep glyph 0 as space (all 0) and glyph 1 as full block (all 1), rest smooth random patterns.
        m[1] = 1.0
        for g in range(2, n_glyphs):
            pat = rng.random((CELL_H, CELL_W), dtype=np.float32)
            # Blend sharp + smooth regions so least-squares det > 1e-6 and masks are realistic.
            m[g] = np.clip((pat > 0.45).astype(np.float32) * 0.8 + pat * 0.2, 0.0, 1.0)
        masks_arg = m

    net = GlyphNetV3(
        width=width,
        unet_width=unet_width,
        pre_depth=pre_depth,
        unet_depth=unet_depth,
        post_depth=post_depth,
        basis_dim=basis_dim,
        n_glyphs=n_glyphs,
        use_film=use_film,
        custom_masks=masks_arg,
        use_rerank=use_rerank,
        rerank_dim=rerank_dim,
    ).eval()

    with torch.no_grad():
        # Populate non-trivial eval BatchNorm2d statistics so FP32 BN folding is exercised strictly.
        for mod in net.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.normal_(1.0, 0.25)
                mod.bias.normal_(0.0, 0.15)
                mod.running_mean.normal_(0.0, 0.3)
                mod.running_var.uniform_(0.4, 2.2)

        # Populate non-zero Flow2x output layer so dx, dy exercise pixel-center clamp & floorf(ix).
        if nonzero_flow:
            net.flow.net[-1].weight.normal_(0.0, 0.45)
            net.flow.net[-1].bias.copy_(torch.tensor([0.35, -0.40, 1.25]))

        # Populate non-zero FiLM output weights so changing lambda measurably alters block activations.
        if use_film and net.film_lambda is not None:
            net.film_lambda.mlp[-1].weight.normal_(0.0, 0.35)
            net.film_lambda.mlp[-1].bias.normal_(0.0, 0.10)

        # Make rerank_out / spatial head & colour MLP non-degenerate so heads contribute actively.
        if use_rerank:
            net.rerank_out.weight.normal_(0.0, 0.12)
        else:
            net.glyph_spatial_head.weight.normal_(0.0, 0.15)
        net.colour_mlp[-1].weight.normal_(0.0, 0.15)
        net.keep_head.bias.fill_(-1.2)
        net.hold_head.bias.fill_(-1.8)

    saved = save_safetensors(net.state_dict(), out_path, metadata={"test_seed": str(seed)})
    return saved, net


def _run_sequence_parity(
    ckpt_path: Path,
    torch_net: GlyphNetV3,
    *,
    device: str,
    rows: int,
    cols: int,
    glyph_tier: str = "full",
    lam_init: float = 0.0,
    keep_init: float = 0.0,
    lam_mid: float | None = None,
    keep_mid: float | None = 3.0,
    max_mae: float = 1.0,
    torch_device: str = "cpu",
) -> tuple[float, list[np.ndarray]]:
    """Run a 5-frame sequence (cold start, motion, sync_shown, live param update, reset) and assert pixel MAE."""
    if glyph_tier in ("blocks", "sextants", "octants", "full") and int(torch_net.n_glyphs) == len(ALPHA_MASKS):
        t_net, _, _ = apply_glyph_tier(torch_net, glyph_tier)
    else:
        t_net = torch_net
    t_net = t_net.to(torch_device).eval()

    t_renderer = NetRenderer(t_net, lam=lam_init, keep_bias=keep_init, fast_fallback=False)
    n_renderer = NativeRenderer(
        ckpt_path,
        glyph_tier=glyph_tier,
        lam=lam_init,
        keep_bias=keep_init,
        device=device,
    )
    try:
        assert n_renderer.n_glyphs == int(t_net.n_glyphs)
        masks_np = t_renderer.masks_np
        frames = _motion_frames(rows, cols, count=5, start_idx=2)
        worst_mae = 0.0
        native_rgbs = []

        for step, frame in enumerate(frames):
            if step == 2:
                # Closed-loop sync_shown with perturbed terminal cells on both renderers.
                pert = _perturb_shown(prev_native_cells, rows, cols, n_renderer.n_glyphs)
                n_renderer.sync_shown(pert)
                t_renderer.sync_shown(pert)
            elif step == 3:
                # Live parameter update (no graph recapture on CUDA).
                if keep_mid is not None:
                    n_renderer.set_keep_bias(keep_mid)
                    t_renderer.set_keep_bias(keep_mid)
                if lam_mid is not None:
                    n_renderer.set_lambda(lam_mid)
                    t_renderer.set_lambda(lam_mid)
            elif step == 4:
                # Full temporal reset.
                n_renderer.reset()
                t_renderer.reset()

            c_native = n_renderer(frame)
            c_torch = t_renderer(frame)
            prev_native_cells = c_native

            mae = _pixel_mae(c_native, c_torch, rows, cols, masks_np)
            worst_mae = max(worst_mae, mae)
            assert mae < max_mae, (
                f"Parity failed on {device} step={step} grid={rows}x{cols} tier={glyph_tier} "
                f"n_glyphs={n_renderer.n_glyphs}: pixel MAE={mae:.4f} >= {max_mae}"
            )
            native_rgbs.append(np.asarray(render_cells(_cells_to_np(c_native, rows, cols), masks=masks_np), dtype=np.uint8))
        return worst_mae, native_rgbs
    finally:
        n_renderer.close()


@pytest.mark.skipif(not native_cpu_available(), reason="native CPU engine (_core) not built")
def test_cpu_engine_parity_vs_pytorch_v32_and_blocks(tmp_path):
    """Multi-frame parity on real cached v3.2 (full G=739, blocks G=16 < 32, octants G=306) vs PyTorch FP32."""
    v32 = _cached_v32_path()
    if v32 is not None:
        ckpt_path = v32
        net = load_net(ckpt_path, device="cpu")
        assert net.width == 64 and net.unet_width == 96 and net.n_glyphs == 739 and net.use_rerank
    else:
        ckpt_path, net = _build_synthetic_v3_checkpoint(
            tmp_path / "v32_fallback.safetensors",
            width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1,
            n_glyphs=739, use_rerank=True, rerank_dim=32, use_film=False, seed=101,
        )

    # Full 739 glyphs + blocks (G=16 < 32 shortlist edge case!) + octants (G=306)
    for tier, expected_g in (("full", 739), ("blocks", 16), ("octants", 306)):
        mae, _ = _run_sequence_parity(
            ckpt_path,
            net,
            device="cpu",
            rows=12,
            cols=16,
            glyph_tier=tier,
            keep_init=0.0,
            keep_mid=3.0,
            max_mae=1.0,
        )
        assert mae < 1.0, f"tier={tier} (G={expected_g}) MAE={mae}"


@pytest.mark.skipif(not native_cpu_available(), reason="native CPU engine (_core) not built")
def test_cpu_engine_parity_nonzero_flow_and_odd_grid(tmp_path):
    """V2 critical test: non-zero Flow2x output weights + odd (13x17) & even (24x40) grids exercise clamp & DWConvGRU."""
    ckpt_path, net = _build_synthetic_v3_checkpoint(
        tmp_path / "nonzero_flow.safetensors",
        width=16,
        unet_width=24,
        pre_depth=1,
        unet_depth=2,
        post_depth=1,
        n_glyphs=64,
        use_rerank=True,
        rerank_dim=16,
        use_film=False,
        nonzero_flow=True,
        seed=202,
    )
    assert float(net.flow.net[-1].weight.detach().abs().max()) > 0.1

    # Odd grid 13x17 (bottleneck 7x9 -> pad_r=1, pad_c=1, asymmetric clamp lim_x/lim_y, floorf(ix))
    mae_odd, _ = _run_sequence_parity(
        ckpt_path, net, device="cpu", rows=13, cols=17, glyph_tier="full", max_mae=1.0
    )
    assert mae_odd < 1.0

    # Even grid 24x40 (bottleneck 12x20)
    mae_even, _ = _run_sequence_parity(
        ckpt_path, net, device="cpu", rows=24, cols=40, glyph_tier="full", max_mae=1.0
    )
    assert mae_even < 1.0


@pytest.mark.skipif(not native_cpu_available(), reason="native CPU engine (_core) not built")
def test_cpu_engine_parity_vq1024_and_film(tmp_path):
    """Parity for vq1024-style spatial-basis head (use_rerank=0) + FiLM (use_film=True) + live set_lambda/keep_bias."""
    ckpt_path, net = _build_synthetic_v3_checkpoint(
        tmp_path / "vq_film.safetensors",
        width=16,
        unet_width=24,
        pre_depth=1,
        unet_depth=2,
        post_depth=1,
        n_glyphs=64,
        use_rerank=False,
        basis_dim=16,
        use_film=True,
        nonzero_flow=True,
        custom_masks=True,
        seed=303,
    )
    assert not net.use_rerank and net.use_film

    mae, rgbs_with_lam = _run_sequence_parity(
        ckpt_path,
        net,
        device="cpu",
        rows=13,
        cols=17,
        glyph_tier="full",
        lam_init=0.0,
        lam_mid=0.25,
        keep_init=0.0,
        keep_mid=3.0,
        max_mae=1.0,
    )
    assert mae < 1.0

    # Verify FiLM set_lambda(0.25) actually changes rendered output vs lam=0.0 on the exact same frame sequence.
    frames = _motion_frames(13, 17, count=2, start_idx=7)
    r0 = NativeRenderer(ckpt_path, glyph_tier="full", lam=0.0, keep_bias=0.0, device="cpu")
    r1 = NativeRenderer(ckpt_path, glyph_tier="full", lam=0.0, keep_bias=0.0, device="cpu")
    try:
        _ = r0(frames[0])
        _ = r1(frames[0])
        r1.set_lambda(0.25)
        c0 = r0(frames[1])
        c1 = r1(frames[1])
        masks_np = np.frombuffer(r0.masks_f32_bytes, dtype=np.float32).reshape(r0.n_glyphs, CELL_H, CELL_W)
        diff = _pixel_mae(c0, c1, 13, 17, masks_np)
        assert diff > 0.05, f"Expected FiLM set_lambda(0.25) to alter output, got MAE={diff:.5f}"
    finally:
        r0.close()
        r1.close()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and native_cuda_available()),
    reason="NVIDIA CUDA GPU or compiled _infer_cuda library not available",
)
def test_cuda_engine_parity_and_resize_and_vram(tmp_path):
    """Comprehensive CUDA parity (v3.2, blocks G=16, odd non-zero flow, vq1024+FiLM) + resize/reset 0-VRAM leak."""
    # Disable TF32 on PyTorch oracle so reference is strict IEEE FP32.
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        # 1. Real cached v3.2: full (G=739), blocks (G=16 < 32), octants (G=306)
        v32 = _cached_v32_path()
        if v32 is not None:
            v32_ckpt = v32
            v32_net = load_net(v32_ckpt, device="cuda")
        else:
            v32_ckpt, v32_net = _build_synthetic_v3_checkpoint(
                tmp_path / "v32_cuda_fb.safetensors",
                width=64, unet_width=96, pre_depth=1, unet_depth=2, post_depth=1,
                n_glyphs=739, use_rerank=True, rerank_dim=32, use_film=False, seed=401,
            )

        for tier in ("full", "blocks", "octants"):
            mae, _ = _run_sequence_parity(
                v32_ckpt,
                v32_net,
                device="cuda",
                rows=24,
                cols=40,
                glyph_tier=tier,
                keep_init=0.0,
                keep_mid=3.0,
                max_mae=1.5,
                torch_device="cuda",
            )
            assert mae < 1.5, f"CUDA v3.2 tier={tier} MAE={mae}"

        # 2. Non-zero Flow2x on odd (13x17) and larger even (45x80) grids
        flow_ckpt, flow_net = _build_synthetic_v3_checkpoint(
            tmp_path / "cuda_nonzero_flow.safetensors",
            width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1,
            n_glyphs=64, use_rerank=True, rerank_dim=16, use_film=False, nonzero_flow=True, seed=402,
        )
        for rows, cols in ((13, 17), (45, 80)):
            mae, _ = _run_sequence_parity(
                flow_ckpt, flow_net, device="cuda", rows=rows, cols=cols,
                glyph_tier="full", max_mae=1.5, torch_device="cuda",
            )
            assert mae < 1.5, f"CUDA nonzero flow {rows}x{cols} MAE={mae}"

        # 3. vq1024-style (use_rerank=0, G=1024) + FiLM (use_film=True) + live set_lambda/set_keep_bias (no recapture!)
        vq_ckpt, vq_net = _build_synthetic_v3_checkpoint(
            tmp_path / "cuda_vq1024_film.safetensors",
            width=32, unet_width=48, pre_depth=1, unet_depth=2, post_depth=1,
            n_glyphs=1024, use_rerank=False, basis_dim=32, use_film=True,
            nonzero_flow=True, custom_masks=True, seed=403,
        )
        mae_vq, _ = _run_sequence_parity(
            vq_ckpt, vq_net, device="cuda", rows=13, cols=17,
            glyph_tier="full", lam_init=0.0, lam_mid=0.25, keep_init=0.0, keep_mid=3.0,
            max_mae=1.5, torch_device="cuda",
        )
        assert mae_vq < 1.5, f"CUDA vq1024+FiLM MAE={mae_vq}"

        # 4. Repeated resize() + reset() + live param updates with ZERO VRAM leak
        r = NativeRenderer(v32_ckpt, glyph_tier="full", device="cuda")
        try:
            f_base = _motion_frames(24, 40, count=1, start_idx=0)[0]
            f_odd = _motion_frames(13, 17, count=1, start_idx=1)[0]
            f_big = _motion_frames(45, 80, count=1, start_idx=2)[0]

            # Warm up once at baseline grid so driver caches settle.
            _ = r(f_base)
            torch.cuda.synchronize()
            vram_baseline = r.vram_bytes
            assert vram_baseline > 0
            free_before, _ = torch.cuda.mem_get_info()

            for it in range(8):
                r.set_keep_bias(float(it % 4))
                r.set_lambda(0.1 * (it % 3))
                _ = r(f_big)
                r.reset()
                _ = r(f_odd)
                r.reset()
                _ = r(f_base)
                assert r.vram_bytes == vram_baseline, (
                    f"VRAM accounting grew on resize iter={it}: {r.vram_bytes} vs baseline {vram_baseline}"
                )

            torch.cuda.synchronize()
            free_after, _ = torch.cuda.mem_get_info()
            # Allow tiny driver allocator alignment slack, fail on any real multi-MB leak across 8x 45x80 resizes.
            leaked_bytes = max(0, free_before - free_after)
            assert leaked_bytes <= 8 * 1024 * 1024, (
                f"CUDA VRAM leaked across repeated resize/reset cycles: {leaked_bytes / (1024 * 1024):.2f} MiB"
            )
        finally:
            r.close()
            gc.collect()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


@pytest.mark.skipif(not native_cpu_available(), reason="native CPU engine (_core) not built")
def test_cpu_fork_safety_with_subprocess(tmp_path):
    """After rendering on NativeRenderer(device='cpu'), 5 concurrent subprocess calls + more renders never deadlock."""
    ckpt = _cached_v32_path()
    if ckpt is None:
        ckpt, _ = _build_synthetic_v3_checkpoint(
            tmp_path / "fork_safe.safetensors",
            width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1,
            n_glyphs=32, use_rerank=True, rerank_dim=16, seed=505,
        )

    frames = _motion_frames(12, 16, count=4, start_idx=0)
    r = NativeRenderer(ckpt, glyph_tier="blocks" if _cached_v32_path() else "full", device="cpu")
    try:
        c0 = r(frames[0])
        c1 = r(frames[1])
        assert tuple(c0.glyph.shape) == (12, 16) and tuple(c1.glyph.shape) == (12, 16)

        def _spawn_echo(idx: int) -> str:
            res = subprocess.run(
                ["echo", f"ok-{idx}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            return res.stdout.strip()

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            outputs = list(pool.map(_spawn_echo, range(5)))
        assert outputs == [f"ok-{i}" for i in range(5)]

        # Render more frames on the same CPU engine after concurrent forks.
        c2 = r(frames[2])
        c3 = r(frames[3])
        assert tuple(c2.glyph.shape) == (12, 16) and tuple(c3.glyph.shape) == (12, 16)
    finally:
        r.close()


def test_c_generate_demo_frame_parity():
    """Verify C aniterm_generate_demo_frame matches the reference formula (valid RGB, crisp edges, deterministic)."""
    lib = load_core_lib()
    if not hasattr(lib, "aniterm_generate_demo_frame"):
        pytest.skip("aniterm_generate_demo_frame not exported in loaded _core/_ansi library")

    fn = lib.aniterm_generate_demo_frame
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    fn.restype = None

    for h, w in ((120, 180), (72, 102)):
        prev_buf = None
        for idx in (0, 5, 17):
            out1 = np.empty((h, w, 3), dtype=np.uint8)
            out2 = np.empty((h, w, 3), dtype=np.uint8)
            fn(idx, h, w, ctypes.c_float(24.0), out1.ctypes.data)
            fn(idx, h, w, ctypes.c_float(24.0), out2.ctypes.data)

            # Deterministic across repeated calls
            assert np.array_equal(out1, out2), f"non-deterministic demo frame at idx={idx}"

            # Valid RGB, non-black, high-contrast crisp edges (sun / katana blades / mountain rim)
            assert out1.shape == (h, w, 3) and out1.dtype == np.uint8
            assert float(out1.mean()) > 20.0 and int(out1.max()) == 255 and int(out1.min()) < 40
            horiz_edge = int(np.abs(out1[:, 1:, :].astype(np.int16) - out1[:, :-1, :].astype(np.int16)).max())
            assert horiz_edge > 150, f"expected crisp cel-shaded edges, got max adjacent diff={horiz_edge}"

            if prev_buf is not None:
                assert not np.array_equal(prev_buf, out1), "consecutive demo frames must animate"
            prev_buf = out1

            # Tight parity vs reference formula (allow <= 1.0 u8 MAE for exact boundary float rounding)
            ref = _reference_demo_frame(idx, h, w, fps=24.0)
            mae = float(np.abs(out1.astype(np.float32) - ref.astype(np.float32)).mean())
            assert mae < 1.0, f"C aniterm_generate_demo_frame diverged from reference at idx={idx}: MAE={mae:.4f}"
