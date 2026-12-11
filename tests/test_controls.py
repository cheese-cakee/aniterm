"""Tests for mpv-style terminal playback key parsing, TTY-safe KeyReader, and HUD formatting."""

import io

from aniterm.controls import KeyReader, format_hud_bytes, parse_key_bytes


def test_parse_key_bytes_mpv_controls():
    assert parse_key_bytes(b" ") == ["pause"]
    assert parse_key_bytes(b"p") == ["pause"]
    assert parse_key_bytes(b".") == ["step"]
    assert parse_key_bytes(b"\x1b[C\x1b[D") == ["seek_fwd_5", "seek_back_5"]
    assert parse_key_bytes(b"\x1b[1;2C\x1b[1;2D") == ["seek_fwd_1", "seek_back_1"]
    assert parse_key_bytes(b"\x1b[A\x1b[B") == ["seek_fwd_60", "seek_back_60"]
    assert parse_key_bytes(b"m+-kKi?q") == [
        "mute",
        "av_plus",
        "av_minus",
        "keep_plus",
        "keep_minus",
        "hud",
        "help",
        "quit",
    ]
    assert parse_key_bytes(b"\x1b") == ["quit"]
    assert parse_key_bytes(b"\x03") == ["quit"]


def test_key_reader_noop_on_non_tty():
    fake = io.StringIO("q")
    with KeyReader(stream=fake) as kr:
        assert kr.active is False
        assert kr.poll(0.0) == []


def test_format_hud_bytes_clamped_and_sync_ready():
    assert format_hud_bytes(40, 120, grid_rows=36, grid_cols=120) == b""
    hud = format_hud_bytes(
        40,
        90,
        grid_rows=36,
        grid_cols=120,
        media_pos_s=65.0,
        paused=True,
        muted=False,
        audio_enabled=True,
        keep_bias=2.5,
        av_offset_ms=-25.0,
        fps_val=24.0,
        render_ms_med=2.2,
        kb_med=177.0,
        show_hud=True,
    )
    s = hud.decode("utf-8")
    assert s.startswith("\x1b[40;1H\x1b[0;7m") and s.endswith("\x1b[0m")
    assert "PAUSED 01:05" in s and "keep=+2.5" in s

    hlp = format_hud_bytes(40, 120, grid_rows=36, grid_cols=120, show_help=True).decode("utf-8")
    assert "[Space] Pause" in hlp and "[<-/->] Seek" in hlp


def test_cpu_renderer_and_cuda_without_nvcc_fallback(monkeypatch):
    import numpy as np
    import torch
    from aniterm import infer as infer_mod
    from aniterm import play as play_mod
    from aniterm.net import GlyphNetV3

    # 1. Default `.safetensors` / preset path routes to zero-PyTorch NativeRenderer.
    native_calls = []

    class SpyNativeRenderer:
        def __init__(self, ckpt_path, *, glyph_tier="auto", lam=0.0, keep_bias=0.0, offline=False, **_kw):
            self.ckpt_path = ckpt_path
            self.glyph_tier = glyph_tier
            self.lam = float(lam)
            self.keep_bias = float(keep_bias)
            self.offline = bool(offline)
            native_calls.append((ckpt_path, glyph_tier, self.lam, self.keep_bias, self.offline))

        def set_keep_bias(self, val):
            self.keep_bias = float(val)

    monkeypatch.setattr(infer_mod, "NativeRenderer", SpyNativeRenderer)
    r_native = play_mod.make_renderer("v3.2", keep_bias=1.5, glyph_tier="blocks")
    assert isinstance(r_native, SpyNativeRenderer)
    assert native_calls == [("v3.2", "blocks", 0.0, 1.5, False)]
    r_native.set_keep_bias(3.5)
    assert r_native.keep_bias == 3.5

    # 2. Explicit PyTorch fallback (CpuRenderer + legacy `.pt` CUDA without compiled kernels -> TorchRendererAdapter).
    tiny = GlyphNetV3(width=8, unet_width=8, pre_depth=1, unet_depth=1, post_depth=1, use_film=False).eval()
    cpu_r = play_mod.CpuRenderer(tiny, keep_bias=0.5)
    cpu_r.set_keep_bias(3.0)
    assert cpu_r.keep_bias == 3.0 and cpu_r.net_renderer.keep_bias == 3.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(play_mod, "cuda_kernels_built", lambda: False)
    monkeypatch.setattr(play_mod, "load_net", lambda *a, **k: tiny)
    r = play_mod.make_renderer("legacy.pt", keep_bias=1.5)
    assert isinstance(r, play_mod.TorchRendererAdapter)
    buf = r.staging_buffer((24, 18, 3))
    buf.copy_(torch.from_numpy(np.zeros((24, 18, 3), dtype=np.uint8)))
    cells = r.render_staged()
    assert cells.glyph.shape == (2, 3)
    r.set_keep_bias(4.0)
    assert r.net_renderer.keep_bias == 4.0


def test_bench_load_frames_falls_back_to_procedural(monkeypatch):
    from aniterm import bench as bench_mod

    monkeypatch.setattr(bench_mod, "load_frames", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no sol")))
    frames = bench_mod.load_bench_frames(16, 8, 4)
    assert frames.shape == (4, 96, 96, 3) and frames.dtype.name == "uint8"
