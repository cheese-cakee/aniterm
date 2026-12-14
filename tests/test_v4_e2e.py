"""End-to-end tests for v4 features & Track-0 P0/P1 bugfixes."""

import http.client
import io
import os
from pathlib import Path
import urllib.error

import numpy as np
import pytest
import torch

from aniterm.ansi import DiffWriter, PyDiffWriter, tables_for_net, to_ansi_diff
from aniterm.audio import can_play_audio_auto, c_audio_available
from aniterm.cells import Cells, render
from aniterm.config import PRESETS, get_resume_entry, load_config, save_watch_position
from aniterm.controls import parse_key_bytes
from aniterm.export import save_snapshot
from aniterm.glyphs import ALPHA_MASKS, CHARS, GLYPH_TIERS, apply_glyph_tier, detect_glyph_tier
from aniterm.net import GlyphNetV3, NetRenderer, subset_net
from aniterm.play import LEAVE
from aniterm.soft_render import glyph_colours_chosen, glyph_solve, glyph_solve_errors_only, to_blocks
from aniterm.sources import (
    build_ffmpeg_header_args,
    expand_inputs,
    ffmpeg_input_spec,
    parse_header_list,
    translate_mpv_args,
)
from aniterm.subtitles import format_subtitle_overlay, parse_subtitle_text
from aniterm.weights import clean_cache, fetch_asset, resolve_net_path


def test_zero_tofu_glyph_tiers_exact_codepoints():
    # blocks MUST be 16 pure BMP codepoints (zero U+1FB00 sextants or U+1CD00 octants!)
    blk_chars = [CHARS[i] for i in GLYPH_TIERS["blocks"]]
    assert len(blk_chars) == 16
    assert all(ord(c) < 0x10000 for c in blk_chars), f"Non-BMP leaked into blocks: {blk_chars}"
    assert " " in blk_chars and "▀" in blk_chars and "█" in blk_chars

    # octants (306) must exclude Kitty seam glyphs U+1CEA8 / U+1CEAB and non-octant U+1CC21+
    oct_chars = [CHARS[i] for i in GLYPH_TIERS["octants"]]
    assert len(oct_chars) == 306
    assert "\U0001cea8" not in oct_chars and "\U0001ceab" not in oct_chars


def test_detect_glyph_tier_env_matrix(monkeypatch):
    monkeypatch.setattr("aniterm.glyphs._has_full_u16_font", lambda: False)
    assert detect_glyph_tier({"WT_SESSION": "1"})[0] == "full"
    assert detect_glyph_tier({"GHOSTTY_RESOURCES_DIR": "/x"})[0] == "octants"
    assert detect_glyph_tier({"KITTY_WINDOW_ID": "1"})[0] == "octants"
    assert detect_glyph_tier({"WEZTERM_EXECUTABLE": "/bin/wezterm"})[0] == "sextants"
    assert detect_glyph_tier({"TERM_PROGRAM": "vscode"})[0] == "sextants"
    assert detect_glyph_tier({"TERM_PROGRAM": "Apple_Terminal"})[0] == "blocks"
    assert detect_glyph_tier({"ANITERM_GLYPHS": "octants"})[0] == "octants"


def test_subset_net_no_pua_tofu_and_runs_cleanly():
    net = GlyphNetV3(width=8, unet_width=8, pre_depth=1, unet_depth=1, post_depth=1, use_film=False).eval()
    for tier in ("blocks", "sextants", "octants"):
        sub, resolved, _ = apply_glyph_tier(net, tier)
        assert resolved == tier
        assert sub.n_glyphs == len(GLYPH_TIERS[tier])
        tables = tables_for_net(sub)
        assert tables is not None
        assert tables.n_glyphs == sub.n_glyphs
        # Must map to genuine Unicode characters, NEVER PUA U+E000..
        assert all(not (0xE000 <= ord(c) <= 0xF8FF) for c in tables.chars)
        nr = NetRenderer(sub, fast_fallback=True)
        frame = np.full((24, 18, 3), 120, dtype=np.uint8)
        cells = nr(frame)
        assert cells.glyph.shape == (2, 3) and int(cells.glyph.max()) < sub.n_glyphs


def test_gemm_errors_only_matches_glyph_solve_oracle():
    torch.manual_seed(7)
    img = torch.rand(1, 24, 36, 3, dtype=torch.float32)
    blocks = to_blocks(img)
    masks = torch.from_numpy(ALPHA_MASKS[:76].reshape(76, -1))
    fg_ref, bg_ref, err_ref = glyph_solve(blocks, masks)
    err_fast, cache = glyph_solve_errors_only(blocks, masks)
    assert torch.allclose(err_fast, err_ref, atol=1e-5, rtol=1e-4)
    chosen = err_fast.argmin(dim=-1)
    fg_c, bg_c = glyph_colours_chosen(cache, chosen)
    idx = chosen[..., None, None].expand(*chosen.shape, 1, 3)
    assert torch.allclose(fg_c, fg_ref.gather(3, idx)[..., 0, :], atol=1e-5)
    assert torch.allclose(bg_c, bg_ref.gather(3, idx)[..., 0, :], atol=1e-5)


def test_net_renderer_fast_fallback_matches_reference_and_auto_resets():
    torch.manual_seed(11)
    net = GlyphNetV3(width=8, unet_width=8, pre_depth=1, unet_depth=1, post_depth=1, use_film=False).eval()
    ref = NetRenderer(net, fast_fallback=False)
    fast = NetRenderer(net, fast_fallback=True)
    rng = np.random.default_rng(1)
    f1 = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    c_ref, c_fast = ref(f1), fast(f1)
    assert np.array_equal(c_ref.glyph, c_fast.glyph)
    assert np.abs(c_ref.fg.astype(int) - c_fast.fg.astype(int)).max() <= 1
    assert np.abs(c_ref.bg.astype(int) - c_fast.bg.astype(int)).max() <= 1
    # Auto-reset on frame resize without manual .reset()
    f2 = rng.integers(0, 256, size=(36, 30, 3), dtype=np.uint8)
    c2 = fast(f2)
    assert c2.glyph.shape == (3, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_renderer_resize_and_staging_ptr_guard():
    from aniterm.fast import GraphRenderer, cuda_kernels_compatible

    net = GlyphNetV3(width=8, unet_width=8, pre_depth=1, unet_depth=1, post_depth=1, use_film=False).cuda().eval()
    if not cuda_kernels_compatible()[0]:
        pytest.skip("CUDA kernels unavailable")
    gr = GraphRenderer(net, half=True)
    # A -> B -> A resize bounce (verifies staging_ptr guard & clean recapture)
    for shape in ((24, 24, 3), (36, 30, 3), (24, 24, 3)):
        img = np.full(shape, 90, dtype=np.uint8)
        out = gr(img)
        assert out.glyph.shape == (shape[0] // 12, shape[1] // 6)


def test_weights_sha_mismatch_falls_back_to_mirror_and_clean_preserves_dotfiles(tmp_path, monkeypatch):
    import hashlib
    import urllib.request

    good_bytes = b"good-checkpoint-bytes"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    monkeypatch.setitem(
        __import__("aniterm.weights").weights.ASSETS,
        "test-asset",
        ("test_asset.safetensors", good_sha, "test"),
    )

    calls = []

    class FakeResp(io.BytesIO):
        def __init__(self, data, clen=None):
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data) if clen is None else clen)}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=45):
        calls.append(req.full_url)
        if "primary.example" in req.full_url:
            return FakeResp(b"<html>captive portal</html>")  # bad SHA -> must fall back!
        return FakeResp(good_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    dst = fetch_asset(
        "test-asset",
        cache_root=tmp_path,
        base_url="https://primary.example",
        mirror_url="https://mirror.example",
        retries=1,
        quiet=True,
    )
    assert dst.read_bytes() == good_bytes
    assert any("primary.example" in u for u in calls) and any("mirror.example" in u for u in calls)

    # Unrelated user dotfile must NOT be deleted by clean_cache!
    dot = tmp_path / ".user_keep_me"
    dot.write_text("precious")
    removed, _ = clean_cache(cache_root=tmp_path)
    assert "test_asset.safetensors" in removed
    assert dot.is_file()

    # CWD directory named "v3.2" must NOT hijack preset lookup
    fake_dir = tmp_path / "v3.2"
    fake_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError):  # offline mode triggers preset fetch, not IsADirectoryError
        resolve_net_path("v3.2", cache_root=tmp_path / "empty_cache", offline=True)


def test_controls_ss3_alt_mouse_and_v4_keys():
    # F1-F4, Home/End, Alt+x, truncated CSI must NEVER emit "quit"
    assert parse_key_bytes(b"\x1bOP\x1bOQ\x1bOR\x1bOS\x1bOH\x1bOF\x1bx") == []
    assert parse_key_bytes(b"\x1b[") == []
    assert parse_key_bytes(b"\x1b") == ["quit"]
    assert parse_key_bytes(b"\x1bOC\x1bOD\x1bOA\x1bOB") == ["seek_fwd_5", "seek_back_5", "seek_fwd_60", "seek_back_60"]
    assert parse_key_bytes(b"90vj#<>lAS") == [
        "vol_down", "vol_up", "sub_toggle", "sub_cycle", "audio_cycle",
        "prev_track", "next_track", "loop_toggle", "ab_toggle", "screenshot",
    ]
    assert parse_key_bytes(b"\x1b[<0;42;30M") == [("mouse_click", 42, 30)]
    assert parse_key_bytes(b"\x1b[<64;10;10M\x1b[<65;10;10M") == ["seek_fwd_5", "seek_back_5"]


def test_sources_filenames_playlists_and_ani_cli_mpv_compat(tmp_path):
    assert ffmpeg_input_spec("Re:Zero.mp4") == "file:Re:Zero.mp4"
    assert ffmpeg_input_spec("-ep01.mp4") == "file:-ep01.mp4"
    assert ffmpeg_input_spec("https://example.com/a.m3u8") == "https://example.com/a.m3u8"
    assert ffmpeg_input_spec("pipe:0") == "pipe:0"

    # Natural-sorted directory expansion
    for name in ("ep10.mp4", "ep2.mp4", "ep1.mkv", "notes.txt"):
        (tmp_path / name).write_bytes(b"0")
    expanded = [Path(p).name for p in expand_inputs([str(tmp_path)])]
    assert expanded == ["ep1.mkv", "ep2.mp4", "ep10.mp4"]

    # ani-cli mpv flag translation
    argv = translate_mpv_args([
        "--referrer=https://site.example/",
        "--http-header-fields=Origin: https://site.example",
        "--force-media-title=Episode 1",
        "--sub-file=https://site.example/en.vtt",
        "--demuxer-lavf-format=hls",
        "https://cdn.example/master.m3u8",
    ])
    assert "--referrer" in argv and "--header" in argv and "--title" in argv and "--sub-file" in argv
    assert "--demuxer-lavf-format=hls" not in argv
    assert argv[-1] == "https://cdn.example/master.m3u8"

    hdrs = parse_header_list(["Origin: https://a.test"], referrer="https://ref.test")
    hargs = build_ffmpeg_header_args(hdrs, is_network=True)
    assert "-reconnect" in hargs and "-headers" in hargs
    assert "Referer: https://ref.test\r\n" in hargs[hargs.index("-headers") + 1]


def test_native_utf8_subtitles_and_row_invalidation():
    srt = "1\n00:00:01,000 --> 00:00:04,500\n<i>Bankai!</i>\nSecond line\n"
    cues = parse_subtitle_text(srt)
    assert len(cues) == 1 and cues[0].italic is True
    overlay, rows = format_subtitle_overlay(cues, 2.0, term_rows=40, term_cols=100, grid_top=0, grid_rows=38)
    assert b"Bankai!" in overlay and len(rows) == 2

    # Verify DiffWriter.invalidate_rows cleanly marks only target rows dirty
    r_fd, w_fd = os.pipe()
    try:
        dw = DiffWriter(w_fd, 4, 6)
        c = Cells(np.zeros((4, 6), np.int64), np.full((4, 6, 3), 200, np.uint8), np.full((4, 6, 3), 10, np.uint8))
        dw.write(c)
        dw.invalidate_rows({2})
        assert (dw.prev[0][2] == -1).all() and (dw.prev[0][0] == 0).all()
        sz = dw.write(c, overlay=b"\x1b[4;1Hhi")
        assert sz > 0
    finally:
        os.close(w_fd)
        os.close(r_fd)


def test_leave_sequence_audio_ssh_guard_and_watch_history(tmp_path, monkeypatch):
    assert LEAVE.startswith(b"\x1b[?2026l")
    assert c_audio_available() is True
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 1234 5.6.7.8 22")
    assert can_play_audio_auto() is False

    save_watch_position("/tmp/ep1.mp4", 123.4, duration_s=1400.0, title="Episode 1", cache_root=tmp_path)
    ent = get_resume_entry(cache_root=tmp_path)
    assert ent is not None and ent["pos_s"] == 123.4 and ent["title"] == "Episode 1"
    # Reaching near EOF clears the resume entry
    save_watch_position("/tmp/ep1.mp4", 1396.0, duration_s=1400.0, title="Episode 1", cache_root=tmp_path)
    assert get_resume_entry("/tmp/ep1.mp4", cache_root=tmp_path) is None

    # Config TOML loading + presets
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('preset = "smooth"\nvolume = 85\n', encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg["preset"] == "smooth" and cfg["volume"] == 85 and "smooth" in PRESETS

    # Snapshot .ans + .png + PyDiffWriter fallback
    c = Cells(np.zeros((2, 4), np.int64), np.full((2, 4, 3), 180, np.uint8), np.full((2, 4, 3), 20, np.uint8))
    ans_p = save_snapshot(c, tmp_path / "snap.ans")
    png_p = save_snapshot(c, tmp_path / "snap.png")
    assert ans_p.is_file() and ans_p.stat().st_size > 10
    assert png_p.is_file() and png_p.stat().st_size > 50

    r_fd, w_fd = os.pipe()
    try:
        pw = PyDiffWriter(w_fd, 2, 4)
        assert pw.write(c) > 0
    finally:
        os.close(w_fd)
        os.close(r_fd)


def test_verify_regressions_weights_bench_mpv_config_cjk_cache(tmp_path, monkeypatch, capsys):
    from aniterm.cli import main as cli_main, main_mpv
    from aniterm.sources import prune_media_cache

    # 1. `aniterm weights list` & `aniterm weights dir` positional subcommands work
    assert cli_main(["weights", "dir"]) == 0
    assert cli_main(["weights", "list"]) == 0
    out_w = capsys.readouterr().out
    assert "v3.2" in out_w

    # 2. `aniterm bench --help` does not raise TypeError
    with pytest.raises(SystemExit) as exc:
        cli_main(["bench", "--help"])
    assert exc.value.code == 0

    # 3. `aniterm-mpv --version` works cleanly + space-separated --force-media-title
    from aniterm._constants import __version__
    assert main_mpv(["--version"]) == 0
    assert __version__ in capsys.readouterr().out
    argv = translate_mpv_args(["--force-media-title", "Ep 1", "--start", "12.5", "https://ex.test/v.m3u8"])
    assert argv == ["--title", "Ep 1", "--start", "12.5", "https://ex.test/v.m3u8"]

    # 4. Commas inside HTTP header values are preserved
    hdrs = parse_header_list(["User-Agent: Mozilla/5.0 (KHTML, like Gecko) Chrome/120"])
    assert hdrs["User-Agent"] == "Mozilla/5.0 (KHTML, like Gecko) Chrome/120"

    # 5. Malformed config.toml never crashes CLI
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('preset = "ultra"\nvolume = "loud"\ntolerance = 9999\n', encoding="utf-8")
    assert load_config(bad_cfg) == {}

    # 6. Space-free CJK subtitles wrap cleanly within max_cols
    cues = parse_subtitle_text("1\n00:00:01,000 --> 00:00:05,000\n" + ("呪術廻戦" * 20) + "\n")
    overlay, rows = format_subtitle_overlay(cues, 2.0, term_rows=30, term_cols=40, grid_top=0, grid_rows=28)
    assert overlay and len(rows) >= 2

    # 7. prune_media_cache never deletes excluded freshly downloaded file
    mdir = tmp_path / "media"
    mdir.mkdir(parents=True)
    big = mdir / "fresh.mkv"
    big.write_bytes(b"X" * 2048)
    prune_media_cache(cache_root=tmp_path, max_bytes=1024, exclude=big)
    assert big.is_file()


def test_detect_wt_glyph_tier_reads_settings_json(tmp_path):
    """Windows Terminal auto-detection inspects settings.json (JSONC) so non-U16 fonts never emit tofu diamonds."""
    import json
    from aniterm.setup_wt import ANITERM_WT_GUID

    settings = (
        tmp_path
        / "Packages"
        / "Microsoft.WindowsTerminal_8wekyb3d8bbwe"
        / "LocalState"
        / "settings.json"
    )
    settings.parent.mkdir(parents=True)
    settings.write_text(
        """{
            // Windows Terminal JSONC comment with https://example.com URL
            "profiles": {
                "defaults": {
                    "font": {
                        "face": "SF Mono, JetBrainsMono Nerd Font Mono",
                        "builtinGlyphs": true,
                    },
                },
                "list": [
                    {"guid": "{11111111-1111-1111-1111-111111111111}", "name": "PowerShell"},
                    {
                        "guid": "{22222222-2222-2222-2222-222222222222}",
                        "name": "CascadiaTab",
                        "font": {"face": "Cascadia Mono", "size": 6},
                    },
                    {
                        "guid": "{33333333-3333-3333-3333-333333333333}",
                        "name": "NoBuiltin",
                        "font": {"face": "Consolas", "builtinGlyphs": false},
                    },
                ],
            },
        }""",
        encoding="utf-8",
    )
    base_env = {"WT_SESSION": "sess-1", "LOCALAPPDATA": str(tmp_path)}

    # Default non-U16 font with builtinGlyphs=true -> sextants (zero tofu)
    tier, reason = detect_glyph_tier({**base_env, "WT_PROFILE_ID": "{11111111-1111-1111-1111-111111111111}"})
    assert tier == "sextants", (tier, reason)
    assert "SF Mono" in reason

    # Profile explicitly using Cascadia Mono -> full (739)
    tier_c, _ = detect_glyph_tier({**base_env, "WT_PROFILE_ID": "{22222222-2222-2222-2222-222222222222}"})
    assert tier_c == "full"

    # Profile with builtinGlyphs=false and non-U16 font -> blocks (16)
    tier_b, _ = detect_glyph_tier({**base_env, "WT_PROFILE_ID": "{33333333-3333-3333-3333-333333333333}"})
    assert tier_b == "blocks"

    # In WT (`SettingsLoader::FinalizeLayering`), `profiles.defaults` overrides JSON fragments
    # unless `ANITERM_WT_GUID` explicitly declares its font in `profiles.list`.
    tier_a_clobbered, _ = detect_glyph_tier({**base_env, "WT_PROFILE_ID": ANITERM_WT_GUID})
    assert tier_a_clobbered == "sextants"

    settings.write_text(
        json.dumps({
            "profiles": {
                "defaults": {"font": {"face": "SF Mono, JetBrainsMono Nerd Font Mono", "builtinGlyphs": True}},
                "list": [
                    {
                        "guid": ANITERM_WT_GUID,
                        "name": "aniterm",
                        "source": "aniterm",
                        "font": {"face": "Cascadia Mono", "size": 6, "builtinGlyphs": True},
                    }
                ],
            }
        }),
        encoding="utf-8",
    )
    tier_a_explicit, _ = detect_glyph_tier({**base_env, "WT_PROFILE_ID": ANITERM_WT_GUID})
    assert tier_a_explicit == "full"

    # Empty defaults (stock WT = Cascadia Mono) -> full (739)
    settings.write_text('{"profiles": {"defaults": {}, "list": []}}', encoding="utf-8")
    tier_stock, _ = detect_glyph_tier(base_env)
    assert tier_stock == "full"
