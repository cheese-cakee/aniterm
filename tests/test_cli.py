"""Tests for unified CLI dispatch, lazy torch startup, ui colors, doctor, setup WT fragments, and procedural demo."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from aniterm.cli import completion_script, main as cli_main, normalize_argv
from aniterm.demo import generate_demo_frame
from aniterm.doctor import render_font_swatch, run_doctor
from aniterm.setup_wt import ANITERM_WT_GUID, build_wt_fragment, install_wt_fragment
from aniterm.ui import format_wordmark, use_color


def test_cli_help_does_not_import_torch():
    """Verify `aniterm --help` stays torch-free and finishes fast without loading PyTorch."""
    code = (
        "import sys; from aniterm.cli import main; "
        "rc = main(['--help']); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, 'torch must NOT be eagerly imported for --help'"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "aniterm" in r.stdout and "doctor" in r.stdout and "demo" in r.stdout


def test_normalize_argv_default_dispatch_and_double_dash():
    assert normalize_argv([]) == []
    assert normalize_argv(["--help"]) == ["--help"]
    assert normalize_argv(["-V"]) == ["-V"]
    assert normalize_argv(["doctor", "--json"]) == ["doctor", "--json"]
    assert normalize_argv(["video.mp4", "--audio"]) == ["play", "video.mp4", "--audio"]
    assert normalize_argv(["--", "-weird.mp4"]) == ["play", "--", "-weird.mp4"]


def test_cli_typo_suggestion_on_unknown_subcommand(capsys):
    rc = cli_main(["doctro"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "doctor" in err


def test_color_precedence_no_color_and_force_color(monkeypatch):
    class FakeTTY:
        def isatty(self):
            return True

    class FakePipe:
        def isatty(self):
            return False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert use_color("auto", FakeTTY()) is True
    assert use_color("auto", FakePipe()) is False

    # Empty NO_COLOR="" is ignored per no-color.org; non-empty disables color.
    monkeypatch.setenv("NO_COLOR", "")
    assert use_color("auto", FakeTTY()) is True
    monkeypatch.setenv("NO_COLOR", "1")
    assert use_color("auto", FakeTTY()) is False
    assert use_color("always", FakeTTY()) is True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert use_color("auto", FakePipe()) is True
    assert use_color("never", FakeTTY()) is False


def test_wordmark_degrades_without_color():
    out = format_wordmark("0.3.2", color_mode="never")
    assert "\x1b[" not in out
    assert "aniterm" in out


def test_wordmark_all_maroon_tiers(monkeypatch):
    import os
    from aniterm.ui import WORDMARK_LINES

    class FakeTTY:
        def isatty(self):
            return True

    def _clear_term_env():
        for key in (
            "COLORTERM",
            "WT_SESSION",
            "GHOSTTY_RESOURCES_DIR",
            "KITTY_WINDOW_ID",
            "WEZTERM_EXECUTABLE",
            "TERM_PROGRAM",
            "TERM",
            "NO_COLOR",
            "FORCE_COLOR",
        ):
            monkeypatch.delenv(key, raising=False)

    def _set_cols(cols):
        monkeypatch.setattr(
            "aniterm.ui.shutil.get_terminal_size",
            lambda fallback=(80, 24): os.terminal_size((cols, 24)),
        )

    old_rainbow = ("\x1b[1;35m", "\x1b[1;33m", "\x1b[1;36m", "\x1b[1;34m")

    # 1. Truecolor tier (cols=100): all 5 rows carry 24-bit maroon; no old rainbow codes.
    _clear_term_env()
    monkeypatch.setenv("COLORTERM", "truecolor")
    _set_cols(100)
    out_tc = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    rows_tc = out_tc.splitlines()
    assert len(rows_tc) == len(WORDMARK_LINES) + 1
    for row, expected_art in zip(rows_tc[: len(WORDMARK_LINES)], WORDMARK_LINES):
        assert "\x1b[38;2;176;28;51m" in row
        assert expected_art in row
    for bad in old_rainbow:
        assert bad not in out_tc

    # 2. 256-color tier (Apple_Terminal + xterm-256color, no COLORTERM/WT_SESSION).
    _clear_term_env()
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    monkeypatch.setenv("TERM", "xterm-256color")
    _set_cols(100)
    out_256 = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    rows_256 = out_256.splitlines()
    assert len(rows_256) == len(WORDMARK_LINES) + 1
    for row, expected_art in zip(rows_256[: len(WORDMARK_LINES)], WORDMARK_LINES):
        assert "\x1b[38;5;124m" in row
        assert expected_art in row
    assert "38;2;" not in out_256
    for bad in old_rainbow:
        assert bad not in out_256

    # 3. 16-color tier (TERM=xterm, no COLORTERM/WT_SESSION/TERM_PROGRAM).
    _clear_term_env()
    monkeypatch.setenv("TERM", "xterm")
    _set_cols(100)
    out_16 = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    rows_16 = out_16.splitlines()
    assert len(rows_16) == len(WORDMARK_LINES) + 1
    for row, expected_art in zip(rows_16[: len(WORDMARK_LINES)], WORDMARK_LINES):
        assert "\x1b[31m" in row
        assert expected_art in row
    assert "\x1b[1;31m" not in out_16
    assert "38;2;" not in out_16
    assert "38;5;" not in out_16

    # 4. Narrow terminal (cols=60): single-line maroon across all color tiers.
    _set_cols(60)
    _clear_term_env()
    monkeypatch.setenv("COLORTERM", "truecolor")
    out_narrow_tc = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    assert len(out_narrow_tc.splitlines()) == 1
    assert "\x1b[38;2;176;28;51m" in out_narrow_tc and "aniterm" in out_narrow_tc

    _clear_term_env()
    monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
    monkeypatch.setenv("TERM", "xterm-256color")
    out_narrow_256 = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    assert len(out_narrow_256.splitlines()) == 1
    assert "\x1b[38;5;124m" in out_narrow_256 and "38;2;" not in out_narrow_256

    _clear_term_env()
    monkeypatch.setenv("TERM", "xterm")
    out_narrow_16 = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    assert len(out_narrow_16.splitlines()) == 1
    assert "\x1b[31maniterm\x1b[0m" in out_narrow_16
    assert "\x1b[1;31m" not in out_narrow_16

    # 5. color_mode="never" and NO_COLOR=1 emit zero ANSI escapes.
    _clear_term_env()
    monkeypatch.setenv("COLORTERM", "truecolor")
    _set_cols(100)
    out_never = format_wordmark("0.6.1", color_mode="never", stream=FakeTTY())
    assert "\x1b[" not in out_never and "aniterm" in out_never

    monkeypatch.setenv("NO_COLOR", "1")
    out_no_color = format_wordmark("0.6.1", color_mode="auto", stream=FakeTTY())
    assert "\x1b[" not in out_no_color and "aniterm" in out_no_color


def test_doctor_json_and_swatch(capsys):
    rc = run_doctor(version="0.3.2", as_json=True, show_swatch=False)
    assert rc in (0, 1, 2)
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "0.3.2"
    check_names = {c["check"] for c in data["checks"]}
    assert {"python", "c_libs", "cuda", "ffmpeg", "truecolor", "utf8", "grid", "weights"} <= check_names

    swatch = render_font_swatch(color_mode="never")
    assert "Octants" in swatch and "Wedges" in swatch and "Sextants" in swatch


def test_wt_fragment_schema_and_atomic_install(tmp_path):
    frag = build_wt_fragment(vq1024=True, distro="Ubuntu", font_size=6)
    assert isinstance(frag["profiles"], list) and len(frag["profiles"]) == 1
    prof = frag["profiles"][0]
    assert prof["guid"] == ANITERM_WT_GUID and prof["guid"].startswith("{") and prof["guid"].endswith("}")
    assert prof["name"] == "aniterm"
    assert prof["font"]["face"] == "Cascadia Mono, Aniterm VQ1024"
    # Microsoft Terminal CSSLengthPercentage requires strings, never numeric floats.
    assert isinstance(prof["font"]["cellWidth"], str) and prof["font"]["cellWidth"] == "0.6"
    assert isinstance(prof["font"]["cellHeight"], str) and prof["font"]["cellHeight"] == "1.2"
    assert prof["font"]["builtinGlyphs"] is True
    assert prof["padding"] == "8, 2, 8, 2"

    dst = tmp_path / "Fragments" / "aniterm" / "profile.json"
    out = install_wt_fragment(dst, frag)
    assert out == dst and dst.is_file()
    assert json.loads(dst.read_text()) == frag


def test_demo_frame_generator_and_completions():
    f0 = generate_demo_frame(0, 120, 180)
    f5 = generate_demo_frame(5, 120, 180)
    assert f0.shape == (120, 180, 3) and f0.dtype.name == "uint8"
    assert not (f0 == f5).all()

    for sh in ("bash", "zsh", "fish", "powershell"):
        txt = completion_script(sh)
        assert "aniterm" in txt


def test_brand_svg_banners_obey_github_hf_rules():
    root = Path(__file__).resolve().parent.parent / "docs" / "media"
    for name in ("banner-dark.svg", "banner-light.svg"):
        p = root / name
        txt = p.read_text(encoding="utf-8")
        el = ET.fromstring(txt)
        assert el.attrib.get("viewBox") == "0 0 520 96"
        assert el.attrib.get("width") == "520" and el.attrib.get("height") == "96"
        assert "<text" not in txt and "<style" not in txt and "<foreignObject" not in txt


def test_package_data_includes_mosaic_masks_and_version_matches():
    import aniterm
    from aniterm.cli import get_version
    import tomllib

    root = Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = cfg["tool"]["setuptools"]["package-data"]["aniterm"]
    assert "mosaic_masks.npz" in pkg_data
    assert aniterm.__version__ == cfg["project"]["version"] == get_version()


def test_public_files_contain_no_private_titles_or_hardcoded_user_paths():
    root = Path(__file__).resolve().parent.parent
    for rel in ("clips.json", "tools/eval_v3.py", "README.md", "tools/build_brand_assets.py"):
        txt = (root / rel).read_text(encoding="utf-8").lower()
        for bad in ("data/private/", "/mnt/c/users/lenovo"):
            assert bad not in txt, f"{rel} leaked {bad!r}"


def test_build_vq_font_accepts_npz_and_npy(tmp_path):
    import numpy as np

    masks = np.zeros((4, 12, 6), dtype=np.float32)
    masks[1, :6, :] = 1.0
    masks[2, :, :3] = 1.0
    masks[3, :, :] = 0.5
    npz_path = tmp_path / "codebook.npz"
    np.savez(npz_path, masks=masks)
    out_ttf = tmp_path / "out.ttf"
    r = subprocess.run(
        [sys.executable, "tools/build_vq_font.py", "--masks", str(npz_path), "--out", str(out_ttf)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_ttf.is_file() and "4 glyphs" in r.stdout


def test_demo_keep_bias_and_cuda_without_nvcc_fallback(monkeypatch, tmp_path):
    import torch
    from aniterm import demo as demo_mod
    from aniterm import infer as infer_mod
    from aniterm import play as play_mod
    from aniterm.net import GlyphNetV3

    class DummyWriter:
        def write(self, cells):
            return 42

    monkeypatch.setattr(play_mod, "make_diff_writer", lambda *a, **k: DummyWriter())
    monkeypatch.setattr(play_mod, "write_all", lambda *a, **k: None)
    monkeypatch.setattr(sys.stdout, "fileno", lambda: 1)

    # 1. Default `.safetensors` preset (`v3.2`) uses NativeRenderer and forwards keep_bias.
    native_keep = []

    class SpyNativeRenderer:
        def __init__(self, ckpt_path, *, glyph_tier="auto", lam=0.0, keep_bias=0.0, offline=False, **_kw):
            self.glyph_tier = glyph_tier
            self.backend = "cpu-test"
            native_keep.append(float(keep_bias))

        def __call__(self, frame):
            return "cells"

        def reset(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(infer_mod, "NativeRenderer", SpyNativeRenderer)
    rc_native = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0, keep_bias=2.5, synthetic=True)
    assert rc_native == 0 and native_keep == [2.5]

    # 2. Explicit legacy `.pt` fallback on CUDA without compiled kernels routes to TorchRendererAdapter.
    tiny = GlyphNetV3(width=8, unet_width=8, pre_depth=1, unet_depth=1, post_depth=1, use_film=False).eval()
    torch_keep = []

    class SpyTorchAdapter:
        def __init__(self, net, lam=0.0, keep_bias=0.0, fast_fallback=True):
            self.net = net
            torch_keep.append(float(keep_bias))

        def __call__(self, frame):
            return "cells"

        def reset(self):
            pass

    monkeypatch.setattr(play_mod, "load_net", lambda *a, **k: tiny)
    monkeypatch.setattr(play_mod, "TorchRendererAdapter", SpyTorchAdapter)
    monkeypatch.setattr(play_mod, "cuda_kernels_built", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    rc_torch = demo_mod.run_demo(net_spec="legacy.pt", duration=0.05, fps=24.0, keep_bias=2.5, synthetic=True)
    assert rc_torch == 0 and torch_keep == [2.5]


def test_demo_default_uses_official_jjk_specialz_url(monkeypatch, tmp_path):
    from aniterm import demo as demo_mod
    from aniterm import play as play_mod
    from aniterm.sources import MediaSource

    seen_urls = []
    played = []

    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "aniterm.sources.resolve_source",
        lambda spec, **kw: (seen_urls.append(spec), MediaSource(video_url=str(tmp_path / "op.mkv"), title=kw.get("title", "op")))[1],
    )
    monkeypatch.setattr(
        "aniterm.subtitles.probe_media_info",
        lambda url, **kw: {"fps": 23.976, "aspect": 16.0 / 9.0, "duration": 90.0, "audio_tracks": [], "subtitle_tracks": []},
    )
    monkeypatch.setattr(
        play_mod,
        "play",
        lambda ns, rows, cols, top, left, fps, aspect=None, source=None, media_info=None: played.append((ns, rows, cols, source, media_info)),
    )

    rc = demo_mod.run_demo(net_spec="v3.2", duration=5.0)
    assert rc == 0
    assert seen_urls == [demo_mod.DEMO_URL]
    assert "5yb2N3pnztU" in demo_mod.DEMO_URL
    assert len(played) == 1 and played[0][3].title == demo_mod.DEMO_TITLE and played[0][4]["duration"] == 90.0


def test_interactive_hub_respects_config_check_updates_false(monkeypatch, tmp_path, capsys):
    """Verify `_interactive_launcher._print_hub()` passes `cfg=load_config()` to `get_update_notice`."""
    import builtins
    import time
    from aniterm import cli as cli_mod
    from aniterm import update as update_mod

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("check_updates = false\n", encoding="utf-8")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    monkeypatch.setenv("ANITERM_CONFIG", str(cfg_file))
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(cache_root))
    for key in (
        "ANITERM_OFFLINE",
        "ANITERM_NO_UPDATE_CHECK",
        "NO_UPDATE_NOTIFIER",
        "CI",
        "GITHUB_ACTIONS",
        "GITLAB_CI",
        "BUILDKITE",
        "TF_BUILD",
    ):
        monkeypatch.delenv(key, raising=False)

    # Seed a fresh cached newer version so the notice WOULD print if check_updates were not false.
    assert update_mod.write_update_cache(
        {
            "checked_at": time.time(),
            "latest_version": "9.9.9",
            "source": "pypi",
            "release_url": "https://pypi.org/project/aniterm/9.9.9/",
            "ttl_seconds": 86400,
        },
        cache_root=cache_root,
    )

    monkeypatch.setattr(update_mod, "_is_tty", lambda _stream: True)
    monkeypatch.setattr(
        update_mod,
        "_spawn_background_refresh",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("background refresh must not run")),
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "q")

    seen_cfgs = []
    real_get_update_notice = update_mod.get_update_notice

    def _spy_get_update_notice(**kw):
        seen_cfgs.append(kw.get("cfg"))
        return real_get_update_notice(**kw)

    monkeypatch.setattr(update_mod, "get_update_notice", _spy_get_update_notice)

    rc = cli_mod._interactive_launcher("0.6.1", color_mode="never")
    out = capsys.readouterr().out
    assert rc == 0
    assert seen_cfgs == [{"check_updates": False}]
    assert "Update available" not in out

    # Sanity check: with `check_updates = true`, the exact same cached version DOES print the notice.
    cfg_file.write_text("check_updates = true\n", encoding="utf-8")
    seen_cfgs.clear()
    rc2 = cli_mod._interactive_launcher("0.6.1", color_mode="never")
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert seen_cfgs == [{"check_updates": True}]
    assert "Update available: v0.6.1 -> v9.9.9" in out2


def test_hub_parse_line_mixed_posix_escapes_and_windows_paths():
    """Mixed POSIX `\\ ` escaped spaces and Windows paths on POSIX must preserve both cleanly."""
    from aniterm.cli import _hub_parse_line

    assert _hub_parse_line(r'export /home/u/My\ Folder/ep1.mp4 -o "C:\Users\lenovo\out.mp4"') == [
        "export",
        "/home/u/My Folder/ep1.mp4",
        "-o",
        r"C:\Users\lenovo\out.mp4",
    ]
    assert _hub_parse_line(r"C:\Users\lenovo\ep1.mp4 --sub-file /home/u/My\ Subs/ep1.ass") == [
        r"C:\Users\lenovo\ep1.mp4",
        "--sub-file",
        "/home/u/My Subs/ep1.ass",
    ]
    assert _hub_parse_line(r"play /home/u/My\ Folder/ep1.mp4 C:\Users\lenovo\ep2.mp4") == [
        "play",
        "/home/u/My Folder/ep1.mp4",
        r"C:\Users\lenovo\ep2.mp4",
    ]
    assert _hub_parse_line(r"play C:\Users\lenovo\ep1.mp4 /home/u/dir\ ") == [
        "play",
        r"C:\Users\lenovo\ep1.mp4",
        "/home/u/dir ",
    ]
    assert _hub_parse_line(r"play C:\Users\lenovo\ep1.mp4 /home/u/dir\    ") == [
        "play",
        r"C:\Users\lenovo\ep1.mp4",
        "/home/u/dir ",
    ]
    assert _hub_parse_line(r"C:\Users\My Dir\clip.mp4 --sub-file=/home/u/My\ Subs/ep1.ass") == [
        r"C:\Users\My Dir\clip.mp4",
        "--sub-file=/home/u/My Subs/ep1.ass",
    ]
    assert _hub_parse_line(r'export /home/u/\[SubsPlease\]\ O\'Connor/ep\ 01.mkv -o "C:\Users\lenovo\out.mp4"') == [
        "export",
        "/home/u/[SubsPlease] O'Connor/ep 01.mkv",
        "-o",
        r"C:\Users\lenovo\out.mp4",
    ]
    # Windows paths with literal trailing backslashes + trailing whitespace must NOT gain a trailing space.
    assert _hub_parse_line(r"C:\Users\lenovo\Downloads\   ") == ["C:\\Users\\lenovo\\Downloads\\"]
    assert _hub_parse_line(r"C:\Users\My Dir\Downloads\   ") == ["C:\\Users\\My Dir\\Downloads\\"]
    # Existing Windows cases remain intact.
    assert _hub_parse_line(r'"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"') == [
        r"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"
    ]
    assert _hub_parse_line(r"C:\Users\My Dir\clip.mp4 --no-audio") == [
        r"C:\Users\My Dir\clip.mp4",
        "--no-audio",
    ]
    assert _hub_parse_line(r'"C:\Users\lenovo\Downloads\" --loop') == [
        "C:\\Users\\lenovo\\Downloads\\",
        "--loop",
    ]
    assert _hub_parse_line(r"\\wsl.localhost\Ubuntu\home\u\v.mp4 /home/u/My\ Folder/ep2.mp4") == [
        r"\\wsl.localhost\Ubuntu\home\u\v.mp4",
        "/home/u/My Folder/ep2.mp4",
    ]


def test_hub_parse_line_powershell_single_quotes_without_backslashes():
    """PowerShell `& '...'` doubled-apostrophe escaping must work even with slash/POSIX/URI paths."""
    from aniterm.cli import _hub_parse_line

    assert _hub_parse_line("& 'C:/Users/O''Connor/ep.mp4' --no-audio") == [
        "C:/Users/O'Connor/ep.mp4",
        "--no-audio",
    ]
    assert _hub_parse_line("& '/home/u/O''Connor/ep.mp4'") == [
        "/home/u/O'Connor/ep.mp4",
    ]
    assert _hub_parse_line("& 'file:///C:/Users/O''Connor/ep.mp4'") == [
        "file:///C:/Users/O'Connor/ep.mp4",
    ]
    assert _hub_parse_line("& 'C:\\Users\\O''Connor\\ep.mp4' --loop") == [
        "C:\\Users\\O'Connor\\ep.mp4",
        "--loop",
    ]
    assert _hub_parse_line(r"& 'C:/Users/O''Connor/ep.mp4' --sub-file /home/u/My\ Subs/ep1.ass") == [
        "C:/Users/O'Connor/ep.mp4",
        "--sub-file",
        "/home/u/My Subs/ep1.ass",
    ]


def test_ui_shared_helpers_color_tiers_and_no_color(monkeypatch):
    """Verify ui.py shared helpers respect truecolor/256/16 tiers and emit zero ANSI under NO_COLOR."""
    from aniterm.ui import (
        Style,
        accent,
        bold,
        dim,
        format_bytes,
        format_duration,
        kv_row,
        rule,
        section_header,
    )

    class FakeTTY:
        encoding = "utf-8"

        def isatty(self):
            return True

    def _clear():
        for k in (
            "COLORTERM",
            "WT_SESSION",
            "GHOSTTY_RESOURCES_DIR",
            "KITTY_WINDOW_ID",
            "WEZTERM_EXECUTABLE",
            "TERM_PROGRAM",
            "TERM",
            "NO_COLOR",
            "FORCE_COLOR",
        ):
            monkeypatch.delenv(k, raising=False)

    # Truecolor maroon (#B01C33)
    _clear()
    monkeypatch.setenv("COLORTERM", "truecolor")
    tty = FakeTTY()
    assert "\x1b[38;2;176;28;51m" in accent("hi", stream=tty)
    hdr = section_header("Commands", "10 available", stream=tty)
    assert "\x1b[38;2;176;28;51m" in hdr and "Commands" in hdr and "10 available" in hdr
    row = kv_row("Cache", "/tmp/x", width=8, stream=tty)
    assert "Cache" in row and "/tmp/x" in row
    assert "─" in rule(12, stream=tty)
    assert "\x1b[1m" in bold("x", stream=tty)
    assert "\x1b[90m" in dim("x", stream=tty)

    # 256-color fallback
    _clear()
    monkeypatch.setenv("TERM", "xterm-256color")
    assert "\x1b[38;5;124m" in accent("hi", stream=tty)
    assert "38;2;" not in accent("hi", stream=tty)

    # 16-color fallback (never 1;31 bright red)
    _clear()
    monkeypatch.setenv("TERM", "xterm")
    st16 = Style(True, stream=tty)
    assert st16.accent("hi") == "\x1b[31mhi\x1b[0m"
    assert st16.accent_bold("hi") == "\x1b[31mhi\x1b[0m"
    assert "\x1b[1;31m" not in st16.accent_bold("hi")

    # NO_COLOR disables all ANSI escapes
    _clear()
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setenv("NO_COLOR", "1")
    for s in (
        accent("hi", stream=tty),
        bold("hi", stream=tty),
        dim("hi", stream=tty),
        section_header("Commands", "sub", stream=tty),
        kv_row("Cache", "/tmp/x", stream=tty),
        rule(10, stream=tty),
    ):
        assert "\x1b[" not in s

    # Formatting helpers
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KiB"
    assert format_bytes(5 * 1024 * 1024) == "5.00 MiB"
    assert format_duration(65) == "1:05"
    assert format_duration(3661) == "1:01:01"


def test_hub_recognizes_version_and_all_commands(monkeypatch, tmp_path, capsys):
    """Typing version/-V/--version and every hub shortcut/subcommand must work cleanly without 'Video file not found'."""
    import builtins
    from aniterm import cli as cli_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ANITERM_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ANITERM_NO_UPDATE_CHECK", "1")
    (tmp_path / "ep01.mp4").write_bytes(b"0" * 2048)

    dispatched = []
    orig_main = cli_mod.main

    def _spy_main(argv=None):
        dispatched.append(list(argv or []))
        return 0

    monkeypatch.setattr(cli_mod, "main", _spy_main)
    inputs = iter([
        "version",
        "-V",
        "--version",
        "VERSION",
        "help",
        "?",
        "h",
        "help doctor",
        "update --check",
        "upgrade --check",
        "Doctor --no-swatch",
        "bench",
        "history",
        "weights list",
        "setup",
        "export --help",
        "demo",
        "d",
        "c",
        "ls",
        "clear",
        "cls",
        "exit",
    ])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(inputs))
    try:
        rc = cli_mod._interactive_launcher("0.6.1", color_mode="never")
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)

    io_cap = capsys.readouterr()
    assert rc == 0
    assert "Video file not found" not in io_cap.out
    assert "Video file not found" not in io_cap.err
    assert io_cap.out.count("aniterm v0.6.1") >= 4
    assert dispatched == [
        ["doctor", "--help"],
        ["update", "--check"],
        ["upgrade", "--check"],
        ["doctor", "--no-swatch"],
        ["bench"],
        ["history"],
        ["weights", "list"],
        ["setup"],
        ["export", "--help"],
        ["demo"],
        ["demo"],
    ]

    # Top-level `aniterm version` also resolves to --version without falling through to play.
    assert normalize_argv(["version"]) == ["--version"]
    assert cli_main(["version"]) == 0
    assert "aniterm " in capsys.readouterr().out


def test_history_and_setup_polished_output_and_json(monkeypatch, tmp_path, capsys):
    """Verify history (--json / human / --clear) and setup human output work cleanly under NO_COLOR."""
    from aniterm.config import save_watch_position
    from aniterm.setup_wt import run_setup

    monkeypatch.setenv("ANITERM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NO_COLOR", "1")

    # Empty history
    assert cli_main(["history"]) == 0
    out_empty = capsys.readouterr().out
    assert "Watch History" in out_empty and "\x1b[" not in out_empty

    # Populated history (human + JSON)
    save_watch_position("/tmp/ep01.mp4", 125.0, duration_s=1400.0, title="Frieren Ep 1", cache_root=tmp_path / "cache")
    assert cli_main(["history"]) == 0
    out_hist = capsys.readouterr().out
    assert "Frieren Ep 1" in out_hist and "2:05" in out_hist and "23:20" in out_hist and "\x1b[" not in out_hist

    assert cli_main(["history", "--json"]) == 0
    hist_json = json.loads(capsys.readouterr().out)
    assert hist_json["count"] == 1 and hist_json["entries"][0]["title"] == "Frieren Ep 1"

    assert cli_main(["history", "--clear", "--json"]) == 0
    cleared = json.loads(capsys.readouterr().out)
    assert cleared["cleared"] is True

    # Setup human output (both WT detected and non-WT fallback)
    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: None)
    assert run_setup(apply=False, color_mode="never") == 0
    out_setup = capsys.readouterr().out
    assert "Cinema Mode Terminal Setup" in out_setup and "Ghostty" in out_setup and "\x1b[" not in out_setup


def test_cmd_play_youtube_resume_fullscreen_fast_stream_and_no_default_loop(monkeypatch, tmp_path):
    """YouTube URLs: resume (`-c` & `-c <url>` & hub `c`), Cinema full-screen grid, fast-stream ffprobe skip, and loop=False."""
    import builtins
    import os
    from aniterm import cli as cli_mod
    from aniterm import play as play_mod
    from aniterm.config import save_watch_position
    from aniterm.sources import MediaSource

    cache_root = tmp_path / "cache"
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("ANITERM_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ANITERM_NO_UPDATE_CHECK", "1")

    yt_url = "https://youtu.be/EvRTJbVcFQA"
    cdn_video = "https://rr1---sn-test.googlevideo.com/videoplayback?id=vid"
    cdn_audio = "https://rr1---sn-test.googlevideo.com/videoplayback?id=aud"

    # Seed history with local video first, then YouTube URL most recently.
    save_watch_position("/tmp/old_local.mp4", 12.0, duration_s=100.0, title="Old Local", cache_root=cache_root)
    save_watch_position(yt_url, 42.5, duration_s=90.0, title="BLEACH TYBW OP", cache_root=cache_root)

    cinema_calls = []
    probe_calls = []
    play_calls = []

    monkeypatch.setattr(
        "aniterm.cinema.enforce_cinema_quality",
        lambda argv, **kw: (cinema_calls.append(list(argv)), None)[1],
    )
    monkeypatch.setattr(
        "shutil.get_terminal_size",
        lambda fallback=(120, 36): os.terminal_size((314, 81)),
    )

    def _fake_resolve(spec, **kw):
        src = MediaSource(
            video_url=cdn_video,
            audio_url=cdn_audio,
            title="BLEACH TYBW OP",
            headers={"User-Agent": "test-ua"},
            fps_override=23.976,
            aspect_override=16.0 / 9.0,
        )
        src.duration = 90.0
        src.original_url = spec
        return src

    def _fail_probe(*a, **kw):
        probe_calls.append((a, kw))
        raise AssertionError("redundant remote probe_media_info should be skipped when direct-stream metadata is present")

    def _spy_play(ns, rows, cols, top, left, fps, aspect=None, source=None, media_info=None):
        play_calls.append({
            "start": ns.start,
            "loop": ns.loop,
            "rows": rows,
            "cols": cols,
            "fps": fps,
            "aspect": aspect,
            "original_url": getattr(source, "original_url", None),
            "duration": (media_info or {}).get("duration"),
        })
        return {"user_quit": False, "nav": None}

    monkeypatch.setattr("aniterm.sources.resolve_source", _fake_resolve)
    monkeypatch.setattr("aniterm.subtitles.probe_media_info", _fail_probe)
    monkeypatch.setattr(play_mod, "play", _spy_play)

    # 1. `aniterm -c` resumes the YouTube URL (NOT old_local.mp4), at 42.5s, full 288x81 grid, loop=False, 0 remote probes.
    assert cli_main(["-c"]) == 0
    assert cinema_calls[-1] == ["play", "-c"]
    assert probe_calls == []
    assert len(play_calls) == 1
    assert play_calls[0]["original_url"] == yt_url
    assert play_calls[0]["start"] == 42.5
    assert play_calls[0]["loop"] is False
    assert (play_calls[0]["cols"], play_calls[0]["rows"]) == (288, 81)
    assert play_calls[0]["duration"] == 90.0

    # 2. `aniterm -c <youtube_url>` matches canonical URL in history even though src.video_url is a CDN URL.
    assert cli_main(["-c", yt_url]) == 0
    assert len(play_calls) == 2
    assert play_calls[1]["start"] == 42.5
    assert play_calls[1]["loop"] is False

    # 3. Hub `c` refreshes history live even if history was empty when hub first rendered.
    empty_cache = tmp_path / "hub_cache"
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(empty_cache))
    dispatched = []
    orig_main = cli_mod.main

    def _hub_spy_main(argv=None):
        dispatched.append(list(argv or []))
        return 0

    prompts = iter(["c", "q"])

    def _input_side_effect(_prompt=""):
        cmd = next(prompts)
        if cmd == "c":
            save_watch_position(yt_url, 15.0, duration_s=90.0, title="BLEACH TYBW OP", cache_root=empty_cache)
        return cmd

    monkeypatch.setattr(cli_mod, "main", _hub_spy_main)
    monkeypatch.setattr(builtins, "input", _input_side_effect)
    try:
        assert cli_mod._interactive_launcher("0.6.2", color_mode="never") == 0
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)
    assert dispatched == [["play", "-c"]]


def test_hub_auto_reload_after_update_posix_and_windows(monkeypatch, tmp_path, capsys):
    """Hub auto-reloads via os.execv on POSIX and suppresses stale update banner on Windows after `update`."""
    import builtins
    import importlib
    import importlib.metadata
    import time
    from aniterm import cli as cli_mod
    from aniterm import update as update_mod

    monkeypatch.chdir(tmp_path)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("ANITERM_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ANITERM_NO_UPDATE_CHECK", "1")

    # 1. _installed_disk_version invalidates caches and reads importlib.metadata.version("aniterm-cli").
    inv_calls = []
    monkeypatch.setattr(importlib, "invalidate_caches", lambda: inv_calls.append(True))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.6.4" if name == "aniterm-cli" else "0.0.0")
    assert cli_mod._installed_disk_version() == "0.6.4"
    assert len(inv_calls) == 1

    # 2. POSIX hub: no spurious reload on --check, --json, editable lag (pre==post != version),
    #    or Ctrl-C (cmd_rc is None); real upgrade execs into sibling `Path(sys.executable).parent / "aniterm"`
    #    (ignoring unrelated `aniterm` on PATH) or falls back to `[sys.executable, "-m", "aniterm.cli"]`.
    exec_calls = []
    env_bin_dir = tmp_path / "venv" / "bin"
    env_bin_dir.mkdir(parents=True)
    fake_py = env_bin_dir / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    sibling_bin = env_bin_dir / "aniterm"
    sibling_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    sibling_bin.chmod(0o755)
    unrelated_path_bin = tmp_path / "other_bin" / "aniterm"
    unrelated_path_bin.parent.mkdir()
    unrelated_path_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    unrelated_path_bin.chmod(0o755)

    class _ExecCalled(BaseException):
        pass

    def _fake_execv(exe, argv):
        exec_calls.append((exe, list(argv)))
        raise _ExecCalled()

    disk_state = {"ver": "0.6.3"}
    monkeypatch.setattr("os.name", "posix")
    monkeypatch.setattr(sys, "executable", str(fake_py))
    monkeypatch.setenv("PATH", str(unrelated_path_bin.parent))
    monkeypatch.setattr("os.execv", _fake_execv)
    monkeypatch.setattr(cli_mod, "_installed_disk_version", lambda: disk_state["ver"])

    orig_main = cli_mod.main

    # 2a. Editable lag (`pre == post == "0.6.2"` != running `"0.6.3"`), `--check`, `--json`, and Ctrl-C never reload.
    disk_state["ver"] = "0.6.2"

    def _no_upgrade_main(argv=None):
        if argv == ["update", "--ctrlc"]:
            raise KeyboardInterrupt()
        return 0

    monkeypatch.setattr(cli_mod, "main", _no_upgrade_main)
    no_reload_inputs = iter(["update --check", "update --json", "update --ctrlc", "update", "q"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(no_reload_inputs))
    try:
        assert cli_mod._interactive_launcher("0.6.3", color_mode="never") == 0
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)
    assert exec_calls == []

    # 2b. Real upgrade transitions disk version 0.6.3 -> 0.6.4 and execs sibling `aniterm` (NOT PATH hijack).
    disk_state["ver"] = "0.6.3"

    def _upgrading_main(argv=None):
        if argv == ["update", "--yes"]:
            disk_state["ver"] = "0.6.4"
        return 0

    monkeypatch.setattr(cli_mod, "main", _upgrading_main)
    inputs = iter(["update --yes"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(inputs))
    try:
        try:
            cli_mod._interactive_launcher("0.6.3", color_mode="never")
        except _ExecCalled:
            pass
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)

    assert exec_calls == [(str(sibling_bin), [str(sibling_bin)])]
    assert "Reloading" in capsys.readouterr().out

    # 2c. Without sibling `aniterm`, falls back to `[sys.executable, "-m", "aniterm.cli"]` (still ignoring PATH).
    sibling_bin.unlink()
    exec_calls.clear()
    disk_state["ver"] = "0.6.3"
    monkeypatch.setattr(cli_mod, "main", _upgrading_main)
    inputs2 = iter(["update --yes"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(inputs2))
    try:
        try:
            cli_mod._interactive_launcher("0.6.3", color_mode="never")
        except _ExecCalled:
            pass
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)
    assert exec_calls == [(str(fake_py), [str(fake_py), "-m", "aniterm.cli"])]

    # 3. Windows hub: sets hub_upgraded=True, prints restart note, suppresses stale update notice on redraw.
    monkeypatch.delenv("ANITERM_NO_UPDATE_CHECK", raising=False)
    for key in ("ANITERM_OFFLINE", "NO_UPDATE_NOTIFIER", "CI", "GITHUB_ACTIONS"):
        monkeypatch.delenv(key, raising=False)
    update_mod.write_update_cache(
        {
            "checked_at": time.time(),
            "latest_version": "0.6.4",
            "source": "pypi",
            "release_url": "https://pypi.org/project/aniterm-cli/0.6.4/",
            "ttl_seconds": 86400,
        },
        cache_root=cache_root,
    )
    monkeypatch.setattr(update_mod, "_is_tty", lambda _s: True)
    monkeypatch.setattr(update_mod, "_spawn_background_refresh", lambda *a, **k: None)
    monkeypatch.setattr(sys, "platform", "win32")

    disk_state["ver"] = "0.6.3"

    def _win_upgrading_main(argv=None):
        if argv == ["upgrade"]:
            disk_state["ver"] = "0.6.4"
        return 0

    win_inputs = iter(["upgrade", "clear", "q"])
    monkeypatch.setattr(cli_mod, "main", _win_upgrading_main)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(win_inputs))
    try:
        rc_win = cli_mod._interactive_launcher("0.6.3", color_mode="never")
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)
    out_win = capsys.readouterr().out
    assert rc_win == 0
    assert "restart `aniterm`" in out_win
    # First banner showed Update available once; after `upgrade` + `clear`, it must NOT appear a second time!
    assert out_win.count("Update available") == 1


def test_resume_alias_cli_and_hub_and_title_preservation(monkeypatch, tmp_path):
    """`resume` works in CLI & hub, and resuming cached/hash-named files preserves the real title."""
    import builtins
    import os
    from aniterm import cli as cli_mod
    from aniterm import play as play_mod
    from aniterm.config import get_resume_entry, save_watch_position
    from aniterm.sources import MediaSource

    monkeypatch.chdir(tmp_path)
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("ANITERM_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("ANITERM_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("ANITERM_NO_UPDATE_CHECK", "1")

    # 1. Top-level normalize_argv maps `resume` -> `play -c`, unless literal file `./resume` exists.
    assert normalize_argv(["resume"]) == ["play", "-c"]
    assert normalize_argv(["resume", "--no-audio"]) == ["play", "-c", "--no-audio"]
    (tmp_path / "resume").write_bytes(b"fake")
    assert normalize_argv(["resume"]) == ["play", "resume"]
    (tmp_path / "resume").unlink()

    # 2. config.save_watch_position preserves richer previous title when incoming title is blank or 16-hex hash.
    cached_mkv = tmp_path / "8218dba83081f950.mkv"
    cached_mkv.write_bytes(b"fake")
    save_watch_position(str(cached_mkv), 20.0, duration_s=120.0, title="JJK S2 OP (SPECIALZ)", cache_root=cache_root)
    save_watch_position(str(cached_mkv), 35.0, duration_s=120.0, title="8218dba83081f950", cache_root=cache_root)
    ent = get_resume_entry(str(cached_mkv), cache_root=cache_root)
    assert ent is not None and ent["title"] == "JJK S2 OP (SPECIALZ)" and ent["pos_s"] == 35.0
    save_watch_position(str(cached_mkv), 45.0, duration_s=120.0, title="", cache_root=cache_root)
    ent2 = get_resume_entry(str(cached_mkv), cache_root=cache_root)
    assert ent2 is not None and ent2["title"] == "JJK S2 OP (SPECIALZ)" and ent2["pos_s"] == 45.0

    # 3. `aniterm resume` forwards saved title into resolve_source & play so cached hash stem never overwrites it.
    seen_titles = []
    monkeypatch.setattr("aniterm.cinema.enforce_cinema_quality", lambda *a, **k: None)
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(120, 36): os.terminal_size((200, 60)))
    monkeypatch.setattr(
        "aniterm.sources.resolve_source",
        lambda spec, **kw: MediaSource(video_url=spec, title=kw.get("title") or Path(spec).stem),
    )
    monkeypatch.setattr(
        "aniterm.subtitles.probe_media_info",
        lambda *a, **k: {"fps": 24.0, "aspect": 16.0 / 9.0, "duration": 120.0, "audio_tracks": [], "subtitle_tracks": []},
    )
    monkeypatch.setattr(
        play_mod,
        "play",
        lambda ns, rows, cols, top, left, fps, aspect=None, source=None, media_info=None: (
            seen_titles.append(source.title),
            {"user_quit": True, "nav": None},
        )[1],
    )
    assert cli_main(["resume"]) == 0
    assert seen_titles == ["JJK S2 OP (SPECIALZ)"]

    # 4. Hub recognizes `resume` and `aniterm resume`.
    dispatched = []
    orig_main = cli_mod.main
    monkeypatch.setattr(cli_mod, "main", lambda argv=None: (dispatched.append(list(argv or [])), 0)[1])
    hub_inputs = iter(["resume", "aniterm resume --no-audio", "q"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(hub_inputs))
    try:
        assert cli_mod._interactive_launcher("0.6.3", color_mode="never") == 0
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)
    assert dispatched == [["play", "-c"], ["play", "-c", "--no-audio"]]


def test_pre_cinema_validation_unquoted_posix_spaces_video_exts_and_export_split(monkeypatch, tmp_path, capsys):
    """Multi-word typos never launch Cinema; existing unquoted POSIX space paths stay intact; export --split warns on text formats."""
    import builtins
    from aniterm import cli as cli_mod
    from aniterm.cli import _hub_parse_line

    # 1. Existing unquoted POSIX path with spaces stays a single token (with or without flags / leading `aniterm`).
    spaced_dir = tmp_path / "My Anime Folder"
    spaced_dir.mkdir()
    spaced_file = spaced_dir / "Episode 01 Final.mp4"
    spaced_file.write_bytes(b"fake")
    assert _hub_parse_line(str(spaced_file)) == [str(spaced_file)]
    assert _hub_parse_line(f"{spaced_file} --no-audio --loop") == [str(spaced_file), "--no-audio", "--loop"]
    assert _hub_parse_line(f"aniterm {spaced_file} --no-audio") == [str(spaced_file), "--no-audio"]

    # 2. Multi-word typo (`delete aniterm`) or missing second file fails BEFORE enforce_cinema_quality!
    cinema_called = []
    monkeypatch.setattr(
        "aniterm.cinema.enforce_cinema_quality",
        lambda *a, **k: (cinema_called.append(True), 0)[1],
    )
    rc_typo = cli_main(["delete", "aniterm"])
    err_typo = capsys.readouterr().err
    assert rc_typo == 1 and "Video file not found: delete" in err_typo and cinema_called == []

    rc_second = cli_main([str(spaced_file), str(tmp_path / "nope.mp4")])
    err_second = capsys.readouterr().err
    assert rc_second == 1 and "Video file not found" in err_second and cinema_called == []

    # 3. Missing ffprobe error hint includes `winget install Gyan.FFmpeg`.
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr(
        "aniterm.subtitles.probe_media_info",
        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError(2, "No such file", "ffprobe")),
    )
    monkeypatch.setattr("aniterm.cinema.enforce_cinema_quality", lambda *a, **k: None)
    rc_ff = cli_main([str(spaced_file)])
    err_ff = capsys.readouterr().err
    assert rc_ff == 1 and "winget install Gyan.FFmpeg" in err_ff

    # 4. Hub directory scan uses VIDEO_EXTENSIONS (includes .mts / .wmv / .ogv).
    mts_file = tmp_path / "clip.mts"
    mts_file.write_bytes(b"fake")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANITERM_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "q")
    assert cli_mod._interactive_launcher("0.6.3", color_mode="never") == 0
    assert "clip.mts" in capsys.readouterr().out

    # 5. `_cmd_export --split` warns & omits `split A/B` on `.cast`, keeps `split A/B` on `.png`.
    seen_splits = []

    def _fake_export(src, out, **kw):
        seen_splits.append((Path(out).suffix, kw.get("split")))
        return {"output": str(out), "frames": 1, "grid": "80x24", "glyph_tier": "full", "size_bytes": 100}

    monkeypatch.setattr("aniterm.export.export_clip", _fake_export)
    rc_cast = cli_main(["export", str(spaced_file), "-o", str(tmp_path / "a.cast"), "--split", "--color=never"])
    cap_cast = capsys.readouterr()
    assert rc_cast == 0 and "split A/B" not in cap_cast.out and "--split" in cap_cast.err

    rc_png = cli_main(["export", str(spaced_file), "-o", str(tmp_path / "a.png"), "--split", "--color=never"])
    cap_png = capsys.readouterr()
    assert rc_png == 0 and "split A/B" in cap_png.out and cap_png.err == ""
    assert seen_splits == [(".cast", False), (".png", True)]


def test_section_header_japanese_maroon_and_ascii_fallback(monkeypatch):
    """Medium section headers show non-bold maroon Japanese on UTF-8, omit on ASCII, and skip dynamic paths."""
    from aniterm.ui import SECTION_JP, section_header

    class _FakeStream:
        def __init__(self, tty=True, encoding="utf-8"):
            self._tty = tty
            self.encoding = encoding

        def isatty(self):
            return self._tty

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")

    # 1. Color + UTF-8: maroon-red non-bold Japanese beside bold English heading + optional dim subtitle.
    utf8_tty = _FakeStream(tty=True, encoding="utf-8")
    hdr = section_header("Watch History", "3 saved", stream=utf8_tty)
    assert "\x1b[1mWatch History\x1b[0m" in hdr
    assert "\x1b[38;2;176;28;51m視聴履歴\x1b[0m" in hdr
    assert "\x1b[90m3 saved\x1b[0m" in hdr

    # 2. All 15 mapped medium headers produce their Japanese label on UTF-8.
    assert len(SECTION_JP) == 15
    for eng, jp in SECTION_JP.items():
        out = section_header(eng, stream=utf8_tty)
        assert f"\x1b[38;2;176;28;51m{jp}\x1b[0m" in out

    # 3. ASCII stream / LC_ALL=C omits Japanese cleanly (zero mojibake, pure ASCII).
    ascii_tty = _FakeStream(tty=True, encoding="ascii")
    hdr_ascii = section_header("Commands", "10", stream=ascii_tty)
    assert "コマンド" not in hdr_ascii
    assert hdr_ascii.isascii()

    no_enc_tty = _FakeStream(tty=True, encoding=None)
    hdr_c = section_header("Usage", stream=no_enc_tty, env={"LC_ALL": "C"})
    assert "使い方" not in hdr_c and hdr_c.isascii()

    # 4. NO_COLOR + UTF-8 has zero ANSI escapes.
    monkeypatch.setenv("NO_COLOR", "1")
    hdr_plain = section_header("Commands", stream=utf8_tty)
    assert "\x1b[" not in hdr_plain and "Commands" in hdr_plain and "コマンド" in hdr_plain

    # 5. Dynamic path titles not in SECTION_JP stay untouched; explicit jp override works.
    monkeypatch.delenv("NO_COLOR", raising=False)
    dyn = section_header("/mnt/c/Videos", "2 videos", stream=utf8_tty)
    assert "/mnt/c/Videos" in dyn and "2 videos" in dyn
    assert dyn.count("\x1b[38;2;176;28;51m") == 1  # only the leading ▎ bar
    assert "コマンド" not in section_header("Commands", jp="", stream=utf8_tty)
    assert "\x1b[38;2;176;28;51mテスト\x1b[0m" in section_header("Custom", jp="テスト", stream=utf8_tty)
