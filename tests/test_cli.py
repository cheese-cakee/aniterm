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
