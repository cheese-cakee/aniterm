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
        assert el.attrib.get("viewBox") == "0 0 840 180"
        assert el.attrib.get("width") == "840" and el.attrib.get("height") == "180"
        assert "<text" not in txt and "<style" not in txt and "<foreignObject" not in txt
