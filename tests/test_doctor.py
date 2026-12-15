"""Unit tests for `aniterm.doctor` cross-platform locale, ffmpeg hints, and Cinema glyph messaging."""

import io
import locale
import shutil
import sys

import pytest

from aniterm import cinema, doctor


def _patch_common_doctor_env(monkeypatch):
    """Isolate `collect_checks()` from host filesystem/GPU/terminal state."""
    monkeypatch.setattr(
        doctor,
        "_probe_native_runtime",
        lambda: {
            "core_ok": True,
            "core_name": "_core.so",
            "core_err": "",
            "audio_ok": True,
            "audio_name": "_audio.so",
            "cuda_lib_ok": False,
            "cuda_lib_name": "_infer_cuda.so",
            "cuda_err": "",
            "probe": None,
        },
    )
    monkeypatch.setattr(doctor, "_has_module", lambda name: False)
    monkeypatch.setattr(
        doctor,
        "cache_summary",
        lambda verify_sha=True: {"cache_dir": "/tmp/cache", "assets": []},
    )
    monkeypatch.setattr("aniterm.update.read_update_cache", lambda current_version=None: None)
    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: None)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(80, 24): (120, 30))
    monkeypatch.setattr(cinema, "_is_interactive_tty", lambda: True)
    monkeypatch.setattr(cinema, "_has_gui_display", lambda env=None: True)
    monkeypatch.setattr(cinema, "_is_ssh", lambda env=None: False)
    monkeypatch.setattr(cinema, "is_cinema_ready", lambda size=None: (False, "size", 120, 30))
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONLEGACYWINDOWSSTDIO", raising=False)
    monkeypatch.delenv("VTE_VERSION", raising=False)
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("STY", raising=False)
    monkeypatch.delenv("ZELLIJ", raising=False)


def _check_map(checks):
    return {c["check"]: c for c in checks}


class _FakeStdout(io.StringIO):
    def __init__(self, *, encoding="utf-8", tty=True):
        super().__init__()
        self._encoding = encoding
        self._tty = tty

    @property
    def encoding(self):
        return self._encoding

    def isatty(self):
        return self._tty


def test_doctor_windows_cp1252_locale_is_ok_and_no_export_lang(monkeypatch):
    """Stock Windows 11 (WT_SESSION + cp1252 locale + UTF-8 console stdout) reports OK and rc == 0."""
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("WT_SESSION", "win-term-guid")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252")
    monkeypatch.setattr(sys, "stdout", _FakeStdout(encoding="utf-8", tty=True))
    monkeypatch.setattr(shutil, "which", lambda cmd: f"C:/bin/{cmd}.exe" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "WT Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: ("wt", {}))

    checks, rc = doctor.collect_checks(version="0.6.4")
    by_key = _check_map(checks)
    assert rc == 0
    assert by_key["utf8"]["status"] == "ok"
    assert "Win32 console" in by_key["utf8"]["summary"]
    assert "export LANG" not in by_key["utf8"]["fix"]

    # Piped Windows stdout (e.g. `aniterm doctor --json | Out-String`) stays OK without PYTHONLEGACYWINDOWSSTDIO
    monkeypatch.setattr(sys, "stdout", _FakeStdout(encoding="cp1252", tty=False))
    checks_pipe, rc_pipe = doctor.collect_checks(version="0.6.4")
    by_pipe = _check_map(checks_pipe)
    assert rc_pipe == 0
    assert by_pipe["utf8"]["status"] == "ok"
    assert "piped output cp1252" in by_pipe["utf8"]["summary"]


def test_doctor_pythonioencoding_overrides_pythonutf8_on_windows_and_posix(monkeypatch):
    """PEP 540: `PYTHONIOENCODING=ascii` overrides `PYTHONUTF8=1` and must warn with an unset/Remove-Item fix."""
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    monkeypatch.setattr(sys, "stdout", _FakeStdout(encoding="ascii", tty=True))
    monkeypatch.setattr(shutil, "which", lambda cmd: f"C:/bin/{cmd}.exe" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "WT Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: ("wt", {}))

    checks_win, _ = doctor.collect_checks(version="0.6.4")
    by_win = _check_map(checks_win)
    assert by_win["utf8"]["status"] == "warn"
    assert "PYTHONIOENCODING" in by_win["utf8"]["summary"]
    assert "Remove-Item Env:PYTHONIOENCODING" in by_win["utf8"]["fix"]
    assert "export LANG" not in by_win["utf8"]["fix"]

    # On POSIX, suggest `unset PYTHONIOENCODING`
    monkeypatch.setattr(sys, "platform", "linux")
    checks_posix, _ = doctor.collect_checks(version="0.6.4")
    by_posix = _check_map(checks_posix)
    assert by_posix["utf8"]["status"] == "warn"
    assert "unset PYTHONIOENCODING" in by_posix["utf8"]["fix"]


def test_doctor_windows_legacy_stdio_cp1252_warns_with_powershell_fix(monkeypatch):
    """`PYTHONLEGACYWINDOWSSTDIO=1` + cp1252 TTY stdout must warn with `$env:PYTHONUTF8=1`, never `export LANG`."""
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PYTHONLEGACYWINDOWSSTDIO", "1")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252")
    monkeypatch.setattr(sys, "stdout", _FakeStdout(encoding="cp1252", tty=True))
    monkeypatch.setattr(shutil, "which", lambda cmd: f"C:/bin/{cmd}.exe" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "WT Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: ("wt", {}))

    checks, _ = doctor.collect_checks(version="0.6.4")
    by_key = _check_map(checks)
    assert by_key["utf8"]["status"] == "warn"
    assert "Non-UTF-8 Windows console (cp1252)" in by_key["utf8"]["summary"]
    assert "$env:PYTHONUTF8=1" in by_key["utf8"]["fix"]
    assert "PYTHONLEGACYWINDOWSSTDIO" in by_key["utf8"]["fix"]
    assert "export LANG" not in by_key["utf8"]["fix"]


def test_doctor_posix_non_utf8_keeps_export_lang_hint(monkeypatch):
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "ANSI_X3.4-1968")
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: None)

    checks, _ = doctor.collect_checks(version="0.6.4")
    by_key = _check_map(checks)
    assert by_key["utf8"]["status"] == "warn"
    assert "export LANG=C.UTF-8" in by_key["utf8"]["fix"]


def test_doctor_missing_ffmpeg_includes_winget_hint(monkeypatch):
    """Missing ffmpeg/ffprobe fix hint includes `winget install Gyan.FFmpeg` on Windows and cross-platform."""
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: None)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252")
    checks_win, rc_win = doctor.collect_checks(version="0.6.4")
    assert rc_win == 2
    by_win = _check_map(checks_win)
    assert by_win["ffmpeg"]["status"] == "fail"
    assert "winget install Gyan.FFmpeg" in by_win["ffmpeg"]["fix"]
    assert "sudo apt" not in by_win["ffmpeg"]["fix"]

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    checks_lin, rc_lin = doctor.collect_checks(version="0.6.4")
    assert rc_lin == 2
    by_lin = _check_map(checks_lin)
    assert "winget install Gyan.FFmpeg" in by_lin["ffmpeg"]["fix"]
    assert "sudo apt install ffmpeg" in by_lin["ffmpeg"]["fix"]


@pytest.mark.parametrize(
    ("launcher", "u16_font", "expect_substrings", "forbid_substrings"),
    [
        ("wt", None, ("Cinema Window (wt)", "auto-upgrades to full 739 glyphs"), ()),
        ("ghostty", "Cascadia Mono", ("Cinema Window (ghostty)", "auto-upgrades to full 739 glyphs"), ()),
        (
            "ghostty",
            None,
            ("Cinema Window (ghostty)", "auto-upgrades to octants (306 glyphs)", "install Cascadia Mono for full 739"),
            ("auto-upgrades to full 739 glyphs",),
        ),
        (
            "kitty",
            None,
            ("Cinema Window (kitty)", "auto-upgrades to octants (306 glyphs)", "install Cascadia Mono for full 739"),
            ("auto-upgrades to full 739 glyphs",),
        ),
        (
            "wezterm",
            None,
            ("Cinema Window (wezterm)", "sextants", "Cascadia Mono"),
            ("auto-upgrades to full 739 glyphs",),
        ),
        (
            "alacritty",
            None,
            ("Cinema Window (alacritty)", "blocks", "Cascadia Mono"),
            ("auto-upgrades to full 739 glyphs",),
        ),
    ],
)
def test_doctor_cinema_glyph_message_matches_launcher_and_u16_font(
    monkeypatch, launcher, u16_font, expect_substrings, forbid_substrings
):
    """Doctor must only claim `auto-upgrades to full 739 glyphs` for WT or when a U16 font is installed."""
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("blocks", "basic terminal"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: (launcher, {}))
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: u16_font)

    checks, _ = doctor.collect_checks(version="0.6.4")
    glyph_chk = _check_map(checks)["glyphs"]
    assert glyph_chk["status"] == "ok"
    for sub in expect_substrings:
        assert sub in glyph_chk["summary"], f"missing {sub!r} in {glyph_chk['summary']!r}"
    for bad in forbid_substrings:
        assert bad not in glyph_chk["summary"], f"unexpected {bad!r} in {glyph_chk['summary']!r}"


def test_doctor_intel_mac_reports_accelerate_and_old_nvidia_driver_warns(monkeypatch):
    """Intel Mac reports native Accelerate (not NVIDIA), and old NVIDIA drivers get an actionable upgrade warning."""
    import platform

    # 1. Intel Mac (darwin + x86_64)
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("COLORTERM", "truecolor")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/local/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: ("ghostty", {}))

    checks_mac, rc_mac = doctor.collect_checks(version="0.6.7")
    assert rc_mac == 0
    by_mac = _check_map(checks_mac)
    assert by_mac["cuda"]["status"] == "ok"
    assert "Accelerate" in by_mac["cuda"]["summary"]
    assert "NVIDIA" not in by_mac["cuda"]["summary"]

    # 2. Linux with NVIDIA driver 11.8 older than bundled CUDA 12.2 runtime
    _patch_common_doctor_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe") else None)
    monkeypatch.setattr(doctor, "detect_glyph_tier", lambda: ("full", "Cascadia Mono"))
    monkeypatch.setattr(cinema, "detect_cinema_launcher", lambda: ("ghostty", {}))
    monkeypatch.setattr(
        doctor,
        "_probe_native_runtime",
        lambda: {
            "core_ok": True,
            "core_name": "_core.so",
            "core_err": "",
            "audio_ok": True,
            "audio_name": "_audio.so",
            "cuda_lib_ok": True,
            "cuda_lib_name": "_infer_cuda.so",
            "cuda_err": "",
            "probe": {"available": False, "driver_ver": 11080, "runtime_ver": 12020},
        },
    )
    checks_drv, _ = doctor.collect_checks(version="0.6.7")
    by_drv = _check_map(checks_drv)
    assert by_drv["cuda_libs"]["status"] == "warn"
    assert "11.8" in by_drv["cuda_libs"]["summary"] and "12.2" in by_drv["cuda_libs"]["summary"]
    assert "Update NVIDIA driver" in by_drv["cuda_libs"]["fix"]

