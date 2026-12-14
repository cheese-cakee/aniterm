"""Tests for `aniterm.demo` messaging, error transparency, and `--synthetic` offline mode."""

import os
import shutil
import sys

from aniterm import demo as demo_mod


def _stub_synthetic_playback(monkeypatch):
    """Stub terminal/renderer/writer so `run_demo(..., synthetic=True)` finishes in milliseconds."""
    from aniterm import controls as controls_mod
    from aniterm import play as play_mod

    class _FakeRenderer:
        glyph_tier = "octants"
        backend = "cpu-test"

        def __call__(self, frame):
            return "cells"

        def reset(self):
            pass

        def close(self):
            pass

    class _FakeWriter:
        def write(self, cells, overlay=b""):
            return 128

        def invalidate_rows(self, rows):
            pass

    class _FakeKeyReader:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def poll(self, timeout=0.0):
            return []

    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(120, 36): os.terminal_size((120, 36)))
    monkeypatch.setattr(sys.stdout, "fileno", lambda: 1)
    monkeypatch.setattr(play_mod, "make_renderer", lambda *a, **k: _FakeRenderer())
    monkeypatch.setattr(play_mod, "make_diff_writer", lambda *a, **k: _FakeWriter())
    monkeypatch.setattr(play_mod, "write_all", lambda fd, data: None)
    monkeypatch.setattr(play_mod, "_enable_win32_vt", lambda: None)
    monkeypatch.setattr(controls_mod, "KeyReader", _FakeKeyReader)


def test_demo_surfaces_full_error_without_misleading_cookie_tip(monkeypatch, capsys):
    """Multi-line errors from `resolve_source` must NOT be truncated to line 0 or blamed on cookies."""
    _stub_synthetic_playback(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("NO_COLOR", "1")

    def _boom(*a, **k):
        raise RuntimeError(
            "yt-dlp failed for https://www.youtube.com/watch?v=5yb2N3pnztU: SyntaxError: Invalid filter\n"
            "... File '/site-packages/yt_dlp/YoutubeDL.py', line 2400, in _build_format_filter"
        )

    monkeypatch.setattr("aniterm.sources.resolve_source", _boom)

    rc = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0)
    assert rc == 0
    err = capsys.readouterr().err
    assert "Could not fetch online demo" in err
    assert "SyntaxError: Invalid filter" in err
    assert "YoutubeDL.py" in err
    assert "--cookies-from-browser" not in err


def test_demo_surfaces_missing_ytdlp_install_hint_cleanly(monkeypatch, capsys):
    """Missing `yt-dlp` must preserve its install hint instead of suggesting browser cookies."""
    _stub_synthetic_playback(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("NO_COLOR", "1")

    def _missing_ytdlp(*a, **k):
        raise RuntimeError(
            "URL playback requires `yt-dlp`.\n"
            "  Install with: pip install yt-dlp   (or: uv tool install yt-dlp)"
        )

    monkeypatch.setattr("aniterm.sources.resolve_source", _missing_ytdlp)

    rc = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0)
    assert rc == 0
    err = capsys.readouterr().err
    assert "URL playback requires `yt-dlp`." in err
    assert "pip install yt-dlp" in err
    assert "--cookies-from-browser" not in err


def test_demo_suggests_cookies_only_for_bot_or_403_errors(monkeypatch, capsys):
    """Bot/403 errors without an existing hint should suggest `--cookies-from-browser`."""
    _stub_synthetic_playback(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("NO_COLOR", "1")

    def _bot_block(*a, **k):
        raise RuntimeError("yt-dlp failed: ERROR: [youtube] Sign in to confirm you're not a bot")

    monkeypatch.setattr("aniterm.sources.resolve_source", _bot_block)

    rc = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0)
    assert rc == 0
    err = capsys.readouterr().err
    assert "Sign in to confirm you're not a bot" in err
    assert "--cookies-from-browser chrome" in err


def test_demo_missing_ffmpeg_falls_back_to_synthetic(monkeypatch, capsys):
    """Missing `ffmpeg` skips online resolution and prints a crisp notice before synthetic playback."""
    _stub_synthetic_playback(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "ffmpeg" else f"/usr/bin/{name}")
    monkeypatch.setenv("NO_COLOR", "1")

    called = []
    monkeypatch.setattr("aniterm.sources.resolve_source", lambda *a, **k: called.append(True))

    rc = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0)
    assert rc == 0
    assert called == []
    err = capsys.readouterr().err
    assert "ffmpeg not found on PATH" in err
    assert "aniterm demo" in err
    assert "aniterm video.mp4" in err


def test_demo_synthetic_mode_runs_offline_and_prints_summary(monkeypatch, capsys):
    """Explicit `--synthetic` never touches `resolve_source` and emits clean summary + footer."""
    _stub_synthetic_playback(monkeypatch)
    monkeypatch.setenv("NO_COLOR", "1")

    def _should_not_run(*a, **k):
        raise AssertionError("resolve_source must not be called in --synthetic mode")

    monkeypatch.setattr("aniterm.sources.resolve_source", _should_not_run)

    rc = demo_mod.run_demo(net_spec="v3.2", duration=0.05, fps=24.0, synthetic=True)
    assert rc == 0
    err = capsys.readouterr().err
    assert "aniterm demo" in err
    assert "120x36" not in err or "frames @" in err
    assert "frames @" in err
    assert "aniterm video.mp4" in err


def test_demo_skips_remote_ffprobe_when_direct_stream_provides_metadata(monkeypatch):
    """Fast direct stream MediaSource with fps/aspect/duration must skip redundant network `probe_media_info`."""
    from aniterm import play as play_mod
    from aniterm.sources import MediaSource

    played = []
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(120, 36): os.terminal_size((120, 36)))
    monkeypatch.setattr(
        "aniterm.sources.resolve_source",
        lambda spec, **kw: MediaSource(
            video_url="https://rr1.googlevideo.com/v",
            audio_url="https://rr1.googlevideo.com/a",
            title=kw.get("title", "demo"),
            fps_override=24.0,
            aspect_override=16.0 / 9.0,
            duration=90.0,
            original_url=spec,
        ),
    )
    monkeypatch.setattr(
        "aniterm.subtitles.probe_media_info",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("probe_media_info should be skipped when metadata is populated")),
    )
    monkeypatch.setattr(
        play_mod,
        "play",
        lambda ns, rows, cols, top, left, fps, aspect=None, source=None, media_info=None: played.append((fps, aspect, source, media_info)),
    )

    rc = demo_mod.run_demo(net_spec="v3.2", duration=5.0)
    assert rc == 0
    assert len(played) == 1
    assert played[0][0] == 24.0 and abs(played[0][1] - (16.0 / 9.0)) < 1e-6
    assert played[0][3]["duration"] == 90.0
    assert played[0][2].original_url == demo_mod.DEMO_URL
