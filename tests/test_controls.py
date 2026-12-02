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
