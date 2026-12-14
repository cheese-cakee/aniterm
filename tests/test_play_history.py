"""Unit tests for periodic watch-history checkpointing in play.py and train_v3 docstring parity."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aniterm.cells import Cells
from aniterm.config import get_resume_entry, save_watch_position as real_save_watch_position
from aniterm.glyphs import CELL_H, CELL_W
from aniterm import play as play_mod
from aniterm.sources import MediaSource, build_ffmpeg_header_args


class _StubRenderer:
    def __init__(self):
        self.glyph_tier = "full"
        self.backend = "cpu"
        self.staging = None

    def staging_buffer(self, shape):
        self.staging = np.zeros(shape, dtype=np.uint8)
        return self.staging

    def render_staged(self, buf=None):
        arr = self.staging if buf is None else buf
        h, w, _ = arr.shape if hasattr(arr, "shape") else self.staging.shape
        rows, cols = h // CELL_H, w // CELL_W
        return Cells(
            np.zeros((rows, cols), dtype=np.int64),
            np.zeros((rows, cols, 3), dtype=np.uint8),
            np.zeros((rows, cols, 3), dtype=np.uint8),
        )

    def reset(self):
        pass

    def close(self):
        pass


class _PipeVideoProc:
    def __init__(self, frame_bytes, n_frames):
        r_fd, w_fd = os.pipe()
        self.stdout = os.fdopen(r_fd, "rb", buffering=0)
        self.stderr = None
        self._rc = None
        payload = bytes(frame_bytes) * n_frames
        try:
            if payload:
                os.write(w_fd, payload)
        finally:
            os.close(w_fd)

    def poll(self):
        return self._rc

    def kill(self):
        self._rc = -9

    def wait(self, timeout=None):
        if self._rc is None:
            self._rc = 0
        return self._rc


class _StubDiffWriter:
    def __init__(self, fd, rows, cols, top, left, tolerance=0, perceptual=False, custom_tables=None):
        self.fd = fd
        self.rows = rows
        self.cols = cols
        self.top = top
        self.left = left
        self.prev = None

    def write(self, cells, overlay=b""):
        self.prev = (cells.glyph, cells.fg, cells.bg)
        return 64

    def repaint(self):
        self.prev = None

    def invalidate_rows(self, rows):
        pass


def _make_args(**overrides):
    defaults = dict(
        video="dummy.mp4",
        net="v3.2",
        start=0.0,
        duration=None,
        audio=False,
        tolerance=2,
        perceptual=False,
        av_offset=0.0,
        sync_shown=False,
        compile=False,
        keep_bias=0.0,
        lam=0.0,
        hud=False,
        offline=True,
        quiet=True,
        glyphs="full",
        mouse=False,
        loop=False,
        volume=100,
        sub_burn=False,
        no_subs=True,
        json_stats=False,
        save_history=True,
        stats=None,
        header=[],
        referrer=None,
        user_agent=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _patch_play(monkeypatch, *, n_frames=6):
    r_out, w_out = os.pipe()
    monkeypatch.setattr(play_mod.sys, "stdout", SimpleNamespace(fileno=lambda: w_out, isatty=lambda: False))
    monkeypatch.setattr(play_mod, "write_all", lambda fd, data: None)
    monkeypatch.setattr(play_mod, "make_renderer", lambda *a, **k: _StubRenderer())
    monkeypatch.setattr(play_mod, "make_diff_writer", lambda *a, **k: _StubDiffWriter(*a, **k))
    monkeypatch.setattr(play_mod, "tables_for_net", lambda *a, **k: None)
    monkeypatch.setattr(play_mod.shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size((120, 36)))
    monkeypatch.setattr(
        play_mod,
        "decoder",
        lambda path, start, duration, width, height, fps=None, **kw: _PipeVideoProc(width * height * 3, n_frames),
    )

    class _NoopKeyReader:
        def __init__(self, *a, **k):
            self.active = False

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def poll(self, timeout=0.0):
            return []

    monkeypatch.setattr(play_mod, "KeyReader", _NoopKeyReader)

    def cleanup():
        os.close(w_out)
        os.close(r_out)

    return cleanup


def test_periodic_watch_history_checkpoints_canonical_youtube_url_every_5s(monkeypatch, tmp_path):
    """Periodic 5s checkpointing persists canonical YouTube URL mid-playback (surviving WT X-button kill)."""
    # Initial monotonic() call sets last_history_save_t=100.0; subsequent calls step +2.5s per frame.
    # Expect periodic saves at t=105.0 (frame 2), t=110.0 (frame 4), t=115.0 (frame 6), plus final teardown save.
    mono_vals = iter([100.0, 102.5, 105.0, 107.5, 110.0, 112.5, 115.0, 117.5])
    monkeypatch.setattr(play_mod.time, "monotonic", lambda: next(mono_vals, 120.0))

    saved_calls = []

    def spy_save(src, pos_s, duration_s=None, title=""):
        saved_calls.append((src, round(pos_s, 3), duration_s, title))
        real_save_watch_position(src, pos_s, duration_s=duration_s, title=title, cache_root=tmp_path)

    monkeypatch.setattr(play_mod, "save_watch_position", spy_save)

    cleanup = _patch_play(monkeypatch, n_frames=6)
    try:
        manifest_url = "https://manifest.googlevideo.com/api/manifest/hls_playlist/expire/123/index.m3u8"
        canonical_url = "https://youtu.be/SBTIqSkpXMg"
        hdrs = {"User-Agent": "Mozilla/5.0"}
        src = MediaSource(
            video_url=manifest_url,
            audio_url="https://manifest.googlevideo.com/api/manifest/hls_playlist/audio/index.m3u8",
            title="Solo Test OP",
            headers=hdrs,
            seekable=True,
            is_live=False,
            input_args=build_ffmpeg_header_args(hdrs, is_network=True, url=manifest_url),
            original_url=canonical_url,
            duration=90.0,
        )
        args = _make_args(video=manifest_url, start=10.0)
        report = play_mod.play(args, 2, 4, 0, 0, fps=100.0, aspect=16.0 / 9.0, source=src, media_info={})

        assert report["rendered"] == 6
        # 3 periodic saves (at +5.0s, +10.0s, +15.0s) + 1 final teardown save = 4 total
        assert len(saved_calls) == 4
        for src_saved, pos_saved, dur_saved, title_saved in saved_calls:
            assert src_saved == canonical_url
            assert "manifest.googlevideo.com" not in src_saved
            assert dur_saved == pytest.approx(90.0)
            assert title_saved == "Solo Test OP"
            assert pos_saved >= 10.0

        ent = get_resume_entry(cache_root=tmp_path)
        assert ent is not None
        assert ent["source"] == canonical_url
        assert ent["title"] == "Solo Test OP"
        assert ent["duration_s"] == pytest.approx(90.0)
        assert ent["pos_s"] >= 10.0
    finally:
        cleanup()


def test_periodic_watch_history_skips_before_2s_and_swallows_periodic_errors(monkeypatch):
    """Periodic checkpointing skips when pos_s < 2.0 and never crashes playback if a periodic write fails."""
    # First test: pos_s stays < 2.0 -> 0 periodic saves even when monotonic jumps > 5s; only teardown runs.
    mono_a = iter([10.0, 20.0, 30.0, 40.0])
    monkeypatch.setattr(play_mod.time, "monotonic", lambda: next(mono_a, 50.0))
    calls_a = []
    monkeypatch.setattr(
        play_mod,
        "save_watch_position",
        lambda src, pos_s, duration_s=None, title="": calls_a.append((src, pos_s)),
    )
    cleanup = _patch_play(monkeypatch, n_frames=3)
    try:
        src = MediaSource(video_url="/tmp/short.mp4", title="short", seekable=True, duration=60.0)
        play_mod.play(_make_args(video="/tmp/short.mp4", start=0.0), 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src)
        # Only the final teardown call ran (pos_s < 2.0 skipped periodic saves)
        assert len(calls_a) == 1
    finally:
        cleanup()

    # Second test: periodic write raises OSError -> silently ignored so playback finishes all frames!
    mono_b = iter([10.0, 16.0, 22.0, 28.0])
    monkeypatch.setattr(play_mod.time, "monotonic", lambda: next(mono_b, 40.0))
    attempts = [0]

    def flaky_save(src, pos_s, duration_s=None, title=""):
        attempts[0] += 1
        if attempts[0] <= 2:
            raise OSError("transient disk error")

    monkeypatch.setattr(play_mod, "save_watch_position", flaky_save)
    cleanup2 = _patch_play(monkeypatch, n_frames=3)
    try:
        src = MediaSource(video_url="/tmp/clip.mp4", title="clip", seekable=True, duration=60.0)
        report = play_mod.play(
            _make_args(video="/tmp/clip.mp4", start=15.0),
            2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src,
        )
        assert report["rendered"] == 3
        assert attempts[0] == 4  # 3 periodic (first 2 failed & swallowed) + 1 teardown
    finally:
        cleanup2()


def test_periodic_save_followed_by_eof_teardown_clears_finished_entry(monkeypatch, tmp_path):
    """Entry saved mid-playback by periodic checkpoint is cleared on disk when playback finishes at EOF."""
    mono_vals = iter([100.0, 106.0, 112.0, 118.0, 124.0])
    monkeypatch.setattr(play_mod.time, "monotonic", lambda: next(mono_vals, 130.0))

    snapshots_mid_play = []

    def disk_save(src, pos_s, duration_s=None, title=""):
        real_save_watch_position(src, pos_s, duration_s=duration_s, title=title, cache_root=tmp_path)
        snapshots_mid_play.append((round(pos_s, 2), get_resume_entry(cache_root=tmp_path)))

    monkeypatch.setattr(play_mod, "save_watch_position", disk_save)

    # 20s video (eof_margin=3.0s -> finished >= 17.0s) starting at 16.95s @ 100 fps with 10 frames:
    # frame 0 is 16.95s (< 17.0s -> saved mid-play), frame 9 is 17.04s (>= 17.0s -> cleared at EOF).
    cleanup = _patch_play(monkeypatch, n_frames=10)
    try:
        canonical_url = "https://youtu.be/SBTIqSkpXMg"
        src = MediaSource(
            video_url="https://manifest.googlevideo.com/v.m3u8",
            original_url=canonical_url,
            title="Test Video",
            headers={"User-Agent": "Mozilla/5.0"},
            seekable=True,
            duration=20.0,
        )
        play_mod.play(_make_args(video=src.video_url, start=16.95), 2, 4, 0, 0, fps=100.0, aspect=16 / 9, source=src)
        # First periodic checkpoint at pos=16.95s persisted the entry to disk
        assert snapshots_mid_play[0][0] == pytest.approx(16.95)
        assert snapshots_mid_play[0][1] is not None
        assert snapshots_mid_play[0][1]["source"] == canonical_url
        # Final EOF teardown cleared the finished entry cleanly
        assert get_resume_entry(cache_root=tmp_path) is None
    finally:
        cleanup()


def test_periodic_watch_history_skips_header_gated_direct_stream(monkeypatch):
    """Direct streams with custom user --referrer must skip both periodic and teardown history writes."""
    mono_vals = iter([0.0, 10.0, 20.0, 30.0])
    monkeypatch.setattr(play_mod.time, "monotonic", lambda: next(mono_vals, 40.0))
    saved = []
    monkeypatch.setattr(play_mod, "save_watch_position", lambda *a, **k: saved.append(a))
    cleanup = _patch_play(monkeypatch, n_frames=3)
    try:
        src = MediaSource(
            video_url="https://cdn.example/master.m3u8",
            original_url="https://cdn.example/master.m3u8",
            headers={"Referer": "https://private.example/"},
            seekable=True,
            duration=120.0,
        )
        play_mod.play(
            _make_args(video=src.video_url, start=10.0, referrer="https://private.example/"),
            2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src,
        )
        assert saved == []
    finally:
        cleanup()


def test_train_v3_docstring_matches_739_stock_glyphs():
    first_line = Path("aniterm/train_v3.py").read_text(encoding="utf-8").splitlines()[0]
    assert "stock 739 Cascadia Mono" in first_line
    assert "743" not in first_line
