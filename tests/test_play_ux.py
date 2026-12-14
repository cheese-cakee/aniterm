"""Regression tests for power-testing playback UX fixes (YouTube resume, non-loop EOF, fullscreen resize, dual-URL streaming)."""

from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aniterm.cells import Cells
from aniterm.config import get_resume_entry, load_history, save_watch_position
from aniterm.glyphs import CELL_H, CELL_W
from aniterm import play as play_mod
from aniterm.sources import MediaSource, build_ffmpeg_header_args


class _DummyRenderer:
    """Minimal zero-GPU test renderer compatible with play.py's staging interface."""

    def __init__(self):
        self.glyph_tier = "full"
        self.backend = "cpu"
        self.staging = None
        self.resets = 0
        self.shapes = []

    def staging_buffer(self, shape):
        self.staging = np.zeros(shape, dtype=np.uint8)
        self.shapes.append(tuple(shape))
        return self.staging

    def render_staged(self, buf=None):
        arr = self.staging if buf is None else buf
        if hasattr(arr, "shape"):
            h, w, _ = arr.shape
        else:
            h, w, _ = self.staging.shape
        rows, cols = h // CELL_H, w // CELL_W
        return Cells(
            np.zeros((rows, cols), dtype=np.int64),
            np.zeros((rows, cols, 3), dtype=np.uint8),
            np.zeros((rows, cols, 3), dtype=np.uint8),
        )

    def reset(self):
        self.resets += 1

    def close(self):
        pass


class _FakeVideoProc:
    """Fake ffmpeg subprocess with a real pipe fd that emits `n_frames` RGB24 frames then closes cleanly."""

    def __init__(self, frame_bytes, n_frames):
        r_fd, w_fd = os.pipe()
        self._r_fd = r_fd
        self.stdout = os.fdopen(r_fd, "rb", buffering=0)
        self.stderr = None
        self._rc = None
        self._killed = False
        # Write frames in a small thread only if payload could exceed OS pipe buffer (64 KiB).
        payload = bytes(frame_bytes) * n_frames
        if len(payload) <= 32768:
            try:
                if payload:
                    os.write(w_fd, payload)
            finally:
                os.close(w_fd)
            self._writer = None
        else:
            import threading

            def _feed():
                try:
                    mv = memoryview(payload)
                    pos = 0
                    while pos < len(mv):
                        n = os.write(w_fd, mv[pos : pos + 16384])
                        if n <= 0:
                            break
                        pos += n
                except OSError:
                    pass
                finally:
                    try:
                        os.close(w_fd)
                    except OSError:
                        pass

            self._writer = threading.Thread(target=_feed, daemon=True)
            self._writer.start()

    def poll(self):
        return self._rc

    def kill(self):
        self._killed = True
        self._rc = -9

    def wait(self, timeout=None):
        if self._writer is not None and self._writer.is_alive():
            self._writer.join(timeout=1.0)
        if self._rc is None:
            self._rc = 0
        return self._rc


class _FakeDiffWriter:
    def __init__(self, fd, rows, cols, top, left, tolerance=0, perceptual=False, custom_tables=None):
        self.fd = fd
        self.rows = rows
        self.cols = cols
        self.top = top
        self.left = left
        self.prev = None

    def write(self, cells, overlay=b""):
        self.prev = (cells.glyph, cells.fg, cells.bg)
        return 128

    def repaint(self):
        self.prev = None

    def invalidate_rows(self, rows):
        pass


def _base_args(**overrides):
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


def _patch_headless_play(monkeypatch, *, tty=False, term_size=(120, 36), actions_fn=None, frames_per_spawn=4, audio_cls=None):
    """Patch play.py for fast, deterministic, strictly-headless testing without touching stdout/TTY."""
    r_out, w_out = os.pipe()
    fake_stdout = SimpleNamespace(fileno=lambda: w_out, isatty=lambda: tty)
    monkeypatch.setattr(play_mod.sys, "stdout", fake_stdout)
    monkeypatch.setattr(play_mod, "write_all", lambda fd, data: None)
    monkeypatch.setattr(play_mod, "make_renderer", lambda *a, **k: _DummyRenderer())
    monkeypatch.setattr(play_mod, "make_diff_writer", lambda *a, **k: _FakeDiffWriter(*a, **k))
    monkeypatch.setattr(play_mod, "tables_for_net", lambda *a, **k: None)

    if callable(term_size):
        monkeypatch.setattr(play_mod.shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size(term_size()))
    else:
        monkeypatch.setattr(play_mod.shutil, "get_terminal_size", lambda fallback=(80, 24): os.terminal_size(term_size))

    spawns = []

    def fake_decoder(path, start, duration, width, height, fps=None, **kw):
        spawns.append({"path": path, "start": start, "duration": duration, "width": width, "height": height, "fps": fps, **kw})
        n = frames_per_spawn(len(spawns)) if callable(frames_per_spawn) else frames_per_spawn
        return _FakeVideoProc(width * height * 3, n)

    monkeypatch.setattr(play_mod, "decoder", fake_decoder)

    poll_calls = [0]

    class _FakeKeyReader:
        def __init__(self, *a, **k):
            self.active = actions_fn is not None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def poll(self, timeout=0.0):
            poll_calls[0] += 1
            if actions_fn is not None:
                return list(actions_fn(poll_calls[0], len(spawns)))
            return []

    monkeypatch.setattr(play_mod, "KeyReader", _FakeKeyReader)

    if audio_cls is not None:
        monkeypatch.setattr(play_mod, "can_play_audio_auto", lambda: True)
        monkeypatch.setattr(play_mod, "AudioPlayer", audio_cls)

    def cleanup():
        os.close(w_out)
        os.close(r_out)

    return spawns, cleanup


# ---------------------------------------------------------------------------
# 1. Resume with YouTube URLs vs local files
# ---------------------------------------------------------------------------


def test_history_saves_and_resumes_youtube_url_over_local_file(tmp_path):
    """YouTube URLs must be saved and returned as the latest resume entry over older local videos."""
    save_watch_position("/mnt/c/Videos/teaser.mp4", 10.27, duration_s=37.0, title="teaser", cache_root=tmp_path)
    save_watch_position(
        "https://youtu.be/EvRTJbVcFQA",
        24.5,
        duration_s=90.1,
        title="BLEACH TYBW OP",
        cache_root=tmp_path,
    )

    latest = get_resume_entry(cache_root=tmp_path)
    assert latest is not None
    assert latest["source"] == "https://youtu.be/EvRTJbVcFQA"
    assert latest["title"] == "BLEACH TYBW OP"
    assert latest["pos_s"] == 24.5
    assert latest["duration_s"] == 90.1

    # Canonical YouTube ID lookup matches watch?v= against saved youtu.be/ URL
    matched = get_resume_entry("https://www.youtube.com/watch?v=EvRTJbVcFQA", cache_root=tmp_path)
    assert matched is not None
    assert matched["pos_s"] == 24.5

    # Updating via watch?v= deduplicates the earlier youtu.be/ entry instead of duplicating it
    save_watch_position(
        "https://www.youtube.com/watch?v=EvRTJbVcFQA",
        41.2,
        duration_s=90.1,
        title="BLEACH TYBW OP",
        cache_root=tmp_path,
    )
    hist = load_history(cache_root=tmp_path)
    assert len(hist) == 2
    assert hist[0]["source"] == "https://www.youtube.com/watch?v=EvRTJbVcFQA"
    assert hist[0]["pos_s"] == 41.2
    assert hist[1]["source"] == "/mnt/c/Videos/teaser.mp4"

    # Default URL title fallback does not mangle to Path(url).stem ("watch?v=...")
    save_watch_position("https://www.youtube.com/watch?v=5yb2N3pnztU", 15.0, duration_s=90.0, title="", cache_root=tmp_path)
    ent = get_resume_entry("https://youtu.be/5yb2N3pnztU", cache_root=tmp_path)
    assert ent is not None and ent["title"] == "https://www.youtube.com/watch?v=5yb2N3pnztU"


def test_play_saves_canonical_youtube_url_even_with_ytdlp_headers(monkeypatch, tmp_path):
    """Fast direct-stream YouTube URLs carry yt-dlp HTTP headers; play() must still save original_url."""
    saved = []
    monkeypatch.setattr(
        play_mod,
        "save_watch_position",
        lambda src, pos_s, duration_s=None, title="": saved.append((src, pos_s, duration_s, title)),
    )
    spawns, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=5)
    try:
        src = MediaSource(
            video_url="https://rr3---sn.googlevideo.com/videoplayback?id=video",
            audio_url="https://rr3---sn.googlevideo.com/videoplayback?id=audio",
            title="BLEACH TYBW OP",
            headers={"User-Agent": "Mozilla/5.0"},
            seekable=True,
            is_live=False,
            input_args=build_ffmpeg_header_args({"User-Agent": "Mozilla/5.0"}, is_network=True, url="https://rr3---sn.googlevideo.com/videoplayback?id=video"),
            original_url="https://youtu.be/EvRTJbVcFQA",
            duration=90.1,
        )
        args = _base_args(video=src.video_url, start=12.0, audio=False)
        report = play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={})
        assert report["rendered"] == 5
        assert len(spawns) == 1
        assert len(saved) == 1
        assert saved[0][0] == "https://youtu.be/EvRTJbVcFQA"
        assert saved[0][1] >= 12.0
        assert saved[0][2] == pytest.approx(90.1)
        assert saved[0][3] == "BLEACH TYBW OP"
    finally:
        cleanup()


def test_play_saves_canonical_youtube_url_for_cached_mkv(monkeypatch, tmp_path):
    """Cached YouTube .mkv files must save canonical original_url rather than evictable cache path."""
    saved = []
    monkeypatch.setattr(
        play_mod,
        "save_watch_position",
        lambda src, pos_s, duration_s=None, title="": saved.append((src, pos_s, duration_s, title)),
    )
    _, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=4)
    try:
        src = MediaSource(
            video_url=str(tmp_path / "cf9a63fd2a56b255.mkv"),
            title="BLEACH TYBW OP",
            seekable=True,
            original_url="https://youtu.be/EvRTJbVcFQA",
            duration=90.1,
        )
        args = _base_args(video=src.video_url, start=10.0)
        play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={"duration": 90.1})
        assert len(saved) == 1
        assert saved[0][0] == "https://youtu.be/EvRTJbVcFQA"
    finally:
        cleanup()


def test_play_skips_history_for_header_gated_direct_stream(monkeypatch):
    """Direct streams requiring custom headers (e.g. ani-cli --referrer) must NOT be saved bare to history."""
    saved = []
    monkeypatch.setattr(
        play_mod,
        "save_watch_position",
        lambda src, pos_s, duration_s=None, title="": saved.append((src, pos_s, duration_s, title)),
    )
    _, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=4)
    try:
        src = MediaSource(
            video_url="https://cdn.example/master.m3u8",
            title="Private Stream",
            headers={"Referer": "https://site.example/"},
            seekable=True,
            original_url="https://cdn.example/master.m3u8",
        )
        args = _base_args(video=src.video_url, start=10.0, referrer="https://site.example/")
        play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={"duration": 120.0})
        assert saved == []
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 2. Non-looping default playback + --loop and `l` toggle
# ---------------------------------------------------------------------------


def test_play_default_does_not_loop_at_eof(monkeypatch):
    """Default playback (`loop=False`) must stop cleanly at EOF after a single pass."""
    spawns, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=4)
    try:
        src = MediaSource(video_url="/tmp/clip.mp4", title="clip", seekable=True)
        args = _base_args(video="/tmp/clip.mp4", loop=False, save_history=False)
        report = play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={"duration": 4.0})
        assert len(spawns) == 1
        assert report["rendered"] == 4
        assert report["user_quit"] is False
    finally:
        cleanup()


def test_play_explicit_loop_flag_loops_until_quit(monkeypatch):
    """`--loop` must replay cleanly on EOF until the user quits."""
    quit_sent = [False]

    def actions(call_idx, n_spawns):
        if n_spawns >= 2 and not quit_sent[0]:
            quit_sent[0] = True
            return ["quit"]
        return []

    spawns, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=3, actions_fn=actions)
    try:
        src = MediaSource(video_url="/tmp/clip.mp4", title="clip", seekable=True)
        args = _base_args(video="/tmp/clip.mp4", loop=True, save_history=False)
        report = play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={"duration": 3.0})
        assert len(spawns) == 2
        assert report["user_quit"] is True
    finally:
        cleanup()


def test_play_l_key_toggles_loop_on_and_off(monkeypatch):
    """Pressing `l` toggles loop ON for EOF wrap, and pressing `l` again turns it OFF so EOF exits cleanly."""
    toggled_on = [False]
    toggled_off = [False]

    def actions(call_idx, n_spawns):
        if n_spawns == 1 and not toggled_on[0]:
            toggled_on[0] = True
            return ["loop_toggle"]
        if n_spawns == 2 and not toggled_off[0]:
            toggled_off[0] = True
            return ["loop_toggle"]
        return []

    spawns, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=3, actions_fn=actions)
    try:
        src = MediaSource(video_url="/tmp/clip.mp4", title="clip", seekable=True)
        args = _base_args(video="/tmp/clip.mp4", loop=False, save_history=False)
        report = play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16 / 9, source=src, media_info={"duration": 3.0})
        assert len(spawns) == 2
        assert report["user_quit"] is False
        assert report["rendered"] >= 3
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 3. Fullscreen default & stale pre-maximize terminal size reconciliation
# ---------------------------------------------------------------------------


def test_fit_grid_and_clamped_grid_fullscreen_youtube_16_9():
    assert play_mod.fit_grid(314, 81, 16.0 / 9.0) == (81, 288, 0, 13)
    assert play_mod.fit_grid(288, 81, 16.0 / 9.0) == (81, 288, 0, 0)
    r, c, t, l = play_mod._fit_clamped_grid(1200, 350, 16.0 / 9.0)
    assert t + r < 1000 and l + c < 1000 and r > 0 and c > 0


def test_play_reconciles_stale_pre_maximize_size_on_tty(monkeypatch):
    """If the terminal finished maximizing before play() started, play() must upgrade to full 288x81 immediately."""
    spawns, cleanup = _patch_headless_play(monkeypatch, tty=True, term_size=(314, 81), frames_per_spawn=3)
    try:
        src = MediaSource(
            video_url="https://rr1.googlevideo.com/v",
            original_url="https://youtu.be/EvRTJbVcFQA",
            title="BLEACH OP",
            seekable=True,
        )
        args = _base_args(video=src.video_url, save_history=False)
        # Caller passes stale pre-maximize 106x30 grid while live TTY is already maximized 314x81.
        report = play_mod.play(args, 30, 106, 0, 7, fps=1000.0, aspect=16.0 / 9.0, source=src, media_info={"duration": 90.0})
        assert report["grid"] == "288x81"
        assert len(spawns) == 1
        assert (spawns[0]["width"], spawns[0]["height"]) == (288 * CELL_W, 81 * CELL_H)
    finally:
        cleanup()


def test_play_polls_terminal_resize_when_sigwinch_missed_on_posix_tty(monkeypatch):
    """Even if ConPTY/WSL2 drops SIGWINCH during maximize, POSIX TTY polling must upgrade to full 288x81."""
    cur_size = [(180, 50)]
    fake_now = [100.0]

    def get_sz():
        return cur_size[0]

    def fake_perf_counter():
        # Advance smoothly so the 0.20s poll triggers on frame 2 without slowing the test.
        fake_now[0] += 0.12
        return fake_now[0]

    spawns, cleanup = _patch_headless_play(monkeypatch, tty=True, term_size=get_sz, frames_per_spawn=4)
    monkeypatch.setattr(play_mod.time, "perf_counter", fake_perf_counter)

    orig_decoder = play_mod.decoder

    def resize_after_first_spawn(path, start, duration, width, height, fps=None, **kw):
        proc = orig_decoder(path, start, duration, width, height, fps=fps, **kw)
        if len(spawns) == 1:
            # Simulate WT finishing maximize without sending SIGWINCH!
            cur_size[0] = (314, 81)
        return proc

    monkeypatch.setattr(play_mod, "decoder", resize_after_first_spawn)
    try:
        src = MediaSource(
            video_url="https://rr1.googlevideo.com/v",
            original_url="https://youtu.be/EvRTJbVcFQA",
            title="BLEACH OP",
            seekable=True,
        )
        args = _base_args(video=src.video_url, save_history=False)
        r0, c0, t0, l0 = play_mod.fit_grid(180, 50, 16.0 / 9.0)
        report = play_mod.play(args, r0, c0, t0, l0, fps=1000.0, aspect=16.0 / 9.0, source=src, media_info={"duration": 90.0})
        assert report["grid"] == "288x81"
        assert len(spawns) == 2
        assert (spawns[-1]["width"], spawns[-1]["height"]) == (288 * CELL_W, 81 * CELL_H)
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 4. Fast dual-URL YouTube streaming compatibility (headers, sync, pause, seek, EOF)
# ---------------------------------------------------------------------------


def test_play_dual_url_stream_headers_seek_pause_sync_and_clean_eof(monkeypatch):
    """Dual-URL YouTube stream: verify audio_url+headers, pre-roll sync, pause/resume, -ss seek, and clean EOF."""
    audio_events = []
    audio_instances = []

    class _SpyAudioPlayer:
        def __init__(self, source_url, *, headers=None, input_args=None, volume=100, muted=False, track_index=0):
            self.source_url = source_url
            self.headers = dict(headers or {})
            self.input_args = list(input_args or [])
            self.volume = volume
            self.muted = muted
            self.track_index = track_index
            self.backend = "none"
            self.last_backend = "miniaudio"
            self._use_c = True
            self.active = False
            self.paused = False
            audio_instances.append(self)

        def start(self, start_s=0.0, duration_s=None):
            self.backend = "miniaudio"
            self.last_backend = "miniaudio"
            self.active = True
            self.paused = False
            audio_events.append(("start", round(float(start_s), 2)))
            return True

        def set_paused(self, paused):
            self.paused = bool(paused)
            audio_events.append(("pause" if paused else "unpause",))

        def set_muted(self, muted):
            self.muted = bool(muted)
            return False

        def set_volume(self, v):
            self.volume = v

        def clock_seconds(self):
            return None

        def stop(self):
            if self.active or self.backend != "none":
                audio_events.append(("stop",))
            self.active = False
            self.backend = "none"

    script_step = [0]

    def actions(call_idx, n_spawns):
        # 1) Pause on poll 2, 2) Unpause on poll 3, 3) Seek +5s on poll 4, then let pass 2 reach clean EOF.
        if n_spawns == 1 and call_idx == 2 and script_step[0] == 0:
            script_step[0] = 1
            return ["pause"]
        if n_spawns == 1 and call_idx == 3 and script_step[0] == 1:
            script_step[0] = 2
            return ["pause"]
        if n_spawns == 1 and call_idx == 4 and script_step[0] == 2:
            script_step[0] = 3
            return ["seek_fwd_5"]
        return []

    saved = []
    monkeypatch.setattr(
        play_mod,
        "save_watch_position",
        lambda src, pos_s, duration_s=None, title="": saved.append((src, pos_s, duration_s, title)),
    )

    spawns, cleanup = _patch_headless_play(
        monkeypatch,
        frames_per_spawn=6,
        actions_fn=actions,
        audio_cls=_SpyAudioPlayer,
    )
    try:
        hdrs = {"User-Agent": "AnitermStreamTest/1.0"}
        v_url = "https://rr3---sn.googlevideo.com/videoplayback?itag=248"
        a_url = "https://rr3---sn.googlevideo.com/videoplayback?itag=251"
        src = MediaSource(
            video_url=v_url,
            audio_url=a_url,
            title="JJK S2 OP",
            headers=hdrs,
            seekable=True,
            is_live=False,
            input_args=build_ffmpeg_header_args(hdrs, is_network=True, url=v_url),
            original_url="https://www.youtube.com/watch?v=5yb2N3pnztU",
            duration=90.1,
        )
        args = _base_args(video=v_url, start=0.0, audio=True, loop=False)
        # Synthesized media_info (matches cli.py skipping remote ffprobe for fast direct stream)
        info = {"fps": 1000.0, "aspect": 16.0 / 9.0, "duration": 90.1, "audio_tracks": [], "subtitle_tracks": []}
        report = play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16.0 / 9.0, source=src, media_info=info)

        # 1. AudioPlayer received separate audio_url + HTTP headers + reconnect args
        assert len(audio_instances) == 1
        ap = audio_instances[0]
        assert ap.source_url == a_url
        assert ap.headers == hdrs
        assert "-reconnect" in ap.input_args and "-headers" in ap.input_args

        # 2. Pre-roll connected audio paused, then unpaused on frame 0; pause/unpause worked; seek respawned both at >=5.0s
        assert audio_events[0] == ("start", 0.0)
        assert audio_events[1] == ("pause",)
        assert audio_events[2] == ("unpause",)
        assert len(spawns) == 2
        assert spawns[0]["path"] == v_url and spawns[0]["headers"] == hdrs
        assert spawns[1]["path"] == v_url and spawns[1]["start"] >= 5.0
        assert any(ev[0] == "start" and ev[1] >= 5.0 for ev in audio_events)

        # 3. Clean EOF: stopped audio, did not loop, and saved canonical YouTube URL
        assert audio_events[-1] == ("stop",)
        assert report["user_quit"] is False
        assert len(saved) == 1
        assert saved[0][0] == "https://www.youtube.com/watch?v=5yb2N3pnztU"
    finally:
        cleanup()


def test_play_muxed_direct_stream_without_probed_audio_tracks_keeps_audio_enabled(monkeypatch):
    """When media_info omits audio_tracks (skipped probe), a muxed direct stream must still enable audio."""
    started = []

    class _SpyAudio:
        def __init__(self, source_url, **kw):
            self.source_url = source_url
            self.backend = "none"
            self.last_backend = "miniaudio"
            self._use_c = True
            self.active = False

        def start(self, start_s=0.0, duration_s=None):
            started.append(self.source_url)
            self.backend = "miniaudio"
            self.active = True
            return True

        def set_paused(self, p):
            pass

        def clock_seconds(self):
            return None

        def stop(self):
            self.active = False

    _, cleanup = _patch_headless_play(monkeypatch, frames_per_spawn=3, audio_cls=_SpyAudio)
    try:
        v_url = "https://rr3---sn.googlevideo.com/videoplayback?itag=18"
        src = MediaSource(
            video_url=v_url,
            audio_url=None,
            title="Muxed Stream",
            seekable=True,
            original_url="https://youtu.be/EvRTJbVcFQA",
            duration=90.0,
        )
        args = _base_args(video=v_url, audio=True, save_history=False)
        play_mod.play(args, 2, 4, 0, 0, fps=1000.0, aspect=16.0 / 9.0, source=src, media_info={"duration": 90.0})
        assert started == [v_url]
    finally:
        cleanup()
