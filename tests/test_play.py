import argparse
import ctypes
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aniterm.cells import Cells, render
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.net import GlyphNet, NetRenderer
from aniterm.play import (
    ENTER,
    LEAVE,
    SYNC_CLEAR,
    CpuRenderer,
    DecoderReader,
    LatestFrameWriter,
    StderrDrain,
    audio,
    decoder,
    fit_grid,
    play,
    probe,
)
from tests.test_baselines import random_cells


def test_fit_grid_fills_the_width_of_a_wide_terminal_at_16_9():
    assert fit_grid(160, 50, 16 / 9) == (45, 160, 2, 0)


def test_fit_grid_fills_the_height_of_a_narrow_terminal_and_centres_it():
    rows, cols, top, left = fit_grid(300, 40, 16 / 9)
    assert (rows, top) == (40, 0)
    assert cols == 142 and left == (300 - 142) // 2


def test_latest_frame_writer_writes_the_newest_frame_and_counts_the_skipped_ones():
    gate, written = threading.Event(), []

    class SlowWriter:
        def write(self, cells):
            gate.wait()
            written.append(cells)
            return 1

    output = LatestFrameWriter(SlowWriter())
    output.start()
    output.submit("first")
    deadline = time.monotonic() + 5
    while output.pending is not None:  # wait until the writer has taken "first" and is blocked on it
        assert time.monotonic() < deadline, "writer never took the first frame"

    for frame in ("second", "third", "fourth"):
        output.submit(frame)
    gate.set()
    output.close()
    assert written == ["first", "fourth"] and output.superseded == 2


def test_latest_frame_writer_keeps_a_write_error_and_stops():
    class BrokenWriter:
        def write(self, cells):
            raise BrokenPipeError("terminal went away")

    output = LatestFrameWriter(BrokenWriter())
    output.start()
    output.submit("frame")
    output.join(5)
    assert isinstance(output.error, BrokenPipeError) and output.closed and not output.is_alive()


def test_latest_frame_writer_repaint_writes_sync_clear():
    r_fd, w_fd = os.pipe()
    repainted = []
    try:
        class PipeWriter:
            def __init__(self, fd):
                self.fd = fd
                self.prev = None

            def repaint(self):
                repainted.append(True)

            def write(self, cells):
                os.write(self.fd, b"FRAME")
                return 5

        output = LatestFrameWriter(PipeWriter(w_fd))
        output.repaint.set()
        output.start()
        output.submit("x")
        output.close()
        os.close(w_fd)
        w_fd = -1
        data = os.read(r_fd, 4096)
        assert data == SYNC_CLEAR + b"FRAME"
        assert repainted == [True]
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_cpu_renderer_reproduces_images_drawn_from_glyphs_frame_after_frame():
    from aniterm.net import GlyphNetV1

    renderer = CpuRenderer(GlyphNetV1().eval())
    for seed in (0, 1):
        image = render(random_cells(seed=seed), alpha=False)
        renderer.staging_buffer(image.shape).numpy()[:] = image
        assert np.array_equal(render(renderer.render_staged(), alpha=False), image)

    # Also verify 358-glyph v1 checkpoints (e.g. --old keep2) work on CPU without shape mismatch.
    v1_358 = CpuRenderer(GlyphNetV1(width=16, depth=2, n_glyphs=358).eval())
    img = render(random_cells(rows=4, cols=6, seed=2), alpha=False)
    out = v1_358(img)
    assert out.glyph.shape == (4, 6) and int(out.glyph.max()) < 358


def test_cpu_renderer_matches_net_renderer_and_sync_shown():
    torch.manual_seed(42)
    net = GlyphNet(width=16, depth=2).eval()
    for p in net.parameters():
        with torch.no_grad():
            p.normal_(0.0, 0.25)

    ref = NetRenderer(net)
    fast = CpuRenderer(net)

    frames = [render(random_cells(rows=6, cols=10, seed=s)) for s in (10, 11, 12)]
    for fr in frames:
        c_ref = ref(fr)
        c_fast = fast(fr)
        assert np.array_equal(c_fast.glyph, c_ref.glyph)
        assert np.abs(c_fast.fg.astype(int) - c_ref.fg.astype(int)).max() <= 1
        assert np.abs(c_fast.bg.astype(int) - c_ref.bg.astype(int)).max() <= 1

    # Verify closed-loop sync_shown updates prev_shown without error
    shown = Cells(c_fast.glyph.copy(), np.clip(c_fast.fg.astype(int) - 1, 0, 255).astype(np.uint8), c_fast.bg.copy())
    fast.sync_shown(shown)
    assert fast.prev is not None and np.array_equal(fast.prev[3].fg, shown.fg)


def test_decoder_reader_exact_frames_and_eof():
    r_fd, w_fd = os.pipe()
    frame_bytes = 256
    buf_a = torch.empty(frame_bytes, dtype=torch.uint8)
    buf_b = torch.empty(frame_bytes, dtype=torch.uint8)
    frames = [bytes([(i * 37 + j) % 256 for j in range(frame_bytes)]) for i in range(3)]

    reader = DecoderReader(r_fd, frame_bytes, buf_a.data_ptr(), buf_b.data_ptr())
    try:
        slots = [buf_a, buf_b]
        got = []
        last_ts = 0
        for expected_idx, fr in enumerate(frames):
            os.write(w_fd, fr)
            item = reader.next(timeout_ms=2000)
            assert item is not None and item != "timeout"
            slot, idx, ts_ns = item
            assert ts_ns > 0 and ts_ns >= last_ts
            last_ts = ts_ns
            got.append((idx, bytes(slots[slot].numpy())))
        os.close(w_fd)
        assert reader.next(timeout_ms=2000) is None

        assert got == [(0, frames[0]), (1, frames[1]), (2, frames[2])]
        st = reader.stats()
        assert st.frames_read == 3
        assert st.frames_delivered == 3
        assert st.frames_dropped == 0
        assert st.eof == 1
        assert st.error_errno == 0
    finally:
        reader.close()
        os.close(r_fd)


def test_decoder_reader_truncated_frame_raises_oserror():
    r_fd, w_fd = os.pipe()
    frame_bytes = 128
    reader = DecoderReader(r_fd, frame_bytes)
    try:
        os.write(w_fd, b"A" * frame_bytes + b"B" * (frame_bytes // 2))
        os.close(w_fd)

        item = reader.next(timeout_ms=2000)
        assert item is not None and item != "timeout" and item[1] == 0
        with pytest.raises(OSError) as exc:
            reader.next(timeout_ms=2000)
        assert exc.value.errno == errno.EIO
        assert reader.stats().error_errno == errno.EIO
    finally:
        reader.close()
        os.close(r_fd)


def test_decoder_reader_drops_stale_frames_under_slow_consumer():
    r_fd, w_fd = os.pipe()
    frame_bytes = 1024
    buf_a = torch.empty(frame_bytes, dtype=torch.uint8)
    buf_b = torch.empty(frame_bytes, dtype=torch.uint8)
    reader = DecoderReader(r_fd, frame_bytes, buf_a.data_ptr(), buf_b.data_ptr())
    try:
        os.write(w_fd, b"\x00" * frame_bytes)
        first = reader.next(timeout_ms=2000)
        assert first is not None and first != "timeout" and first[1] == 0

        # Hold slot 0 while producer reads frames 1..5 into slot 1 and drops stale ones.
        for idx in range(1, 6):
            os.write(w_fd, bytes([idx]) * frame_bytes)
        os.close(w_fd)

        deadline = time.monotonic() + 2.0
        while reader.stats().eof == 0 and time.monotonic() < deadline:
            time.sleep(0.005)

        latest = reader.next(timeout_ms=2000)
        assert latest is not None and latest != "timeout"
        slot, idx, _ = latest
        assert idx == 5
        assert bytes([buf_a, buf_b][slot].numpy()) == b"\x05" * frame_bytes
        assert reader.next(timeout_ms=2000) is None
        st = reader.stats()
        assert st.frames_read == 6
        assert st.frames_dropped == 4
        assert st.frames_delivered == 2
    finally:
        reader.close()
        os.close(r_fd)


def test_decoder_reader_no_drop_delivers_all_frames_sequentially():
    r_fd, w_fd = os.pipe()
    frame_bytes = 2048
    n_frames = 25
    buf_a = torch.empty(frame_bytes, dtype=torch.uint8)
    buf_b = torch.empty(frame_bytes, dtype=torch.uint8)
    reader = DecoderReader(r_fd, frame_bytes, buf_a.data_ptr(), buf_b.data_ptr(), drop_old=False)

    def fast_producer():
        try:
            for idx in range(n_frames):
                os.write(w_fd, bytes([idx % 256]) * frame_bytes)
        finally:
            os.close(w_fd)

    producer = threading.Thread(target=fast_producer, daemon=True)
    producer.start()
    try:
        slots = [buf_a, buf_b]
        got_indices = []
        for expected in range(n_frames):
            # Pace slower than the pipe producer so backpressure is exercised on every frame.
            time.sleep(0.004)
            item = reader.next(timeout_ms=2000)
            assert item is not None and item != "timeout"
            slot, idx, _ = item
            assert idx == expected
            assert bytes(slots[slot].numpy()) == bytes([expected % 256]) * frame_bytes
            got_indices.append(idx)
        assert reader.next(timeout_ms=2000) is None
        assert got_indices == list(range(n_frames))
        st = reader.stats()
        assert st.frames_read == n_frames
        assert st.frames_delivered == n_frames
        assert st.frames_dropped == 0
        assert st.eof == 1
        assert st.error_errno == 0
    finally:
        producer.join(timeout=2)
        reader.close()
        os.close(r_fd)


def test_diff_writer_resets_sgr_inside_sync_frame():
    from aniterm.ansi import DiffWriter

    r_fd, w_fd = os.pipe()
    try:
        writer = DiffWriter(w_fd, 2, 3, tolerance=0)
        cells = Cells(
            np.zeros((2, 3), dtype=np.int64),
            np.full((2, 3, 3), [200, 100, 50], dtype=np.uint8),
            np.full((2, 3, 3), [140, 30, 20], dtype=np.uint8),
        )
        nbytes = writer.write(cells)
        assert nbytes > 0
        # Unchanged second frame emits 0 bytes.
        assert writer.write(cells) == 0
        os.close(w_fd)
        w_fd = -1
        data = os.read(r_fd, 65536)
        assert data.startswith(b"\x1b[?2026h")
        assert data.endswith(b"\x1b[0m\x1b[?2026l")
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_decoder_reader_timeout_and_zero_fd_leak():
    fds_before = len(os.listdir("/proc/self/fd"))
    for _ in range(20):
        r_fd, w_fd = os.pipe()
        reader = DecoderReader(r_fd, 64)
        try:
            assert reader.next(timeout_ms=0) == "timeout"
            assert reader.next(timeout_ms=10) == "timeout"
        finally:
            reader.close()
            os.close(r_fd)
            os.close(w_fd)
    fds_after = len(os.listdir("/proc/self/fd"))
    assert fds_after == fds_before


def test_probe_parses_rates_and_sar(monkeypatch):
    payload = json.dumps({
        "streams": [{
            "avg_frame_rate": "24000/1001",
            "r_frame_rate": "24/1",
            "width": 1920,
            "height": 1080,
            "sample_aspect_ratio": "1:1",
        }]
    })
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=payload))
    fps, aspect = probe("dummy.mp4")
    assert fps == pytest.approx(24000 / 1001)
    assert aspect == pytest.approx(16 / 9)

    payload_sar = json.dumps({
        "streams": [{
            "avg_frame_rate": "0/0",
            "r_frame_rate": "30/1",
            "width": 720,
            "height": 480,
            "sample_aspect_ratio": "32:27",
        }]
    })
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=payload_sar))
    fps2, aspect2 = probe("dummy_sar.mp4")
    assert fps2 == pytest.approx(30.0)
    assert aspect2 == pytest.approx((720 * 32) / (480 * 27))


def test_decoder_and_audio_command_flags(monkeypatch):
    captured = []

    def fake_popen(cmd, **kw):
        captured.append((cmd, kw))
        return SimpleNamespace(cmd=cmd)

    monkeypatch.setattr("aniterm.sources._ffmpeg_major_minor", lambda: (8, 0))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    decoder("clip.mp4", 12.5, 5.0, 960, 540, fps=24.0)
    audio("clip.mp4", 12.5, 5.0)

    v_cmd, v_kw = captured[0]
    assert "-threads" in v_cmd and v_cmd[v_cmd.index("-threads") + 1] == "2"
    assert "-fps_mode" in v_cmd and v_cmd[v_cmd.index("-fps_mode") + 1] == "passthrough"
    vf = v_cmd[v_cmd.index("-vf") + 1]
    assert "fps=24," in vf
    assert "scale=960:540:flags=area+accurate_rnd+full_chroma_int" in vf
    assert v_kw["stdout"] == subprocess.PIPE and v_kw["stderr"] == subprocess.PIPE

    a_cmd, _ = captured[1]
    assert a_cmd[0] == "ffplay"
    assert "-vn" in a_cmd
    assert "-sync" in a_cmd and a_cmd[a_cmd.index("-sync") + 1] == "audio"


def test_stderr_drain_no_deadlock_over_128kb():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'X' * 262144)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    drain = StderrDrain(proc.stderr, max_bytes=8192)
    assert proc.wait(timeout=5) == 0
    text = drain.text(timeout=2)
    assert len(text) == 8192 and set(text) == {"X"}


def test_play_sigwinch_refit_sync_shown_and_leave_on_error(monkeypatch):
    # Drive play() end-to-end with fake ffmpeg pipes and a pipe stdout fd.
    out_r, out_w = os.pipe()
    captured_bytes = bytearray()

    def drain_stdout():
        while True:
            chunk = os.read(out_r, 65536)
            if not chunk:
                break
            captured_bytes.extend(chunk)

    stdout_reader = threading.Thread(target=drain_stdout, daemon=True)
    stdout_reader.start()

    term_sizes = [os.terminal_size((40, 20))]
    decoder_calls = []
    sync_calls = []

    class FakeRenderer:
        def __init__(self):
            self.staging = None

        def staging_buffer(self, shape):
            self.staging = torch.empty(tuple(shape), dtype=torch.uint8)
            return self.staging

        def render_staged(self):
            h, w, _ = self.staging.shape
            r, c = h // CELL_H, w // CELL_W
            return Cells(
                np.zeros((r, c), dtype=np.int64),
                np.full((r, c, 3), 120, dtype=np.uint8),
                np.full((r, c, 3), 10, dtype=np.uint8),
            )

        def reset(self):
            pass

        def sync_shown(self, shown_cells):
            sync_calls.append(shown_cells.glyph.shape)

    class FakeProc:
        def __init__(self, stdout_r, stderr_r):
            self.stdout = os.fdopen(stdout_r, "rb", buffering=0)
            self.stderr = os.fdopen(stderr_r, "rb", buffering=0)
            self.returncode = 0
            self._killed = False

        def poll(self):
            return self.returncode if self._killed else None

        def kill(self):
            self._killed = True
            self.returncode = -signal.SIGKILL
            try:
                self.stdout.close()
            except Exception:
                pass

        def wait(self):
            return self.returncode

    def fake_decoder(path, start, duration, width, height, fps=None):
        decoder_calls.append((start, width, height))
        v_r, v_w = os.pipe()
        e_r, e_w = os.pipe()
        frame = b"\x80" * (width * height * 3)

        def feed():
            try:
                if len(decoder_calls) == 1:
                    # First segment: send 2 frames, then trigger SIGWINCH to resize down.
                    os.write(v_w, frame)
                    os.write(v_w, frame)
                    time.sleep(0.05)
                    os.kill(os.getpid(), signal.SIGWINCH)
                    # Keep pipe open briefly until killed by resize handler.
                    time.sleep(1.0)
                else:
                    # Resized segment: send 2 frames then clean EOF.
                    os.write(v_w, frame)
                    os.write(v_w, frame)
            except OSError:
                pass
            finally:
                try:
                    os.close(v_w)
                except OSError:
                    pass
                try:
                    os.close(e_w)
                except OSError:
                    pass

        threading.Thread(target=feed, daemon=True).start()
        return FakeProc(v_r, e_r)

    monkeypatch.setattr("aniterm.play.make_renderer", lambda _net: FakeRenderer())
    monkeypatch.setattr("aniterm.play.decoder", fake_decoder)
    monkeypatch.setattr("aniterm.play.shutil.get_terminal_size", lambda *a, **kw: term_sizes[0])
    monkeypatch.setattr("aniterm.play.sys.stdout", SimpleNamespace(fileno=lambda: out_w))

    args = argparse.Namespace(
        video="fake.mp4",
        net="fake.pt",
        start=1.0,
        duration=None,
        audio=False,
        stats=None,
        tolerance=2,
        perceptual=False,
        av_offset=0.0,
        sync_shown=True,
    )
    play(args, rows=20, cols=80, top=0, left=0, fps=60.0, aspect=2.0)

    os.close(out_w)
    stdout_reader.join(timeout=2)
    os.close(out_r)

    raw = bytes(captured_bytes)
    assert raw.startswith(ENTER)
    assert SYNC_CLEAR in raw
    assert raw.endswith(LEAVE)
    assert len(decoder_calls) == 2
    # Second decoder call must have started at the resized pixel dims (cols=40 -> 240, rows=10 -> 120) and start >= 1.0
    assert decoder_calls[1][0] >= 1.0
    assert decoder_calls[1][1:] == (40 * CELL_W, 10 * CELL_H)
    assert (10, 40) in sync_calls


def test_play_restores_leave_when_terminal_write_fails(monkeypatch):
    out_r, out_w = os.pipe()
    captured = bytearray()

    def drain_out():
        while True:
            chunk = os.read(out_r, 65536)
            if not chunk:
                break
            captured.extend(chunk)

    t = threading.Thread(target=drain_out, daemon=True)
    t.start()

    class BrokenDiffWriter:
        def __init__(self, fd, *a, **kw):
            self.fd = fd
            self.prev = None

        def repaint(self):
            self.prev = None

        def write(self, cells):
            raise BrokenPipeError("broken terminal")

    class FakeRenderer:
        def staging_buffer(self, shape):
            self.staging = torch.empty(tuple(shape), dtype=torch.uint8)
            return self.staging

        def render_staged(self):
            h, w, _ = self.staging.shape
            r, c = h // CELL_H, w // CELL_W
            return Cells(np.zeros((r, c), np.int64), np.zeros((r, c, 3), np.uint8), np.zeros((r, c, 3), np.uint8))

        def reset(self):
            pass

    class FakeProc:
        def __init__(self, stdout_r, stderr_r):
            self.stdout = os.fdopen(stdout_r, "rb", buffering=0)
            self.stderr = os.fdopen(stderr_r, "rb", buffering=0)
            self.returncode = 0

        def poll(self):
            return None

        def kill(self):
            self.returncode = -signal.SIGKILL

        def wait(self):
            return self.returncode

    def fake_decoder(path, start, duration, width, height, fps=None):
        v_r, v_w = os.pipe()
        e_r, e_w = os.pipe()
        frame = b"\x00" * (width * height * 3)

        def feed():
            try:
                for _ in range(4):
                    os.write(v_w, frame)
                    time.sleep(0.02)
            except OSError:
                pass
            finally:
                for fd_ in (v_w, e_w):
                    try:
                        os.close(fd_)
                    except OSError:
                        pass

        threading.Thread(target=feed, daemon=True).start()
        return FakeProc(v_r, e_r)

    monkeypatch.setattr("aniterm.play.make_renderer", lambda _net: FakeRenderer())
    monkeypatch.setattr("aniterm.play.decoder", fake_decoder)
    monkeypatch.setattr("aniterm.play.DiffWriter", BrokenDiffWriter)
    monkeypatch.setattr("aniterm.play.sys.stdout", SimpleNamespace(fileno=lambda: out_w))

    args = argparse.Namespace(
        video="fake.mp4",
        net="fake.pt",
        start=0.0,
        duration=None,
        audio=False,
        stats=None,
        tolerance=2,
        perceptual=False,
        av_offset=0.0,
        sync_shown=False,
    )
    with pytest.raises(SystemExit, match="terminal write failed"):
        play(args, rows=12, cols=20, top=0, left=0, fps=60.0, aspect=20 / 24)

    os.close(out_w)
    t.join(timeout=2)
    os.close(out_r)
    raw = bytes(captured)
    assert raw.startswith(ENTER) and raw.endswith(LEAVE)
