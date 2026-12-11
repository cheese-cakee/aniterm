"""Comprehensive end-to-end stress, fuzz, resource-hygiene, and C-oracle parity tests."""

import fcntl
import os
from pathlib import Path
import pty
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aniterm.ansi import (
    DiffWriter,
    ansi_diff_batch,
    c_encoder,
    render_cells_rgb_fast,
    to_ansi_diff,
    to_ansi_diff_bytes,
)
from aniterm.cells import Cells, render as py_render_cells
from aniterm.controls import KeyReader, _parse_stream_bytes, format_help_modal_bytes, format_hud_bytes, parse_key_bytes
from aniterm.export import export_clip, write_rgb_png
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, CHARS, detect_glyph_tier
from aniterm.play import (
    _PyDecoderReader,
    _half_block_left_half,
    _half_block_left_half_py,
    fit_grid,
    play,
)
from aniterm.sources import MediaSource, resolve_source
from aniterm.subtitles import SubtitleCue, SubtitleIndex, probe_media_info


def _open_fd_count():
    return len(os.listdir("/proc/self/fd")) if Path("/proc/self/fd").is_dir() else 0


def _make_video(path, *, dur=1.5, w=320, h=180, fps=24, audio=True, pix_fmt="yuv420p", rotate=0):
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={dur}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", pix_fmt]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    if rotate:
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-display_rotation", str(rotate),
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}:duration={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", pix_fmt,
            str(path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return path
    cmd.append(str(path))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def _set_pty_size(fd, rows, cols):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


# --- 1. C vs Python Oracle Parity Fuzz ---


def test_c_ansi_v4_byte_identical_fuzz():
    rng = np.random.default_rng(20261211)
    ng = len(CHARS)
    for trial, (rows, cols, tol, perc, rep, rev, canon) in enumerate([
        (1, 1, 0, False, True, True, True),
        (3, 5, 2, True, True, True, True),
        (5, 13, 0, True, False, True, False),
        (7, 23, 12, True, True, False, True),
        (12, 37, 255, True, True, True, True),
        (6, 17, 500, True, True, True, True),  # large tol overflow guard!
        (16, 48, 4, False, True, True, True),
    ]):
        g1 = rng.integers(0, ng, size=(rows, cols), dtype=np.int64)
        fg1 = rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8)
        bg1 = rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8)
        c1 = Cells(g1, fg1, bg1)

        # Second frame: mix of identical, slight noise (within tol), and changed cells
        g2 = g1.copy()
        fg2 = fg1.copy()
        bg2 = bg1.copy()
        noise = rng.integers(-3, 4, size=fg2.shape)
        fg2 = np.clip(fg2.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        bg2 = np.clip(bg2.astype(np.int16) - noise, 0, 255).astype(np.uint8)
        mask_chg = rng.random((rows, cols)) < 0.35
        g2[mask_chg] = rng.integers(0, ng, size=int(mask_chg.sum()), dtype=np.int64)
        c2 = Cells(g2, fg2, bg2)

        # Ensure to_ansi_diff_bytes does NOT mutate caller-owned prev c1!
        c1_g_orig, c1_fg_orig, c1_bg_orig = c1.glyph.copy(), c1.fg.copy(), c1.bg.copy()
        c_bytes, c_shown = to_ansi_diff_bytes(
            c2, prev=c1, tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon
        )
        assert np.array_equal(c1.glyph, c1_g_orig)
        assert np.array_equal(c1.fg, c1_fg_orig)
        assert np.array_equal(c1.bg, c1_bg_orig)

        py_str, _ = to_ansi_diff(
            c2, prev=c1, tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon
        )
        assert c_bytes == py_str.encode("utf-8"), f"Byte mismatch on trial {trial}"

        # Also check count-only batch diff (out == NULL) matches exact byte count and cell_bytes sum!
        sg_b, sfg_b, sbg_b, cell_b, frame_b = ansi_diff_batch(
            c2.glyph[None], c2.fg[None], c2.bg[None],
            c1.glyph[None], c1.fg[None], c1.bg[None],
            tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon,
        )
        assert int(frame_b[0]) == len(c_bytes)
        assert int(cell_b[0].sum()) == len(c_bytes)
        assert np.array_equal(sg_b[0], c_shown.glyph)
        assert np.array_equal(sfg_b[0], c_shown.fg)
        assert np.array_equal(sbg_b[0], c_shown.bg)

        # Verify DiffWriter stateful in-place aliasing matches fresh to_ansi_diff!
        w = DiffWriter(-1, rows, cols, tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon)
        n1 = w.encode(c1)
        b1 = bytes(w.buffer[:n1])
        py1, _ = to_ansi_diff(c1, prev=None, tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon)
        assert b1 == py1.encode("utf-8")
        prev_after_1 = Cells(w.prev[0].copy(), w.prev[1].copy(), w.prev[2].copy())
        n2 = w.encode(c2)
        b2 = bytes(w.buffer[:n2])
        py2, _ = to_ansi_diff(c2, prev=prev_after_1, tolerance=tol, perceptual=perc, use_rep=rep, use_reverse=rev, canon_solid=canon)
        assert b2 == py2.encode("utf-8")


def test_c_render_cells_rgb_bit_exact_and_png_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    rows, cols = 14, 29
    cells = Cells(
        rng.integers(0, len(CHARS), size=(rows, cols), dtype=np.int64),
        rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8),
    )
    c_rgb = render_cells_rgb_fast(cells, masks=ALPHA_MASKS)
    py_rgb = py_render_cells(cells, masks=ALPHA_MASKS)
    assert np.array_equal(c_rgb, py_rgb), "C rasterizer must be 0-LSB bit-exact with cells.render"

    png_path = write_rgb_png(tmp_path / "out.png", c_rgb)
    # Verify ffmpeg decodes our stdlib PNG back to exact RGB pixels!
    if shutil.which("ffmpeg"):
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(png_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True,
        )
        decoded = np.frombuffer(dec.stdout, dtype=np.uint8).reshape(c_rgb.shape)
        assert np.array_equal(decoded, c_rgb)


def test_c_half_block_left_matches_python_oracle():
    rng = np.random.default_rng(99)
    for rows, cols in [(1, 1), (4, 2), (7, 13), (24, 60)]:
        frame = rng.integers(0, 256, size=(rows * CELL_H, cols * CELL_W, 3), dtype=np.uint8)
        cells = Cells(
            rng.integers(0, len(CHARS), size=(rows, cols), dtype=np.int64),
            rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(rows, cols, 3), dtype=np.uint8),
        )
        orig_g = cells.glyph.copy()
        c_res = _half_block_left_half(frame, cells)
        py_res = _half_block_left_half_py(frame, cells)
        # Caller's cells must NEVER be mutated in-place!
        assert np.array_equal(cells.glyph, orig_g)
        assert np.array_equal(c_res.glyph, py_res.glyph)
        assert np.array_equal(c_res.fg, py_res.fg)
        assert np.array_equal(c_res.bg, py_res.bg)


# --- 2. Controls, Split-CSI Mouse Burst & Bracketed Paste Fuzz ---


def test_controls_split_sgr_mouse_and_bracketed_paste_fuzz():
    # Split an SGR mouse wheel burst across chunk boundaries: must NEVER emit phantom 'vol_up' ('0') or 'mute' ('M')!
    burst = b"\x1b[<64;120;40M" * 8
    chunks = [burst[i : i + 5] for i in range(0, len(burst), 5)]
    rem = b""
    in_paste = False
    all_acts = []
    for ch in chunks:
        acts, rem, in_paste = _parse_stream_bytes(rem + ch, hold_incomplete=True, in_paste=in_paste)
        all_acts.extend(acts)
    assert all_acts == ["seek_fwd_5"] * 8
    assert rem == b"" and not in_paste

    # Bracketed paste containing dangerous hotkeys ('qSAm09') must be completely swallowed!
    paste = b"\x1b[200~qSAm09\x1b[201~ "
    acts, rem, in_paste = _parse_stream_bytes(paste[:10], hold_incomplete=True, in_paste=False)
    assert acts == [] and in_paste is True
    acts2, rem2, in_paste2 = _parse_stream_bytes(rem + paste[10:], hold_incomplete=True, in_paste=in_paste)
    assert acts2 == ["pause"] and rem2 == b"" and in_paste2 is False

    # Ctrl-C inside unterminated paste still quits cleanly!
    acts3, _, in_paste3 = _parse_stream_bytes(b"\x1b[200~hello\x03", hold_incomplete=True, in_paste=False)
    assert acts3 == ["quit"] and in_paste3 is False

    # Tiny terminal (<22 cols) help modal & CJK HUD clipping never overflow!
    modal_b, rows = format_help_modal_bytes(10, 14)
    assert modal_b and len(rows) > 0
    cjk_hud = format_hud_bytes(24, 30, grid_rows=20, grid_cols=30, title="呪術廻戦渋谷事変テスト", show_hud=True)
    assert b"\x1b[24;1H" in cjk_hud


# --- 3. SubtitleIndex Overlapping Signs & Caching ---


def test_subtitle_index_preserves_long_overlapping_sign_and_caches():
    cues = [
        SubtitleCue(0.0, 120.0, "【渋谷事変】Sign", top=True),
        SubtitleCue(2.0, 4.0, "Short line 1"),
        SubtitleCue(10.0, 12.0, "Short line 2"),
    ]
    idx = SubtitleIndex(cues)
    # At t=11.0, BOTH the 120s sign and Short line 2 must be active!
    b1, rows1 = idx.format_overlay(11.0, 40, 120, grid_top=0, grid_rows=40, reserve_bottom=1)
    b2, rows2 = idx.format_overlay(11.5, 40, 120, grid_top=0, grid_rows=40, reserve_bottom=1)
    assert "渋谷事変".encode("utf-8") in b1
    assert b"Short line 2" in b1
    assert b1 is b2 and rows1 is rows2  # exact 1-slot cache hit!
    # At t=6.0 (between dialogue lines), long sign must STILL remain active!
    b3, _ = idx.format_overlay(6.0, 40, 120, grid_top=0, grid_rows=40, reserve_bottom=1)
    assert "渋谷事変".encode("utf-8") in b3 and b"Short line" not in b3


# --- 4. Weird Media Corpus, Rotation, 0-frame Loop Guard, Export & Live PTY Storm ---


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_weird_media_rotation_10bit_zero_frame_loop_and_export(tmp_path):
    from aniterm.subtitles import _extract_rotation

    # Rotation extraction for both side_data_list (iPhone/MP4 Display Matrix) and legacy tags
    assert _extract_rotation({"side_data_list": [{"rotation": -90}]}) == 270
    assert _extract_rotation({"tags": {"rotate": "90"}}) == 90
    rot_mp4 = _make_video(tmp_path / "rot90.mp4", dur=0.5, w=320, h=180, rotate=90, audio=False)
    info = probe_media_info(str(rot_mp4))
    assert info["aspect"] < 1.0 and info["width"] == 180 and info["height"] == 320

    # 10-bit yuv420p10le video + export MP4/split/GIF/PNG/cast with zero deadlocks
    v10 = _make_video(tmp_path / "v10.mp4", dur=0.6, w=240, h=144, pix_fmt="yuv420p10le", audio=True)
    res_mp4 = export_clip(str(v10), tmp_path / "out_split.mp4", duration=0.4, cols=40, split=True, glyph_tier="blocks", quiet=True)
    assert res_mp4["frames"] >= 5 and (tmp_path / "out_split.mp4").stat().st_size > 1000
    res_png = export_clip(str(v10), tmp_path / "snap.png", duration=0.4, cols=40, glyph_tier="blocks", quiet=True)
    assert res_png["frames"] == 1 and (tmp_path / "snap.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    res_cast = export_clip(str(v10), tmp_path / "out.cast", duration=0.3, cols=40, glyph_tier="blocks", quiet=True)
    assert res_cast["frames"] >= 4

    # Corrupt 0-frame file + --loop must NOT fork-bomb (exits immediately)!
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real mp4 file" * 10)
    ns = SimpleNamespace(
        video=str(bad), net="v3.2", start=0.0, duration=1.0, audio=False,
        tolerance=2, perceptual=True, av_offset=0.0, sync_shown=False, compile=False,
        keep_bias=0.0, lam=0.0, hud=False, offline=True, quiet=True, glyphs="blocks",
        mouse=False, loop=True, volume=100, sub_burn=False, no_subs=True,
        json_stats=False, save_history=False, stats=None,
    )
    m_fd, s_fd = pty.openpty()
    _set_pty_size(s_fd, 24, 80)
    orig_stdout = sys.stdout
    try:
        sys.stdout = open(s_fd, "wb", buffering=0)
        t0 = time.monotonic()
        with pytest.raises(SystemExit):
            play(ns, 16, 40, 0, 0, 24.0, aspect=16 / 9, source=MediaSource(video_url=str(bad), title="bad", seekable=True))
        assert (time.monotonic() - t0) < 5.0
    finally:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.stdout = orig_stdout
        os.close(m_fd)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_live_pty_sigwinch_storm_and_fd_hygiene(tmp_path):
    clip = _make_video(tmp_path / "storm.mp4", dur=3.0, w=320, h=180, audio=False)
    info = probe_media_info(str(clip))
    # Warm up one-time CUDA driver FDs before snapshotting baseline FD & VRAM counts!
    if torch.cuda.is_available():
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
    fd_before = _open_fd_count()
    vram_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    for _cycle in range(2):
        m_fd, s_fd = pty.openpty()
        _set_pty_size(s_fd, 28, 90)
        captured = bytearray()
        stop_drain = threading.Event()

        def _drain():
            while not stop_drain.is_set():
                try:
                    import select as _sel
                    r, _, _ = _sel.select([m_fd], [], [], 0.05)
                    if r:
                        chunk = os.read(m_fd, 65536)
                        if not chunk:
                            break
                        captured.extend(chunk)
                except OSError:
                    break

        drain_t = threading.Thread(target=_drain, daemon=True)
        drain_t.start()

        def _storm():
            time.sleep(0.30)
            sizes = [(8, 4), (20, 60), (36, 110), (14, 48), (26, 84)]
            for rows_s, cols_s in sizes:
                _set_pty_size(s_fd, rows_s, cols_s)
                os.kill(os.getpid(), signal.SIGWINCH)
                time.sleep(0.03)
            time.sleep(0.25)
            # Send key fuzz (HUD, A/B, pause, resume, quit)
            os.write(m_fd, b"iA  q")

        storm_t = threading.Thread(target=_storm, daemon=True)
        storm_t.start()

        orig_stdin, orig_stdout = sys.stdin, sys.stdout
        s_in = open(os.dup(s_fd), "rb", buffering=0)
        s_out = open(s_fd, "wb", buffering=0)
        try:
            sys.stdin = s_in
            sys.stdout = s_out
            ns = SimpleNamespace(
                video=str(clip), net="v3.2", start=0.0, duration=2.5, audio=False,
                tolerance=2, perceptual=True, av_offset=0.0, sync_shown=False, compile=False,
                keep_bias=0.0, lam=0.0, hud=False, offline=False, quiet=True, glyphs="blocks",
                mouse=False, loop=False, volume=100, sub_burn=False, no_subs=True,
                json_stats=False, save_history=False, stats=None,
            )
            rep = play(ns, 22, 78, 0, 0, info["fps"], aspect=info["aspect"], source=MediaSource(video_url=str(clip), title="storm"), media_info=info)
            assert rep["rendered"] >= 1
        finally:
            storm_t.join(timeout=3.0)
            stop_drain.set()
            sys.stdin = orig_stdin
            sys.stdout = orig_stdout
            s_in.close()
            s_out.close()
            drain_t.join(timeout=1.0)
            os.close(m_fd)

        assert b"\x1b[?1049l" in captured  # clean alt-screen restore

    fd_after = _open_fd_count()
    assert fd_after == fd_before, f"FD leak detected: before={fd_before}, after={fd_after}"
    if torch.cuda.is_available():
        vram_after = torch.cuda.memory_allocated()
        assert vram_after <= vram_before + 1024 * 1024, f"VRAM leak: before={vram_before}, after={vram_after}"


# --- 5. Locale, SSH, C-ABI Bounds & Python Fallback Teardown ---


def test_locale_ssh_c_abi_bounds_and_py_reader_teardown():
    # LC_ALL=C CLI commands must never raise UnicodeEncodeError
    env = dict(os.environ, LC_ALL="C", LANG="C")
    for sub in (["--version"], ["--help"], ["doctor", "--no-swatch"], ["setup"], ["history"]):
        r = subprocess.run([sys.executable, "-m", "aniterm.cli", *sub], env=env, capture_output=True)
        assert r.returncode in (0, 1), f"{sub} failed under LC_ALL=C: {r.stderr.decode(errors='replace')}"

    # SSH skips remote fc-list
    tier, reason = detect_glyph_tier({"SSH_CONNECTION": "1.2.3.4 22 5.6.7.8 54321", "TERM": "xterm-256color"})
    assert tier == "blocks" and "SSH" in reason

    # Negative/zero dims to C ABI must return error safely (no segfault)
    lib = c_encoder()
    dummy = np.zeros(4, dtype=np.uint8)
    assert lib.aniterm_parse_ansi(b"abc", 3, -5, 10, dummy.ctypes.data, dummy.ctypes.data, 1, dummy.ctypes.data, dummy.ctypes.data, dummy.ctypes.data) == -1
    assert lib.aniterm_parse_ansi(b"abc", 3, 0, 10, dummy.ctypes.data, dummy.ctypes.data, 1, dummy.ctypes.data, dummy.ctypes.data, dummy.ctypes.data) == -1

    # fit_grid zero/negative guards
    assert fit_grid(0, 24, 16 / 9) == (0, 0, 0, 0)
    assert fit_grid(80, 0, 16 / 9) == (0, 0, 0, 0)

    # stdin `-` is NOT forced is_live=True unless --live is passed
    src_stdin = resolve_source("-")
    assert src_stdin.is_stdin is True and src_stdin.is_live is False
    src_stdin_live = resolve_source("-", live=True)
    assert src_stdin_live.is_stdin is True and src_stdin_live.is_live is True

    # _PyDecoderReader clean fast teardown when pipe closes
    r_fd, w_fd = os.pipe()
    a = torch.empty((16,), dtype=torch.uint8)
    b = torch.empty((16,), dtype=torch.uint8)
    rdr = _PyDecoderReader(r_fd, 16, a, b, drop_old=False)
    os.write(w_fd, b"\x01" * 16)
    item = rdr.next(timeout_ms=1000)
    assert item is not None and item != "timeout"
    os.close(w_fd)
    t0 = time.monotonic()
    rdr.close()
    os.close(r_fd)
    assert (time.monotonic() - t0) < 0.3


# --- 6. Wave-2 Consumer Verification Regressions (CV1-CV10) ---


def test_cv_consumer_cli_sources_glyphs_and_sanitization(tmp_path, monkeypatch):
    from aniterm.cli import _build_play_parser, _interactive_launcher, main as cli_main
    from aniterm.config import get_resume_entry, save_watch_position
    from aniterm.controls import format_hud_bytes
    from aniterm.export import export_clip
    from aniterm.play import LatestFrameWriter, decoder
    from aniterm.setup_wt import terminal_config_snippets
    from aniterm.sources import build_ffmpeg_header_args, expand_inputs
    from aniterm.subtitles import SubtitleCue, format_subtitle_overlay, parse_subtitle_text, sanitize_terminal_text

    # CV2/CV3/CV4/CV10 P0: bare interactive launcher must not raise NameError on Path
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ep01.mp4").write_bytes(b"")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "q")
    assert _interactive_launcher("0.4.1", color_mode="never") == 0

    # CV2 P0: `aniterm setup --help` must not crash on %LOCALAPPDATA%
    r_setup = subprocess.run([sys.executable, "-m", "aniterm.cli", "setup", "--help"], capture_output=True, text=True)
    assert r_setup.returncode == 0 and "%LOCALAPPDATA%" in r_setup.stdout

    # CV2/CV9 P0: `aniterm bench --help` must work fast with prog="aniterm bench"
    r_bench = subprocess.run([sys.executable, "-m", "aniterm.cli", "bench", "--help"], capture_output=True, text=True)
    assert r_bench.returncode == 0 and "aniterm bench" in r_bench.stdout

    # CV2 P1: `aniterm weights download unknown` exits cleanly without traceback
    r_w = subprocess.run([sys.executable, "-m", "aniterm.cli", "weights", "download", "nonexistent_preset"], capture_output=True, text=True)
    assert r_w.returncode == 1 and "Traceback" not in r_w.stderr

    # CV3 P0: anime filenames with [brackets] must NOT fail glob expansion
    ep_file = tmp_path / "[SubsPlease] Frieren - 01 [1080p].mkv"
    ep_file.write_bytes(b"fake")
    assert expand_inputs([str(ep_file)]) == [str(ep_file)]

    # CV3 P0: capture device (webcam) must NOT receive `file:` prefix in decoder()
    seen_cmd = []
    class _FakeProc:
        stdout = stderr = None
    monkeypatch.setattr("aniterm.play.subprocess.Popen", lambda cmd, **kw: (seen_cmd.extend(cmd), _FakeProc())[1])
    src_cam = resolve_source("webcam")
    assert src_cam.is_capture is True
    decoder(src_cam.video_url, 0.0, None, 120, 60, input_args=src_cam.input_args, seekable=False, is_capture=True)
    i_idx = seen_cmd.index("-i")
    assert not seen_cmd[i_idx + 1].startswith("file:"), f"webcam got file: prefix: {seen_cmd}"

    # CV3 P1: --no-hud and --no-mouse override config defaults
    p = _build_play_parser({"hud": True, "mouse": True})
    ns = p.parse_args(["--no-hud", "--no-mouse", "x.mp4"])
    assert ns.hud is False and ns.mouse is False

    # CV3 P1: short-clip EOF clear works on clips <= 20s
    save_watch_position("/tmp/short.mp4", 9.5, duration_s=10.0, title="short", cache_root=tmp_path)
    assert get_resume_entry("/tmp/short.mp4", cache_root=tmp_path) is None
    save_watch_position("/tmp/short.mp4", 5.0, duration_s=10.0, title="short", cache_root=tmp_path)
    assert get_resume_entry("/tmp/short.mp4", cache_root=tmp_path) is not None

    # CV5/CV7 P1: ANSI/C0/C1 sanitization on HUD titles & subtitles
    dirty = "Ep1\x1b]52;c;evil\x07\x1b[2J\r\t\x9b31mClean"
    assert "\x1b" not in sanitize_terminal_text(dirty)
    assert "\x9b" not in sanitize_terminal_text(dirty)
    hud_b = format_hud_bytes(30, 100, grid_rows=28, grid_cols=100, show_hud=True, title=dirty, toast=dirty)
    assert b"]52;" not in hud_b and b"[2J" not in hud_b
    sub_b, _ = format_subtitle_overlay([SubtitleCue(0.0, 5.0, dirty)], 1.0, 30, 100)
    assert b"]52;" not in sub_b and b"[2J" not in sub_b

    # CV7 P1: ASS top-aligned style puts sign at top
    ass_top = (
        "[Script Info]\nScriptType: v4.00+\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: TopSign,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,8,10,10,10,1\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:05.00,TopSign,,0,0,0,,Chapter 1\n"
    )
    parsed_top = parse_subtitle_text(ass_top, fmt_hint="ass")
    assert parsed_top and parsed_top[0].top is True

    # CV7 P1: VS Code inside Windows Terminal -> sextants; Apple Terminal -> blocks
    tier_vsc, _ = detect_glyph_tier({"WT_SESSION": "abc", "TERM_PROGRAM": "vscode"})
    assert tier_vsc == "sextants"
    tier_mac, _ = detect_glyph_tier({"TERM_PROGRAM": "Apple_Terminal"})
    assert tier_mac == "blocks"

    # CV2 P1: setup_wt --vq1024 keeps Cascadia Mono primary
    snips = terminal_config_snippets(vq1024=True)
    assert all("Cascadia Mono" in v and "Aniterm VQ1024" in v for v in snips.values())

    # CV6 P1: build_ffmpeg_header_args skips -headers on local files
    assert build_ffmpeg_header_args({"Referer": "https://x"}, is_network=False, url="/tmp/a.m4a") == []

    # CV9 P1: export_clip validates extension upfront before loading GPU/model
    with pytest.raises(ValueError, match="unsupported export format"):
        export_clip("nonexistent.mp4", tmp_path / "out.mkv")

    # CV5/CV7 P1: LatestFrameWriter clears letterbox margins & invalidates after _emit_hud()
    invalidated = []
    written_overlays = []

    class _MockWriter:
        fd = -1
        top = 2
        left = 4
        rows = 10
        cols = 40
        prev = None
        def invalidate_rows(self, rows_set):
            invalidated.append(set(rows_set))
        def write(self, cells, overlay=b""):
            written_overlays.append(overlay)
            return len(overlay)

    hud_state = [b"\x1b[15;1H HUD ", set()]  # row 15 is in bottom letterbox margin (> top+rows=12)
    lfw = LatestFrameWriter(_MockWriter(), hud_fn=lambda: tuple(hud_state))
    lfw._emit_hud()
    assert lfw._hud_overlaid is True
    # Now expire HUD and run one video frame: margin row 15 must receive \x1b[15;1H\x1b[0m\x1b[2K!
    hud_state[0] = b""
    lfw.start()
    lfw.submit_sync(Cells(np.zeros((10, 40), dtype=np.int64), np.zeros((10, 40, 3), dtype=np.uint8), np.zeros((10, 40, 3), dtype=np.uint8)))
    lfw.close()
    assert any(b"\x1b[15;1H\x1b[0m\x1b[2K" in ov for ov in written_overlays)

    # CV10 P1: missing file in multi-file play must NOT print "ffprobe not found"
    rc_missing = cli_main(["play", str(tmp_path / "does_not_exist_12345.mp4")])
    assert rc_missing == 1


def test_cv4_ytdlp_atomic_staging_no_cache_poison(tmp_path, monkeypatch):
    from aniterm.sources import _resolve_ytdlp_cached, media_cache_dir

    # Simulate yt-dlp writing partial .f248.webm and failing mid-download: cache dir must stay spotless!
    def _failing_run(cmd, **kw):
        out_idx = cmd.index("-o") + 1
        out_dir = Path(cmd[out_idx]).parent
        (out_dir / "deadbeef.f248.webm").write_bytes(b"partial-video")
        (out_dir / "deadbeef.part-Frag1").write_bytes(b"partial-frag")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="network reset")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _failing_run)
    with pytest.raises(RuntimeError, match="yt-dlp failed"):
        _resolve_ytdlp_cached("https://example.com/watch?v=test123", cache_root=tmp_path, quiet=True)
    # Cache directory must have ZERO leftover partial files or temp dirs!
    cdir = media_cache_dir(tmp_path)
    assert list(cdir.iterdir()) == []


def test_interactive_hub_persistent_loop(tmp_path, monkeypatch):
    from aniterm import cli as cli_mod
    from aniterm.cli import _hub_parse_line, _interactive_launcher

    assert _hub_parse_line('aniterm "My Anime [01].mkv" --preset smooth') == ["My Anime [01].mkv", "--preset", "smooth"]
    assert _hub_parse_line("   ") == []
    assert _hub_parse_line('"unterminated.mp4') == ["unterminated.mp4"]

    sub = tmp_path / "anime"
    sub.mkdir()
    ep1 = sub / "ep01.mp4"
    ep1.write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    dispatched = []
    orig_main = cli_mod.main

    def _spy_main(argv=None):
        dispatched.append(list(argv or []))
        if argv and argv[0] == "demo" and "--help" in argv:
            raise SystemExit(0)
        return 0

    monkeypatch.setattr(cli_mod, "main", _spy_main)
    inputs = iter([
        "?",
        "ls",
        "cd anime",
        "1",
        "aniterm demo --help",
        "doctor --no-swatch",
        "q",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    try:
        rc = _interactive_launcher("0.4.1", color_mode="never")
        assert rc == 0
    finally:
        monkeypatch.setattr(cli_mod, "main", orig_main)

    assert dispatched == [
        ["play", str(ep1)],
        ["demo", "--help"],
        ["doctor", "--no-swatch"],
    ]


