"""Play a video in the terminal with the learned renderer, then report what the terminal could keep up with.

Usage: python -m aniterm.play VIDEO [--net CKPT] [--start S] [--duration D] [--audio] [--stats FILE]
The picture fills the terminal at the video's aspect ratio. Needs truecolor and a font with the sextant
glyphs (U+1FB00-1FB3B), such as Cascadia Mono 2404 or later.
"""

import argparse
import collections
import copy
import ctypes
import functools
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from aniterm.ansi import DiffWriter, tables_for_net
from aniterm.cells import Cells, render, to_uint8
from aniterm.controls import KeyReader, format_hud_bytes
from aniterm.fast import GraphRenderer
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.net import COLOUR_RANGE, NetRenderer, load_net, with_keep
from aniterm.soft_render import glyph_masks
from aniterm.weights import DEFAULT_PRESET, MODEL_PRESETS

MIN_ROWS = 12
ENTER = b"\x1b[?1049h\x1b[?25l\x1b[0m\x1b[2J"  # alternate screen, hide cursor, reset SGR, clear
CLEAR = b"\x1b[0m\x1b[2J"
SYNC_CLEAR = b"\x1b[?2026h\x1b[0m\x1b[2J\x1b[?2026l"
LEAVE = b"\x1b[0m\x1b[?25h\x1b[?1049l"
DEFAULT_NET = DEFAULT_PRESET  # auto-downloads verified aniterm_v32.safetensors from GitHub Releases into ~/.cache/aniterm
PLAYER_LIBRARY = Path(__file__).with_name("_player.so")
STDERR_MAX_BYTES = 8192


class ReaderStats(ctypes.Structure):
    _fields_ = [
        ("frames_read", ctypes.c_uint64),
        ("frames_delivered", ctypes.c_uint64),
        ("frames_dropped", ctypes.c_uint64),
        ("last_frame_index", ctypes.c_uint64),
        ("last_arrival_ns", ctypes.c_int64),
        ("eof", ctypes.c_int),
        ("error_errno", ctypes.c_int),
    ]


@functools.cache
def c_player():
    """The C playback reader from csrc/player.c; compiled as aniterm/_player.so."""
    lib = ctypes.CDLL(str(PLAYER_LIBRARY), use_errno=True)
    lib.aniterm_reader_create.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_reader_create.restype = ctypes.c_void_p
    lib.aniterm_reader_create_ex.argtypes = [
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.aniterm_reader_create_ex.restype = ctypes.c_void_p
    lib.aniterm_reader_next.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.aniterm_reader_next.restype = ctypes.c_int
    lib.aniterm_reader_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ReaderStats)]
    lib.aniterm_reader_stats.restype = None
    lib.aniterm_reader_close.argtypes = [ctypes.c_void_p]
    lib.aniterm_reader_close.restype = None
    return lib


class DecoderReader:
    """Zero-copy double-buffered C frame reader over a rawvideo pipe."""

    def __init__(self, fd, frame_bytes, staging_a=None, staging_b=None, drop_old=True):
        self.lib = c_player()
        ptr_a = ctypes.c_void_p(staging_a) if staging_a else None
        ptr_b = ctypes.c_void_p(staging_b) if staging_b else None
        self._ptr = self.lib.aniterm_reader_create_ex(
            int(fd), int(frame_bytes), ptr_a, ptr_b, int(bool(drop_old))
        )
        if not self._ptr:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err) or "aniterm_reader_create_ex failed")

    def next(self, timeout_ms=-1):
        """Returns (slot, frame_index, arrival_ns), None on EOF, or 'timeout' if timeout_ms elapsed."""
        if not self._ptr:
            return None
        slot = ctypes.c_int()
        buf_ptr = ctypes.c_void_p()
        frame_index = ctypes.c_uint64()
        arrival_ns = ctypes.c_int64()
        rc = self.lib.aniterm_reader_next(
            self._ptr,
            int(timeout_ms),
            ctypes.byref(slot),
            ctypes.byref(buf_ptr),
            ctypes.byref(frame_index),
            ctypes.byref(arrival_ns),
        )
        if rc == 1:
            return slot.value, frame_index.value, arrival_ns.value
        if rc == 0:
            return None
        if rc == -2:
            return "timeout"
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err) or "aniterm_reader_next failed")

    def stats(self):
        st = ReaderStats()
        if self._ptr:
            self.lib.aniterm_reader_stats(self._ptr, ctypes.byref(st))
        return st

    def close(self):
        if getattr(self, "_ptr", None):
            self.lib.aniterm_reader_close(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def write_all(fd, data):
    """Write all bytes in `data` to file descriptor `fd`, retrying EINTR and partial writes."""
    view = memoryview(data)
    written = 0
    while written < len(view):
        try:
            n = os.write(fd, view[written:])
        except InterruptedError:
            continue
        if n <= 0:
            raise OSError(5, "short write returned 0 bytes")
        written += n


class StderrDrain(threading.Thread):
    """Drains a subprocess's stderr in a bounded daemon thread so pipe buffers never deadlock."""

    def __init__(self, stream, max_bytes=STDERR_MAX_BYTES):
        super().__init__(daemon=True)
        self.stream = stream
        self.max_bytes = max_bytes
        self._chunks = collections.deque()
        self._total = 0
        self._lock = threading.Lock()
        if stream is not None:
            self.start()

    def run(self):
        try:
            while True:
                chunk = self.stream.read(4096)
                if not chunk:
                    break
                with self._lock:
                    self._chunks.append(chunk)
                    self._total += len(chunk)
                    while self._total > self.max_bytes and self._chunks:
                        excess = self._total - self.max_bytes
                        head = self._chunks[0]
                        if len(head) <= excess:
                            self._chunks.popleft()
                            self._total -= len(head)
                        else:
                            self._chunks[0] = head[excess:]
                            self._total -= excess
                            break
        except Exception:
            pass

    def text(self, timeout=1.0):
        if self.stream is not None and self.is_alive():
            self.join(timeout)
        with self._lock:
            return b"".join(self._chunks).decode(errors="replace").strip()


class CpuRenderer:
    """Fast vectorized CPU renderer matching NetRenderer behind the staging buffer interface."""

    def __init__(self, net, lam=0.0, keep_bias=0.0):
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        self.net = copy.deepcopy(net).eval()
        self.version = int(getattr(self.net, "version", 1))
        self.keep_bias = float(keep_bias)
        if self.version >= 2:
            self.net_renderer = NetRenderer(self.net, lam=lam, keep_bias=keep_bias)
            self.renderer = self.net_renderer
            self.staging = None
            self.prev = None
            return
        self.net = self.net.to(memory_format=torch.channels_last)
        self.renderer = self.net
        self.prior_scale = float(self.net.prior_scale.item())

        masks = glyph_masks(torch.device("cpu"), alpha=False)[:self.net.n_glyphs]  # (G, 72) binary masks for v1
        self.masks = masks
        self.masks_T = masks.t().contiguous()  # (72, G)
        self.n_glyphs = masks.shape[0]
        self.cell_area = masks.shape[1]

        self.a = (masks * masks).sum(1)
        self.b = (masks * (1.0 - masks)).sum(1)
        self.c = ((1.0 - masks) ** 2).sum(1)
        self.det = self.a * self.c - self.b * self.b
        self.is_binary = bool((self.b == 0).all().item())
        self.inv_a = torch.where(self.a > 0, 1.0 / self.a.clamp(min=1.0), torch.zeros_like(self.a))
        self.inv_c = torch.where(self.c > 0, 1.0 / self.c.clamp(min=1.0), torch.zeros_like(self.c))
        self.masks_bool = masks > 0.5 if self.is_binary else None

        self.staging = None
        self.prev = None

    def staging_buffer(self, shape):
        shape = tuple(shape)
        if self.staging is None or tuple(self.staging.shape) != shape:
            self.staging = torch.empty(shape, dtype=torch.uint8)
        return self.staging

    def reset(self):
        self.prev = None
        if self.version >= 2:
            self.net_renderer.reset()

    def set_keep_bias(self, keep_bias):
        self.keep_bias = float(keep_bias)
        if self.version >= 2:
            self.net_renderer.set_keep_bias(self.keep_bias)

    def _cells_to_shown_flat(self, cells):
        rows, cols = cells.glyph.shape
        n_cells = rows * cols
        g_flat = torch.from_numpy(np.ascontiguousarray(cells.glyph, dtype=np.int64)).reshape(n_cells)
        fg_f = torch.from_numpy(np.ascontiguousarray(cells.fg)).to(torch.float32).div_(255.0).reshape(rows, cols, 1, 3)
        bg_f = torch.from_numpy(np.ascontiguousarray(cells.bg)).to(torch.float32).div_(255.0).reshape(rows, cols, 1, 3)
        if self.masks_bool is not None:
            m_sel = self.masks_bool[g_flat].reshape(rows, cols, self.cell_area, 1)
            shown = torch.where(m_sel, fg_f, bg_f)
        else:
            m_sel = self.masks[g_flat].reshape(rows, cols, self.cell_area, 1)
            shown = m_sel * fg_f + (1.0 - m_sel) * bg_f
        return shown.reshape(1, rows, cols, 3 * self.cell_area).mul_(2.0).sub_(1.0)

    def sync_shown(self, shown_cells):
        """Update prev_shown state to the actual tolerance-snapped cells displayed on the terminal."""
        if self.version >= 2:
            self.net_renderer.sync_shown(shown_cells)
            self.prev = self.net_renderer.prev
            return
        if self.prev is None or shown_cells is None:
            return
        prev_b_flat, _, _, prev_cells = self.prev
        if prev_cells is None or shown_cells.glyph.shape != prev_cells.glyph.shape:
            return
        with torch.inference_mode():
            s_flat = self._cells_to_shown_flat(shown_cells)
            g_t = torch.from_numpy(np.ascontiguousarray(shown_cells.glyph, dtype=np.int64))[None]
        self.prev = (prev_b_flat, s_flat, g_t, shown_cells)

    def __call__(self, image):
        buf = self.staging_buffer(image.shape)
        np.copyto(buf.numpy(), image)
        return self.render_staged()

    def render_staged(self):
        if self.version >= 2:
            with torch.inference_mode():
                out = self.net_renderer(self.staging.numpy())
            self.prev = self.net_renderer.prev
            return out
        with torch.inference_mode():
            h, w, _ = self.staging.shape
            rows, cols = h // CELL_H, w // CELL_W
            n_cells = rows * cols

            img_f = self.staging.to(torch.float32).mul_(1.0 / 255.0)
            blocks = img_f.reshape(rows, CELL_H, cols, CELL_W, 3).permute(0, 2, 1, 3, 4)
            b_flat = blocks.reshape(1, rows, cols, 3 * self.cell_area).mul(2.0).sub_(1.0)
            px = blocks.permute(0, 1, 4, 2, 3).reshape(n_cells * 3, self.cell_area).contiguous()

            sum_in = (px @ self.masks_T).reshape(n_cells, 3, self.n_glyphs)
            px_sum = px.sum(1).reshape(n_cells, 3, 1)
            sum_out = px_sum - sum_in
            energy = (px * px).sum(1).reshape(n_cells, 3).sum(1, keepdim=True)

            if self.is_binary:
                explained = (sum_in * sum_in).sum(1) * self.inv_a[None, :] + (sum_out * sum_out).sum(1) * self.inv_c[None, :]
            else:
                valid = self.det > 1e-6
                det_safe = self.det.clamp(min=1e-6)[None, None, :]
                fg_all = (self.c[None, None, :] * sum_in - self.b[None, None, :] * sum_out) / det_safe
                bg_all = (self.a[None, None, :] * sum_out - self.b[None, None, :] * sum_in) / det_safe
                cell_mean = px_sum / float(self.cell_area)
                fg_all = torch.where(valid[None, None, :], fg_all, cell_mean)
                bg_all = torch.where(valid[None, None, :], bg_all, cell_mean)
                explained = (fg_all * sum_in + bg_all * sum_out).sum(1)

            errors = (energy - explained).clamp(min=0.0) / float(self.cell_area)
            rel = ((errors - errors.amin(-1, keepdim=True)) / (errors.std(-1, keepdim=True) + 1e-4)).reshape(
                1, rows, cols, self.n_glyphs
            )

            if self.prev is None:
                prev_b_flat, prev_s_flat, prev_glyph, prev_cells = b_flat, b_flat, None, None
            else:
                prev_b_flat, prev_s_flat, prev_glyph, prev_cells = self.prev

            feats = (
                torch.cat((b_flat, prev_b_flat, prev_s_flat, rel.clamp(max=10.0) / 5.0), -1)
                .permute(0, 3, 1, 2)
                .contiguous(memory_format=torch.channels_last)
            )
            hidden = self.net.blocks(self.net.stem(feats))
            base = self.net.glyph_head(hidden).permute(0, 2, 3, 1) - self.prior_scale * rel
            keep = torch.nn.functional.softplus(self.net.keep_head(hidden))[:, 0] + self.keep_bias
            hold = self.net.hold_head(hidden)[:, 0]
            shift = (torch.tanh(self.net.colour_head(hidden)) * COLOUR_RANGE).permute(0, 2, 3, 1)[0]

            glyph = with_keep(base, keep, prev_glyph).argmax(-1)
            g_flat = glyph.reshape(n_cells)
            idx = torch.arange(n_cells)

            if self.is_binary:
                nin_sel = self.a[g_flat]
                nout_sel = self.c[g_flat]
                fg_sel = sum_in[idx, :, g_flat] / nin_sel.clamp(min=1.0)[:, None]
                bg_sel = sum_out[idx, :, g_flat] / nout_sel.clamp(min=1.0)[:, None]
                fg_sel = torch.where(nin_sel[:, None] == 0, bg_sel, fg_sel).reshape(rows, cols, 3)
                bg_sel = torch.where(nout_sel[:, None] == 0, fg_sel.reshape(n_cells, 3), bg_sel).reshape(rows, cols, 3)
            else:
                fg_sel = fg_all[idx, :, g_flat].reshape(rows, cols, 3)
                bg_sel = bg_all[idx, :, g_flat].reshape(rows, cols, 3)

            fg_sel = (fg_sel + shift[..., :3]).clamp(0.0, 1.0)
            bg_sel = (bg_sel + shift[..., 3:]).clamp(0.0, 1.0)
            cells = Cells(glyph[0].numpy(), to_uint8((fg_sel * 255.0).numpy()), to_uint8((bg_sel * 255.0).numpy()))

            if prev_cells is not None:
                skip = (hold[0] > 0).numpy()
                cells = Cells(
                    np.where(skip, prev_cells.glyph, cells.glyph),
                    np.where(skip[..., None], prev_cells.fg, cells.fg),
                    np.where(skip[..., None], prev_cells.bg, cells.bg),
                )
                glyph = torch.from_numpy(cells.glyph)[None]

            s_flat = self._cells_to_shown_flat(cells)
            self.prev = (b_flat, s_flat, glyph, cells)
            return cells


def cuda_kernels_built():
    """Return True when both compiled CUDA shared libraries (_glyph_kernels.so & _features_tc.so) exist."""
    from aniterm import fast as fast_mod
    from aniterm import features_tc as tc_mod

    return fast_mod.KERNEL_LIBRARY.is_file() and tc_mod.KERNEL_LIBRARY.is_file()


class TorchRendererAdapter:
    """Thin staging-buffer adapter around NetRenderer for CUDA-without-nvcc fallback."""

    def __init__(self, net, lam=0.0, keep_bias=0.0):
        self.net = net
        self.net_renderer = NetRenderer(net, lam=lam, keep_bias=keep_bias)
        self.staging = None

    def staging_buffer(self, shape):
        shape = tuple(shape)
        if self.staging is None or tuple(self.staging.shape) != shape:
            self.staging = torch.empty(shape, dtype=torch.uint8)
        return self.staging

    def reset(self):
        self.net_renderer.reset()

    def set_keep_bias(self, keep_bias):
        self.net_renderer.set_keep_bias(keep_bias)

    def set_lambda(self, lam):
        self.net_renderer.set_lambda(lam)

    def sync_shown(self, shown_cells):
        self.net_renderer.sync_shown(shown_cells)

    def render_staged(self):
        return self.net_renderer(self.staging.numpy())


def make_renderer(net_path, compile=False, lam=0.0, keep_bias=0.0, offline=False):
    """The fp16 CUDA-graph renderer when CUDA + kernels are present; PyTorch CUDA or CPU fallback otherwise."""
    if torch.cuda.is_available():
        net = load_net(net_path, offline=offline)
        if cuda_kernels_built():
            return GraphRenderer(net, half=True, compile=compile, lam=lam, keep_bias=keep_bias)
        print(
            "[aniterm] CUDA kernels not built; using slower PyTorch CUDA fallback (run `make cuda` for 200+ fps).",
            file=sys.stderr,
        )
        return TorchRendererAdapter(net, lam=lam, keep_bias=keep_bias)
    print("no CUDA GPU: rendering on the CPU, so expect a low frame rate; a smaller window helps", file=sys.stderr)
    return CpuRenderer(load_net(net_path, device="cpu", offline=offline), lam=lam, keep_bias=keep_bias)


def probe(path):
    """(frames per second, display width / height) of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,width,height,sample_aspect_ratio",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise ValueError(f"{path}: no video stream")
    stream = streams[0]
    sar_num, sar_den = 1, 1
    sar = stream.get("sample_aspect_ratio")
    if sar and ":" in sar:
        sn, _, sd = sar.partition(":")
        if sn.isdigit() and sd.isdigit() and int(sn) > 0 and int(sd) > 0:
            sar_num, sar_den = int(sn), int(sd)
    aspect = (stream["width"] * sar_num) / (stream["height"] * sar_den)
    # avg_frame_rate paces variable-rate files correctly; r_frame_rate is the fallback when it is 0/0.
    for rate in (stream.get("avg_frame_rate"), stream.get("r_frame_rate")):
        num, _, den = (rate or "0/0").partition("/")
        if int(num) > 0 and int(den or 1) > 0:
            return int(num) / int(den or 1), aspect
    raise ValueError(f"{path}: no usable frame rate")


def fit_grid(term_cols, term_rows, aspect):
    """(rows, cols, top, left): the largest picture of 12x6-pixel cells with the given aspect, centred."""
    # A picture of R rows and C cols is 6C x 12R pixels, so its aspect is C / (2R).
    rows = min(term_rows, int(term_cols / (2 * aspect)))
    cols = min(term_cols, round(2 * aspect * rows))
    return rows, cols, (term_rows - rows) // 2, (term_cols - cols) // 2


def decoder(path, start, duration, width, height, fps=None):
    """ffmpeg writing rgb24 frames of the picture's pixel size to a pipe, with PTS-safe CFR and accurate scaling."""
    vf = f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int"
    if fps is not None:
        vf = f"fps={fps:.6g},{vf}"
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def audio(path, start, duration):
    cmd = ["ffplay", "-v", "error", "-nodisp", "-autoexit", "-vn", "-sync", "audio", "-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    return subprocess.Popen(cmd + [str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def stats(name, samples):
    q = np.percentile(samples, [25, 50, 75, 99]) if samples else [0] * 4
    return {name: {"median": round(q[1], 3), "iqr": [round(q[0], 3), round(q[2], 3)], "p99": round(q[3], 3)}}


def make_diff_writer(fd, rows, cols, top, left, tolerance, perceptual=False, custom_tables=None):
    """Construct DiffWriter, passing optional `perceptual` and `custom_tables` when supported."""
    params = inspect.signature(DiffWriter.__init__).parameters
    kwargs = {}
    if "perceptual" in params:
        kwargs["perceptual"] = perceptual
    if "custom_tables" in params and custom_tables is not None:
        kwargs["custom_tables"] = custom_tables
    return DiffWriter(fd, rows, cols, top, left, tolerance, **kwargs)


class LatestFrameWriter(threading.Thread):
    """Writes the newest rendered frame whenever the terminal is ready, so a terminal stall skips frames
    instead of holding up rendering. The C encode and write release the GIL, so this runs in parallel.
    A write error stops the thread and is kept in `error` for the main thread to raise."""

    def __init__(self, writer, hud_fn=None):
        super().__init__(daemon=True)
        self.writer, self.ready = writer, threading.Condition()
        self.hud_fn = hud_fn
        self.pending, self.closed, self.error = None, False, None
        self.hud_dirty = False
        self.repaint = threading.Event()
        self.sizes, self.write_ms, self.superseded = [], [], 0
        self.latest_shown = None
        self._done_seq = 0

    def submit(self, cells):
        with self.ready:
            self.superseded += self.pending is not None
            self.pending = cells
            self.ready.notify()

    def clear_pending(self):
        """Drop any queued pre-seek frame and reset latest_shown so closed-loop sync never uses stale cells."""
        with self.ready:
            self.pending = None
            self.latest_shown = None

    def refresh_hud(self):
        """Request an immediate synchronized HUD repaint (used while paused or toggling HUD/help)."""
        with self.ready:
            if not self.closed:
                self.hud_dirty = True
                self.ready.notify_all()

    def submit_sync(self, cells):
        """Submit cells and wait until encoded/written, returning the actual shown Cells snapshot."""
        with self.ready:
            if self.closed:
                return None
            target = self._done_seq + 1
            self.superseded += self.pending is not None
            self.pending = cells
            self.ready.notify_all()
            while self._done_seq < target and not self.closed:
                self.ready.wait()
            return self.latest_shown

    def close(self, timeout=2.0):
        """Stop after the pending frame; give up after timeout so a terminal that stopped reading cannot hang
        shutdown (the thread is a daemon and is abandoned)."""
        with self.ready:
            self.closed = True
            self.ready.notify_all()
        self.join(timeout)

    def _emit_hud(self):
        if self.hud_fn is None:
            return
        hud = self.hud_fn()
        if not hud:
            return
        wfd = getattr(self.writer, "fd", None)
        if isinstance(wfd, int) and wfd >= 0:
            write_all(wfd, b"\x1b[?2026h" + hud + b"\x1b[?2026l")

    def run(self):
        while True:
            with self.ready:
                while self.pending is None and not self.hud_dirty and not self.closed:
                    self.ready.wait()
                if self.pending is None and not self.hud_dirty:
                    return
                cells, self.pending = self.pending, None
                hud_only = cells is None and self.hud_dirty
                self.hud_dirty = False
            try:
                if hud_only:
                    self._emit_hud()
                    continue
                if self.repaint.is_set():
                    # Clear inside synchronized update (?2026h/l) and reset diff state before repainting.
                    self.repaint.clear()
                    wfd = getattr(self.writer, "fd", None)
                    if isinstance(wfd, int) and wfd >= 0:
                        write_all(wfd, SYNC_CLEAR)
                    if hasattr(self.writer, "repaint"):
                        self.writer.repaint()
                start = time.perf_counter()
                self.sizes.append(self.writer.write(cells))
                self.write_ms.append((time.perf_counter() - start) * 1e3)
                self._emit_hud()
                prev = getattr(self.writer, "prev", None)
                shown = Cells(prev[0].copy(), prev[1].copy(), prev[2].copy()) if prev is not None else None
                with self.ready:
                    self.latest_shown = shown
                    self._done_seq += 1
                    self.ready.notify_all()
            except Exception as error:
                with self.ready:
                    self.error, self.closed, self.pending = error, True, None
                    self.ready.notify_all()
                return


def _alloc_staging_pair(renderer, shape):
    pin = torch.cuda.is_available() and hasattr(renderer, "graph")
    if pin:
        return (
            torch.empty(shape, dtype=torch.uint8).pin_memory(),
            torch.empty(shape, dtype=torch.uint8).pin_memory(),
        )
    return (
        torch.empty(shape, dtype=torch.uint8),
        torch.empty(shape, dtype=torch.uint8),
    )


def play(args, rows, cols, top, left, fps, aspect=None):
    if aspect is None:
        aspect = cols / (2 * rows)
    perceptual = bool(getattr(args, "perceptual", False))
    av_offset_s = float(getattr(args, "av_offset", 0.0)) / 1000.0
    sync_shown = bool(getattr(args, "sync_shown", False))
    compile_net = bool(getattr(args, "compile", False))
    lam = float(getattr(args, "lam", 0.0))
    keep_bias = float(getattr(args, "keep_bias", 0.0))
    offline = bool(getattr(args, "offline", False))
    quiet = bool(getattr(args, "quiet", False))
    show_hud = bool(getattr(args, "hud", False))
    show_help = False
    paused = False
    muted = False
    step_once = False
    user_quit = False

    width, height = cols * CELL_W, rows * CELL_H
    renderer_kw = {}
    if compile_net:
        renderer_kw["compile"] = True
    if lam != 0.0:
        renderer_kw["lam"] = lam
    if keep_bias != 0.0:
        renderer_kw["keep_bias"] = keep_bias
    if offline:
        renderer_kw["offline"] = True
    renderer = make_renderer(args.net, **renderer_kw)
    custom_tables = tables_for_net(getattr(renderer, "net", None))
    renderer.staging_buffer((height, width, 3))
    # The first render pays for CUDA and cuDNN setup; do it before the clock starts, then forget it.
    renderer.render_staged()
    renderer.reset()

    fd = sys.stdout.fileno()
    term_size = shutil.get_terminal_size((cols, rows))
    term_rows, term_cols = term_size.lines, term_size.columns

    sound, decode_error = None, None
    render_ms, late, rendered = [], 0, 0
    total_written_sizes, total_write_ms, total_superseded, total_reader_dropped = [], [], 0, 0
    start, segment_start, segment_base_index = None, None, 0
    segment_media_start = float(args.start)
    media_pos_s = float(args.start)
    active_play_s = 0.0
    play_chunk_start = None
    winch_pending = False

    def _hud_bytes():
        if not (show_hud or show_help or paused):
            return b""
        med_ms = float(np.median(render_ms[-32:])) if render_ms else 0.0
        recent_sizes = output.sizes[-32:] if output.sizes else total_written_sizes[-32:]
        med_kb = float(np.median(recent_sizes)) / 1000.0 if recent_sizes else 0.0
        elapsed_now = active_play_s + ((time.perf_counter() - play_chunk_start) if play_chunk_start is not None else 0.0)
        written_now = len(total_written_sizes) + len(output.sizes)
        fps_now = written_now / elapsed_now if elapsed_now > 0.05 else fps
        return format_hud_bytes(
            term_rows,
            term_cols,
            grid_rows=rows,
            grid_cols=cols,
            media_pos_s=media_pos_s,
            paused=paused,
            muted=muted,
            audio_enabled=bool(args.audio),
            keep_bias=keep_bias,
            av_offset_ms=av_offset_s * 1000.0,
            fps_val=fps_now,
            render_ms_med=med_ms,
            kb_med=med_kb,
            show_hud=show_hud,
            show_help=show_help,
        )

    output = LatestFrameWriter(
        make_diff_writer(fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables),
        hud_fn=_hud_bytes,
    )
    video = decoder(args.video, args.start, args.duration, width, height, fps=fps)
    stderr_drain = StderrDrain(video.stderr)
    frame_bytes = height * width * 3
    staging_pair = _alloc_staging_pair(renderer, (height, width, 3))
    reader = DecoderReader(
        video.stdout.fileno(),
        frame_bytes,
        staging_pair[0].data_ptr(),
        staging_pair[1].data_ptr(),
        drop_old=False,
    )

    def _stop_media(stop_audio=True):
        nonlocal total_reader_dropped, sound
        if reader is not None:
            total_reader_dropped += reader.stats().frames_dropped
            reader.close()
        if video is not None:
            if video.poll() is None:
                video.kill()
            video.wait()
        if stderr_drain is not None:
            stderr_drain.text(timeout=0.5)
        if stop_audio and sound is not None:
            if sound.poll() is None:
                sound.kill()
            sound.wait()
            sound = None

    def _respawn_media(target_pos_s, with_audio=True):
        nonlocal video, stderr_drain, reader, sound, segment_start, segment_base_index, segment_media_start, media_pos_s
        nonlocal active_play_s, play_chunk_start
        if play_chunk_start is not None:
            active_play_s += time.perf_counter() - play_chunk_start
            play_chunk_start = None
        target_pos_s = max(0.0, float(target_pos_s))
        _stop_media(stop_audio=True)
        renderer.reset()
        output.clear_pending()
        output.repaint.set()
        rem_dur = max(0.0, args.duration - active_play_s) if args.duration is not None else None
        segment_media_start = target_pos_s
        media_pos_s = target_pos_s
        video = decoder(args.video, target_pos_s, rem_dur, width, height, fps=fps)
        stderr_drain = StderrDrain(video.stderr)
        reader = DecoderReader(
            video.stdout.fileno(),
            frame_bytes,
            staging_pair[0].data_ptr(),
            staging_pair[1].data_ptr(),
            drop_old=False,
        )
        t_before = time.perf_counter()
        sound = audio(args.video, target_pos_s, rem_dur) if (with_audio and args.audio and not muted) else None
        t_after = time.perf_counter()
        audio_spawn = (t_after - t_before) if sound is not None else 0.0
        segment_start = t_after + av_offset_s - audio_spawn
        segment_base_index = 0
        play_chunk_start = None if paused else t_after

    def _handle_actions(actions):
        nonlocal paused, muted, step_once, user_quit, show_hud, show_help, keep_bias, av_offset_s
        nonlocal active_play_s, play_chunk_start, sound
        for act in actions:
            if act == "quit":
                user_quit = True
                return True
            if act == "pause":
                if not paused:
                    if play_chunk_start is not None:
                        active_play_s += time.perf_counter() - play_chunk_start
                        play_chunk_start = None
                    paused = True
                    # Kill audio cleanly on pause (never SIGSTOP ffplay over PulseAudio/WSLg).
                    if sound is not None:
                        if sound.poll() is None:
                            sound.kill()
                        sound.wait()
                        sound = None
                    output.refresh_hud()
                else:
                    paused = False
                    step_once = False
                    _respawn_media(media_pos_s, with_audio=True)
                    return True
            elif act == "step":
                if not paused:
                    if play_chunk_start is not None:
                        active_play_s += time.perf_counter() - play_chunk_start
                        play_chunk_start = None
                    paused = True
                    if sound is not None:
                        if sound.poll() is None:
                            sound.kill()
                        sound.wait()
                        sound = None
                step_once = True
                return True
            elif act in ("seek_back_5", "seek_fwd_5", "seek_back_1", "seek_fwd_1", "seek_back_60", "seek_fwd_60"):
                deltas = {
                    "seek_back_5": -5.0,
                    "seek_fwd_5": 5.0,
                    "seek_back_1": -1.0,
                    "seek_fwd_1": 1.0,
                    "seek_back_60": -60.0,
                    "seek_fwd_60": 60.0,
                }
                new_pos = max(0.0, media_pos_s + deltas[act])
                if paused:
                    _respawn_media(new_pos, with_audio=False)
                    step_once = True
                else:
                    _respawn_media(new_pos, with_audio=True)
                return True
            elif act == "mute":
                muted = not muted
                if muted and sound is not None:
                    if sound.poll() is None:
                        sound.kill()
                    sound.wait()
                    sound = None
                elif not muted and not paused and args.audio:
                    _respawn_media(media_pos_s, with_audio=True)
                    return True
                output.refresh_hud()
            elif act in ("keep_plus", "keep_minus"):
                keep_bias = round(min(10.0, max(0.0, keep_bias + (0.5 if act == "keep_plus" else -0.5))), 2)
                if hasattr(renderer, "set_keep_bias"):
                    renderer.set_keep_bias(keep_bias)
                output.refresh_hud()
            elif act in ("av_plus", "av_minus"):
                av_offset_s += 0.025 if act == "av_plus" else -0.025
                if not paused and args.audio and not muted:
                    _respawn_media(media_pos_s, with_audio=True)
                    return True
                output.refresh_hud()
            elif act == "hud":
                show_hud = not show_hud
                if show_hud:
                    show_help = False
                if not (show_hud or show_help or paused):
                    output.repaint.set()
                else:
                    output.refresh_hud()
            elif act == "help":
                show_help = not show_help
                if not (show_hud or show_help or paused):
                    output.repaint.set()
                else:
                    output.refresh_hud()
        return False

    def _on_winch(*_):
        nonlocal winch_pending
        winch_pending = True

    key_reader = KeyReader()
    previous_winch = signal.signal(signal.SIGWINCH, _on_winch)
    previous_tstp = None
    if hasattr(signal, "SIGTSTP"):
        def _on_tstp(*_):
            key_reader.suspend()
            write_all(fd, LEAVE)
            signal.signal(signal.SIGTSTP, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTSTP)

        def _on_cont(*_):
            nonlocal winch_pending
            signal.signal(signal.SIGTSTP, _on_tstp)
            key_reader.resume()
            write_all(fd, ENTER)
            output.repaint.set()
            winch_pending = True

        previous_tstp = signal.signal(signal.SIGTSTP, _on_tstp)
        previous_cont = signal.signal(signal.SIGCONT, _on_cont)
    else:
        previous_cont = None

    try:
        key_reader.__enter__()
        write_all(fd, ENTER)
        output.start()
        while not user_quit:
            if winch_pending:
                winch_pending = False
                size = shutil.get_terminal_size()
                term_rows, term_cols = size.lines, size.columns
                new_rows, new_cols, new_top, new_left = fit_grid(size.columns, size.lines, aspect)
                if new_rows >= 1 and new_cols >= 1 and new_top + new_rows < 1000 and new_left + new_cols < 1000:
                    if (new_rows, new_cols) != (rows, cols):
                        cur_elapsed = active_play_s + ((time.perf_counter() - play_chunk_start) if play_chunk_start is not None else 0.0)
                        total_written_sizes.extend(output.sizes)
                        total_write_ms.extend(output.write_ms)
                        total_superseded += output.superseded
                        output.close()
                        if output.error:
                            break
                        write_all(fd, SYNC_CLEAR)

                        _stop_media(stop_audio=False)

                        if args.duration is not None and cur_elapsed >= args.duration:
                            break
                        rows, cols, top, left = new_rows, new_cols, new_top, new_left
                        width, height = cols * CELL_W, rows * CELL_H
                        frame_bytes = height * width * 3
                        renderer.reset()
                        renderer.staging_buffer((height, width, 3))
                        # Warm up CUDA graph / cuDNN for the new grid before resuming the clock.
                        renderer.render_staged()
                        renderer.reset()
                        staging_pair = _alloc_staging_pair(renderer, (height, width, 3))
                        output = LatestFrameWriter(
                            make_diff_writer(
                                fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables,
                            ),
                            hud_fn=_hud_bytes,
                        )
                        output.start()
                        cur_elapsed = active_play_s + ((time.perf_counter() - play_chunk_start) if play_chunk_start is not None else 0.0)
                        if args.duration is not None and cur_elapsed >= args.duration:
                            break
                        rem_dur = (args.duration - cur_elapsed) if args.duration is not None else None
                        segment_media_start = media_pos_s
                        video = decoder(args.video, media_pos_s, rem_dur, width, height, fps=fps)
                        stderr_drain = StderrDrain(video.stderr)
                        reader = DecoderReader(
                            video.stdout.fileno(),
                            frame_bytes,
                            staging_pair[0].data_ptr(),
                            staging_pair[1].data_ptr(),
                            drop_old=False,
                        )
                        segment_start = None
                    elif (new_top, new_left) != (top, left):
                        total_written_sizes.extend(output.sizes)
                        total_write_ms.extend(output.write_ms)
                        total_superseded += output.superseded
                        output.close()
                        if output.error:
                            break
                        write_all(fd, SYNC_CLEAR)
                        top, left = new_top, new_left
                        output = LatestFrameWriter(
                            make_diff_writer(
                                fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables,
                            ),
                            hud_fn=_hud_bytes,
                        )
                        output.start()
                    else:
                        output.repaint.set()
                    if paused:
                        # Redraw frozen frame + HUD immediately after resize or SIGCONT while paused.
                        step_once = True
                        output.refresh_hud()

            acts = key_reader.poll(0.02 if (paused and not step_once) else 0.0)
            if acts:
                if _handle_actions(acts):
                    if user_quit:
                        break
                    continue
            if paused and not step_once:
                if output.error:
                    break
                continue

            try:
                item = reader.next(timeout_ms=20)
            except OSError as err:
                decode_error = f"reading frames failed: {err.strerror or err}"
                break
            if item == "timeout":
                if output.error:
                    break
                continue
            if item is None:
                break
            if output.error:
                break
            if winch_pending:
                continue

            slot, frame_index, _arrival_ns = item
            if start is None:
                t_before = time.perf_counter()
                sound = audio(args.video, args.start, args.duration) if (args.audio and not muted) else None
                t_after = time.perf_counter()
                audio_spawn = (t_after - t_before) if sound is not None else 0.0
                start = t_after + av_offset_s - audio_spawn
                segment_start = start
                segment_base_index = frame_index
                play_chunk_start = t_after
            elif segment_start is None:
                segment_start = time.perf_counter()
                segment_base_index = frame_index
                if play_chunk_start is None and not paused:
                    play_chunk_start = segment_start

            media_pos_s = segment_media_start + (frame_index - segment_base_index) / fps

            if not paused:
                due = segment_start + (frame_index - segment_base_index) / fps
                now = time.perf_counter()
                if now > due + 1.0 / fps:
                    late += 1
                    continue
                restarted = False
                if now < due:
                    while not winch_pending and not user_quit:
                        rem = due - time.perf_counter()
                        if rem <= 0:
                            break
                        acts = key_reader.poll(min(rem, 0.02))
                        if acts and _handle_actions(acts):
                            restarted = True
                            break
                        if not key_reader.active:
                            time.sleep(min(rem, 0.02))
                if winch_pending or user_quit or restarted or (paused and not step_once):
                    continue
            else:
                step_once = False

            if not sync_shown and output.latest_shown is not None and hasattr(renderer, "sync_shown"):
                renderer.sync_shown(output.latest_shown)

            if hasattr(renderer, "graph"):
                renderer.staging.copy_(staging_pair[slot])
            else:
                renderer.staging = staging_pair[slot]

            if winch_pending:
                continue

            t0 = time.perf_counter()
            cells = renderer.render_staged()
            render_ms.append((time.perf_counter() - t0) * 1e3)
            rendered += 1

            if sync_shown:
                shown = output.submit_sync(cells)
                if shown is not None and hasattr(renderer, "sync_shown"):
                    renderer.sync_shown(shown)
            else:
                output.submit(cells)
    except KeyboardInterrupt:
        user_quit = True
    finally:
        # Restoring the terminal must happen whatever else fails or is interrupted here.
        try:
            for proc in (video, sound):
                if proc and proc.poll() is None:
                    proc.kill()
            total_reader_dropped += reader.stats().frames_dropped
            reader.close()
            output.close()
        finally:
            key_reader.__exit__(None, None, None)
            write_all(fd, LEAVE)
            signal.signal(signal.SIGWINCH, previous_winch)
            if previous_tstp is not None:
                signal.signal(signal.SIGTSTP, previous_tstp)
            if previous_cont is not None:
                signal.signal(signal.SIGCONT, previous_cont)

    total_written_sizes.extend(output.sizes)
    total_write_ms.extend(output.write_ms)
    total_superseded += output.superseded

    stderr_msg = stderr_drain.text()
    if video.wait() not in (0, -signal.SIGKILL) and decode_error is None and not user_quit:
        decode_error = f"ffmpeg exited with {video.returncode}: {stderr_msg}"
    if sound:
        sound.wait()

    if play_chunk_start is not None:
        active_play_s += time.perf_counter() - play_chunk_start
    elapsed = active_play_s if active_play_s > 0.0 else (time.perf_counter() - start if start else 0.0)
    written = len(total_written_sizes)
    total_late = late + total_reader_dropped
    report = {
        "grid": f"{cols}x{rows}",
        "tolerance": args.tolerance,
        "video_fps": round(fps, 3),
        "frames_written": written,
        "frames_rendered": rendered,
        "skipped_late_render": total_late,
        "reader_frames_dropped": total_reader_dropped,
        "skipped_terminal_busy": total_superseded,
        "shown_fps": round(written / elapsed, 2) if elapsed else 0.0,
        "mb_per_s": round(sum(total_written_sizes) / elapsed / 1e6, 2) if elapsed else 0.0,
        "kb_per_frame_median": round(float(np.median(total_written_sizes)) / 1e3, 1) if written else 0,
        **stats("render_ms", render_ms),
        **stats("terminal_write_ms", total_write_ms),
    }
    if not quiet:
        print(json.dumps(report, indent=2), file=sys.stderr)
    if args.stats:
        Path(args.stats).write_text(json.dumps(report, indent=2))
    if output.error:
        raise SystemExit(f"terminal write failed: {output.error}")
    if decode_error:
        raise SystemExit(decode_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--net", type=str, default=DEFAULT_NET,
                        help=f"checkpoint path (.safetensors/.pt) or auto-downloaded preset {MODEL_PRESETS} (default: {DEFAULT_NET})")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--audio", action="store_true", help="play the soundtrack through ffplay")
    parser.add_argument("--stats", type=Path, help="also save the end-of-run report as JSON")
    parser.add_argument("--tolerance", type=int, default=2,
                        help="reuse colours within this many levels (0-255) of what is shown; fewer bytes per frame")
    parser.add_argument("--perceptual", action="store_true",
                        help="use perceptual colour tolerance when supported by the encoder")
    parser.add_argument("--av-offset", type=float, default=0.0,
                        help="audio/video offset in milliseconds (positive delays video so audio catches up)")
    parser.add_argument("--sync-shown", action="store_true",
                        help="synchronously feed DiffWriter's tolerance-snapped prev_shown back into the renderer")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the GraphRenderer backbone for max FPS (adds a short warmup)")
    parser.add_argument("--keep-bias", type=float, default=0.0,
                        help="additive temporal keep bonus (monotonic sharp<->steady pop suppression dial)")
    parser.add_argument("--lam", type=float, default=0.0,
                        help="FiLM rate-distortion lambda for v3 FiLM checkpoints (in-distribution: 0.0..0.30)")
    args = parser.parse_args()
    try:
        fps, aspect = probe(args.video)
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot read {args.video}: {error.stderr.strip() or error}")
    size = shutil.get_terminal_size()
    rows, cols, top, left = fit_grid(size.columns, size.lines, aspect)
    if rows < MIN_ROWS:
        sys.exit(f"terminal is {size.columns}x{size.lines}; too small for a picture (zoom out or resize)")
    play(args, rows, cols, top, left, fps, aspect=aspect)


if __name__ == "__main__":
    main()
