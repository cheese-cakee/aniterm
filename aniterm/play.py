"""Play videos, URLs, playlists, and streams in the terminal with the neural renderer.

Supports:
  - NVIDIA CUDA Tensor Cores + CUDA Graphs (222+ fps), Apple Silicon MPS, AMD ROCm, and CPU fallback
  - Zero-retrain zero-tofu glyph tiers (full / octants / sextants / blocks)
  - Closed-loop C `miniaudio` audio engine (with `ffplay` fallback): lock-free volume/mute/pause/track-switch
  - Crisp native UTF-8 terminal subtitle overlay (`.ass`/`.srt`/embedded MKV tracks, zero blur, zero flash)
  - Full mpv-style controls, scrub bar, OSD toasts, A/B split compare, snapshots, SGR mouse, watch-later resume
"""

import collections
import ctypes
import functools
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

from aniterm._constants import DEFAULT_PRESET
from aniterm.ansi import DiffWriter, PyDiffWriter, c_encoder_available, tables_for_net
from aniterm.audio import AudioPlayer, can_play_audio_auto
from aniterm.cells import Cells
from aniterm.config import save_watch_position
from aniterm.controls import KeyReader, _fmt_time, format_help_modal_bytes, format_hud_bytes
from aniterm.glyphs import ALPHA_MASKS_F32_BYTES, CELL_H, CELL_W, HALF_BLOCK
from aniterm.sources import (
    MediaSource,
    build_ffmpeg_header_args,
    ffmpeg_input_spec,
    ffmpeg_passthrough_args,
    is_url,
    normalize_local_path,
)
from aniterm.subtitles import (
    SubtitleIndex,
    extract_embedded_subtitles,
    format_subtitle_overlay,
    load_external_subtitles,
    probe_media_info,
)

MIN_ROWS = 12
ENTER = b"\x1b[?1049h\x1b[?25l\x1b]11;#000000\x1b\\\x1b[0m\x1b[2J"  # alt screen, hide cursor, pitch-black bg, clear
CLEAR = b"\x1b[0m\x1b[2J"
SYNC_CLEAR = b"\x1b[?2026h\x1b[0m\x1b[2J\x1b[?2026l"
LEAVE = b"\x1b[?2026l\x1b[0m\x1b[?25h\x1b]111\x1b\\\x1b[?1049l"
MOUSE_ON = b"\x1b[?1000h\x1b[?1006h"
MOUSE_OFF = b"\x1b[?1000l\x1b[?1006l"
DEFAULT_NET = DEFAULT_PRESET
STDERR_MAX_BYTES = 8192
HISTORY_SAVE_INTERVAL_S = 5.0


_CTYPES_DATA = ctypes.Array.__base__


def _buf_ptr(buf):
    """Return the raw C data pointer (int) for _GridBuf, ctypes array, np.ndarray, torch.Tensor, or bytes."""
    if buf is None:
        return 0
    if isinstance(buf, int):
        return buf
    if hasattr(buf, "data_ptr"):
        return int(buf.data_ptr())
    ptr = getattr(buf, "ptr", None)
    if isinstance(ptr, int):
        return ptr
    ct = getattr(buf, "ctypes", None)
    if ct is not None and hasattr(ct, "data"):
        return int(ct.data)
    if isinstance(buf, (ctypes.Array, _CTYPES_DATA)):
        return ctypes.addressof(buf)
    if isinstance(buf, bytes):
        return int(ctypes.cast(buf, ctypes.c_void_p).value or 0)
    inner = getattr(buf, "_buf", None)
    if inner is not None:
        return _buf_ptr(inner)
    mv = memoryview(buf)
    if not mv.c_contiguous:
        raise ValueError("buffer must be C-contiguous")
    if mv.nbytes == 0:
        return 0
    if not mv.readonly:
        return ctypes.addressof((ctypes.c_uint8 * mv.nbytes).from_buffer(mv))
    obj = mv.obj
    if obj is not None and obj is not buf:
        return _buf_ptr(obj)
    raise TypeError(f"cannot extract raw pointer from read-only buffer of type {type(buf).__name__}")


def _buf_view(buf):
    """Return a flat 1D uint8 memoryview over a ctypes array, _GridBuf, np.ndarray, or torch.Tensor."""
    if type(buf).__module__.startswith("torch") and hasattr(buf, "numpy"):
        return memoryview(buf.numpy()).cast("B")
    try:
        return memoryview(buf).cast("B")
    except TypeError:
        pass
    inner = getattr(buf, "_buf", None)
    if inner is not None:
        return memoryview(inner).cast("B")
    if hasattr(buf, "numpy"):
        return memoryview(buf.numpy()).cast("B")
    nbytes = getattr(buf, "nbytes", None)
    if nbytes is not None:
        return memoryview((ctypes.c_uint8 * int(nbytes)).from_address(_buf_ptr(buf))).cast("B")
    raise TypeError(f"cannot create memoryview from {type(buf).__name__}")


def _copy_buf(buf):
    """Copy a _GridBuf, np.ndarray, or ctypes array without importing NumPy."""
    if hasattr(buf, "copy"):
        return buf.copy()
    return type(buf).from_buffer_copy(buf)


def _enable_win32_vt():
    """Enable Virtual Terminal Processing and UTF-8 codepage on native Windows consoles."""
    if sys.platform != "win32":
        return
    try:  # pragma: no cover (Windows)
        k32 = ctypes.windll.kernel32
        k32.SetConsoleOutputCP(65001)
        h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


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
    """The C playback reader from csrc/player.c; loaded via aniterm._native.load_player_lib()."""
    from aniterm._native import load_player_lib

    lib = load_player_lib()
    if lib is None:
        raise OSError("aniterm _player shared library not found")
    lib.aniterm_reader_create.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.aniterm_reader_create.restype = ctypes.c_void_p
    lib.aniterm_reader_create_ex.argtypes = [
        ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.aniterm_reader_create_ex.restype = ctypes.c_void_p
    lib.aniterm_reader_next.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.aniterm_reader_next.restype = ctypes.c_int
    lib.aniterm_reader_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ReaderStats)]
    lib.aniterm_reader_stats.restype = None
    lib.aniterm_reader_close.argtypes = [ctypes.c_void_p]
    lib.aniterm_reader_close.restype = None
    if hasattr(lib, "aniterm_half_block_left"):
        lib.aniterm_half_block_left.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.aniterm_half_block_left.restype = None
    return lib


@functools.cache
def _c_half_block_fn():
    """Load `aniterm_half_block_left` from `aniterm._native.load_core_lib()` (with `_player` fallback)."""
    for source in ("core", "player"):
        try:
            if source == "core":
                from aniterm._native import load_core_lib

                lib = load_core_lib()
            else:
                lib = c_player()
        except (ImportError, OSError):
            lib = None
        if lib is not None and hasattr(lib, "aniterm_half_block_left"):
            fn = lib.aniterm_half_block_left
            fn.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            fn.restype = None
            return fn
    return None


def c_player_available():
    try:
        c_player()
        return True
    except (ImportError, OSError):
        return False


class _PyDecoderReader:
    """Pure-Python double-buffered threaded fallback when compiled C `_player` is unavailable (e.g. Win32)."""

    def __init__(self, fd, frame_bytes, staging_a, staging_b, drop_old=True):
        self._fd = int(fd)
        self._frame_bytes = int(frame_bytes)
        self._bufs = [staging_a, staging_b]
        self._drop_old = bool(drop_old)
        self._cond = threading.Condition()
        self._ready_slot = -1
        self._held_slot = -1
        self._ready_idx = 0
        self._ready_ts = 0
        self._eof = False
        self._stop = False
        self._err = None
        self._stats = ReaderStats()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _read_exact_into(self, mv):
        n = len(mv)
        got = 0
        raw_io = io.FileIO(self._fd, "rb", closefd=False)
        try:
            while got < n and not self._stop:
                try:
                    k = raw_io.readinto(mv[got:])
                except InterruptedError:
                    continue
                if not k:
                    return got
                got += k
            return got
        finally:
            raw_io.close()

    def _run(self):
        idx = 0
        scratch = bytearray(self._frame_bytes)
        scratch_mv = memoryview(scratch)
        while not self._stop:
            with self._cond:
                while not self._stop:
                    slot = 0 if (self._held_slot != 0 and (self._drop_old or self._ready_slot != 0)) else (
                        1 if (self._held_slot != 1 and (self._drop_old or self._ready_slot != 1)) else -1
                    )
                    if slot >= 0:
                        break
                    self._cond.wait(0.05)
                if self._stop:
                    return
                # When drop_old=True overwrites the unread ready slot, detach ready_slot under lock
                # BEFORE reading into _bufs[slot] so next() never observes a half-overwritten frame.
                if slot == self._ready_slot:
                    self._ready_slot = -1
                    self._stats.frames_dropped += 1
            dst = self._bufs[slot]
            if isinstance(dst, int) or dst is None:
                target_mv = scratch_mv
            else:
                target_mv = _buf_view(dst)
            try:
                got = self._read_exact_into(target_mv)
            except OSError as exc:
                with self._cond:
                    self._err = exc
                    self._cond.notify_all()
                return
            if self._stop or got < self._frame_bytes:
                with self._cond:
                    self._eof = True
                    self._stats.eof = 1
                    self._cond.notify_all()
                return
            if isinstance(dst, int):
                with self._cond:
                    if self._stop:
                        return
                ctypes.memmove(dst, (ctypes.c_char * self._frame_bytes).from_buffer(scratch), self._frame_bytes)
            ts = time.monotonic_ns()
            with self._cond:
                if self._ready_slot >= 0 and self._drop_old:
                    self._stats.frames_dropped += 1
                self._ready_slot = slot
                self._ready_idx = idx
                self._ready_ts = ts
                self._stats.frames_read += 1
                self._stats.last_frame_index = idx
                self._stats.last_arrival_ns = ts
                self._cond.notify_all()
            idx += 1

    def next(self, timeout_ms=-1):
        with self._cond:
            deadline = None if timeout_ms < 0 else (time.monotonic() + timeout_ms / 1000.0)
            while self._ready_slot < 0 and not self._eof and self._err is None and not self._stop:
                if timeout_ms == 0:
                    return "timeout"
                rem = None if deadline is None else (deadline - time.monotonic())
                if rem is not None and rem <= 0:
                    return "timeout"
                self._cond.wait(rem)
            if self._ready_slot >= 0:
                slot = self._ready_slot
                fidx = self._ready_idx
                ts = self._ready_ts
                self._held_slot = slot
                self._ready_slot = -1
                self._stats.frames_delivered += 1
                self._cond.notify_all()
                return slot, fidx, ts
            if self._err is not None:
                raise self._err
            return None

    def stats(self):
        return self._stats

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._t.is_alive():
            self._t.join(1.0)


class DecoderReader:
    """Zero-copy double-buffered C frame reader over a rawvideo pipe (with pure-Python fallback)."""

    def __init__(self, fd, frame_bytes, staging_a=None, staging_b=None, drop_old=True):
        self._ptr = None
        self._py = None
        if c_player_available():
            self.lib = c_player()
            ptr_a_int = _buf_ptr(staging_a)
            ptr_b_int = _buf_ptr(staging_b)
            ptr_a = ctypes.c_void_p(ptr_a_int) if ptr_a_int else None
            ptr_b = ctypes.c_void_p(ptr_b_int) if ptr_b_int else None
            self._ptr = self.lib.aniterm_reader_create_ex(
                int(fd), int(frame_bytes), ptr_a, ptr_b, int(bool(drop_old))
            )
            if not self._ptr:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err) or "aniterm_reader_create_ex failed")
            # Pre-allocate ctypes output scalars once (zero per-frame ctypes allocations).
            self._c_slot = ctypes.c_int()
            self._c_ptr = ctypes.c_void_p()
            self._c_idx = ctypes.c_uint64()
            self._c_ts = ctypes.c_int64()
            self._p_slot = ctypes.byref(self._c_slot)
            self._p_ptr = ctypes.byref(self._c_ptr)
            self._p_idx = ctypes.byref(self._c_idx)
            self._p_ts = ctypes.byref(self._c_ts)
        else:
            self.lib = None
            self._py = _PyDecoderReader(fd, frame_bytes, staging_a, staging_b, drop_old=drop_old)

    def next(self, timeout_ms=-1):
        """Returns (slot, frame_index, arrival_ns), None on EOF, or 'timeout' if timeout_ms elapsed."""
        if self._py is not None:
            return self._py.next(timeout_ms=timeout_ms)
        if not self._ptr:
            return None
        rc = self.lib.aniterm_reader_next(
            self._ptr, int(timeout_ms),
            self._p_slot, self._p_ptr, self._p_idx, self._p_ts,
        )
        if rc == 1:
            return self._c_slot.value, self._c_idx.value, self._c_ts.value
        if rc == 0:
            return None
        if rc == -2:
            return "timeout"
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err) or "aniterm_reader_next failed")

    def stats(self):
        if self._py is not None:
            return self._py.stats()
        st = ReaderStats()
        if self._ptr:
            self.lib.aniterm_reader_stats(self._ptr, ctypes.byref(st))
        return st

    def close(self):
        if getattr(self, "_py", None) is not None:
            self._py.close()
            self._py = None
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


_LEGACY_TORCH_EXPORTS = (
    "CpuRenderer",
    "TorchRendererAdapter",
    "GraphRenderer",
    "NetRenderer",
    "load_net",
    "COLOUR_RANGE",
)


def _build_legacy_torch_classes():
    import copy
    import numpy as np
    import torch
    from aniterm.cells import to_uint8
    from aniterm.net import COLOUR_RANGE, NetRenderer, with_keep

    class CpuRenderer:
        """Fast vectorized CPU renderer matching NetRenderer behind the staging buffer interface."""

        def __init__(self, net, lam=0.0, keep_bias=0.0, fast_fallback=False):
            torch.set_num_threads(min(8, os.cpu_count() or 4))
            self.net = copy.deepcopy(net).eval()
            self.version = int(getattr(self.net, "version", 1))
            self.keep_bias = float(keep_bias)
            if self.version >= 2:
                self.net_renderer = NetRenderer(self.net, lam=lam, keep_bias=keep_bias, fast_fallback=fast_fallback)
                self.renderer = self.net_renderer
                self.staging = None
                self.prev = None
                return
            self.net = self.net.to(memory_format=torch.channels_last)
            self.renderer = self.net
            self.prior_scale = float(self.net.prior_scale.item())

            from aniterm.soft_render import glyph_masks

            masks = glyph_masks(torch.device("cpu"), alpha=False)[:self.net.n_glyphs]
            self.masks = masks
            self.masks_T = masks.t().contiguous()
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

                if self.prev is None or tuple(self.prev[0].shape[1:3]) != (rows, cols):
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

    class TorchRendererAdapter:
        """Thin staging-buffer adapter around NetRenderer for PyTorch CUDA / ROCm / Apple Silicon MPS."""

        def __init__(self, net, lam=0.0, keep_bias=0.0, fast_fallback=True):
            self.net = net
            self.net_renderer = NetRenderer(net, lam=lam, keep_bias=keep_bias, fast_fallback=fast_fallback)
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

        def __call__(self, image):
            buf = self.staging_buffer(image.shape)
            np.copyto(buf.numpy(), image)
            return self.render_staged()

    return CpuRenderer, TorchRendererAdapter


def __getattr__(name):
    """PEP 562 lazy exports for legacy PyTorch renderers and helpers (zero torch import at runtime)."""
    if name in ("CpuRenderer", "TorchRendererAdapter"):
        cpu_cls, adapter_cls = _build_legacy_torch_classes()
        globals()["CpuRenderer"] = cpu_cls
        globals()["TorchRendererAdapter"] = adapter_cls
        return globals()[name]
    if name == "GraphRenderer":
        from aniterm.fast import GraphRenderer

        globals()["GraphRenderer"] = GraphRenderer
        return GraphRenderer
    if name in ("NetRenderer", "load_net", "COLOUR_RANGE"):
        from aniterm import net as net_mod

        val = getattr(net_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cuda_kernels_built():
    """Fast zero-torch check for compiled CUDA native inference or legacy CUDA extension libraries."""
    pkg = Path(__file__).parent
    for ext in (".so", ".dll", ".dylib"):
        if (pkg / f"_infer_cuda{ext}").is_file():
            return True
    return (pkg / "_glyph_kernels.so").is_file() and (pkg / "_features_tc.so").is_file()


def select_device():
    """Select optimal native runtime device (`cuda` or `cpu`) without importing PyTorch."""
    try:
        from aniterm.infer import probe_cuda

        info = probe_cuda()
        if isinstance(info, dict) and info.get("available"):
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _make_torch_renderer(net_path, *, compile=False, lam=0.0, keep_bias=0.0, offline=False, glyph_tier=None):
    """Legacy PyTorch renderer fallback for `.pt`/`.pth` checkpoints (`aniterm-cli[train]`)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Legacy PyTorch checkpoints (.pt/.pth) require PyTorch (`pip install aniterm-cli[train]`). "
            "Use native .safetensors presets (`v3.2` or `vq1024`) for zero-PyTorch inference."
        ) from exc

    from aniterm.fast import cuda_kernels_compatible
    from aniterm.glyphs import apply_glyph_tier

    mod = sys.modules[__name__]
    _load_net = getattr(mod, "load_net")
    _GraphRenderer = getattr(mod, "GraphRenderer")
    _TorchRendererAdapter = getattr(mod, "TorchRendererAdapter")
    _CpuRenderer = getattr(mod, "CpuRenderer")

    if torch.cuda.is_available():
        dev = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"

    net = _load_net(net_path, device=dev, offline=offline)
    resolved_tier, tier_reason = "full", "default"
    if glyph_tier is not None:
        net, resolved_tier, tier_reason = apply_glyph_tier(net, glyph_tier)

    if dev == "cuda":
        n_g = int(getattr(net, "n_glyphs", 739))
        ver = int(getattr(net, "version", 3))
        if cuda_kernels_built():
            ok, reason = cuda_kernels_compatible(n_glyphs=n_g, version=ver)
            if ok:
                try:
                    r = _GraphRenderer(net, half=True, compile=compile, lam=lam, keep_bias=keep_bias, copy_net=False)
                    r.glyph_tier, r.glyph_reason = resolved_tier, tier_reason
                    return r
                except Exception as exc:
                    print(f"[aniterm] CUDA GraphRenderer init failed ({exc}); using PyTorch GPU fallback.", file=sys.stderr)
                    net = _load_net(net_path, device=dev, offline=offline)
                    if glyph_tier is not None:
                        net, resolved_tier, tier_reason = apply_glyph_tier(net, glyph_tier)
            else:
                print(f"[aniterm] {reason}; using optimized PyTorch GPU path.", file=sys.stderr)
        else:
            print(
                "[aniterm] CUDA kernels not built; using optimized PyTorch GPU fallback (run `make cuda` for 200+ fps).",
                file=sys.stderr,
            )
        r = _TorchRendererAdapter(net, lam=lam, keep_bias=keep_bias, fast_fallback=True)
        r.glyph_tier, r.glyph_reason = resolved_tier, tier_reason
        return r

    if dev == "mps":
        r = _TorchRendererAdapter(net, lam=lam, keep_bias=keep_bias, fast_fallback=True)
        r.glyph_tier, r.glyph_reason = resolved_tier, tier_reason
        return r

    print("[aniterm] no GPU accelerator: rendering on CPU (smaller terminal window improves FPS).", file=sys.stderr)
    r = _CpuRenderer(net, lam=lam, keep_bias=keep_bias, fast_fallback=True)
    r.glyph_tier, r.glyph_reason = resolved_tier, tier_reason
    return r


def make_renderer(net_spec, *, compile=False, lam=0.0, keep_bias=0.0, offline=False, glyph_tier="auto"):
    """Build the native C/CUDA renderer (zero PyTorch/NumPy), falling back to PyTorch only for `.pt`/`.pth`."""
    if isinstance(net_spec, (str, os.PathLike)):
        net_spec = normalize_local_path(str(net_spec))
    if str(net_spec).lower().endswith((".pt", ".pth")):
        return _make_torch_renderer(
            net_spec,
            compile=compile,
            lam=lam,
            keep_bias=keep_bias,
            offline=offline,
            glyph_tier=glyph_tier,
        )

    if compile:
        print("[aniterm] native C/CUDA engine is already AOT-compiled; ignoring --compile", file=sys.stderr)

    from aniterm.infer import NativeRenderer

    tier = "auto" if glyph_tier is None else glyph_tier
    kw = {"glyph_tier": tier, "lam": lam, "keep_bias": keep_bias}
    try:
        if "offline" in inspect.signature(NativeRenderer.__init__).parameters:
            kw["offline"] = offline
    except (TypeError, ValueError):
        pass
    return NativeRenderer(net_spec, **kw)


def probe(path, headers=None, input_args=None):
    """(frames per second, display width / height) of the first video stream (VFR & filename safe)."""
    info = probe_media_info(path, headers=headers, input_args=input_args)
    return info["fps"], info["aspect"]


def fit_grid(term_cols, term_rows, aspect):
    """(rows, cols, top, left): the largest picture of 12x6-pixel cells with the given aspect, centred."""
    if term_cols <= 0 or term_rows <= 0 or aspect <= 0:
        return 0, 0, 0, 0
    rows = min(term_rows, int(term_cols / (2 * aspect)))
    cols = min(term_cols, round(2 * aspect * rows))
    return rows, cols, (term_rows - rows) // 2, (term_cols - cols) // 2


def _fit_clamped_grid(term_cols, term_rows, aspect):
    """Fit grid to terminal dimensions while clamping coordinates safely below ANSI 3-digit limits."""
    rows, cols, top, left = fit_grid(term_cols, term_rows, aspect)
    if top + rows >= 1000:
        rows = max(0, 999 - top)
    if left + cols >= 1000:
        cols = max(0, 999 - left)
    return rows, cols, top, left


def decoder(
    path, start, duration, width, height, fps=None, *,
    input_args=None, headers=None, seekable=True, sub_burn_index=None, is_capture=False,
):
    """ffmpeg writing rgb24 frames of the picture's pixel size to a pipe, with PTS-safe CFR and accurate scaling."""
    vf = f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int"
    if fps is not None:
        vf = f"fps={fps:.6g},{vf}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-filter_threads", "2"]
    if input_args:
        cmd += list(input_args)
    elif headers:
        cmd += build_ffmpeg_header_args(headers, is_network=is_url(path), url=path)
    if seekable and start and float(start) > 0:
        cmd += ["-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    # Capture devices (v4l2/avfoundation/dshow/x11grab) must NOT receive a `file:` prefix.
    capture_input = bool(is_capture) or bool(input_args and "-f" in input_args)
    in_spec = str(path) if capture_input else ffmpeg_input_spec(path)
    cmd += ["-i", in_spec, "-an", "-dn"]
    if sub_burn_index is not None:
        # Bitmap Blu-ray/DVD subtitle overlay fallback (`--sub-burn`)
        cmd += ["-filter_complex", f"[0:v][0:s:{int(sub_burn_index)}]overlay,{vf}"]
    else:
        cmd += ["-sn", "-map", "0:v:0", "-vf", vf]
    cmd += [*ffmpeg_passthrough_args(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def audio(path, start, duration, *, headers=None):
    """Legacy ffplay subprocess helper (kept for backwards compatibility & tests)."""
    cmd = ["ffplay", "-v", "error", "-nodisp", "-autoexit", "-vn", "-sync", "audio"]
    if headers:
        cmd += build_ffmpeg_header_args(headers, is_network=False)
    cmd += ["-ss", str(start)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    return subprocess.Popen(
        cmd + [ffmpeg_input_spec(path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _quantile(sorted_vals, pct):
    n = len(sorted_vals)
    pos = (pct / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def stats(name, samples):
    if samples:
        s = sorted(float(v) for v in samples)
        q = (_quantile(s, 25), _quantile(s, 50), _quantile(s, 75), _quantile(s, 99))
    else:
        q = (0.0, 0.0, 0.0, 0.0)
    return {name: {"median": round(q[1], 3), "iqr": [round(q[0], 3), round(q[2], 3)], "p99": round(q[3], 3)}}


def make_diff_writer(fd, rows, cols, top, left, tolerance, perceptual=False, custom_tables=None):
    """Build a C DiffWriter (or pure-Python PyDiffWriter fallback if `_ansi` is absent)."""
    cls = DiffWriter if c_encoder_available() else PyDiffWriter
    params = inspect.signature(cls.__init__).parameters
    kwargs = {}
    if "perceptual" in params:
        kwargs["perceptual"] = perceptual
    if "custom_tables" in params and custom_tables is not None:
        kwargs["custom_tables"] = custom_tables
    return cls(fd, rows, cols, top, left, tolerance, **kwargs)


def _half_block_left_half_py(frame_rgb, cells, custom_tables=None, hb_idx=None):
    """Pure-NumPy oracle for live `A` split-screen half-block left half."""
    import numpy as np

    rows, cols = cells.glyph.shape
    mid = cols // 2
    if mid < 1:
        return cells
    frame_arr = np.asarray(frame_rgb, dtype=np.uint8)
    if frame_arr.ndim == 1:
        frame_arr = frame_arr.reshape(rows * CELL_H, cols * CELL_W, 3)
    left_rgb = frame_arr[:, : mid * CELL_W, :]
    blk = left_rgb.reshape(rows, 2, CELL_H // 2, mid, CELL_W, 3).sum(axis=(2, 4), dtype=np.uint32)
    fg_hb = ((blk[:, 0, :, :] + 18) // 36).astype(np.uint8)
    bg_hb = ((blk[:, 1, :, :] + 18) // 36).astype(np.uint8)
    if hb_idx is None:
        hb_idx = HALF_BLOCK
        if custom_tables is not None:
            try:
                hb_idx = custom_tables.chars.index("▀")
            except ValueError:
                hb_idx = 0
    g = np.array(cells.glyph, dtype=np.int64, copy=True)
    fg = np.array(cells.fg, dtype=np.uint8, copy=True)
    bg = np.array(cells.bg, dtype=np.uint8, copy=True)
    g[:, :mid] = hb_idx
    fg[:, :mid] = fg_hb
    bg[:, :mid] = bg_hb
    return Cells(g, fg, bg)


def _copy_cells_buf(buf, dtype_name):
    """Copy a cell array (_GridBuf, np.ndarray, or ctypes array) to a contiguous mutable buffer."""
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(buf, np_mod.ndarray):
        dt = np_mod.int64 if dtype_name == "int64" else np_mod.uint8
        return np_mod.array(buf, dtype=dt, copy=True, order="C")
    return _copy_buf(buf)


def _half_block_left_half(frame_rgb, cells, custom_tables=None, hb_idx=None):
    """Replace the left half of `cells` with a C-accelerated half-block baseline for live `A` compare."""
    rows, cols = cells.glyph.shape
    if cols < 2:
        return cells
    if hb_idx is None:
        hb_idx = HALF_BLOCK
        if custom_tables is not None:
            try:
                hb_idx = custom_tables.chars.index("▀")
            except ValueError:
                hb_idx = 0
    fn = _c_half_block_fn()
    if fn is not None:
        f_keep = frame_rgb
        np_mod = sys.modules.get("numpy")
        if np_mod is not None and isinstance(f_keep, np_mod.ndarray):
            if not f_keep.flags.c_contiguous or str(f_keep.dtype) != "uint8":
                f_keep = np_mod.ascontiguousarray(f_keep, dtype=np_mod.uint8)
        g = _copy_cells_buf(cells.glyph, "int64")
        fg = _copy_cells_buf(cells.fg, "uint8")
        bg = _copy_cells_buf(cells.bg, "uint8")
        fn(
            _buf_ptr(f_keep), int(rows), int(cols), int(hb_idx),
            _buf_ptr(g), _buf_ptr(fg), _buf_ptr(bg),
        )
        return Cells(g, fg, bg)
    return _half_block_left_half_py(frame_rgb, cells, custom_tables=custom_tables, hb_idx=hb_idx)


def _fast_median(vals):
    """30x faster than np.median on small Python sequences/deques."""
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    mid = n >> 1
    return float(s[mid]) if (n & 1) else 0.5 * (float(s[mid - 1]) + float(s[mid]))


_OVERLAY_CUP_ROW_RE = re.compile(rb"\x1b\[(\d+);\d+H")


class LatestFrameWriter(threading.Thread):
    """Writes the newest rendered frame + synchronized HUD/subtitle overlay in one ?2026h..l flush."""

    def __init__(self, writer, hud_fn=None, overlay_fn=None, max_samples=4096):
        super().__init__(daemon=True)
        self.writer, self.ready = writer, threading.Condition()
        self.hud_fn = hud_fn
        self.overlay_fn = overlay_fn
        self.pending, self.closed, self.error = None, False, None
        self.hud_dirty = False
        self.repaint = threading.Event()
        self.sizes = collections.deque(maxlen=max_samples)
        self.write_ms = collections.deque(maxlen=max_samples)
        self.written_count = 0
        self.superseded = 0
        self.latest_shown = None
        self._done_seq = 0
        self._epoch = 0
        self._prev_overlay_rows = set()
        self._prev_term_rows = set()
        self._prev_overlay_bytes = b""
        self._hud_overlaid = False
        # Check if writer.write supports `overlay=` (keeps 1-arg test mocks working!)
        try:
            self._accepts_overlay = "overlay" in inspect.signature(writer.write).parameters
        except (TypeError, ValueError):
            self._accepts_overlay = False

    def submit(self, cells):
        with self.ready:
            self.superseded += self.pending is not None
            self.pending = cells
            self.ready.notify()

    def clear_pending(self):
        """Drop queued pre-seek frames and bump epoch so in-flight writes never taint latest_shown."""
        with self.ready:
            self._epoch += 1
            self.pending = None
            self.latest_shown = None

    def refresh_hud(self):
        with self.ready:
            if not self.closed:
                self.hud_dirty = True
                self.ready.notify_all()

    def submit_sync(self, cells):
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
        with self.ready:
            self.closed = True
            self.ready.notify_all()
        if self.is_alive():
            self.join(timeout)

    def _collect_overlay(self):
        parts = []
        covered = set()
        if self.overlay_fn is not None:
            sub_b, sub_rows = self.overlay_fn()
            if sub_b:
                parts.append(sub_b)
            if sub_rows:
                covered |= set(sub_rows)
        if self.hud_fn is not None:
            hud_res = self.hud_fn()
            if isinstance(hud_res, tuple):
                hb, hrows = hud_res
                if hb:
                    parts.append(hb)
                if hrows:
                    covered |= set(hrows)
            elif hud_res:
                parts.append(hud_res)
        return b"".join(parts), covered

    def _margin_clear_bytes(self, expired_term_rows, changed_term_rows):
        """Build atomic ANSI erase sequences for letterbox/pillarbox margins touched by expired/changed overlays."""
        w_top = int(getattr(self.writer, "top", 0) or 0)
        w_left = int(getattr(self.writer, "left", 0) or 0)
        w_shape = getattr(self.writer, "shape", None)
        w_rows = int(getattr(self.writer, "rows", 0) or (w_shape[0] if w_shape else 0))
        w_cols = int(getattr(self.writer, "cols", 0) or (w_shape[1] if w_shape else 0))
        if w_rows <= 0 or w_cols <= 0:
            return b""
        parts = []
        # Rows completely outside [w_top+1 .. w_top+w_rows] (letterbox top/bottom margins): erase whole line cleanly.
        for r1 in sorted(expired_term_rows):
            if r1 < w_top + 1 or r1 > w_top + w_rows:
                parts.append(f"\x1b[{r1};1H\x1b[0m\x1b[2K".encode("ascii"))
        # For changed/expired rows inside the video band on pillarboxed screens (w_left > 0), erase left/right margins only.
        if w_left > 0:
            left_pad = " " * w_left
            right_col = w_left + w_cols + 1
            for r1 in sorted(expired_term_rows | changed_term_rows):
                if w_top + 1 <= r1 <= w_top + w_rows:
                    parts.append(f"\x1b[{r1};1H\x1b[0m{left_pad}\x1b[{r1};{right_col}H\x1b[K".encode("ascii"))
        return b"".join(parts)

    def _emit_hud(self):
        overlay, covered_rows = self._collect_overlay()
        cur_term_rows = {int(m.group(1)) for m in _OVERLAY_CUP_ROW_RE.finditer(overlay)}
        expired_term_rows = self._prev_term_rows - cur_term_rows
        changed_term_rows = self._prev_term_rows if (overlay != self._prev_overlay_bytes) else set()
        margin_clear = self._margin_clear_bytes(expired_term_rows, changed_term_rows)
        self._prev_overlay_rows |= covered_rows
        self._prev_term_rows = cur_term_rows
        self._prev_overlay_bytes = overlay
        # Mark HUD overlay dirty so the next video frame always invalidates & repaints overlaid video rows!
        self._hud_overlaid = True
        payload = margin_clear + overlay
        if not payload:
            return
        wfd = getattr(self.writer, "fd", None)
        if isinstance(wfd, int) and wfd >= 0:
            write_all(wfd, b"\x1b[?2026h" + payload + b"\x1b[?2026l")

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
                epoch = self._epoch
            try:
                if hud_only:
                    self._emit_hud()
                    continue
                if self.repaint.is_set():
                    self.repaint.clear()
                    wfd = getattr(self.writer, "fd", None)
                    if isinstance(wfd, int) and wfd >= 0:
                        write_all(wfd, SYNC_CLEAR)
                    if hasattr(self.writer, "repaint"):
                        self.writer.repaint()
                    self._prev_overlay_rows.clear()
                    self._prev_term_rows.clear()
                    self._prev_overlay_bytes = b""
                    self._hud_overlaid = False

                overlay, covered_rows = self._collect_overlay()
                cur_term_rows = {int(m.group(1)) for m in _OVERLAY_CUP_ROW_RE.finditer(overlay)}
                overlay_changed = (overlay != self._prev_overlay_bytes) or self._hud_overlaid
                # Invalidate previous overlay rows whenever overlay clears, changes text/width, or followed _emit_hud()
                # (prevents shorter centered subtitles or HUD toasts from leaving permanent wings on static regions!).
                dirty_rows = self._prev_overlay_rows - covered_rows
                if overlay_changed and self._prev_overlay_rows:
                    dirty_rows = self._prev_overlay_rows | covered_rows
                if dirty_rows and hasattr(self.writer, "invalidate_rows"):
                    self.writer.invalidate_rows(dirty_rows)
                expired_term_rows = self._prev_term_rows - cur_term_rows
                changed_term_rows = self._prev_term_rows if overlay_changed else set()
                margin_clear = self._margin_clear_bytes(expired_term_rows, changed_term_rows)
                full_overlay = margin_clear + overlay
                self._prev_overlay_rows = covered_rows
                self._prev_term_rows = cur_term_rows
                self._prev_overlay_bytes = overlay
                self._hud_overlaid = False

                start = time.perf_counter()
                if self._accepts_overlay and full_overlay:
                    n_bytes = self.writer.write(cells, overlay=full_overlay)
                else:
                    n_bytes = self.writer.write(cells)
                    if full_overlay:
                        wfd = getattr(self.writer, "fd", None)
                        if isinstance(wfd, int) and wfd >= 0:
                            write_all(wfd, b"\x1b[?2026h" + full_overlay + b"\x1b[?2026l")
                self.sizes.append(n_bytes)
                self.write_ms.append((time.perf_counter() - start) * 1e3)
                self.written_count += 1
                prev = getattr(self.writer, "prev", None)
                shown = Cells(_copy_buf(prev[0]), _copy_buf(prev[1]), _copy_buf(prev[2])) if prev is not None else None
                with self.ready:
                    if self._epoch == epoch:
                        self.latest_shown = shown
                    self._done_seq += 1
                    self.ready.notify_all()
            except Exception as error:
                with self.ready:
                    self.error, self.closed, self.pending = error, True, None
                    self.ready.notify_all()
                return


def _alloc_staging_pair(renderer, shape):
    if hasattr(renderer, "alloc_staging_pair"):
        return renderer.alloc_staging_pair(shape)
    _torch = sys.modules.get("torch")
    if _torch is not None and (
        hasattr(renderer, "graph")
        or hasattr(renderer, "net")
        or isinstance(getattr(renderer, "staging", None), _torch.Tensor)
    ):
        pin = _torch.cuda.is_available() and (
            hasattr(renderer, "graph")
            or (hasattr(renderer, "net") and next(renderer.net.parameters()).device.type == "cuda")
        )
        if pin:
            return (
                _torch.empty(shape, dtype=_torch.uint8).pin_memory(),
                _torch.empty(shape, dtype=_torch.uint8).pin_memory(),
            )
        return (
            _torch.empty(shape, dtype=_torch.uint8),
            _torch.empty(shape, dtype=_torch.uint8),
        )
    h, w, c = shape
    n = int(h) * int(w) * int(c)
    return ((ctypes.c_uint8 * n)(), (ctypes.c_uint8 * n)())


def _render_staged_accepts_arg(renderer):
    fn = getattr(renderer, "render_staged", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in sig.parameters.values()
    )


def play(args, rows, cols, top, left, fps, aspect=None, *, source=None, media_info=None):
    """Run live terminal playback for one MediaSource/video. Returns report dict (with `nav` for playlists)."""
    _enable_win32_vt()
    if aspect is None:
        aspect = cols / max(1, 2 * rows)
    if source is None:
        raw_video = normalize_local_path(args.video)
        source = MediaSource(video_url=raw_video, title=Path(raw_video).stem)

    perceptual = bool(getattr(args, "perceptual", False))
    av_offset_s = float(getattr(args, "av_offset", 0.0)) / 1000.0
    sync_shown = bool(getattr(args, "sync_shown", False))
    compile_net = bool(getattr(args, "compile", False))
    lam = float(getattr(args, "lam", 0.0))
    keep_bias = float(getattr(args, "keep_bias", 0.0))
    offline = bool(getattr(args, "offline", False))
    quiet = bool(getattr(args, "quiet", False))
    show_hud = bool(getattr(args, "hud", False))
    glyph_tier = getattr(args, "glyphs", None)
    use_mouse = bool(getattr(args, "mouse", False))
    loop_enabled = bool(getattr(args, "loop", False))
    volume = max(0, min(150, int(getattr(args, "volume", 100))))
    sub_burn = bool(getattr(args, "sub_burn", False))
    no_subs = bool(getattr(args, "no_subs", False))
    json_stats = bool(getattr(args, "json_stats", False))
    save_history = bool(getattr(args, "save_history", True))

    info = media_info or {}
    duration_s = info.get("duration")
    if duration_s is None:
        src_dur = getattr(source, "duration", None)
        if isinstance(src_dur, (int, float)) and src_dur > 0:
            duration_s = float(src_dur)
    audio_tracks = list(info.get("audio_tracks") or [])
    sub_tracks = list(info.get("subtitle_tracks") or [])
    audio_track_idx = 0
    audio_track_dirty = False
    audio_stepped_dirty = False
    sub_track_idx = -1
    sub_cues = SubtitleIndex([])
    sub_lock = threading.Lock()
    sub_proc_lock = threading.Lock()
    sub_req_gen = 0
    sub_proc_holder = {"proc": None}
    sub_cancel_event = threading.Event()
    subs_enabled = not no_subs
    sub_burn_idx = None

    def _cancel_sub_demux():
        nonlocal sub_cancel_event
        with sub_proc_lock:
            sub_cancel_event.set()
            p = sub_proc_holder.get("proc")
            sub_proc_holder["proc"] = None
        if p is not None:
            try:
                if p.poll() is None:
                    p.kill()
            except OSError:
                pass

    def _start_embedded_sub_demux(rel_index, notify_output=None):
        nonlocal sub_req_gen, sub_cancel_event
        _cancel_sub_demux()
        with sub_proc_lock:
            my_cancel = threading.Event()
            sub_cancel_event = my_cancel
        with sub_lock:
            sub_req_gen += 1
            my_gen = sub_req_gen

        def _worker():
            try:
                cues = extract_embedded_subtitles(
                    source.video_url, track_index=rel_index,
                    headers=source.headers, input_args=source.input_args,
                    proc_holder=sub_proc_holder,
                    cancel_event=my_cancel,
                    proc_lock=sub_proc_lock,
                )
            except Exception:
                cues = []
            if my_cancel.is_set():
                return
            idx_obj = SubtitleIndex(cues)
            with sub_lock:
                if sub_req_gen != my_gen:
                    return
                nonlocal sub_cues
                sub_cues = idx_obj
            if notify_output is not None:
                notify_output.refresh_hud()

        threading.Thread(target=_worker, name="aniterm-subs", daemon=True).start()

    # Load external subs immediately, or kick off embedded MKV demux asynchronously (zero 2-10s startup stall!).
    if not no_subs:
        ext_sub = source.sub_url or getattr(args, "sub_file", None)
        if ext_sub:
            ext_sub = normalize_local_path(ext_sub)
            try:
                sub_cues = SubtitleIndex(load_external_subtitles(ext_sub, headers=source.headers))
            except Exception:
                sub_cues = SubtitleIndex([])
        elif sub_tracks:
            for idx, tr in enumerate(sub_tracks):
                if not tr.is_bitmap:
                    sub_track_idx = idx
                    _start_embedded_sub_demux(tr.rel_index)
                    break
            if sub_track_idx < 0 and sub_burn:
                sub_burn_idx = sub_tracks[0].rel_index

    # Decide if audio is actually available (never crash without ffplay, never blast SSH speakers)
    want_audio = bool(getattr(args, "audio", False)) and (not source.is_stdin or bool(source.audio_url))
    probed_audio = "audio_tracks" in info and info.get("audio_tracks") is not None
    has_audio_stream = (
        bool(source.audio_url)
        or bool(audio_tracks)
        or (not probed_audio and not source.is_stdin and (not source.is_live or is_url(source.video_url)))
    )
    audio_enabled = want_audio and has_audio_stream and can_play_audio_auto()
    audio_src = source.audio_url or source.video_url

    show_help = False
    paused = False
    muted = False
    step_once = False
    user_quit = False
    nav_action = None  # "next" or "prev" for playlist
    ab_mode = False

    toast_text = ""
    toast_until = 0.0

    def _toast(msg, secs=1.6):
        nonlocal toast_text, toast_until
        toast_text = msg
        toast_until = time.perf_counter() + secs

    try:
        stdout_is_tty = bool(sys.stdout.isatty())
    except Exception:
        stdout_is_tty = False
    init_term_size = shutil.get_terminal_size((cols, rows))
    if stdout_is_tty and source.seekable and init_term_size.columns > 0 and init_term_size.lines > 0:
        fit_r, fit_c, fit_t, fit_l = _fit_clamped_grid(init_term_size.columns, init_term_size.lines, aspect)
        if fit_r >= MIN_ROWS and fit_c >= 1 and (fit_r, fit_c, fit_t, fit_l) != (rows, cols, top, left):
            rows, cols, top, left = fit_r, fit_c, fit_t, fit_l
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
    if glyph_tier is not None:
        renderer_kw["glyph_tier"] = glyph_tier
    renderer = make_renderer(args.net, **renderer_kw)
    render_staged_takes_arg = _render_staged_accepts_arg(renderer)
    custom_tables = tables_for_net(getattr(renderer, "net", renderer))
    hb_idx = HALF_BLOCK
    if custom_tables is not None:
        try:
            hb_idx = custom_tables.chars.index("▀")
        except ValueError:
            hb_idx = 0
    masks_bytes_cache = [None]

    def _get_masks_bytes():
        if masks_bytes_cache[0] is None:
            src = getattr(renderer, "net", renderer)
            m = getattr(src, "masks", None)
            if m is None:
                masks_bytes_cache[0] = ALPHA_MASKS_F32_BYTES
            elif hasattr(m, "detach"):
                masks_bytes_cache[0] = m.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
            else:
                masks_bytes_cache[0] = m
        return masks_bytes_cache[0]

    warmed_once = [False]

    def _warmup_renderer(h_px, w_px):
        nonlocal renderer, render_staged_takes_arg
        if not warmed_once[0] and str(getattr(renderer, "backend", "")).startswith("cuda"):
            if not quiet:
                print("[aniterm] warming GPU kernels...", file=sys.stderr, flush=True)
        warmed_once[0] = True
        try:
            buf = renderer.staging_buffer((h_px, w_px, 3))
            if render_staged_takes_arg:
                renderer.render_staged(buf)
            else:
                renderer.render_staged()
            renderer.reset()
        except RuntimeError as exc:
            if hasattr(renderer, "graph") and hasattr(renderer, "net"):
                print(
                    f"[aniterm] CUDA Graph capture failed ({str(exc).splitlines()[0]}); falling back to PyTorch GPU renderer.",
                    file=sys.stderr,
                )
                net_ref = renderer.net
                prev_tier = getattr(renderer, "glyph_tier", glyph_tier or "full")
                renderer.graphs = None
                renderer.graph = None
                renderer.buf = None
                _torch = sys.modules.get("torch")
                if _torch is not None and _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
                _TorchRendererAdapter = getattr(sys.modules[__name__], "TorchRendererAdapter")
                renderer = _TorchRendererAdapter(net_ref, lam=lam, keep_bias=keep_bias)
                renderer.glyph_tier = prev_tier
                render_staged_takes_arg = _render_staged_accepts_arg(renderer)
                renderer.staging_buffer((h_px, w_px, 3))
                renderer.render_staged()
                renderer.reset()
            else:
                raise

    try:
        _warmup_renderer(height, width)
    except BaseException:
        if hasattr(renderer, "close"):
            renderer.close()
        raise

    fd = sys.stdout.fileno()
    term_size = shutil.get_terminal_size((cols, rows))
    term_rows, term_cols = term_size.lines, term_size.columns

    audio_is_same_or_net = (audio_src == source.video_url) or is_url(audio_src)
    if audio_src == source.video_url and source.input_args:
        audio_input_args = list(source.input_args)
    elif is_url(audio_src):
        audio_input_args = build_ffmpeg_header_args(source.headers, is_network=True, url=audio_src)
    else:
        audio_input_args = []
    audio_player = (
        AudioPlayer(
            audio_src,
            headers=source.headers if audio_is_same_or_net else {},
            input_args=audio_input_args,
            volume=volume,
            muted=muted,
            track_index=audio_track_idx,
        )
        if audio_enabled
        else None
    )
    audio_preroll = False
    decode_error = None
    render_ms = collections.deque(maxlen=4096)
    late, rendered, seg_frames = 0, 0, 0
    total_written_sizes = collections.deque(maxlen=4096)
    total_write_ms = collections.deque(maxlen=4096)
    total_written_count = 0
    total_superseded, total_reader_dropped = 0, 0
    last_synced_seq = -1
    start, segment_start, segment_base_index = None, None, 0
    segment_media_start = float(args.start)
    media_pos_s = float(args.start)
    active_play_s = 0.0
    play_chunk_start = None
    winch_pending = False
    winch_deadline = 0.0
    tstp_pending = False
    too_small = False
    last_cells = None

    orig_url = getattr(source, "original_url", None) or None
    if not orig_url:
        raw_arg_video = getattr(args, "video", None)
        if raw_arg_video is not None and is_url(str(raw_arg_video)) and str(raw_arg_video) != str(source.video_url):
            orig_url = str(raw_arg_video)
    has_user_auth_headers = bool(
        getattr(args, "header", None)
        or getattr(args, "referrer", None)
        or getattr(args, "user_agent", None)
    )
    resolved_from_canonical = bool(orig_url) and str(orig_url) != str(source.video_url)
    history_src = orig_url or source.video_url
    # Persist canonical yt-dlp URLs even when yt-dlp attached CDN HTTP headers for direct streaming,
    # while still skipping header-gated direct URLs (--direct / ani-cli --referrer) that cannot resume bare.
    can_save_history = (resolved_from_canonical and not has_user_auth_headers) or (not source.headers)
    last_history_save_t = time.monotonic()

    def _persist_watch_position(pos_s, *, ignore_errors=False):
        if not (save_history and source.seekable and rendered > 0 and can_save_history):
            return False
        try:
            save_watch_position(history_src, pos_s, duration_s=duration_s, title=source.title)
            return True
        except Exception:
            if not ignore_errors:
                raise
            return False

    def _current_sub_label():
        cues = sub_cues
        if not subs_enabled or (not cues and sub_burn_idx is None):
            return ""
        if sub_track_idx >= 0 and sub_track_idx < len(sub_tracks):
            return sub_tracks[sub_track_idx].label
        return "ext" if cues else "burn"

    def _sub_overlay():
        cues = sub_cues
        if not subs_enabled or not cues or show_help:
            return b"", frozenset()
        reserve = 1 if (show_hud or paused or (toast_text and time.perf_counter() < toast_until)) else 0
        return format_subtitle_overlay(
            cues, media_pos_s, term_rows, term_cols,
            grid_top=top, grid_rows=rows, reserve_bottom=reserve,
        )

    def _hud_bytes():
        now_t = time.perf_counter()
        active_toast = toast_text if (toast_text and now_t < toast_until) else ""
        if show_help:
            modal_b, modal_rows = format_help_modal_bytes(term_rows, term_cols)
            grid_modal_rows = {r - top for r in modal_rows if 0 <= (r - top) < rows}
            return modal_b, grid_modal_rows
        if not (show_hud or paused or active_toast):
            return b"", set()
        if active_toast and not (show_hud or paused):
            hb = format_hud_bytes(
                term_rows, term_cols,
                grid_rows=rows, grid_cols=cols,
                media_pos_s=media_pos_s, duration_s=duration_s,
                toast=active_toast,
            )
            hud_grid_rows = {(term_rows - 1) - top} if 0 <= (term_rows - 1) - top < rows else set()
            return hb, hud_grid_rows
        r_slice = list(render_ms)[-32:]
        med_ms = _fast_median(r_slice)
        s_src = output.sizes if output.sizes else total_written_sizes
        med_kb = _fast_median(list(s_src)[-32:]) / 1000.0 if s_src else 0.0
        elapsed_now = active_play_s + ((now_t - play_chunk_start) if play_chunk_start is not None else 0.0)
        written_now = total_written_count + output.written_count
        fps_now = written_now / elapsed_now if elapsed_now > 0.05 else fps
        hb = format_hud_bytes(
            term_rows, term_cols,
            grid_rows=rows, grid_cols=cols,
            media_pos_s=media_pos_s, duration_s=duration_s,
            paused=paused, muted=muted, audio_enabled=audio_enabled, volume=volume,
            keep_bias=keep_bias, av_offset_ms=av_offset_s * 1000.0,
            fps_val=fps_now, render_ms_med=med_ms, kb_med=med_kb,
            show_hud=show_hud, show_help=False,
            toast=active_toast, title=source.title, sub_label=_current_sub_label(), ab_mode=ab_mode,
        )
        hud_grid_rows = {(term_rows - 1) - top} if 0 <= (term_rows - 1) - top < rows else set()
        return hb, hud_grid_rows

    output = LatestFrameWriter(
        make_diff_writer(fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables),
        hud_fn=_hud_bytes,
        overlay_fn=_sub_overlay,
    )
    video = None
    stderr_drain = None
    reader = None
    frame_bytes = height * width * 3
    staging_pair = None
    drop_old_flag = bool(source.is_live)

    def _spawn_decoder(pos_s, rem_dur):
        nonlocal video, stderr_drain, reader
        dec_kw = {"fps": None if source.is_live else fps}
        if source.input_args:
            dec_kw["input_args"] = source.input_args
        if source.headers:
            dec_kw["headers"] = source.headers
        if not source.seekable:
            dec_kw["seekable"] = False
        if getattr(source, "is_capture", False):
            dec_kw["is_capture"] = True
        if sub_burn_idx is not None:
            dec_kw["sub_burn_index"] = sub_burn_idx
        video = decoder(source.video_url, pos_s, rem_dur, width, height, **dec_kw)
        stderr_drain = StderrDrain(video.stderr)
        reader = DecoderReader(
            video.stdout.fileno(),
            frame_bytes,
            staging_pair[0],
            staging_pair[1],
            drop_old=drop_old_flag,
        )

    def _close_video_fds(proc):
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def _start_audio_preroll(pos_s, rem_dur):
        """Pre-connect network miniaudio stream paused so video+audio start in sync on frame 0."""
        nonlocal audio_preroll
        audio_preroll = False
        if audio_player is None or muted or not is_url(audio_src):
            return False
        if not getattr(audio_player, "_use_c", False):
            return False
        if audio_player.start(pos_s, rem_dur):
            if audio_player.backend == "miniaudio":
                audio_player.set_paused(True)
                audio_preroll = True
                return True
            # Fell back to ffplay: stop now and start on frame 0 so audio never races ahead of video.
            audio_player.stop()
        return False

    def _stop_media(stop_audio=True):
        nonlocal total_reader_dropped, reader, video, stderr_drain, audio_preroll
        # Kill ffmpeg BEFORE closing pure-Python fallback reader (no wake_pipe -> avoids 1 s join stall & UAF).
        py_reader = reader is not None and getattr(reader, "_py", None) is not None
        if py_reader and video is not None:
            try:
                if video.poll() is None:
                    video.kill()
            except OSError:
                pass
        if reader is not None:
            total_reader_dropped += reader.stats().frames_dropped
            reader.close()
            reader = None
        if video is not None:
            try:
                if video.poll() is None:
                    video.kill()
            except OSError:
                pass
            _close_video_fds(video)
            try:
                video.wait(timeout=2.0)
            except Exception:
                pass
            video = None
        if stderr_drain is not None:
            stderr_drain.text(timeout=0.1)
            stderr_drain = None
        if stop_audio and audio_player is not None:
            audio_preroll = False
            audio_player.stop()

    def _respawn_media(target_pos_s, with_audio=True):
        nonlocal start, segment_start, segment_base_index, segment_media_start, media_pos_s
        nonlocal active_play_s, play_chunk_start, seg_frames, audio_track_dirty, audio_stepped_dirty, audio_preroll
        if not source.seekable:
            return
        if play_chunk_start is not None:
            active_play_s += time.perf_counter() - play_chunk_start
            play_chunk_start = None
        target_pos_s = max(0.0, float(target_pos_s))
        if duration_s and duration_s > 0:
            target_pos_s = min(target_pos_s, max(0.0, duration_s - 0.5))
        _stop_media(stop_audio=True)
        audio_track_dirty = False
        audio_stepped_dirty = False
        renderer.reset()
        output.clear_pending()
        output.repaint.set()
        rem_dur = max(0.0, args.duration - active_play_s) if args.duration is not None else None
        segment_media_start = target_pos_s
        media_pos_s = target_pos_s
        seg_frames = 0
        _spawn_decoder(target_pos_s, rem_dur)
        t_before = time.perf_counter()
        started_audio = False
        if with_audio and audio_player is not None and not muted:
            if is_url(audio_src) and _start_audio_preroll(target_pos_s, rem_dur):
                # Unpaused on post-seek frame 0 so network audio & video resume in lockstep.
                started_audio = False
            else:
                started_audio = audio_player.start(target_pos_s, rem_dur)
        t_after = time.perf_counter()
        audio_spawn = (t_after - t_before) if started_audio else 0.0
        # Anchor pacing on post-seek frame 0 when audio is not driving the clock (prevents dropping frames 0..9).
        segment_start = (t_after + av_offset_s - audio_spawn) if started_audio else None
        if start is None and segment_start is not None:
            start = segment_start
        segment_base_index = 0
        play_chunk_start = None if paused else t_after

    def _handle_actions(actions):
        nonlocal paused, muted, step_once, user_quit, show_hud, show_help, keep_bias, av_offset_s
        nonlocal active_play_s, play_chunk_start, volume, subs_enabled, sub_track_idx, sub_cues
        nonlocal audio_track_idx, audio_track_dirty, audio_stepped_dirty, nav_action, loop_enabled, ab_mode, segment_start, audio_preroll
        # Scan for quit first so burst keypresses never drop quit.
        if "quit" in actions:
            user_quit = True
            return True

        # Coalesce multiple seek events in a single read burst into one smooth seek!
        seek_deltas = {
            "seek_back_5": -5.0, "seek_fwd_5": 5.0,
            "seek_back_1": -1.0, "seek_fwd_1": 1.0,
            "seek_back_60": -60.0, "seek_fwd_60": 60.0,
        }
        total_seek = sum(seek_deltas[a] for a in actions if a in seek_deltas)
        other_actions = [a for a in actions if a not in seek_deltas]

        for act in other_actions:
            if isinstance(act, tuple) and act[0] == "mouse_click":
                _, mcol, mrow = act
                if mrow >= term_rows - 1 and duration_s and duration_s > 0 and source.seekable:
                    target = (max(0, mcol - 1) / max(1, term_cols - 1)) * duration_s
                    _toast(f"Seek {_fmt_time(target)} / {_fmt_time(duration_s)}")
                    _respawn_media(target, with_audio=not paused)
                    if paused:
                        step_once = True
                    return True
                continue
            if act == "next_track":
                nav_action = "next"
                user_quit = True
                return True
            if act == "prev_track":
                nav_action = "prev"
                user_quit = True
                return True
            if act == "pause":
                if not paused:
                    if play_chunk_start is not None:
                        active_play_s += time.perf_counter() - play_chunk_start
                        play_chunk_start = None
                    paused = True
                    audio_preroll = False
                    if audio_player is not None:
                        audio_player.set_paused(True)
                    _toast("Paused")
                    output.refresh_hud()
                else:
                    paused = False
                    step_once = False
                    if (audio_player is None or muted) and reader is not None:
                        # Zero-flash resume when muted or --no-audio: keep live pipe running without SYNC_CLEAR!
                        now_r = time.perf_counter()
                        segment_start = now_r - (media_pos_s - segment_media_start)
                        play_chunk_start = now_r
                        _toast("Playing")
                        output.refresh_hud()
                    elif (
                        audio_player is not None
                        and audio_player.active
                        and audio_player.backend == "miniaudio"
                        and not audio_track_dirty
                        and not audio_stepped_dirty
                        and reader is not None
                    ):
                        audio_player.set_paused(False)
                        now_r = time.perf_counter()
                        segment_start = now_r - (media_pos_s - segment_media_start)
                        play_chunk_start = now_r
                        _toast("Playing")
                        output.refresh_hud()
                    elif source.seekable:
                        _toast("Playing")
                        _respawn_media(media_pos_s, with_audio=not muted)
                        return True
                    else:
                        now_r = time.perf_counter()
                        segment_start = now_r - (media_pos_s - segment_media_start)
                        play_chunk_start = now_r
                        _toast("Playing")
                        output.refresh_hud()
            elif act == "step":
                if not paused:
                    if play_chunk_start is not None:
                        active_play_s += time.perf_counter() - play_chunk_start
                        play_chunk_start = None
                    paused = True
                    audio_preroll = False
                    if audio_player is not None:
                        audio_player.set_paused(True)
                audio_stepped_dirty = True
                if reader is None and source.seekable:
                    _respawn_media(media_pos_s, with_audio=False)
                step_once = True
                return True
            elif act == "mute":
                muted = not muted
                _toast("Muted" if muted else f"Volume {volume}%")
                if audio_player is not None:
                    need_respawn = audio_player.set_muted(muted)
                    if not muted and (need_respawn or audio_track_dirty or audio_stepped_dirty) and not paused and source.seekable:
                        _respawn_media(media_pos_s, with_audio=True)
                        return True
                output.refresh_hud()
            elif act in ("vol_up", "vol_down"):
                volume = max(0, min(150, volume + (5 if act == "vol_up" else -5)))
                if audio_player is not None:
                    audio_player.set_volume(volume)
                _toast(f"Volume {volume}%")
                output.refresh_hud()
            elif act == "audio_cycle":
                if audio_player is not None and not source.audio_url and len(audio_tracks) > 1:
                    audio_track_idx = (audio_track_idx + 1) % len(audio_tracks)
                    audio_player.track_index = audio_track_idx
                    _toast(f"Audio: {audio_tracks[audio_track_idx].label}")
                    if not paused and not muted and source.seekable:
                        _respawn_media(media_pos_s, with_audio=True)
                        return True
                    audio_track_dirty = True
                else:
                    _toast("Single audio track")
                output.refresh_hud()
            elif act == "sub_toggle":
                subs_enabled = not subs_enabled
                _toast("Subtitles ON" if subs_enabled else "Subtitles OFF")
                if paused and last_cells is not None:
                    output.submit(last_cells)
                else:
                    output.refresh_hud()
            elif act == "sub_cycle":
                text_tracks = [i for i, tr in enumerate(sub_tracks) if not tr.is_bitmap]
                if text_tracks:
                    cur_pos = text_tracks.index(sub_track_idx) if sub_track_idx in text_tracks else -1
                    sub_track_idx = text_tracks[(cur_pos + 1) % len(text_tracks)]
                    tr = sub_tracks[sub_track_idx]
                    subs_enabled = True
                    _start_embedded_sub_demux(tr.rel_index, notify_output=output)
                    _toast(f"Subtitles: {tr.label}")
                else:
                    _toast("No text subtitle tracks")
                output.refresh_hud()
            elif act in ("keep_plus", "keep_minus"):
                keep_bias = round(min(10.0, max(0.0, keep_bias + (0.5 if act == "keep_plus" else -0.5))), 2)
                if hasattr(renderer, "set_keep_bias"):
                    renderer.set_keep_bias(keep_bias)
                _toast(f"Steady bias {keep_bias:+.1f}")
                output.refresh_hud()
            elif act in ("av_plus", "av_minus"):
                av_offset_s += 0.025 if act == "av_plus" else -0.025
                _toast(f"A/V sync {av_offset_s * 1000.0:+.0f} ms")
                if not paused and audio_player is not None and not muted and source.seekable:
                    if audio_player.backend == "miniaudio":
                        segment_start += 0.025 if act == "av_plus" else -0.025
                    else:
                        _respawn_media(media_pos_s, with_audio=True)
                        return True
                output.refresh_hud()
            elif act == "loop_toggle":
                loop_enabled = not loop_enabled
                _toast("Loop ON" if loop_enabled else "Loop OFF")
                output.refresh_hud()
            elif act == "ab_toggle":
                ab_mode = not ab_mode
                _toast("A/B Split: Half-Block | Neural" if ab_mode else "Neural full-screen")
                output.refresh_hud()
            elif act == "screenshot":
                if last_cells is not None:
                    from aniterm.export import save_snapshot

                    ts_ms = int(time.time() * 1000)
                    candidates = [
                        Path(f"aniterm_snap_{ts_ms}.png"),
                        Path.home() / f"aniterm_snap_{ts_ms}.png",
                        Path(f"aniterm_snap_{ts_ms}.ans"),
                        Path.home() / f"aniterm_snap_{ts_ms}.ans",
                    ]
                    saved_path = None
                    for cand in candidates:
                        try:
                            save_snapshot(last_cells, cand, masks=_get_masks_bytes(), custom_tables=custom_tables)
                            saved_path = cand
                            break
                        except Exception:
                            continue
                    _toast(f"Saved {saved_path}" if saved_path is not None else "Snapshot failed (read-only/full dir)")
                    output.refresh_hud()
            elif act == "hud":
                show_hud = not show_hud
                if show_hud:
                    show_help = False
                if paused and last_cells is not None:
                    output.submit(last_cells)
                else:
                    output.refresh_hud()
            elif act == "help":
                show_help = not show_help
                if paused and last_cells is not None:
                    output.submit(last_cells)
                else:
                    output.refresh_hud()

        if total_seek != 0.0 and source.seekable:
            new_pos = max(0.0, media_pos_s + total_seek)
            if duration_s and duration_s > 0:
                new_pos = min(new_pos, max(0.0, duration_s - 0.5))
            _toast(f"Seek {_fmt_time(new_pos)}" + (f" / {_fmt_time(duration_s)}" if duration_s else ""))
            if paused:
                _respawn_media(new_pos, with_audio=False)
                step_once = True
            else:
                _respawn_media(new_pos, with_audio=True)
            return True
        return False

    def _on_winch(*_):
        nonlocal winch_pending, winch_deadline
        winch_pending = True
        winch_deadline = time.perf_counter() + 0.08

    def _on_term(*_):
        nonlocal user_quit
        user_quit = True

    key_reader = KeyReader(allow_dev_tty=source.is_stdin, mouse=use_mouse)
    previous_winch = signal.signal(signal.SIGWINCH, _on_winch) if hasattr(signal, "SIGWINCH") else None
    previous_term = signal.signal(signal.SIGTERM, _on_term) if hasattr(signal, "SIGTERM") else None
    previous_hup = signal.signal(signal.SIGHUP, _on_term) if hasattr(signal, "SIGHUP") else None
    previous_tstp = None
    previous_cont = None
    if hasattr(signal, "SIGTSTP"):
        def _on_tstp(*_):
            nonlocal tstp_pending
            tstp_pending = True

        def _on_cont(*_):
            nonlocal winch_pending, winch_deadline
            winch_pending = True
            winch_deadline = 0.0

        previous_tstp = signal.signal(signal.SIGTSTP, _on_tstp)
        previous_cont = signal.signal(signal.SIGCONT, _on_cont)

    last_win_size_poll = time.perf_counter()
    # Reconcile if the terminal finished maximizing while make_renderer() / CUDA warmup ran
    # (before SIGWINCH was installed above), or if the caller passed a pre-maximize grid size.
    post_init_sz = shutil.get_terminal_size((term_cols, term_rows))
    if post_init_sz != init_term_size:
        winch_pending = True
        winch_deadline = 0.0
    elif stdout_is_tty and source.seekable and post_init_sz.columns > 0 and post_init_sz.lines > 0:
        fit_r, fit_c, fit_t, fit_l = _fit_clamped_grid(post_init_sz.columns, post_init_sz.lines, aspect)
        if fit_r >= MIN_ROWS and fit_c >= 1 and (fit_r, fit_c, fit_t, fit_l) != (rows, cols, top, left):
            winch_pending = True
            winch_deadline = 0.0

    try:
        staging_pair = _alloc_staging_pair(renderer, (height, width, 3))
        _spawn_decoder(args.start, args.duration)
        _start_audio_preroll(args.start, args.duration)
        key_reader.__enter__()
        write_all(fd, ENTER + (MOUSE_ON if use_mouse else b""))
        output.start()
        while not user_quit:
            # Poll terminal size periodically on Windows (no SIGWINCH) AND POSIX TTYs
            # (WSL2/ConPTY can coalesce or drop SIGWINCH during maximize animations).
            win_poll_s = 0.12 if previous_winch is None else (0.20 if stdout_is_tty else None)
            if win_poll_s is not None and (time.perf_counter() - last_win_size_poll) >= win_poll_s:
                last_win_size_poll = time.perf_counter()
                cur_sz = shutil.get_terminal_size((term_cols, term_rows))
                if (cur_sz.lines, cur_sz.columns) != (term_rows, term_cols):
                    winch_pending = True
                    winch_deadline = 0.0

            # Handle Ctrl-Z synchronously in main loop so LatestFrameWriter & audio never race!
            if tstp_pending:
                tstp_pending = False
                was_paused = paused
                if play_chunk_start is not None:
                    active_play_s += time.perf_counter() - play_chunk_start
                    play_chunk_start = None
                _stop_media(stop_audio=True)
                output.close()
                key_reader.suspend()
                try:
                    write_all(fd, (MOUSE_OFF if use_mouse else b"") + LEAVE)
                except OSError:
                    pass
                signal.signal(signal.SIGTSTP, signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTSTP)
                # Resumed via `fg`!
                signal.signal(signal.SIGTSTP, _on_tstp)
                key_reader.resume()
                try:
                    write_all(fd, ENTER + (MOUSE_ON if use_mouse else b""))
                except OSError:
                    pass
                output = LatestFrameWriter(
                    make_diff_writer(fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables),
                    hud_fn=_hud_bytes, overlay_fn=_sub_overlay,
                )
                output.start()
                if source.seekable and not was_paused:
                    _respawn_media(media_pos_s, with_audio=not muted)
                elif not source.seekable:
                    if getattr(source, "is_capture", False) or is_url(source.video_url):
                        _spawn_decoder(0.0, None)
                    else:
                        user_quit = True
                        break
                winch_pending = True
                winch_deadline = 0.0
                continue

            if winch_pending and time.perf_counter() >= winch_deadline:
                winch_pending = False
                size = shutil.get_terminal_size((term_cols, term_rows))
                term_rows, term_cols = size.lines, size.columns
                new_rows, new_cols, new_top, new_left = _fit_clamped_grid(size.columns, size.lines, aspect)
                if not (new_rows >= 1 and new_cols >= 1 and new_top + new_rows < 1000 and new_left + new_cols < 1000):
                    if not too_small and audio_player is not None:
                        audio_player.set_paused(True)
                    too_small = True
                    try:
                        write_all(fd, SYNC_CLEAR)
                    except OSError:
                        pass
                    continue
                if too_small and audio_player is not None and not paused:
                    audio_player.set_paused(False)
                too_small = False
                if (new_rows, new_cols) != (rows, cols) and source.seekable:
                    last_cells = None
                    cur_elapsed = active_play_s + ((time.perf_counter() - play_chunk_start) if play_chunk_start is not None else 0.0)
                    total_written_sizes.extend(output.sizes)
                    total_write_ms.extend(output.write_ms)
                    total_written_count += output.written_count
                    total_superseded += output.superseded
                    output.sizes.clear()
                    output.write_ms.clear()
                    output.written_count = 0
                    output.superseded = 0
                    output.close()
                    if output.error:
                        break
                    write_all(fd, SYNC_CLEAR)
                    _stop_media(stop_audio=True)
                    if args.duration is not None and cur_elapsed >= args.duration:
                        break
                    rows, cols, top, left = new_rows, new_cols, new_top, new_left
                    width, height = cols * CELL_W, rows * CELL_H
                    frame_bytes = height * width * 3
                    renderer.reset()
                    _warmup_renderer(height, width)
                    staging_pair = _alloc_staging_pair(renderer, (height, width, 3))
                    output = LatestFrameWriter(
                        make_diff_writer(fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables),
                        hud_fn=_hud_bytes, overlay_fn=_sub_overlay,
                    )
                    output.start()
                    rem_dur = (args.duration - cur_elapsed) if args.duration is not None else None
                    segment_media_start = media_pos_s
                    seg_frames = 0
                    _spawn_decoder(media_pos_s, rem_dur)
                    t_before = time.perf_counter()
                    started_a = False
                    if audio_player is not None and not paused and not muted:
                        if is_url(audio_src) and _start_audio_preroll(media_pos_s, rem_dur):
                            started_a = False
                        else:
                            started_a = audio_player.start(media_pos_s, rem_dur)
                    t_after = time.perf_counter()
                    a_spawn = (t_after - t_before) if started_a else 0.0
                    segment_start = (t_after + av_offset_s - a_spawn) if started_a else None
                    segment_base_index = 0
                    play_chunk_start = None if paused else t_after
                    if paused:
                        step_once = True
                elif (new_top, new_left) != (top, left) and new_top + rows < 1000 and new_left + cols < 1000:
                    total_written_sizes.extend(output.sizes)
                    total_write_ms.extend(output.write_ms)
                    total_written_count += output.written_count
                    total_superseded += output.superseded
                    output.sizes.clear()
                    output.write_ms.clear()
                    output.written_count = 0
                    output.superseded = 0
                    output.close()
                    if output.error:
                        break
                    write_all(fd, SYNC_CLEAR)
                    top, left = new_top, new_left
                    output = LatestFrameWriter(
                        make_diff_writer(fd, rows, cols, top, left, args.tolerance, perceptual, custom_tables=custom_tables),
                        hud_fn=_hud_bytes, overlay_fn=_sub_overlay,
                    )
                    output.start()
                else:
                    output.repaint.set()
                if paused and last_cells is not None and last_cells.glyph.shape == (rows, cols):
                    output.submit(last_cells)
                    output.refresh_hud()

            if too_small:
                acts = key_reader.poll(0.05)
                if acts and _handle_actions(acts) and user_quit:
                    break
                continue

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

            if reader is None:
                if source.seekable:
                    _respawn_media(media_pos_s, with_audio=not paused and not muted)
                else:
                    break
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
                # Guard against 0-frame/corrupt inputs turning `--loop` into an unbounded ffmpeg fork-bomb!
                if loop_enabled and source.seekable and not user_quit and seg_frames > 0:
                    _respawn_media(float(args.start), with_audio=True)
                    continue
                break
            if output.error:
                break
            if (winch_pending and time.perf_counter() >= winch_deadline) or tstp_pending:
                continue

            slot, frame_index, _arrival_ns = item
            seg_frames += 1
            if start is None:
                t_before = time.perf_counter()
                if audio_preroll and audio_player is not None and not paused and not muted:
                    audio_player.set_paused(False)
                    audio_preroll = False
                    started_a = True
                else:
                    started_a = audio_player.start(args.start, args.duration) if (audio_player is not None and not paused and not muted) else False
                t_after = time.perf_counter()
                audio_spawn = (t_after - t_before) if started_a else 0.0
                start = t_after + av_offset_s - audio_spawn
                segment_start = start
                segment_base_index = frame_index
                play_chunk_start = None if paused else t_after
            elif segment_start is None:
                if audio_preroll and audio_player is not None and not paused and not muted:
                    audio_player.set_paused(False)
                    audio_preroll = False
                segment_start = time.perf_counter() + av_offset_s
                segment_base_index = frame_index
                if play_chunk_start is None and not paused:
                    play_chunk_start = segment_start

            media_pos_s = segment_media_start + (frame_index - segment_base_index) / fps

            if not paused and not source.is_live:
                # Closed-loop hardware audio clock when miniaudio is active; monotonic wall clock otherwise.
                # Positive av_offset_s delays video relative to audio identically on BOTH backends.
                audio_clk = audio_player.clock_seconds() if (audio_player is not None and not muted) else None
                if audio_clk is not None:
                    diff_s = (media_pos_s + av_offset_s) - audio_clk
                    if diff_s < -1.0 / fps:
                        late += 1
                        continue
                    due = time.perf_counter() + max(0.0, diff_s)
                else:
                    due = segment_start + (frame_index - segment_base_index) / fps
                    if time.perf_counter() > due + 1.0 / fps:
                        late += 1
                        continue
                restarted = False
                if time.perf_counter() < due:
                    while (
                        not (winch_pending and time.perf_counter() >= winch_deadline)
                        and not tstp_pending
                        and not user_quit
                        and not paused
                    ):
                        rem = due - time.perf_counter()
                        if rem <= 0:
                            break
                        acts = key_reader.poll(min(rem, 0.02))
                        if acts and _handle_actions(acts):
                            restarted = True
                            break
                        if not key_reader.active:
                            time.sleep(min(rem, 0.02))
                if (winch_pending and time.perf_counter() >= winch_deadline) or tstp_pending or user_quit or restarted or (paused and not step_once):
                    continue
            elif paused:
                step_once = False

            if (winch_pending and time.perf_counter() >= winch_deadline) or tstp_pending:
                continue

            cur_done_seq = output._done_seq
            if not sync_shown and output.latest_shown is not None and cur_done_seq != last_synced_seq and hasattr(renderer, "sync_shown"):
                renderer.sync_shown(output.latest_shown)
                last_synced_seq = cur_done_seq

            frame_buf = staging_pair[slot]
            if (winch_pending and time.perf_counter() >= winch_deadline) or tstp_pending:
                continue

            t0 = time.perf_counter()
            if render_staged_takes_arg:
                # Zero-copy pinned H2D directly from staging_pair[slot] (eliminates 5 MB/frame CPU memcpy!).
                cells = renderer.render_staged(frame_buf)
            else:
                renderer.staging = frame_buf
                cells = renderer.render_staged()
            render_ms.append((time.perf_counter() - t0) * 1e3)
            rendered += 1

            if ab_mode:
                cells = _half_block_left_half(frame_buf, cells, custom_tables=custom_tables, hb_idx=hb_idx)
            last_cells = cells

            if sync_shown:
                shown = output.submit_sync(cells)
                if shown is not None and hasattr(renderer, "sync_shown"):
                    if not ((winch_pending and time.perf_counter() >= winch_deadline) or tstp_pending):
                        renderer.sync_shown(shown)
            else:
                output.submit(cells)

            if can_save_history and save_history and source.seekable and not paused and media_pos_s >= 2.0:
                now_m = time.monotonic()
                if (now_m - last_history_save_t) >= HISTORY_SAVE_INTERVAL_S:
                    last_history_save_t = now_m
                    _persist_watch_position(media_pos_s, ignore_errors=True)
    except KeyboardInterrupt:
        user_quit = True
    finally:
        # Terminal restoration & child reaping MUST always complete even on BrokenPipeError.
        glyph_tier_out = getattr(renderer, "glyph_tier", "full")
        try:
            _cancel_sub_demux()
            if video is not None and video.poll() is None:
                video.kill()
            if audio_player is not None:
                audio_player.stop()
            if reader is not None:
                total_reader_dropped += reader.stats().frames_dropped
                reader.close()
            output.close()
            last_cells = None
            if hasattr(renderer, "close"):
                renderer.close()
            if hasattr(renderer, "graphs"):
                renderer.graphs = None
                renderer.graph = None
                renderer.buf = None
        finally:
            key_reader.__exit__(None, None, None)
            try:
                write_all(fd, (MOUSE_OFF if use_mouse else b"") + LEAVE)
            except OSError:
                pass
            if previous_winch is not None and hasattr(signal, "SIGWINCH"):
                signal.signal(signal.SIGWINCH, previous_winch)
            if previous_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, previous_term)
            if previous_hup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, previous_hup)
            if previous_tstp is not None and hasattr(signal, "SIGTSTP"):
                signal.signal(signal.SIGTSTP, previous_tstp)
            if previous_cont is not None and hasattr(signal, "SIGCONT"):
                signal.signal(signal.SIGCONT, previous_cont)
            if video is not None:
                _close_video_fds(video)
                try:
                    rc_v = video.wait(timeout=2.0)
                except Exception:
                    rc_v = 0
                stderr_msg = stderr_drain.text() if stderr_drain is not None else ""
                sigkill_rc = -signal.SIGKILL if hasattr(signal, "SIGKILL") else None
                if rc_v not in (0, sigkill_rc) and decode_error is None and not user_quit:
                    decode_error = f"ffmpeg exited with {rc_v}: {stderr_msg}"

    total_written_sizes.extend(output.sizes)
    total_write_ms.extend(output.write_ms)
    total_written_count += output.written_count
    total_superseded += output.superseded
    del renderer
    _torch = sys.modules.get("torch")
    if _torch is not None:
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
        elif hasattr(_torch, "mps") and hasattr(_torch.mps, "empty_cache") and _torch.backends.mps.is_available():
            _torch.mps.empty_cache()

    _persist_watch_position(media_pos_s)

    if play_chunk_start is not None:
        active_play_s += time.perf_counter() - play_chunk_start
    elapsed = active_play_s if active_play_s > 0.0 else (time.perf_counter() - start if start else 0.0)
    written = total_written_count
    total_late = late + total_reader_dropped
    report = {
        "grid": f"{cols}x{rows}",
        "tolerance": args.tolerance,
        "perceptual": perceptual,
        "glyph_tier": glyph_tier_out,
        "audio_backend": audio_player.last_backend if audio_player is not None else "none",
        "av_offset_ms": round(av_offset_s * 1000.0, 1),
        "sync_shown": sync_shown,
        "video_fps": round(fps, 3),
        "rendered": rendered,
        "written": written,
        "late": total_late,
        "reader_dropped": total_reader_dropped,
        "superseded": total_superseded,
        "shown_fps": round(written / elapsed, 2) if elapsed else 0.0,
        "nav": nav_action,
        "user_quit": user_quit,
        **stats("render_ms", render_ms),
        **stats("write_ms", total_write_ms),
        **stats("kb", [s / 1000 for s in total_written_sizes]),
    }
    if getattr(args, "stats", None):
        Path(normalize_local_path(args.stats)).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if json_stats:
        print(json.dumps(report, indent=2), file=sys.stderr)
    elif not quiet and nav_action is None:
        med_r = report["render_ms"]["median"]
        med_kb = report["kb"]["median"]
        print(
            f"aniterm: {written} frames @ {cols}x{rows} ({report['glyph_tier']}) | "
            f"{report['shown_fps']:.1f} fps | render {med_r:.2f} ms | {med_kb:.1f} KB/f | "
            f"pos {_fmt_time(media_pos_s)}" + (f"/{_fmt_time(duration_s)}" if duration_s else ""),
            file=sys.stderr,
        )
    if output.error:
        raise SystemExit(f"terminal write failed: {output.error}")
    if decode_error:
        raise SystemExit(decode_error)
    return report


def main(argv=None):
    """Unified `python -m aniterm.play` entry point delegating to `aniterm.cli`."""
    from aniterm.cli import main as cli_main

    raw = sys.argv[1:] if argv is None else list(argv)
    raise SystemExit(cli_main(["play", *raw]))


if __name__ == "__main__":
    main()
