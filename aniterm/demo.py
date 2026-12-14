"""Interactive demo (`aniterm demo`): streams the official JJK S2 OP ("SPECIALZ") via yt-dlp.

- Streams & caches the official TOHO animation creditless OP from YouTube (no copyrighted media hosted in repo).
- Repeat `aniterm demo` runs play instantly from `~/.cache/aniterm/media/` with full audio and live controls.
- Keep `--synthetic` (and `generate_demo_frame`) for offline tests, zero-ffmpeg fallback, and `aniterm bench`.
"""

import ctypes
import functools
import inspect
import math
import shutil
import sys
import time

# Official TOHO animation creditless Jujutsu Kaisen S2 Shibuya Incident Opening — King Gnu "SPECIALZ"
DEMO_URL = "https://www.youtube.com/watch?v=5yb2N3pnztU"
DEMO_TITLE = 'JJK S2 OP — "SPECIALZ" (TOHO animation)'


class _DTypeStub:
    __slots__ = ("name", "itemsize")

    def __init__(self, name="uint8", itemsize=1):
        self.name = name
        self.itemsize = itemsize

    def __str__(self):
        return self.name

    def __repr__(self):
        return f"dtype({self.name!r})"

    def __eq__(self, other):
        if isinstance(other, str):
            return self.name == other
        return getattr(other, "name", None) == self.name


_UINT8_DTYPE = _DTypeStub("uint8", 1)


class _CtypesView:
    __slots__ = ("data",)

    def __init__(self, addr):
        self.data = addr


class _EqResult:
    __slots__ = ("_eq",)

    def __init__(self, eq):
        self._eq = bool(eq)

    def all(self):
        return self._eq

    def any(self):
        return self._eq

    def __bool__(self):
        return self._eq


class _FrameBuf:
    """Lightweight zero-NumPy (H, W, 3) uint8 RGB frame buffer backed by a ctypes array."""

    __slots__ = ("_buf", "shape", "dtype", "ctypes", "nbytes", "ndim", "size")

    def __init__(self, buf, height, width):
        self._buf = buf
        self.shape = (int(height), int(width), 3)
        self.dtype = _UINT8_DTYPE
        self.ctypes = _CtypesView(ctypes.addressof(buf))
        self.nbytes = len(buf)
        self.ndim = 3
        self.size = self.nbytes

    def data_ptr(self):
        return self.ctypes.data

    @property
    def ptr(self):
        return self.ctypes.data

    def __len__(self):
        return self.shape[0]

    def __buffer__(self, flags):
        return memoryview(self._buf).cast("B", self.shape)

    def tobytes(self):
        return bytes(self._buf)

    def __bytes__(self):
        return bytes(self._buf)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        arr = np.ctypeslib.as_array(self._buf).reshape(self.shape)
        if dtype is not None and arr.dtype != np.dtype(dtype):
            return arr.astype(dtype)
        if copy:
            return arr.copy()
        return arr

    def __eq__(self, other):
        if isinstance(other, _FrameBuf):
            if self.shape != other.shape:
                return _EqResult(False)
            return _EqResult(memoryview(self._buf) == memoryview(other._buf))
        np_mod = sys.modules.get("numpy")
        if np_mod is not None and isinstance(other, np_mod.ndarray):
            return self.__array__() == other
        return NotImplemented


@functools.cache
def _c_demo_frame_fn():
    """Load `aniterm_generate_demo_frame` from `aniterm._native.load_core_lib()` if available."""
    try:
        from aniterm._native import load_core_lib

        lib = load_core_lib()
    except (ImportError, OSError):
        lib = None
    if lib is not None and hasattr(lib, "aniterm_generate_demo_frame"):
        fn = lib.aniterm_generate_demo_frame
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        fn.restype = None
        return fn
    return None


def _generate_demo_frame_py(frame_idx, height, width, fps=24.0):
    """Pure-NumPy fallback when compiled `_core` library is unavailable."""
    import numpy as np

    t = frame_idx / float(fps)
    aspect = width / max(1.0, float(height))
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-aspect, aspect, width, dtype=np.float32)[None, :]

    # 1. Vibrant anime twilight sky gradient (deep indigo -> coral-rose -> warm gold horizon)
    sky_t = np.clip((ys + 1.0) * 0.5, 0.0, 1.0)
    top_col = np.array([14.0, 20.0, 48.0], dtype=np.float32)
    mid_col = np.array([185.0, 56.0, 102.0], dtype=np.float32)
    bot_col = np.array([255.0, 168.0, 76.0], dtype=np.float32)
    img = np.where(
        sky_t[..., None] < 0.58,
        top_col + (mid_col - top_col) * (sky_t[..., None] / 0.58),
        mid_col + (bot_col - mid_col) * ((sky_t[..., None] - 0.58) / 0.42),
    )
    img = np.broadcast_to(img, (height, width, 3)).copy()

    # 2. Glowing setting sun + soft radial halo
    sun_x = 0.25 * math.sin(t * 0.6)
    sun_y = 0.08 + 0.06 * math.cos(t * 0.5)
    r2 = (xs - sun_x) ** 2 + (ys - sun_y) ** 2
    halo = np.exp(-r2 * 4.5)[..., None]
    img = np.clip(img + halo * np.array([120.0, 75.0, 40.0], dtype=np.float32), 0.0, 255.0)
    sun_mask = r2 < 0.075
    sun_rim = (r2 >= 0.075) & (r2 < 0.095)
    img[sun_mask] = np.array([255.0, 244.0, 214.0], dtype=np.float32)
    img[sun_rim] = np.array([255.0, 210.0, 130.0], dtype=np.float32)

    # 3. Rotating anime starburst / katana energy slashes (tests diagonal wedges & octants!)
    ang = t * 1.15
    ca, sa = math.cos(ang), math.sin(ang)
    rx = (xs - sun_x) * ca - (ys - sun_y) * sa
    ry = (xs - sun_x) * sa + (ys - sun_y) * ca
    for k in range(3):
        a = k * (math.pi / 3.0)
        ca2, sa2 = math.cos(a), math.sin(a)
        d = np.abs(rx * ca2 + ry * sa2)
        along = rx * (-sa2) + ry * ca2
        blade = (d < 0.032) & (along > 0.14) & (along < 1.35)
        outline = (d >= 0.032) & (d < 0.048) & (along > 0.13) & (along < 1.36)
        img[blade] = np.array([56.0, 215.0, 255.0], dtype=np.float32)
        img[outline] = np.array([12.0, 18.0, 34.0], dtype=np.float32)

    # 4. Crisp layered foreground mountains / cel-shaded silhouette with dark ink edge
    m1 = 0.42 + 0.18 * np.sin(xs * 2.1 + t * 0.45) + 0.07 * np.cos(xs * 5.2 - t * 0.3)
    m1_fill = ys > m1
    m1_edge = (ys > m1 - 0.025) & (ys <= m1 + 0.015)
    img[m1_fill] = np.array([24.0, 22.0, 44.0], dtype=np.float32)
    img[m1_edge] = np.array([255.0, 122.0, 69.0], dtype=np.float32)

    m2 = 0.64 + 0.12 * np.cos(xs * 3.0 - t * 0.9) + 0.05 * np.sin(xs * 7.5 + t * 0.5)
    m2_fill = ys > m2
    m2_edge = (ys > m2 - 0.022) & (ys <= m2 + 0.012)
    img[m2_fill] = np.array([10.0, 12.0, 24.0], dtype=np.float32)
    img[m2_edge] = np.array([10.0, 10.0, 18.0], dtype=np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def generate_demo_frame(frame_idx, height, width, fps=24.0):
    """Generate a single uint8 (H, W, 3) cel-shaded anime-stress test frame via C `_core` (zero NumPy)."""
    h, w = int(height), int(width)
    fn = _c_demo_frame_fn()
    if fn is not None:
        buf = (ctypes.c_uint8 * (h * w * 3))()
        fn(int(frame_idx), h, w, float(fps), ctypes.addressof(buf))
        return _FrameBuf(buf, h, w)
    return _generate_demo_frame_py(frame_idx, h, w, fps=fps)


def _emit_demo_notice(headline, details=(), tip=None, *, kind="warn"):
    """Emit a crisp, NO_COLOR/ASCII-safe status or fallback notice to stderr."""
    from aniterm.ui import Style, safe_print, use_color

    st = Style(use_color("auto", sys.stderr))
    if kind == "warn":
        prefix = st.warn("!") if st.enabled else "warning:"
    else:
        prefix = st.dim("·") if st.enabled else "-"
    safe_print(f"{prefix} {st.bold(headline)}", file=sys.stderr)
    for idx, line in enumerate(details):
        text = str(line).strip()
        if not text:
            continue
        formatted = text if idx == 0 else st.dim(text)
        safe_print(f"  {formatted}", file=sys.stderr)
    if tip:
        arrow = st.cyan("→") if st.enabled else "->"
        safe_print(f"  {arrow} {tip}", file=sys.stderr)


def _emit_demo_footer():
    """Print a concise next-step hint after demo playback finishes."""
    from aniterm.ui import Style, safe_print, use_color

    st = Style(use_color("auto", sys.stderr))
    arrow = st.cyan("→") if st.enabled else "->"
    safe_print(
        f"  {arrow} Play any local file, folder, or YouTube URL: "
        f"{st.bold('aniterm video.mp4')}  {st.dim('|')}  {st.bold('aniterm https://youtube.com/...')}",
        file=sys.stderr,
    )


def run_demo(
    net_spec="v3.2",
    duration=None,
    fps=24.0,
    tolerance=2,
    perceptual=True,
    keep_bias=0.0,
    offline=False,
    glyph_tier="auto",
    synthetic=False,
    cookies_from_browser=None,
):
    """Run the interactive demo live in the terminal (official JJK S2 OP via yt-dlp; `--synthetic` offline fallback)."""
    from types import SimpleNamespace
    from aniterm.ansi import tables_for_net
    from aniterm.controls import KeyReader, format_hud_bytes
    from aniterm.glyphs import CELL_H, CELL_W
    from aniterm.play import (
        ENTER,
        LEAVE,
        _enable_win32_vt,
        _fast_median,
        _half_block_left_half,
        fit_grid,
        make_diff_writer,
        make_renderer,
        play,
        select_device,
        write_all,
    )

    _enable_win32_vt()

    # Default: stream & cache official TOHO animation JJK S2 OP ("SPECIALZ") via yt-dlp
    if not synthetic and not offline:
        missing_bins = [b for b in ("ffmpeg", "ffprobe") if not shutil.which(b)]
        if missing_bins:
            _emit_demo_notice(
                f"{'/'.join(missing_bins)} not found on PATH — running offline --synthetic demo.",
                tip="Install ffmpeg for local video & YouTube playback.",
            )
            synthetic = True

    if not synthetic and not offline:
        size = shutil.get_terminal_size((120, 36))
        est_rows, _, _, _ = fit_grid(size.columns, size.lines, 16.0 / 9.0)
        if est_rows < 12:
            raise SystemExit(f"terminal is {size.columns}x{size.lines}; zoom out or resize to at least 12 rows")

        import threading
        from aniterm._constants import MODEL_PRESETS
        from aniterm.sources import resolve_source
        from aniterm.subtitles import probe_media_info

        # Overlap release weight fetch (on first run) with yt-dlp media fetch!
        weight_thread = None
        if net_spec in MODEL_PRESETS:
            from aniterm.weights import fetch_asset

            def _prefetch_weights():
                try:
                    fetch_asset(net_spec, quiet=True)
                except Exception:
                    pass

            weight_thread = threading.Thread(target=_prefetch_weights, name="aniterm-weights", daemon=True)
            weight_thread.start()

        # Always fetch native 1080p so 288x81 (1728x972) renders with zero upscaling blur.
        max_h = 1080
        src = None
        try:
            src = resolve_source(
                DEMO_URL,
                title=DEMO_TITLE,
                max_height=max_h,
                cookies_from_browser=cookies_from_browser,
                quiet=False,
            )
        except KeyboardInterrupt:
            return 130
        except RuntimeError as exc:
            raw_lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
            low_exc = str(exc).lower()
            has_hint = any(
                tok in low_exc
                for tok in ("--cookies-from-browser", "pip install", "uv tool install", "deno", "node 20")
            )
            tip = None
            if not has_hint:
                if any(tok in low_exc for tok in ("403", "sign in", "bot")):
                    tip = "Try passing `--cookies-from-browser chrome` (or firefox/edge), or play any local file: `aniterm video.mp4`"
                else:
                    tip = "Play any local file with `aniterm video.mp4`, or skip online fetch with `aniterm demo --synthetic`."
            _emit_demo_notice(
                "Could not fetch online demo — falling back to offline --synthetic demo.",
                details=raw_lines,
                tip=tip,
            )
            if weight_thread is not None:
                weight_thread.join(timeout=2.0)
            src = None
        else:
            if weight_thread is not None:
                weight_thread.join(timeout=30.0)

        if src is not None:
            src.title = DEMO_TITLE
            if src.fps_override and src.aspect_override and src.duration is not None:
                info = {
                    "fps": src.fps_override,
                    "aspect": src.aspect_override,
                    "duration": src.duration,
                    "audio_tracks": [],
                    "subtitle_tracks": [],
                }
            else:
                info = probe_media_info(src.video_url, headers=src.headers, input_args=src.input_args)
            clip_fps, clip_aspect = info["fps"], info["aspect"]
            # Re-read terminal size AFTER yt-dlp download so a freshly maximized Cinema Window is never stale.
            size = shutil.get_terminal_size((120, 36))
            rows, cols, top, left = fit_grid(size.columns, size.lines, clip_aspect)
            if rows < 12:
                raise SystemExit(f"terminal is {size.columns}x{size.lines}; zoom out or resize to at least 12 rows")
            ns = SimpleNamespace(
                video=src.video_url, source=src, net=net_spec, start=0.0, duration=duration,
                audio=True, tolerance=tolerance, perceptual=perceptual,
                av_offset=0.0, sync_shown=False, compile=False,
                keep_bias=keep_bias, lam=0.0, hud=False, offline=offline,
                quiet=False, glyphs=glyph_tier, mouse=False, loop=False,
                volume=100, sub_burn=False, no_subs=True, json_stats=False,
                save_history=False, stats=None,
            )
            play(ns, rows, cols, top, left, clip_fps, aspect=clip_aspect, source=src, media_info=info)
            _emit_demo_footer()
            return 0

    duration = 8.0 if duration is None else float(duration)

    size = shutil.get_terminal_size((120, 36))
    term_rows, term_cols = size.lines, size.columns
    rows, cols, top, left = fit_grid(term_cols, term_rows, 16.0 / 9.0)
    if rows < 12:
        raise SystemExit(f"terminal is {term_cols}x{term_rows}; zoom out or resize to at least 12 rows")

    renderer = make_renderer(
        net_spec,
        keep_bias=keep_bias,
        offline=offline,
        glyph_tier=glyph_tier,
    )
    resolved_tier = getattr(renderer, "glyph_tier", glyph_tier)
    backend_label = getattr(renderer, "backend", None) or select_device()
    custom_tables = tables_for_net(getattr(renderer, "net", renderer))
    h, w = rows * CELL_H, cols * CELL_W

    fd = sys.stdout.fileno()
    n_frames = max(1, int(round(duration * fps)))
    frame_period = 1.0 / fps

    render_ms = []
    sizes = []
    paused = False
    pause_started = None
    show_hud = True
    ab_mode = False
    cur_keep = float(keep_bias)
    i = 0
    entered_alt = False
    t_start = None

    try:
        writer = make_diff_writer(fd, rows, cols, top, left, tolerance, perceptual=perceptual, custom_tables=custom_tables)
        try:
            writer_has_overlay = "overlay" in inspect.signature(writer.write).parameters
        except (TypeError, ValueError):
            writer_has_overlay = False

        # Warm up frame 0 BEFORE entering alternate screen & starting wall-clock pacing (fixes cold-GPU fast-forward!).
        if str(getattr(renderer, "backend", "")).startswith("cuda"):
            from aniterm.ui import Style, safe_print, use_color

            st_warm = Style(use_color("auto", sys.stderr))
            safe_print(f"{st_warm.dim('[aniterm]')} warming GPU kernels...", file=sys.stderr, flush=True)
        _ = renderer(generate_demo_frame(0, h, w, fps=fps))
        if hasattr(renderer, "reset"):
            renderer.reset()

        write_all(fd, ENTER)
        entered_alt = True
        t_start = time.perf_counter()

        with KeyReader() as kr:
            while i < n_frames:
                acts = kr.poll(0.02 if paused else 0.0)
                quit_now = False
                for act in acts:
                    if act == "quit":
                        quit_now = True
                        break
                    if act == "pause":
                        paused = not paused
                        if paused:
                            pause_started = time.perf_counter()
                        elif pause_started is not None:
                            t_start += time.perf_counter() - pause_started
                            pause_started = None
                    elif act == "hud":
                        show_hud = not show_hud
                        if not show_hud:
                            hud_r = (term_rows - 1) - top
                            if 0 <= hud_r < rows:
                                writer.invalidate_rows({hud_r})
                            if left > 0 or hud_r < 0 or hud_r >= rows:
                                write_all(fd, f"\x1b[{term_rows};1H\x1b[0m\x1b[2K".encode("ascii"))
                    elif act == "ab_toggle":
                        ab_mode = not ab_mode
                    elif act in ("keep_plus", "keep_minus"):
                        cur_keep = round(min(10.0, max(0.0, cur_keep + (0.5 if act == "keep_plus" else -0.5))), 2)
                        if hasattr(renderer, "set_keep_bias"):
                            renderer.set_keep_bias(cur_keep)
                if quit_now:
                    break
                if paused:
                    continue

                frame = generate_demo_frame(i, h, w, fps=fps)
                t0 = time.perf_counter()
                cells = renderer(frame)
                render_ms.append((time.perf_counter() - t0) * 1e3)
                if ab_mode:
                    cells = _half_block_left_half(frame, cells, custom_tables=custom_tables)

                hud_b = b""
                if show_hud:
                    med_ms = _fast_median(render_ms[-16:]) if render_ms else 0.0
                    med_kb = _fast_median(sizes[-16:]) / 1000.0 if sizes else 0.0
                    hud_b = format_hud_bytes(
                        term_rows, term_cols,
                        grid_rows=rows, grid_cols=cols,
                        media_pos_s=i / fps, duration_s=duration,
                        paused=paused, keep_bias=cur_keep,
                        fps_val=fps, render_ms_med=med_ms, kb_med=med_kb,
                        show_hud=True, title=f"demo ({resolved_tier})", ab_mode=ab_mode,
                    )
                if writer_has_overlay and hud_b:
                    sizes.append(writer.write(cells, overlay=hud_b))
                else:
                    sizes.append(writer.write(cells))
                i += 1
                rem = (t_start + i * frame_period) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        if entered_alt:
            try:
                write_all(fd, LEAVE)
            except OSError:
                pass
        if hasattr(renderer, "close"):
            renderer.close()

    elapsed = max(1e-6, (time.perf_counter() - t_start) if t_start is not None else 1e-6)
    med_ms = _fast_median(render_ms) if render_ms else 0.0
    med_kb = _fast_median(sizes) / 1000.0 if sizes else 0.0
    from aniterm.ui import Style, safe_print, use_color

    st = Style(use_color("auto", sys.stderr))
    sep = st.dim("·") if st.enabled else "|"
    safe_print(
        f"{st.bold('aniterm demo')}  {len(sizes)} frames @ {cols}x{rows} ({backend_label}, {resolved_tier}) "
        f"{sep} {med_ms:.2f} ms median ({1000.0 / max(med_ms, 1e-3):.0f} fps cap) "
        f"{sep} {med_kb:.1f} KB/f {sep} {len(sizes) / elapsed:.1f} shown fps",
        file=sys.stderr,
    )
    _emit_demo_footer()
    return 0
