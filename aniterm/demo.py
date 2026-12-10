"""Interactive demo (`aniterm demo`): real CC-BY anime clip with automatic zero-ffmpeg procedural fallback.

- Tries a cached/local CC-BY 4.0 Sol Levante clip when ffmpeg is installed and not `--synthetic`.
- Automatically falls back to the zero-file, zero-ffmpeg cel-shaded NumPy anime-stress demo whenever
  `--synthetic` is passed, `ffmpeg` is absent, `--offline` is set, or no clip is cached.
- Full live `KeyReader` support: Space pause, k/K steady bias, A split-screen A/B, i HUD, q/Esc quit.
"""

import math
from pathlib import Path
import shutil
import sys
import time
import numpy as np


def generate_demo_frame(frame_idx, height, width, fps=24.0):
    """Generate a single uint8 (H, W, 3) cel-shaded anime-stress test frame in pure NumPy."""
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


def _find_local_cc_by_clip():
    """Find a cached CC-BY Sol Levante clip if installed in aniterm's cache directory."""
    from aniterm.weights import cache_dir

    p = cache_dir() / "sol_levante_demo.mp4"
    return p if (p.is_file() and p.stat().st_size > 10_000) else None


def run_demo(
    net_spec="v3.2",
    duration=8.0,
    fps=24.0,
    tolerance=2,
    perceptual=True,
    keep_bias=0.0,
    offline=False,
    glyph_tier="auto",
    synthetic=False,
):
    """Run an interactive demo live in the terminal (real CC-BY clip when cached + ffmpeg, else procedural)."""
    from types import SimpleNamespace
    from aniterm.ansi import tables_for_net
    from aniterm.controls import KeyReader, format_hud_bytes
    from aniterm.glyphs import CELL_H, CELL_W
    from aniterm.play import (
        ENTER,
        LEAVE,
        _enable_win32_vt,
        _half_block_left_half,
        fit_grid,
        make_diff_writer,
        make_renderer,
        play,
        probe,
        select_device,
        write_all,
    )
    _enable_win32_vt()

    # If a CC-BY Sol Levante clip is cached locally and ffmpeg/ffprobe are available, play real anime!
    if not synthetic and shutil.which("ffmpeg") and shutil.which("ffprobe"):
        clip = _find_local_cc_by_clip()
        if clip is not None:
            size = shutil.get_terminal_size((120, 36))
            clip_fps, clip_aspect = probe(clip)
            rows, cols, top, left = fit_grid(size.columns, size.lines, clip_aspect)
            if rows >= 12:
                ns = SimpleNamespace(
                    video=clip, net=net_spec, start=0.0, duration=duration,
                    audio=True, tolerance=tolerance, perceptual=perceptual,
                    av_offset=0.0, sync_shown=False, compile=False,
                    keep_bias=keep_bias, lam=0.0, hud=True, offline=offline,
                    quiet=False, glyphs=glyph_tier, mouse=False, loop=False,
                    volume=100, sub_burn=False, no_subs=True, json_stats=False,
                    save_history=False, stats=None,
                )
                play(ns, rows, cols, top, left, clip_fps, aspect=clip_aspect)
                print("Try your own video or URL: aniterm video.mp4  |  aniterm https://youtube.com/...", file=sys.stderr)
                return 0

    size = shutil.get_terminal_size((120, 36))
    term_rows, term_cols = size.lines, size.columns
    rows, cols, top, left = fit_grid(term_cols, term_rows, 16.0 / 9.0)
    if rows < 12:
        raise SystemExit(f"terminal is {term_cols}x{term_rows}; zoom out or resize to at least 12 rows")

    import inspect
    import torch
    from aniterm.fast import GraphRenderer, cuda_kernels_compatible
    from aniterm.glyphs import apply_glyph_tier
    from aniterm.net import NetRenderer, load_net
    from aniterm.play import cuda_kernels_built

    device = select_device()
    net = load_net(net_spec, device=device, offline=offline)
    net, resolved_tier, _ = apply_glyph_tier(net, glyph_tier)
    if device == "cuda" and cuda_kernels_built() and cuda_kernels_compatible(
        n_glyphs=int(getattr(net, "n_glyphs", 739)), version=int(getattr(net, "version", 3))
    )[0]:
        renderer = GraphRenderer(net, half=True, keep_bias=keep_bias)
    else:
        if device == "cuda":
            print(
                "[aniterm] CUDA kernels not built; using PyTorch GPU fallback (run `make cuda` for 200+ fps).",
                file=sys.stderr,
            )
        nr_params = inspect.signature(NetRenderer.__init__).parameters
        if "fast_fallback" in nr_params:
            renderer = NetRenderer(net, keep_bias=keep_bias, fast_fallback=True)
        else:
            renderer = NetRenderer(net, keep_bias=keep_bias)
    custom_tables = tables_for_net(getattr(renderer, "net", net))
    h, w = rows * CELL_H, cols * CELL_W

    fd = sys.stdout.fileno()
    writer = make_diff_writer(fd, rows, cols, top, left, tolerance, perceptual=perceptual, custom_tables=custom_tables)
    try:
        writer_has_overlay = "overlay" in inspect.signature(writer.write).parameters
    except (TypeError, ValueError):
        writer_has_overlay = False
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

    write_all(fd, ENTER)
    t_start = time.perf_counter()
    try:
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
                            writer.invalidate_rows({(term_rows - 1) - top})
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
                    med_ms = float(np.median(render_ms[-16:])) if render_ms else 0.0
                    med_kb = float(np.median(sizes[-16:])) / 1000.0 if sizes else 0.0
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
        try:
            write_all(fd, LEAVE)
        except OSError:
            pass

    elapsed = max(1e-6, time.perf_counter() - t_start)
    med_ms = float(np.median(render_ms)) if render_ms else 0.0
    med_kb = float(np.median(sizes)) / 1000.0 if sizes else 0.0
    print(
        f"aniterm demo: {len(sizes)} frames @ {cols}x{rows} ({device}, {resolved_tier}) | "
        f"render {med_ms:.2f} ms median ({1000.0 / max(med_ms, 1e-3):.0f} fps cap) | "
        f"{med_kb:.1f} KB/f | {len(sizes) / elapsed:.1f} shown fps",
        file=sys.stderr,
    )
    print(
        "Next: play any local file, folder, or YouTube URL -> `aniterm video.mp4`  or  `aniterm https://youtube.com/...`",
        file=sys.stderr,
    )
    return 0
