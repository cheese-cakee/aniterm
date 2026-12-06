"""Zero-file 5-second procedural anime-stress demo (`aniterm demo`).

Generates a crisp cel-shaded synthetic anime scene in pure NumPy (twilight sky gradient,
glowing sun, drifting speed-lines, sharp rotating diagonal silhouettes with dark ink outlines)
and pipes it straight through aniterm's real neural renderer + C ANSI diff encoder —
requiring ZERO local video files and ZERO ffmpeg!
"""

import math
import shutil
import sys
import time
import numpy as np


def generate_demo_frame(frame_idx, height, width, fps=24.0):
    """Generate a single uint8 (H, W, 3) cel-shaded anime-stress test frame in pure NumPy."""
    t = frame_idx / float(fps)
    # Normalized coordinates: x in [-aspect, aspect], y in [-1, 1]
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
    # 3 crisp diagonal blades passing through center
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


def run_demo(net_spec="v3.2", duration=8.0, fps=24.0, tolerance=2, perceptual=True, keep_bias=0.0, offline=False):
    """Run the zero-file procedural demo live in the terminal using the real neural renderer + C ANSI encoder."""
    import torch
    from aniterm.ansi import tables_for_net
    from aniterm.fast import GraphRenderer
    from aniterm.glyphs import CELL_H, CELL_W
    from aniterm.net import NetRenderer, load_net
    from aniterm.play import ENTER, LEAVE, cuda_kernels_built, fit_grid, make_diff_writer, write_all

    size = shutil.get_terminal_size((120, 36))
    rows, cols, top, left = fit_grid(size.columns, size.lines, 16.0 / 9.0)
    if rows < 12:
        raise SystemExit(f"terminal is {size.columns}x{size.lines}; zoom out or resize to at least 12 rows")

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    net = load_net(net_spec, device=device, offline=offline)
    if has_cuda and cuda_kernels_built():
        renderer = GraphRenderer(net, half=True, keep_bias=keep_bias)
    else:
        if has_cuda:
            print(
                "[aniterm] CUDA kernels not built; using slower PyTorch CUDA fallback (run `make cuda` for 200+ fps).",
                file=sys.stderr,
            )
        renderer = NetRenderer(net, keep_bias=keep_bias)
    custom_tables = tables_for_net(getattr(renderer, "net", net))
    h, w = rows * CELL_H, cols * CELL_W

    fd = sys.stdout.fileno()
    writer = make_diff_writer(fd, rows, cols, top, left, tolerance, perceptual=perceptual, custom_tables=custom_tables)
    n_frames = max(1, int(round(duration * fps)))
    frame_period = 1.0 / fps

    render_ms = []
    sizes = []
    write_all(fd, ENTER)
    t_start = time.perf_counter()
    try:
        for i in range(n_frames):
            target_t = t_start + i * frame_period
            frame = generate_demo_frame(i, h, w, fps=fps)
            t0 = time.perf_counter()
            cells = renderer(frame)
            render_ms.append((time.perf_counter() - t0) * 1e3)
            sizes.append(writer.write(cells))
            rem = target_t + frame_period - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        write_all(fd, LEAVE)

    elapsed = max(1e-6, time.perf_counter() - t_start)
    med_ms = float(np.median(render_ms)) if render_ms else 0.0
    med_kb = float(np.median(sizes)) / 1000.0 if sizes else 0.0
    print(
        f"aniterm demo: {len(sizes)} frames @ {cols}x{rows} ({device}) | "
        f"render {med_ms:.2f} ms median ({1000.0 / max(med_ms, 1e-3):.0f} fps cap) | "
        f"{med_kb:.1f} KB/f | {len(sizes) / elapsed:.1f} shown fps",
        file=sys.stderr,
    )
    return 0
