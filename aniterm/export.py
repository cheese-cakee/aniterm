"""Shareable clip exporter (`aniterm export`) and zero-install pre-baked ANSI preview generator.

Renders crisp `.mp4` (H.264 + AAC), `.gif` (palettegen), `.cast` (asciinema v2), `.png` / `.ans`
snapshots, or side-by-side `--split` comparisons directly from `aniterm`'s alpha-mask renderer —
no OBS / screen-recorder blur or DPI cropping required.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from aniterm.ansi import to_ansi_diff_bytes, tables_for_net
from aniterm.cells import render
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W
from aniterm.sources import ffmpeg_input_spec, resolve_source
from aniterm.subtitles import probe_media_info


def render_cells_rgb(cells, masks=None):
    """Render Cells into a crisp uint8 (H, W, 3) RGB image using exact glyph alpha masks."""
    m = ALPHA_MASKS if masks is None else masks
    return render(cells, masks=m)


def save_snapshot(cells, out_path, masks=None, custom_tables=None):
    """Save a single rendered frame as `.png` or `.ans` (standalone ANSI text)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".ans", ".ansi", ".txt"):
        data, _ = to_ansi_diff_bytes(cells, prev=None, tolerance=0, custom_tables=custom_tables)
        p.write_bytes(b"\x1b[2J\x1b[H" + data + b"\x1b[0m\n")
        return p
    from PIL import Image

    rgb = render_cells_rgb(cells, masks=masks)
    Image.fromarray(rgb).save(p)
    return p


def export_clip(
    source_spec,
    out_path,
    *,
    start=0.0,
    duration=8.0,
    cols=160,
    rows=None,
    net_spec="v3.2",
    glyph_tier="full",
    keep_bias=0.0,
    lam=0.0,
    tolerance=2,
    perceptual=True,
    split=False,
    include_audio=True,
    offline=False,
    quiet=False,
):
    """Export a video clip to `.mp4`, `.gif`, `.cast` (asciinema v2), `.ansi`, or `.png`."""
    from aniterm.play import make_renderer

    src = resolve_source(source_spec, quiet=quiet)
    info = probe_media_info(src.video_url, headers=src.headers, input_args=src.input_args)
    fps = info["fps"]
    aspect = info["aspect"]

    cols = max(20, int(cols))
    if rows is None:
        rows = max(12, int(round(cols / (2.0 * aspect))))
    else:
        rows = max(12, int(rows))
    width, height = cols * CELL_W, rows * CELL_H

    renderer = make_renderer(
        net_spec, lam=lam, keep_bias=keep_bias, offline=offline, glyph_tier=glyph_tier
    )
    resolved_tier = getattr(renderer, "glyph_tier", glyph_tier)
    net = getattr(renderer, "net", None)
    custom_tables = tables_for_net(net)
    masks_np = (
        net.masks.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
        if (net is not None and hasattr(net, "masks"))
        else ALPHA_MASKS
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()

    # Decode frames via ffmpeg
    vf = f"fps={fps:.6g},scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int"
    dec_cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if src.input_args:
        dec_cmd += src.input_args
    if start > 0:
        dec_cmd += ["-ss", f"{float(start):.3f}"]
    if duration is not None and ext != ".png":
        dec_cmd += ["-t", f"{float(duration):.3f}"]
    dec_cmd += ["-i", ffmpeg_input_spec(src.video_url), "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    frame_bytes = width * height * 3
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    n_frames = 0
    try:
        if ext in (".png", ".ans", ".ansi"):
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                raise RuntimeError(f"Could not decode a frame from {source_spec}")
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            cells = renderer(frame)
            save_snapshot(cells, out, masks=masks_np, custom_tables=custom_tables)
            return {"output": str(out), "frames": 1, "grid": f"{cols}x{rows}", "glyph_tier": resolved_tier}

        if ext == ".cast":
            header = {
                "version": 2,
                "width": cols,
                "height": rows,
                "title": f"aniterm — {src.title}",
                "env": {"TERM": "xterm-256color", "COLORTERM": "truecolor"},
            }
            prev_cells = None
            with out.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(header) + "\n")
                while True:
                    raw = dec.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                    cells = renderer(frame)
                    chunk, prev_cells = to_ansi_diff_bytes(
                        cells, prev=prev_cells, tolerance=tolerance, perceptual=perceptual,
                        custom_tables=custom_tables,
                    )
                    payload = ("\x1b[2J\x1b[H" if n_frames == 0 else "") + "\x1b[?2026h" + chunk.decode("utf-8") + "\x1b[0m\x1b[?2026l"
                    fh.write(json.dumps([round(n_frames / fps, 4), "o", payload]) + "\n")
                    n_frames += 1
            return {"output": str(out), "frames": n_frames, "grid": f"{cols}x{rows}", "glyph_tier": resolved_tier}

        # .mp4 / .gif / .webm visual video export
        out_w = width * 2 if split else width
        out_h = height
        # Ensure even dimensions for yuv420p
        enc_w = out_w + (out_w % 2)
        enc_h = out_h + (out_h % 2)
        pad_vf = f"pad={enc_w}:{enc_h}:0:0:color=0x0D1117"

        if ext == ".gif":
            gif_vf = f"{pad_vf},split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a"
            enc_cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6g}", "-i", "-",
                "-vf", gif_vf, str(out),
            ]
        else:
            has_audio = include_audio and bool(info.get("audio_tracks"))
            enc_cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6g}", "-i", "-",
            ]
            if has_audio:
                if start > 0:
                    enc_cmd += ["-ss", f"{float(start):.3f}"]
                if duration is not None:
                    enc_cmd += ["-t", f"{float(duration):.3f}"]
                enc_cmd += ["-i", ffmpeg_input_spec(src.video_url), "-map", "0:v:0", "-map", "1:a:0?"]
            enc_cmd += [
                "-vf", pad_vf,
                "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
            if has_audio:
                enc_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
            enc_cmd.append(str(out))

        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            while True:
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                cells = renderer(frame)
                rendered = render_cells_rgb(cells, masks=masks_np)
                if split:
                    combined = np.concatenate([frame, rendered], axis=1)
                    # Draw subtle 2px divider line down the middle
                    combined[:, width - 1 : width + 1] = (255, 95, 86)
                    enc.stdin.write(np.ascontiguousarray(combined).tobytes())
                else:
                    enc.stdin.write(np.ascontiguousarray(rendered).tobytes())
                n_frames += 1
        finally:
            if enc.stdin:
                enc.stdin.close()
        enc_err = enc.stderr.read().decode("utf-8", errors="replace") if enc.stderr else ""
        if enc.wait() != 0:
            raise RuntimeError(f"ffmpeg export failed: {enc_err.strip()}")
        return {"output": str(out), "frames": n_frames, "grid": f"{cols}x{rows}", "glyph_tier": resolved_tier}
    finally:
        if dec.poll() is None:
            dec.kill()
        dec.wait()


def build_zero_install_preview_script(
    source_spec,
    out_sh_path,
    *,
    start=0.0,
    duration=6.0,
    cols=120,
    rows=34,
    fps=15.0,
    net_spec="v3.2",
    glyph_tier="octants",
    offline=False,
):
    """Generate a self-contained zero-install bash+ANSI preview stream playable via `curl -sL <url> | bash`."""
    from aniterm.play import make_renderer

    src = resolve_source(source_spec, quiet=True)
    width, height = cols * CELL_W, rows * CELL_H
    renderer = make_renderer(net_spec, offline=offline, glyph_tier=glyph_tier)
    resolved_tier = getattr(renderer, "glyph_tier", glyph_tier)
    custom_tables = tables_for_net(getattr(renderer, "net", None))

    vf = f"fps={fps:.6g},scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int"
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-ss", f"{float(start):.3f}", "-t", f"{float(duration):.3f}",
        "-i", ffmpeg_input_spec(src.video_url),
        "-vf", vf, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    frame_bytes = width * height * 3
    dec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames_b64 = []
    import base64
    import zlib

    prev = None
    try:
        while True:
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            cells = renderer(frame)
            chunk, prev = to_ansi_diff_bytes(
                cells, prev=prev, tolerance=3, perceptual=True, custom_tables=custom_tables
            )
            frames_b64.append(base64.b64encode(zlib.compress(chunk, 9)).decode("ascii"))
    finally:
        if dec.poll() is None:
            dec.kill()
        dec.wait()

    out = Path(out_sh_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    delay = 1.0 / max(1.0, float(fps))
    script = f"""#!/usr/bin/env bash
# aniterm zero-install pure UTF-8 preview ({cols}x{rows}, {resolved_tier} tier, Sol Levante CC BY 4.0)
set -e
python3 - <<'PY'
import base64, sys, time, zlib
FRAMES = {json.dumps(frames_b64)}
delay = {delay:.5f}
sys.stdout.write("\\x1b[?1049h\\x1b[?25l\\x1b[0m\\x1b[2J")
sys.stdout.flush()
try:
    t0 = time.perf_counter()
    for i, blob in enumerate(FRAMES):
        data = zlib.decompress(base64.b64decode(blob))
        sys.stdout.buffer.write(b"\\x1b[?2026h" + data + b"\\x1b[0m\\x1b[?2026l")
        sys.stdout.buffer.flush()
        rem = (t0 + (i + 1) * delay) - time.perf_counter()
        if rem > 0:
            time.sleep(rem)
finally:
    sys.stdout.write("\\x1b[?2026l\\x1b[0m\\x1b[?25h\\x1b[?1049l")
    sys.stdout.flush()
print("aniterm — pure UTF-8 terminal anime (222+ fps on GPU). Install: uv tool install aniterm-cli --torch-backend=auto")
PY
"""
    out.write_text(script, encoding="utf-8")
    try:
        os.chmod(out, 0o755)
    except OSError:
        pass
    return {"output": str(out), "frames": len(frames_b64), "size_bytes": out.stat().st_size}
