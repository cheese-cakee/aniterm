"""Shareable clip exporter (`aniterm export`) and zero-install pre-baked ANSI preview generator.

Renders crisp `.mp4` (H.264 + AAC), `.gif` (palettegen), `.cast` (asciinema v2), `.png` / `.ans`
snapshots, or side-by-side `--split` comparisons directly from `aniterm`'s C float32 alpha-mask
rasterizer with zero Pillow, PyTorch, or NumPy runtime dependency and deadlock-free drained pipes.
"""

import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

from aniterm.ansi import render_cells_rgb_fast, tables_for_net, to_ansi_diff_bytes
from aniterm.glyphs import ALPHA_MASKS_F32_BYTES, CELL_H, CELL_W
from aniterm.sources import (
    build_ffmpeg_header_args,
    ffmpeg_input_spec,
    ffmpeg_passthrough_args,
    is_url,
    normalize_local_path,
    resolve_source,
)
from aniterm.subtitles import probe_media_info


def _as_flat_mv(buf):
    """Return a flat 1D unsigned-byte memoryview over bytes/bytearray/memoryview/ctypes/_FrameBuf/ndarray."""
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(buf, np_mod.ndarray):
        if not buf.flags.c_contiguous or str(buf.dtype) != "uint8":
            buf = np_mod.ascontiguousarray(buf, dtype=np_mod.uint8)
    try:
        return memoryview(buf).cast("B")
    except TypeError:
        pass
    inner = getattr(buf, "_buf", None)
    if inner is not None:
        return memoryview(inner).cast("B")
    if hasattr(buf, "tobytes"):
        return memoryview(buf.tobytes())
    ct = getattr(buf, "ctypes", None)
    nbytes = getattr(buf, "nbytes", None)
    if ct is not None and hasattr(ct, "data") and nbytes is not None:
        return memoryview((ctypes.c_uint8 * int(nbytes)).from_address(int(ct.data))).cast("B")
    raise TypeError(f"unsupported RGB buffer type: {type(buf).__name__}")


def _extract_masks(renderer):
    """Extract float32 glyph alpha masks from NativeRenderer or legacy PyTorch nn.Module without importing torch/numpy."""
    src = getattr(renderer, "net", renderer)
    m = getattr(src, "masks", None)
    if m is None:
        return ALPHA_MASKS_F32_BYTES
    if hasattr(m, "detach"):
        return m.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
    return m


def write_rgb_png(path, rgb, width=None, height=None):
    """Zero-dependency stdlib RGB24 PNG writer (works on memoryview/bytes/bytearray/_FrameBuf/ndarray)."""
    shape = getattr(rgb, "shape", None)
    if width is not None and height is not None:
        h, w = int(height), int(width)
    elif shape is not None:
        shape = tuple(shape)
        if len(shape) != 3 or shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) uint8 RGB image, got {shape}")
        h, w = int(shape[0]), int(shape[1])
    else:
        raise ValueError("width and height are required when rgb has no .shape attribute")

    mv = _as_flat_mv(rgb)
    stride = w * 3
    if len(mv) != h * stride:
        raise ValueError(f"expected {h * stride} RGB bytes for ({h}, {w}, 3), got {len(mv)}")

    raw = bytearray(h * (1 + stride))
    for y in range(h):
        off = y * (1 + stride)
        src_off = y * stride
        raw[off] = 0  # PNG filter type 0 (None)
        raw[off + 1 : off + 1 + stride] = mv[src_off : src_off + stride]

    def _chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    Path(path).write_bytes(png)
    return Path(path)


def render_cells_rgb(cells, masks=None, out=None):
    """Render Cells into a crisp uint8 (H, W, 3) RGB image using exact C float32 glyph alpha masks."""
    m = ALPHA_MASKS_F32_BYTES if masks is None else masks
    return render_cells_rgb_fast(cells, masks=m, out=out)


def save_snapshot(cells, out_path, masks=None, custom_tables=None):
    """Save a single rendered frame as `.png` or `.ans` (standalone ANSI text)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".ans", ".ansi", ".txt"):
        data, _ = to_ansi_diff_bytes(cells, prev=None, tolerance=0, custom_tables=custom_tables)
        p.write_bytes(b"\x1b[2J\x1b[H" + data + b"\x1b[0m\n")
        return p
    rows, cols = cells.glyph.shape
    rgb = render_cells_rgb(cells, masks=masks)
    return write_rgb_png(p, rgb, width=cols * CELL_W, height=rows * CELL_H)


def _alloc_split_buf(width, height):
    """Allocate a reusable (height, width*2, 3) RGB24 buffer with a 2px coral divider."""
    dst_stride = width * 6
    left_bytes = (width - 1) * 3
    buf = bytearray(height * dst_stride)
    sep = bytes((255, 95, 86)) * 2
    for y in range(height):
        off = y * dst_stride + left_bytes
        buf[off : off + 6] = sep
    return memoryview(buf)


def _fill_split_buf(combined_mv, src_mv, ren_mv, width, height):
    """Fill pre-allocated side-by-side RGB24 buffer with Source (left) | aniterm (right)."""
    src_stride = width * 3
    dst_stride = width * 6
    left_bytes = (width - 1) * 3
    right_off = (width + 1) * 3
    for y in range(height):
        s0, d0 = y * src_stride, y * dst_stride
        combined_mv[d0 : d0 + left_bytes] = src_mv[s0 : s0 + left_bytes]
        combined_mv[d0 + right_off : d0 + dst_stride] = ren_mv[s0 + 3 : s0 + src_stride]
    return combined_mv


def _close_proc(proc):
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.kill()
    except OSError:
        pass
    for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


SUPPORTED_EXPORT_EXTS = (".mp4", ".webm", ".gif", ".cast", ".png", ".ans", ".ansi", ".txt")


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
    """Export a video clip to `.mp4`, `.webm`, `.gif`, `.cast` (asciinema v2), `.ans`/`.txt`, or `.png`."""
    from aniterm.play import StderrDrain, make_renderer

    out = Path(normalize_local_path(out_path))
    ext = out.suffix.lower()
    if ext not in SUPPORTED_EXPORT_EXTS:
        raise ValueError(
            f"unsupported export format {ext or '(none)'!r}; choose from {', '.join(SUPPORTED_EXPORT_EXTS)} (or .sh)"
        )

    src = resolve_source(source_spec, quiet=quiet)
    info = probe_media_info(src.video_url, headers=src.headers, input_args=src.input_args)
    fps = info["fps"]
    aspect = info["aspect"]

    cols = max(20, int(cols))
    if rows is None:
        raw_rows = max(12, int(round(cols / (2.0 * aspect))))
        # Bound portrait 9:16 exports so ffmpeg palettegen/encoding stays fast and crisp.
        max_auto_rows = max(68, int(round(cols * 0.6)))
        if raw_rows > max_auto_rows:
            rows = max_auto_rows
            cols = max(20, int(round(rows * 2.0 * aspect)))
        else:
            rows = raw_rows
    else:
        rows = max(12, int(rows))
    width, height = cols * CELL_W, rows * CELL_H

    renderer = make_renderer(
        net_spec, lam=lam, keep_bias=keep_bias, offline=offline, glyph_tier=glyph_tier
    )
    dec = None
    dec_err_drain = None
    prog_shown = False

    def _clear_progress():
        nonlocal prog_shown
        if prog_shown:
            sys.stderr.write("\r\x1b[2K")
            sys.stderr.flush()
            prog_shown = False

    try:
        resolved_tier = getattr(renderer, "glyph_tier", glyph_tier)
        custom_tables = tables_for_net(getattr(renderer, "net", renderer))
        masks_obj = _extract_masks(renderer)

        out.parent.mkdir(parents=True, exist_ok=True)

        # Decode frames via ffmpeg (fast area scaling + audio/data disabled + drained stderr to prevent 64 KB deadlocks)
        vf = f"fps={fps:.6g},scale={width}:{height}:flags=area"
        dec_cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "0"]
        if src.input_args:
            dec_cmd += list(src.input_args)
        elif src.headers:
            dec_cmd += build_ffmpeg_header_args(src.headers, is_network=is_url(src.video_url), url=src.video_url)
        if start > 0:
            dec_cmd += ["-ss", f"{float(start):.3f}"]
        if duration is not None and ext not in (".png", ".ans", ".ansi", ".txt"):
            dec_cmd += ["-t", f"{float(duration):.3f}"]
        dec_cmd += [
            "-i", ffmpeg_input_spec(src.video_url),
            "-an", "-sn", "-dn", "-map", "0:v:0",
            "-vf", vf, *ffmpeg_passthrough_args(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]

        frame_bytes = width * height * 3
        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        dec_err_drain = StderrDrain(dec.stderr)

        n_frames = 0
        show_prog = (
            (not quiet)
            and sys.stderr.isatty()
            and os.environ.get("ANITERM_NO_PROGRESS", "").strip().lower() in ("", "0", "false", "no")
        )
        est_frames = int(round(float(duration) * float(fps))) if (duration is not None and fps > 0) else 0
        t_exp0 = None
        last_prog_t = 0.0

        def _tick_progress(done_n):
            nonlocal t_exp0, last_prog_t, prog_shown
            if not show_prog:
                return
            import time as _time

            now = _time.monotonic()
            if t_exp0 is None:
                t_exp0 = now
            if done_n > 1 and (now - last_prog_t) < 0.12:
                return
            last_prog_t = now
            prog_shown = True
            elapsed = max(1e-3, now - t_exp0)
            rate = done_n / elapsed
            if est_frames > 0:
                pct = min(100.0, 100.0 * done_n / est_frames)
                sys.stderr.write(f"\r  Exporting {out.name}  {done_n}/{est_frames} frames ({pct:4.0f}%)  {rate:5.1f} fps   ")
            else:
                sys.stderr.write(f"\r  Exporting {out.name}  {done_n} frames  {rate:5.1f} fps   ")
            sys.stderr.flush()

        if ext in (".png", ".ans", ".ansi", ".txt"):
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                err_txt = dec_err_drain.text(timeout=1.0).strip()
                raise RuntimeError(f"Could not decode a frame from {source_spec}" + (f": {err_txt}" if err_txt else ""))
            frame = memoryview(raw).cast("B", (height, width, 3))
            cells = renderer(frame)
            if ext == ".png" and split:
                rendered = render_cells_rgb(cells, masks=masks_obj)
                combined_mv = _alloc_split_buf(width, height)
                _fill_split_buf(combined_mv, memoryview(raw), _as_flat_mv(rendered), width, height)
                write_rgb_png(out, combined_mv, width=width * 2, height=height)
            else:
                save_snapshot(cells, out, masks=masks_obj, custom_tables=custom_tables)
            return {
                "output": str(out),
                "frames": 1,
                "grid": f"{cols}x{rows}",
                "glyph_tier": resolved_tier,
                "size_bytes": out.stat().st_size if out.is_file() else 0,
            }

        if ext == ".cast":
            header = {
                "version": 2,
                "width": cols,
                "height": rows,
                "title": f"aniterm - {src.title}",
                "env": {"TERM": "xterm-256color", "COLORTERM": "truecolor"},
            }
            prev_cells = None
            with out.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(header) + "\n")
                while True:
                    raw = dec.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    frame = memoryview(raw).cast("B", (height, width, 3))
                    cells = renderer(frame)
                    chunk, prev_cells = to_ansi_diff_bytes(
                        cells, prev=prev_cells, tolerance=tolerance, perceptual=perceptual,
                        custom_tables=custom_tables,
                    )
                    payload = ("\x1b[2J\x1b[H" if n_frames == 0 else "") + "\x1b[?2026h" + chunk.decode("utf-8") + "\x1b[0m\x1b[?2026l"
                    fh.write(json.dumps([round(n_frames / fps, 4), "o", payload]) + "\n")
                    n_frames += 1
                    _tick_progress(n_frames)
            _clear_progress()
            if n_frames == 0:
                out.unlink(missing_ok=True)
                err_txt = dec_err_drain.text(timeout=1.0).strip()
                raise RuntimeError(f"Decoded 0 frames from {source_spec} (check --start / source)" + (f": {err_txt}" if err_txt else ""))
            return {
                "output": str(out),
                "frames": n_frames,
                "grid": f"{cols}x{rows}",
                "glyph_tier": resolved_tier,
                "size_bytes": out.stat().st_size if out.is_file() else 0,
            }

        # .mp4 / .webm / .gif visual video export
        out_w = width * 2 if split else width
        out_h = height
        need_pad = (out_w % 2 != 0) or (out_h % 2 != 0)
        enc_w = out_w + (out_w % 2)
        enc_h = out_h + (out_h % 2)
        pad_vf = f"pad={enc_w}:{enc_h}:0:0:color=0x0D1117" if need_pad else None

        if ext == ".gif":
            prefix = f"{pad_vf}," if pad_vf else ""
            gif_vf = f"{prefix}split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a"
            enc_cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6g}", "-i", "-",
                "-vf", gif_vf, str(out),
            ]
        else:
            audio_src = src.audio_url or src.video_url
            has_audio = include_audio and (bool(src.audio_url) or bool(info.get("audio_tracks")))
            enc_cmd = [
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6g}", "-i", "-",
            ]
            if has_audio:
                if src.input_args and (audio_src == src.video_url or is_url(audio_src)):
                    enc_cmd += list(src.input_args)
                elif src.headers and is_url(audio_src):
                    enc_cmd += build_ffmpeg_header_args(src.headers, is_network=True, url=audio_src)
                if start > 0:
                    enc_cmd += ["-ss", f"{float(start):.3f}"]
                if duration is not None:
                    enc_cmd += ["-t", f"{float(duration):.3f}"]
                enc_cmd += ["-i", ffmpeg_input_spec(audio_src), "-map", "0:v:0", "-map", "1:a:0?"]
            if pad_vf:
                enc_cmd += ["-vf", pad_vf]
            if ext == ".webm":
                enc_cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-pix_fmt", "yuv420p"]
                if has_audio:
                    enc_cmd += ["-c:a", "libopus", "-b:a", "128k", "-shortest"]
            else:
                enc_cmd += [
                    "-c:v", "libx264", "-preset", "fast", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                ]
                if has_audio:
                    enc_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
            enc_cmd.append(str(out))

        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        enc_err_drain = StderrDrain(enc.stderr)
        combined_mv = _alloc_split_buf(width, height) if split else None

        broken_pipe = False
        try:
            while True:
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = memoryview(raw).cast("B", (height, width, 3))
                cells = renderer(frame)
                rendered = render_cells_rgb(cells, masks=masks_obj)
                ren_mv = _as_flat_mv(rendered)
                try:
                    if split:
                        _fill_split_buf(combined_mv, memoryview(raw), ren_mv, width, height)
                        enc.stdin.write(combined_mv)
                    else:
                        enc.stdin.write(ren_mv)
                except BrokenPipeError:
                    broken_pipe = True
                    break
                n_frames += 1
                _tick_progress(n_frames)
        except BaseException:
            _clear_progress()
            _close_proc(enc)
            out.unlink(missing_ok=True)
            raise
        _clear_progress()
        if enc.stdin:
            try:
                enc.stdin.close()
            except OSError:
                pass
        rc_enc = enc.wait()
        enc_err = enc_err_drain.text(timeout=2.0).strip()
        if enc.stderr:
            try:
                enc.stderr.close()
            except OSError:
                pass
        if rc_enc != 0 or broken_pipe:
            out.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg export failed: {enc_err or 'encoder exited early'}")
        if n_frames == 0:
            out.unlink(missing_ok=True)
            err_txt = dec_err_drain.text(timeout=1.0).strip()
            raise RuntimeError(f"Decoded 0 frames from {source_spec} (check --start / source)" + (f": {err_txt}" if err_txt else ""))
        return {
            "output": str(out),
            "frames": n_frames,
            "grid": f"{cols}x{rows}",
            "glyph_tier": resolved_tier,
            "size_bytes": out.stat().st_size if out.is_file() else 0,
        }
    except BaseException:
        _clear_progress()
        if ext in (".png", ".ans", ".ansi", ".txt", ".cast"):
            out.unlink(missing_ok=True)
        raise
    finally:
        _close_proc(dec)
        if dec_err_drain is not None:
            dec_err_drain.text(timeout=0.5)
        if hasattr(renderer, "close"):
            renderer.close()


def build_zero_install_preview_script(
    source_spec,
    out_sh_path,
    *,
    start=0.0,
    duration=6.0,
    cols=120,
    rows=None,
    fps=15.0,
    net_spec="v3.2",
    glyph_tier="octants",
    offline=False,
):
    """Generate a self-contained zero-install bash+ANSI preview stream playable via `curl -sL <url> | bash`."""
    import base64
    from aniterm.play import StderrDrain, make_renderer

    src = resolve_source(source_spec, quiet=True)
    cols = max(20, int(cols))
    if rows is None:
        info = probe_media_info(src.video_url, headers=src.headers, input_args=src.input_args)
        rows = max(12, int(round(cols / (2.0 * info["aspect"]))))
    else:
        rows = max(12, int(rows))
    width, height = cols * CELL_W, rows * CELL_H
    renderer = make_renderer(net_spec, offline=offline, glyph_tier=glyph_tier)
    dec = None
    dec_err_drain = None
    frames_b64 = []
    err_txt = ""
    try:
        resolved_tier = getattr(renderer, "glyph_tier", glyph_tier)
        custom_tables = tables_for_net(getattr(renderer, "net", renderer))

        vf = f"fps={fps:.6g},scale={width}:{height}:flags=area"
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if src.input_args:
            cmd += list(src.input_args)
        elif src.headers:
            cmd += build_ffmpeg_header_args(src.headers, is_network=is_url(src.video_url), url=src.video_url)
        cmd += [
            "-ss", f"{float(start):.3f}", "-t", f"{float(duration):.3f}",
            "-i", ffmpeg_input_spec(src.video_url),
            "-an", "-sn", "-dn", "-map", "0:v:0",
            "-vf", vf, *ffmpeg_passthrough_args(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        frame_bytes = width * height * 3
        dec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        dec_err_drain = StderrDrain(dec.stderr)

        prev = None
        while True:
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = memoryview(raw).cast("B", (height, width, 3))
            cells = renderer(frame)
            chunk, prev = to_ansi_diff_bytes(
                cells, prev=prev, tolerance=3, perceptual=True, custom_tables=custom_tables
            )
            frames_b64.append(base64.b64encode(zlib.compress(chunk, 9)).decode("ascii"))
    finally:
        _close_proc(dec)
        if dec_err_drain is not None:
            err_txt = dec_err_drain.text(timeout=0.5).strip()
        if hasattr(renderer, "close"):
            renderer.close()

    if not frames_b64:
        raise RuntimeError(f"Decoded 0 frames from {source_spec} (check --start / source)" + (f": {err_txt}" if err_txt else ""))

    out = Path(normalize_local_path(out_sh_path))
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
print("aniterm - pure UTF-8 terminal anime (222+ fps on GPU). Try: uvx aniterm-cli demo")
PY
"""
    out.write_text(script, encoding="utf-8")
    try:
        os.chmod(out, 0o755)
    except OSError:
        pass
    return {"output": str(out), "frames": len(frames_b64), "size_bytes": out.stat().st_size}
