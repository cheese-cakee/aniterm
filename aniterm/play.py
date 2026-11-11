"""Play a video in the terminal with the learned renderer, then report what the terminal could keep up with.

Usage: python -m aniterm.play VIDEO [--net CKPT] [--start S] [--duration D] [--audio] [--stats FILE]
The picture fills the terminal at the video's aspect ratio. Needs truecolor and a font with the sextant
glyphs (U+1FB00-1FB3B), such as Cascadia Mono 2404 or later.
"""

import argparse
import ctypes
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

from aniterm.ansi import DiffWriter, c_encoder
from aniterm.fast import GraphRenderer
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.net import load_net

MIN_ROWS = 12
ENTER = b"\x1b[?1049h\x1b[?25l\x1b[2J"  # alternate screen, hide cursor, clear
CLEAR = b"\x1b[0m\x1b[2J"
LEAVE = b"\x1b[0m\x1b[?25h\x1b[?1049l"
DEFAULT_NET = Path("runs/keep2_r0.1_kl0.5/net_6000.pt")  # 358 glyphs, keep bonus, pop reward 0.1


def probe(path):
    """(frames per second, width / height) of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate,r_frame_rate,width,height", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    # avg_frame_rate paces variable-rate files correctly; r_frame_rate is the fallback when it is 0/0.
    for rate in (stream.get("avg_frame_rate"), stream.get("r_frame_rate")):
        num, _, den = (rate or "0/0").partition("/")
        if int(num) > 0 and int(den or 1) > 0:
            return int(num) / int(den or 1), stream["width"] / stream["height"]
    raise ValueError(f"{path}: no usable frame rate")


def fit_grid(term_cols, term_rows, aspect):
    """(rows, cols, top, left): the largest picture of 12x6-pixel cells with the given aspect, centred."""
    # A picture of R rows and C cols is 6C x 12R pixels, so its aspect is C / (2R).
    rows = min(term_rows, int(term_cols / (2 * aspect)))
    cols = min(term_cols, round(2 * aspect * rows))
    return rows, cols, (term_rows - rows) // 2, (term_cols - cols) // 2


def decoder(path, start, duration, width, height):
    """ffmpeg writing rgb24 frames of the picture's pixel size to a pipe, scaled as the training data was."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)] + (["-t", str(duration)] if duration else [])
    cmd += ["-i", str(path), "-vf", f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    # stderr is captured so a failure can be shown after the terminal is restored ("-v error" keeps it small).
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def audio(path, start, duration):
    cmd = ["ffplay", "-v", "error", "-nodisp", "-autoexit", "-ss", str(start)] + (["-t", str(duration)] if duration else [])
    return subprocess.Popen(cmd + [str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def stats(name, samples):
    q = np.percentile(samples, [25, 50, 75, 99]) if samples else [0] * 4
    return {name: {"median": round(q[1], 3), "iqr": [round(q[0], 3), round(q[2], 3)], "p99": round(q[3], 3)}}


class LatestFrameWriter(threading.Thread):
    """Writes the newest rendered frame whenever the terminal is ready, so a terminal stall skips frames
    instead of holding up rendering. The C encode and write release the GIL, so this runs in parallel.
    A write error stops the thread and is kept in `error` for the main thread to raise."""

    def __init__(self, writer):
        super().__init__(daemon=True)
        self.writer, self.ready = writer, threading.Condition()
        self.pending, self.closed, self.error = None, False, None
        self.repaint = threading.Event()
        self.sizes, self.write_ms, self.superseded = [], [], 0

    def submit(self, cells):
        with self.ready:
            self.superseded += self.pending is not None
            self.pending = cells
            self.ready.notify()

    def close(self, timeout=2.0):
        """Stop after the pending frame; give up after timeout so a terminal that stopped reading cannot hang
        shutdown (the thread is a daemon and is abandoned)."""
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.join(timeout)

    def run(self):
        while True:
            with self.ready:
                while self.pending is None and not self.closed:
                    self.ready.wait()
                if self.pending is None:
                    return
                cells, self.pending = self.pending, None
            try:
                if self.repaint.is_set():
                    # After a resize the screen no longer matches the diff's idea of it: clear and resend all.
                    self.repaint.clear()
                    os.write(self.writer.fd, CLEAR)
                    self.writer.repaint()
                start = time.perf_counter()
                self.sizes.append(self.writer.write(cells))
                self.write_ms.append((time.perf_counter() - start) * 1e3)
            except Exception as error:
                with self.ready:
                    self.error, self.closed, self.pending = error, True, None
                return


def play(args, rows, cols, top, left, fps):
    width, height = cols * CELL_W, rows * CELL_H
    renderer = GraphRenderer(load_net(args.net), half=True)
    staging = renderer.staging_buffer((height, width, 3))
    # The first render pays for CUDA and cuDNN setup; do it before the clock starts, then forget it.
    renderer.render_staged()
    renderer.reset()
    lib, fd = c_encoder(), sys.stdout.fileno()
    output = LatestFrameWriter(DiffWriter(fd, rows, cols, top, left, args.tolerance))
    video = decoder(args.video, args.start, args.duration, width, height)
    sound, decode_error = None, None
    frame_bytes = height * width * 3
    render_ms, late, rendered = [], 0, 0
    start = None
    previous_winch = signal.signal(signal.SIGWINCH, lambda *_: output.repaint.set())
    try:
        os.write(fd, ENTER)
        output.start()
        for index in range(sys.maxsize):
            got = lib.aniterm_read_exact(video.stdout.fileno(), staging.data_ptr(), frame_bytes)
            if got == 0:
                break
            if got < 0:
                decode_error = f"reading frames failed: {os.strerror(ctypes.get_errno())}"
                break
            if output.error:
                break
            if start is None:
                start = time.perf_counter()  # the clock starts at the first decoded frame, not before the seek
                # Audio starts with the video clock, so the seek and decoder start-up don't put it ahead.
                sound = audio(args.video, args.start, args.duration) if args.audio else None
            due = start + index / fps
            now = time.perf_counter()
            # More than a frame behind the clock: skip this one to catch up rather than drift.
            if now > due + 1 / fps:
                late += 1
                continue
            if now < due:
                time.sleep(due - now)
            t0 = time.perf_counter()
            output.submit(renderer.render_staged())
            render_ms.append((time.perf_counter() - t0) * 1e3)
            rendered += 1
    except KeyboardInterrupt:
        pass
    finally:
        # Restoring the terminal must happen whatever else fails or is interrupted here.
        try:
            for proc in (video, sound):
                if proc and proc.poll() is None:
                    proc.kill()
            output.close()
        finally:
            os.write(fd, LEAVE)
            signal.signal(signal.SIGWINCH, previous_winch)
    if video.wait() not in (0, -signal.SIGKILL) and decode_error is None:
        message = video.stderr.read().decode(errors="replace").strip()
        decode_error = f"ffmpeg exited with {video.returncode}: {message}"
    if sound:
        sound.wait()
    elapsed = time.perf_counter() - start if start else 0.0
    written = len(output.sizes)
    report = {"grid": f"{cols}x{rows}", "tolerance": args.tolerance, "video_fps": round(fps, 3),
              "frames_written": written,
              "frames_rendered": rendered, "skipped_late_render": late, "skipped_terminal_busy": output.superseded,
              "shown_fps": round(written / elapsed, 2) if elapsed else 0.0,
              "mb_per_s": round(sum(output.sizes) / elapsed / 1e6, 2) if elapsed else 0.0,
              "kb_per_frame_median": round(float(np.median(output.sizes)) / 1e3, 1) if written else 0,
              **stats("render_ms", render_ms), **stats("terminal_write_ms", output.write_ms)}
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
    parser.add_argument("--net", type=Path, default=DEFAULT_NET)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--audio", action="store_true", help="play the soundtrack through ffplay")
    parser.add_argument("--stats", type=Path, help="also save the end-of-run report as JSON")
    parser.add_argument("--tolerance", type=int, default=2,
                        help="reuse colours within this many levels (0-255) of what is shown; fewer bytes per frame")
    args = parser.parse_args()
    try:
        fps, aspect = probe(args.video)
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot read {args.video}: {error.stderr.strip() or error}")
    size = shutil.get_terminal_size()
    rows, cols, top, left = fit_grid(size.columns, size.lines, aspect)
    if rows < MIN_ROWS:
        sys.exit(f"terminal is {size.columns}x{size.lines}; too small for a picture (zoom out or resize)")
    play(args, rows, cols, top, left, fps)


if __name__ == "__main__":
    main()
