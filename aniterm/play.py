"""Play a video in the terminal with the learned renderer, then report what the terminal could keep up with.

Usage: python -m aniterm.play VIDEO [--net CKPT] [--start S] [--duration D] [--audio] [--stats FILE]
The picture fills the terminal at the video's aspect ratio. Needs truecolor and a font with the sextant
glyphs (U+1FB00-1FB3B), such as Cascadia Mono 2404 or later.
"""

import argparse
import json
import os
import shutil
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
LEAVE = b"\x1b[0m\x1b[?25h\x1b[?1049l"
DEFAULT_NET = Path("runs/grpo3_r0.3_kl0.2/net_6000.pt")


def probe(path):
    """(frames per second, width / height) of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    width, height, rate = out.split(",")
    num, den = rate.split("/")
    return int(num) / int(den), int(width) / int(height)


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
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def audio(path, start, duration):
    cmd = ["ffplay", "-v", "error", "-nodisp", "-autoexit", "-ss", str(start)] + (["-t", str(duration)] if duration else [])
    return subprocess.Popen(cmd + [str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def stats(name, samples):
    q = np.percentile(samples, [25, 50, 75, 99]) if samples else [0] * 4
    return {name: {"median": round(q[1], 3), "iqr": [round(q[0], 3), round(q[2], 3)], "p99": round(q[3], 3)}}


class LatestFrameWriter(threading.Thread):
    """Writes the newest rendered frame whenever the terminal is ready, so a terminal stall skips frames
    instead of holding up rendering. The C encode and write release the GIL, so this runs in parallel."""

    def __init__(self, writer):
        super().__init__(daemon=True)
        self.writer, self.ready = writer, threading.Condition()
        self.pending, self.closed = None, False
        self.sizes, self.write_ms, self.superseded = [], [], 0

    def submit(self, cells):
        with self.ready:
            self.superseded += self.pending is not None
            self.pending = cells
            self.ready.notify()

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.join()

    def run(self):
        while True:
            with self.ready:
                while self.pending is None and not self.closed:
                    self.ready.wait()
                if self.pending is None:
                    return
                cells, self.pending = self.pending, None
            start = time.perf_counter()
            self.sizes.append(self.writer.write(cells))
            self.write_ms.append((time.perf_counter() - start) * 1e3)


def play(args, rows, cols, top, left, fps):
    width, height = cols * CELL_W, rows * CELL_H
    renderer = GraphRenderer(load_net(args.net))
    staging = renderer.staging_buffer((height, width, 3))
    # The first render pays for CUDA and cuDNN setup; do it before the clock starts, then forget it.
    renderer.render_staged()
    renderer.reset()
    lib, fd = c_encoder(), sys.stdout.fileno()
    output = LatestFrameWriter(DiffWriter(fd, rows, cols, top, left, args.tolerance))
    video = decoder(args.video, args.start, args.duration, width, height)
    sound = audio(args.video, args.start, args.duration) if args.audio else None
    frame_bytes = height * width * 3
    render_ms, late, rendered = [], 0, 0
    os.write(fd, ENTER)
    output.start()
    start = None
    try:
        for index in range(sys.maxsize):
            got = lib.aniterm_read_exact(video.stdout.fileno(), staging.data_ptr(), frame_bytes)
            if got != 1:
                break
            if start is None:
                start = time.perf_counter()  # the clock starts at the first decoded frame, not before the seek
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
        output.close()
        os.write(fd, LEAVE)
        video.kill()
        if sound:
            sound.kill()
    elapsed = time.perf_counter() - (start or time.perf_counter())
    written = len(output.sizes)
    report = {"grid": f"{cols}x{rows}", "tolerance": args.tolerance, "video_fps": round(fps, 3),
              "frames_written": written,
              "frames_rendered": rendered, "skipped_late_render": late, "skipped_terminal_busy": output.superseded,
              "shown_fps": round(written / elapsed, 2), "mb_per_s": round(sum(output.sizes) / elapsed / 1e6, 2),
              "kb_per_frame_median": round(float(np.median(output.sizes)) / 1e3, 1) if written else 0,
              **stats("render_ms", render_ms), **stats("terminal_write_ms", output.write_ms)}
    print(json.dumps(report, indent=2), file=sys.stderr)
    if args.stats:
        Path(args.stats).write_text(json.dumps(report, indent=2))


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
    fps, aspect = probe(args.video)
    size = shutil.get_terminal_size()
    rows, cols, top, left = fit_grid(size.columns, size.lines, aspect)
    if rows < MIN_ROWS:
        sys.exit(f"terminal is {size.columns}x{size.lines}; too small for a picture (zoom out or resize)")
    play(args, rows, cols, top, left, fps)


if __name__ == "__main__":
    main()
