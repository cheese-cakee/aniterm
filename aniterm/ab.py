"""Blind A/B preference test: two renderers pre-rendered to cell files, played the same way, rater picks one.

Pre-render:  python -m aniterm.ab render VIDEO METHOD OUT [--cols C --rows R]   (METHOD: net, hysteresis, or a harness method)
Session:     python -m aniterm.ab session PLAN.json --rater NAME [--tolerance T]
Audit:       python -m aniterm.ab audit LOG.jsonl
Both showings of a trial go through the same diff writer, tolerance, pacing and audio, so the only difference
the rater can see is the renderer. Which renderer is A is random per trial and hidden until the end.
"""

import argparse
import json
import os
import random
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path

try:
    import termios
    import tty
except ImportError:  # pragma: no cover (non-POSIX)
    termios = None
    tty = None

import numpy as np

from aniterm.ansi import DiffWriter
from aniterm.cells import Cells
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.play import ENTER, LEAVE, LatestFrameWriter, audio, probe
from aniterm.sources import ffmpeg_input_spec


def read_frames(path, start, duration, width, height):
    """Yield (height, width, 3) uint8 frames from path[start : start + duration] seconds."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-t", str(duration), "-i", ffmpeg_input_spec(path),
           "-vf", f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_bytes = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while chunk := proc.stdout.read(frame_bytes):
            if len(chunk) < frame_bytes:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed reading {path}")

COLS, ROWS = 288, 81  # the full-window grid at the aniterm profile's 6 pt font, 16:9
CELL_DTYPE = np.dtype([("glyph", np.uint16), ("fg", np.uint8, 3), ("bg", np.uint8, 3)])
TOLERANCE = 0  # pure renderer quality comparison without lossy encoder distortion
DEFAULT_NET = Path("runs/vast_2026-11-27/runs/v2_sota_steady/net_2000.pt")


class CellWriter:
    """Appends frames of cells to OUT (raw records) and writes OUT.json describing them on close."""

    def __init__(self, path, rows, cols, fps, meta):
        self.path, self.rows, self.cols = Path(path), rows, cols
        self.header = {"rows": rows, "cols": cols, "fps": fps, **meta}
        self.file, self.frames = open(self.path, "wb"), 0

    def write(self, cells):
        record = np.empty((self.rows, self.cols), CELL_DTYPE)
        record["glyph"], record["fg"], record["bg"] = cells.glyph, cells.fg, cells.bg
        self.file.write(record.tobytes())
        self.frames += 1

    def close(self):
        self.file.close()
        Path(f"{self.path}.json").write_text(json.dumps({**self.header, "frames": self.frames}, indent=2))


def read_header(path):
    return json.loads(Path(f"{path}.json").read_text())


def read_cells(path):
    """(header, frames) where frames[i] is a (rows, cols) record array, memory-mapped."""
    header = read_header(path)
    frames = np.memmap(path, CELL_DTYPE, "r", shape=(header["frames"], header["rows"], header["cols"]))
    return header, frames


def as_cells(record):
    """Convert a CELL_DTYPE record (or mapping) to Cells, avoiding copies when already contiguous."""
    return Cells(
        np.ascontiguousarray(record["glyph"], dtype=np.int64),
        np.ascontiguousarray(record["fg"], dtype=np.uint8),
        np.ascontiguousarray(record["bg"], dtype=np.uint8),
    )


def net_frames(frames, net_path, half=True, compile=False, device=None):
    """The learned renderer exactly as the player runs it: fp16 CUDA graph on GPU (or NetRenderer on CPU)."""
    import torch

    from aniterm.fast import GraphRenderer
    from aniterm.net import NetRenderer, load_net

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    net = load_net(net_path, device=dev)
    if str(dev).startswith("cuda"):
        renderer = GraphRenderer(net, half=half, compile=compile)
    else:
        renderer = NetRenderer(net)
    for frame in frames:
        yield renderer(frame)


def hysteresis_frames(frames):
    """The hand-tuned temporal baseline on the same glyphs: exact solver plus glyph hysteresis, run in order."""
    from aniterm.baselines import HysteresisRenderer
    from aniterm.harness import HYSTERESIS_TOL

    renderer = HysteresisRenderer(HYSTERESIS_TOL)
    for frame in frames:
        yield renderer(frame)


def _available_methods(methods):
    return ", ".join(dict.fromkeys(["net", "hysteresis", *methods]))


def rival(name):
    from aniterm.harness import METHODS

    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {_available_methods(METHODS)}")
    return METHODS[name]


def rival_frames(frames, name, workers):
    """A stateless harness method on every frame, spread over worker processes, in frame order."""
    fn = rival(name)
    with Pool(workers) as pool:
        yield from pool.imap(fn, frames, chunksize=4)


def _sequential_frames(frames, entry):
    renderer = entry() if isinstance(entry, type) else entry
    if hasattr(renderer, "render_sequence"):
        yield from renderer.render_sequence([np.array(f) for f in frames])
        return
    for frame in frames:
        yield renderer(np.array(frame))


def render_method_frames(frames, method, net_path, workers, half=True, compile=False, device=None):
    """Dispatch rendering for net, hysteresis, or any dynamic method registered in harness.METHODS."""
    if method == "net":
        return net_frames(frames, net_path, half=half, compile=compile, device=device)
    if method == "hysteresis":
        return hysteresis_frames(frames)

    from aniterm import baselines
    from aniterm.harness import METHODS

    if method in METHODS:
        entry = METHODS[method]
        if isinstance(entry, type) or method in ("ema_exact", "exact", "exact_srgb") or getattr(entry, "stateful", False):
            return _sequential_frames(frames, entry)
        return rival_frames((np.array(f) for f in frames), method, workers)

    if method == "ema_exact":
        for attr in ("EmaExactRenderer", "ema_exact_cells"):
            if hasattr(baselines, attr):
                return _sequential_frames(frames, getattr(baselines, attr))

    if method == "viterbi" and hasattr(baselines, "ViterbiExactRenderer"):
        return _sequential_frames(frames, baselines.ViterbiExactRenderer)

    raise KeyError(f"unknown method {method!r}; available: {_available_methods(METHODS)}")


def render_video(args):
    fps, _ = probe(args.video)
    frames = read_frames(args.video, args.start, args.duration or 1e9, args.cols * CELL_W, args.rows * CELL_H)
    half = not getattr(args, "fp32", False)
    compile_net = bool(getattr(args, "compile", False))
    device = getattr(args, "device", None)
    cells = render_method_frames(
        frames, args.method, args.net, args.workers, half=half, compile=compile_net, device=device,
    )
    meta = {"method": args.method, "video": str(args.video), "start": args.start}
    if args.method == "net":
        meta["net"] = str(args.net)
        if compile_net:
            meta["compile"] = True
        if not half:
            meta["half"] = False
        from aniterm.ansi import tables_for_net
        from aniterm.net import load_net

        if tables_for_net(load_net(args.net, device="cpu")) is not None:
            meta["custom_vocab"] = True
    out = CellWriter(args.out, args.rows, args.cols, fps, meta)
    for frame_cells in cells:
        out.write(frame_cells)
    out.close()


def make_trials(openings, methods, seed):
    """One trial per opening, in shuffled order, with each method shown first in half of them."""
    rng = random.Random(seed)
    firsts = [i % 2 for i in range(len(openings))]
    rng.shuffle(firsts)
    order = list(range(len(openings)))
    rng.shuffle(order)
    return [{"opening": openings[i]["name"], "a": methods[firsts[k]], "b": methods[1 - firsts[k]]}
            for k, i in enumerate(order)]


def _centered_offsets(term_rows, term_cols, rows, cols):
    top = max(0, min((term_rows - rows) // 2, 999 - rows))
    left = max(0, min((term_cols - cols) // 2, 999 - cols))
    return top, left


def show(path, video, fd, term_cols, term_rows, start=0.0, seconds=None, tolerance=TOLERANCE):
    """Play seconds (default: the rest) of a cell file from start seconds into the video, paced to its fps, with
    the same span of the opening's audio, until it ends or any key is pressed; returns playback stats."""
    header, frames = read_cells(path)
    rows, cols, fps = header["rows"], header["cols"], header["fps"]
    offset = round((start - header.get("start", 0.0)) * fps)
    if not 0 <= offset < len(frames):
        raise ValueError(f"{path} does not cover {start} s")
    count = len(frames) - offset if seconds is None else min(round(seconds * fps), len(frames) - offset)
    top, left = _centered_offsets(term_rows, term_cols, rows, cols)
    custom_tables = None
    net_path = header.get("net")
    if net_path and Path(net_path).exists() and header.get("custom_vocab"):
        from aniterm.ansi import tables_for_net
        from aniterm.net import load_net

        custom_tables = tables_for_net(load_net(net_path, device="cpu"))
    diff_writer = DiffWriter(fd, rows, cols, top, left, tolerance, custom_tables=custom_tables)
    output = LatestFrameWriter(diff_writer)
    late, sound, stopped_at = 0, None, None
    keyboard = termios.tcgetattr(sys.stdin)

    def handle_winch(*_):
        size = shutil.get_terminal_size((term_cols, term_rows))
        diff_writer.top, diff_writer.left = _centered_offsets(size.lines, size.columns, rows, cols)
        output.repaint.set()

    is_main = threading.current_thread() is threading.main_thread()
    previous_winch = signal.signal(signal.SIGWINCH, handle_winch) if is_main else None
    entered = False
    try:
        os.write(fd, ENTER)
        entered = True
        output.start()
        tty.setcbreak(sys.stdin)  # single keys, unechoed, so a key press skips without waiting for Enter
        clock = time.perf_counter()
        sound = audio(video, start, seconds)
        for index in range(count):
            if select.select([sys.stdin], [], [], 0)[0]:
                stopped_at = index
                break
            due = clock + index / fps
            now = time.perf_counter()
            if now > due + 1 / fps:
                late += 1
                continue
            if now < due:
                time.sleep(due - now)
            output.submit(as_cells(frames[offset + index]))
    finally:
        output.close()
        if sound and sound.poll() is None:
            sound.kill()
        if entered:
            os.write(fd, LEAVE)
        if is_main and previous_winch is not None:
            signal.signal(signal.SIGWINCH, previous_winch)
        # Restore the keyboard and drop the skip key, so it can't answer the next prompt.
        termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, keyboard)
    elapsed = time.perf_counter() - clock
    return {
        "start": start,
        "frames": count,
        "written": len(output.sizes),
        "skipped_late": late,
        "skipped_terminal_busy": output.superseded,
        "shown_fps": round(len(output.sizes) / elapsed, 2),
        "stopped_at_frame": stopped_at,
        "tolerance": tolerance,
    }


def _trial_issues(entry):
    """Return list of integrity issue tags for one logged A/B trial entry."""
    playback = entry.get("playback")
    if not isinstance(playback, dict) or "a" not in playback or "b" not in playback:
        return ["missing_playback"]
    a, b = playback["a"], playback["b"]
    reasons = []
    if a.get("skipped_terminal_busy", 0) > 0 or b.get("skipped_terminal_busy", 0) > 0:
        reasons.append("busy_drops")
    if a.get("skipped_late", 0) > 0 or b.get("skipped_late", 0) > 0:
        reasons.append("late_skips")
    stop_a, stop_b = a.get("stopped_at_frame"), b.get("stopped_at_frame")
    if stop_a is not None or stop_b is not None:
        reasons.append("early_stop")
    if (a.get("frames") != b.get("frames") or a.get("written") != b.get("written")
            or (stop_a is None) != (stop_b is None)
            or (stop_a is not None and stop_b is not None and stop_a != stop_b)):
        reasons.append("asymmetric_skip")
    return reasons


def audit_log(log_path):
    """Audit a JSONL A/B session log, flagging asymmetric skips, busy drops > 0, or non-clean trials."""
    lines = [line for line in Path(log_path).read_text().splitlines() if line.strip()]
    issues = []
    clean = 0
    for idx, line in enumerate(lines, 1):
        entry = json.loads(line)
        reasons = _trial_issues(entry)
        if reasons:
            issues.append({
                "index": idx,
                "opening": entry.get("opening"),
                "a": entry.get("a"),
                "b": entry.get("b"),
                "preferred": entry.get("preferred"),
                "reasons": reasons,
            })
        else:
            clean += 1
    return {
        "total": len(lines),
        "clean": clean,
        "flagged": len(issues),
        "all_clean": len(lines) > 0 and len(issues) == 0,
        "issues": issues,
    }


def _verify_pair_headers(path_a, path_b):
    ha, hb = read_header(path_a), read_header(path_b)
    if (ha["rows"], ha["cols"]) != (hb["rows"], hb["cols"]):
        raise ValueError(f"grid mismatch between {path_a} ({ha['rows']}x{ha['cols']}) and {path_b} ({hb['rows']}x{hb['cols']})")
    if abs(ha["fps"] - hb["fps"]) > 1e-3:
        raise ValueError(f"fps mismatch between {path_a} ({ha['fps']}) and {path_b} ({hb['fps']})")
    return ha, hb


def prompt(text):
    """input() with the prompt on stdout: Python sends input()'s own prompt to stderr, which may be redirected."""
    print(text, end="", flush=True)
    return input()


def ask(text, answers):
    while (answer := prompt(text).strip().lower()) not in answers:
        print(f"type one of: {', '.join(answers)}")
    return answer


def session(args):
    """Run every trial not yet answered in this rater's log; the log is appended after each answer."""
    plan = json.loads(Path(args.plan).read_text())
    openings = {o["name"]: o for o in plan["openings"]}
    log_path = Path(plan["log_dir"]) / f"{args.rater}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["opening"] for line in log_path.read_text().splitlines() if line.strip()} if log_path.exists() else set()
    trials = make_trials(plan["openings"], plan["methods"], plan["seed"])
    fd = sys.stdout.fileno()
    for number, trial in enumerate(trials, 1):
        if trial["opening"] in done or trial["opening"] in plan.get("exclude", []):
            continue
        opening = openings[trial["opening"]]
        paths = [Path(plan["cells_dir"]) / f"{opening['name']}.{trial[side]}.cells" for side in ("a", "b")]
        if not opening["video"]:
            print(f"\n[{number}/{len(trials)}] no video for {opening['name']}; skipped")
            continue
        if not all(Path(f"{p}.json").exists() for p in paths):
            print(f"\n[{number}/{len(trials)}] still rendering; waiting...", flush=True)
            while not all(Path(f"{p}.json").exists() for p in paths):
                time.sleep(5)
        header_a, header_b = _verify_pair_headers(paths[0], paths[1])
        while True:
            stats = {}
            size = shutil.get_terminal_size()
            for side, cells in zip(("a", "b"), paths):
                prompt(f"\n[{number}/{len(trials)}] clip {side.upper()}: press Enter to play (any key skips ahead)")
                stats[side] = show(
                    cells, opening["video"], fd, size.columns, size.lines,
                    opening.get("start", 0.0), plan.get("seconds"), tolerance=args.tolerance,
                )
            issues = _trial_issues({"playback": stats})
            if issues:
                print(f"Warning: playback equality issue detected ({', '.join(issues)}); consider replaying ('r').")
            choice = ask("Which looked better? a / b / s (same) / r (replay both) / q (quit): ",
                         ("a", "b", "s", "r", "q"))
            if choice != "r":
                break
        if choice == "q":
            return
        entry = {
            "opening": trial["opening"],
            "a": trial["a"],
            "b": trial["b"],
            "choice": choice,
            "preferred": {"a": trial["a"], "b": trial["b"], "s": "same"}[choice],
            "tolerance": args.tolerance,
            "methods": {"a": header_a.get("method", trial["a"]), "b": header_b.get("method", trial["b"])},
            "playback": stats,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with log_path.open("a") as log:
            log.write(json.dumps(entry) + "\n")
    print(f"\nAll trials done; answers in {log_path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render")
    render.add_argument("video", type=Path)
    render.add_argument("method")
    render.add_argument("out", type=Path)
    render.add_argument("--cols", type=int, default=COLS)
    render.add_argument("--rows", type=int, default=ROWS)
    render.add_argument("--net", type=Path, default=DEFAULT_NET)
    render.add_argument("--compile", action="store_true", help="enable torch.compile in GraphRenderer")
    render.add_argument("--fp32", action="store_true", help="run GraphRenderer in fp32 instead of fp16")
    render.add_argument("--device", choices=("cuda", "cpu"), help="force cuda or cpu for net rendering")
    render.add_argument("--workers", type=int, default=14)
    render.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    render.add_argument("--duration", type=float, help="seconds to render (default: to the end)")
    run = commands.add_parser("session")
    run.add_argument("plan", type=Path)
    run.add_argument("--rater", required=True)
    run.add_argument("--tolerance", type=int, default=TOLERANCE,
                     help="DiffWriter tolerance (default: 0 for pure renderer comparison)")
    audit = commands.add_parser("audit")
    audit.add_argument("log", type=Path)
    args = parser.parse_args()
    if args.command == "render":
        render_video(args)
    elif args.command == "session":
        session(args)
    else:
        print(json.dumps(audit_log(args.log), indent=2))


if __name__ == "__main__":
    main()
