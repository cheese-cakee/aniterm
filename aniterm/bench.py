"""Interleaved per-frame latency benchmark of the playback path on held-out Sol Levante frames.

Usage: python -m aniterm.bench CHECKPOINT --out runs/NAME [--frames N] [--warmup N] [--rounds R] [--grid COLSxROWS]
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from aniterm._constants import DEFAULT_PRESET

GPU_FIELDS = (
    "name",
    "driver_version",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.max.sm",
    "clocks.current.memory",
    "clocks.max.memory",
)


def parse_grid(spec):
    """Parse 'COLSxROWS' string into validated (cols, rows)."""
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"expected COLSxROWS grid, got {spec!r}")
    cols, rows = int(parts[0]), int(parts[1])
    if cols <= 0 or rows <= 0:
        raise ValueError(f"grid dimensions must be positive, got {cols}x{rows}")
    return cols, rows


def environment():
    """Capture live GPU clocks, temperature, power, driver, and runtime versions."""
    import torch

    gpu_info = {}
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            values = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
            gpu_info = dict(zip(GPU_FIELDS, values))
    except FileNotFoundError:
        pass
    return {
        "gpu": gpu_info.get("name", ""),
        "driver": gpu_info.get("driver_version", ""),
        "gpu_telemetry": gpu_info,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
    }


def load_frames(*args, **kwargs):
    """Lazy proxy to `aniterm.train.load_frames` (keeps `aniterm bench` usable without [eval] deps)."""
    from aniterm.train import load_frames as _lf

    return _lf(*args, **kwargs)


def split(*args, **kwargs):
    """Lazy proxy to `aniterm.train.split`."""
    from aniterm.train import split as _sp

    return _sp(*args, **kwargs)


def load_bench_frames(cols, rows, count):
    """Load held-out Sol Levante frames (or procedural anime frames if local dataset/cv2 is absent)."""
    from aniterm.glyphs import CELL_H, CELL_W

    width, height = cols * CELL_W, rows * CELL_H
    try:
        _, held_out = split(load_frames())
    except (FileNotFoundError, ImportError):
        from aniterm.demo import generate_demo_frame

        print(
            "[aniterm] local Sol Levante dataset not found; benchmarking on procedural anime frames.",
            file=sys.stderr,
        )
        return np.stack([generate_demo_frame(i, height, width) for i in range(count)])
    selected = held_out[:count]
    if selected.shape[1:3] == (height, width):
        return np.ascontiguousarray(selected)
    try:
        import cv2
    except ImportError:
        from aniterm.demo import generate_demo_frame

        return np.stack([generate_demo_frame(i, height, width) for i in range(count)])

    resized = np.empty((len(selected), height, width, 3), dtype=np.uint8)
    for i, frame in enumerate(selected):
        resized[i] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def _sync_device():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def time_ms(fn, items, warmup=0, sync=True):
    """Per-item wall time in ms of fn over items, syncing GPU only when sync=True and GPU is active."""
    samples = []
    for i, item in enumerate(items):
        if sync:
            _sync_device()
        start = time.perf_counter()
        fn(item)
        if sync:
            _sync_device()
        if i >= warmup:
            samples.append((time.perf_counter() - start) * 1000)
    return samples


def interleaved_bench(runners, rounds):
    """Run interleaved A/B/B/A timing rounds across named (fn, items_for_round, sync) benchmarks."""
    names = list(runners)
    samples = {name: [] for name in names}
    for round_idx in range(rounds):
        order = names if round_idx % 2 == 0 else list(reversed(names))
        for name in order:
            fn, round_items, sync = runners[name]
            samples[name].extend(time_ms(fn, round_items[round_idx], warmup=0, sync=sync))
    return samples


def stats(samples):
    q = np.percentile(samples, [0, 25, 50, 75, 99, 100])
    return {
        "n": len(samples),
        "median": round(float(q[2]), 3),
        "iqr": [round(float(q[1]), 3), round(float(q[3]), 3)],
        "p99": round(float(q[4]), 3),
        "min": round(float(q[0]), 3),
        "max": round(float(q[5]), 3),
    }


def _chunks(seq, rounds):
    return [seq[i * len(seq) // rounds:(i + 1) * len(seq) // rounds] for i in range(rounds)]


def checkpoint_info(net, checkpoint_path=None):
    """Describe loaded GlyphNet version, dimensions, and glyph vocabulary size."""
    from aniterm.glyphs import MASKS

    info = {
        "net_version": int(getattr(net, "version", 1)),
        "net_width": int(getattr(net, "width", 0)),
        "net_depth": int(getattr(net, "depth", 0)),
        "n_glyphs": int(getattr(net, "n_glyphs", len(MASKS))),
    }
    if checkpoint_path is not None:
        info["checkpoint"] = str(checkpoint_path)
    return info


def parity_check(graph_cells, ref_cells, pair, is_v2, tolerance=0, perceptual=False, use_rep=True,
                 masks=None, custom_tables=None):
    """Verify pixel parity (graph fp16 vs NetRenderer fp32) and exact C-vs-Python ANSI diff parity."""
    from aniterm.ansi import to_ansi_diff, to_ansi_diff_bytes
    from aniterm.cells import render

    g_img = render(graph_cells, alpha=is_v2, masks=masks).astype(np.float32)
    r_img = render(ref_cells, alpha=is_v2, masks=masks).astype(np.float32)
    diff = np.abs(g_img - r_img)
    c_bytes, c_shown = to_ansi_diff_bytes(
        pair[0], pair[1], tolerance=tolerance, perceptual=perceptual, use_rep=use_rep, custom_tables=custom_tables,
    )
    py_text, py_shown = to_ansi_diff(
        pair[0], pair[1], tolerance=tolerance, perceptual=perceptual, use_rep=use_rep, custom_tables=custom_tables,
    )
    ansi_exact = (
        c_bytes == py_text.encode("utf-8")
        and np.array_equal(c_shown.glyph, py_shown.glyph)
        and np.array_equal(c_shown.fg, py_shown.fg)
        and np.array_equal(c_shown.bg, py_shown.bg)
    )
    return {
        "alpha_masks": bool(is_v2),
        "graph_fp16_vs_net_fp32_mae": round(float(diff.mean()), 4),
        "graph_fp16_vs_net_fp32_max": int(diff.max()),
        "c_vs_py_diff_exact": bool(ansi_exact),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aniterm bench", description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=None, help="Optional checkpoint path or preset")
    parser.add_argument("--net", default=None, help=f"Checkpoint path or preset (default: {DEFAULT_PRESET})")
    parser.add_argument("--out", type=Path, default=None, help="Optional directory to save bench.json & profile.txt")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--grid", default="160x45", help="target cell grid COLSxROWS (e.g. 160x45, 288x81, 580x163)")
    parser.add_argument("--tolerance", type=int, default=0, help="DiffWriter tolerance for ANSI diff benchmarks")
    parser.add_argument("--perceptual", action="store_true", help="use perceptual redmean tolerance in ANSI diff")
    parser.add_argument("--no-rep", action="store_true", help="disable ECMA-48 REP run-length compression in ANSI diff")
    parser.add_argument("--compile", action="store_true", help="also benchmark torch.compile GraphRenderer")
    parser.add_argument("--oracle-frames", type=int, default=30, help="max timed frames for Python to_ansi_diff oracle")
    args = parser.parse_args(argv)

    import torch
    from aniterm.ansi import DiffWriter, c_encoder_available, tables_for_net, to_ansi_diff, to_ansi_diff_bytes
    from aniterm.baselines import exact_cells
    from aniterm.fast import GraphRenderer, cuda_kernels_compatible
    from aniterm.glyphs import CELL_H, CELL_W
    from aniterm.net import NetRenderer, load_net
    from aniterm.play import cuda_kernels_built
    from aniterm.weights import resolve_net_path

    ckpt_spec = args.net or args.checkpoint or DEFAULT_PRESET
    ckpt_path = resolve_net_path(ckpt_spec)
    cols, rows = parse_grid(args.grid)
    frames = load_bench_frames(cols, rows, args.frames + args.warmup)
    warmup_frames, timed_frames = frames[:args.warmup], frames[args.warmup:]
    use_rep = not args.no_rep

    has_cuda = torch.cuda.is_available()
    has_mps = (not has_cuda) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    sync_gpu = has_cuda or has_mps
    net = load_net(ckpt_path, device=device)
    is_v2 = int(getattr(net, "version", 1)) >= 2
    has_graph = (
        has_cuda
        and cuda_kernels_built()
        and cuda_kernels_compatible(n_glyphs=int(getattr(net, "n_glyphs", 739)), version=int(getattr(net, "version", 1)))[0]
    )
    custom_tables = tables_for_net(net)
    masks_np = (
        net.masks.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
        if hasattr(net, "masks") else None
    )
    graph_renderer = GraphRenderer(net, half=True) if has_graph else None
    compiled_renderer = GraphRenderer(net, half=True, compile=True) if (has_graph and args.compile) else None
    net_renderer = NetRenderer(net)
    exact_fn = lambda f: exact_cells(f, oklab=is_v2, alpha=is_v2, device=device)

    # Pre-render consecutive real cell frames so ANSI diff benchmarks measure genuine frame-to-frame diffs.
    pre_renderer = GraphRenderer(net, half=True) if has_graph else NetRenderer(net)
    cell_frames = [pre_renderer(f) for f in frames]
    cell_pairs = [(cell_frames[i], cell_frames[i - 1]) for i in range(1, len(cell_frames))]
    warmup_pairs = cell_pairs[:max(0, args.warmup - 1)]
    timed_pairs = cell_pairs[max(0, args.warmup - 1):]
    rounds = max(1, min(args.rounds, len(timed_frames), len(timed_pairs)))

    diff_writer = (
        DiffWriter(
            -1, rows, cols, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
            custom_tables=custom_tables,
        )
        if c_encoder_available() else None
    )

    # Warm up all candidates before interleaved timing (and capture last warmup output for parity verification).
    last_graph_cells = last_net_cells = None
    for f in warmup_frames:
        if graph_renderer is not None:
            last_graph_cells = graph_renderer(f)
        if compiled_renderer is not None:
            compiled_renderer(f)
        last_net_cells = net_renderer(f)
        exact_fn(f)
    if last_net_cells is None:
        if graph_renderer is not None:
            last_graph_cells = graph_renderer(timed_frames[0])
        last_net_cells = net_renderer(timed_frames[0])
        if compiled_renderer is not None:
            compiled_renderer(timed_frames[0])
    for cur, prev in warmup_pairs:
        if diff_writer is not None:
            diff_writer.encode(cur)
            to_ansi_diff_bytes(
                cur, prev, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            )
        to_ansi_diff(
            cur, prev, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
            custom_tables=custom_tables,
        )

    parity = (
        parity_check(
            last_graph_cells, last_net_cells, timed_pairs[0], is_v2=is_v2,
            tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
            masks=masks_np, custom_tables=custom_tables,
        )
        if last_graph_cells is not None
        else {"skipped": "CUDA kernels not built or CUDA unavailable"}
    )

    frame_chunks = _chunks(timed_frames, rounds)
    pair_chunks = _chunks(timed_pairs, rounds)
    oracle_per_round = max(1, args.oracle_frames // rounds)
    oracle_chunks = [chunk[:oracle_per_round] for chunk in pair_chunks]

    runners = {}
    if graph_renderer is not None:
        runners["graph_fp16"] = (graph_renderer, frame_chunks, True)
    if compiled_renderer is not None:
        runners["graph_fp16_compile"] = (compiled_renderer, frame_chunks, True)
    runners.update({
        "net_fp32": (net_renderer, frame_chunks, sync_gpu),
        "exact_frame": (exact_fn, frame_chunks, sync_gpu),
    })
    if diff_writer is not None:
        runners["c_diff_writer"] = (lambda pair: diff_writer.encode(pair[0]), pair_chunks, False)
        runners["c_diff_bytes"] = (
            lambda pair: to_ansi_diff_bytes(
                pair[0], pair[1], tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            ),
            pair_chunks,
            False,
        )
    runners["py_diff_oracle"] = (
        lambda pair: to_ansi_diff(
            pair[0], pair[1], tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
            custom_tables=custom_tables,
        ),
        oracle_chunks,
        False,
    )

    env_before = environment()
    samples = interleaved_bench(runners, rounds)
    env_after = environment()

    results = {
        "environment": env_before,
        "environment_after": env_after,
        **checkpoint_info(net, ckpt_path),
        "grid": f"{cols}x{rows}",
        "pixels": f"{cols * CELL_W}x{rows * CELL_H}",
        "frames": f"{len(timed_frames)} timed across {rounds} interleaved rounds after {args.warmup} warmup",
        "tolerance": args.tolerance,
        "perceptual": bool(args.perceptual),
        "use_rep": use_rep,
        "compile": bool(args.compile),
        "parity": parity,
        **{name: stats(vals) for name, vals in samples.items()},
    }

    table = ""
    if has_graph:
        prof_renderer = FastRenderer(net, half=True, compile=args.compile)
        for f in warmup_frames[:5]:
            prof_renderer(f)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for frame in timed_frames[:min(30, len(timed_frames))]:
                prof_renderer(frame)
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "bench.json").write_text(json.dumps(results, indent=2))
        if table:
            (args.out / "profile.txt").write_text(table)
    print(json.dumps(results, indent=2))
    if table:
        print(table)


if __name__ == "__main__":
    main()
