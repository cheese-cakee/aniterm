"""Per-frame latency of the playback path on held-out Sol Levante frames.

Usage: python -m aniterm.bench CHECKPOINT --out runs/NAME [--frames N] [--warmup N]
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from aniterm.ansi import to_ansi
from aniterm.baselines import chafa_cells, exact_cells
from aniterm.net import NetRenderer, load_net
from aniterm.train import load_frames, split


def environment():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,power.limit,clocks.max.sm", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    return {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version()}


def time_ms(fn, frames, warmup):
    """Per-frame wall time in ms of fn over frames, after warmup frames that are run but not recorded."""
    samples = []
    for i, frame in enumerate(frames):
        start = time.perf_counter()
        fn(frame)
        torch.cuda.synchronize()
        if i >= warmup:
            samples.append((time.perf_counter() - start) * 1000)
    return samples


def stats(samples):
    q = np.percentile(samples, [0, 25, 50, 75, 100])
    return {"n": len(samples), "median": round(q[2], 3), "iqr": [round(q[1], 3), round(q[3], 3)],
            "min": round(q[0], 3), "max": round(q[4], 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    _, held_out = split(load_frames())
    frames = np.ascontiguousarray(held_out[: args.frames + args.warmup])
    net = load_net(args.checkpoint)
    renderer = NetRenderer(net)
    cells = renderer(frames[0])

    results = {
        "environment": environment(),
        "frames": f"{args.frames} timed after {args.warmup} warmup; 960x540 input, 160x45 cells",
        "net_frame": stats(time_ms(renderer, frames, args.warmup)),
        "exact_frame": stats(time_ms(exact_cells, frames, args.warmup)),
        "ansi_encode": stats(time_ms(lambda _: to_ansi(cells), frames, args.warmup)),
        "chafa_frame": stats(time_ms(chafa_cells, frames[: 60 + args.warmup], args.warmup)),
    }

    renderer = NetRenderer(net)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for frame in frames[:30]:
            renderer(frame)
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bench.json").write_text(json.dumps(results, indent=2))
    (args.out / "profile.txt").write_text(table)
    print(json.dumps(results, indent=2))
    print(table)


if __name__ == "__main__":
    main()
