"""Evaluate renderers on clips from a manifest: metrics JSON plus a side-by-side video per clip.

Usage: python -m aniterm.harness clips.json --out runs/NAME [--only CLIP ...]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from aniterm.baselines import HysteresisRenderer, chafa_cells, exact_cells, halfblock_cells
from aniterm.cells import render
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.metrics import Lpips, edge_counts, edge_f1, ignore_mask, temporal_sums
from aniterm.fast import FastRenderer
from aniterm.net import NetRenderer, load_net
from aniterm.video import VideoWriter, read_frames

ROWS, COLS = 45, 160
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
METHODS = {"halfblock": halfblock_cells, "chafa": chafa_cells, "exact": exact_cells}
HYSTERESIS_TOL = 1.0  # RMS (0-255); matches chafa sharpness on held-out Sol Levante with fewer pops


class MethodScore:
    """Running metric totals for one renderer."""

    def __init__(self):
        self.edges = np.zeros(4)
        self.temporal = np.zeros(4)
        self.lpips = []

    def summary(self):
        src_change, out_change, pops, cells = self.temporal
        return {
            "edge_f1": round(float(edge_f1(self.edges)), 4),
            "amplification": round(float(out_change / max(src_change, 1e-9)), 3),
            "pop_pct": round(float(100 * pops / max(cells, 1)), 3),
            "lpips": round(float(np.mean(self.lpips)), 4),
        }


def label(image, text):
    out = image.copy()
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return out


def side_by_side(source, rendered):
    """Two-row grid of the source followed by each method, padded with black."""
    tiles = [label(source, "source")] + [label(out, m) for m, out in rendered.items()]
    per_row = (len(tiles) + 1) // 2
    tiles += [np.zeros_like(source)] * (2 * per_row - len(tiles))
    return np.vstack([np.hstack(tiles[:per_row]), np.hstack(tiles[per_row:])])


def evaluate(name, clip, out_dir, lpips, methods):
    """Score every method on one manifest clip; overlays in clip['ignore'] are left out of all metrics."""
    ignore = ignore_mask(clip.get("ignore", []), HEIGHT, WIDTH)
    scores = {m: MethodScore() for m in methods}
    per_row = (len(methods) + 2) // 2
    writer = VideoWriter(out_dir / f"{name}.mp4", per_row * WIDTH, 2 * HEIGHT, clip["fps"])
    prev_src, prev_out, n_frames = None, {}, 0
    path = Path(clip["path"]).expanduser()
    for source in read_frames(path, clip["start"], clip["duration"], WIDTH, HEIGHT):
        rendered = {m: render(fn(source)) for m, fn in methods.items()}
        for m, out in rendered.items():
            scores[m].edges += edge_counts(source, out, ignore)
            scores[m].lpips.append(lpips(source, np.where(ignore[..., None], source, out)))
            if prev_src is not None:
                scores[m].temporal += temporal_sums(prev_src, source, prev_out[m], out, ignore)
        writer.write(side_by_side(source, rendered))
        prev_src, prev_out, n_frames = source, rendered, n_frames + 1
    writer.close()
    return {"frames": n_frames, **{m: s.summary() for m, s in scores.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="clip names to run (default: all)")
    parser.add_argument("--net", type=Path, help="GlyphNet checkpoint to score alongside the baselines")
    parser.add_argument("--with-fast", action="store_true",
                        help="also score the fused-kernel renderer, to check it matches the reference net")
    args = parser.parse_args()

    net = load_net(args.net) if args.net else None
    clips = json.loads(args.manifest.read_text())
    names = args.only or list(clips)
    args.out.mkdir(parents=True, exist_ok=True)
    lpips = Lpips()
    results = {"grid": f"{COLS}x{ROWS}", "clips": {}}
    for name in names:
        # Stateful renderers carry frame-to-frame history, so each clip gets fresh ones.
        methods = {**METHODS, "hysteresis": HysteresisRenderer(HYSTERESIS_TOL)}
        if net:
            methods["net"] = NetRenderer(net)
            if args.with_fast:
                methods["net_fast"] = FastRenderer(load_net(args.net))
        results["clips"][name] = evaluate(name, clips[name], args.out, lpips, methods)
        print(name, json.dumps(results["clips"][name]))
    (args.out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
