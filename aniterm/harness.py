"""Evaluate renderers on a clip: metrics JSON plus a side-by-side comparison video.

Usage: python -m aniterm.harness CLIP --start S --duration D --out runs/NAME
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from aniterm.baselines import chafa_cells, exact_cells, halfblock_cells
from aniterm.cells import render
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.metrics import Lpips, edge_counts, edge_f1, flicker_sums
from aniterm.video import VideoWriter, read_frames

ROWS, COLS = 45, 160
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
METHODS = {"halfblock": halfblock_cells, "chafa": chafa_cells, "exact": exact_cells}


class MethodScore:
    """Running metric totals for one renderer."""

    def __init__(self):
        self.edges = np.zeros(4)
        self.flicker = np.zeros(2)
        self.lpips = []

    def summary(self):
        return {
            "edge_f1": round(float(edge_f1(self.edges)), 4),
            "flicker": round(float(self.flicker[0] / max(self.flicker[1], 1)), 3),
            "lpips": round(float(np.mean(self.lpips)), 4),
        }


def label(image, text):
    out = image.copy()
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return out


def side_by_side(source, rendered):
    """2x2 grid: source, half-block / chafa, exact."""
    tiles = [label(source, "source")] + [label(rendered[m], m) for m in METHODS]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def evaluate(clip, start, duration, out_dir, fps):
    out_dir.mkdir(parents=True, exist_ok=True)
    lpips = Lpips()
    scores = {m: MethodScore() for m in METHODS}
    writer = VideoWriter(out_dir / "side_by_side.mp4", 2 * WIDTH, 2 * HEIGHT, fps)
    prev_src, prev_out, n_frames = None, {}, 0
    for source in read_frames(clip, start, duration, WIDTH, HEIGHT):
        rendered = {m: render(fn(source)) for m, fn in METHODS.items()}
        for m, out in rendered.items():
            scores[m].edges += edge_counts(source, out)
            scores[m].lpips.append(lpips(source, out))
            if prev_src is not None:
                scores[m].flicker += flicker_sums(prev_src, source, prev_out[m], out)
        writer.write(side_by_side(source, rendered))
        prev_src, prev_out, n_frames = source, rendered, n_frames + 1
    writer.close()
    result = {"clip": str(clip), "start": start, "duration": duration, "frames": n_frames,
              "grid": f"{COLS}x{ROWS}", "methods": {m: s.summary() for m, s in scores.items()}}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.clip, args.start, args.duration, args.out, args.fps), indent=2))


if __name__ == "__main__":
    main()
