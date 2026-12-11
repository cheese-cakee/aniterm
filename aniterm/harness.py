"""Evaluate renderers on clips from a manifest: metrics JSON plus an optional side-by-side video per clip.

Usage: python -m aniterm.harness clips.json --out runs/NAME [--only CLIP ...] [--no-video] [--fp16] [--with-viterbi]
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from aniterm.ab import read_frames
from aniterm.ansi import tables_for_net, to_ansi_diff_bytes
from aniterm.baselines import (
    EmaExactRenderer,
    HysteresisRenderer,
    ViterbiExactRenderer,
    chafa_cells,
    chafa_wedge_cells,
    exact_cells,
    exact_cells_srgb,
    halfblock_cells,
    notcurses_cells,
    timg_cells,
)
from aniterm.cells import render
from aniterm.fast import FastRenderer, GraphRenderer
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.metrics import (
    Lpips,
    edge_counts,
    edge_f1,
    ignore_mask,
    oklab_delta_e,
    psnr,
    ssim,
    summarize_temporal,
    temporal_regime_sums,
    warped_temporal_error,
)
from aniterm.net import NetRenderer, load_net
from aniterm.sources import ffmpeg_input_spec


class VideoWriter:
    """Lossless-ish H.264 writer; 4:4:4 chroma keeps single-pixel glyph edges intact."""

    def __init__(self, path, width, height, fps):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               ffmpeg_input_spec(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._closed = False

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.wait():
            raise RuntimeError("ffmpeg failed writing video")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            self._closed = True
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
            if exc_type is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                self.proc.wait()
            else:
                if self.proc.wait():
                    raise RuntimeError("ffmpeg failed writing video")
        return False

ROWS, COLS = 45, 160
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
METHODS = {
    "halfblock": halfblock_cells,
    "chafa": chafa_cells,
    "chafa_wedge": chafa_wedge_cells,
    "timg": timg_cells,
    "notcurses": notcurses_cells,
    "exact_srgb": exact_cells_srgb,
    "exact": exact_cells,
    "hysteresis": HysteresisRenderer,
    "ema_exact": EmaExactRenderer,
}
HYSTERESIS_TOL = 0.008  # Oklab RMSE (0-1) on 414-glyph alpha masks


class MethodScore:
    """Running spatial, perceptual, temporal, and bitrate totals for one renderer."""

    def __init__(self, custom_tables=None):
        self.custom_tables = custom_tables
        self.edges = np.zeros(4)
        self.lpips = []
        self.oklab_de = []
        self.ssim = []
        self.psnr = []
        self.temporal_records = []
        self.tof = []
        self.screen = None
        self.sent_bytes = 0
        self.diff_cells = 0

    def add_frame(self, source, out, cells, ignore, lpips_fn=None):
        """Accumulate per-frame spatial/perceptual quality and perceptual diff byte count."""
        self.edges += edge_counts(source, out, ignore)
        if lpips_fn is not None:
            masked_out = np.where(ignore[..., None], source, out) if ignore.any() else out
            self.lpips.append(lpips_fn(source, masked_out))
        self.oklab_de.append(oklab_delta_e(source, out, ignore))
        self.ssim.append(ssim(source, out, ignore))
        self.psnr.append(psnr(source, out, ignore))
        prev_screen = self.screen
        text, self.screen = to_ansi_diff_bytes(
            cells, prev_screen, tolerance=2, perceptual=True, custom_tables=self.custom_tables,
        )
        if prev_screen is not None:
            self.sent_bytes += len(text)
            self.diff_cells += cells.glyph.size

    def add_transition(self, prev_src, source, prev_out, out, ignore):
        """Accumulate full-regime temporal and motion-compensated (tOF) errors between consecutive frames."""
        self.temporal_records.append(temporal_regime_sums(prev_src, source, prev_out, out, ignore))
        self.tof.append(warped_temporal_error(prev_src, source, prev_out, out, ignore))

    def summary(self):
        """Return rounded aggregate metrics dict for this renderer."""
        t = summarize_temporal(self.temporal_records)
        return {
            "edge_f1": round(float(edge_f1(self.edges)), 4),
            "lpips": round(float(np.mean(self.lpips)) if self.lpips else 0.0, 4),
            "oklab_de": round(float(np.mean(self.oklab_de)) if self.oklab_de else 0.0, 5),
            "ssim": round(float(np.mean(self.ssim)) if self.ssim else 0.0, 4),
            "psnr": round(float(np.mean(self.psnr)) if self.psnr else 0.0, 3),
            "pop_pct": round(float(t["pop_pct"]), 3),
            "amplification": round(float(t["amplification"]), 3),
            "static_drift": round(float(t["static_drift"]), 4),
            "static_flicker_pct": round(float(t["static_flicker_pct"]), 3),
            "fast_error": round(float(t["fast_lag_error"]), 4),
            "excess_change_pct": round(float(t["excess_change_pct"]), 3),
            "rel_amp_p99": round(float(t["rel_amp_p99"]), 3),
            "tof": round(float(np.mean(self.tof)) if self.tof else 0.0, 4),
            "bytes_per_cell": round(float(self.sent_bytes / max(self.diff_cells, 1)), 3),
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


def _instantiate_methods(method_map):
    """Instantiate any renderer classes in method_map and reset stateful instances."""
    out = {}
    for name, fn in method_map.items():
        inst = fn() if isinstance(fn, type) else fn
        if hasattr(inst, "reset"):
            inst.reset()
        out[name] = inst
    return out


def evaluate(name, clip, out_dir, lpips, methods, write_video=True):
    """Score every method on one manifest clip; overlays in clip['ignore'] are left out of all metrics."""
    methods = _instantiate_methods(methods)
    ignore = ignore_mask(clip.get("ignore", []), HEIGHT, WIDTH)
    method_masks = {}
    scores = {}
    for m, fn in methods.items():
        m_net = getattr(fn, "net", None)
        scores[m] = MethodScore(custom_tables=tables_for_net(m_net))
        method_masks[m] = (
            m_net.masks.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
            if m_net is not None and hasattr(m_net, "masks") else None
        )
    writer = None
    if write_video:
        per_row = (len(methods) + 2) // 2
        writer = VideoWriter(out_dir / f"{name}.mp4", per_row * WIDTH, 2 * HEIGHT, clip["fps"])

    path = Path(clip["path"]).expanduser()
    frames_iter = read_frames(path, clip["start"], clip["duration"], WIDTH, HEIGHT)
    seq_outputs = {}
    if any(hasattr(fn, "render_sequence") for fn in methods.values()):
        frames_list = [f.copy() for f in frames_iter]
        for m, fn in methods.items():
            if hasattr(fn, "render_sequence"):
                seq_outputs[m] = fn.render_sequence(frames_list)
        frames_iter = frames_list

    prev_src, prev_out, n_frames = None, {}, 0
    for idx, source in enumerate(frames_iter):
        frame_cells = {m: seq_outputs[m][idx] if m in seq_outputs else fn(source) for m, fn in methods.items()}
        rendered = {m: render(c, masks=method_masks[m]) for m, c in frame_cells.items()}
        for m, out in rendered.items():
            scores[m].add_frame(source, out, frame_cells[m], ignore, lpips)
            if prev_src is not None:
                scores[m].add_transition(prev_src, source, prev_out[m], out, ignore)
        if writer is not None:
            writer.write(side_by_side(source, rendered))
        prev_src, prev_out, n_frames = source, rendered, n_frames + 1

    if writer is not None:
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
    parser.add_argument("--with-viterbi", action="store_true",
                        help="also score the offline Viterbi DP oracle (ViterbiExactRenderer)")
    parser.add_argument("--no-video", action="store_true",
                        help="skip writing side-by-side .mp4 renders")
    parser.add_argument("--fp16", action="store_true",
                        help="score GlyphNet via GraphRenderer(net, half=True) matching play.py and ab.py")
    args = parser.parse_args()

    net = load_net(args.net) if args.net else None
    clips = json.loads(args.manifest.read_text())
    names = args.only or list(clips)
    args.out.mkdir(parents=True, exist_ok=True)
    lpips = Lpips()
    results = {"grid": f"{COLS}x{ROWS}", "clips": {}}
    for name in names:
        methods = _instantiate_methods(METHODS)
        if args.with_viterbi:
            methods["viterbi"] = ViterbiExactRenderer()
        if net:
            methods["net"] = GraphRenderer(net, half=args.fp16) if args.fp16 else NetRenderer(net)
            if args.with_fast:
                methods["net_fast"] = FastRenderer(load_net(args.net), half=args.fp16)
        results["clips"][name] = evaluate(name, clips[name], args.out, lpips, methods, write_video=not args.no_video)
        print(name, json.dumps(results["clips"][name]))
    (args.out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
