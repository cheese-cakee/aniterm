"""Comprehensive local v3 evaluation & benchmark suite (public Sol Levante + local-only private anime + RTX 4050 timing).

Never uploads private clips; runs strictly locally on the laptop GPU.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from aniterm.ansi import DiffWriter, ansi_diff_batch
from aniterm.baselines import exact_cells
from aniterm.cells import Cells, render
from aniterm.data import HELD_OUT, load_rgb_memmap
from aniterm.fast import GraphRenderer
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W
from aniterm.metrics import Lpips, edge_counts, edge_f1, oklab_delta_e, ssim, temporal_regime_sums
from aniterm.net import NetRenderer, load_net
from aniterm.train_v3 import build_ansi_tables_for_masks


def decode_video_clip(path, start_sec, n_frames, width, height):
    """Decode n_frames at 24fps from a video file into (n_frames, height, width, 3) uint8."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", str(start_sec), "-i", str(path),
        "-vf", f"fps=24,scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,crop={width}:{height}",
        "-frames:v", str(n_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    return arr.copy()


def score_sequence(frames, make_renderer, lpips_alex, masks_np, is_custom_pua=False, tolerance=2):
    """Score a renderer on a frame sequence with exact v3 C ANSI closed-loop sync_shown."""
    renderer = make_renderer()
    utf8_t, len_t, comp_t, shows_t = build_ansi_tables_for_masks(masks_np, is_custom_pua=is_custom_pua)
    n_glyphs = len(masks_np)
    ignore = np.zeros(frames[0].shape[:2], dtype=bool)

    lp_sum = ssim_sum = de_sum = 0.0
    edge_tot = np.zeros(4, dtype=np.int64)
    sub_pops = sub_cells = st_flk = st_cells = total_bytes = 0
    prev_src = prev_ren = prev_screen = None

    for frame in frames:
        cells = renderer(frame)
        if prev_screen is None:
            sg, sfg, sbg, _, fb = ansi_diff_batch(
                cells.glyph[None], cells.fg[None], cells.bg[None], None, None, None,
                tolerance=tolerance, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                n_glyphs=n_glyphs,
            )
        else:
            pg, pfg, pbg = prev_screen
            sg, sfg, sbg, _, fb = ansi_diff_batch(
                cells.glyph[None], cells.fg[None], cells.bg[None], pg[None], pfg[None], pbg[None],
                tolerance=tolerance, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                n_glyphs=n_glyphs,
            )
        shown = Cells(sg[0], sfg[0], sbg[0])
        if hasattr(renderer, "sync_shown"):
            renderer.sync_shown(shown)
        ren = render(shown, masks=masks_np)

        lp_sum += lpips_alex(frame, ren)
        edge_tot += edge_counts(frame, ren, ignore)
        ssim_sum += ssim(frame, ren)
        de_sum += oklab_delta_e(frame, ren)
        if prev_src is not None:
            reg = temporal_regime_sums(prev_src, frame, prev_ren, ren)
            sub_pops += reg["subtle_pops"]
            sub_cells += reg["subtle_cells"]
            st_flk += reg["static_flicker"]
            st_cells += reg["static_cells"]
            total_bytes += int(fb[0])
        prev_src, prev_ren = frame, ren
        prev_screen = (sg[0], sfg[0], sbg[0])

    n = len(frames)
    return {
        "frames": n,
        "lpips_alex": round(lp_sum / max(n, 1), 4),
        "edge_f1": round(float(edge_f1(edge_tot)), 4),
        "ssim": round(ssim_sum / max(n, 1), 4),
        "oklab_de": round(de_sum / max(n, 1), 5),
        "pop_pct": round(100.0 * sub_pops / max(sub_cells, 1), 3),
        "static_flk_pct": round(100.0 * st_flk / max(st_cells, 1), 3),
        "kb_per_frame": round(total_bytes / max(n - 1, 1) / 1024.0, 2),
    }


def make_model_entry(name, ckpt_path, lam=0.0, is_pua=False, device="cuda"):
    net = load_net(ckpt_path, device=device)
    masks_np = (
        net.masks.detach().cpu().numpy().reshape(-1, CELL_H, CELL_W)
        if hasattr(net, "masks") else ALPHA_MASKS[:net.n_glyphs]
    )
    def _make():
        return GraphRenderer(net, half=True, compile=False, lam=lam) if net.version >= 3 else GraphRenderer(net, half=True, compile=False)
    return name, _make, masks_np, is_pua, net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v3-dir", type=Path, default=Path("runs/vast_2026-11-30/runs_v3"))
    p.add_argument("--out", type=Path, default=Path("runs/vast_2026-11-30/eval_summary.json"))
    p.add_argument("--include-private", action="store_true")
    p.add_argument("--bench-4050", action="store_true")
    args = p.parse_args()

    device = "cuda"
    lpips_alex = Lpips(device)

    # Assemble candidate models (v2 baselines + v3 stock-743 + bonus v3 VQ-1024a).
    models = []
    # Exact 743 Oklab baseline
    models.append(("exact_743", lambda: (lambda f: exact_cells(f, alpha=True)), ALPHA_MASKS, False, None))
    for label, path in [
        ("v2_sota_steady", Path("runs/vast_2026-11-27/runs/v2_sota_steady/net_2000.pt")),
        ("v2_sota_sharp", Path("runs/vast_2026-11-27/runs/v2_sota_sharp/net_2000.pt")),
    ]:
        if path.exists():
            models.append(make_model_entry(label, path, device=device))

    for label, sub, lam, is_pua in [
        ("v3_s1_stock743", "v3_s1_stock743", 0.0, False),
        ("v3_s2_sharp", "v3_s2_sharp", 0.0, False),
        ("v3_s2_film_lam0", "v3_s2_film", 0.0, False),
        ("v3_s2_film_lam0.15", "v3_s2_film", 0.15, False),
        ("v3_s2_film_lam0.40", "v3_s2_film", 0.40, False),
        ("v3_vq1024_s1", "v3_vq1024_s1", 0.0, True),
        ("v3_vq1024_sharp", "v3_vq1024_sharp", 0.0, True),
        ("v3_vq1024_film_lam0", "v3_vq1024_film", 0.0, True),
        ("v3_vq1024_film_lam0.20", "v3_vq1024_film", 0.20, True),
    ]:
        cand = args.v3_dir / sub / "best.pt"
        if not cand.exists():
            pts = sorted((args.v3_dir / sub).glob("net_*.pt"), key=lambda q: int(q.stem.split("_")[1])) if (args.v3_dir / sub).exists() else []
            cand = pts[-1] if pts else None
        if cand is not None and cand.exists():
            models.append(make_model_entry(label, cand, lam=lam, is_pua=is_pua, device=device))

    results = {"public": {}, "private": {}, "rtx4050_bench": {}}

    # 1. Public Sol Levante HELD_OUT at 160x45 (960x540, 384 frames)
    sol = load_rgb_memmap(Path("~/datasets/aniterm/frames/sol_levante_960x540.rgb").expanduser())
    sol_val = np.array(sol[HELD_OUT[0]:HELD_OUT[0] + 384], copy=True)
    print(f"=== Public Sol Levante HELD_OUT 160x45 ({len(sol_val)}f) ===", flush=True)
    results["public"]["sol_160x45"] = {}
    for name, mk, mnp, is_pua, _ in models:
        sc = score_sequence(sol_val, mk, lpips_alex, mnp, is_custom_pua=is_pua)
        results["public"]["sol_160x45"][name] = sc
        print(f"  {name:24s} | LPIPS={sc['lpips_alex']:.4f} F1={sc['edge_f1']:.4f} SSIM={sc['ssim']:.4f} "
              f"dE={sc['oklab_de']:.5f} pop={sc['pop_pct']:.3f}% flk={sc['static_flk_pct']:.3f}% KB/f={sc['kb_per_frame']:.1f}", flush=True)

    # 2. Public Sol Levante HELD_OUT at 288x81 (1728x972, 120 frames from raw held-out mp4 if present)
    sol_mp4 = Path("~/datasets/aniterm/raw/sol_levante_held_out_86s_16s.mp4").expanduser()
    if sol_mp4.exists():
        sol_6pt = decode_video_clip(sol_mp4, 1.0, 120, 288 * 6, 81 * 12)
        print(f"\n=== Public Sol Levante HELD_OUT 288x81 ({len(sol_6pt)}f) ===", flush=True)
        results["public"]["sol_288x81"] = {}
        for name, mk, mnp, is_pua, _ in models:
            if name == "exact_743":
                continue
            sc = score_sequence(sol_6pt, mk, lpips_alex, mnp, is_custom_pua=is_pua)
            results["public"]["sol_288x81"][name] = sc
            print(f"  {name:24s} | LPIPS={sc['lpips_alex']:.4f} F1={sc['edge_f1']:.4f} SSIM={sc['ssim']:.4f} "
                  f"dE={sc['oklab_de']:.5f} pop={sc['pop_pct']:.3f}% KB/f={sc['kb_per_frame']:.1f}", flush=True)

    # 3. Local-only unseen commercial anime suite (NEVER uploaded)
    if args.include_private:
        priv_specs = [
            ("solo_a", Path("data/private/solo_leveling_s2e12_jinwoo_vs_ant_king.mkv"), 120, 120),
            ("solo_b", Path("data/private/solo_leveling_s2e12_jinwoo_vs_ant_king.mkv"), 540, 120),
            ("jjk_specialz", Path("data/private/jjk_s2_op_specialz.mkv"), 20, 120),
            ("mob_s2_op", Path("data/private/mob_psycho_100_s2_op_99_9.mkv"), 20, 120),
            ("dandadan_op", Path("data/private/dandadan_s1_op_otonoke.mkv"), 20, 120),
        ]
        for cname, cpath, ss, nf in priv_specs:
            if not cpath.exists():
                continue
            clip = decode_video_clip(cpath, ss, nf, 960, 540)
            print(f"\n=== Local-Only Private {cname} 160x45 ({len(clip)}f) ===", flush=True)
            results["private"][cname] = {}
            for name, mk, mnp, is_pua, _ in models:
                if name in ("exact_743", "v3_s2_film_lam0.15", "v3_s2_film_lam0.40", "v3_vq1024_film_lam0.20"):
                    continue
                sc = score_sequence(clip, mk, lpips_alex, mnp, is_custom_pua=is_pua)
                results["private"][cname][name] = sc
                print(f"  {name:24s} | LPIPS={sc['lpips_alex']:.4f} F1={sc['edge_f1']:.4f} SSIM={sc['ssim']:.4f} "
                      f"dE={sc['oklab_de']:.5f} pop={sc['pop_pct']:.3f}% KB/f={sc['kb_per_frame']:.1f}", flush=True)

    # 4. Interleaved RTX 4050 speed benchmark (median + IQR)
    if args.bench_4050:
        v2_net = next((net for name, _, _, _, net in models if name == "v2_sota_steady"), None)
        v3_net = next((net for name, _, _, _, net in models if name in ("v3_s2_sharp", "v3_s2_film_lam0", "v3_s1_stock743")), None)
        if v2_net is not None and v3_net is not None:
            print("\n=== Interleaved RTX 4050 Timing (GraphRenderer fp16 compile=True) ===", flush=True)
            rng = np.random.default_rng(0)
            for gname, (R, C) in [("160x45", (45, 160)), ("288x81", (81, 288)), ("580x163", (163, 580))]:
                img = rng.integers(0, 256, (R * 12, C * 6, 3), dtype=np.uint8)
                gr2 = GraphRenderer(v2_net, half=True, compile=True)
                gr3 = GraphRenderer(v3_net, half=True, compile=True)
                for _ in range(6):
                    gr2(img); gr3(img)
                t2, t3 = [], []
                for _ in range(25):
                    s = time.perf_counter(); gr2(img); t2.append((time.perf_counter() - s) * 1000.0)
                    s = time.perf_counter(); gr3(img); t3.append((time.perf_counter() - s) * 1000.0)
                q2 = np.percentile(t2, [25, 50, 75])
                q3 = np.percentile(t3, [25, 50, 75])
                results["rtx4050_bench"][gname] = {
                    "v2_med_ms": round(float(q2[1]), 2), "v2_iqr": [round(float(q2[0]), 2), round(float(q2[2]), 2)],
                    "v3_med_ms": round(float(q3[1]), 2), "v3_iqr": [round(float(q3[0]), 2), round(float(q3[2]), 2)],
                }
                print(f"  {gname:8s} | v2={q2[1]:5.2f}ms [{q2[0]:.2f}-{q2[2]:.2f}] | v3={q3[1]:5.2f}ms [{q3[0]:.2f}-{q3[2]:.2f}] ({1000/q3[1]:.1f} fps)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full eval summary to {args.out}", flush=True)


if __name__ == "__main__":
    main()
