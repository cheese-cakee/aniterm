# aniterm

A real-time neural terminal video renderer for anime. `aniterm` combines a 414-glyph fractional-alpha Unicode vocabulary, an exact Oklab least-squares solver, a compact ConvNeXt + ConvGRU policy (`GlyphNet` v2), Tensor-Core CUDA kernels, and a C ANSI diff encoder so line art stays sharp and temporally steady in a standard truecolor terminal.

## Architecture
- **414-glyph Cascadia Mono vocabulary (`aniterm/glyphs.py`, `aniterm/oklab.py`):** 76 base block/sextant/quadrant glyphs + 338 Unicode 16 octants, diagonal wedges, hourglasses, eighth-blocks, thin lines, and shades, rasterized with `20×` supersampled fractional alpha masks and solved in perceptual Oklab space.
- **Neural temporal policy (`aniterm/net.py`, `aniterm/train.py`):** `GlyphNet` v2 (`width=64, depth=4`, `322k` params) with a strided 2D pixel encoder, 4 ConvNeXt blocks, a `ConvGRU` state, a mask-basis glyph head, bounded temporal `keep`, and Oklab color refinement trained via RLOO GRPO + pathwise Oklab/Sobel/VGG loss.
- **CUDA + C hot paths (`csrc/`):**
  - `csrc/features_tc.cu` + `csrc/glyph_kernels.cu`: 16×16×16 FP16 WMMA Tensor-Core Oklab solver (3-term Ozaki split) and fused warp-per-cell head + argmax + color solver (`pick_oklab_fused`), captured in CUDA Graphs.
  - `csrc/ansi.c`: C ANSI diff encoder with shortest ECMA-48 cursor moves, 2-state row Viterbi complement DP, `REP` run compression, perceptual redmean tolerance, and SGR reset inside synchronized updates (`\x1b[?2026h ... \x1b[0m\x1b[?2026l`).
  - `csrc/player.c`: POSIX pthread double-buffered zero-copy `DecoderReader` with pipe backpressure (`drop_old=0`) and real `SIGWINCH` terminal re-fitting.

## Public Benchmark (*Sol Levante*, CC BY 4.0)
Evaluated on 384 held-out frames of *Sol Levante* at `160×45` (`960×540`), `alpha=True`, `tolerance=2` perceptual ANSI diff (`runs/vast_2026-11-27/eval/summary.json`). Training and validation use only the non-credits animation splits of *Sol Levante*.

| Method | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Drift ↓ | Static Flicker % ↓ | Fast Err ↓ | tOF ↓ | B/cell ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_srgb` (binary sRGB) | 0.2188 | 0.6934 | 0.8582 | 0.01654 | 1.109 | 0.4764 | 0.055 | 2.0190 | 4.7124 | 27.005 |
| `exact` (414α Oklab) | 0.1916 | 0.7027 | 0.8636 | 0.01602 | 1.376 | 0.4710 | 0.083 | 1.8692 | 4.7554 | 28.041 |
| `hysteresis` (414α Oklab) | 0.2482 | 0.6781 | 0.8401 | 0.01738 | 1.072 | 0.3621 | 0.033 | 2.0642 | 4.8488 | 26.130 |
| `ema_exact` (414α Oklab) | 0.1931 | 0.7023 | 0.8631 | 0.01628 | 1.143 | 0.4005 | 0.076 | 2.0956 | 4.6536 | 27.794 |
| `v2_sota_steady` (`net_2000`, fp16) | 0.1920 | 0.7005 | 0.8623 | 0.01612 | **1.056** | **0.3892** | **0.021** | 1.9299 | **4.7266** | **27.191** |
| `v2_sota_sharp` (`net_2000`, fp16) | **0.1912** | **0.7022** | **0.8633** | **0.01604** | 1.185 | 0.4057 | 0.025 | **1.8933** | 4.7292 | 27.358 |
| `v2_sota_balanced` (`net_2000`, fp16) | 0.1914 | 0.7017 | 0.8629 | 0.01607 | 1.155 | 0.3896 | 0.025 | 1.9062 | 4.7304 | 27.211 |

`GraphRenderer(half=True)` matches `NetRenderer(fp32)` to 4–5 significant digits (`0.1920` LPIPS / `0.7005` F1 / `0.8623` SSIM / `0.01612` ΔE).

## Inference Speed (RTX 4050 Laptop GPU)
Interleaved A/B/B/A `/perf-evidence` median `[IQR]` over 50 held-out *Sol Levante* frames (`GlyphNet` v2 `width=64, depth=4`):

| Terminal Grid | Canvas | `GraphRenderer(half=True)` | `+ compile=True` |
|---|---|---:|---:|
| `160×45` | `960×540` | `2.83 ms` (`353 fps`) | **`1.56 ms` (`639 fps`)** |
| `288×81` (6 pt) | `1728×972` | `6.53 ms` (`153 fps`) | **`4.68 ms` (`214 fps`)** |
| `580×163` (3 pt) | `3480×1956` | `29.25 ms` (`34.2 fps`) | **`20.07 ms` (`49.8 fps`)** |

## Quickstart (Linux / WSL2)
```bash
# Build all 4 C / CUDA shared libraries (adjust TORCH_CUDA_ARCH_LIST for your GPU)
PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 make all

# Run the test suite
pytest -q

# Play a video in a truecolor terminal (e.g. Windows Terminal with Cascadia Mono)
python -m aniterm.play /path/to/video.mp4 \
  --net runs/vast_2026-11-27/runs/v2_sota_steady/net_2000.pt \
  --perceptual --tolerance 2
```

## Current Limits & Roadmap
- **Font support:** Full 414-glyph quality requires a terminal font with Unicode 16 Legacy Computing octants and diagonal wedges (e.g. Cascadia Mono in Windows Terminal 1.25+).
- **Terminal PTY bandwidth at 3 pt (`580×163`):** Uncompressed diff streams at `tol=2` reach `~16.5 MB/s` at 24 fps, above typical terminal emulator ingest rates; v3 wire compression (`canon_solid` + 4-state `\x1b[7m` DP, cutting `tol=2` bytes by `46%`) and `GlyphNet` v3 are specified in `docs/V3_BLUEPRINT.md`.
- **Single-film training data:** v2 checkpoints are trained solely on ~171 s of *Sol Levante* (CC BY 4.0); non-hold v2 cuts pops and flicker dramatically vs `exact` (`4×` lower static flicker) while its LPIPS edge over the 414α Oklab exact solver is modest (`-0.0004`).

## Attribution
Public training and benchmark footage uses [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
