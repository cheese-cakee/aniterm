# aniterm

Real-time **neural terminal video renderer for anime** — combining a 414-glyph fractional-alpha Unicode 16 vocabulary, an exact perceptual Oklab least-squares solver, a compact temporal policy (`GlyphNet` v2, trained with RL + perceptual losses), FP16 Tensor-Core CUDA Graphs, and a C ANSI diff encoder.

- **Crisper than per-frame exact matching, 4× steadier on static scenes:** `v2_sota_sharp` beats the 414-glyph Oklab exact solver on held-out LPIPS (`0.1912` vs `0.1916`), while `v2_sota_steady` cuts static flicker **4×** (`0.021%` vs `0.083%`) and pops by **23%** with 4–5 digit `fp16 == fp32` parity.
- **214 fps at 6 pt (`288×81`) / 639 fps at `160×45`** on a laptop **RTX 4050** via custom Ozaki FP16 WMMA Tensor-Core kernels, fused warp-per-cell argmax+solver, and CUDA Graphs.
- **Zero graphics protocols:** pure UTF-8 text + 24-bit SGR truecolor ANSI escapes — works in stock truecolor terminals with Cascadia Mono (Windows Terminal 1.25+, etc.).

## Pipeline

```text
FFmpeg rawvideo ──▶ C pthread DecoderReader (zero-copy double buffer, pipe backpressure)
                        │
                        ▼
               FP16 WMMA Oklab Solver (3-term Ozaki split, 414 fractional-alpha glyphs)
                        │
                        ▼
               GlyphNet v2 (ConvNeXt + ConvGRU + mask-basis head + Oklab colour MLP, CUDA Graph)
                        │
                        ▼
               C ANSI Diff Encoder (ECMA-48 shortest moves, row Viterbi, REP, redmean tol, ?2026 sync)
                        │
                        ▼
               Truecolor Terminal (24 fps locked, SIGWINCH refit, optional ffplay audio)
```

## Architecture

- **414-glyph Cascadia Mono vocabulary** (`aniterm/glyphs.py`, `aniterm/oklab.py`, `tools/extract_mosaic_masks.py`): 76 base block/sextant/quadrant glyphs + 338 Unicode 16 octants, diagonal wedges, hourglasses, eighth-blocks, thin lines, and shades, rasterized with `20×` supersampled fractional alpha masks and solved in exact IEC sRGB ↔ Oklab space.
- **Neural temporal policy** (`aniterm/net.py`, `aniterm/train.py`): `GlyphNet` v2 (`width=64, depth=4`, `322k` params) with a strided 2D pixel encoder, 4 ConvNeXt blocks, a `ConvGRU` state, a rank-16 SVD mask-basis glyph head, bounded temporal `keep`, and chosen-glyph Oklab color refinement trained via RLOO GRPO (with frozen KL anchor) + pathwise Oklab/Sobel/VGG color loss.
- **CUDA & C hot paths** (`csrc/`):
  - `csrc/features_tc.cu` + `csrc/glyph_kernels.cu`: 16×16×16 FP16 WMMA Tensor-Core Oklab solver (`err_max = 1.53e-7`), fused `pixel_enc0` WMMA frontend, and in-register `pick_oklab_fused` captured inside ping-pong CUDA Graphs (`aniterm/fast.py`).
  - `csrc/ansi.c`: C ANSI diff encoder + parser with shortest ECMA-48 cursor moves, 2-state row Viterbi complement DP, `REP` run compression, integer redmean perceptual tolerance, and SGR reset inside synchronized updates (`\x1b[?2026h ... \x1b[0m\x1b[?2026l`).
  - `csrc/player.c`: POSIX pthread double-buffered `DecoderReader` with backpressure (`drop_old=0`) and live `SIGWINCH` terminal refitting (`aniterm/play.py`).

## Public Benchmark (*Sol Levante*, CC BY 4.0)

Evaluated on 384 held-out frames of [*Sol Levante*](https://opencontent.netflix.com/) at `160×45` (`960×540`), fractional-alpha terminal rendering, `tolerance=2` perceptual ANSI diff. Training and validation use only the non-credits animation splits of *Sol Levante*.

| Method | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Drift ↓ | Static Flicker % ↓ | Fast Err ↓ | tOF ↓ | B/cell ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact_srgb` (binary sRGB) | 0.2188 | 0.6934 | 0.8582 | 0.01654 | 1.109 | 0.4764 | 0.055 | 2.0190 | 4.7124 | 27.005 |
| `exact` (414α Oklab) | 0.1916 | 0.7027 | 0.8636 | 0.01602 | 1.376 | 0.4710 | 0.083 | 1.8692 | 4.7554 | 28.041 |
| `hysteresis` (414α Oklab) | 0.2482 | 0.6781 | 0.8401 | 0.01738 | 1.072 | 0.3621 | 0.033 | 2.0642 | 4.8488 | 26.130 |
| `ema_exact` (414α Oklab) | 0.1931 | 0.7023 | 0.8631 | 0.01628 | 1.143 | 0.4005 | 0.076 | 2.0956 | 4.6536 | 27.794 |
| **`v2_sota_steady`** (`net_2000`, fp16) | 0.1920 | 0.7005 | 0.8623 | 0.01612 | **1.056** | **0.3892** | **0.021** | 1.9299 | **4.7266** | **27.191** |
| **`v2_sota_sharp`** (`net_2000`, fp16) | **0.1912** | **0.7022** | **0.8633** | **0.01604** | 1.185 | 0.4057 | 0.025 | **1.8933** | 4.7292 | 27.358 |
| **`v2_sota_balanced`** (`net_2000`, fp16) | 0.1914 | 0.7017 | 0.8629 | 0.01607 | 1.155 | 0.3896 | 0.025 | 1.9062 | 4.7304 | 27.211 |

`GraphRenderer(half=True)` matches `NetRenderer(fp32)` to 4–5 significant digits across all metrics (`0.1920` LPIPS / `0.7005` F1 / `0.8623` SSIM / `0.01612` ΔE).

## Inference Speed (RTX 4050 Laptop GPU)

Interleaved A/B/B/A median `[IQR]` latency over 50 held-out *Sol Levante* frames (`GlyphNet` v2 `width=64, depth=4`):

| Terminal Grid | Canvas | `GraphRenderer(half=True)` | `+ compile=True` |
|---|---|---:|---:|
| `160×45` | `960×540` | `2.83 ms` (`353 fps`) | **`1.56 ms` (`639 fps`)** |
| `288×81` (6 pt) | `1728×972` | `6.53 ms` (`153 fps`) | **`4.68 ms` (`214 fps`)** |
| `580×163` (3 pt) | `3480×1956` | `29.25 ms` (`34.2 fps`) | **`20.07 ms` (`49.8 fps`)** |

## Quickstart (Linux / WSL2)

Requirements: Python 3.11+, PyTorch with CUDA (CPU fallback included), `gcc`, `nvcc` (for CUDA kernels), `ffmpeg` / `ffplay`, and a truecolor terminal with Cascadia Mono (Unicode 16 octants & wedges).

```bash
# Install Python dependencies
pip install -e ".[dev]"

# Build all 4 C / CUDA shared libraries (adjust TORCH_CUDA_ARCH_LIST for your GPU)
PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 make all

# Run the full test suite (215 tests, C/CUDA parity against pure-Python oracles)
pytest -q

# Play any video live in your terminal
python -m aniterm.play /path/to/video.mp4 --net path/to/net.pt --perceptual --tolerance 2 --audio

# Benchmark inference & C ANSI encoding latency (interleaved median + IQR)
python -m aniterm.bench --net path/to/net.pt --compile

# Evaluate against algorithmic & CLI baselines (exact, hysteresis, ema_exact, chafa, timg, notcurses)
python -m aniterm.harness clips.json --net path/to/net.pt --fp16 --no-video
```

## Repository Layout

| Path | Role |
|---|---|
| `aniterm/glyphs.py`, `aniterm/oklab.py` | 414-glyph fractional-alpha vocabulary & exact sRGB ↔ Oklab LS solver |
| `aniterm/net.py`, `aniterm/train.py` | `GlyphNet` v2 architecture, RLOO GRPO + pathwise perceptual training |
| `aniterm/fast.py`, `csrc/features_tc.cu`, `csrc/glyph_kernels.cu` | FP16 WMMA Tensor-Core Oklab solver, fused pick, CUDA Graph replay |
| `aniterm/ansi.py`, `csrc/ansi.c` | C ANSI diff encoder (Viterbi, REP, redmean tol) + Python oracle |
| `aniterm/play.py`, `csrc/player.c` | Live terminal player, C pthread `DecoderReader`, `SIGWINCH` refit |
| `aniterm/harness.py`, `aniterm/metrics.py`, `aniterm/ab.py` | 14-metric video eval harness, rival baselines, blind A/B player |
| `tests/` | 215 parity, metric, encoder, player, CUDA, and training tests |

## Current Limits & Roadmap (v3)

- **Font support:** Full 414-glyph fidelity requires a font covering Unicode 16 Legacy Computing octants and diagonal wedges (e.g. Cascadia Mono in Windows Terminal 1.25+).
- **Terminal PTY bandwidth at 3 pt (`580×163`):** At 24 fps, `tol=2` diff streams reach `~16.5 MB/s`; v3 will canonicalize flat `fg ≈ bg` cells to space + add a 4-state `\x1b[7m` reverse-video Viterbi DP (`-46%` to `-58%` wire bytes) plus AVX2/`U8Lut` encoding to lock 3 pt at 24+ fps.
- **Single-film v2 training & perceptual ceiling:** v2 was trained solely on ~171 s of *Sol Levante* and uses cell-local Oklab MSE as its glyph prior; v3 introduces an expanded 743-glyph Cascadia Mono vocabulary, `GlyphNetV3` (`DWConvGRU` + 2× U-Net + motion alignment, `0.53×` FLOPs), Stage-1 multi-cell differentiable STE perceptual training, Stage-2 strided-lattice RL with live FiLM rate control (`λ`), and multi-film CC-BY training data.

## Attribution

Public training and benchmark footage uses [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
