<div align="center">

# aniterm

Watch anime straight inside your terminal using **pure UTF-8 text and 24-bit ANSI colors** — no Sixel, no Kitty graphics, no image protocols. Runs at **222–445 fps** on a laptop RTX 4050.

[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=blue)](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-cheese--cakee%2Faniterm-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square)](pyproject.toml)
[![CUDA WMMA](https://img.shields.io/badge/CUDA-FP16%20WMMA%20%2B%20Graphs-76b900?style=flat-square)](csrc/)
[![Weights: safetensors](https://img.shields.io/badge/weights-safetensors%20SHA--256-orange?style=flat-square)](aniterm/weights.py)

[Quickstart](#quickstart) · [How It Looks](#how-it-looks) · [Benchmarks](#benchmarks-sol-levante-cc-by-40) · [Weights](#pretrained-weights) · [Custom Font (2× Sharper)](#optional-custom-font-2-lower-lpips) · [How It Works](#under-the-hood)

<br>

<img src="docs/media/sol_demo.gif" alt="aniterm v3.2 playing Sol Levante (CC BY 4.0) at 288x81 in pure UTF-8 ANSI truecolor" width="760">

<sub><i>Sol Levante</i> (CC BY 4.0) rendered live as plain UTF-8 characters + 24-bit ANSI truecolor using <code>aniterm v3.2</code> (stock 739 Cascadia Mono glyphs).</sub>

</div>

---

## What makes it different?

Most terminal video players pick each character cell one frame at a time with a simple RGB heuristic. On anime, that turns thin line art into mush and makes flat backgrounds flicker like crazy.

`aniterm` treats terminal rendering as a real-time **ML + systems** problem:

- **Perceptual + temporal neural rendering (`v3.2`):** Instead of greedy per-cell RGB matching, a custom CUDA Tensor-Core solver scores 739 fractional-alpha Unicode 16 glyphs in perceptual Oklab space and pulls the top 32 candidates per cell. A tiny 370k-parameter network (`GlyphNetV3`) then reranks those candidates with spatial context and temporal memory. It's trained in two stages — **Stage-1 differentiable STE** (LPIPS + Oklab + Sobel edge loss) for crisp lines, followed by **Stage-2 reinforcement learning (RLOO GRPO + frozen KL anchor)** to kill discrete pops and static flicker. On *Sol Levante* `160×45`, it hits **`0.1835` LPIPS / `0.7115` Edge F1** while cutting static flicker **~2×** (`0.036%`); at `288×81`, it hits **`0.1379` LPIPS** with **`0.001%`** flicker.
- **Fast enough for tiny 3 pt / 6 pt grids on a laptop GPU:** On an **RTX 4050 Laptop GPU**, it renders at **445 fps** (`160×45`), **222 fps** (`288×81`, 6 pt), and **53.6 fps** (`580×163`, 3 pt) using custom 3-term Ozaki FP16 WMMA Tensor-Core kernels, a fused warp-per-cell reranker, ping-pong CUDA Graphs, and an AVX2 C ANSI encoder that cuts terminal wire bytes by **42.7%** via solid-cell canonicalization and a 4-state `\x1b[7m` reverse-video Viterbi DP.
- **Zero-setup playback + optional custom font:** On your first run, `aniterm` automatically downloads SHA-256-verified `.safetensors` weights (`1.7 MiB`) into `~/.cache/aniterm`. If you want to push pure-text quality even further, you can install our companion `AnitermVQ1024.ttf` font (1,024 learned anime-stroke glyphs) to cut LPIPS **in half** (`0.0923` @ `160×45`, `0.0854` @ `288×81`).

---

## Quickstart

You'll need Linux or WSL2, Python 3.12+, PyTorch (CUDA recommended, CPU fallback works too), `gcc`, `nvcc`, `ffmpeg` / `ffplay`, and a truecolor terminal using **Cascadia Mono** (ships with Windows Terminal 1.25+ and includes Unicode 16 octants & wedges).

```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .
PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 make all   # set arch for your GPU

# Play any video — weights download and verify automatically on first run
aniterm /path/to/video.mp4 --perceptual --audio
```

> **Quick terminal setup tip:** Use **Cascadia Mono** in your terminal profile (e.g. `6 pt`, `cellWidth: 0.6`, `cellHeight: 1.2` for a super crisp `288×81` picture). Fonts without Unicode 16 Legacy Computing glyphs (like SF Mono or JetBrains Mono) will show missing-glyph diamonds on edges. Want calmer static scenes? Add `--keep-bias 3.0` (or `5.0`).

---

## How It Looks

Here's a 2×2 comparison on held-out *Sol Levante* (`160×45` cells, fractional-alpha terminal rendering) with 2× zoom insets on the eyes and line art:

<div align="center">
<img src="docs/media/sol_comparison.png" alt="2x2 comparison: Source, Chafa, aniterm v3.2 stock Cascadia Mono, and aniterm VQ-1024 custom font on Sol Levante" width="840">
</div>

---

## Benchmarks (*Sol Levante*, CC BY 4.0)

Everything below is measured strictly on held-out non-credits frames of [*Sol Levante*](https://opencontent.netflix.com/) with fractional-alpha rendering and `tolerance=2` perceptual ANSI diffing. All public checkpoints are trained exclusively on CC-BY / public animation footage.

### `160×45` (`960×540`, 384 held-out frames)

| Model | Font / Vocab | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ | KB / frame ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v2` (`v2_sota_steady`) | Stock 414α | 0.1957 | 0.7003 | 0.8609 | 0.01651 | **1.372** | **0.022** | **174.28** |
| `v3.1` (`mask_basis`) | Stock 739α | 0.1865 | 0.7105 | **0.8658** | **0.01623** | 1.926 | 0.057 | 178.80 |
| `v3.2` *(Stage-1 STE only)* | Stock 739α | **0.1815** | **0.7126** | 0.8651 | 0.01632 | 1.940 | 0.068 | 177.75 |
| **`v3.2` (default, + Stage-2 RL)** | Stock 739α | **0.1835** | **0.7115** | 0.8655 | 0.01628 | **1.859** | **0.036** | **177.54** |
| **`vq1024`** *(optional font)* | **`AnitermVQ1024.ttf`** | **0.0923** | **0.7596** | **0.9115** | **0.01286** | 1.679 | **0.008** | 184.22 |

> **Why Stage-2 RL matters:** 250 steps of strided-lattice RLOO GRPO (anchored with a frozen KL term) cuts static flicker nearly in half (`0.068% → 0.036%`) and drops pops (`1.940% → 1.859%`) while keeping almost all of Stage-1's sharpness gain over `v3.1` and `v2`.

### `288×81` (6 pt, `1728×972`, 120 held-out frames)

| Model | Font / Vocab | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2` (`v2_sota_steady`) | Stock 414α | 0.1436 | 0.7230 | 0.9083 | 0.01181 | **0.915** | 0.002 |
| `v3.1` (`mask_basis`) | Stock 739α | 0.1392 | **0.7323** | **0.9110** | **0.01159** | 1.150 | 0.001 |
| **`v3.2` (default)** | Stock 739α | **0.1379** | 0.7315 | 0.9105 | 0.01163 | **1.142** | **0.001** |
| **`vq1024`** *(optional font)* | **`AnitermVQ1024.ttf`** | **0.0854** | **0.7898** | **0.9278** | **0.01127** | 1.071 | 0.003 |

### Speed (RTX 4050 Laptop GPU)

Interleaved A/B/B/A median `[IQR]` end-to-end GPU latency per frame (`GraphRenderer(half=True)`, eager CUDA Graph replay — `fp16` matches `fp32` within `0.017/255` pixel MAE):

| Terminal Grid | Canvas | `v3.1` (`mask_basis`) | **`v3.2` (`rerank`)** | **`v3.2` FPS** |
|---|---|---:|---:|---:|
| `160×45` | `960×540` | `2.19 ms` `[2.12, 2.37]` | **`2.24 ms`** `[2.15, 2.31]` | **445 fps** |
| `288×81` (6 pt) | `1728×972` | `4.39 ms` `[4.36, 4.44]` | **`4.50 ms`** `[4.48, 4.53]` | **222 fps** |
| `580×163` (3 pt) | `3480×1956` | `18.31 ms` `[18.08, 18.37]` | **`18.64 ms`** `[18.47, 18.71]` | **53.6 fps** |

> The warp bitonic Top-32 shortlist + nonlinear reranker adds **less than 1.8% overhead** (`+0.05 ms` at `160×45`, `+0.11 ms` at `288×81`).

---

## Pretrained Weights

Weights are shipped in safe, zero-pickle `.safetensors` format on both [GitHub Releases (`v3.2`)](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2) and [**Hugging Face (`cheese-cakee/aniterm`)**](https://huggingface.co/cheese-cakee/aniterm). Everything downloads atomically into `~/.cache/aniterm` (override with `$ANITERM_CACHE_DIR` or `$XDG_CACHE_HOME`) and checks against pinned 64-hex SHA-256 hashes in [`aniterm/weights.py`](aniterm/weights.py).

| Preset | File | Size | Params | What it's for |
|---|---|---:|---:|---|
| `v3.2` *(default)* | `aniterm_v32.safetensors` | 1.72 MiB | 370k | Main model for stock Cascadia Mono terminals (Stage-1 STE + Stage-2 RL) |
| `vq1024` | `aniterm_vq1024.safetensors` | 1.73 MiB | 345k | Optional custom-font mode (`0.0923` LPIPS @ `160×45`, uses `AnitermVQ1024.ttf`) |
| `vq1024-font` | `AnitermVQ1024.ttf` | 822 KiB | — | Learned 1,024-glyph monospace PUA font (`U+E000..U+E3FF`) for `--net vq1024` |

```bash
aniterm-weights --list           # see presets & what's cached locally
aniterm-weights --download v3.2  # grab weights ahead of time for offline use
```

---

## Optional Custom Font (2× Lower LPIPS)

Stock fonts only give you fixed boxes, quadrants, and octants. `AnitermVQ1024.ttf` compiles 1,024 learned `12×6` anime-stroke alpha masks into exact monospace TrueType outlines (`600`-unit advance, `hmtx.lsb = xMin`, analytical coverage RMSE `0.0017`) mapped to Private Use Area `U+E000..U+E3FF`:

1. **Download the font:**
   ```bash
   aniterm-weights --download vq1024-font
   ```
2. **Install it and add it as a fallback font:**
   - **Windows Terminal:** Right-click `~/.cache/aniterm/AnitermVQ1024.ttf` → **Install**, then set your profile font in `settings.json`:
     ```json
     "font": { "face": "Cascadia Mono, Aniterm VQ1024" }
     ```
   - **Linux:** Drop it into `~/.local/share/fonts/`, run `fc-cache -fv`, and add `Aniterm VQ1024` as your fallback font.
3. **Run with `--net vq1024`:**
   ```bash
   aniterm video.mp4 --net vq1024 --perceptual --audio
   ```

---

## Under the Hood

<details>
<summary><strong>Full pipeline, CUDA kernels &amp; C encoder details</strong></summary>

```text
FFmpeg rawvideo ──▶ C pthread DecoderReader (zero-copy double buffer, pipe backpressure)
                        │
                        ▼
               FP16 WMMA Oklab Solver (3-term Ozaki split, 739α / 1024α glyphs)
               + 2-per-64-bucket Warp Bitonic Top-32 Shortlist (100% Top-1, 99.49% Top-12 recall)
                        │
                        ▼
               GlyphNetV3 (DWConvGRU + 2× U-Net + motion align + nonlinear shortlist reranker)
               + Fused Warp-per-Cell pick_oklab_rerank_kernel inside Ping-Pong CUDA Graphs
                        │
                        ▼
               AVX2 C ANSI Diff Encoder (canon_solid, 4-state 7m/27m DP, REP, redmean tol, ?2026 sync)
                        │
                        ▼
               Truecolor Terminal (24 fps locked, SIGWINCH live refit, optional ffplay audio)
```

- **Vocabulary & Tensor-Core Solver (`aniterm/glyphs.py`, `aniterm/oklab.py`, `csrc/features_tc.cu`):** 739 single-width (`wcwidth == 1`) Cascadia Mono Unicode 16 glyphs (excluding wide/emoji codepoints) rasterized at `20×` supersampling and solved in exact IEC sRGB ↔ Oklab space via 3-term Ozaki FP16 WMMA Tensor Cores (`err_max = 1.53e-7`), outputting a warp-sorted Top-32 shortlist per cell.
- **Neural Policy (`aniterm/net.py`, `aniterm/train_v3.py`, `csrc/glyph_kernels.cu`):** `GlyphNetV3` (`370k` params) pairs a strided pixel encoder, 2× U-Net spatial context, `DWConvGRU` temporal state, bounded `keep` gating, and a nonlinear shortlist reranker evaluated in registers inside `pick_oklab_rerank_kernel` via ping-pong CUDA Graphs (`aniterm/fast.py`). Trained in two stages: Stage-1 multi-cell differentiable STE perceptual training, then Stage-2 strided-lattice RLOO GRPO with a frozen KL anchor.
- **C ANSI Diff Encoder (`csrc/ansi.c`, `aniterm/ansi.py`):** collapses near-flat cells (`canon_solid`), solves a 4-state `\x1b[7m` / `\x1b[27m` reverse-video + complement Viterbi DP per row (`-42.7%` wire bytes), compresses repeats with ECMA-48 `REP`, applies integer redmean perceptual tolerance, formats SGR codes with AVX2 + lookup tables, and wraps frames in synchronized updates (`\x1b[?2026h ... \x1b[0m\x1b[?2026l`).
- **Live Player (`csrc/player.c`, `aniterm/play.py`):** POSIX pthread double-buffered `DecoderReader`, non-blocking latest-frame PTY writer (if the terminal falls behind, stale frames are skipped cleanly instead of adding lag), live `SIGWINCH` resize handling, and optional `ffplay` audio sync.

</details>

<details>
<summary><strong>CLI flags, benchmarks &amp; tests</strong></summary>

```bash
# Live playback flags
aniterm video.mp4 \
  --net v3.2 \              # preset (v3.2, vq1024) or local .safetensors/.pt file
  --perceptual \            # integer redmean perceptual colour tolerance
  --tolerance 2 \           # colour reuse threshold (0-255)
  --keep-bias 0.0 \         # sharp <-> steady dial (try 3.0..5.0 for calmer backgrounds)
  --compile \               # optional torch.compile backbone for extra FPS
  --audio                   # synced soundtrack via ffplay

# Run the full test suite (231 tests: C/CUDA parity, encoder, player, training, weights)
pip install -e ".[dev]"
pytest -q

# Benchmark inference & C ANSI encoding latency (interleaved median + IQR)
python -m aniterm.bench --net v3.2

# Score against baselines & CLI rivals (exact, hysteresis, ema_exact, chafa, timg, notcurses)
python -m aniterm.harness clips.json --net v3.2 --fp16 --no-video

# Compile your own monospace PUA TTF from any (N, 12, 6) fractional-alpha codebook
python tools/build_vq_font.py --masks codebook.npz --out AnitermVQ1024.ttf
```

</details>

<details>
<summary><strong>Project layout</strong></summary>

| Path | What's inside |
|---|---|
| `aniterm/glyphs.py`, `aniterm/oklab.py` | 739-glyph fractional-alpha vocabulary & exact IEC sRGB ↔ Oklab LS solver |
| `aniterm/net.py`, `aniterm/train_v3.py` | `GlyphNetV3` architecture, Stage-1 STE perceptual training & Stage-2 lattice RL |
| `aniterm/weights.py` | Zero-dep `.safetensors` downloader, SHA-256 checks & XDG cache |
| `aniterm/fast.py`, `csrc/features_tc.cu`, `csrc/glyph_kernels.cu` | FP16 WMMA Oklab solver, bitonic Top-32, fused `pick_oklab_rerank`, CUDA Graphs |
| `aniterm/ansi.py`, `csrc/ansi.c` | AVX2 C ANSI diff encoder (`canon_solid`, 4-state `7m/27m` DP, `REP`) + Python oracle |
| `aniterm/play.py`, `csrc/player.c` | Live terminal player, pthread `DecoderReader`, `SIGWINCH` refit, `ffplay` audio |
| `aniterm/harness.py`, `aniterm/metrics.py`, `aniterm/bench.py` | 14-metric eval harness, CLI rivals, interleaved latency benchmarks |
| `tools/build_vq_font.py` | Vector contour compiler for custom monospace PUA TrueType fonts |
| `tests/` | 231 unit, C/CUDA parity, encoder, player, training & weight-fetcher tests |

</details>

---

## License & Attribution

- Code and pretrained weights are MIT licensed ([`LICENSE`](LICENSE)).
- Public demo clips, training splits, and benchmarks use [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
