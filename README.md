<div align="center">

# aniterm

**Real-time neural terminal video renderer for anime** — combining perceptual Oklab least-squares on CUDA Tensor Cores, a nonlinear Top-32 shortlist reranker trained with 2-stage STE + RL (`GlyphNetV3`), an AVX2 C ANSI encoder, and an optional learned `VQ-1024α` TrueType font at **222–445 fps** on a laptop GPU.

[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=blue)](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-cheese--cakee%2Faniterm-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square)](pyproject.toml)
[![CUDA WMMA](https://img.shields.io/badge/CUDA-FP16%20WMMA%20%2B%20Graphs-76b900?style=flat-square)](csrc/)
[![Weights: safetensors](https://img.shields.io/badge/weights-safetensors%20SHA--256-orange?style=flat-square)](aniterm/weights.py)

[Quickstart](#quickstart) · [Visual Comparison](#visual-comparison) · [Benchmarks](#public-benchmarks-sol-levante-cc-by-40) · [Pretrained Weights](#pretrained-weights-v32) · [VQ-1024α Font](#custom-vq-1024α-font-2-lower-lpips) · [Architecture](#architecture--internals)

<br>

<img src="docs/media/sol_demo.gif" alt="aniterm v3.2 rendering Sol Levante (CC BY 4.0) at 288x81 in pure UTF-8 ANSI truecolor" width="760">

<sub><i>Sol Levante</i> (CC BY 4.0) rendered in pure UTF-8 + 24-bit SGR truecolor ANSI by <code>aniterm v3.2</code> (stock 739 Cascadia Mono glyphs, zero Kitty/Sixel/image protocols).</sub>

</div>

---

## Why aniterm?

- **2-stage neural + RL quality on stock terminals:** `aniterm v3.2` pairs a 739-glyph Unicode 16 Cascadia Mono fractional-alpha vocabulary with a CUDA bitonic Top-32 shortlist and a nonlinear warp-per-cell reranker trained via **Stage-1 multi-cell differentiable STE** (perceptual LPIPS + Oklab + Sobel) followed by **Stage-2 strided-lattice RLOO GRPO** with a frozen KL anchor — delivering **`0.1835` LPIPS / `0.7115` Edge F1** (`-0.0122` LPIPS vs v2) while cutting static flicker **~2×** (`0.036%`) at `160×45`, and **`0.1379` LPIPS / `0.001%` flicker** at `288×81`.
- **222 fps at 6 pt (`288×81`) / 445 fps at `160×45` / 53.6 fps at 3 pt (`580×163`)** on a laptop **RTX 4050** via 3-term Ozaki FP16 WMMA Tensor-Core kernels, fused warp-per-cell reranking, ping-pong CUDA Graphs, and an AVX2 C ANSI diff encoder (`-42.7%` wire bytes via `canon_solid` + 4-state `\x1b[7m` reverse-video Viterbi DP).
- **One command, zero manual weights:** first run automatically downloads SHA-256-verified `.safetensors` weights (`1.7 MiB`) from GitHub Releases into `~/.cache/aniterm`. Installing the optional companion `AnitermVQ1024.ttf` learned codebook font cuts LPIPS **in half** (`0.0923` @ `160×45`, `0.0854` @ `288×81`) while staying 100% pure text.

---

## Quickstart

Requires Linux / WSL2, Python 3.12+, PyTorch (CUDA recommended, CPU fallback included), `gcc`, `nvcc`, `ffmpeg` / `ffplay`, and a truecolor terminal using **Cascadia Mono** (Unicode 16 octants & wedges, built into Windows Terminal 1.25+).

```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .
PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 make all   # adjust arch for your GPU

# Play any video live — auto-downloads verified aniterm_v32.safetensors on first run
aniterm /path/to/video.mp4 --perceptual --audio
```

> **Font tip:** Make sure your terminal profile uses **Cascadia Mono** (at `6 pt` with `cellWidth: 0.6`, `cellHeight: 1.2` for crisp `288×81` video). Fonts missing Unicode 16 Legacy Computing glyphs (such as SF Mono or JetBrains Mono) will render missing-glyph diamonds on edges. Want extra steadiness? Pass `--keep-bias 3.0` (or `5.0`). Want 2× sharper output? See [`AnitermVQ1024.ttf`](#custom-vq-1024α-font-2-lower-lpips) below.

---

## Visual Comparison

2×2 crop on held-out *Sol Levante* (`160×45` cells, fractional-alpha terminal rendering) with 2× eye/line-art zoom insets:

<div align="center">
<img src="docs/media/sol_comparison.png" alt="2x2 visual comparison of Source, Chafa, aniterm v3.2 stock Cascadia Mono 739a, and aniterm v3 VQ-1024a custom font on Sol Levante" width="840">
</div>

---

## Public Benchmarks (*Sol Levante*, CC BY 4.0)

Evaluated strictly on held-out non-credits frames of [*Sol Levante*](https://opencontent.netflix.com/) with fractional-alpha rendering and `tolerance=2` perceptual ANSI diffing. All released checkpoints are trained exclusively on CC-BY / public animation footage.

### Quality at `160×45` (`960×540`, 384 held-out frames)

| Model | Font / Vocab | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ | KB / frame ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v2` (`v2_sota_steady`) | Stock 414α | 0.1957 | 0.7003 | 0.8609 | 0.01651 | **1.372** | **0.022** | **174.28** |
| `v3.1` (`mask_basis`) | Stock 739α | 0.1865 | 0.7105 | **0.8658** | **0.01623** | 1.926 | 0.057 | 178.80 |
| `v3.2` *(Stage-1 STE ablation)* | Stock 739α | **0.1815** | **0.7126** | 0.8651 | 0.01632 | 1.940 | 0.068 | 177.75 |
| **`v3.2` (default, + Stage-2 RL)** | Stock 739α | **0.1835** | **0.7115** | 0.8655 | 0.01628 | **1.859** | **0.036** | **177.54** |
| **`vq1024`** *(optional font)* | **`AnitermVQ1024.ttf`** | **0.0923** | **0.7596** | **0.9115** | **0.01286** | 1.679 | **0.008** | 184.22 |

> **Stage-2 RL ablation:** Adding 250 steps of strided-lattice RLOO GRPO with a frozen KL anchor cuts static flicker nearly **2×** (`0.068% → 0.036%`) and reduces pops (`1.940% → 1.859%`) while preserving `v3.2`'s perceptual leap over `v3.1` and `v2`.

### High-Density `288×81` (6 pt, `1728×972`, 120 held-out frames)

| Model | Font / Vocab | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2` (`v2_sota_steady`) | Stock 414α | 0.1436 | 0.7230 | 0.9083 | 0.01181 | **0.915** | 0.002 |
| `v3.1` (`mask_basis`) | Stock 739α | 0.1392 | **0.7323** | **0.9110** | **0.01159** | 1.150 | 0.001 |
| **`v3.2` (default)** | Stock 739α | **0.1379** | 0.7315 | 0.9105 | 0.01163 | **1.142** | **0.001** |
| **`vq1024`** *(optional font)* | **`AnitermVQ1024.ttf`** | **0.0854** | **0.7898** | **0.9278** | **0.01127** | 1.071 | 0.003 |

### Inference Speed (RTX 4050 Laptop GPU)

Interleaved A/B/B/A median `[IQR]` end-to-end GPU frame latency (`GraphRenderer(half=True)`, eager CUDA Graph replay; `fp16` matches `fp32` to `0.017/255` pixel MAE):

| Terminal Grid | Canvas | `v3.1` (`mask_basis`) | **`v3.2` (`rerank`)** | **`v3.2` Throughput** |
|---|---|---:|---:|---:|
| `160×45` | `960×540` | `2.19 ms` `[2.12, 2.37]` | **`2.24 ms`** `[2.15, 2.31]` | **445 fps** |
| `288×81` (6 pt) | `1728×972` | `4.39 ms` `[4.36, 4.44]` | **`4.50 ms`** `[4.48, 4.53]` | **222 fps** |
| `580×163` (3 pt) | `3480×1956` | `18.31 ms` `[18.08, 18.37]` | **`18.64 ms`** `[18.47, 18.71]` | **53.6 fps** |

> The bitonic Top-32 shortlist + nonlinear warp-per-cell reranker adds **< 1.8% latency** (`+0.05 ms` at `160×45`, `+0.11 ms` at `288×81`).

---

## Pretrained Weights (`v3.2`)

All release assets are hosted on [GitHub Releases `v3.2`](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2) and mirrored on [**Hugging Face (`cheese-cakee/aniterm`)**](https://huggingface.co/cheese-cakee/aniterm) in zero-pickle `.safetensors` format, cached atomically in `~/.cache/aniterm` (override via `$ANITERM_CACHE_DIR` or `$XDG_CACHE_HOME`), and verified against pinned 64-hex SHA-256 digests in [`aniterm/weights.py`](aniterm/weights.py).

| Preset | Asset | Size | Params | Role |
|---|---|---:|---:|---|
| `v3.2` *(default)* | `aniterm_v32.safetensors` | 1.72 MiB | 370k | Flagship model for stock Cascadia Mono terminals (Stage-1 STE + Stage-2 RL) |
| `vq1024` | `aniterm_vq1024.safetensors` | 1.73 MiB | 345k | Optional custom-font upgrade (`0.0923` LPIPS @ `160×45`, requires `AnitermVQ1024.ttf`) |
| `vq1024-font` | `AnitermVQ1024.ttf` | 822 KiB | — | Monospace TrueType PUA font (`U+E000..U+E3FF`) for `--net vq1024` |

```bash
aniterm-weights --list                                # show presets & cache status
aniterm-weights --download v3.2                       # pre-fetch for offline playback
```

---

## Custom `VQ-1024α` Font (2× Lower LPIPS)

Stock terminal fonts only cover fixed geometric mosaics. `AnitermVQ1024.ttf` compiles 1,024 learned `12×6` anime-stroke alpha masks into exact monospace TrueType contours (`600`-unit advance, `hmtx.lsb = xMin`, analytical coverage RMSE `0.0017`) mapped to Unicode Private Use Area `U+E000..U+E3FF`:

1. **Download the font:**
   ```bash
   aniterm-weights --download vq1024-font
   ```
2. **Install it & configure fallback:**
   - **Windows Terminal:** Right-click `~/.cache/aniterm/AnitermVQ1024.ttf` → **Install**, then set your profile font face in `settings.json` to:
     ```json
     "font": { "face": "Cascadia Mono, Aniterm VQ1024" }
     ```
   - **Linux:** Copy to `~/.local/share/fonts/`, run `fc-cache -fv`, and add `Aniterm VQ1024` as your terminal fallback font.
3. **Play with the custom codebook:**
   ```bash
   aniterm video.mp4 --net vq1024 --perceptual --audio
   ```

---

## Architecture & Internals

<details>
<summary><strong>End-to-end pipeline &amp; CUDA/C hot paths</strong></summary>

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

- **Vocabulary & Solver (`aniterm/glyphs.py`, `aniterm/oklab.py`, `csrc/features_tc.cu`):** 739 single-width (`wcwidth == 1`) Cascadia Mono Unicode 16 glyphs (excluding `East_Asian_Width` wide/emoji codepoints) rasterized at `20×` supersampling and solved in exact IEC sRGB ↔ Oklab space via 3-term Ozaki FP16 WMMA Tensor Cores (`err_max = 1.53e-7`), emitting an exact warp-sorted Top-32 shortlist per cell.
- **Neural Policy (`aniterm/net.py`, `aniterm/train_v3.py`, `csrc/glyph_kernels.cu`):** `GlyphNetV3` (`370k` params) combines a strided pixel encoder, 2× U-Net context fusion, `DWConvGRU` temporal memory, bounded `keep` gating, and a nonlinear shortlist reranker evaluated in registers inside `pick_oklab_rerank_kernel` and replayed via ping-pong CUDA Graphs (`aniterm/fast.py`). Trained in two stages: Stage-1 multi-cell differentiable STE perceptual training followed by Stage-2 strided-lattice RLOO GRPO with a frozen KL anchor.
- **C ANSI Diff Encoder (`csrc/ansi.c`, `aniterm/ansi.py`):** canonicalizes near-flat cells (`canon_solid`), runs a 4-state `\x1b[7m` / `\x1b[27m` reverse-video + complement Viterbi DP per row (`-42.7%` wire bytes), compresses runs with ECMA-48 `REP`, applies integer redmean perceptual tolerance, uses AVX2 + lookup tables for SGR formatting, and brackets frames in synchronized updates (`\x1b[?2026h ... \x1b[0m\x1b[?2026l`).
- **Live Player (`csrc/player.c`, `aniterm/play.py`):** POSIX pthread double-buffered `DecoderReader`, non-blocking latest-frame PTY writer (slow terminals skip cleanly instead of building latency), live `SIGWINCH` resize refitting, and optional `ffplay` audio sync.

</details>

<details>
<summary><strong>CLI reference, benchmarking &amp; testing</strong></summary>

```bash
# Live playback options
aniterm video.mp4 \
  --net v3.2 \              # preset (v3.2, vq1024) or local .safetensors/.pt
  --perceptual \            # integer redmean perceptual tolerance
  --tolerance 2 \           # colour reuse threshold (0-255)
  --keep-bias 0.0 \         # monotonic sharp <-> steady dial (try 3.0..5.0 for calmer scenes)
  --compile \               # optional torch.compile backbone for extra FPS
  --audio                   # synchronized soundtrack via ffplay

# Run the full parity, CUDA, encoder, player & weights test suite
pip install -e ".[dev]"
pytest -q

# Benchmark inference & C ANSI encoding latency (interleaved median + IQR)
python -m aniterm.bench --net v3.2

# Evaluate against algorithmic & CLI baselines (exact, hysteresis, ema_exact, chafa, timg, notcurses)
python -m aniterm.harness clips.json --net v3.2 --fp16 --no-video

# Build a custom monospace PUA TTF from any (N, 12, 6) fractional-alpha codebook
python tools/build_vq_font.py --masks codebook.npz --out AnitermVQ1024.ttf
```

</details>

<details>
<summary><strong>Repository layout</strong></summary>

| Path | Role |
|---|---|
| `aniterm/glyphs.py`, `aniterm/oklab.py` | 739-glyph fractional-alpha vocabulary & exact IEC sRGB ↔ Oklab LS solver |
| `aniterm/net.py`, `aniterm/train_v3.py` | `GlyphNetV3` architecture, Stage-1 STE perceptual training & Stage-2 lattice RL |
| `aniterm/weights.py` | Zero-dep GitHub Releases `.safetensors` fetcher, SHA-256 verification & XDG cache |
| `aniterm/fast.py`, `csrc/features_tc.cu`, `csrc/glyph_kernels.cu` | FP16 WMMA Oklab solver, bitonic Top-32, fused `pick_oklab_rerank`, CUDA Graphs |
| `aniterm/ansi.py`, `csrc/ansi.c` | AVX2 C ANSI diff encoder (`canon_solid`, 4-state `7m/27m` DP, `REP`) + Python oracle |
| `aniterm/play.py`, `csrc/player.c` | Live terminal player, pthread `DecoderReader`, `SIGWINCH` refit, `ffplay` audio |
| `aniterm/harness.py`, `aniterm/metrics.py`, `aniterm/bench.py` | 14-metric video eval harness, CLI rivals, interleaved latency benchmarks |
| `tools/build_vq_font.py` | Vectorized contour compiler for custom monospace PUA TrueType fonts |
| `tests/` | 231 unit, C/CUDA parity, encoder, player, training & weight-fetcher tests |

</details>

---

## Attribution & License

- Code is released under the [MIT License](LICENSE).
- Public demo media, training splits, and benchmark footage use [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
