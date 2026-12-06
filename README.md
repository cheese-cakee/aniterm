<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/banner-light.svg">
  <img src="docs/media/banner-dark.svg" alt="aniterm" width="320">
</picture>

Play anime in your terminal using pure UTF-8 text and 24-bit ANSI colors.<br>
No Sixel, no Kitty graphics. **222+ fps** on a laptop GPU.

[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=blue)](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2)
[![CI](https://img.shields.io/github/actions/workflow/status/cheese-cakee/aniterm/ci.yml?style=flat-square&label=CI)](https://github.com/cheese-cakee/aniterm/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

<br>

<img src="docs/media/sol_demo.gif" alt="aniterm playing Sol Levante (CC BY 4.0) at 288x81" width="760">

<sub><i>Sol Levante</i> (CC BY 4.0) at 288×81 in stock Cascadia Mono.</sub>

</div>

## Quickstart

Needs Linux or WSL2, Python 3.12+, PyTorch, `gcc`, `ffmpeg`/`ffplay`, and a truecolor terminal with **Cascadia Mono** (`nvcc` is optional for CUDA kernels).

```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .
PATH=/usr/local/cuda/bin:$PATH make all

aniterm doctor                                 # check GPU, ffmpeg, and font
aniterm demo                                   # 5-second demo (no video needed)
aniterm video.mp4 --perceptual --audio         # play any video (weights auto-download)
```

On Windows Terminal, run `aniterm setup --apply` in WSL2 to add a ready-made `aniterm` profile (`Cascadia Mono`, 6 pt). Fonts missing Unicode 16 glyphs (like SF Mono or JetBrains Mono) will show missing-glyph boxes on edges.

## Controls

| Key | Action |
|---|---|
| `Space` / `p` | Pause / resume |
| `.` | Step +1 frame (while paused) |
| `←` / `→` | Seek ±5 s (`Shift`: ±1 s, `↑`/`↓`: ±60 s) |
| `m` | Mute / unmute audio |
| `k` / `K` | Adjust steadiness (`--keep-bias` ±0.5) |
| `+` / `-` | Shift A/V sync (±25 ms) |
| `i` / `?` | Toggle stats HUD / key legend |
| `q` / `Esc` | Quit |

## Comparison

2×2 crop on held-out *Sol Levante* (`160×45`) with 2× zoom insets:

<div align="center">
<img src="docs/media/sol_comparison.png" alt="Source vs Chafa vs aniterm v3.2 vs aniterm VQ-1024 on Sol Levante" width="820">
</div>

## Benchmarks

Evaluated on held-out non-credits frames of [*Sol Levante*](https://opencontent.netflix.com/) (CC BY 4.0), fractional-alpha rendering, `tolerance=2` perceptual ANSI diff. All released weights are trained only on public CC-BY footage.

**`160×45` (384 frames)**

| Model | Font | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | ΔE ↓ | Pop % ↓ | Static Flk % ↓ | KB/f ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1958 | 0.7003 | 0.8609 | 0.01651 | **1.374** | **0.022** | **178.63** |
| `v3.1` | Stock 739α | 0.1865 | 0.7105 | **0.8658** | **0.01623** | 1.926 | 0.057 | 183.25 |
| `v3.2` *(Stage-1 only)* | Stock 739α | **0.1815** | **0.7126** | 0.8651 | 0.01632 | 1.940 | 0.068 | 182.17 |
| **`v3.2` (default)** | Stock 739α | **0.1835** | **0.7115** | 0.8655 | 0.01628 | **1.859** | **0.036** | **181.96** |
| **`vq1024`** *(optional)* | `AnitermVQ1024.ttf` | **0.0932** | **0.7615** | **0.9089** | **0.01329** | 1.740 | 0.037 | 188.65 |

**`288×81` (6 pt, 120 frames)**

| Model | Font | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | ΔE ↓ | Pop % ↓ | Static Flk % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1436 | 0.7230 | 0.9083 | 0.01181 | **0.915** | 0.002 |
| `v3.1` | Stock 739α | 0.1393 | **0.7323** | **0.9110** | **0.01159** | 1.151 | 0.001 |
| `v3.2` *(Stage-1 only)* | Stock 739α | **0.1368** | 0.7320 | 0.9102 | 0.01167 | 1.157 | **0.000** |
| **`v3.2` (default)** | Stock 739α | **0.1379** | 0.7315 | 0.9105 | 0.01163 | **1.142** | **0.001** |
| **`vq1024`** *(optional)* | `AnitermVQ1024.ttf` | **0.0690** | **0.8152** | **0.9428** | **0.00952** | 1.392 | **0.001** |

**Speed on RTX 4050 Laptop GPU** (`GraphRenderer fp16`, interleaved median `[IQR]`, `0.017/255` pixel MAE vs `fp32`)

| Grid | Canvas | Latency | Throughput |
|---|---|---:|---:|
| `160×45` | `960×540` | `2.24 ms` `[2.15, 2.31]` | **445 fps** |
| `288×81` (6 pt) | `1728×972` | `4.50 ms` `[4.48, 4.53]` | **222 fps** |
| `580×163` (3 pt) | `3480×1956` | `18.64 ms` `[18.47, 18.71]` | **53.6 fps** |

## Optional Custom Font (2× Sharper)

`AnitermVQ1024.ttf` maps 1,024 learned `12×6` anime-stroke shapes to Unicode Private Use Area `U+E000..U+E3FF`, cutting LPIPS in half while staying pure text:

```bash
aniterm weights download vq1024-font
# Install ~/.cache/aniterm/AnitermVQ1024.ttf, then on Windows Terminal:
aniterm setup --vq1024 --apply

aniterm video.mp4 --net vq1024 --perceptual --audio
```

## Weights

Weights download automatically into `~/.cache/aniterm` (SHA-256 verified, `.safetensors` format) from [GitHub Releases](https://github.com/cheese-cakee/aniterm/releases/tag/v3.2) with [Hugging Face](https://huggingface.co/cheese-cakee/aniterm) as fallback.

| Preset | File | Size | Params |
|---|---|---:|---:|
| `v3.2` *(default)* | `aniterm_v32.safetensors` | 1.72 MiB | 370k |
| `vq1024` | `aniterm_vq1024.safetensors` | 1.73 MiB | 345k |
| `vq1024-font` | `AnitermVQ1024.ttf` | 822 KiB | — |

<details>
<summary><strong>How it works, CLI commands &amp; repo layout</strong></summary>

### Pipeline

```text
ffmpeg -> C pthread DecoderReader
       -> FP16 WMMA Oklab Solver (739α / 1024α) + Warp Bitonic Top-32 Shortlist
       -> GlyphNetV3 (DWConvGRU + 2x U-Net + nonlinear reranker, CUDA Graphs)
       -> AVX2 C ANSI Diff Encoder (canon_solid, 4-state 7m/27m Viterbi DP, REP, ?2026 sync)
       -> Terminal (24 fps locked, SIGWINCH resize, live controls, optional ffplay audio)
```

- **Solver (`csrc/features_tc.cu`):** 3-term Ozaki FP16 WMMA least-squares in IEC sRGB ↔ Oklab space (`1.53e-7` max error) + 2-per-64-bucket warp bitonic Top-32 shortlist (`99.49%` Top-12 recall).
- **Model (`aniterm/net.py`, `aniterm/train_v3.py`, `csrc/glyph_kernels.cu`):** `GlyphNetV3` (`370k` params) reranks the Top-32 candidates inside a fused warp-per-cell kernel (`pick_oklab_rerank_kernel`) replayed via ping-pong CUDA Graphs. Trained in two stages: Stage-1 multi-cell STE (Oklab + Sobel + LPIPS), then Stage-2 lattice RLOO GRPO with a frozen KL anchor to cut static flicker ~2×.
- **ANSI Encoder (`csrc/ansi.c`):** canonicalizes flat cells (`canon_solid`), runs a 4-state `\x1b[7m` reverse-video + complement Viterbi DP (`-42.7%` bytes), compresses runs with `REP`, applies integer redmean tolerance, and wraps frames in `?2026h/?2026l`.

### Commands

```bash
aniterm video.mp4 -a --perceptual     # play a video
aniterm demo --duration 10            # zero-file demo
aniterm doctor [--json]               # environment & Unicode-16 font check
aniterm setup [--apply] [--vq1024]    # Windows Terminal profile fragment
aniterm weights [list|download|clean] # manage cached weights
aniterm bench --net v3.2              # latency benchmark
eval "$(aniterm completions bash)"    # shell completions (bash/zsh/fish/powershell)

pip install -e ".[dev]" && pytest -q  # 249 tests (C/CUDA parity, CLI, player, training)
```

### Layout

| Path | Role |
|---|---|
| `aniterm/{cli,ui,doctor,setup_wt,demo}.py` | CLI, diagnostics, WT setup, procedural demo |
| `aniterm/{play,controls}.py`, `csrc/player.c` | Live player, `mpv` controls, HUD, pthread reader |
| `aniterm/{glyphs,oklab,net,train_v3}.py` | 739α vocab, Oklab solver, `GlyphNetV3`, training |
| `aniterm/fast.py`, `csrc/{features_tc,glyph_kernels}.cu` | FP16 WMMA solver, bitonic Top-32, CUDA Graphs |
| `aniterm/ansi.py`, `csrc/ansi.c` | AVX2 C ANSI diff encoder + Python oracle |
| `aniterm/weights.py` | SHA-256 `.safetensors` fetcher (GitHub + HF mirror) |
| `tools/{build_vq_font,build_brand_assets}.py` | Custom TTF font compiler & SVG/OG generator |
| `tests/` | 249 parity, encoder, player, CLI & training tests |

</details>

## License

MIT ([`LICENSE`](LICENSE)). Demo and benchmark footage uses [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
