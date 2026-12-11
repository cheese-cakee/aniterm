<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/banner-light.svg">
  <img src="docs/media/banner-dark.svg" alt="aniterm" width="320">
</picture>

Play anime in your terminal using pure UTF-8 text and 24-bit ANSI colors.<br>
No Sixel, no Kitty graphics. **222+ fps** on a laptop GPU.

[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=blue)](https://github.com/cheese-cakee/aniterm/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/cheese-cakee/aniterm/ci.yml?style=flat-square&label=CI)](https://github.com/cheese-cakee/aniterm/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

<br>

<img src="docs/media/sol_demo.gif" alt="aniterm playing Sol Levante (CC BY 4.0) at 288x81" width="760">

<sub>Terminal-rendered adaptation of <i>Sol Levante</i> (CC BY 4.0) at 288×81 in stock Cascadia Mono.</sub>

</div>

## Hardware Support

| Platform | Backend | Expected Speed (`160×45` / `288×81`) |
|---|---|---|
| **Linux / WSL2 + NVIDIA GPU (RTX 20xx+)** | FP16 Tensor-Core CUDA Graphs + C | **445 fps** / **222 fps** *(measured on RTX 4050)* |
| **macOS Apple Silicon (M2–M4) / AMD ROCm** | Optimized GEMM PyTorch MPS / ROCm + C | **Real-time** at `160×45` (GPU-accelerated) |
| **Linux / macOS / Windows CPU-only** | PyTorch CPU fallback (+ C ANSI on Linux/macOS) | Low FPS — best at smaller terminal grids (`~100×28`) |

## Quickstart

Needs Python 3.12+, `ffmpeg`/`ffprobe`, and any 24-bit truecolor terminal. Weights auto-download on first run (SHA-256 verified `.safetensors`).

**One-command install (skips `ffmpeg`, `uv`, or PyTorch if already present on your system):**
```bash
curl -fsSL https://raw.githubusercontent.com/cheese-cakee/aniterm/main/install.sh | sh
```

**Or install directly from PyPI (includes `yt-dlp`, subtitles, and prebuilt Linux CUDA / macOS ARM64 binaries):**
```bash
uv tool install aniterm-cli --torch-backend=auto   # auto-picks CUDA / MPS / CPU PyTorch
# or inside an existing PyTorch venv (skips re-downloading torch):
pip install aniterm-cli
```

**Or build from source:**
```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .
PATH=/usr/local/cuda/bin:$PATH make all        # builds C ANSI/player/audio + CUDA kernels
```

**Play anything:**
```bash
aniterm demo                                   # stream JJK S2 OP ("SPECIALZ") via YouTube (cached after 1st run)
aniterm video.mp4                              # audio, native UTF-8 subtitles & perceptual diff ON
aniterm ./episodes/ --loop                     # play a folder or .m3u playlist (< / > prev/next)
aniterm -c                                     # resume right where you left off
aniterm "https://www.youtube.com/watch?v=..."  # any YouTube / web URL (yt-dlp included)
aniterm export clip.mp4 -s 10 -d 8 -o out.mp4 --split   # shareable MP4, GIF, or .cast
```

**Zero-tofu fonts:** `aniterm` automatically detects your terminal and picks the sharpest zero-tofu glyph tier (`full` 739 on Windows Terminal / Cascadia Mono ≥2404.23, `octants` 306 on Ghostty / Kitty, `sextants` 76 on VS Code / WezTerm, `blocks` 16 everywhere else — override anytime with `--glyphs full|octants|sextants|blocks`). Run `aniterm doctor` to see a live visual swatch, or `aniterm setup` for terminal font config snippets (`aniterm setup --apply` safely installs a Windows Terminal profile fragment).

**Use with `ani-cli` (zero built-in scrapers):**
```bash
ANI_CLI_PLAYER=aniterm-mpv ANI_CLI_NO_DETACH=1 ani-cli
```

## Controls

| Key | Action |
|---|---|
| `Space` / `p` | Pause / resume (lock-free audio pause with C `miniaudio`) |
| `.` | Step +1 frame (while paused) |
| `←` / `→` | Seek ±5 s (`Shift`: ±1 s, `↑`/`↓`: ±60 s) |
| `m` / `9` / `0` | Mute / volume ±5% (`#`: cycle Sub/Dub audio tracks) |
| `v` / `j` | Toggle / cycle crisp native UTF-8 subtitles |
| `k` / `K` | Adjust temporal steadiness (`--keep-bias` ±0.5) |
| `+` / `-` | Shift A/V sync (±25 ms) |
| `<` / `>` / `l` | Previous / next playlist item / toggle loop |
| `A` / `S` | Live A/B split compare (half-block vs neural) / save snapshot |
| `i` / `?` | Toggle live stats HUD & scrub bar / centered keybind modal |
| `q` / `Esc` | Quit cleanly (auto-saves resume timestamp) |

*(Add `--mouse` for click-to-scrub on the bottom bar and scroll-wheel seeking, or `--preset crisp|balanced|smooth` / `~/.config/aniterm/config.toml` for persistent defaults.)*

## Comparison

2×2 crop on held-out *Sol Levante* (`160×45`) with 2× zoom insets (terminal-rendered adaptation):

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

aniterm video.mp4 --net vq1024
```

## Troubleshooting

- **Seeing `□` tofu boxes?** Your terminal font lacks Unicode 16 octants (`U+1CD00..`). `aniterm` auto-selects a safe tier by default; force `--glyphs octants` (Ghostty/Kitty), `--glyphs sextants`, or `--glyphs blocks`, or install **Cascadia Mono ≥ 2404.23** (`aniterm setup`).
- **YouTube URL fails with HTTP 403 / format error?** Install `yt-dlp` plus a JS runtime (`deno` or Node 20+), or pass `--cookies-from-browser chrome`.
- **No sound in WSL2 / SSH?** Audio auto-disables over SSH. Locally, prebuilt wheels include the native C `miniaudio` engine (from source: `make audio`), or install `ffplay`.
- **Low FPS?** Run `aniterm doctor` to confirm CUDA/MPS is active. On CPU-only hosts, shrink the terminal window or pass `--preset smooth`.

## Weights

Weights download automatically into `~/.cache/aniterm` (SHA-256 verified, `.safetensors` format) from [GitHub Releases](https://github.com/cheese-cakee/aniterm/releases) with [Hugging Face](https://huggingface.co/cheese-cakee/aniterm) as automatic fallback.

| Preset | File | Size | Params |
|---|---|---:|---:|
| `v3.2` *(default)* | `aniterm_v32.safetensors` | 1.72 MiB | 370k |
| `vq1024` | `aniterm_vq1024.safetensors` | 1.73 MiB | 345k |
| `vq1024-font` | `AnitermVQ1024.ttf` | 822 KiB | — |

<details>
<summary><strong>How it works, CLI commands &amp; repo layout</strong></summary>

### Pipeline

```text
ffmpeg / yt-dlp cache -> C pthread DecoderReader (or Python fallback)
                      -> FP16 WMMA Oklab Solver + Warp Bitonic Top-32 (or GEMM MPS/ROCm/CPU)
                      -> GlyphNetV3 (DWConvGRU + 2x U-Net + nonlinear reranker, CUDA Graphs)
                      -> Native UTF-8 Subtitle & HUD Compositor (row-only dirty invalidation)
                      -> Runtime-AVX2 C ANSI Diff Encoder (4-state 7m/27m Viterbi DP, REP, ?2026)
                      -> Closed-loop C miniaudio Engine (or ffplay fallback)
```

- **Solver (`csrc/features_tc.cu`):** 3-term Ozaki FP16 WMMA least-squares in IEC sRGB ↔ Oklab space (`1.53e-7` max error) + 2-per-64-bucket warp bitonic Top-32 shortlist (`99.49%` Top-12 recall), with multi-arch fatbin support and safe fallbacks for GTX 16xx / older GPUs / MPS / ROCm.
- **Model (`aniterm/net.py`, `aniterm/train_v3.py`, `csrc/glyph_kernels.cu`):** `GlyphNetV3` (`370k` params) trained in two stages: Stage-1 multi-cell STE (Oklab + Sobel + LPIPS), then Stage-2 lattice RLOO GRPO with a frozen KL anchor to cut static flicker ~2×. Supports zero-retrain runtime glyph subsetting (`subset_net`).
- **ANSI & Audio (`csrc/ansi.c`, `csrc/audio.c`):** Runtime-dispatched AVX2 C ANSI diff encoder (`-42.7%` bytes via 4-state Viterbi DP) with single-`writev` synchronized `?2026` subtitle/HUD compositing, paired with a lock-free C SPSC `miniaudio` audio engine for closed-loop hardware A/V sync.

### Commands

```bash
aniterm video.mp4                     # play file, folder, playlist, URL, webcam, or `-`
aniterm -c                            # resume last watched video
aniterm demo [--synthetic]            # stream JJK S2 OP ("SPECIALZ") via YouTube (or offline scene)
aniterm export clip.mp4 -o out.mp4    # export MP4 / WebM / GIF / .cast / PNG (--split)
aniterm history [--clear]             # view watch-later timestamps
aniterm doctor [--json]               # GPU/CUDA/MPS/ROCm, fonts, glyph tier & ffmpeg check
aniterm setup [--apply] [--vq1024]    # Windows Terminal fragment + Linux/macOS font snippets
aniterm weights [list|download|clean] # manage cached safetensors weights & fonts
aniterm bench --net v3.2              # interleaved latency benchmark
eval "$(aniterm completions bash)"    # shell completions (bash/zsh/fish/powershell)
```

</details>

## License & Attributions

MIT ([`LICENSE`](LICENSE)).
- Demo, comparison, and benchmark footage uses [*Sol Levante*](https://opencontent.netflix.com/) by Netflix / Production I.G. (CC BY 4.0); displayed GIFs/PNGs are terminal-rendered adaptations.
- Pretrained model weights are trained solely on public CC-BY footage: *Sol Levante* (CC BY 4.0) and Blender Studio Open Movies (*Hero*, *Wing It!*, *Charge*, *Sprite Fright*, *Spring*, *Sintel*, CC BY 3.0/4.0 via `video.blender.org`).
- `aniterm/mosaic_masks.npz` stores precomputed raster coverage arrays derived from Microsoft Cascadia Mono (SIL OFL 1.1; the font binary itself is not bundled).
- `csrc/third_party/miniaudio.h` by David Reid (`mackron/miniaudio`) is dual-licensed MIT-0 / Public Domain.
