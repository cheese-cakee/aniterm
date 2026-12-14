<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/banner-light.svg">
  <img src="docs/media/banner-dark.svg" alt="aniterm" width="320">
</picture>

Play anime in your terminal using pure UTF-8 text and 24-bit ANSI colors.<br>
No Sixel, no Kitty graphics. **Zero PyTorch, zero NumPy (~4.5 MB install, `<40 ms` startup).** **222+ fps** on a laptop GPU.

[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=blue)](https://github.com/cheese-cakee/aniterm/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/cheese-cakee/aniterm/ci.yml?style=flat-square&label=CI)](https://github.com/cheese-cakee/aniterm/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

<br>

<img src="docs/media/sol_demo.gif" alt="aniterm playing Sol Levante (CC BY 4.0) at 288x81" width="760">

<sub>Terminal-rendered adaptation of <i>Sol Levante</i> (CC BY 4.0) at 288×81 in stock Cascadia Mono.</sub>

</div>

## Hardware Support

Prebuilt native wheels ship for **Linux x86_64**, **macOS Apple Silicon (ARM64)**, and **Windows x64** — zero PyTorch, zero NumPy, zero cuBLAS/cuDNN at runtime.

| Platform | Native Engine | Expected Speed (`160×45` / `288×81`) |
|---|---|---|
| **Linux / WSL2 / Windows + NVIDIA GPU (RTX 20xx+)** | Native C/CUDA FP16 WMMA Tensor-Core engine + CUDA Graphs | **445+ fps** / **222+ fps** *(measured on RTX 4050)* |
| **macOS Apple Silicon (M1–M4)** | Native C + Apple Accelerate AMX + CoreAudio | **Real-time** at `160×45` (zero PyTorch) |
| **Linux / Windows CPU-only** | Native C AVX2/NEON multi-threaded engine + miniaudio | Real-time at `160×45` (AVX2/Accelerate) |

## Quickstart

Needs Python 3.12+, `ffmpeg`/`ffprobe`, and any 24-bit truecolor terminal. Weights (~1.7 MiB) auto-download on first run (SHA-256 verified `.safetensors`).

**Try instantly in ~2 seconds (~4.5 MB total, zero PyTorch):**
```bash
uvx aniterm-cli demo
```

**One-command install (Linux / WSL2 / macOS — installs `ffmpeg` & `uv` only if missing):**
```bash
curl -fsSL https://raw.githubusercontent.com/cheese-cakee/aniterm/main/install.sh | sh
```

**Or install directly from PyPI (Linux CUDA, macOS ARM64 & Windows x64 wheels):**
```bash
uv tool install aniterm-cli        # ~4.5 MB, installs in ~2 seconds
# or:
pip install aniterm-cli
```

**Or build from source:**
```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .
PATH=/usr/local/cuda/bin:$PATH make all        # builds _core, _audio & _infer_cuda (or `make cpu`)
```

**Play anything:**
```bash
aniterm                                        # open interactive `aniterm>` hub
aniterm demo                                   # stream JJK S2 OP ("SPECIALZ") via YouTube (cached after 1st run)
aniterm video.mp4                              # audio, native UTF-8 subtitles & perceptual diff ON
aniterm ./episodes/ --loop                     # play a folder or .m3u playlist (< / > prev/next)
aniterm -c                                     # resume right where you left off
aniterm "https://www.youtube.com/watch?v=..."  # any YouTube / web URL (yt-dlp included)
aniterm export clip.mp4 -s 10 -d 8 -o out.mp4 --split   # shareable MP4, GIF, or .cast
aniterm update                                 # check PyPI & upgrade via your install method (`--check` to check only; alias `upgrade`)
```

Pasting Windows paths (`"C:\Users\...\video.mp4"`), `file://` URIs, or dragging and dropping files works seamlessly on both Windows and WSL2. The `aniterm>` hub shows a passive 24h update notice when a newer PyPI release is out (opt out with `ANITERM_NO_UPDATE_CHECK=1`).

**Always Cinema Mode (`288×81`, 6pt `Cascadia Mono`, 739 stock glyphs, 1080p):** Whenever you run `aniterm demo` or play a video from a regular 10–12pt tab, `aniterm` automatically opens a maximized pitch-black (`#000000`) 6pt Cinema Window (auto-installing its Windows Terminal fragment on Windows/WSL2, or launching Ghostty / Kitty / WezTerm / Alacritty with 6pt overrides on macOS/Linux) so playback always looks razor-sharp out of the box. Run `aniterm doctor` to inspect your setup, or `aniterm setup` for manual font snippets.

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

*(Add `--mouse` for click-to-scrub on the bottom bar and scroll-wheel seeking, or configure `~/.config/aniterm/config.toml` for persistent audio/HUD defaults.)*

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

**Speed on RTX 4050 Laptop GPU** (`fp16` Tensor-Core CUDA Graphs, interleaved median `[IQR]`, `0.017/255` pixel MAE vs `fp32`)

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

- **Terminal refused low-quality playback or seeing `□` boxes?** `aniterm` enforces sharp `>=160×45` Cinema Mode (6pt `Cascadia Mono ≥ 2404.23`). Use Windows Terminal, Ghostty, Kitty, WezTerm, or Alacritty for automatic Cinema Window launching, or zoom out (`Cmd/Ctrl + -`) with Cascadia Mono installed (`aniterm setup`).
- **YouTube URL fails with HTTP 403 / format error?** Install a JS runtime (`deno` or Node 20+), or pass `--cookies-from-browser chrome`.
- **No sound in WSL2 / SSH?** Audio auto-disables over SSH. Locally, prebuilt Linux/macOS/Windows wheels include the native C `miniaudio` engine (from source: `make cpu` / `make audio`), or install `ffplay`.
- **Low FPS?** Run `aniterm doctor` to confirm the active native backend (`cuda-wmma`, `cpu-accelerate`, or `cpu-avx2`).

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
ffmpeg / yt-dlp cache -> Native C DecoderReader (_core, or Python pipe fallback)
                      -> Native C/CUDA FP16 WMMA Oklab Solver + Warp Bitonic Top-32 (_infer_cuda)
                         or Native C Apple Accelerate AMX / AVX2 / NEON Engine (_core)
                      -> GlyphNetV3 (DWConvGRU + 2x U-Net + nonlinear reranker, CUDA Graphs)
                      -> Native UTF-8 Subtitle & HUD Compositor (row-only dirty invalidation)
                      -> Runtime-AVX2 C ANSI Diff Encoder (_core: 4-state 7m/27m Viterbi DP, REP, ?2026)
                      -> Closed-loop C miniaudio Engine (_audio: CoreAudio / WASAPI / Pulse / ALSA)
```

- **Zero-PyTorch Native Runtime (`_core`, `_infer_cuda`, `_audio`):** Runtime playback uses zero PyTorch, zero NumPy, and zero cuBLAS/cuDNN — just Python stdlib + `ctypes` calling C11/CUDA shared libraries (`~4.5 MB` total install, `<40 ms` startup).
- **CUDA Engine (`csrc/infer_cuda.cu`):** Standalone multi-arch fatbin (`sm_75, 80, 86, 89 + PTX`) combining the 3-term Ozaki FP16 WMMA Oklab least-squares solver (`1.53e-7` max error), warp bitonic Top-32 shortlist (`99.49%` Top-12 recall), and full `GlyphNetV3` forward pass under CUDA Graphs.
- **CPU / Apple Silicon Engine (`csrc/infer_cpu.c`, `csrc/safetensors_v3.h`):** Built-in C `.safetensors` parser, Apple Accelerate AMX BLAS on macOS ARM64, and multi-threaded AVX2/NEON/scalar fallback on Linux & Windows.
- **ANSI & Audio (`csrc/ansi.c`, `csrc/audio.c`):** Runtime-dispatched AVX2 C ANSI diff encoder (`-42.7%` bytes via 4-state Viterbi DP) with single-`writev` synchronized `?2026` subtitle/HUD compositing, paired with a lock-free C SPSC `miniaudio` audio engine for closed-loop hardware A/V sync.
- **Training & Evaluation (`pip install aniterm-cli[train]` / `[eval]`):** `GlyphNetV3` (`370k` params, `aniterm/net.py`, `aniterm/train_v3.py`) is trained in PyTorch in two stages: Stage-1 multi-cell STE (Oklab + Sobel + LPIPS), then Stage-2 lattice RLOO GRPO with a frozen KL anchor to cut static flicker ~2×. Supports zero-retrain runtime glyph subsetting.

### Commands

```bash
aniterm                               # open interactive `aniterm>` hub
aniterm video.mp4                     # play file, folder, playlist, URL, webcam, or `-`
aniterm -c                            # resume last watched video
aniterm demo                          # stream JJK S2 OP ("SPECIALZ") in Cinema Mode
aniterm export clip.mp4 -o out.mp4    # export MP4 / WebM / GIF / .cast / PNG (--split)
aniterm history [--clear]             # view watch-later timestamps
aniterm update [--check]              # check PyPI & upgrade cleanly (alias: `upgrade`)
aniterm doctor [--json]               # native C/CUDA/Accelerate, fonts, glyph tier & ffmpeg check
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
