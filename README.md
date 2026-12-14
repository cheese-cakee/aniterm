<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cheese-cakee/aniterm/main/docs/media/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cheese-cakee/aniterm/main/docs/media/banner-light.svg">
  <img src="https://raw.githubusercontent.com/cheese-cakee/aniterm/main/docs/media/banner-light.svg" alt="aniterm" width="320">
</picture>

Play anime and video in your terminal using pure UTF-8 text and 24-bit ANSI colors.<br>
No Sixel, no Kitty graphics. Native C/CUDA inference, **205 fps** neural render at `288×81` on a laptop RTX 4050.

[![PyPI](https://img.shields.io/pypi/v/aniterm-cli?style=flat-square&color=B01C33)](https://pypi.org/project/aniterm-cli/)
[![Release](https://img.shields.io/github/v/release/cheese-cakee/aniterm?style=flat-square&color=2f363d)](https://github.com/cheese-cakee/aniterm/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/cheese-cakee/aniterm/ci.yml?style=flat-square&label=CI)](https://github.com/cheese-cakee/aniterm/actions/workflows/ci.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-weights-ffd21e?style=flat-square)](https://huggingface.co/cheese-cakee/aniterm)
[![License: MIT](https://img.shields.io/badge/license-MIT-green?style=flat-square)](https://github.com/cheese-cakee/aniterm/blob/main/LICENSE)

<br>

<img src="https://raw.githubusercontent.com/cheese-cakee/aniterm/main/docs/media/sol_demo.gif" alt="aniterm playing Sol Levante (CC BY 4.0) at 288x81" width="760">

<sub>Terminal-rendered adaptation of <i>Sol Levante</i> by Netflix Open Content (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) at 288×81 in stock Cascadia Mono.</sub>

</div>

## Install

```bash
# Try immediately with no local files (requires ffmpeg on PATH)
uvx aniterm-cli demo

# Install globally via uv or pip (requires ffmpeg on PATH)
uv tool install aniterm-cli
# or: pip install aniterm-cli

# Linux / WSL2 / macOS one-liner (installs uv & ffmpeg if missing)
curl -LsSf https://raw.githubusercontent.com/cheese-cakee/aniterm/main/install.sh | sh
```

Native **Windows PowerShell**:

```powershell
winget install Gyan.FFmpeg
irm https://astral.sh/uv/install.ps1 | iex
uv tool install aniterm-cli
```

**Requirements:** Python 3.12+, `ffmpeg`/`ffprobe` on `PATH` for video and YouTube, and **Windows Terminal, Ghostty, Kitty, WezTerm, or Alacritty** for automatic Cinema Mode (or another 24-bit truecolor terminal zoomed to `>=160×45` with `Cascadia Mono >= 2404.23`, e.g. `brew install --cask font-cascadia-mono` on macOS).

**Footprint:** Installs **4 packages** (`aniterm-cli`, `yt-dlp`, `wcwidth`, `pysubs2`) with no PyTorch, NumPy, or Pillow (`~3 MB` Linux/Windows CUDA wheel, `~0.4 MB` macOS arm64, `~19 MB` unpacked). The `1.72 MiB` `.safetensors` weights download automatically on first run with SHA-256 verification.

## Quickstart

```bash
aniterm                                         # open interactive `aniterm>` hub
aniterm demo                                    # stream JJK S2 OP ("SPECIALZ") in Cinema Mode
aniterm video.mp4                               # audio, UTF-8 subtitles & perceptual diff on
aniterm "https://youtu.be/..."                  # direct 1080p YouTube streaming (~3.6-4.9s start)
aniterm ./episodes/ --loop                      # folder or .m3u playlist (< / > prev/next)
aniterm -c                                      # resume last local file or YouTube URL
aniterm export clip.mp4 -s 10 -d 8 -o out.mp4 --split
aniterm update                                  # check PyPI & upgrade (alias: upgrade)
```

Use with [`ani-cli`](https://github.com/pystardust/ani-cli) (aniterm bundles no site scrapers):

```bash
ANI_CLI_PLAYER=aniterm-mpv ANI_CLI_NO_DETACH=1 ani-cli
```

### What works out of the box

- **Always-Cinema 6pt Window:** Playing a video or running `aniterm demo` from a regular 10–12pt tab automatically spawns a maximized pitch-black 6pt window on Windows Terminal, Ghostty, Kitty, WezTerm, or Alacritty (`160×45` min, `288×81` target).
- **Interactive `aniterm>` hub:** Paste or drag-and-drop Windows, PowerShell, `file://`, or WSL paths. Shortcuts: `[c]` resume (local files & YouTube), `[d]` demo, `[1..5]` local videos, `version`, `update`.
- **Fast 1080p YouTube streaming:** Streams 1080p YouTube links directly without waiting for a full download, with automatic local cache fallback when needed. Pass `--cookies-from-browser chrome` only for age-gated or rate-limited links.
- **Built-in updates:** `aniterm update` (`--check`, `--dry-run`, `--yes`) detects `uv tool`, `pipx`, `pip`, and editable installs. The hub shows a passive 24h notice when a newer PyPI release is out and never auto-installs.

## Platform Support

| Platform | Runtime Engine | Notes |
|---|---|---|
| **Linux x86_64 & Windows x64 (NVIDIA)** | Prebuilt CUDA fatbin (`sm_61/75/80/86/89 + compute_89 PTX`, static `cudart`) | Driver only (no CUDA Toolkit). RTX 20xx+ uses FP16 WMMA Tensor Cores (`cuda-wmma`); GTX 10xx/16xx falls back to SIMT FP32 (`cuda-simt`). |
| **macOS Apple Silicon (`arm64`)** | Native C + Apple Accelerate AMX (`cpu-accelerate`) + CoreAudio (`miniaudio`) | Real-time at `160×45`. Uses CPU AMX, not Metal/MPS. |
| **Linux / Windows CPU-only** | Native C AVX2 / NEON (`cpu-avx2` / `cpu-neon`) | Real-time at `160×45` (~26–59 fps); `288×81` needs a GPU. AMD ROCm / Intel GPUs use the CPU SIMD path. |

**Glyph tiers:** `blocks` (**16**), `sextants` (**76**), `octants` (**306**), `full` (**739** stock Cascadia Mono ≥ 2404.23), and optional `vq1024` (**1,024** custom PUA font `AnitermVQ1024.ttf`).

## Controls

| Key | Action |
|---|---|
| `Space` / `p` / `.` | Pause / resume / step +1 frame |
| `←` / `→` / `↑` / `↓` | Seek ±5 s (`Shift`: ±1 s, `↑`/`↓`: ±60 s) |
| `m` / `9` / `0` / `#` | Mute / volume ±5% / cycle audio tracks |
| `v` / `j` | Toggle / cycle native UTF-8 subtitles |
| `k` / `K` / `+` / `-` | Temporal steadiness (`--keep-bias` ±0.5) / A/V sync ±25 ms |
| `<` / `>` / `l` | Previous / next playlist item / toggle loop |
| `A` / `S` / `i` / `?` | Half-block A/B split / save snapshot / live HUD / keybind help |
| `q` / `Esc` | Quit cleanly and save resume position |

Pass `--mouse` for click-to-scrub and scroll-wheel seeking.

## Quality & Speed

2×2 crop on held-out *Sol Levante* (`160×45`) with 2× zoom insets (terminal-rendered adaptation):

<div align="center">
<img src="https://raw.githubusercontent.com/cheese-cakee/aniterm/main/docs/media/sol_comparison.png" alt="Source vs Chafa vs aniterm v3.2 vs aniterm VQ-1024 on Sol Levante" width="820">
</div>

**Native render latency on RTX 4050 Laptop GPU** (`v0.6.3`, CUDA 12.6, `v3.2` 739 glyphs, `aniterm bench`). Numbers measure neural render latency — live playback paces to the video's native frame rate (e.g., 24 fps).

| Grid | Canvas | Procedural Median | Real Host Frames | VRAM | C ANSI Diff (vs Python) |
|---|---|---:|---:|---:|---:|
| `160×45` | `960×540` | `1.57 ms` (**638 fps**) | `1.85 ms` (**540 fps**) | 12.7 MiB | `0.15 ms` (**163×**) |
| `288×81` (6pt Cinema) | `1728×972` | `4.87 ms` (**205 fps**) | `5.04 ms` (**199 fps**) | 38.8 MiB | `0.50 ms` (**158×**) |
| `580×163` (3pt) | `3480×1956` | `17.66 ms` (**56.6 fps**) | — | 153.7 MiB | `2.17 ms` (**159×**) |
| `160×45` (CPU AVX2) | `960×540` | `17.0 ms` (**58.8 fps**) | `38.9 ms` (**25.7 fps**) | — | — |

**Perceptual quality on held-out *Sol Levante* non-credits frames** (fractional-alpha rendering, `tolerance=2` perceptual ANSI diff):

*`160×45` (384 frames)*

| Model | Font | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | ΔE ↓ | Pop % ↓ | Static Flk % ↓ | KB/f ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1958 | 0.7003 | 0.8609 | 0.01651 | **1.374** | **0.022** | **178.63** |
| `v3.1` | Stock 739α | 0.1865 | 0.7105 | 0.8658 | 0.01623 | 1.926 | 0.057 | 183.25 |
| `v3.2` *(Stage-1 only)* | Stock 739α | 0.1815 | 0.7126 | 0.8651 | 0.01632 | 1.940 | 0.068 | 182.17 |
| **`v3.2` (default)** | Stock 739α | 0.1835 | 0.7115 | 0.8655 | 0.01628 | 1.859 | 0.036 | 181.96 |
| **`vq1024`** *(optional)* | `AnitermVQ1024.ttf` | **0.0932** | **0.7615** | **0.9089** | **0.01329** | 1.740 | 0.037 | 188.65 |

*`288×81` (6pt, 120 frames)*

| Model | Font | LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | ΔE ↓ | Pop % ↓ | Static Flk % ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1436 | 0.7230 | 0.9083 | 0.01181 | **0.915** | 0.002 |
| `v3.1` | Stock 739α | 0.1393 | 0.7323 | 0.9110 | 0.01159 | 1.151 | 0.001 |
| `v3.2` *(Stage-1 only)* | Stock 739α | 0.1368 | 0.7320 | 0.9102 | 0.01167 | 1.157 | **0.000** |
| **`v3.2` (default)** | Stock 739α | 0.1379 | 0.7315 | 0.9105 | 0.01163 | 1.142 | 0.001 |
| **`vq1024`** *(optional)* | `AnitermVQ1024.ttf` | **0.0690** | **0.8152** | **0.9428** | **0.00952** | 1.392 | 0.001 |

## Optional Custom Font (`vq1024`)

`AnitermVQ1024.ttf` maps 1,024 learned `12×6` anime-stroke shapes into `U+E000..U+E3FF`, cutting LPIPS roughly in half while staying pure text:

```bash
aniterm weights download vq1024-font
# Install ~/.cache/aniterm/AnitermVQ1024.ttf
# On WSL2, install it on the Windows host: explorer.exe "$(wslpath -w ~/.cache/aniterm)"
aniterm setup --vq1024 --apply   # Windows Terminal (macOS/Linux: `aniterm setup --vq1024` for snippets)
aniterm video.mp4 --net vq1024
```

## Model Presets

Weights download into `~/.cache/aniterm` from [GitHub Releases](https://github.com/cheese-cakee/aniterm/releases) with [Hugging Face](https://huggingface.co/cheese-cakee/aniterm) as fallback. Adjust live temporal steadiness with `--keep-bias` or `k`/`K`.

| Preset | File | Size | Params | Glyphs |
|---|---|---:|---:|---:|
| `v3.2` *(default)* | `aniterm_v32.safetensors` | 1.72 MiB | 370k | 739 stock Cascadia Mono |
| `vq1024` | `aniterm_vq1024.safetensors` | 1.73 MiB | 345k | 1,024 (`AnitermVQ1024.ttf`) |
| `vq1024-font` | `AnitermVQ1024.ttf` | 822 KiB | — | PUA `U+E000..U+E3FF` |

<details>
<summary><strong>CLI reference, config.toml, architecture &amp; building from source</strong></summary>

### Commands

```bash
aniterm                                       # interactive `aniterm>` hub
aniterm video.mp4                             # play file, folder, playlist, URL, webcam, or `-`
aniterm -c                                    # resume last local video or YouTube URL
aniterm demo                                  # stream JJK S2 OP ("SPECIALZ") in Cinema Mode
aniterm export clip.mp4 -o out.mp4 --split    # export .mp4 / .webm / .gif / .cast / .png / .ans / .sh
aniterm history [--clear] [--json]            # watch-later history
aniterm bench [--net v3.2] [--json]           # GPU + C ANSI latency benchmark table
aniterm doctor [--json] [--no-swatch]         # grouped zero-network environment diagnostics
aniterm weights [list|download|clean|dir]     # manage cached weights & fonts (--json supported)
aniterm setup [--apply] [--vq1024]            # Windows Terminal fragment + Linux/macOS font snippets
aniterm update [--check] [--dry-run] [--yes]  # check PyPI & upgrade (alias: upgrade)
eval "$(aniterm completions bash)"            # completions for bash, zsh, fish, or powershell
```

### Configuration (`~/.config/aniterm/config.toml`) & Environment

```toml
net = "v3.2"             # default preset or local .safetensors path
audio = true             # set false to mute by default
volume = 100             # 0..150
hud = false              # start with live HUD visible
mouse = false            # SGR click-to-scrub & scroll-wheel seek
keep_bias = 0.0          # additive temporal keep bias
av_offset = 0.0          # audio/video offset in ms
max_height = 1080        # YouTube resolution cap (1080..4320, min 1080)
check_updates = true     # passive 24h update notice in hub
# cookies_from_browser = "chrome"
```

- **Update notice opt-out:** Set `ANITERM_NO_UPDATE_CHECK=1`, `NO_UPDATE_NOTIFIER=1`, `CI=1`, or `check_updates = false` in `config.toml`.
- **Windows Terminal Cinema profile:** On Windows/WSL2, aniterm installs its JSON Fragment and atomically syncs `profiles.list` (saving a one-time `.aniterm.bak` backup) whenever `profiles.defaults` overrides font or opacity, using `"8, 2, 8, 2"` padding so maximized Windows 11 borders don't clip the left columns.

### Pipeline & Architecture

```text
ffmpeg / yt-dlp stream -> Native C DecoderReader (_core)
                       -> Native CUDA FP16 WMMA Oklab Solver + Warp Bitonic Top-32 (_infer_cuda)
                          or Native C Apple Accelerate AMX / AVX2 / NEON Engine (_core)
                       -> GlyphNetV3 (DWConvGRU + 2x U-Net + nonlinear reranker, CUDA Graphs)
                       -> Native UTF-8 Subtitle & HUD Compositor (row-only dirty invalidation)
                       -> Runtime-AVX2 C ANSI Diff Encoder (_core: 4-state Viterbi DP, REP, ?2026)
                       -> Lock-free C miniaudio Engine (_audio: CoreAudio / WASAPI / Pulse / ALSA)
```

- **CUDA (`csrc/infer_cuda.cu`):** Multi-arch fatbin (`sm_61, 75, 80, 86, 89 + compute_89 PTX`) fusing a single-pass FP16 WMMA Oklab solver (FP32 accumulation), warp bitonic Top-32 shortlist, and `GlyphNetV3` forward pass under CUDA Graphs.
- **CPU / Apple Silicon (`csrc/infer_cpu.c`, `csrc/safetensors_v3.h`):** Built-in C `.safetensors` reader, Apple Accelerate AMX BLAS on macOS arm64, and multi-threaded AVX2/NEON/scalar kernels on Linux and Windows.
- **ANSI & Audio (`csrc/ansi.c`, `csrc/audio.c`):** Runtime-AVX2 ANSI diff writer (`-42.7%` bytes via 4-state `7m`/`27m` Viterbi DP) with single-`writev` `?2026` synchronized subtitle/HUD overlays and closed-loop `miniaudio` A/V pacing.
- **Training:** `GlyphNetV3` (`aniterm/net.py`, `aniterm/train_v3.py`) is trained in PyTorch in two stages — Stage-1 discrete `(3,5)`-lattice counterfactual distillation + uint8 QAT-STE color refinement (Oklab + Scharr edge + VGG perceptual loss; AlexNet held out), then Stage-2 lattice RLOO GRPO with a frozen KL anchor to cut static flicker ~2× — and supports zero-retrain runtime glyph subsetting.

### Building from source & training

```bash
git clone https://github.com/cheese-cakee/aniterm.git && cd aniterm
pip install -e .                                # runtime editable install (or `pip install -e ".[train]"`)
PATH=/usr/local/cuda/bin:$PATH make all         # builds _core, _audio & _infer_cuda (or `make cpu`)
```

</details>

## Troubleshooting

- **Refused playback or `□` boxes:** Cinema Mode requires `>=160×45` and `Cascadia Mono >= 2404.23`. Use Windows Terminal, Ghostty, Kitty, WezTerm, or Alacritty for auto-launch, or zoom out (`Cmd/Ctrl + -`) and run `aniterm setup`.
- **YouTube age-gate or rate-limit:** Pass `--cookies-from-browser chrome` (or `firefox`/`edge`), or run `aniterm doctor` to verify `yt-dlp` and a JS runtime (`deno`/`node`).
- **No sound locally:** Audio auto-mutes over SSH; locally, prebuilt wheels ship `_audio` (`miniaudio`), or install `ffplay` as fallback.
- **Unexpected backend or slow FPS:** Run `aniterm doctor` to check the active engine (`cuda-wmma`, `cuda-simt`, `cpu-accelerate`, `cpu-avx2`).

## License & Attributions

MIT ([`LICENSE`](https://github.com/cheese-cakee/aniterm/blob/main/LICENSE)).

- README demo GIF, comparison PNG, and benchmark media use [*Sol Levante*](https://opencontent.netflix.com/) by Netflix Open Content (Production I.G.) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All displayed GIFs and PNGs are terminal-rendered adaptations of the original footage.
- `aniterm demo` streams the official TOHO animation YouTube upload of *Jujutsu Kaisen* S2 OP ("SPECIALZ") at runtime via `yt-dlp` (with an offline `--synthetic` fallback); no copyrighted media is hosted or bundled in this repository or its wheels.
- Released model weights are trained exclusively on public CC-BY footage: *Sol Levante* (CC BY 4.0) and Blender Studio Open Movies (*Hero*, *Wing It!*, *Charge*, *Sprite Fright*, *Spring*, *Sintel*, CC BY 3.0/4.0 via `video.blender.org`).
- `aniterm/mosaic_masks.npz` stores precomputed raster coverage arrays derived from Microsoft Cascadia Mono (SIL OFL 1.1; the font binary is not bundled).
- `csrc/third_party/miniaudio.h` by David Reid (`mackron/miniaudio`) is dual-licensed MIT-0 / Public Domain.
