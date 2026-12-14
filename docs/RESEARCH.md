# aniterm: Technical Report

**Neural Discrete Terminal Video Rendering via Counterfactual Lattice Distillation, Strided RLOO GRPO, Learned Fractional-Alpha Fonts, and Zero-PyTorch CUDA WMMA / C Viterbi Systems**

*Evaluation JSON: [`docs/eval_v32_unified.json`](./eval_v32_unified.json) · Release `v0.6.3` · MIT License*

---

## 1. Abstract

Rendering continuous video as pure UTF-8 text with 24-bit ANSI colors couples four constraints: non-differentiable discrete glyph selection, closed-loop temporal flicker under quantized wire diffing, horizontal row-coupled bandwidth attribution, and sub-5 ms execution without PyTorch or vendor BLAS/DNN libraries. `aniterm` (`v0.6.3`) addresses all four:

1. **Counterfactual Lattice Distillation & Anti-Goodhart Loss** ([`aniterm/train_v3.py`](../aniterm/train_v3.py), [`aniterm/net.py`](../aniterm/net.py)): replaces linearized STE (which suffered Taylor overshoot) with exact discrete counterfactuals on a strided $(3,5)$ lattice distilled via Boltzmann oracle KL ($\tau=0.02$), paired with edge-weighted Oklab/Scharr/VGG anti-Goodhart regularization and `uint8` QAT-STE color refinement.
2. **Strided $(3,5)$ Lattice RLOO GRPO** ([`aniterm/train_v3.py`](../aniterm/train_v3.py)): non-interfering $1/15$-cell spatial rollouts isolate disjoint $3\times 5$ Voronoi perceptual patches and closed-loop C-snapped `prev_shown` state via `ansi_diff_batch` (with optional $[c-1,c+1]$ wire-cost RL via `--fixed-lambda > 0`; shipped `v3.2` ran `--no-film --fixed-lambda 0.0` to preserve sharpness) under a frozen Stage-1 KL anchor ($\beta=0.25$), cutting `160×45` static flicker by `-47.1%` (`0.068% -> 0.036%`).
3. **Learned Font Co-Design (`VQ-1024α`)** ([`tools/build_vq_font.py`](../tools/build_vq_font.py)): controlled ceiling ablations show `83.1%` of the leap over stock Unicode comes from fractional alpha coverage, yielding an analytical area-exact TrueType codebook (`AnitermVQ1024.ttf`, RMSE `0.001715`) that halves held-out AlexNet LPIPS (`0.1835 -> 0.0932` at `160×45`; `0.1379 -> 0.0690` at `288×81`).
4. **Zero-PyTorch CUDA WMMA & C Viterbi Runtime** ([`csrc/`](../csrc/infer_cuda.cu), `13,661` LOC): standalone FP16 WMMA Tensor Core kernels, 2-phase CUDA Graphs with 3-phase VRAM aliasing (`12.7`–`38.8 MiB`), and a runtime-AVX2 4-state `7m`/`27m` Viterbi ANSI encoder (`-42.7%` wire bytes at `580×163`, `-38.4%` at `288×81`), running `1.50x`–`1.77x` faster host-to-host (`1.79x`–`1.90x` pinned-slot) than PyTorch `GraphRenderer` at `<=0.0101/255` FP32 pixel MAE.

---

## 2. Problem Formulation & Evaluation Protocol

Given RGB frames $\{I_t\}_{t=1}^{T}$ of size $(12R)\times(6C)$ partitioned into $R\times C$ cells ($12\times 6$ px each), the policy outputs per cell $(r,c)$ a discrete glyph $g_t(r,c)\in\mathcal{V}$ and 8-bit colors $\mathrm{fg}_t,\mathrm{bg}_t\in\{0,\dots,255\}^3$. Here $|\mathcal{V}|=739$ for stock Unicode 16 `Cascadia Mono` (single-width `wcwidth == 1` only; wide/combining codepoints excluded by [`tests/test_glyphs.py`](../tests/test_glyphs.py)) or $|\mathcal{V}|=1{,}024$ for `AnitermVQ1024.ttf`. Using precomputed fractional coverage masks $M_g\in[0,1]^{12\times 6}$, cell pixels render as:

$$\hat{I}_t(r,c) = M_{g_t(r,c)} \odot \mathrm{fg}_t(r,c) + \bigl(1 - M_{g_t(r,c)}\bigr) \odot \mathrm{bg}_t(r,c).$$

Emitted cells then pass through a stateful ANSI diff encoder (`tolerance=2`, redmean): cells within tolerance of previously displayed state $\tilde{s}_{t-1}$ are skipped, coupling policy actions across frames. The system jointly trades off perceptual fidelity, temporal stability (`Pop %`, `Static Flk %`, `Fast Lag`), and wire bandwidth (`KB/f`).

**Why glyph-index parity is ill-posed.** On flat cells ($\mathrm{fg}\approx\mathrm{bg}$), every glyph renders identically; arbitrary tie-breaking makes glyph-index agreement meaningless. All parity and quality metrics therefore evaluate rendered RGB pixels after the closed-loop C ANSI diff encoder (`tolerance=2`).

**Strict public holdouts.** All training and evaluation use public CC-BY footage plus procedural anime ([`aniterm/data.py`](../aniterm/data.py)); all evaluations measure terminal-rendered adaptations of non-credits frames:
- **Frame split & attribution:** On [*Sol Levante*](https://opencontent.netflix.com/) by Netflix Open Content (Production I.G.) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), opening black and closing credits are excluded via `ANIMATION = (312, 4416)`; interior block `HELD_OUT = (2054, 2466)` (`412` frames, `17 s`) is excluded from training, K-Means clustering, and tuning. *Caveat:* `HELD_OUT` is a same-film temporal holdout whose remaining frames appear in training and fit the `vq1024` codebook; flat-graphic out-of-distribution behavior and cross-title holdout evaluation remain open follow-ups.
- **Metric holdout:** AlexNet LPIPS is never in any training loss (Stage 1 uses VGG `slice1..3` only); held-out AlexNet acts as an independent Goodhart detector alongside Edge F1, SSIM, and Oklab $\Delta E$.
- **Corpus:** 75% CC-BY clips (*Sol Levante* excluding `HELD_OUT` + Blender Studio Open Movies *Hero*, *Wing It!*, *Charge*, *Sprite Fright*, *Spring*, *Sintel*, CC BY 3.0/4.0) and 25% zero-disk GPU procedural cel-shaded anime.

---

## 3. Stage 1 — Counterfactual Lattice Distillation, Anti-Goodhart Loss & Architecture

### 3.1 `GlyphNetV3` Architecture

[`GlyphNetV3`](../aniterm/net.py) (`370,430` params for `v3.2`; `344,606` for `vq1024`) takes cell-aligned inputs and Top-32 Oklab least-squares candidates from the closed-form solver:

- **Encoder & U-Net:** Octant-aligned strided $12\times 6$ `pixel_enc` feeds `pre_depth=1` `ConvNeXtV2Block` (`width=64`), a $2\times$-downsampled bottleneck (`unet_width=96`, `unet_depth=4`), and `post_depth=1` (`width=64`).
- **Recurrence:** `Flow2x` motion warping with a scene-cut gate aligns $h_{t-1}$ into `DWConvGRU(96)`, cutting recurrence FLOPs `8x` vs. `v2`'s dense ConvGRU (`64.1%` of `v2` FLOPs) for `1.65x`–`2.06x` faster inference.
- **Shortlist & bounded heads:** A nonlinear 32-d `SiLU` shortlist reranker (`use_rerank=True` on `v3.2`) scores Top-32 candidates; `keep_head`/`hold_head` control persistence; `colour_mlp` applies bounded Oklab deltas (`OKLAB_DL_MAX_V3 = 0.09`, `OKLAB_DAB_MAX_V3 = 0.055`). Shipped weights set `use_film=False` (live steadiness via `--keep-bias`).

### 3.2 Perceptual Goodharting Postmortem

Unscaled VGG-only optimization drove training VGG down (`0.4191 -> 0.2496`) while wrecking every held-out metric via adversarial color noise: AlexNet LPIPS regressed `0.1937 -> 0.3393`, Edge F1 fell `0.6995 -> 0.5401`, SSIM dropped `0.8564 -> 0.7854`, and Oklab $\Delta E$ worsened `0.01665 -> 0.03926`.

`anti_goodhart_loss_map` ([`aniterm/train_v3.py`](../aniterm/train_v3.py)) fixes this with pixel Oklab Charbonnier, $(4,2)$-blur Oklab, edge-weighted Scharr Oklab-$L$ ($1 + 3\|\nabla L\|$), and bounded VGG `slice1..3`:

$$\mathcal{L}_{\mathrm{col}} = 10\,\mathcal{L}_{\mathrm{pix}} + 2\,\mathcal{L}_{\mathrm{blur}} + 4\,\mathcal{L}_{\mathrm{ink}} + 0.5\,\mathcal{L}_{\mathrm{vgg}}, \qquad \mathcal{L}_{\mathrm{cand}} = 4\,\mathcal{L}_{\mathrm{pix}} + 2\,\mathcal{L}_{\mathrm{blur}} + 6\,\mathcal{L}_{\mathrm{ink}} + 2\,\mathcal{L}_{\mathrm{vgg}}.$$

### 3.3 Discrete STE Taylor Overshoot to Boltzmann Oracle KL

Linearized soft-mask STE ($y_{\mathrm{soft}} \cdot r_k$) regressed *Sol Levante* val LPIPS `0.1907 -> 0.2268`: blending two masks yields a smoother phantom with lower convex loss than any discrete glyph.

Stage 1 replaces soft STE with **exact discrete counterfactuals on a strided $(3,5)$ spatial lattice** ([`aniterm/train_v3.py`](../aniterm/train_v3.py)). One active cell per disjoint $3\times 5$ tile ($1/15$ cells, $36\times 30$ px spacing) is swapped across all $K$ structured candidates (`top-(K-4)` = `top-8` Oklab RMSE + `2` probes + ink + `prev_glyph` for `K=12, use_rerank=False`; `top-(K-2)` = `top-14` + ink + `prev_glyph`, no probes, for `K=16, use_rerank=True`) and scored over its disjoint Voronoi patch (`avg_pool2d(..., (3,5)) * 15`), yielding exact losses $\ell_k$. Logits are distilled via Boltzmann oracle KL:

$$q_{\mathrm{oracle}}(k) = \operatorname{softmax}_k(-\ell_k / \tau), \qquad \mathcal{L}_{\mathrm{glyph}} = \mathrm{KL}(q_{\mathrm{oracle}} \| p_{\mathrm{cand}}), \quad \tau = 0.02.$$

Boltzmann KL gives `7.4x` stronger spatial and `9.4x` stronger trunk gradients than expected regret. It pairs with a shift-invariant out-of-shortlist guard (`oos_weight=0.5`), pathwise `uint8` QAT-STE color refinement, TBPTT ($T=8$), and explicit-tensor gradient checkpointing (`cur`, `prev_glyph`, `age`, `lam`; `cos > 0.999` CUDA grad parity in [`tests/test_v3.py`](../tests/test_v3.py)).

---

## 4. Stage 2 — Strided $(3,5)$ Lattice RLOO GRPO & Exact C Wire-Cost Credit Assignment

### 4.1 Why Dense Sampling Fails

Independent dense cell sampling places $\sim 20$ random neighbors inside VGG `slice1..3`'s $\sim 40\times 40$ px receptive field, dropping RLOO SNR to $< 1/\sqrt{20} \approx 0.22$ at $G=4$, while corrupting horizontal row-coupled 4-state Viterbi DP + `REP` byte attribution in `csrc/ansi.c`.

### 4.2 Strided $(3,5)$ Lattice Rollouts

Stage 2 ([`aniterm/train_v3.py`](../aniterm/train_v3.py)) samples stochastic actions only on a randomly offset $(3,5)$ lattice ($1/15$ active cells, $36\times 30$ px spacing, $>15\times$ variance reduction), holding the other $14/15$ cells deterministic:
- Disjoint $3\times 5$ Voronoi perceptual rewards (`avg_pool2d(..., (3,5)) * 15.0`).
- Exact C ANSI diff via `ansi_diff_batch`: feeds back closed-loop C-snapped `prev_shown` state and exact pop penalties, and optionally pools exact per-cell wire bytes over disjoint $[c-1,c+1]$ horizontal neighborhoods (`avg_pool2d(..., (1,3)) * 3.0`) when `--fixed-lambda > 0` or `--film-lambda` is enabled.
- Shipped `v3.2` (`net_250.pt`) trained with **`--no-film --fixed-lambda 0.0`** (so `ansi_diff_batch` drove closed-loop C-snapped `prev_shown` state and pop reward; wire-cost RL with FiLM $\lambda > 0$ was left off because it degraded sharpness), paired with frozen Stage-1 KL anchor ($\beta=0.25$), `colour_anchor=0.25`, and stale-hold guard $4\cdot\mathrm{ReLU}(\Delta - 8/255)$.

### 4.3 RL Stability & Reward-Hacking Postmortems

- **KL-free collapse:** Without KL, `pop_reward=0.3` peaked at step 1k (`Pop = 0.679%`) then collapsed by 3k (`1.983%`); `pop_reward=1.0` froze completely (`0.003%`, `4.7x` pixel loss).
- **`pop_reward >= 0.5` divergence with KL:** Closed-loop `prev_shown` feedback diverged even with KL (`Pop = 5.63%` at $\beta=0.02$; `12.75%` at $\beta=0.20$). Stable regime: `pop_reward` in `[0.30, 0.35]`, $\beta\in[0.20, 0.25]$.
- **`-56%` byte-surrogate bias:** A GPU byte heuristic underestimated real wire bytes by `56%` because it omitted `tolerance=2` colour snapping and held-colour drift; calling exact C `ansi_diff_batch` eliminated this mismatch while also capturing v3 `7m`/`27m` and `REP` transitions.
- **Glyph-only rate penalty mismatch:** Penalizing only glyph changes cut bytes `-1.4%` while hurting F1 because 24-bit color drift drove most non-skipped cells; solved via a per-cell Bernoulli `hold_head` (freezing glyph + `fg`/`bg` jointly for `0 B`) alongside `colour_anchor=0.25`.
- **Stage-2 `v3.2` (`net_250.pt`, `--no-film --fixed-lambda 0.0 --pop-reward 0.35 --kl 0.25 --colour-anchor 0.25`):** Cuts `160×45` static flicker `-47.1%` (`0.068% -> 0.036%`) and `Pop %` (`1.940% -> 1.859%`).

---

## 5. Representation Ceiling & Learned Font Co-Design (`VQ-1024α`)

Controlled 8-frame non-neural closed-form `exact_oklab` oracle ablations on *Sol Levante* `160×45` (pre-diff) isolate alphabet limits from neural capacity:

| Representation | Held-Out AlexNet LPIPS ↓ | Share of Gap to Continuous Oracle |
|---|---:|---:|
| Stock Unicode `414α` (`exact_oklab`) | 0.1937 | baseline |
| Stock Unicode `743α` (`exact_oklab`, pre-wide-strip) | 0.1863 (`-0.0074`) | 4.2% |
| Learned binary codebook (`vq_1024_binary`) | 0.1758 | 10.2% |
| **Learned fractional-alpha codebook (`vq_1024_alpha`)** | **0.0876** | **60.2%** (`83.1%` of leap from alpha) |
| Continuous 2-color per-cell oracle ($M\in[0,1]^{12\times 6}$) | 0.0174 | 100.0% |

Expanding stock Unicode from `414` to `743` glyphs gained only `-0.0074` LPIPS (4 `wcwidth == 2` wide emoji squares `U+25FD/25FE/2B1B/2B1C` were later stripped from the shipped `739`-glyph stock set for terminal grid alignment safety), and binary `vq_1024` hit `0.1758`, whereas fractional anti-aliased alpha reached `0.0876` — $(0.1758 - 0.0876)/(0.1937 - 0.0876) = \mathbf{83.1\%}$ of the perceptual leap over stock Unicode. The `VQ-1024α` pipeline spans three steps: (1) polarity-invariant K-Means++ ($M \equiv 1-M$) on `220k` sqrt-energy-weighted samples drawn from `623,372` non-flat `ANIMATION` cells (excluding `HELD_OUT`) to fit the codebook; (2) analytical area-exact TrueType contour synthesis in [`tools/build_vq_font.py`](../tools/build_vq_font.py) producing `AnitermVQ1024.ttf` (`822 KiB`, PUA `U+E000..U+E3FF`, `hmtx.lsb = xMin`, `gasp = 0x000A`, coverage **RMSE `0.001715`**); and (3) rank-32 SVD `mask_basis` (`99.81%` mask energy) inside `GlyphNetV3` ([`aniterm/net.py`](../aniterm/net.py)).

`vq1024` halves held-out LPIPS (`0.1835 -> 0.0932` at `160×45`; `0.1379 -> 0.0690` at `288×81`, F1 `0.8152`, SSIM `0.9428`), trading off a custom PUA font, `+3.7%`–`7.0%` KB/f, and higher `288×81` `Fast Lag` (`1.4885 -> 1.9141`).

---

## 6. Zero-PyTorch Inference & Wire-Encoding Systems (`csrc/`, 13,661 LOC)

Replacing PyTorch cut runtime packaging from `35` packages (`~2.5 GB`) to `4` packages (`19.4 MB` unpacked; `~3 MiB` CUDA wheel) with zero runtime PyTorch, NumPy, cuBLAS, or cuDNN.

- **Custom FP16 WMMA CUDA Engine** ([`csrc/infer_cuda_kernels.cuh`](../csrc/infer_cuda_kernels.cuh), [`csrc/infer_cuda.cu`](../csrc/infer_cuda.cu)): Fused `16×16×16` FP16 WMMA GEMMs (`BM=64, BK=32`, `+8` SMEM skew, 5 fused A-loaders including vectorized `AK_A_IM2COL_3X3`, 7 fused FP32 epilogues); single-pass FP16 WMMA Oklab solver (FP32 accum) + 2-per-64-bucket `128 -> 32` warp bitonic merge (`100.0%` Top-1, `99.49%` Top-12 recall); streaming SIMT fallback for `sm_61` and non-TC `sm_75` (word-bounded `T4` guard); 2-phase ping-pong CUDA Graphs over 3-phase disjoint VRAM aliasing (`12.7 / 38.8 / 153.7 MiB`); zero-recapture `AnitermDevParams`; compressed static-`cudart` fatbin (`sm_61..89 + compute_89 PTX`). On RTX 4050 Laptop GPU vs. PyTorch `GraphRenderer` (`2.79 ms` at `160×45`; `8.91 ms` at `288×81`), native CUDA runs **`1.79x`** faster pinned-slot (`1.55 ms` `render_slot`) / **`1.50x`** host-to-host (`1.85 ms` `render_host`, IQR `1.80`–`1.97 ms`; **`0.0101/255`** max pixel MAE) at `160×45`, and **`1.90x`** pinned-slot (`4.69 ms`) / **`1.77x`** host-to-host (`5.04 ms`, IQR `4.93`–`5.16 ms`; **`0.0079/255`** MAE, [`tests/test_native_infer.py`](../tests/test_native_infer.py)) at `288×81`.
- **Pruned 4-State Viterbi ANSI Encoder** ([`csrc/ansi.c`](../csrc/ansi.c)): Runtime-dispatched AVX2/NEON $L_\infty$ pre-scan + row-coupled 4-state `7m`/`27m` Viterbi DP + ECMA-48 `REP` + single-`writev` `?2026` cuts wire bytes **`-42.7%`** at `580×163` (`tol=2`, 24 fps: `16.49 -> 9.45 MB/s`; `-38.4%` at `288×81`) with byte-exact oracle parity verified by a 36-case ECMA-48 replay fuzzer ([`tests/test_ansi.py`](../tests/test_ansi.py)).
- **CPU, Loader & Audio:** [`csrc/infer_cpu.c`](../csrc/infer_cpu.c) (`pix_max=0` AVX2 parity, Accelerate AMX, NEON, fork-safe spin-before-sleep pool), [`csrc/safetensors_v3.h`](../csrc/safetensors_v3.h), and [`csrc/audio.c`](../csrc/audio.c) (lock-free SPSC ring + seqlock `CLOCK_MONOTONIC` A/V sync).

---

## 7. Unified Held-Out Evaluation & Systems Benchmarks

Exact metrics from [`docs/eval_v32_unified.json`](./eval_v32_unified.json) on terminal-rendered adaptations of [*Sol Levante*](https://opencontent.netflix.com/) (Netflix Open Content / Production I.G., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) `HELD_OUT = (2054, 2466)` under closed-loop `tolerance=2` perceptual ANSI diffing (strictly held-out AlexNet LPIPS; single best numeric value bolded per column).

### 7.1 `160×45` (384 held-out frames)

| Model | Font | AlexNet LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ | Fast Lag ↓ | KB/f ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1958 | 0.7003 | 0.8609 | 0.01651 | **1.374** | **0.022** | 2.0193 | **178.63** |
| `v3.1` | Stock 739α | 0.1865 | 0.7105 | 0.8658 | 0.01623 | 1.926 | 0.057 | 1.8756 | 183.25 |
| `v3.2` *(Stage-1 distil + QAT-STE)* | Stock 739α | 0.1815 | 0.7126 | 0.8651 | 0.01632 | 1.940 | 0.068 | 1.8883 | 182.17 |
| **`v3.2` (default)** | Stock 739α | 0.1835 | 0.7115 | 0.8655 | 0.01628 | 1.859 | 0.036 | 1.8853 | 181.96 |
| `vq1024` *(optional)* | `AnitermVQ1024.ttf` | **0.0932** | **0.7615** | **0.9089** | **0.01329** | 1.740 | 0.037 | **1.8470** | 188.65 |

*Non-neural anchor (`160×45`):* The 0-parameter closed-form `exact_743` Oklab solver achieves `0.1887` LPIPS, `0.7040` Edge F1, `0.8682` SSIM, and `1.79%` Pop, making `v3.2`'s marginal neural lift (`-0.0052` LPIPS, `+0.0075` Edge F1) explicit.

### 7.2 `288×81` (6 pt Cinema, 120 held-out frames)

| Model | Font | AlexNet LPIPS ↓ | Edge F1 ↑ | SSIM ↑ | Oklab ΔE ↓ | Pop % ↓ | Static Flk % ↓ | Fast Lag ↓ | KB/f ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` | Stock 414α | 0.1436 | 0.7230 | 0.9083 | 0.01181 | **0.915** | 0.002 | 1.5525 | **474.80** |
| `v3.1` | Stock 739α | 0.1393 | 0.7323 | 0.9110 | 0.01159 | 1.151 | 0.001 | **1.4763** | 485.56 |
| `v3.2` *(Stage-1 distil + QAT-STE)* | Stock 739α | 0.1368 | 0.7320 | 0.9102 | 0.01167 | 1.157 | **0.000** | 1.4970 | 481.00 |
| **`v3.2` (default)** | Stock 739α | 0.1379 | 0.7315 | 0.9105 | 0.01163 | 1.142 | 0.001 | 1.4885 | 481.88 |
| `vq1024` *(optional)* | `AnitermVQ1024.ttf` | **0.0690** | **0.8152** | **0.9428** | **0.00952** | 1.392 | 0.001 | 1.9141 | 515.75 |

**Pareto tradeoffs:** `v3.1` and `v3.2 Stage-1` beat `v2` on spatial fidelity and `Fast Lag` at higher `160×45` static flicker (`0.022% -> 0.068%`); `v3.2 Stage-2` RL recovers roughly half that flicker (`0.068% -> 0.036%`) and reduces `Pop %` for only `+0.0020` LPIPS. `vq1024` halves LPIPS at both grids, trading away stock-font portability, `+3.7%`–`7.0%` bandwidth, and `288×81` `Fast Lag`.

### 7.3 Systems Performance (`v0.6.3`, RTX 4050 Laptop GPU, CUDA 12.6)

| Grid (Canvas) | Backend | Median (IQR) | vs. PyTorch Graph | FP32 Pixel MAE | VRAM | C Viterbi ANSI |
|---|---|---:|---:|---:|---:|---:|
| `160×45` (`960×540`) | CUDA WMMA (procedural bench) | `1.57 ms` (`638 fps`) | — | — | `12.7 MiB` | `0.15 ms` |
| `160×45` (`960×540`) | CUDA WMMA (real `render_host` / `render_slot`) | `1.85 ms` (`1.80`–`1.97`) / `1.55 ms` | **1.50×** host / **1.79×** slot (`2.79 ms` Py) | `0.0101 / 255` | `12.7 MiB` | `0.15 ms` |
| `288×81` (`1728×972`) | CUDA WMMA (procedural bench) | `4.87 ms` (`205 fps`) | — | — | `38.8 MiB` | `0.50 ms` (`-38.4%` B) |
| `288×81` (`1728×972`) | CUDA WMMA (real `render_host` / `render_slot`) | `5.04 ms` (`4.93`–`5.16`) / `4.69 ms` | **1.77×** host / **1.90×** slot (`8.91 ms` Py) | `0.0079 / 255` | `38.8 MiB` | `0.50 ms` (`-38.4%` B) |
| `580×163` (`3480×1956`) | CUDA WMMA (procedural bench) | `17.66 ms` (`56.6 fps`) | — | — | `153.7 MiB` | `2.17 ms` (`-42.7%` B) |
| `160×45` (`960×540`) | CPU AVX2 (`x86_64`, zero GPU) | `17.0 ms` proc / `38.9 ms` real | — | `0` vs. scalar C | — | `0.15 ms` |

*Timing note:* `procedural bench` runs `aniterm bench` (`render_host`) on synthetic frames, `real render_host` includes host-to-pinned copy on *Sol Levante* frames, and `real render_slot` times zero-copy pinned-slot execution directly against PyTorch `GraphRenderer`; CPU AVX2 spreads between `17.0 ms` (procedural) and `38.9 ms` (real frames) due to hold-gating and thread-pool memory traffic.

---

## 8. Unsuccessful Attempts, Honest Bottlenecks & Open Directions

| Failed Attempt | Measured Delta | Mechanism | Fix |
|---|---|---|---|
| Unscaled VGG-only loss | Train VGG `0.4191 -> 0.2496`; val AlexNet `0.1937 -> 0.3393`, F1 `-0.1594` | Adversarial color noise in VGG features | `anti_goodhart_loss_map` + Oklab clamps + held-out AlexNet |
| Linearized `y_soft @ r_k` STE | Val LPIPS `0.1907 -> 0.2268` | Taylor overshoot on convex losses via blended masks | Discrete `(3,5)`-lattice Boltzmann oracle KL ($\tau=0.02$) |
| KL-free RL (`r=0.3` / `1.0`) | `0.679% @ 1k -> 1.983% @ 3k`; `r=1.0` froze (`0.003%` / `4.7x` loss) | Unanchored policy drift / always-keep collapse | Frozen Stage-1 KL anchor (`kl=0.25`) + stale-hold guard |
| `pop_reward >= 0.5` with KL | Pop `5.63%` (`kl=0.02`), `12.75%` (`kl=0.20`) | Closed-loop `prev_shown` error amplification | Cap `pop_reward` at `0.30`–`0.35`, `kl` at `0.20`–`0.25` |
| GPU byte surrogate | `-56%` wire-byte bias | Missing `tolerance=2` colour snapping & held-colour drift (plus `7m`/`27m` + `REP`) | Call exact C `ansi_diff_batch` over `[c-1, c+1]` |
| Glyph-only rate penalty | Bytes `-1.4%`, Edge F1 collapsed | 24-bit color drift drove non-skipped cells | Per-cell Bernoulli `hold_head` (freezes glyph + `fg`/`bg` jointly for `0 B`) + `colour_anchor=0.25` |
| Stock Unicode `414 -> 743` | LPIPS `-0.0074` (`0.1937 -> 0.1863`, `exact_oklab`) | Binary geometry lacks sub-pixel alpha ramps | Fractional-alpha `AnitermVQ1024.ttf` (`-50%` LPIPS) |

**Open bottlenecks:** (1) *Diminishing RL flicker headroom at `288×81`* (Stage-1 static flicker is already `0.000%`–`0.001%`); (2) *`vq1024` lacks `v3.2`'s nonlinear reranker (`use_rerank=True`) and Stage-1/Stage-2 hold steady polish* (despite 1,500 steps of Stage-2 lattice RLOO RL), leaving `288×81` `Fast Lag` higher (`1.9141` vs. `1.4885`); (3) *custom PUA font distribution friction* (`AnitermVQ1024.ttf` requires OS font install); and (4) *macOS GPU gap* (Apple Silicon currently runs `cpu-accelerate` AMX for `160×45`; a Metal port would unlock `288×81` real-time).

---

## 9. Reproducibility

```bash
# 1. Fetch the 6 Blender Studio Open Movies (CC BY 3.0/4.0); decode Sol Levante (Netflix Open Content,
#    CC BY 4.0) alongside them to ~/datasets/aniterm/frames/sol_levante_960x540.rgb
bash tools/download_public_data.sh

# 2. Stage-1 counterfactual lattice distillation (shipped v3.2 config)
python -m aniterm.train_v3 --stage 1 --out runs/v32_s1 \
  --rerank --rerank-dim 32 --no-film --k-cands 16 \
  --cand-pop-weight 2.5 --hold-weight 0.35 --hold-margin 0.001 \
  --steps 3000 --batch 6 --unroll 8 --crop-h 240 --crop-w 240 --lr 3e-4 --seed 1

# 3. Stage-2 strided (3,5) lattice RLOO GRPO (shipped flagship checkpoint: runs/v32_s2/net_250.pt)
python -m aniterm.train_v3 --stage 2 --init runs/v32_s1/best.pt --out runs/v32_s2 \
  --no-film --fixed-lambda 0.0 --hold --pop-reward 0.35 --kl 0.25 --colour-anchor 0.25 \
  --steps 1000 --batch 4 --group 4 --unroll 8 --lr 1e-4 --eval-every 250 --save-every 250 --seed 2

# 4. Native inference & ANSI wire benchmarks (add --compare-torch with `pip install -e ".[train]"`)
aniterm bench --net v3.2 --grid 288x81 --tolerance 2 --perceptual --json
aniterm bench --net v3.2 --grid 288x81 --tolerance 2 --perceptual --compare-torch

# 5. Core parity, gradient, ANSI fuzzer, and glyph suites (474 tests total across `pytest`)
pytest tests/test_native_infer.py tests/test_v3.py tests/test_ansi.py tests/test_glyphs.py -q
```
