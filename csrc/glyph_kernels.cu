/* Fused playback kernels: per-cell glyph features for GlyphNet, and glyph pick + colours + feedback draw.
 * C-style CUDA behind a C ABI (extern "C"), loaded with ctypes. One block per terminal cell; images are
 * uint8 (N, H, W, 3), cells are 12x6 pixels. Callers validate shapes; these functions trust their pointers. */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CELL_H 12
#define CELL_W 6
#define PIXELS (CELL_H * CELL_W)
#define MAX_GLYPHS 512
#define THREADS 128 /* a power of two, for the tree reductions */
#define CELL_VALUES (PIXELS * 3)

static __device__ int in_mask(const int *bits, int g, int p) { return (bits[g * 3 + p / 32] >> (p % 32)) & 1; }

static __device__ int pixel_offset(int n, int row, int col, int p, int H, int W) {
    int y = row * CELL_H + p / CELL_W, x = col * CELL_W + p % CELL_W;
    return ((n * H + y) * W + x) * 3;
}

/* Sum of v over the block's threads, via scratch[THREADS]; every thread gets the result. */
static __device__ float block_sum(float v, float *scratch) {
    scratch[threadIdx.x] = v;
    __syncthreads();
    for (int step = THREADS / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x + step];
        __syncthreads();
    }
    float total = scratch[0];
    __syncthreads();
    return total;
}

static __device__ float block_min(float v, float *scratch) {
    scratch[threadIdx.x] = v;
    __syncthreads();
    for (int step = THREADS / 2; step > 0; step /= 2) {
        if (threadIdx.x < step) scratch[threadIdx.x] = fminf(scratch[threadIdx.x], scratch[threadIdx.x + step]);
        __syncthreads();
    }
    float lowest = scratch[0];
    __syncthreads();
    return lowest;
}

// Squared error per pixel ([0, 1] units) of glyph g drawn with its mean colours, from exact integer sums.
static __device__ float glyph_error(const int (*px)[3], const int *bits, int g, const long long *total, long long energy) {
    long long in[3] = {0, 0, 0};
    int n_in = 0;
    for (int p = 0; p < PIXELS; p++) {
        if (in_mask(bits, g, p)) {
            n_in++;
            for (int k = 0; k < 3; k++) in[k] += px[p][k];
        }
    }
    int n_out = PIXELS - n_in;
    double sse;
    if (n_in == 0 || n_out == 0) {
        long long all = total[0] * total[0] + total[1] * total[1] + total[2] * total[2];
        sse = (double)(energy * PIXELS - all) / PIXELS;
    } else {
        long long in_sq = 0, out_sq = 0;
        for (int k = 0; k < 3; k++) {
            long long out = total[k] - in[k];
            in_sq += in[k] * in[k];
            out_sq += out * out;
        }
        sse = (double)(energy * n_in * n_out - n_out * in_sq - n_in * out_sq) / ((long long)n_in * n_out);
    }
    return (float)(sse / (255.0 * 255.0) / PIXELS);
}

static __global__ void features_kernel(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const int *bits,
                                       int glyphs, float *features, float *relative, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W, features_per_cell = 3 * CELL_VALUES + glyphs;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ int px[PIXELS][3];
    __shared__ float err[MAX_GLYPHS];
    __shared__ float scratch[THREADS];
    __shared__ long long totals[4]; /* channel sums, then total energy */
    float *out = features + (size_t)cell * features_per_cell;

    if (threadIdx.x < 4) totals[threadIdx.x] = 0;
    for (int i = threadIdx.x; i < CELL_VALUES; i += THREADS) {
        int at = pixel_offset(n, row, col, i / 3, H, W) + i % 3;
        px[i / 3][i % 3] = cur[at];
        out[i] = (float)cur[at] / 255.0f * 2.0f - 1.0f;
        out[CELL_VALUES + i] = (float)prev[at] / 255.0f * 2.0f - 1.0f;
        out[2 * CELL_VALUES + i] = (float)shown[at] / 255.0f * 2.0f - 1.0f;
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        for (int p = 0; p < PIXELS; p++) totals[threadIdx.x] += px[p][threadIdx.x];
    } else if (threadIdx.x == 3) {
        for (int p = 0; p < PIXELS; p++)
            for (int k = 0; k < 3; k++) totals[3] += px[p][k] * px[p][k];
    }
    __syncthreads();

    float lowest = 3.4e38f, sum = 0.0f;
    for (int g = threadIdx.x; g < glyphs; g += THREADS) {
        err[g] = glyph_error(px, bits, g, totals, totals[3]);
        lowest = fminf(lowest, err[g]);
        sum += err[g];
    }
    lowest = block_min(lowest, scratch);
    float mean = block_sum(sum, scratch) / glyphs;
    float squares = 0.0f;
    for (int g = threadIdx.x; g < glyphs; g += THREADS) squares += (err[g] - mean) * (err[g] - mean);
    float spread = sqrtf(block_sum(squares, scratch) / (glyphs - 1)); /* unbiased, as torch.std */

    for (int g = threadIdx.x; g < glyphs; g += THREADS) {
        float rel = (err[g] - lowest) / (spread + 1e-4f);
        relative[(size_t)cell * glyphs + g] = rel;
        out[3 * CELL_VALUES + g] = fminf(rel, 10.0f) / 5.0f;
    }
}

/* Whether candidate (value, glyph) beats the current best under torch.argmax's rule: NaN counts as the maximum,
 * and among equals (or NaNs) the lower glyph index wins. glyph MAX_GLYPHS marks "no candidate yet". */
static __device__ int beats(float value, int glyph, float best, int best_glyph) {
    if (glyph >= MAX_GLYPHS) return 0;
    if (best_glyph >= MAX_GLYPHS) return 1;
    int value_nan = isnan(value), best_nan = isnan(best);
    if (value_nan || best_nan) return value_nan && (!best_nan || glyph < best_glyph);
    return value > best || (value == best && glyph < best_glyph);
}

/* The argmax glyph of one cell, torch.argmax's choice: each thread finds the best of its share, then a tree keeps
 * the better of each pair, so it holds even when every logit is -inf or NaN. Called by all threads of the block. */
static __device__ int pick_glyph(const void *head, int head_half, const float *relative, const float *keep,
                                 int64_t kept, int glyphs, float prior_scale, size_t cell, float *best_logit,
                                 int *best_glyph) {
    float top = 0.0f;
    int top_glyph = MAX_GLYPHS;
    for (int g = threadIdx.x; g < glyphs; g += THREADS) {
        size_t at = cell * glyphs + g;
        /* An fp16 head is read as is: converting all of it to fp32 first cost a full extra pass over memory. */
        float h = head_half ? __half2float(((const __half *)head)[at]) : ((const float *)head)[at];
        float logit = h - prior_scale * relative[at];
        if (g == kept) logit += keep[cell]; /* the keep bonus, added after the base logit as net.with_keep does */
        if (beats(logit, g, top, top_glyph)) top = logit, top_glyph = g;
    }
    best_logit[threadIdx.x] = top;
    best_glyph[threadIdx.x] = top_glyph;
    __syncthreads();
    for (int step = THREADS / 2; step > 0; step /= 2) {
        int i = threadIdx.x, j = threadIdx.x + step;
        if (i < step && beats(best_logit[j], best_glyph[j], best_logit[i], best_glyph[i])) {
            best_logit[i] = best_logit[j];
            best_glyph[i] = best_glyph[j];
        }
        __syncthreads();
    }
    return best_glyph[0];
}

static __global__ void pick_kernel(const uint8_t *cur, const void *head, int head_half, const float *colour_head,
                                   const float *relative, const float *keep, const float *hold,
                                   const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                                   const int *bits, int glyphs, float prior_scale, float colour_range,
                                   int64_t *glyph_out, uint8_t *fg_out, uint8_t *bg_out, uint8_t *shown, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ float best_logit[THREADS];
    __shared__ int best_glyph[THREADS];
    __shared__ int sums[2][3], inside_count;
    __shared__ uint8_t colours[2][3];
    int chosen;

    /* A held cell keeps last frame's glyph and colours exactly, so the encoder sends nothing for it. The test is
     * the same for every thread of the block, so every thread reaches the same barriers. */
    if (prev_glyph[cell] >= 0 && hold[cell] > 0.0f) {
        chosen = (int)prev_glyph[cell];
        if (threadIdx.x < 3) {
            colours[0][threadIdx.x] = prev_fg[(size_t)cell * 3 + threadIdx.x];
            colours[1][threadIdx.x] = prev_bg[(size_t)cell * 3 + threadIdx.x];
        }
        __syncthreads();
    } else {
        chosen = pick_glyph(head, head_half, relative, keep, prev_glyph[cell], glyphs, prior_scale, cell, best_logit,
                            best_glyph);
        /* One pixel per thread into integer sums: exact, and order-independent, so the result is deterministic. */
        if (threadIdx.x < 6) sums[threadIdx.x / 3][threadIdx.x % 3] = 0;
        if (threadIdx.x == 0) inside_count = 0;
        __syncthreads();
        for (int p = threadIdx.x; p < PIXELS; p += THREADS) {
            int at = pixel_offset(n, row, col, p, H, W), inside = in_mask(bits, chosen, p);
            if (inside) atomicAdd(&inside_count, 1);
            for (int k = 0; k < 3; k++) atomicAdd(&sums[inside ? 0 : 1][k], cur[at + k]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int n_in = inside_count, n_out = PIXELS - n_in;
            for (int k = 0; k < 3; k++) {
                float fg = n_in ? sums[0][k] / (255.0f * n_in) : sums[1][k] / (255.0f * n_out);
                float bg = n_out ? sums[1][k] / (255.0f * n_out) : fg;
                float shift_fg = tanhf(colour_head[(size_t)cell * 6 + k]) * colour_range;
                float shift_bg = tanhf(colour_head[(size_t)cell * 6 + 3 + k]) * colour_range;
                // Round half to even, matching np.rint on the reference path.
                colours[0][k] = (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(fg + shift_fg, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
                colours[1][k] = (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(bg + shift_bg, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) glyph_out[cell] = chosen;
    if (threadIdx.x < 3) {
        fg_out[(size_t)cell * 3 + threadIdx.x] = colours[0][threadIdx.x];
        bg_out[(size_t)cell * 3 + threadIdx.x] = colours[1][threadIdx.x];
    }
    for (int p = threadIdx.x; p < PIXELS; p += THREADS) {
        int at = pixel_offset(n, row, col, p, H, W);
        const uint8_t *c = colours[in_mask(bits, chosen, p) ? 0 : 1];
        for (int k = 0; k < 3; k++) shown[at + k] = c[k];
    }
}

extern "C" int aniterm_max_glyphs(void) { return MAX_GLYPHS; }

/* Writes features (N, rows, cols, 648 + glyphs) channels-last and relative errors (N, rows, cols, glyphs);
 * returns a cudaError_t. */
extern "C" int aniterm_features(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const int *bits,
                                int glyphs, float *features, float *relative, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue; /* err[] size; std needs 2 */
    int cells = N * (H / CELL_H) * (W / CELL_W);
    features_kernel<<<cells, THREADS, 0, stream>>>(cur, prev, shown, bits, glyphs, features, relative, H, W);
    return (int)cudaGetLastError();
}

/* Writes the glyph (int64), fg and bg (uint8 x3) per cell and the drawn frame. prev_glyph is last frame's glyph
 * per cell (-1 for none): its logit gets that cell's keep bonus, and where hold > 0 the cell keeps prev_glyph,
 * prev_fg and prev_bg exactly. Returns a cudaError_t. */
extern "C" int aniterm_pick(const uint8_t *cur, const void *head, int head_half, const float *colour_head,
                            const float *relative, const float *keep, const float *hold, const int64_t *prev_glyph,
                            const uint8_t *prev_fg, const uint8_t *prev_bg, const int *bits, int glyphs,
                            float prior_scale, float colour_range, int64_t *glyph, uint8_t *fg, uint8_t *bg,
                            uint8_t *shown, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 1 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    pick_kernel<<<cells, THREADS, 0, stream>>>(cur, head, head_half, colour_head, relative, keep, hold, prev_glyph,
                                               prev_fg, prev_bg, bits, glyphs, prior_scale, colour_range, glyph, fg,
                                               bg, shown, H, W);
    return (int)cudaGetLastError();
}
