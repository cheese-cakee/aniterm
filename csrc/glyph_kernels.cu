/* Fused playback kernels: per-cell glyph features for GlyphNet, warp-shuffle glyph pick + colours + feedback draw,
 * Oklab 2x2 alpha-blended pick/render, and GPU shown-frame redraw for closed-loop sync_shown.
 * C-style CUDA behind a C ABI (extern "C"), loaded with ctypes. */

#include <limits.h>
#include <math.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

#define CELL_H 12
#define CELL_W 6
#define PIXELS (CELL_H * CELL_W)
#define MAX_GLYPHS 1024
#define MAX_BASIS_DIM 64
#define TOPK_CANDS 32
#define THREADS 128 /* a power of two, for the tree / warp reductions */
#define CELL_VALUES (PIXELS * 3)

static __device__ __constant__ float c_lin_lut[256] = {
    0.000000000e+00f, 3.035269835e-04f, 6.070539671e-04f, 9.105809506e-04f, 1.214107934e-03f, 1.517634918e-03f, 1.821161901e-03f, 2.124688885e-03f,
    2.428215868e-03f, 2.731742852e-03f, 3.035269835e-03f, 3.346535764e-03f, 3.676507324e-03f, 4.024717018e-03f, 4.391442037e-03f, 4.776953481e-03f,
    5.181516702e-03f, 5.605391624e-03f, 6.048833023e-03f, 6.512090793e-03f, 6.995410187e-03f, 7.499032043e-03f, 8.023192985e-03f, 8.568125618e-03f,
    9.134058702e-03f, 9.721217320e-03f, 1.032982303e-02f, 1.096009401e-02f, 1.161224518e-02f, 1.228648836e-02f, 1.298303234e-02f, 1.370208305e-02f,
    1.444384360e-02f, 1.520851442e-02f, 1.599629337e-02f, 1.680737575e-02f, 1.764195449e-02f, 1.850022013e-02f, 1.938236096e-02f, 2.028856306e-02f,
    2.121901038e-02f, 2.217388479e-02f, 2.315336618e-02f, 2.415763245e-02f, 2.518685963e-02f, 2.624122189e-02f, 2.732089164e-02f, 2.842603950e-02f,
    2.955683444e-02f, 3.071344373e-02f, 3.189603307e-02f, 3.310476657e-02f, 3.433980681e-02f, 3.560131488e-02f, 3.688945040e-02f, 3.820437160e-02f,
    3.954623528e-02f, 4.091519691e-02f, 4.231141062e-02f, 4.373502926e-02f, 4.518620439e-02f, 4.666508634e-02f, 4.817182423e-02f, 4.970656598e-02f,
    5.126945837e-02f, 5.286064702e-02f, 5.448027644e-02f, 5.612849005e-02f, 5.780543019e-02f, 5.951123816e-02f, 6.124605423e-02f, 6.301001765e-02f,
    6.480326669e-02f, 6.662593864e-02f, 6.847816984e-02f, 7.036009570e-02f, 7.227185068e-02f, 7.421356838e-02f, 7.618538148e-02f, 7.818742181e-02f,
    8.021982031e-02f, 8.228270713e-02f, 8.437621154e-02f, 8.650046204e-02f, 8.865558629e-02f, 9.084171118e-02f, 9.305896285e-02f, 9.530746663e-02f,
    9.758734714e-02f, 9.989872825e-02f, 1.022417331e-01f, 1.046164841e-01f, 1.070231030e-01f, 1.094617108e-01f, 1.119324278e-01f, 1.144353738e-01f,
    1.169706678e-01f, 1.195384280e-01f, 1.221387722e-01f, 1.247718176e-01f, 1.274376804e-01f, 1.301364767e-01f, 1.328683216e-01f, 1.356333297e-01f,
    1.384316150e-01f, 1.412632911e-01f, 1.441284709e-01f, 1.470272665e-01f, 1.499597898e-01f, 1.529261520e-01f, 1.559264637e-01f, 1.589608351e-01f,
    1.620293756e-01f, 1.651321945e-01f, 1.682694002e-01f, 1.714411007e-01f, 1.746474037e-01f, 1.778884160e-01f, 1.811642442e-01f, 1.844749945e-01f,
    1.878207723e-01f, 1.912016827e-01f, 1.946178304e-01f, 1.980693196e-01f, 2.015562538e-01f, 2.050787364e-01f, 2.086368701e-01f, 2.122307574e-01f,
    2.158605001e-01f, 2.195261997e-01f, 2.232279573e-01f, 2.269658735e-01f, 2.307400485e-01f, 2.345505822e-01f, 2.383975738e-01f, 2.422811225e-01f,
    2.462013267e-01f, 2.501582847e-01f, 2.541520943e-01f, 2.581828529e-01f, 2.622506575e-01f, 2.663556048e-01f, 2.704977910e-01f, 2.746773121e-01f,
    2.788942635e-01f, 2.831487404e-01f, 2.874408377e-01f, 2.917706498e-01f, 2.961382708e-01f, 3.005437944e-01f, 3.049873141e-01f, 3.094689228e-01f,
    3.139887134e-01f, 3.185467781e-01f, 3.231432091e-01f, 3.277780981e-01f, 3.324515363e-01f, 3.371636150e-01f, 3.419144249e-01f, 3.467040564e-01f,
    3.515325995e-01f, 3.564001441e-01f, 3.613067798e-01f, 3.662525956e-01f, 3.712376805e-01f, 3.762621230e-01f, 3.813260114e-01f, 3.864294338e-01f,
    3.915724777e-01f, 3.967552307e-01f, 4.019777798e-01f, 4.072402119e-01f, 4.125426135e-01f, 4.178850708e-01f, 4.232676700e-01f, 4.286904966e-01f,
    4.341536362e-01f, 4.396571738e-01f, 4.452011945e-01f, 4.507857828e-01f, 4.564110232e-01f, 4.620769997e-01f, 4.677837961e-01f, 4.735314961e-01f,
    4.793201831e-01f, 4.851499401e-01f, 4.910208498e-01f, 4.969329951e-01f, 5.028864580e-01f, 5.088813209e-01f, 5.149176654e-01f, 5.209955732e-01f,
    5.271151257e-01f, 5.332764040e-01f, 5.394794890e-01f, 5.457244614e-01f, 5.520114015e-01f, 5.583403896e-01f, 5.647115057e-01f, 5.711248295e-01f,
    5.775804404e-01f, 5.840784179e-01f, 5.906188409e-01f, 5.972017884e-01f, 6.038273389e-01f, 6.104955708e-01f, 6.172065624e-01f, 6.239603917e-01f,
    6.307571363e-01f, 6.375968740e-01f, 6.444796820e-01f, 6.514056374e-01f, 6.583748173e-01f, 6.653872983e-01f, 6.724431570e-01f, 6.795424696e-01f,
    6.866853124e-01f, 6.938717613e-01f, 7.011018919e-01f, 7.083757799e-01f, 7.156935005e-01f, 7.230551289e-01f, 7.304607401e-01f, 7.379104088e-01f,
    7.454042095e-01f, 7.529422168e-01f, 7.605245047e-01f, 7.681511472e-01f, 7.758222183e-01f, 7.835377915e-01f, 7.912979403e-01f, 7.991027380e-01f,
    8.069522577e-01f, 8.148465722e-01f, 8.227857544e-01f, 8.307698768e-01f, 8.387990117e-01f, 8.468732315e-01f, 8.549926081e-01f, 8.631572135e-01f,
    8.713671192e-01f, 8.796223969e-01f, 8.879231179e-01f, 8.962693534e-01f, 9.046611744e-01f, 9.130986518e-01f, 9.215818563e-01f, 9.301108584e-01f,
    9.386857285e-01f, 9.473065367e-01f, 9.559733532e-01f, 9.646862479e-01f, 9.734452904e-01f, 9.822505503e-01f, 9.911020971e-01f, 1.000000000e+00f
};

static __device__ int in_mask(const int *bits, int g, int p) { return (bits[g * 3 + p / 32] >> (p % 32)) & 1; }

static __device__ int pixel_offset(int n, int row, int col, int p, int H, int W) {
    int y = row * CELL_H + p / CELL_W, x = col * CELL_W + p % CELL_W;
    return ((n * H + y) * W + x) * 3;
}

static __device__ float read_scalar(const void *ptr, int is_half, size_t idx) {
    return is_half ? __half2float(((const __half *)ptr)[idx]) : ((const float *)ptr)[idx];
}

static __device__ int warp_sum_int(int v) {
    for (int step = 16; step > 0; step /= 2) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

static __device__ float warp_sum_float(float v) {
    for (int step = 16; step > 0; step /= 2) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

static __device__ float linear_to_srgb1(float lin) {
    if (lin <= 0.0031308f) return 12.92f * lin;
    return 1.055f * powf(lin, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ float fast_cbrtf(float x) {
    if (x <= 1e-12f) return 0.0f;
    float y = __expf(__logf(x) * 0.3333333432674408f);
    float y3 = y * y * y;
    return y * (y3 + 2.0f * x) * __frcp_rn(2.0f * y3 + x);
}

static __device__ void linear_to_oklab3_fast(float r, float g, float b, float *L_out, float *A_out, float *B_out) {
    float l_ = fast_cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
    float m_ = fast_cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
    float s_ = fast_cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
    *L_out = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    *A_out = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    *B_out = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ void linear_to_oklab3(float r, float g, float b, float *L_out, float *A_out, float *B_out) {
    float l_ = cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
    float m_ = cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
    float s_ = cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
    *L_out = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    *A_out = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    *B_out = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ uint8_t srgb_float_to_u8(float srgb) {
    return (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(srgb, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
}

static __device__ void oklab_to_srgb_u8(float L, float a, float b, uint8_t *out) {
    float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    float lr =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float lg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    float lb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    out[0] = srgb_float_to_u8(linear_to_srgb1(lr));
    out[1] = srgb_float_to_u8(linear_to_srgb1(lg));
    out[2] = srgb_float_to_u8(linear_to_srgb1(lb));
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
        out[i] = __fsub_rn(__fmul_rn((float)cur[at] / 255.0f, 2.0f), 1.0f);
        out[CELL_VALUES + i] = __fsub_rn(__fmul_rn((float)prev[at] / 255.0f, 2.0f), 1.0f);
        out[2 * CELL_VALUES + i] = __fsub_rn(__fmul_rn((float)shown[at] / 255.0f, 2.0f), 1.0f);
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

/* Shared warp-shuffle argmax reduction across THREADS threads -> chosen glyph in SMEM. */
static __device__ int reduce_argmax_glyph(float top, int top_glyph, float *warp_logit, int *warp_glyph,
                                          int *chosen_shared) {
    for (int step = 16; step > 0; step /= 2) {
        float o_top = __shfl_xor_sync(0xffffffff, top, step);
        int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
        if (beats(o_top, o_glyph, top, top_glyph)) {
            top = o_top;
            top_glyph = o_glyph;
        }
    }
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        warp_logit[warp] = top;
        warp_glyph[warp] = top_glyph;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b_top = warp_logit[0];
        int b_glyph = warp_glyph[0];
        for (int w = 1; w < THREADS / 32; w++) {
            if (beats(warp_logit[w], warp_glyph[w], b_top, b_glyph)) {
                b_top = warp_logit[w];
                b_glyph = warp_glyph[w];
            }
        }
        *chosen_shared = b_glyph;
    }
    __syncthreads();
    return *chosen_shared;
}

/* The argmax glyph of one cell via warp-shuffle reduction + 4-warp SMEM combine; exact torch.argmax parity. */
static __device__ int pick_glyph(const void *head, int head_half, const float *relative, const void *keep,
                                 int keep_half, int64_t kept, int glyphs, float prior_scale, size_t cell,
                                 float *warp_logit, int *warp_glyph, int *chosen_shared) {
    float top = 0.0f;
    int top_glyph = MAX_GLYPHS;
    float keep_val = read_scalar(keep, keep_half, cell);
    for (int g = threadIdx.x; g < glyphs; g += THREADS) {
        size_t at = cell * glyphs + g;
        float h = read_scalar(head, head_half, at);
        float logit = h - prior_scale * relative[at];
        if (g == kept) logit += keep_val;
        if (beats(logit, g, top, top_glyph)) top = logit, top_glyph = g;
    }
    return reduce_argmax_glyph(top, top_glyph, warp_logit, warp_glyph, chosen_shared);
}

static __global__ void pick_kernel(const uint8_t *cur, const void *head, int head_half, const void *colour_head,
                                   int colour_half, const float *relative, const void *keep, int keep_half,
                                   const void *hold, int hold_half, const int64_t *prev_glyph, const uint8_t *prev_fg,
                                   const uint8_t *prev_bg, const int *bits, int glyphs, float prior_scale,
                                   float colour_range, int64_t *glyph_out, uint8_t *fg_out, uint8_t *bg_out,
                                   uint8_t *shown, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ float warp_logit[THREADS / 32];
    __shared__ int warp_glyph[THREADS / 32];
    __shared__ int chosen_shared;
    __shared__ int warp_sums[3][7];
    __shared__ uint8_t colours[2][3];
    int chosen;

    if (prev_glyph[cell] >= 0 && prev_glyph[cell] < glyphs && read_scalar(hold, hold_half, cell) > 0.0f) {
        chosen = (int)prev_glyph[cell];
        if (threadIdx.x < 3) {
            colours[0][threadIdx.x] = prev_fg[(size_t)cell * 3 + threadIdx.x];
            colours[1][threadIdx.x] = prev_bg[(size_t)cell * 3 + threadIdx.x];
        }
        __syncthreads();
    } else {
        chosen = pick_glyph(head, head_half, relative, keep, keep_half, prev_glyph[cell], glyphs, prior_scale, cell,
                            warp_logit, warp_glyph, &chosen_shared);
        /* Warp-shuffle colour accumulation across the 3 warps covering 72 pixels (zero SMEM atomics). */
        int fg_cnt = 0, fg_r = 0, fg_g = 0, fg_b = 0, bg_r = 0, bg_g = 0, bg_b = 0;
        if (threadIdx.x < PIXELS) {
            int at = pixel_offset(n, row, col, threadIdx.x, H, W);
            int inside = in_mask(bits, chosen, threadIdx.x);
            int r = cur[at], g = cur[at + 1], b = cur[at + 2];
            if (inside) {
                fg_cnt = 1;
                fg_r = r;
                fg_g = g;
                fg_b = b;
            } else {
                bg_r = r;
                bg_g = g;
                bg_b = b;
            }
        }
        int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp < 3) {
            fg_cnt = warp_sum_int(fg_cnt);
            fg_r = warp_sum_int(fg_r);
            fg_g = warp_sum_int(fg_g);
            fg_b = warp_sum_int(fg_b);
            bg_r = warp_sum_int(bg_r);
            bg_g = warp_sum_int(bg_g);
            bg_b = warp_sum_int(bg_b);
            if (lane == 0) {
                warp_sums[warp][0] = fg_cnt;
                warp_sums[warp][1] = fg_r;
                warp_sums[warp][2] = fg_g;
                warp_sums[warp][3] = fg_b;
                warp_sums[warp][4] = bg_r;
                warp_sums[warp][5] = bg_g;
                warp_sums[warp][6] = bg_b;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int n_in = warp_sums[0][0] + warp_sums[1][0] + warp_sums[2][0];
            int n_out = PIXELS - n_in;
            for (int k = 0; k < 3; k++) {
                int sf = warp_sums[0][1 + k] + warp_sums[1][1 + k] + warp_sums[2][1 + k];
                int sb = warp_sums[0][4 + k] + warp_sums[1][4 + k] + warp_sums[2][4 + k];
                float fg = n_in ? sf / (255.0f * n_in) : sb / (255.0f * n_out);
                float bg = n_out ? sb / (255.0f * n_out) : fg;
                float shift_fg = tanhf(read_scalar(colour_head, colour_half, (size_t)cell * 6 + k)) * colour_range;
                float shift_bg = tanhf(read_scalar(colour_head, colour_half, (size_t)cell * 6 + 3 + k)) * colour_range;
                colours[0][k] = srgb_float_to_u8(fg + shift_fg);
                colours[1][k] = srgb_float_to_u8(bg + shift_bg);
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

/* Shared Oklab chosen-glyph 2x2 colour solver + optional shift + uint8 sRGB + alpha-blended shown output. */
static __device__ void pick_oklab_finish(const uint8_t *cur, int chosen, int held, const uint8_t *prev_fg,
                                         const uint8_t *prev_bg, const void *colour_shift, int colour_half,
                                         int shift_mode, const float *alpha_masks, const float *a_arr,
                                         const float *b_arr, const float *c_arr, const float *inv_det,
                                         int64_t *glyph_out, uint8_t *fg_out, uint8_t *bg_out, uint8_t *shown,
                                         float *fg_lab_out, float *bg_lab_out, int cell, int n, int row, int col,
                                         int H, int W, float (*warp_vec)[3], float *mu_shared,
                                         uint8_t (*colours)[3]) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (held) {
        if (threadIdx.x < 3) {
            colours[0][threadIdx.x] = prev_fg[(size_t)cell * 3 + threadIdx.x];
            colours[1][threadIdx.x] = prev_bg[(size_t)cell * 3 + threadIdx.x];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && threadIdx.x < 2) {
            const uint8_t *src = threadIdx.x == 0 ? prev_fg : prev_bg;
            float L, A, B;
            linear_to_oklab3(c_lin_lut[src[(size_t)cell * 3 + 0]], c_lin_lut[src[(size_t)cell * 3 + 1]],
                             c_lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = (threadIdx.x == 0 ? fg_lab_out : bg_lab_out);
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncthreads();
    } else {
        float L = 0.0f, A = 0.0f, B = 0.0f, m = 0.0f;
        if (threadIdx.x < PIXELS) {
            int at = pixel_offset(n, row, col, threadIdx.x, H, W);
            linear_to_oklab3(c_lin_lut[cur[at]], c_lin_lut[cur[at + 1]], c_lin_lut[cur[at + 2]], &L, &A, &B);
            m = alpha_masks[(size_t)chosen * PIXELS + threadIdx.x];
        }
        if (warp < 3) {
            float sL = warp_sum_float(L), sA = warp_sum_float(A), sB = warp_sum_float(B);
            if (lane == 0) {
                warp_vec[warp][0] = sL;
                warp_vec[warp][1] = sA;
                warp_vec[warp][2] = sB;
            }
        }
        __syncthreads();
        if (threadIdx.x < 3) {
            mu_shared[threadIdx.x] =
                (warp_vec[0][threadIdx.x] + warp_vec[1][threadIdx.x] + warp_vec[2][threadIdx.x]) * (1.0f / PIXELS);
        }
        __syncthreads();
        float cL = 0.0f, cA = 0.0f, cB = 0.0f;
        if (threadIdx.x < PIXELS) {
            cL = m * (L - mu_shared[0]);
            cA = m * (A - mu_shared[1]);
            cB = m * (B - mu_shared[2]);
        }
        if (warp < 3) {
            float sL = warp_sum_float(cL), sA = warp_sum_float(cA), sB = warp_sum_float(cB);
            if (lane == 0) {
                warp_vec[warp][0] = sL;
                warp_vec[warp][1] = sA;
                warp_vec[warp][2] = sB;
            }
        }
        __syncthreads();
        if (threadIdx.x < 2) {
            int is_bg = threadIdx.x;
            float idet = inv_det[chosen];
            float w = idet > 0.0f ? (is_bg ? -(a_arr[chosen] + b_arr[chosen]) : (c_arr[chosen] + b_arr[chosen])) * idet
                                  : 0.0f;
            float lab[3];
            float scales[3] = {0.08f, 0.05f, 0.05f};
            for (int k = 0; k < 3; k++) {
                float s1 = warp_vec[0][k] + warp_vec[1][k] + warp_vec[2][k];
                lab[k] = mu_shared[k] + w * s1;
            }
            float *lab_dst = is_bg ? bg_lab_out : fg_lab_out;
            if (lab_dst != nullptr) {
                lab_dst[(size_t)cell * 3 + 0] = lab[0];
                lab_dst[(size_t)cell * 3 + 1] = lab[1];
                lab_dst[(size_t)cell * 3 + 2] = lab[2];
            }
            if (colour_shift != nullptr) {
                for (int k = 0; k < 3; k++) {
                    float d = read_scalar(colour_shift, colour_half, (size_t)cell * 6 + is_bg * 3 + k);
                    if (shift_mode == 1) d = tanhf(d) * scales[k];
                    lab[k] += d;
                }
            }
            if ((is_bg ? bg_out : fg_out) != nullptr || shown != nullptr) {
                oklab_to_srgb_u8(lab[0], lab[1], lab[2], colours[is_bg]);
            }
        }
        __syncthreads();
    }

    if (glyph_out != nullptr && threadIdx.x == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && threadIdx.x < 3) fg_out[(size_t)cell * 3 + threadIdx.x] = colours[0][threadIdx.x];
    if (bg_out != nullptr && threadIdx.x < 3) bg_out[(size_t)cell * 3 + threadIdx.x] = colours[1][threadIdx.x];
    if (shown != nullptr && threadIdx.x < PIXELS) {
        int at = pixel_offset(n, row, col, threadIdx.x, H, W);
        float m = alpha_masks[(size_t)chosen * PIXELS + threadIdx.x];
        for (int k = 0; k < 3; k++) {
            float blended = m * (float)colours[0][k] + (1.0f - m) * (float)colours[1][k];
            shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
        }
    }
}

/* Picks argmax glyph (with keep & hold), solves exact 2x2 Oklab fg_lab/bg_lab for ONLY the chosen glyph via warp
 * shuffles, optionally applies Oklab shift, converts oklab_to_srgb -> uint8, and renders alpha-blended shown. */
static __global__ void pick_oklab_kernel(const uint8_t *cur, const void *head, int head_half, const void *colour_shift,
                                         int colour_half, int shift_mode, const float *relative, const void *keep,
                                         int keep_half, const void *hold, int hold_half, const int64_t *prev_glyph,
                                         const uint8_t *prev_fg, const uint8_t *prev_bg, const float *alpha_masks,
                                         const float *a_arr, const float *b_arr, const float *c_arr,
                                         const float *inv_det, int glyphs, float prior_scale, int64_t *glyph_out,
                                         uint8_t *fg_out, uint8_t *bg_out, uint8_t *shown, float *fg_lab_out,
                                         float *bg_lab_out, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int cell = blockIdx.x, n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    __shared__ float warp_logit[THREADS / 32];
    __shared__ int warp_glyph[THREADS / 32];
    __shared__ int chosen_shared;
    __shared__ float warp_vec[3][3];
    __shared__ float mu_shared[3];
    __shared__ uint8_t colours[2][3];

    int held = (prev_glyph[cell] >= 0 && prev_glyph[cell] < glyphs && read_scalar(hold, hold_half, cell) > 0.0f);
    int chosen = held ? (int)prev_glyph[cell]
                      : pick_glyph(head, head_half, relative, keep, keep_half, prev_glyph[cell], glyphs, prior_scale,
                                   cell, warp_logit, warp_glyph, &chosen_shared);
    pick_oklab_finish(cur, chosen, held, prev_fg, prev_bg, colour_shift, colour_half, shift_mode, alpha_masks, a_arr,
                      b_arr, c_arr, inv_det, glyph_out, fg_out, bg_out, shown, fg_lab_out, bg_lab_out, cell, n, row,
                      col, H, W, warp_vec, mu_shared, colours);
}

/* Warp-per-cell fused v2 head evaluation + pick_oklab: 8 warps (8 cells) share SMEM mask_basis + lin_lut! */
#define PICK_FUSED_WARPS 8
static __global__ void pick_oklab_fused_kernel(
    const uint8_t *__restrict__ cur, const void *__restrict__ spatial_emb, int emb_half,
    const void *__restrict__ err_mod, int err_half, const void *__restrict__ mask_basis, int basis_half,
    int basis_dim, const float *__restrict__ relative, const void *__restrict__ keep, int keep_half,
    const void *__restrict__ hold, int hold_half, const int64_t *__restrict__ prev_glyph,
    const uint8_t *__restrict__ prev_fg, const uint8_t *__restrict__ prev_bg, const float *__restrict__ alpha_masks,
    const float *__restrict__ a_arr, const float *__restrict__ b_arr, const float *__restrict__ c_arr,
    const float *__restrict__ inv_det, int glyphs, float prior_scale, int64_t *__restrict__ glyph_out,
    uint8_t *__restrict__ fg_out, uint8_t *__restrict__ bg_out, uint8_t *__restrict__ shown,
    float *__restrict__ fg_lab_out, float *__restrict__ bg_lab_out, int cells, int H, int W) {
    extern __shared__ float s_mb[]; /* basis_dim * glyphs floats */
    __shared__ float lin_lut[256];
    __shared__ float s_emb[PICK_FUSED_WARPS][MAX_BASIS_DIM];
    __shared__ uint8_t colours[PICK_FUSED_WARPS][2][3];

    if (threadIdx.x < 256) lin_lut[threadIdx.x] = c_lin_lut[threadIdx.x];
    int mb_total = basis_dim * glyphs;
    for (int i = threadIdx.x; i < mb_total; i += PICK_FUSED_WARPS * 32) {
        s_mb[i] = read_scalar(mask_basis, basis_half, i);
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int cell = blockIdx.x * PICK_FUSED_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    int64_t kept = prev_glyph[cell];
    int held = (kept >= 0 && kept < glyphs && read_scalar(hold, hold_half, cell) > 0.0f);
    int chosen;

    if (held) {
        chosen = (int)kept;
        if (lane < 3) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && lane < 2) {
            const uint8_t *src = lane == 0 ? prev_fg : prev_bg;
            float L, A, B;
            linear_to_oklab3(lin_lut[src[(size_t)cell * 3 + 0]], lin_lut[src[(size_t)cell * 3 + 1]],
                             lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = lane == 0 ? fg_lab_out : bg_lab_out;
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncwarp();
    } else {
        for (int d = lane; d < basis_dim; d += 32) {
            s_emb[warp][d] = read_scalar(spatial_emb, emb_half, (size_t)cell * basis_dim + d);
        }
        __syncwarp();
        float e0 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 0);
        float e1 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 1);
        float keep_val = read_scalar(keep, keep_half, cell);
        const float *rel_row = relative + (size_t)cell * glyphs;

        float top = 0.0f;
        int top_glyph = MAX_GLYPHS;
        for (int g = lane; g < glyphs; g += 32) {
            float rel = __ldg(rel_row + g);
            float dot0 = 0.0f, dot1 = 0.0f;
            int d = 0;
            for (; d + 1 < basis_dim; d += 2) {
                dot0 = fmaf(s_emb[warp][d], s_mb[(size_t)d * glyphs + g], dot0);
                dot1 = fmaf(s_emb[warp][d + 1], s_mb[(size_t)(d + 1) * glyphs + g], dot1);
            }
            if (d < basis_dim) dot0 = fmaf(s_emb[warp][d], s_mb[(size_t)d * glyphs + g], dot0);
            float logit = fmaf(-prior_scale, rel,
                               fmaf(e0, rel, e1 * __frcp_rn(1.0f + fmaxf(rel, 0.0f)) + (dot0 + dot1)));
            if (g == kept) logit += keep_val;
            if (beats(logit, g, top, top_glyph)) top = logit, top_glyph = g;
        }
        for (int step = 16; step > 0; step /= 2) {
            float o_top = __shfl_xor_sync(0xffffffff, top, step);
            int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
            if (beats(o_top, o_glyph, top, top_glyph)) {
                top = o_top;
                top_glyph = o_glyph;
            }
        }
        chosen = __shfl_sync(0xffffffff, top_glyph, 0);

        float pL[3], pA[3], pB[3], pm[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                linear_to_oklab3(lin_lut[cur[at]], lin_lut[cur[at + 1]], lin_lut[cur[at + 2]],
                                 &pL[it], &pA[it], &pB[it]);
                pm[it] = alpha_masks[(size_t)chosen * PIXELS + p];
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            }
        }
        float muL = warp_sum_float(sumL) * (1.0f / PIXELS);
        float muA = warp_sum_float(sumA) * (1.0f / PIXELS);
        float muB = warp_sum_float(sumB) * (1.0f / PIXELS);

        float cL = 0.0f, cA = 0.0f, cB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                cL = fmaf(pm[it], pL[it] - muL, cL);
                cA = fmaf(pm[it], pA[it] - muA, cA);
                cB = fmaf(pm[it], pB[it] - muB, cB);
            }
        }
        float s1L = warp_sum_float(cL), s1A = warp_sum_float(cA), s1B = warp_sum_float(cB);
        if (lane < 2) {
            int is_bg = lane;
            float idet = inv_det[chosen];
            float w = idet > 0.0f ? (is_bg ? -(a_arr[chosen] + b_arr[chosen]) : (c_arr[chosen] + b_arr[chosen])) * idet
                                  : 0.0f;
            float l0 = muL + w * s1L, l1 = muA + w * s1A, l2 = muB + w * s1B;
            float *lab_dst = is_bg ? bg_lab_out : fg_lab_out;
            if (lab_dst != nullptr) {
                lab_dst[(size_t)cell * 3 + 0] = l0;
                lab_dst[(size_t)cell * 3 + 1] = l1;
                lab_dst[(size_t)cell * 3 + 2] = l2;
            }
            if ((is_bg ? bg_out : fg_out) != nullptr || shown != nullptr) {
                oklab_to_srgb_u8(l0, l1, l2, colours[warp][is_bg]);
            }
        }
        __syncwarp();
    }

    if (glyph_out != nullptr && lane == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && lane < 3) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
    if (bg_out != nullptr && lane < 3) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    if (shown != nullptr) {
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                float m = alpha_masks[(size_t)chosen * PIXELS + p];
                for (int k = 0; k < 3; k++) {
                    float blended = m * (float)colours[warp][0][k] + (1.0f - m) * (float)colours[warp][1][k];
                    shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
                }
            }
        }
    }
}

/* v3 Warp-per-cell sparse Top-64 pick_oklab: evaluates only the 64 candidates from oklab_solve_tc_topk (+ prev_glyph),
 * reading transposed mask_basis_T (glyphs x basis_dim) from L2 cache (zero O(basis_dim*glyphs) SMEM needed!). */
static __global__ void pick_oklab_topk_kernel(
    const uint8_t *__restrict__ cur, const void *__restrict__ spatial_emb, int emb_half,
    const void *__restrict__ err_mod, int err_half, const void *__restrict__ mask_basis_t, int basis_half,
    int basis_dim, const uint16_t *__restrict__ topk_idx, const half *__restrict__ topk_rel,
    const float *__restrict__ prev_rel, const void *__restrict__ keep, int keep_half,
    const void *__restrict__ hold, int hold_half, const int64_t *__restrict__ prev_glyph,
    const uint8_t *__restrict__ prev_fg, const uint8_t *__restrict__ prev_bg, const float *__restrict__ alpha_masks,
    const float *__restrict__ a_arr, const float *__restrict__ b_arr, const float *__restrict__ c_arr,
    const float *__restrict__ inv_det, int glyphs, float prior_scale, int64_t *__restrict__ glyph_out,
    uint8_t *__restrict__ fg_out, uint8_t *__restrict__ bg_out, uint8_t *__restrict__ shown,
    float *__restrict__ fg_lab_out, float *__restrict__ bg_lab_out, int cells, int H, int W) {
    __shared__ float lin_lut[256];
    __shared__ float s_emb[PICK_FUSED_WARPS][MAX_BASIS_DIM];
    __shared__ uint8_t colours[PICK_FUSED_WARPS][2][3];

    if (threadIdx.x < 256) lin_lut[threadIdx.x] = c_lin_lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int cell = blockIdx.x * PICK_FUSED_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    int64_t kept = prev_glyph[cell];
    int held = (kept >= 0 && kept < glyphs && read_scalar(hold, hold_half, cell) > 0.0f);
    int chosen;

    if (held) {
        chosen = (int)kept;
        if (lane < 3) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && lane < 2) {
            const uint8_t *src = lane == 0 ? prev_fg : prev_bg;
            float L, A, B;
            linear_to_oklab3_fast(lin_lut[src[(size_t)cell * 3 + 0]], lin_lut[src[(size_t)cell * 3 + 1]],
                                  lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = lane == 0 ? fg_lab_out : bg_lab_out;
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncwarp();
    } else {
        for (int d = lane; d < basis_dim; d += 32) {
            s_emb[warp][d] = read_scalar(spatial_emb, emb_half, (size_t)cell * basis_dim + d);
        }
        __syncwarp();
        float e0 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 0);
        float e1 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 1);
        float keep_val = read_scalar(keep, keep_half, cell);
        const uint16_t *idx_row = topk_idx + (size_t)cell * TOPK_CANDS;
        const half *rel_row = topk_rel + (size_t)cell * TOPK_CANDS;

        float top = 0.0f;
        int top_glyph = MAX_GLYPHS;
        int saw_kept = 0;

        {
            int g = (int)idx_row[lane];
            float rel = __half2float(rel_row[lane]);
            float dot0 = 0.0f, dot1 = 0.0f;
            size_t brow = (size_t)g * basis_dim;
            if (basis_half && (basis_dim & 1) == 0) {
                const half2 *b2 = (const half2 *)((const half *)mask_basis_t + brow);
                int pairs = basis_dim >> 1;
                for (int p = 0; p < pairs; p++) {
                    float2 fv = __half22float2(__ldg(b2 + p));
                    dot0 = fmaf(s_emb[warp][2 * p], fv.x, dot0);
                    dot1 = fmaf(s_emb[warp][2 * p + 1], fv.y, dot1);
                }
            } else {
                int d = 0;
                for (; d + 1 < basis_dim; d += 2) {
                    dot0 = fmaf(s_emb[warp][d], read_scalar(mask_basis_t, basis_half, brow + d), dot0);
                    dot1 = fmaf(s_emb[warp][d + 1], read_scalar(mask_basis_t, basis_half, brow + d + 1), dot1);
                }
                if (d < basis_dim) dot0 = fmaf(s_emb[warp][d], read_scalar(mask_basis_t, basis_half, brow + d), dot0);
            }
            float logit = fmaf(-prior_scale, rel,
                               fmaf(e0, rel, e1 * __frcp_rn(1.0f + fmaxf(rel, 0.0f)) + (dot0 + dot1)));
            if (g == kept) {
                logit += keep_val;
                saw_kept = 1;
            }
            if (beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
        int any_kept = __any_sync(0xffffffff, saw_kept);
        if (!any_kept && kept >= 0 && kept < glyphs && lane == 0) {
            int g = (int)kept;
            float rel = (prev_rel != nullptr) ? prev_rel[cell] : 0.0f;
            float dot0 = 0.0f, dot1 = 0.0f;
            size_t brow = (size_t)g * basis_dim;
            int d = 0;
            for (; d + 1 < basis_dim; d += 2) {
                dot0 = fmaf(s_emb[warp][d], read_scalar(mask_basis_t, basis_half, brow + d), dot0);
                dot1 = fmaf(s_emb[warp][d + 1], read_scalar(mask_basis_t, basis_half, brow + d + 1), dot1);
            }
            if (d < basis_dim) dot0 = fmaf(s_emb[warp][d], read_scalar(mask_basis_t, basis_half, brow + d), dot0);
            float logit = fmaf(-prior_scale, rel,
                               fmaf(e0, rel, e1 * __frcp_rn(1.0f + fmaxf(rel, 0.0f)) + (dot0 + dot1))) + keep_val;
            if (beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
        for (int step = 16; step > 0; step /= 2) {
            float o_top = __shfl_xor_sync(0xffffffff, top, step);
            int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
            if (beats(o_top, o_glyph, top, top_glyph)) {
                top = o_top;
                top_glyph = o_glyph;
            }
        }
        chosen = __shfl_sync(0xffffffff, top_glyph, 0);

        float pL[3], pA[3], pB[3], pm[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                linear_to_oklab3_fast(lin_lut[cur[at]], lin_lut[cur[at + 1]], lin_lut[cur[at + 2]],
                                      &pL[it], &pA[it], &pB[it]);
                pm[it] = alpha_masks[(size_t)chosen * PIXELS + p];
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            }
        }
        float muL = warp_sum_float(sumL) * (1.0f / PIXELS);
        float muA = warp_sum_float(sumA) * (1.0f / PIXELS);
        float muB = warp_sum_float(sumB) * (1.0f / PIXELS);

        float cL = 0.0f, cA = 0.0f, cB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                cL = fmaf(pm[it], pL[it] - muL, cL);
                cA = fmaf(pm[it], pA[it] - muA, cA);
                cB = fmaf(pm[it], pB[it] - muB, cB);
            }
        }
        float s1L = warp_sum_float(cL), s1A = warp_sum_float(cA), s1B = warp_sum_float(cB);
        if (lane < 2) {
            int is_bg = lane;
            float idet = inv_det[chosen];
            float w = idet > 0.0f ? (is_bg ? -(a_arr[chosen] + b_arr[chosen]) : (c_arr[chosen] + b_arr[chosen])) * idet
                                  : 0.0f;
            float l0 = muL + w * s1L, l1 = muA + w * s1A, l2 = muB + w * s1B;
            float *lab_dst = is_bg ? bg_lab_out : fg_lab_out;
            if (lab_dst != nullptr) {
                lab_dst[(size_t)cell * 3 + 0] = l0;
                lab_dst[(size_t)cell * 3 + 1] = l1;
                lab_dst[(size_t)cell * 3 + 2] = l2;
            }
            if ((is_bg ? bg_out : fg_out) != nullptr || shown != nullptr) {
                oklab_to_srgb_u8(l0, l1, l2, colours[warp][is_bg]);
            }
        }
        __syncwarp();
    }

    if (glyph_out != nullptr && lane == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && lane < 3) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
    if (bg_out != nullptr && lane < 3) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    if (shown != nullptr) {
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                float m = alpha_masks[(size_t)chosen * PIXELS + p];
                for (int k = 0; k < 3; k++) {
                    float blended = m * (float)colours[warp][0][k] + (1.0f - m) * (float)colours[warp][1][k];
                    shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
                }
            }
        }
    }
}

static __device__ __forceinline__ float eval_rerank_cand(
    const float *cell_h, const float *cell_out, const float *w_rel, const float *w_inv, const float *w_prev,
    const void *cand_h, int cand_half, int rerank_dim, int g, float rel, int is_prev,
    float prior_scale, float e0, float e1, float keep_val) {
    float r_pos = fmaxf(rel, 0.0f);
    float rc = fminf(r_pos, 10.0f);
    float inv_r = __frcp_rn(1.0f + r_pos);
    float dot0 = 0.0f, dot1 = 0.0f;
    size_t brow = (size_t)g * rerank_dim;
    if (cand_half && (rerank_dim & 1) == 0) {
        const half2 *c2 = (const half2 *)((const half *)cand_h + brow);
        int pairs = rerank_dim >> 1;
        for (int p = 0; p < pairs; p++) {
            float2 cv = __half22float2(__ldg(c2 + p));
            int d0 = 2 * p, d1 = d0 + 1;
            float x0 = cell_h[d0] + cv.x + w_rel[d0] * rc + w_inv[d0] * inv_r + (is_prev ? w_prev[d0] : 0.0f);
            float x1 = cell_h[d1] + cv.y + w_rel[d1] * rc + w_inv[d1] * inv_r + (is_prev ? w_prev[d1] : 0.0f);
            float z0 = x0 * __frcp_rn(1.0f + __expf(-x0));
            float z1 = x1 * __frcp_rn(1.0f + __expf(-x1));
            dot0 = fmaf(cell_out[d0], z0, dot0);
            dot1 = fmaf(cell_out[d1], z1, dot1);
        }
    } else {
        for (int d = 0; d < rerank_dim; d++) {
            float cv = read_scalar(cand_h, cand_half, brow + d);
            float x = cell_h[d] + cv + w_rel[d] * rc + w_inv[d] * inv_r + (is_prev ? w_prev[d] : 0.0f);
            float z = x * __frcp_rn(1.0f + __expf(-x));
            dot0 = fmaf(cell_out[d], z, dot0);
        }
    }
    return fmaf(-prior_scale, rel, fmaf(e0, rel, e1 * inv_r + (dot0 + dot1))) + (is_prev ? keep_val : 0.0f);
}

/* v3.2 Warp-per-cell candidate-aware nonlinear reranker over Top-32 shortlist + prev_glyph. */
static __global__ void pick_oklab_rerank_kernel(
    const uint8_t *__restrict__ cur,
    const void *__restrict__ cell_h, int cell_h_half,
    const void *__restrict__ cell_out, int cell_out_half,
    const void *__restrict__ err_mod, int err_half,
    const void *__restrict__ cand_h, int cand_half,
    const void *__restrict__ w_rel, int w_half,
    const void *__restrict__ w_inv, const void *__restrict__ w_prev,
    int rerank_dim,
    const uint16_t *__restrict__ topk_idx, const half *__restrict__ topk_rel,
    const float *__restrict__ prev_rel, const void *__restrict__ keep, int keep_half,
    const void *__restrict__ hold, int hold_half, const int64_t *__restrict__ prev_glyph,
    const uint8_t *__restrict__ prev_fg, const uint8_t *__restrict__ prev_bg, const float *__restrict__ alpha_masks,
    const float *__restrict__ a_arr, const float *__restrict__ b_arr, const float *__restrict__ c_arr,
    const float *__restrict__ inv_det, int glyphs, float prior_scale, int64_t *__restrict__ glyph_out,
    uint8_t *__restrict__ fg_out, uint8_t *__restrict__ bg_out, uint8_t *__restrict__ shown,
    float *__restrict__ fg_lab_out, float *__restrict__ bg_lab_out, int cells, int H, int W) {
    __shared__ float lin_lut[256];
    __shared__ float s_w_rel[MAX_BASIS_DIM];
    __shared__ float s_w_inv[MAX_BASIS_DIM];
    __shared__ float s_w_prev[MAX_BASIS_DIM];
    __shared__ float s_cell_h[PICK_FUSED_WARPS][MAX_BASIS_DIM];
    __shared__ float s_cell_out[PICK_FUSED_WARPS][MAX_BASIS_DIM];
    __shared__ uint8_t colours[PICK_FUSED_WARPS][2][3];

    if (threadIdx.x < 256) lin_lut[threadIdx.x] = c_lin_lut[threadIdx.x];
    if (threadIdx.x < rerank_dim) {
        s_w_rel[threadIdx.x] = read_scalar(w_rel, w_half, threadIdx.x);
        s_w_inv[threadIdx.x] = read_scalar(w_inv, w_half, threadIdx.x);
        s_w_prev[threadIdx.x] = read_scalar(w_prev, w_half, threadIdx.x);
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int cell = blockIdx.x * PICK_FUSED_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    int64_t kept = prev_glyph[cell];
    int held = (kept >= 0 && kept < glyphs && read_scalar(hold, hold_half, cell) > 0.0f);
    int chosen;

    if (held) {
        chosen = (int)kept;
        if (lane < 3) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && lane < 2) {
            const uint8_t *src = lane == 0 ? prev_fg : prev_bg;
            float L, A, B;
            linear_to_oklab3_fast(lin_lut[src[(size_t)cell * 3 + 0]], lin_lut[src[(size_t)cell * 3 + 1]],
                                  lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = lane == 0 ? fg_lab_out : bg_lab_out;
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncwarp();
    } else {
        for (int d = lane; d < rerank_dim; d += 32) {
            s_cell_h[warp][d] = read_scalar(cell_h, cell_h_half, (size_t)cell * rerank_dim + d);
            s_cell_out[warp][d] = read_scalar(cell_out, cell_out_half, (size_t)cell * rerank_dim + d);
        }
        __syncwarp();
        float e0 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 0);
        float e1 = read_scalar(err_mod, err_half, (size_t)cell * 2 + 1);
        float keep_val = read_scalar(keep, keep_half, cell);
        const uint16_t *idx_row = topk_idx + (size_t)cell * TOPK_CANDS;
        const half *rel_row = topk_rel + (size_t)cell * TOPK_CANDS;

        float top = 0.0f;
        int top_glyph = MAX_GLYPHS;
        int saw_kept = 0;

        {
            int g = (int)idx_row[lane];
            float rel = __half2float(rel_row[lane]);
            int is_prev = (g == kept) ? 1 : 0;
            if (is_prev) saw_kept = 1;
            float logit = eval_rerank_cand(
                s_cell_h[warp], s_cell_out[warp], s_w_rel, s_w_inv, s_w_prev,
                cand_h, cand_half, rerank_dim, g, rel, is_prev, prior_scale, e0, e1, keep_val);
            if (beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
        int any_kept = __any_sync(0xffffffff, saw_kept);
        if (!any_kept && kept >= 0 && kept < glyphs && lane == 0) {
            int g = (int)kept;
            float rel = (prev_rel != nullptr) ? prev_rel[cell] : 0.0f;
            float logit = eval_rerank_cand(
                s_cell_h[warp], s_cell_out[warp], s_w_rel, s_w_inv, s_w_prev,
                cand_h, cand_half, rerank_dim, g, rel, 1, prior_scale, e0, e1, keep_val);
            if (beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
        for (int step = 16; step > 0; step /= 2) {
            float o_top = __shfl_xor_sync(0xffffffff, top, step);
            int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
            if (beats(o_top, o_glyph, top, top_glyph)) {
                top = o_top;
                top_glyph = o_glyph;
            }
        }
        chosen = __shfl_sync(0xffffffff, top_glyph, 0);

        float pL[3], pA[3], pB[3], pm[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                linear_to_oklab3_fast(lin_lut[cur[at]], lin_lut[cur[at + 1]], lin_lut[cur[at + 2]],
                                      &pL[it], &pA[it], &pB[it]);
                pm[it] = alpha_masks[(size_t)chosen * PIXELS + p];
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            }
        }
        float muL = warp_sum_float(sumL) * (1.0f / PIXELS);
        float muA = warp_sum_float(sumA) * (1.0f / PIXELS);
        float muB = warp_sum_float(sumB) * (1.0f / PIXELS);

        float cL = 0.0f, cA = 0.0f, cB = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                cL = fmaf(pm[it], pL[it] - muL, cL);
                cA = fmaf(pm[it], pA[it] - muA, cA);
                cB = fmaf(pm[it], pB[it] - muB, cB);
            }
        }
        float s1L = warp_sum_float(cL), s1A = warp_sum_float(cA), s1B = warp_sum_float(cB);
        if (lane < 2) {
            int is_bg = lane;
            float idet = inv_det[chosen];
            float w = idet > 0.0f ? (is_bg ? -(a_arr[chosen] + b_arr[chosen]) : (c_arr[chosen] + b_arr[chosen])) * idet
                                  : 0.0f;
            float l0 = muL + w * s1L, l1 = muA + w * s1A, l2 = muB + w * s1B;
            float *lab_dst = is_bg ? bg_lab_out : fg_lab_out;
            if (lab_dst != nullptr) {
                lab_dst[(size_t)cell * 3 + 0] = l0;
                lab_dst[(size_t)cell * 3 + 1] = l1;
                lab_dst[(size_t)cell * 3 + 2] = l2;
            }
            if ((is_bg ? bg_out : fg_out) != nullptr || shown != nullptr) {
                oklab_to_srgb_u8(l0, l1, l2, colours[warp][is_bg]);
            }
        }
        __syncwarp();
    }

    if (glyph_out != nullptr && lane == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && lane < 3) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
    if (bg_out != nullptr && lane < 3) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    if (shown != nullptr) {
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                int at = pixel_offset(n, row, col, p, H, W);
                float m = alpha_masks[(size_t)chosen * PIXELS + p];
                for (int k = 0; k < 3; k++) {
                    float blended = m * (float)colours[warp][0][k] + (1.0f - m) * (float)colours[warp][1][k];
                    shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
                }
            }
        }
    }
}

/* Fused uint8 (cur, prev, shown) -> (N, H, W, 9) fp16/fp32 channels-last input pack using 256-entry LUTs. */
static __global__ void pack_pix9_kernel(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                        const uint8_t *__restrict__ shown, void *__restrict__ out_pix9,
                                        size_t total_pixels, int half_out, int aligned_4) {
    __shared__ float lut_u2f[256];
    __shared__ float lut_2m1[256];
    __shared__ uint32_t c_smem[4][96];
    __shared__ uint32_t p_smem[4][96];
    __shared__ uint32_t s_smem[4][96];
    __shared__ half out_smem[4][128 * 9];

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        float u = (float)i * (1.0f / 255.0f);
        lut_u2f[i] = u;
        lut_2m1[i] = u * 2.0f - 1.0f;
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    size_t warp_stride = (size_t)gridDim.x * 4 * 128;

    for (size_t p0 = ((size_t)blockIdx.x * 4 + warp) * 128; p0 < total_pixels; p0 += warp_stride) {
        if (half_out && aligned_4 && p0 + 128 <= total_pixels) {
            const uint32_t *c32 = (const uint32_t *)(cur + p0 * 3);
            const uint32_t *p32 = (const uint32_t *)(prev + p0 * 3);
            const uint32_t *s32 = (const uint32_t *)(shown + p0 * 3);
#pragma unroll
            for (int i = 0; i < 3; i++) {
                c_smem[warp][lane + 32 * i] = c32[lane + 32 * i];
                p_smem[warp][lane + 32 * i] = p32[lane + 32 * i];
                s_smem[warp][lane + 32 * i] = s32[lane + 32 * i];
            }
            __syncwarp();
            const uint8_t *cb = (const uint8_t *)c_smem[warp];
            const uint8_t *pb = (const uint8_t *)p_smem[warp];
            const uint8_t *sb = (const uint8_t *)s_smem[warp];
            half *oh = out_smem[warp];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                int px = lane + 32 * q;
                int b = px * 3;
                int o = px * 9;
                uint8_t cr = cb[b + 0], cg = cb[b + 1], cb0 = cb[b + 2];
                uint8_t pr = pb[b + 0], pg = pb[b + 1], pb0 = pb[b + 2];
                uint8_t sr = sb[b + 0], sg = sb[b + 1], sb0 = sb[b + 2];
                oh[o + 0] = __float2half_rn(lut_2m1[cr]);
                oh[o + 1] = __float2half_rn(lut_2m1[cg]);
                oh[o + 2] = __float2half_rn(lut_2m1[cb0]);
                oh[o + 3] = __float2half_rn(lut_u2f[cr] - lut_u2f[pr]);
                oh[o + 4] = __float2half_rn(lut_u2f[cg] - lut_u2f[pg]);
                oh[o + 5] = __float2half_rn(lut_u2f[cb0] - lut_u2f[pb0]);
                oh[o + 6] = __float2half_rn(lut_u2f[cr] - lut_u2f[sr]);
                oh[o + 7] = __float2half_rn(lut_u2f[cg] - lut_u2f[sg]);
                oh[o + 8] = __float2half_rn(lut_u2f[cb0] - lut_u2f[sb0]);
            }
            __syncwarp();
            const uint32_t *oh32 = (const uint32_t *)out_smem[warp];
            uint32_t *dst32 = (uint32_t *)((half *)out_pix9 + p0 * 9);
#pragma unroll
            for (int i = 0; i < 18; i++) {
                __stcs(dst32 + lane + 32 * i, oh32[lane + 32 * i]);
            }
            __syncwarp();
        } else {
            size_t end = p0 + 128;
            if (end > total_pixels) end = total_pixels;
            for (size_t px = p0 + lane; px < end; px += 32) {
                size_t b = px * 3, o = px * 9;
                uint8_t cr = cur[b + 0], cg = cur[b + 1], cb0 = cur[b + 2];
                uint8_t pr = prev[b + 0], pg = prev[b + 1], pb0 = prev[b + 2];
                uint8_t sr = shown[b + 0], sg = shown[b + 1], sb0 = shown[b + 2];
                float vals[9] = {
                    lut_2m1[cr], lut_2m1[cg], lut_2m1[cb0],
                    lut_u2f[cr] - lut_u2f[pr], lut_u2f[cg] - lut_u2f[pg], lut_u2f[cb0] - lut_u2f[pb0],
                    lut_u2f[cr] - lut_u2f[sr], lut_u2f[cg] - lut_u2f[sg], lut_u2f[cb0] - lut_u2f[sb0],
                };
                if (half_out) {
                    half *dst = (half *)out_pix9 + o;
                    for (int k = 0; k < 9; k++) dst[k] = __float2half_rn(vals[k]);
                } else {
                    float *dst = (float *)out_pix9 + o;
                    for (int k = 0; k < 9; k++) dst[k] = vals[k];
                }
            }
        }
    }
}

/* Applies Oklab deltas (d_fg, d_bg) to (fg_lab, bg_lab), honours hold > 0, writes uint8 fg/bg and alpha-blended shown.
 * Warp-per-cell (8 warps = 256 threads/block = 8 cells/block) eliminates 44% idle threads from 1-block-per-cell. */
static __global__ void oklab_apply_render_kernel(const int64_t *glyph, const float *fg_lab, const float *bg_lab,
                                                 const void *d_lab, int d_half, int shift_mode, const void *hold,
                                                 int hold_half, const int64_t *prev_glyph, const uint8_t *prev_fg,
                                                 const uint8_t *prev_bg, const float *alpha_masks, uint8_t *fg_out,
                                                 uint8_t *bg_out, uint8_t *shown, int cells, int H, int W) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * 8 + warp;
    if (cell >= cells) return;
    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    __shared__ uint8_t colours[8][2][3];
    int chosen = (int)glyph[cell];
    if (chosen < 0) chosen = 0;
    int held = (prev_glyph[cell] >= 0 && read_scalar(hold, hold_half, cell) > 0.0f);
    if (held) {
        if (lane < 3) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
    } else if (lane < 2) {
        int is_bg = lane;
        float lab[3], scales[3] = {0.08f, 0.05f, 0.05f};
        const float *src_lab = is_bg ? bg_lab : fg_lab;
        for (int k = 0; k < 3; k++) {
            float d = d_lab ? read_scalar(d_lab, d_half, (size_t)cell * 6 + is_bg * 3 + k) : 0.0f;
            if (shift_mode == 1) d = tanhf(d) * scales[k];
            lab[k] = src_lab[(size_t)cell * 3 + k] + d;
        }
        oklab_to_srgb_u8(lab[0], lab[1], lab[2], colours[warp][is_bg]);
    }
    __syncwarp();
    uint8_t f0 = colours[warp][0][0], f1 = colours[warp][0][1], f2 = colours[warp][0][2];
    uint8_t b0 = colours[warp][1][0], b1 = colours[warp][1][1], b2 = colours[warp][1][2];
    if (lane < 3) {
        fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
        bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    }
    const float *gm = alpha_masks + (size_t)chosen * PIXELS;
    for (int p = lane; p < PIXELS; p += 32) {
        int at = pixel_offset(n, row, col, p, H, W);
        float m = gm[p], om = 1.0f - m;
        shown[at + 0] = (uint8_t)fminf(fmaxf(rintf(m * (float)f0 + om * (float)b0), 0.0f), 255.0f);
        shown[at + 1] = (uint8_t)fminf(fmaxf(rintf(m * (float)f1 + om * (float)b1), 0.0f), 255.0f);
        shown[at + 2] = (uint8_t)fminf(fmaxf(rintf(m * (float)f2 + om * (float)b2), 0.0f), 255.0f);
    }
}

/* Re-draws shown uint8 frame on GPU from (glyph, fg, bg) for closed-loop sync_shown (warp-per-cell). */
static __global__ void render_shown_kernel(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                           const void *masks, int is_alpha, uint8_t *shown, int cells, int H, int W) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * 8 + warp;
    if (cell >= cells) return;
    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    int g = (int)glyph[cell];
    if (g < 0) g = 0;
    const uint8_t *fg_c = fg + (size_t)cell * 3;
    const uint8_t *bg_c = bg + (size_t)cell * 3;
    uint8_t f0 = fg_c[0], f1 = fg_c[1], f2 = fg_c[2];
    uint8_t b0 = bg_c[0], b1 = bg_c[1], b2 = bg_c[2];
    if (!is_alpha) {
        for (int p = lane; p < PIXELS; p += 32) {
            int at = pixel_offset(n, row, col, p, H, W);
            int on = in_mask((const int *)masks, g, p);
            shown[at + 0] = on ? f0 : b0;
            shown[at + 1] = on ? f1 : b1;
            shown[at + 2] = on ? f2 : b2;
        }
    } else {
        const float *gm = ((const float *)masks) + (size_t)g * PIXELS;
        for (int p = lane; p < PIXELS; p += 32) {
            int at = pixel_offset(n, row, col, p, H, W);
            float m = gm[p], om = 1.0f - m;
            shown[at + 0] = (uint8_t)fminf(fmaxf(rintf(m * (float)f0 + om * (float)b0), 0.0f), 255.0f);
            shown[at + 1] = (uint8_t)fminf(fmaxf(rintf(m * (float)f1 + om * (float)b1), 0.0f), 255.0f);
            shown[at + 2] = (uint8_t)fminf(fmaxf(rintf(m * (float)f2 + om * (float)b2), 0.0f), 255.0f);
        }
    }
}

extern "C" int aniterm_max_glyphs(void) { return MAX_GLYPHS; }

extern "C" int aniterm_features(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const int *bits,
                                int glyphs, float *features, float *relative, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    features_kernel<<<cells, THREADS, 0, stream>>>(cur, prev, shown, bits, glyphs, features, relative, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pick(const uint8_t *cur, const void *head, int head_half, const void *colour_head,
                            int colour_half, const float *relative, const void *keep, int keep_half, const void *hold,
                            int hold_half, const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                            const int *bits, int glyphs, float prior_scale, float colour_range, int64_t *glyph,
                            uint8_t *fg, uint8_t *bg, uint8_t *shown, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 1 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    pick_kernel<<<cells, THREADS, 0, stream>>>(cur, head, head_half, colour_head, colour_half, relative, keep,
                                               keep_half, hold, hold_half, prev_glyph, prev_fg, prev_bg, bits, glyphs,
                                               prior_scale, colour_range, glyph, fg, bg, shown, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pick_oklab(const uint8_t *cur, const void *head, int head_half, const void *colour_shift,
                                  int colour_half, int shift_mode, const float *relative, const void *keep,
                                  int keep_half, const void *hold, int hold_half, const int64_t *prev_glyph,
                                  const uint8_t *prev_fg, const uint8_t *prev_bg, const float *alpha_masks,
                                  const float *a, const float *b, const float *c, const float *inv_det, int glyphs,
                                  float prior_scale, int64_t *glyph, uint8_t *fg, uint8_t *bg, uint8_t *shown,
                                  float *fg_lab_out, float *bg_lab_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 1 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    pick_oklab_kernel<<<cells, THREADS, 0, stream>>>(cur, head, head_half, colour_shift, colour_half, shift_mode,
                                                     relative, keep, keep_half, hold, hold_half, prev_glyph, prev_fg,
                                                     prev_bg, alpha_masks, a, b, c, inv_det, glyphs, prior_scale,
                                                     glyph, fg, bg, shown, fg_lab_out, bg_lab_out, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pick_oklab_fused(
    const uint8_t *cur, const void *spatial_emb, int emb_half, const void *err_mod, int err_half,
    const void *mask_basis, int basis_half, int basis_dim, const float *relative, const void *keep, int keep_half,
    const void *hold, int hold_half, const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
    const float *alpha_masks, const float *a, const float *b, const float *c, const float *inv_det, int glyphs,
    float prior_scale, int64_t *glyph, uint8_t *fg, uint8_t *bg, uint8_t *shown, float *fg_lab_out,
    float *bg_lab_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 1 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (basis_dim < 1 || basis_dim > MAX_BASIS_DIM) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + PICK_FUSED_WARPS - 1) / PICK_FUSED_WARPS;
    size_t smem_bytes = (size_t)basis_dim * glyphs * sizeof(float);
    int dev = 0;
    cudaGetDevice(&dev);
    int slot = (dev >= 0 && dev < 16) ? dev : 0;
    static size_t pick_fused_smem[16] = {0};
    if (smem_bytes > pick_fused_smem[slot] && smem_bytes > 40960) {
        cudaError_t err = cudaFuncSetAttribute(pick_oklab_fused_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        if (err != cudaSuccess) return (int)err;
        pick_fused_smem[slot] = smem_bytes;
    }
    pick_oklab_fused_kernel<<<blocks, PICK_FUSED_WARPS * 32, smem_bytes, stream>>>(
        cur, spatial_emb, emb_half, err_mod, err_half, mask_basis, basis_half, basis_dim, relative, keep, keep_half,
        hold, hold_half, prev_glyph, prev_fg, prev_bg, alpha_masks, a, b, c, inv_det, glyphs, prior_scale, glyph, fg,
        bg, shown, fg_lab_out, bg_lab_out, cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pick_oklab_topk(
    const uint8_t *cur, const void *spatial_emb, int emb_half, const void *err_mod, int err_half,
    const void *mask_basis_t, int basis_half, int basis_dim, const uint16_t *topk_idx, const half *topk_rel,
    const float *prev_rel, const void *keep, int keep_half, const void *hold, int hold_half,
    const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
    const float *alpha_masks, const float *a, const float *b, const float *c, const float *inv_det, int glyphs,
    float prior_scale, int64_t *glyph, uint8_t *fg, uint8_t *bg, uint8_t *shown, float *fg_lab_out,
    float *bg_lab_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 1 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (basis_dim < 1 || basis_dim > MAX_BASIS_DIM) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + PICK_FUSED_WARPS - 1) / PICK_FUSED_WARPS;
    pick_oklab_topk_kernel<<<blocks, PICK_FUSED_WARPS * 32, 0, stream>>>(
        cur, spatial_emb, emb_half, err_mod, err_half, mask_basis_t, basis_half, basis_dim,
        topk_idx, topk_rel, prev_rel, keep, keep_half, hold, hold_half, prev_glyph, prev_fg, prev_bg,
        alpha_masks, a, b, c, inv_det, glyphs, prior_scale, glyph, fg, bg, shown, fg_lab_out, bg_lab_out,
        cells, H, W);
    return (int)cudaGetLastError();
}

/* Fused uint8 (cur, prev, shown) -> 9-ch 3x3 stride-3 WMMA Conv2d + bias + SiLU directly to (N, H/3, W/3, C_out). */
#define ENC0_WARPS 4
#define ENC0_KPAD 96 /* 3 * 3 * 9 = 81 padded to 16-wide WMMA k-step */
static __global__ void pixel_enc0_tc_kernel(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                            const uint8_t *__restrict__ shown, const half *__restrict__ weight_fp16,
                                            const void *__restrict__ bias, int bias_half, void *__restrict__ out_enc,
                                            int N, int H, int W, int out_ch, int half_out) {
    __shared__ float lut_u2f[256];
    __shared__ float lut_2m1[256];
    __shared__ half patches[ENC0_WARPS][16][ENC0_KPAD]; /* 4 * 16 * 96 * 2 = 12,288 B */
    __shared__ float out_tile[ENC0_WARPS][16][16];      /* 4 * 16 * 16 * 4 = 4,096 B */

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        float u = (float)i * (1.0f / 255.0f);
        lut_u2f[i] = u;
        lut_2m1[i] = u * 2.0f - 1.0f;
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int PH = H / 3, PW = W / 3;
    int total_patches = N * PH * PW;
    int patch0 = (blockIdx.x * ENC0_WARPS + warp) * 16;
    if (patch0 >= total_patches) return;

    /* Load 16 3x3x9 patches into SMEM (9 pixels/patch = 144 pixels/warp) + zero pad [81..95]. */
    for (int idx = lane; idx < 16 * 9; idx += 32) {
        int m = idx / 9;
        int sub = idx % 9;
        int p_idx = patch0 + m;
        half *dst = &patches[warp][m][sub * 9];
        if (p_idx < total_patches) {
            int n = p_idx / (PH * PW);
            int rem = p_idx % (PH * PW);
            int py = rem / PW, px = rem % PW;
            int y = py * 3 + sub / 3;
            int x = px * 3 + sub % 3;
            size_t at = ((size_t)(n * H + y) * W + x) * 3;
            uint8_t cr = cur[at + 0], cg = cur[at + 1], cb = cur[at + 2];
            uint8_t pr = prev[at + 0], pg = prev[at + 1], pb = prev[at + 2];
            uint8_t sr = shown[at + 0], sg = shown[at + 1], sb = shown[at + 2];
            dst[0] = __float2half_rn(lut_2m1[cr]);
            dst[1] = __float2half_rn(lut_2m1[cg]);
            dst[2] = __float2half_rn(lut_2m1[cb]);
            dst[3] = __float2half_rn(lut_u2f[cr] - lut_u2f[pr]);
            dst[4] = __float2half_rn(lut_u2f[cg] - lut_u2f[pg]);
            dst[5] = __float2half_rn(lut_u2f[cb] - lut_u2f[pb]);
            dst[6] = __float2half_rn(lut_u2f[cr] - lut_u2f[sr]);
            dst[7] = __float2half_rn(lut_u2f[cg] - lut_u2f[sg]);
            dst[8] = __float2half_rn(lut_u2f[cb] - lut_u2f[sb]);
        } else {
            for (int k = 0; k < 9; k++) dst[k] = __float2half_rn(0.0f);
        }
    }
    for (int idx = lane; idx < 16 * (ENC0_KPAD - 81); idx += 32) {
        int m = idx / (ENC0_KPAD - 81);
        int k = 81 + idx % (ENC0_KPAD - 81);
        patches[warp][m][k] = __float2half_rn(0.0f);
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[ENC0_KPAD / 16];
    for (int t = 0; t < ENC0_KPAD / 16; t++) {
        wmma::load_matrix_sync(a_frag[t], &patches[warp][0][t * 16], ENC0_KPAD);
    }

    int oc_col = lane % 16;
    int m_start = lane / 16;
    for (int c0 = 0; c0 < out_ch; c0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int t = 0; t < ENC0_KPAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, weight_fp16 + (size_t)c0 * ENC0_KPAD + t * 16, ENC0_KPAD);
            wmma::mma_sync(acc, a_frag[t], b_frag, acc);
        }
        wmma::store_matrix_sync(&out_tile[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();

        int oc = c0 + oc_col;
        if (oc < out_ch) {
            float b_val = bias ? read_scalar(bias, bias_half, oc) : 0.0f;
            for (int r = 0; r < 8; r++) {
                int m = m_start + 2 * r;
                int p_idx = patch0 + m;
                if (p_idx >= total_patches) break;
                float v = out_tile[warp][m][oc_col] + b_val;
                float silu = v * __frcp_rn(1.0f + __expf(-v));
                size_t out_at = (size_t)p_idx * out_ch + oc;
                if (half_out) ((half *)out_enc)[out_at] = __float2half_rn(silu);
                else ((float *)out_enc)[out_at] = silu;
            }
        }
        __syncwarp();
    }
}

extern "C" int aniterm_pack_pix9(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, void *out_pix9,
                                 int N, int H, int W, int half_out, cudaStream_t stream) {
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    size_t total_pixels = (size_t)N * H * W;
    int aligned_4 = ((((uintptr_t)cur | (uintptr_t)prev | (uintptr_t)shown | (uintptr_t)out_pix9) % 4) == 0);
    size_t blocks_needed = (total_pixels + 511) / 512;
    int blocks = (int)(blocks_needed > 65535 ? 65535 : blocks_needed);
    pack_pix9_kernel<<<blocks, THREADS, 0, stream>>>(cur, prev, shown, out_pix9, total_pixels, half_out, aligned_4);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pixel_enc0(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown,
                                  const half *weight_fp16, const void *bias, int bias_half, void *out_enc, int N,
                                  int H, int W, int out_ch, int half_out, cudaStream_t stream) {
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W || out_ch < 1) {
        return (int)cudaErrorInvalidValue;
    }
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int total_patches = N * (H / 3) * (W / 3);
    int blocks = (total_patches + ENC0_WARPS * 16 - 1) / (ENC0_WARPS * 16);
    pixel_enc0_tc_kernel<<<blocks, ENC0_WARPS * 32, 0, stream>>>(cur, prev, shown, weight_fp16, bias, bias_half,
                                                                 out_enc, N, H, W, out_ch, half_out);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_oklab_apply_render(const int64_t *glyph, const float *fg_lab, const float *bg_lab,
                                          const void *d_lab, int d_half, int shift_mode, const void *hold,
                                          int hold_half, const int64_t *prev_glyph, const uint8_t *prev_fg,
                                          const uint8_t *prev_bg, const float *alpha_masks, uint8_t *fg_out,
                                          uint8_t *bg_out, uint8_t *shown, int N, int H, int W, cudaStream_t stream) {
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + 7) / 8;
    oklab_apply_render_kernel<<<blocks, 256, 0, stream>>>(glyph, fg_lab, bg_lab, d_lab, d_half, shift_mode, hold,
                                                          hold_half, prev_glyph, prev_fg, prev_bg, alpha_masks,
                                                          fg_out, bg_out, shown, cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_render_shown(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, const void *masks,
                                    int is_alpha, uint8_t *shown, int N, int H, int W, cudaStream_t stream) {
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + 7) / 8;
    render_shown_kernel<<<blocks, 256, 0, stream>>>(glyph, fg, bg, masks, is_alpha, shown, cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_pick_oklab_rerank(
    const uint8_t *cur, const void *cell_h, int cell_h_half, const void *cell_out, int cell_out_half,
    const void *err_mod, int err_half, const void *cand_h, int cand_half,
    const void *w_rel, int w_half, const void *w_inv, const void *w_prev, int rerank_dim,
    const uint16_t *topk_idx, const half *topk_rel, const float *prev_rel,
    const void *keep, int keep_half, const void *hold, int hold_half,
    const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
    const float *alpha_masks, const float *a, const float *b, const float *c, const float *inv_det,
    int glyphs, float prior_scale, int64_t *glyph_out, uint8_t *fg_out, uint8_t *bg_out, uint8_t *shown,
    float *fg_lab_out, float *bg_lab_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (rerank_dim < 1 || rerank_dim > MAX_BASIS_DIM) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + PICK_FUSED_WARPS - 1) / PICK_FUSED_WARPS;
    pick_oklab_rerank_kernel<<<blocks, PICK_FUSED_WARPS * 32, 0, stream>>>(
        cur, cell_h, cell_h_half, cell_out, cell_out_half, err_mod, err_half, cand_h, cand_half,
        w_rel, w_half, w_inv, w_prev, rerank_dim, topk_idx, topk_rel, prev_rel,
        keep, keep_half, hold, hold_half, prev_glyph, prev_fg, prev_bg,
        alpha_masks, a, b, c, inv_det, glyphs, prior_scale,
        glyph_out, fg_out, bg_out, shown, fg_lab_out, bg_lab_out, cells, H, W);
    return (int)cudaGetLastError();
}
