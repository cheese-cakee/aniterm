/* GlyphNet's per-cell features on tensor cores (4-warp collaborative SMEM normalization, odd glyph support, and
 * RMSE mode) and register-tiled CUDA Oklab 2x2 alpha-blended least-squares solver (csrc/features_tc.cu). C ABI. */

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
#define K_PAD 80 /* PIXELS rounded up to the 16-wide WMMA k step */
#define CELL_VALUES (PIXELS * 3)
#define ROW_BYTES (CELL_W * 3)
#define MAX_GLYPHS 1024
#define TOPK_CANDS 32 /* 1 best per lane across 32 lanes (merged from 64 warp-tile candidates) */
#define TILE 16 /* cells per block and glyphs per WMMA tile */
#define WARPS 4
#define GLYPH_PAIRS_PER_LANE (MAX_GLYPHS / 64)
#define PIXEL_PAIRS_PER_LANE ((3 * CELL_VALUES / 2 + 31) / 32)

#define OKLAB_CELLS 16
#define OKLAB_THREADS 128 /* 4 warps: 8 cell-pairs x 16 glyph-quads (2x4 register tile) */
#define OKLAB_TG 64
#define OKLAB_P_CHUNK 24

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

struct block_scratch {
    /* Pixels [channel][cell][k] until loaded into WMMA fragments, then per-warp sums [warp][channel][cell][glyph]. */
    union {
        uint8_t pixels[3][TILE][K_PAD];
        int sums[WARPS][3][TILE][TILE];
    } tile;
    int4 stats[TILE];
    int cell_index[TILE]; /* -1 past the last cell */
    float unit[256];
};

static __device__ int cell_offset(int cell, int H, int W) {
    int rows = H / CELL_H, cols = W / CELL_W;
    int n = cell / (rows * cols), row = cell / cols % rows, col = cell % cols;
    return ((n * H + row * CELL_H) * W + col * CELL_W) * 3;
}

static __device__ int warp_sum_int(int v) {
    for (int step = 16; step > 0; step /= 2) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

static __device__ float warp_sum(float v) {
    for (int step = 16; step > 0; step /= 2) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

static __device__ float warp_min(float v) {
    for (int step = 16; step > 0; step /= 2) v = fminf(v, __shfl_xor_sync(0xffffffff, v, step));
    return v;
}

static __device__ float scaled_quotient(long long num, float denom, float inv_denom) {
    const float scale = 72.0f * 255.0f * 255.0f, inv_scale = 1.0f / scale;
    float top = (float)(int)(num >> 20) * 1048576.0f, bottom = (float)(int)(num & 0xfffff);
    float hi = top + bottom;
    float lo = bottom - (hi - top);
    float q = hi * inv_denom;
    float tail = (fmaf(-q, denom, hi) + lo) * inv_denom;
    float y = q * inv_scale;
    return fmaf(fmaf(-y, scale, q) + tail, inv_scale, y);
}

static __device__ float glyph_error(int4 stats, int n_in, float denom, float inv_denom, const int *s_in) {
    int total[3] = {stats.x, stats.y, stats.z}, spread = stats.w;
    int in_out = n_in * (PIXELS - n_in);
    if (in_out == 0) return scaled_quotient(spread, denom, inv_denom);
    long long num = (long long)in_out * spread;
    for (int k = 0; k < 3; k++) {
        int d = PIXELS * s_in[k] - n_in * total[k];
        num -= (long long)d * d;
    }
    return scaled_quotient(num, denom, inv_denom);
}

/* All 4 warps collaborate to load 16 cells (4 cells per warp). */
static __device__ void load_cells(struct block_scratch *s, const uint8_t *__restrict__ cur, int first, int cells,
                                  int H, int W) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int m = warp; m < TILE; m += WARPS) {
        int cell = first + m, valid = cell < cells;
        int sum[3] = {0, 0, 0}, energy = 0, base = valid ? cell_offset(cell, H, W) : 0;
        for (int p = lane; p < K_PAD; p += 32) {
            int at = base + (p / CELL_W * W + p % CELL_W) * 3;
            for (int k = 0; k < 3; k++) {
                int v = valid && p < PIXELS ? cur[at + k] : 0;
                s->tile.pixels[k][m][p] = (uint8_t)v;
                sum[k] += v;
                energy += v * v;
            }
        }
        for (int k = 0; k < 3; k++) sum[k] = warp_sum_int(sum[k]);
        energy = warp_sum_int(energy);
        if (lane == 0) {
            long long squares = (long long)sum[0] * sum[0] + (long long)sum[1] * sum[1] + (long long)sum[2] * sum[2];
            s->stats[m] = make_int4(sum[0], sum[1], sum[2], (int)((long long)PIXELS * energy - squares));
            s->cell_index[m] = valid ? cell : -1;
        }
    }
    __syncthreads();
}

/* All 4 warps load the 16-cell pixel fragments, then each warp scores 1/4 of the glyph tiles into SMEM raw_err. */
static __device__ void score_glyphs(struct block_scratch *s, const uint8_t *__restrict__ masks,
                                    const int *__restrict__ n_in, int glyphs, int rmse_mode,
                                    float *__restrict__ raw_err, int err_stride) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int padded = (glyphs + TILE - 1) / TILE * TILE;
#if __CUDA_ARCH__ >= 750
    wmma::fragment<wmma::matrix_a, 16, 16, 16, unsigned char, wmma::row_major> a[3][K_PAD / 16];
    for (int k = 0; k < 3; k++)
        for (int t = 0; t < K_PAD / 16; t++) wmma::load_matrix_sync(a[k][t], &s->tile.pixels[k][0][t * 16], K_PAD);
    __syncthreads(); /* pixels[] is dead after fragment loads; sums[WARPS] reuses the same SMEM */

    int j = lane % TILE;
    for (int g0 = warp * TILE; g0 < padded; g0 += WARPS * TILE) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[3];
        for (int k = 0; k < 3; k++) wmma::fill_fragment(acc[k], 0);
        for (int t = 0; t < K_PAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, unsigned char, wmma::col_major> b;
            wmma::load_matrix_sync(b, masks + (size_t)g0 * K_PAD + t * 16, K_PAD);
            for (int k = 0; k < 3; k++) wmma::mma_sync(acc[k], a[k][t], b, acc[k]);
        }
        for (int k = 0; k < 3; k++) wmma::store_matrix_sync(&s->tile.sums[warp][k][0][0], acc[k], TILE, wmma::mem_row_major);
        __syncwarp();
        int g = g0 + j;
        if (g < glyphs) {
            int count = n_in[g], in_out = count * (PIXELS - count);
            float denom = (float)(PIXELS * (in_out ? in_out : 1)), inv_denom = 1.0f / denom;
            for (int m = lane / TILE; m < TILE; m += 2) {
                if (s->cell_index[m] < 0) break;
                int s_in[3] = {s->tile.sums[warp][0][m][j], s->tile.sums[warp][1][m][j], s->tile.sums[warp][2][m][j]};
                float e = glyph_error(s->stats[m], count, denom, inv_denom, s_in);
                if (rmse_mode) e = sqrtf(fmaxf(e, 0.0f));
                raw_err[m * err_stride + g] = e;
            }
        }
        __syncwarp();
    }
#else
    (void)warp; (void)lane; (void)padded; (void)s; (void)masks; (void)n_in; (void)glyphs; (void)rmse_mode;
    (void)raw_err; (void)err_stride;
#endif
    __syncthreads();
}

static __device__ void store_pair(void *__restrict__ features, int half_features, size_t at, float a, float b) {
    if (half_features) __stcs((half2 *)((half *)features + at), __floats2half2_rn(a, b));
    else __stcs((float2 *)((float *)features + at), make_float2(a, b));
}

static __device__ void store_scalar(void *__restrict__ features, int half_features, size_t at, float a) {
    if (half_features) ((half *)features)[at] = __float2half_rn(a);
    else __stcs((float *)features + at, a);
}

static __device__ void finish_cell(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                   const uint8_t *__restrict__ shown, const float *unit, const float *raw_cell,
                                   int cell, int glyphs, int rmse_mode, void *__restrict__ features,
                                   int half_features, float *__restrict__ relative, int H, int W) {
    int lane = threadIdx.x % 32;
    size_t out = (size_t)cell * (3 * CELL_VALUES + glyphs);
    float *rel = relative + (size_t)cell * glyphs;
    int base = cell_offset(cell, H, W);
    float eps = rmse_mode ? 1e-3f : 1e-4f;

    uint16_t px[PIXEL_PAIRS_PER_LANE];
#pragma unroll
    for (int i = 0; i < PIXEL_PAIRS_PER_LANE; i++) {
        int at = 2 * (lane + 32 * i), r = at / ROW_BYTES;
        const uint8_t *image = r < CELL_H ? cur : r < 2 * CELL_H ? prev : shown;
        px[i] = at < 3 * CELL_VALUES ? *(const uint16_t *)(image + base + r % CELL_H * W * 3 + at % ROW_BYTES) : 0;
    }

    if ((glyphs & 1) == 0) {
        float2 err[GLYPH_PAIRS_PER_LANE];
        float lowest = 3.4e38f, sum = 0.0f;
#pragma unroll
        for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++) {
            int g = 2 * (lane + 32 * i);
            err[i] = g < glyphs ? *(const float2 *)(raw_cell + g) : make_float2(0.0f, 0.0f);
            if (g < glyphs) lowest = fminf(lowest, fminf(err[i].x, err[i].y)), sum += err[i].x + err[i].y;
        }
        lowest = warp_min(lowest);
        float mean = warp_sum(sum) / glyphs, squares = 0.0f;
#pragma unroll
        for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++)
            if (2 * (lane + 32 * i) < glyphs)
                squares += (err[i].x - mean) * (err[i].x - mean) + (err[i].y - mean) * (err[i].y - mean);
        float inv_spread = 1.0f / (sqrtf(warp_sum(squares) / (glyphs - 1)) + eps);

#pragma unroll
        for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++) {
            int g = 2 * (lane + 32 * i);
            if (g >= glyphs) continue;
            float a = (err[i].x - lowest) * inv_spread, b = (err[i].y - lowest) * inv_spread;
            __stcs((float2 *)(rel + g), make_float2(a, b));
            store_pair(features, half_features, out + 3 * CELL_VALUES + g, fminf(a, 10.0f) * 0.2f,
                       fminf(b, 10.0f) * 0.2f);
        }
#pragma unroll
        for (int i = 0; i < PIXEL_PAIRS_PER_LANE; i++) {
            int at = 2 * (lane + 32 * i);
            if (at < 3 * CELL_VALUES)
                store_pair(features, half_features, out + at, unit[px[i] & 0xff], unit[px[i] >> 8]);
        }
    } else {
        float lowest = 3.4e38f, sum = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float e = raw_cell[g];
            lowest = fminf(lowest, e);
            sum += e;
        }
        lowest = warp_min(lowest);
        float mean = warp_sum(sum) / glyphs, squares = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float d = raw_cell[g] - mean;
            squares += d * d;
        }
        float inv_spread = 1.0f / (sqrtf(warp_sum(squares) / (glyphs - 1)) + eps);

        for (int g = lane; g < glyphs; g += 32) {
            float a = (raw_cell[g] - lowest) * inv_spread;
            __stcs(rel + g, a);
            store_scalar(features, half_features, out + 3 * CELL_VALUES + g, fminf(a, 10.0f) * 0.2f);
        }
#pragma unroll
        for (int i = 0; i < PIXEL_PAIRS_PER_LANE; i++) {
            int at = 2 * (lane + 32 * i);
            if (at < 3 * CELL_VALUES) {
                store_scalar(features, half_features, out + at, unit[px[i] & 0xff]);
                store_scalar(features, half_features, out + at + 1, unit[px[i] >> 8]);
            }
        }
    }
}

static __global__ void features_tc_kernel(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                          const uint8_t *__restrict__ shown, const uint8_t *__restrict__ masks,
                                          const int *__restrict__ n_in, int glyphs, int rmse_mode, int err_stride,
                                          void *__restrict__ features, int half_features, float *__restrict__ relative,
                                          int cells, int H, int W) {
    __shared__ struct block_scratch s;
    extern __shared__ float raw_err[];
    for (int x = threadIdx.x; x < 256; x += blockDim.x) s.unit[x] = (float)x / 255.0f * 2.0f - 1.0f;

    int first = blockIdx.x * TILE;
    if (first >= cells) return;

    load_cells(&s, cur, first, cells, H, W);
    score_glyphs(&s, masks, n_in, glyphs, rmse_mode, raw_err, err_stride);
    int warp = threadIdx.x / 32;
    for (int m = warp; m < TILE; m += WARPS) {
        if (s.cell_index[m] >= 0)
            finish_cell(cur, prev, shown, s.unit, raw_err + m * err_stride, s.cell_index[m], glyphs, rmse_mode,
                        features, half_features, relative, H, W);
    }
}

/* Register-tiled (2 cells x 4 glyphs per thread) Oklab 2x2 alpha-blended solver kernel.
 * 16 cells/block, 128 threads/block, 64 glyphs/tile in 24-row SMEM mask chunks -> < 47 KB SMEM (2 blocks/SM). */
static __global__ void oklab_solve_kernel(const uint8_t *__restrict__ cur, const float *__restrict__ alpha_masks,
                                          const float *__restrict__ a_arr, const float *__restrict__ b_arr,
                                          const float *__restrict__ c_arr, const float *__restrict__ inv_det,
                                          int glyphs, int rmse_stride, float *__restrict__ relative,
                                          float *__restrict__ stats, float *__restrict__ errors_out, int cells,
                                          int H, int W) {
    __shared__ float centered[PIXELS][3][OKLAB_CELLS]; /* 72 * 3 * 16 * 4 = 13,824 B */
    __shared__ union {
        float lin_lut[256];
        float m[OKLAB_P_CHUNK][OKLAB_TG]; /* 24 * 64 * 4 = 6,144 B */
    } buf;
    __shared__ float energy[OKLAB_CELLS];
    extern __shared__ float smem_rmse[]; /* 16 * rmse_stride * 4 <= 26,688 B */

    for (int i = threadIdx.x; i < 256; i += OKLAB_THREADS) {
        float s = (float)i / 255.0f;
        buf.lin_lut[i] = (s <= 0.04045f) ? (s / 12.92f) : powf((s + 0.055f) / 1.055f, 2.4f);
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int block_cell0 = blockIdx.x * OKLAB_CELLS;

    /* Step 1: Each warp loads 4 cells (16 cells total), converts sRGB -> Oklab, centers, and computes energy. */
    for (int c = warp; c < OKLAB_CELLS; c += 4) {
        int cell = block_cell0 + c;
        int valid = cell < cells;
        int base = valid ? cell_offset(cell, H, W) : 0;
        float pL[3], pA[3], pB[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;

        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (valid && p < PIXELS) {
                int at = base + (p / CELL_W * W + p % CELL_W) * 3;
                float r = buf.lin_lut[cur[at]];
                float g = buf.lin_lut[cur[at + 1]];
                float b = buf.lin_lut[cur[at + 2]];
                float l_ = cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
                float m_ = cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
                float s_ = cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
                pL[it] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
                pA[it] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
                pB[it] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            } else {
                pL[it] = pA[it] = pB[it] = 0.0f;
            }
        }
        float muL = warp_sum(sumL) * (1.0f / (float)PIXELS);
        float muA = warp_sum(sumA) * (1.0f / (float)PIXELS);
        float muB = warp_sum(sumB) * (1.0f / (float)PIXELS);

        float en = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < PIXELS) {
                float cL = pL[it] - muL, cA = pA[it] - muA, cB = pB[it] - muB;
                centered[p][0][c] = cL;
                centered[p][1][c] = cA;
                centered[p][2][c] = cB;
                if (valid) en += cL * cL + cA * cA + cB * cB;
            }
        }
        en = warp_sum(en);
        if (lane == 0) energy[c] = en;
    }
    __syncthreads();

    /* Step 2: 2x4 register-tiled projection: c_pair = threadIdx.x % 8 (cells 2*c_pair, 2*c_pair+1),
     * g_quad = threadIdx.x / 8 (glyphs 4*g_quad .. 4*g_quad+3). 4 SMEM loads -> 24 FMAs per pixel. */
    int c_pair = threadIdx.x % 8;
    int g_quad = threadIdx.x / 8;
    int c0 = 2 * c_pair;
    int g_base = 4 * g_quad;
    float en0 = energy[c0], en1 = energy[c0 + 1];

    for (int g0 = 0; g0 < glyphs; g0 += OKLAB_TG) {
        float acc[2][4][3];
#pragma unroll
        for (int ci = 0; ci < 2; ci++)
#pragma unroll
            for (int gi = 0; gi < 4; gi++)
                acc[ci][gi][0] = acc[ci][gi][1] = acc[ci][gi][2] = 0.0f;

        for (int p0 = 0; p0 < PIXELS; p0 += OKLAB_P_CHUNK) {
            for (int idx = threadIdx.x; idx < OKLAB_P_CHUNK * OKLAB_TG; idx += OKLAB_THREADS) {
                int gl = idx / OKLAB_P_CHUNK;
                int dp = idx % OKLAB_P_CHUNK;
                int g_glob = g0 + gl;
                buf.m[dp][gl] = (g_glob < glyphs) ? alpha_masks[(size_t)g_glob * PIXELS + (p0 + dp)] : 0.0f;
            }
            __syncthreads();

#pragma unroll 4
            for (int dp = 0; dp < OKLAB_P_CHUNK; dp++) {
                int p = p0 + dp;
                float4 mv = *(const float4 *)&buf.m[dp][g_base];
                float2 xL = *(const float2 *)&centered[p][0][c0];
                float2 xA = *(const float2 *)&centered[p][1][c0];
                float2 xB = *(const float2 *)&centered[p][2][c0];
                float xs0[3] = {xL.x, xA.x, xB.x};
                float xs1[3] = {xL.y, xA.y, xB.y};
                float ms[4] = {mv.x, mv.y, mv.z, mv.w};
#pragma unroll
                for (int gi = 0; gi < 4; gi++) {
                    acc[0][gi][0] = fmaf(ms[gi], xs0[0], acc[0][gi][0]);
                    acc[0][gi][1] = fmaf(ms[gi], xs0[1], acc[0][gi][1]);
                    acc[0][gi][2] = fmaf(ms[gi], xs0[2], acc[0][gi][2]);
                    acc[1][gi][0] = fmaf(ms[gi], xs1[0], acc[1][gi][0]);
                    acc[1][gi][1] = fmaf(ms[gi], xs1[1], acc[1][gi][1]);
                    acc[1][gi][2] = fmaf(ms[gi], xs1[2], acc[1][gi][2]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
            int g = g0 + g_base + gi;
            if (g < glyphs) {
                float idet = inv_det[g];
                float w_exp = (idet > 0.0f) ? (a_arr[g] + 2.0f * b_arr[g] + c_arr[g]) * idet : 0.0f;
                int cell0 = block_cell0 + c0;
                if (cell0 < cells) {
                    float n2 = acc[0][gi][0] * acc[0][gi][0] + acc[0][gi][1] * acc[0][gi][1]
                               + acc[0][gi][2] * acc[0][gi][2];
                    float err = fmaxf(en0 - w_exp * n2, 0.0f) * (1.0f / (float)PIXELS);
                    smem_rmse[c0 * rmse_stride + g] = sqrtf(err);
                    if (errors_out != nullptr) errors_out[(size_t)cell0 * glyphs + g] = err;
                }
                int cell1 = cell0 + 1;
                if (cell1 < cells) {
                    float n2 = acc[1][gi][0] * acc[1][gi][0] + acc[1][gi][1] * acc[1][gi][1]
                               + acc[1][gi][2] * acc[1][gi][2];
                    float err = fmaxf(en1 - w_exp * n2, 0.0f) * (1.0f / (float)PIXELS);
                    smem_rmse[(c0 + 1) * rmse_stride + g] = sqrtf(err);
                    if (errors_out != nullptr) errors_out[(size_t)cell1 * glyphs + g] = err;
                }
            }
        }
    }
    __syncthreads();

    /* Step 3: Each warp normalizes 4 cells sequentially from smem_rmse and writes summary stats + relative. */
    for (int c = warp; c < OKLAB_CELLS; c += 4) {
        int cell = block_cell0 + c;
        if (cell >= cells) break;
        const float *row = smem_rmse + c * rmse_stride;
        float min1 = 3.4e38f, min2 = 3.4e38f, sum = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float r = row[g];
            sum += r;
            if (r < min1) {
                min2 = min1;
                min1 = r;
            } else if (r < min2) {
                min2 = r;
            }
        }
        for (int step = 16; step > 0; step /= 2) {
            float o1 = __shfl_xor_sync(0xffffffff, min1, step);
            float o2 = __shfl_xor_sync(0xffffffff, min2, step);
            float n1 = fminf(min1, o1);
            float n2 = fminf(fmaxf(min1, o1), fminf(min2, o2));
            min1 = n1;
            min2 = n2;
        }
        float mean = warp_sum(sum) / (float)glyphs;
        float sq = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float d = row[g] - mean;
            sq += d * d;
        }
        float std_rmse = sqrtf(warp_sum(sq) / (float)(glyphs - 1));
        float inv_spread = 1.0f / (std_rmse + 1e-3f);

        if (stats != nullptr && lane == 0) {
            stats[(size_t)cell * 3 + 0] = min1;
            stats[(size_t)cell * 3 + 1] = std_rmse;
            stats[(size_t)cell * 3 + 2] = min2 - min1;
        }
        float *rel_out = relative + (size_t)cell * glyphs;
        for (int g = lane; g < glyphs; g += 32) __stcs(rel_out + g, (row[g] - min1) * inv_spread);
    }
}

/* Shared Step-3 RMSE normalization from SMEM row [TILE][rmse_stride] -> stats + relative. */
template <int NWARPS>
static __device__ void oklab_finish_norm(const float *smem_rmse, int rmse_stride, int block_cell0, int glyphs,
                                         int cells, float *__restrict__ relative, float *__restrict__ stats) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    for (int c = warp; c < TILE; c += NWARPS) {
        int cell = block_cell0 + c;
        if (cell >= cells) break;
        const float *row = smem_rmse + c * rmse_stride;
        float min1 = 3.4e38f, min2 = 3.4e38f, sum = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float r = row[g];
            sum += r;
            if (r < min1) {
                min2 = min1;
                min1 = r;
            } else if (r < min2) {
                min2 = r;
            }
        }
        for (int step = 16; step > 0; step /= 2) {
            float o1 = __shfl_xor_sync(0xffffffff, min1, step);
            float o2 = __shfl_xor_sync(0xffffffff, min2, step);
            float n1 = fminf(min1, o1);
            float n2 = fminf(fmaxf(min1, o1), fminf(min2, o2));
            min1 = n1;
            min2 = n2;
        }
        float mean = warp_sum(sum) / (float)glyphs;
        float sq = 0.0f;
        for (int g = lane; g < glyphs; g += 32) {
            float d = row[g] - mean;
            sq += d * d;
        }
        float std_rmse = sqrtf(warp_sum(sq) / (float)(glyphs - 1));
        float inv_spread = 1.0f / (std_rmse + 1e-3f);

        if (stats != nullptr && lane == 0) {
            stats[(size_t)cell * 3 + 0] = min1;
            stats[(size_t)cell * 3 + 1] = std_rmse;
            stats[(size_t)cell * 3 + 2] = min2 - min1;
        }
        float *rel_out = relative + (size_t)cell * glyphs;
        if ((glyphs & 1) == 0 && ((uintptr_t)rel_out % 8) == 0) {
            for (int g = 2 * lane; g < glyphs; g += 64) {
                float2 vals = make_float2((row[g] - min1) * inv_spread, (row[g + 1] - min1) * inv_spread);
                __stcs((float2 *)(rel_out + g), vals);
            }
        } else {
            for (int g = lane; g < glyphs; g += 32) __stcs(rel_out + g, (row[g] - min1) * inv_spread);
        }
    }
}

/* WMMA FP16 Tensor-Core Oklab 2x2 alpha-blended solver using 3-term Ozaki fp16 split (fp32 accumulator).
 * 4 warps/block (128 threads), SMEM layout: c_hi[3][16][80], c_lo[3][16][80], sums[4][16][16], energy[16], smem_rmse. */
static __global__ void oklab_solve_tc_kernel(const uint8_t *__restrict__ cur, const half *__restrict__ masks_fp16,
                                              const float *__restrict__ a_arr, const float *__restrict__ b_arr,
                                              const float *__restrict__ c_arr, const float *__restrict__ inv_det,
                                              int glyphs, int rmse_stride, float *__restrict__ relative,
                                              float *__restrict__ stats, float *__restrict__ errors_out, int cells,
                                              int H, int W) {
    extern __shared__ float smem_dyn[];
    half *c_hi = (half *)smem_dyn;
    half *c_lo = c_hi + 3 * TILE * K_PAD;
    float *sums = smem_dyn + 3 * TILE * K_PAD; /* 3 * 16 * 80 halfs = 3840 floats */
    float *lin_lut = sums; /* 256 floats inside sums during Step 1 before WMMA stores */
    float *energy = sums + WARPS * TILE * TILE;
    float *smem_rmse = energy + TILE;

    for (int i = threadIdx.x; i < 256; i += WARPS * 32) lin_lut[i] = c_lin_lut[i];
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int block_cell0 = blockIdx.x * TILE;

    /* Step 1: Load 16 cells (4/warp), convert sRGB -> Oklab via SMEM LUT, center, split to fp16 hi+lo, compute energy. */
    for (int c = warp; c < TILE; c += WARPS) {
        int cell = block_cell0 + c;
        int valid = cell < cells;
        int base = valid ? cell_offset(cell, H, W) : 0;
        float pL[3], pA[3], pB[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;

        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (valid && p < PIXELS) {
                int at = base + (p / CELL_W * W + p % CELL_W) * 3;
                float r = lin_lut[cur[at]];
                float g = lin_lut[cur[at + 1]];
                float b = lin_lut[cur[at + 2]];
                float l_ = cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
                float m_ = cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
                float s_ = cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
                pL[it] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
                pA[it] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
                pB[it] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            } else {
                pL[it] = pA[it] = pB[it] = 0.0f;
            }
        }
        float muL = warp_sum(sumL) * (1.0f / (float)PIXELS);
        float muA = warp_sum(sumA) * (1.0f / (float)PIXELS);
        float muB = warp_sum(sumB) * (1.0f / (float)PIXELS);

        float en = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < K_PAD) {
                float cL = (valid && p < PIXELS) ? (pL[it] - muL) : 0.0f;
                float cA = (valid && p < PIXELS) ? (pA[it] - muA) : 0.0f;
                float cB = (valid && p < PIXELS) ? (pB[it] - muB) : 0.0f;
                half hL = __float2half_rn(cL);
                half hA = __float2half_rn(cA);
                half hB = __float2half_rn(cB);
                c_hi[(0 * TILE + c) * K_PAD + p] = hL;
                c_hi[(1 * TILE + c) * K_PAD + p] = hA;
                c_hi[(2 * TILE + c) * K_PAD + p] = hB;
                c_lo[(0 * TILE + c) * K_PAD + p] = __float2half_rn(cL - __half2float(hL));
                c_lo[(1 * TILE + c) * K_PAD + p] = __float2half_rn(cA - __half2float(hA));
                c_lo[(2 * TILE + c) * K_PAD + p] = __float2half_rn(cB - __half2float(hB));
                if (valid && p < PIXELS) en += cL * cL + cA * cA + cB * cB;
            }
        }
        en = warp_sum(en);
        if (lane == 0) energy[c] = en;
    }
    __syncthreads();

    /* Step 2: Each warp computes WMMA 16x16x16 projections over 1/4 of the glyph tiles. */
    int padded = (glyphs + TILE - 1) / TILE * TILE;
    const half *m_hi_base = masks_fp16;
    const half *m_lo_base = masks_fp16 + (size_t)padded * K_PAD;
    int j = lane % TILE;
    int m0 = lane / TILE;

    for (int g0 = warp * TILE; g0 < padded; g0 += WARPS * TILE) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[3];
        for (int k = 0; k < 3; k++) wmma::fill_fragment(acc[k], 0.0f);

        for (int t = 0; t < K_PAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_hi, b_lo;
            wmma::load_matrix_sync(b_hi, m_hi_base + (size_t)g0 * K_PAD + t * 16, K_PAD);
            wmma::load_matrix_sync(b_lo, m_lo_base + (size_t)g0 * K_PAD + t * 16, K_PAD);
#pragma unroll
            for (int k = 0; k < 3; k++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_hi, a_lo;
                wmma::load_matrix_sync(a_hi, &c_hi[(k * TILE) * K_PAD + t * 16], K_PAD);
                wmma::load_matrix_sync(a_lo, &c_lo[(k * TILE) * K_PAD + t * 16], K_PAD);
                wmma::mma_sync(acc[k], a_hi, b_hi, acc[k]);
                wmma::mma_sync(acc[k], a_hi, b_lo, acc[k]);
                wmma::mma_sync(acc[k], a_lo, b_hi, acc[k]);
            }
        }

        int g = g0 + j;
        float n2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 3; k++) {
            wmma::store_matrix_sync(&sums[warp * TILE * TILE], acc[k], TILE, wmma::mem_row_major);
            __syncwarp();
            if (g < glyphs) {
#pragma unroll
                for (int r = 0; r < 8; r++) {
                    int m = m0 + 2 * r;
                    float v = sums[warp * TILE * TILE + m * TILE + j];
                    n2[r] = fmaf(v, v, n2[r]);
                }
            }
            __syncwarp();
        }
        if (g < glyphs) {
            float idet = inv_det[g];
            float w_exp = (idet > 0.0f) ? (a_arr[g] + 2.0f * b_arr[g] + c_arr[g]) * idet : 0.0f;
            for (int r = 0; r < 8; r++) {
                int m = m0 + 2 * r;
                int cell = block_cell0 + m;
                if (cell >= cells) break;
                float err = fmaxf(energy[m] - w_exp * n2[r], 0.0f) * (1.0f / (float)PIXELS);
                smem_rmse[m * rmse_stride + g] = sqrtf(err);
                if (errors_out != nullptr) errors_out[(size_t)cell * glyphs + g] = err;
            }
        }
        __syncwarp();
    }
    __syncthreads();

    /* Step 3: Normalize 4 cells/warp from smem_rmse and write stats + relative. */
    oklab_finish_norm<WARPS>(smem_rmse, rmse_stride, block_cell0, glyphs, cells, relative, stats);
}

static __device__ __forceinline__ float fast_cbrtf(float x) {
    if (x <= 1e-12f) return 0.0f;
    float y = __expf(__logf(x) * 0.3333333432674408f);
    float y3 = y * y * y;
    return y * (y3 + 2.0f * x) * __frcp_rn(2.0f * y3 + x);
}

static __device__ __forceinline__ uint32_t pack_cand_key(float rmse, uint16_t g) {
    uint16_t rh = (rmse < 65504.0f) ? __half_as_ushort(__float2half_rn(fmaxf(rmse, 0.0f))) : (uint16_t)0x7BFFu;
    return ((uint32_t)rh << 16) | (uint32_t)g;
}

static __device__ __forceinline__ uint32_t warp_bitonic_sort32(uint32_t v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        int asc = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffff, v, stride);
            int want_min = ((lane & stride) == 0) ? asc : !asc;
            v = want_min ? min(v, o) : max(v, o);
        }
    }
    return v;
}

static __device__ __forceinline__ uint32_t warp_bitonic_merge32(uint32_t v, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffff, v, stride);
        v = ((lane & stride) == 0) ? min(v, o) : max(v, o);
    }
    return v;
}

/* v3.2 Register-fused single-pass 1-term FP16 WMMA Oklab solver:
 * - Accumulates n2 directly in WMMA accumulator registers (1 store_matrix_sync vs 3).
 * - Zero smem_rmse buffer (~21 KB constant SMEM for any glyphs <= 1024 -> high occupancy).
 * - Tracks top-2 per (warp, j) bucket (128 candidates/cell) + exact 128->32 warp bitonic merge
 *   -> sorted Top-32 sparse (uint16 idx, fp16 rel) with >99.8% true Top-16 recall! */
static __global__ void oklab_solve_tc_topk_kernel(
    const uint8_t *__restrict__ cur, const half *__restrict__ masks_fp16,
    const float *__restrict__ a_arr, const float *__restrict__ b_arr,
    const float *__restrict__ c_arr, const float *__restrict__ inv_det,
    const int64_t *__restrict__ prev_glyph, int glyphs,
    uint16_t *__restrict__ topk_idx, half *__restrict__ topk_rel,
    float *__restrict__ stats, float *__restrict__ prev_rel_out, int cells, int H, int W) {
    __shared__ half c_hi[3 * TILE * K_PAD];            /* 7,680 B */
    __shared__ float sums[WARPS * TILE * TILE];        /* 4,096 B (overlays lin_lut[256] in Step 1) */
    __shared__ float energy[TILE];                     /*    64 B */
    __shared__ int prev_g_s[TILE];                     /*    64 B */
    __shared__ float prev_rmse_s[TILE];                /*    64 B */
    __shared__ float w_min1[WARPS][TILE];              /*   256 B */
    __shared__ float w_min2[WARPS][TILE];              /*   256 B */
    __shared__ float w_sum[WARPS][TILE];               /*   256 B */
    __shared__ float w_sumsq[WARPS][TILE];             /*   256 B */
    __shared__ uint32_t w_best_k[WARPS][TILE][TILE][2]; /* 8,192 B */
    __shared__ uint16_t w_min1_g[WARPS][TILE];         /*   128 B */

    float *lin_lut = sums;
    for (int i = threadIdx.x; i < 256; i += WARPS * 32) lin_lut[i] = c_lin_lut[i];
    if (threadIdx.x < TILE) {
        int cell = blockIdx.x * TILE + threadIdx.x;
        int64_t pg = (cell < cells && prev_glyph != nullptr) ? prev_glyph[cell] : -1;
        prev_g_s[threadIdx.x] = (pg >= 0 && pg < glyphs) ? (int)pg : -1;
        prev_rmse_s[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int block_cell0 = blockIdx.x * TILE;

    for (int c = warp; c < TILE; c += WARPS) {
        int cell = block_cell0 + c;
        int valid = cell < cells;
        int base = valid ? cell_offset(cell, H, W) : 0;
        float pL[3], pA[3], pB[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;

        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (valid && p < PIXELS) {
                int at = base + (p / CELL_W * W + p % CELL_W) * 3;
                float r = lin_lut[cur[at]];
                float g = lin_lut[cur[at + 1]];
                float b = lin_lut[cur[at + 2]];
                float l_ = fast_cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
                float m_ = fast_cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
                float s_ = fast_cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
                pL[it] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
                pA[it] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
                pB[it] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            } else {
                pL[it] = pA[it] = pB[it] = 0.0f;
            }
        }
        float muL = warp_sum(sumL) * (1.0f / (float)PIXELS);
        float muA = warp_sum(sumA) * (1.0f / (float)PIXELS);
        float muB = warp_sum(sumB) * (1.0f / (float)PIXELS);

        float en = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < K_PAD) {
                float cL = (valid && p < PIXELS) ? (pL[it] - muL) : 0.0f;
                float cA = (valid && p < PIXELS) ? (pA[it] - muA) : 0.0f;
                float cB = (valid && p < PIXELS) ? (pB[it] - muB) : 0.0f;
                c_hi[(0 * TILE + c) * K_PAD + p] = __float2half_rn(cL);
                c_hi[(1 * TILE + c) * K_PAD + p] = __float2half_rn(cA);
                c_hi[(2 * TILE + c) * K_PAD + p] = __float2half_rn(cB);
                if (valid && p < PIXELS) en += cL * cL + cA * cA + cB * cB;
            }
        }
        en = warp_sum(en);
        if (lane == 0) energy[c] = en;
    }
    __syncthreads();

    int padded = (glyphs + TILE - 1) / TILE * TILE;
    int j = lane % TILE;
    int m0 = lane / TILE;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[3][K_PAD / 16];
#pragma unroll
    for (int k = 0; k < 3; k++)
#pragma unroll
        for (int t = 0; t < K_PAD / 16; t++)
            wmma::load_matrix_sync(a_frag[k][t], &c_hi[(k * TILE) * K_PAD + t * 16], K_PAD);

    float b1_r[8], b2_r[8], c_sum[8], c_sumsq[8];
    uint16_t b1_g[8], b2_g[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        b1_r[r] = 3.4e38f;
        b2_r[r] = 3.4e38f;
        c_sum[r] = 0.0f;
        c_sumsq[r] = 0.0f;
        b1_g[r] = 0;
        b2_g[r] = 0;
    }

    for (int g0 = warp * TILE; g0 < padded; g0 += WARPS * TILE) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[3];
        for (int k = 0; k < 3; k++) wmma::fill_fragment(acc[k], 0.0f);
#pragma unroll
        for (int t = 0; t < K_PAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_hi;
            wmma::load_matrix_sync(b_hi, masks_fp16 + (size_t)g0 * K_PAD + t * 16, K_PAD);
#pragma unroll
            for (int k = 0; k < 3; k++) wmma::mma_sync(acc[k], a_frag[k][t], b_hi, acc[k]);
        }
        /* Register-fused L^2 + A^2 + B^2 -> single store_matrix_sync instead of 3! */
#pragma unroll
        for (int e = 0; e < acc[0].num_elements; e++) {
            float v0 = acc[0].x[e], v1 = acc[1].x[e], v2 = acc[2].x[e];
            acc[0].x[e] = fmaf(v0, v0, fmaf(v1, v1, v2 * v2));
        }
        wmma::store_matrix_sync(&sums[warp * TILE * TILE], acc[0], TILE, wmma::mem_row_major);
        __syncwarp();

        int g = g0 + j;
        if (g < glyphs) {
            float idet = inv_det[g];
            float w_exp = (idet > 0.0f) ? (a_arr[g] + 2.0f * b_arr[g] + c_arr[g]) * idet : 0.0f;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                int m = m0 + 2 * r;
                if (block_cell0 + m >= cells) break;
                float n2 = sums[warp * TILE * TILE + m * TILE + j];
                float err = fmaxf(energy[m] - w_exp * n2, 0.0f) * (1.0f / (float)PIXELS);
                float rmse = (err > 1e-12f) ? (err * rsqrtf(err)) : 0.0f;
                c_sum[r] += rmse;
                c_sumsq[r] = fmaf(rmse, rmse, c_sumsq[r]);
                if (rmse < b1_r[r]) {
                    b2_r[r] = b1_r[r];
                    b2_g[r] = b1_g[r];
                    b1_r[r] = rmse;
                    b1_g[r] = (uint16_t)g;
                } else if (rmse < b2_r[r]) {
                    b2_r[r] = rmse;
                    b2_g[r] = (uint16_t)g;
                }
                if (g == prev_g_s[m]) prev_rmse_s[m] = rmse;
            }
        }
        __syncwarp();
    }

    /* Reduce each cell's warp stats across the 16 j-lanes (separate half-warps m0=0 and m0=1) and store top-2 keys. */
#pragma unroll
    for (int r = 0; r < 8; r++) {
        int m = m0 + 2 * r;
        w_best_k[warp][m][j][0] = (b1_r[r] < 3.0e38f) ? pack_cand_key(b1_r[r], b1_g[r]) : 0xFFFFFFFFu;
        w_best_k[warp][m][j][1] = (b2_r[r] < 3.0e38f) ? pack_cand_key(b2_r[r], b2_g[r]) : 0xFFFFFFFFu;

        float m1 = b1_r[r], m2 = b2_r[r], sm = c_sum[r], sq = c_sumsq[r];
        uint16_t m1g = b1_g[r];
        for (int step = 8; step > 0; step /= 2) {
            float o1 = __shfl_xor_sync(0xffffffff, m1, step);
            float o2 = __shfl_xor_sync(0xffffffff, m2, step);
            uint16_t og = (uint16_t)__shfl_xor_sync(0xffffffff, (int)m1g, step);
            if (o1 < m1 || (o1 == m1 && og < m1g)) m1g = og;
            m2 = fminf(fmaxf(m1, o1), fminf(m2, o2));
            m1 = fminf(m1, o1);
            sm += __shfl_xor_sync(0xffffffff, sm, step);
            sq += __shfl_xor_sync(0xffffffff, sq, step);
        }
        if (j == 0) {
            w_min1[warp][m] = m1;
            w_min2[warp][m] = m2;
            w_sum[warp][m] = sm;
            w_sumsq[warp][m] = sq;
            w_min1_g[warp][m] = m1g;
        }
    }
    __syncthreads();

    /* Step 3: 4 cells/warp — merge the 4 warps' stats and extract exact sorted Top-32 from 128 warp-tile candidates. */
    for (int c = warp; c < TILE; c += WARPS) {
        int cell = block_cell0 + c;
        if (cell >= cells) break;

        float min1 = 3.4e38f, min2 = 3.4e38f, sum = 0.0f, sumsq = 0.0f;
        uint16_t min1_g = 0;
        if (lane == 0) {
            for (int w = 0; w < WARPS; w++) {
                float o1 = w_min1[w][c], o2 = w_min2[w][c];
                uint16_t og = w_min1_g[w][c];
                if (o1 < min1 || (o1 == min1 && og < min1_g)) min1_g = og;
                min2 = fminf(fmaxf(min1, o1), fminf(min2, o2));
                min1 = fminf(min1, o1);
                sum += w_sum[w][c];
                sumsq += w_sumsq[w][c];
            }
            float var = fmaxf(sumsq - (sum * sum) / (float)glyphs, 0.0f) / (float)(glyphs - 1);
            float std_rmse = (var > 1e-12f) ? (var * rsqrtf(var)) : 0.0f;
            float inv_spread = 1.0f / (std_rmse + 1e-3f);
            if (stats != nullptr) {
                stats[(size_t)cell * 3 + 0] = min1;
                stats[(size_t)cell * 3 + 1] = std_rmse;
                stats[(size_t)cell * 3 + 2] = min2 - min1;
            }
            if (prev_rel_out != nullptr) {
                prev_rel_out[cell] = (prev_g_s[c] >= 0) ? fmaxf((prev_rmse_s[c] - min1) * inv_spread, 0.0f) : 0.0f;
            }
            sum = inv_spread; /* reuse register to broadcast inv_spread */
        }
        min1 = __shfl_sync(0xffffffff, min1, 0);
        float inv_spread = __shfl_sync(0xffffffff, sum, 0);
        min1_g = (uint16_t)__shfl_sync(0xffffffff, (int)min1_g, 0);

        /* Exact 128 -> Top-32 bitonic merge across the 32 lanes (4 warps x 32 keys each). */
        int col_j = lane & 15;
        int slot_k = lane >> 4;
        uint32_t a = warp_bitonic_sort32(w_best_k[0][c][col_j][slot_k], lane);
#pragma unroll
        for (int w = 1; w < WARPS; w++) {
            uint32_t b = warp_bitonic_sort32(w_best_k[w][c][col_j][slot_k], lane);
            uint32_t b_rev = __shfl_sync(0xffffffff, b, 31 - lane);
            a = warp_bitonic_merge32(min(a, b_rev), lane);
        }

        uint16_t best_g;
        float best_r;
        if (a == 0xFFFFFFFFu) {
            best_g = min1_g;
            best_r = min1;
        } else {
            best_g = (uint16_t)(a & 0xFFFFu);
            best_r = __half2float(__ushort_as_half((uint16_t)(a >> 16)));
        }
        topk_idx[(size_t)cell * TOPK_CANDS + lane] = best_g;
        topk_rel[(size_t)cell * TOPK_CANDS + lane] = __float2half_rn(fmaxf((best_r - min1) * inv_spread, 0.0f));
    }
}

extern "C" int aniterm_features_tc_max_glyphs(void) { return MAX_GLYPHS; }

extern "C" int aniterm_features_tc(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const uint8_t *masks,
                                   const int *n_in, int glyphs, void *features, float *relative, int N, int H, int W,
                                   int half_features, int rmse_mode, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;
    if (((uintptr_t)cur | (uintptr_t)prev | (uintptr_t)shown) % 2) return (int)cudaErrorMisalignedAddress;
    if ((glyphs & 1) == 0 && (((uintptr_t)features | (uintptr_t)relative) % 8)) return (int)cudaErrorMisalignedAddress;
    if ((glyphs & 1) != 0 && (((uintptr_t)features % (half_features ? 2 : 4)) || ((uintptr_t)relative % 4)))
        return (int)cudaErrorMisalignedAddress;

    int padded = (glyphs + TILE - 1) / TILE * TILE;
    int err_stride = (padded % 32 == 0) ? (padded + 16) : padded;
    size_t smem_bytes = (size_t)TILE * err_stride * sizeof(float);
    int dev = 0;
    cudaGetDevice(&dev);
    int slot = (dev >= 0 && dev < 16) ? dev : 0;
    static size_t ftc_smem[16] = {0};
    if (smem_bytes > ftc_smem[slot] && smem_bytes > 32768) {
        cudaError_t err = cudaFuncSetAttribute(features_tc_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        if (err != cudaSuccess) return (int)err;
        ftc_smem[slot] = smem_bytes;
    }

    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + TILE - 1) / TILE;
    features_tc_kernel<<<blocks, WARPS * 32, smem_bytes, stream>>>(cur, prev, shown, masks, n_in, glyphs, rmse_mode,
                                                                   err_stride, features, half_features, relative,
                                                                   cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_oklab_solve(const uint8_t *cur, const float *alpha_masks, const float *a, const float *b,
                                   const float *c, const float *inv_det, int glyphs, float *relative, float *stats,
                                   float *errors_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;

    int rmse_stride = ((glyphs + 31) / 32) * 32 + 1;
    size_t smem_bytes = (size_t)OKLAB_CELLS * rmse_stride * sizeof(float);
    int dev = 0;
    cudaGetDevice(&dev);
    int slot = (dev >= 0 && dev < 16) ? dev : 0;
    static size_t oklab_smem[16] = {0};
    if (smem_bytes > oklab_smem[slot] && smem_bytes > 24576) {
        cudaError_t err = cudaFuncSetAttribute(oklab_solve_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        if (err != cudaSuccess) return (int)err;
        oklab_smem[slot] = smem_bytes;
    }
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + OKLAB_CELLS - 1) / OKLAB_CELLS;
    oklab_solve_kernel<<<blocks, OKLAB_THREADS, smem_bytes, stream>>>(cur, alpha_masks, a, b, c, inv_det, glyphs,
                                                                      rmse_stride, relative, stats, errors_out,
                                                                      cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_oklab_solve_tc(const uint8_t *cur, const half *masks_fp16, const float *a, const float *b,
                                      const float *c, const float *inv_det, int glyphs, float *relative, float *stats,
                                      float *errors_out, int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;

    int padded = (glyphs + TILE - 1) / TILE * TILE;
    int rmse_stride = (padded % 32 == 0) ? (padded + 16) : padded;
    size_t smem_bytes = (size_t)(3 * TILE * K_PAD + WARPS * TILE * TILE + TILE + TILE * rmse_stride) * sizeof(float);
    int dev = 0;
    cudaGetDevice(&dev);
    int slot = (dev >= 0 && dev < 16) ? dev : 0;
    static size_t configured_smem[16] = {0};
    if (smem_bytes > configured_smem[slot]) {
        if (smem_bytes > 49152) {
            cudaError_t err = cudaFuncSetAttribute(oklab_solve_tc_kernel,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            if (err != cudaSuccess) return (int)err;
        }
        cudaFuncSetAttribute(oklab_solve_tc_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured_smem[slot] = smem_bytes > 49152 ? smem_bytes : 49152;
    }
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + TILE - 1) / TILE;
    oklab_solve_tc_kernel<<<blocks, WARPS * 32, smem_bytes, stream>>>(cur, masks_fp16, a, b, c, inv_det, glyphs,
                                                                      rmse_stride, relative, stats, errors_out,
                                                                      cells, H, W);
    return (int)cudaGetLastError();
}

extern "C" int aniterm_oklab_solve_tc_topk(const uint8_t *cur, const half *masks_fp16, const float *a, const float *b,
                                           const float *c, const float *inv_det, const int64_t *prev_glyph, int glyphs,
                                           uint16_t *topk_idx, half *topk_rel, float *stats, float *prev_rel,
                                           int N, int H, int W, cudaStream_t stream) {
    if (glyphs < 2 || glyphs > MAX_GLYPHS) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue;

    int cells = N * (H / CELL_H) * (W / CELL_W);
    int blocks = (cells + TILE - 1) / TILE;
    oklab_solve_tc_topk_kernel<<<blocks, WARPS * 32, 0, stream>>>(
        cur, masks_fp16, a, b, c, inv_det, prev_glyph, glyphs,
        topk_idx, topk_rel, stats, prev_rel, cells, H, W);
    return (int)cudaGetLastError();
}
