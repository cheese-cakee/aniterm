/* GlyphNet's per-cell features with the glyph sums on tensor cores; same outputs as features_kernel in
 * glyph_kernels.cu. Each warp owns 16 cells: per channel, pixels (16 cells, 80) @ masks (80, glyphs) gives every
 * glyph's in-mask colour sum, as u8 x u8 products summed in int32: exact, so the errors come from exact integer
 * arithmetic as in the scalar kernel. C ABI (extern "C"), loaded with ctypes. */

#include <limits.h>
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
#define MAX_GLYPHS 512
#define TILE 16 /* cells per warp and glyphs per WMMA tile */
#define WARPS 4
#define GLYPH_PAIRS_PER_LANE (MAX_GLYPHS / 64)
#define PIXEL_PAIRS_PER_LANE ((3 * CELL_VALUES / 2 + 31) / 32)

struct warp_scratch {
    /* Pixels [channel][cell][k] until loaded into fragments, then in-mask sums [channel][cell][glyph]. */
    union {
        uint8_t pixels[3][TILE][K_PAD];
        int sums[3][TILE][TILE];
    } tile;
    /* Per cell: the channel sums S, then V = 72 E - |S|^2 (< 2^31) for the energy E; one 16-byte load. */
    int4 stats[TILE];
    int cell_index[TILE]; /* -1 past the last cell */
};

/* Byte offset of the cell's top-left pixel; each row of the cell is W * 3 bytes further on. */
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

/* num / (denom * 72 * 255 * 255) in fp32, nearly correctly rounded: each step carries its rounding residual
 * (exact by fma), so errors that differ exactly rarely collapse to one float and flip an argmin tie. */
static __device__ float scaled_quotient(long long num, float denom, float inv_denom) {
    const float scale = 72.0f * 255.0f * 255.0f, inv_scale = 1.0f / scale;
    /* hi + lo = num exactly, hi = num rounded: two exact 32-bit halves (num < 2^42), then Fast2Sum. Cheaper
     * than 64-bit conversions. */
    float top = (float)(int)(num >> 20) * 1048576.0f, bottom = (float)(int)(num & 0xfffff);
    float hi = top + bottom;
    float lo = bottom - (hi - top);
    float q = hi * inv_denom;
    float tail = (fmaf(-q, denom, hi) + lo) * inv_denom;
    float y = q * inv_scale;
    return fmaf(fmaf(-y, scale, q) + tail, inv_scale, y);
}

/* Squared error per pixel ([0, 1] units) of a glyph with n_in fg pixels and in-mask channel sums s_in;
 * denom is 72 * n_in * n_out, or 72 when either count is 0. */
static __device__ float glyph_error(int4 stats, int n_in, float denom, float inv_denom, const int *s_in) {
    int total[3] = {stats.x, stats.y, stats.z}, spread = stats.w;
    int in_out = n_in * (PIXELS - n_in);
    if (in_out == 0) return scaled_quotient(spread, denom, inv_denom);
    /* 72 * n_in * n_out * sse = n_in * n_out * V - |72 S_in - n_in S|^2 */
    long long num = (long long)in_out * spread;
    for (int k = 0; k < 3; k++) {
        int d = PIXELS * s_in[k] - n_in * total[k];
        num -= (long long)d * d;
    }
    return scaled_quotient(num, denom, inv_denom);
}

/* Fills the warp's pixel tile and per-cell integer totals. */
static __device__ void load_cells(struct warp_scratch *s, const uint8_t *__restrict__ cur, int first, int cells,
                                  int H, int W) {
    int lane = threadIdx.x % 32;
    for (int m = 0; m < TILE; m++) {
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
    __syncwarp();
}

/* Raw errors of the warp's cells for every glyph, written into relative. */
static __device__ void score_glyphs(struct warp_scratch *s, const uint8_t *__restrict__ masks,
                                    const int *__restrict__ n_in, int glyphs, float *__restrict__ relative) {
    int lane = threadIdx.x % 32, padded = (glyphs + TILE - 1) / TILE * TILE;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, unsigned char, wmma::row_major> a[3][K_PAD / 16];
    for (int k = 0; k < 3; k++)
        for (int t = 0; t < K_PAD / 16; t++) wmma::load_matrix_sync(a[k][t], &s->tile.pixels[k][0][t * 16], K_PAD);
    __syncwarp();

    /* Lane scores glyph j of cells lane / 16, + 2, ...: half-warps read one row of sums each, without bank conflicts. */
    int j = lane % TILE;
    for (int g0 = 0; g0 < padded; g0 += TILE) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc[3];
        for (int k = 0; k < 3; k++) wmma::fill_fragment(acc[k], 0);
        for (int t = 0; t < K_PAD / 16; t++) {
            /* Glyph-major (column-major) masks match the tensor core's operand layout, so the load is not bytewise. */
            wmma::fragment<wmma::matrix_b, 16, 16, 16, unsigned char, wmma::col_major> b;
            wmma::load_matrix_sync(b, masks + (size_t)g0 * K_PAD + t * 16, K_PAD);
            for (int k = 0; k < 3; k++) wmma::mma_sync(acc[k], a[k][t], b, acc[k]);
        }
        for (int k = 0; k < 3; k++) wmma::store_matrix_sync(&s->tile.sums[k][0][0], acc[k], TILE, wmma::mem_row_major);
        __syncwarp();
        int g = g0 + j;
        if (g < glyphs) {
            int count = n_in[g], in_out = count * (PIXELS - count);
            float denom = (float)(PIXELS * (in_out ? in_out : 1)), inv_denom = 1.0f / denom;
            for (int m = lane / TILE; m < TILE; m += 2) {
                int cell = s->cell_index[m];
                if (cell < 0) break;
                int s_in[3] = {s->tile.sums[0][m][j], s->tile.sums[1][m][j], s->tile.sums[2][m][j]};
                relative[(size_t)cell * glyphs + g] = glyph_error(s->stats[m], count, denom, inv_denom, s_in);
            }
        }
        __syncwarp();
    }
}

/* Stores features at and at + 1; at is even and rows have an even length, so the pair is aligned. Outputs use
 * evict-first stores (__stcs), so they do not push the raw errors out of L2 before they are read back. */
static __device__ void store_pair(void *__restrict__ features, int half_features, size_t at, float a, float b) {
    if (half_features) __stcs((half2 *)((half *)features + at), __floats2half2_rn(a, b));
    else __stcs((float2 *)((float *)features + at), make_float2(a, b));
}

/* Turns the cell's raw errors in relative into relative errors, and writes its features; unit holds x / 255 * 2 - 1
 * for each byte x. Lanes work on pairs of adjacent values. */
static __device__ void finish_cell(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                   const uint8_t *__restrict__ shown, const float *unit, int cell, int glyphs,
                                   void *__restrict__ features, int half_features, float *__restrict__ relative,
                                   int H, int W) {
    int lane = threadIdx.x % 32;
    size_t out = (size_t)cell * (3 * CELL_VALUES + glyphs);
    float *rel = relative + (size_t)cell * glyphs;
    int base = cell_offset(cell, H, W);

    /* The pixel channels are the cell's 36 image rows (cur, prev, shown, 12 each) of 18 bytes, back to back. */
    uint16_t px[PIXEL_PAIRS_PER_LANE];
#pragma unroll
    for (int i = 0; i < PIXEL_PAIRS_PER_LANE; i++) {
        int at = 2 * (lane + 32 * i), r = at / ROW_BYTES;
        const uint8_t *image = r < CELL_H ? cur : r < 2 * CELL_H ? prev : shown;
        px[i] = at < 3 * CELL_VALUES ? *(const uint16_t *)(image + base + r % CELL_H * W * 3 + at % ROW_BYTES) : 0;
    }

    float2 err[GLYPH_PAIRS_PER_LANE];
    float lowest = 3.4e38f, sum = 0.0f;
#pragma unroll
    for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++) {
        int g = 2 * (lane + 32 * i);
        err[i] = g < glyphs ? __ldcs((const float2 *)(rel + g)) : make_float2(0.0f, 0.0f);
        if (g < glyphs) lowest = fminf(lowest, fminf(err[i].x, err[i].y)), sum += err[i].x + err[i].y;
    }
    lowest = warp_min(lowest);
    float mean = warp_sum(sum) / glyphs, squares = 0.0f;
#pragma unroll
    for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++)
        if (2 * (lane + 32 * i) < glyphs)
            squares += (err[i].x - mean) * (err[i].x - mean) + (err[i].y - mean) * (err[i].y - mean);
    float spread = sqrtf(warp_sum(squares) / (glyphs - 1)) + 1e-4f; /* unbiased, as torch.std */

#pragma unroll
    for (int i = 0; i < GLYPH_PAIRS_PER_LANE; i++) {
        int g = 2 * (lane + 32 * i);
        if (g >= glyphs) continue;
        float a = (err[i].x - lowest) / spread, b = (err[i].y - lowest) / spread;
        __stcs((float2 *)(rel + g), make_float2(a, b));
        store_pair(features, half_features, out + 3 * CELL_VALUES + g, fminf(a, 10.0f) / 5.0f, fminf(b, 10.0f) / 5.0f);
    }
#pragma unroll
    for (int i = 0; i < PIXEL_PAIRS_PER_LANE; i++) {
        int at = 2 * (lane + 32 * i);
        if (at < 3 * CELL_VALUES) store_pair(features, half_features, out + at, unit[px[i] & 0xff], unit[px[i] >> 8]);
    }
}

static __global__ void features_tc_kernel(const uint8_t *__restrict__ cur, const uint8_t *__restrict__ prev,
                                          const uint8_t *__restrict__ shown, const uint8_t *__restrict__ masks,
                                          const int *__restrict__ n_in, int glyphs, void *__restrict__ features,
                                          int half_features, float *__restrict__ relative, int cells, int H, int W) {
    __shared__ struct warp_scratch scratch[WARPS];
    __shared__ float unit[256];
    for (int x = threadIdx.x; x < 256; x += blockDim.x) unit[x] = (float)x / 255.0f * 2.0f - 1.0f;
    __syncthreads();
    struct warp_scratch *s = &scratch[threadIdx.x / 32];
    int first = (blockIdx.x * WARPS + threadIdx.x / 32) * TILE;
    if (first >= cells) return;

    load_cells(s, cur, first, cells, H, W);
    score_glyphs(s, masks, n_in, glyphs, relative);
    /* __syncwarp in score_glyphs orders each lane's raw-error stores before the other lanes read them here. */
    for (int m = 0; m < TILE && s->cell_index[m] >= 0; m++)
        finish_cell(cur, prev, shown, unit, s->cell_index[m], glyphs, features, half_features, relative, H, W);
}

extern "C" int aniterm_features_tc_max_glyphs(void) { return MAX_GLYPHS; }

/* masks: uint8 (glyphs rounded up to 16, 80), row-major, 1 where glyph g shows fg at pixel p, zero padded;
 * n_in: int32 fg pixel count per glyph. Writes features (N, rows, cols, 648 + glyphs) channels-last, fp16 when
 * half_features else fp32, and relative errors (N, rows, cols, glyphs) fp32. Returns a cudaError_t. */
extern "C" int aniterm_features_tc(const uint8_t *cur, const uint8_t *prev, const uint8_t *shown, const uint8_t *masks,
                                   const int *n_in, int glyphs, void *features, float *relative, int N, int H, int W,
                                   int half_features, cudaStream_t stream) {
    /* per-lane registers; std needs 2; an even count keeps paired stores aligned */
    if (glyphs < 2 || glyphs > MAX_GLYPHS || glyphs % 2) return (int)cudaErrorInvalidValue;
    if (N < 1 || H < CELL_H || W < CELL_W || H % CELL_H || W % CELL_W) return (int)cudaErrorInvalidValue;
    if ((long long)N * H * W * 3 > INT_MAX) return (int)cudaErrorInvalidValue; /* pixel offsets are int */
    if (((uintptr_t)cur | (uintptr_t)prev | (uintptr_t)shown) % 2 || ((uintptr_t)features | (uintptr_t)relative) % 8)
        return (int)cudaErrorMisalignedAddress; /* paired loads and stores */
    int cells = N * (H / CELL_H) * (W / CELL_W);
    int per_block = WARPS * TILE, blocks = (cells + per_block - 1) / per_block;
    features_tc_kernel<<<blocks, WARPS * 32, 0, stream>>>(cur, prev, shown, masks, n_in, glyphs, features,
                                                          half_features, relative, cells, H, W);
    return (int)cudaGetLastError();
}
