/* Zero-PyTorch, zero-cuBLAS, zero-cuDNN CUDA device kernels for GlyphNetV3 (v0.5.0).
 * Included by csrc/infer_cuda.cu.
 *
 * Multi-arch compile safe:
 *   - sm_61 (Pascal) and sm_75 non-TC (GTX 16xx / T400-T2000): SIMT fallback kernels
 *   - sm_70 / sm_75+ TC (RTX 20xx/30xx/40xx/50xx, T4, A100, L4, H100): WMMA FP16 Tensor Core kernels
 *   - All nvcuda::wmma references strictly guarded under #if __CUDA_ARCH__ >= 700.
 */
#ifndef ANITERM_INFER_CUDA_KERNELS_CUH
#define ANITERM_INFER_CUDA_KERNELS_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
#include <mma.h>
#endif

/* ---- Architectural & model constants ---- */
#define AK_CELL_H        12
#define AK_CELL_W        6
#define AK_PIXELS        (AK_CELL_H * AK_CELL_W)
#define AK_K_PAD         80   /* ceil16(72) */
#define AK_ENC0_KPAD     96   /* ceil16(3 * 3 * 9 = 81) */
#define AK_ENC0_WARPS    4
#define AK_MAX_GLYPHS    1024
#define AK_MAX_BASIS_DIM 64
#define AK_TOPK_CANDS    32
#define AK_OKLAB_TILE    16
#define AK_OKLAB_WARPS   4
#define AK_OKLAB_TG      64
#define AK_OKLAB_P_CHUNK 24
#define AK_PICK_WARPS    8

/* Device-resident dynamic parameters (read inside captured CUDA Graphs without recapture). */
struct __align__(16) AnitermDevParams {
    float lam;
    float u_lam;
    float keep_bias;
    uint32_t _pad;
};

/* GEMM A-operand modes */
enum AnitermGemmAMode {
    AK_A_DENSE         = 0, /* [M, K] FP16 row-major */
    AK_A_OCTANT_4X2    = 1, /* pixel_enc.2 reading [4R, 2C, enc0_co] FP16 directly as [R*C, 8*enc0_co] */
    AK_A_CAT_CELL_PROJ = 2, /* [M, K-6] FP16 + [stats*10 (3), clamp(prev_rel,10)/5, log1p(age)/3, u_lam] */
    AK_A_CAT_COLOUR    = 3, /* [M, K-6] FP16 + [fg_lab (3), bg_lab (3)] */
    AK_A_IM2COL_3X3    = 4  /* zero-padded 3x3 NHWC im2col reading [rows, cols, in_ch] FP16 as [rows*cols, 9*in_ch] */
};

/* GEMM epilogue modes (all activations computed in FP32) */
enum AnitermGemmEpi {
    AK_EPI_NONE                  = 0, /* acc + bias -> FP16 */
    AK_EPI_SILU                  = 1, /* silu(acc + bias) -> FP16 */
    AK_EPI_RES_GAMMA_FILM        = 2, /* res + gamma * ((acc + bias) * (1 + fs) + fb) -> FP16 */
    AK_EPI_TANH_SCALE            = 3, /* tanh(acc + bias) * colour_scale -> FP32 */
    AK_EPI_HEADS_SCATTER_RERANK  = 4, /* [0..rr) cell_h FP16, [rr..2rr) cell_out FP16, [2rr..+2) err_mod FP16, keep FP32, hold FP32 */
    AK_EPI_HEADS_SCATTER_SPATIAL = 5, /* [0..bd) spatial_emb FP16, [bd..+2) err_mod FP16, keep FP32, hold FP32 */
    AK_EPI_FP32_NONE             = 6  /* acc + bias -> FP32 (aux.out_fp32) */
};

/* Compact by-value auxiliary descriptors for GEMM A-operand and epilogue. */
struct AnitermGemmAux {
    /* A-mode aux inputs */
    int rows;                         /* AK_A_IM2COL_3X3: spatial height Rh */
    int cols;                         /* AK_A_OCTANT_4X2: grid C; AK_A_IM2COL_3X3: spatial width Ch */
    int enc0_co;                      /* AK_A_OCTANT_4X2: enc0 output channels; AK_A_IM2COL_3X3: input channels Ci */
    const float *stats;               /* AK_A_CAT_CELL_PROJ: [M, 3] */
    const float *prev_rel;            /* AK_A_CAT_CELL_PROJ: [M] or nullptr */
    const float *age;                 /* AK_A_CAT_CELL_PROJ: [M] or nullptr */
    const float *fg_lab;              /* AK_A_CAT_COLOUR: [M, 3] */
    const float *bg_lab;              /* AK_A_CAT_COLOUR: [M, 3] */
    const AnitermDevParams *d_params; /* AK_A_CAT_CELL_PROJ (u_lam) & HEADS_SCATTER_* (keep_bias) */

    /* Epilogue inputs/outputs */
    const half  *res_fp16;            /* AK_EPI_RES_GAMMA_FILM: [M, N] */
    const float *gamma;               /* AK_EPI_RES_GAMMA_FILM: [N] */
    const float *film_buf;            /* AK_EPI_RES_GAMMA_FILM: [film_out_dim] or nullptr */
    int          film_off;            /* AK_EPI_RES_GAMMA_FILM: offset (scale at +0, shift at +N) */
    const float *colour_scale;        /* AK_EPI_TANH_SCALE: [6] */
    float       *out_fp32;            /* AK_EPI_TANH_SCALE: [M, N] */
    int          head_dim;            /* HEADS_SCATTER_*: rr or bd */
    half        *out_head_a;          /* [M, rr] cell_h OR [M, bd] spatial_emb */
    half        *out_head_b;          /* [M, rr] cell_out (rerank only) */
    half        *out_err_mod;         /* [M, 2] */
    float       *out_keep;            /* [M] */
    float       *out_hold;            /* [M] */
};

/* ---- sRGB -> Linear LUT (256 entries, exact IEC 61966-2-1) ---- */
static __device__ __constant__ float ak_lin_lut[256] = {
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

/* ---- Common device math & warp helpers ---- */

static __device__ __forceinline__ int ak_cell_offset(int cell, int H, int W) {
    int rows = H / AK_CELL_H, cols = W / AK_CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    return ((n * H + row * AK_CELL_H) * W + col * AK_CELL_W) * 3;
}

static __device__ __forceinline__ int ak_pixel_offset(int n, int row, int col, int p, int H, int W) {
    int y = row * AK_CELL_H + p / AK_CELL_W;
    int x = col * AK_CELL_W + p % AK_CELL_W;
    return ((n * H + y) * W + x) * 3;
}

static __device__ __forceinline__ float ak_warp_sum_f(float v) {
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

static __device__ __forceinline__ float ak_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ak_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ak_fast_cbrtf(float x) {
    if (x <= 1e-12f) return 0.0f;
    float y = __expf(__logf(x) * 0.3333333432674408f);
    float y3 = y * y * y;
    return y * (y3 + 2.0f * x) * __frcp_rn(2.0f * y3 + x);
}

static __device__ __forceinline__ void ak_linear_to_oklab3_fast(float r, float g, float b,
                                                                float *L_out, float *A_out, float *B_out) {
    float l_ = ak_fast_cbrtf(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
    float m_ = ak_fast_cbrtf(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
    float s_ = ak_fast_cbrtf(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
    *L_out = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    *A_out = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    *B_out = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

static __device__ __forceinline__ float ak_linear_to_srgb1(float lin) {
    if (lin <= 0.0031308f) return 12.92f * lin;
    return 1.055f * powf(lin, 1.0f / 2.4f) - 0.055f;
}

static __device__ __forceinline__ uint8_t ak_srgb_float_to_u8(float srgb) {
    return (uint8_t)fminf(fmaxf(rintf(fminf(fmaxf(srgb, 0.0f), 1.0f) * 255.0f), 0.0f), 255.0f);
}

static __device__ __forceinline__ void ak_oklab_to_srgb_u8(float L, float a, float b, uint8_t *out) {
    float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    float lr =  4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    float lg = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    float lb = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
    out[0] = ak_srgb_float_to_u8(ak_linear_to_srgb1(lr));
    out[1] = ak_srgb_float_to_u8(ak_linear_to_srgb1(lg));
    out[2] = ak_srgb_float_to_u8(ak_linear_to_srgb1(lb));
}

static __device__ __forceinline__ int ak_beats(float value, int glyph, float best, int best_glyph) {
    if (glyph >= AK_MAX_GLYPHS) return 0;
    if (best_glyph >= AK_MAX_GLYPHS) return 1;
    int value_nan = isnan(value), best_nan = isnan(best);
    if (value_nan || best_nan) return value_nan && (!best_nan || glyph < best_glyph);
    return value > best || (value == best && glyph < best_glyph);
}

static __device__ __forceinline__ uint32_t ak_pack_cand_key(float rmse, uint16_t g) {
    uint16_t rh = (rmse < 65504.0f) ? __half_as_ushort(__float2half_rn(fmaxf(rmse, 0.0f))) : (uint16_t)0x7BFFu;
    return ((uint32_t)rh << 16) | (uint32_t)g;
}

static __device__ __forceinline__ uint32_t ak_warp_bitonic_sort32(uint32_t v, int lane) {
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

static __device__ __forceinline__ uint32_t ak_warp_bitonic_merge32(uint32_t v, int lane) {
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffff, v, stride);
        v = ((lane & stride) == 0) ? min(v, o) : max(v, o);
    }
    return v;
}

/* ============================================================================
 * 1. Oklab Solver Kernels (WMMA TC + SIMT fallback, identical Top-32 ABI)
 * ============================================================================
 * Outputs:
 *   topk_idx[cells * 32] (u16), topk_rel[cells * 32] (fp16),
 *   stats[cells * 3] (fp32: min1, std_rmse, min2 - min1),
 *   prev_rel_out[cells] (fp32)
 * Launch: grid = (cells + 15) / 16, block = 128.
 */

static __global__ __launch_bounds__(128, 3) void oklab_solve_tc_topk_kernel(
    const uint8_t *__restrict__ cur,
    const half *__restrict__ masks_fp16,     /* [ceil16(glyphs), AK_K_PAD=80] raw alpha masks */
    const float *__restrict__ inv_det,       /* [glyphs] */
    const int64_t *__restrict__ prev_glyph,  /* [cells] or nullptr */
    int glyphs,
    uint16_t *__restrict__ topk_idx,
    half *__restrict__ topk_rel,
    float *__restrict__ stats,
    float *__restrict__ prev_rel_out,
    int cells, int H, int W) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ half c_hi[3 * AK_OKLAB_TILE * AK_K_PAD];            /* 7,680 B */
    __shared__ float sums[AK_OKLAB_WARPS * AK_OKLAB_TILE * AK_OKLAB_TILE]; /* 4,096 B (overlays lin_lut) */
    __shared__ float energy[AK_OKLAB_TILE];                        /*    64 B */
    __shared__ int prev_g_s[AK_OKLAB_TILE];                        /*    64 B */
    __shared__ float prev_rmse_s[AK_OKLAB_TILE];                   /*    64 B */
    __shared__ float w_min1[AK_OKLAB_WARPS][AK_OKLAB_TILE];        /*   256 B */
    __shared__ float w_min2[AK_OKLAB_WARPS][AK_OKLAB_TILE];        /*   256 B */
    __shared__ float w_sum[AK_OKLAB_WARPS][AK_OKLAB_TILE];         /*   256 B */
    __shared__ float w_sumsq[AK_OKLAB_WARPS][AK_OKLAB_TILE];       /*   256 B */
    __shared__ uint32_t w_best_k[AK_OKLAB_WARPS][AK_OKLAB_TILE][33]; /* 8,448 B */
    __shared__ uint16_t w_min1_g[AK_OKLAB_WARPS][AK_OKLAB_TILE];   /*   128 B */

    float *lin_lut = sums;
    for (int i = threadIdx.x; i < 256; i += AK_OKLAB_WARPS * 32) lin_lut[i] = ak_lin_lut[i];
    if (threadIdx.x < AK_OKLAB_TILE) {
        int cell = blockIdx.x * AK_OKLAB_TILE + threadIdx.x;
        int64_t pg = (cell < cells && prev_glyph != nullptr) ? prev_glyph[cell] : -1;
        prev_g_s[threadIdx.x] = (pg >= 0 && pg < glyphs) ? (int)pg : -1;
        prev_rmse_s[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_cell0 = blockIdx.x * AK_OKLAB_TILE;

    for (int c = warp; c < AK_OKLAB_TILE; c += AK_OKLAB_WARPS) {
        int cell = block_cell0 + c;
        int valid = cell < cells;
        int base = valid ? ak_cell_offset(cell, H, W) : 0;
        float pL[3], pA[3], pB[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;

        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (valid && p < AK_PIXELS) {
                int at = base + (p / AK_CELL_W * W + p % AK_CELL_W) * 3;
                ak_linear_to_oklab3_fast(lin_lut[cur[at]], lin_lut[cur[at + 1]], lin_lut[cur[at + 2]],
                                         &pL[it], &pA[it], &pB[it]);
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            } else {
                pL[it] = pA[it] = pB[it] = 0.0f;
            }
        }
        float muL = ak_warp_sum_f(sumL) * (1.0f / (float)AK_PIXELS);
        float muA = ak_warp_sum_f(sumA) * (1.0f / (float)AK_PIXELS);
        float muB = ak_warp_sum_f(sumB) * (1.0f / (float)AK_PIXELS);

        float en = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < AK_K_PAD) {
                float cL = (valid && p < AK_PIXELS) ? (pL[it] - muL) : 0.0f;
                float cA = (valid && p < AK_PIXELS) ? (pA[it] - muA) : 0.0f;
                float cB = (valid && p < AK_PIXELS) ? (pB[it] - muB) : 0.0f;
                c_hi[(0 * AK_OKLAB_TILE + c) * AK_K_PAD + p] = __float2half_rn(cL);
                c_hi[(1 * AK_OKLAB_TILE + c) * AK_K_PAD + p] = __float2half_rn(cA);
                c_hi[(2 * AK_OKLAB_TILE + c) * AK_K_PAD + p] = __float2half_rn(cB);
                if (valid && p < AK_PIXELS) en += cL * cL + cA * cA + cB * cB;
            }
        }
        en = ak_warp_sum_f(en);
        if (lane == 0) energy[c] = en;
    }
    __syncthreads();

    int padded = ((glyphs + AK_OKLAB_TILE - 1) / AK_OKLAB_TILE) * AK_OKLAB_TILE;
    int j = lane & 15;
    int m0 = lane >> 4;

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

    for (int g0 = warp * AK_OKLAB_TILE; g0 < padded; g0 += AK_OKLAB_WARPS * AK_OKLAB_TILE) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[3];
        for (int k = 0; k < 3; k++) wmma::fill_fragment(acc[k], 0.0f);
#pragma unroll
        for (int t = 0; t < AK_K_PAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_hi;
            wmma::load_matrix_sync(b_hi, masks_fp16 + (size_t)g0 * AK_K_PAD + t * 16, AK_K_PAD);
#pragma unroll
            for (int k = 0; k < 3; k++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_t;
                wmma::load_matrix_sync(a_t, &c_hi[(k * AK_OKLAB_TILE) * AK_K_PAD + t * 16], AK_K_PAD);
                wmma::mma_sync(acc[k], a_t, b_hi, acc[k]);
            }
        }
#pragma unroll
        for (int e = 0; e < acc[0].num_elements; e++) {
            float v0 = acc[0].x[e], v1 = acc[1].x[e], v2 = acc[2].x[e];
            acc[0].x[e] = fmaf(v0, v0, fmaf(v1, v1, v2 * v2));
        }
        wmma::store_matrix_sync(&sums[warp * AK_OKLAB_TILE * AK_OKLAB_TILE], acc[0], AK_OKLAB_TILE,
                                wmma::mem_row_major);
        __syncwarp();

        int g = g0 + j;
        if (g < glyphs) {
            /* Exact identity: a_g + 2*b_g + c_g == PIXELS (72.0f). */
            float idet = inv_det[g];
            float w_exp = (idet > 0.0f) ? idet : 0.0f;
            float inv_px = 1.0f / (float)AK_PIXELS;
#pragma unroll
            for (int r = 0; r < 8; r++) {
                int m = m0 + 2 * r;
                if (block_cell0 + m >= cells) break;
                float n2 = sums[warp * AK_OKLAB_TILE * AK_OKLAB_TILE + m * AK_OKLAB_TILE + j];
                float err = fmaxf(energy[m] * inv_px - w_exp * n2, 0.0f);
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

#pragma unroll
    for (int r = 0; r < 8; r++) {
        int m = m0 + 2 * r;
        w_best_k[warp][m][j * 2 + 0] = (b1_r[r] < 3.0e38f) ? ak_pack_cand_key(b1_r[r], b1_g[r]) : 0xFFFFFFFFu;
        w_best_k[warp][m][j * 2 + 1] = (b2_r[r] < 3.0e38f) ? ak_pack_cand_key(b2_r[r], b2_g[r]) : 0xFFFFFFFFu;

        float m1 = b1_r[r], m2 = b2_r[r], sm = c_sum[r], sq = c_sumsq[r];
        uint16_t m1g = b1_g[r];
        for (int step = 8; step > 0; step >>= 1) {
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

    for (int c = warp; c < AK_OKLAB_TILE; c += AK_OKLAB_WARPS) {
        int cell = block_cell0 + c;
        if (cell >= cells) break;

        float min1 = 3.4e38f, min2 = 3.4e38f, inv_spread = 0.0f;
        uint16_t min1_g = 0;
        if (lane == 0) {
            double sum_d = 0.0, sumsq_d = 0.0;
            for (int w = 0; w < AK_OKLAB_WARPS; w++) {
                float o1 = w_min1[w][c], o2 = w_min2[w][c];
                uint16_t og = w_min1_g[w][c];
                if (o1 < min1 || (o1 == min1 && og < min1_g)) min1_g = og;
                min2 = fminf(fmaxf(min1, o1), fminf(min2, o2));
                min1 = fminf(min1, o1);
                sum_d += (double)w_sum[w][c];
                sumsq_d += (double)w_sumsq[w][c];
            }
            double var_d = (sumsq_d - (sum_d * sum_d) / (double)glyphs) / (double)(glyphs - 1);
            float std_rmse = (var_d > 1e-12) ? (float)sqrt(var_d) : 0.0f;
            inv_spread = 1.0f / (std_rmse + 1e-3f);
            if (stats != nullptr) {
                stats[(size_t)cell * 3 + 0] = min1;
                stats[(size_t)cell * 3 + 1] = std_rmse;
                stats[(size_t)cell * 3 + 2] = min2 - min1;
            }
            if (prev_rel_out != nullptr) {
                prev_rel_out[cell] = (prev_g_s[c] >= 0) ? fmaxf((prev_rmse_s[c] - min1) * inv_spread, 0.0f) : 0.0f;
            }
        }
        min1 = __shfl_sync(0xffffffff, min1, 0);
        inv_spread = __shfl_sync(0xffffffff, inv_spread, 0);
        min1_g = (uint16_t)__shfl_sync(0xffffffff, (int)min1_g, 0);

        uint32_t a = ak_warp_bitonic_sort32(w_best_k[0][c][lane], lane);
#pragma unroll
        for (int w = 1; w < AK_OKLAB_WARPS; w++) {
            uint32_t b = ak_warp_bitonic_sort32(w_best_k[w][c][lane], lane);
            uint32_t b_rev = __shfl_sync(0xffffffff, b, 31 - lane);
            a = ak_warp_bitonic_merge32(min(a, b_rev), lane);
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
        topk_idx[(size_t)cell * AK_TOPK_CANDS + lane] = best_g;
        topk_rel[(size_t)cell * AK_TOPK_CANDS + lane] = __float2half_rn(fmaxf((best_r - min1) * inv_spread, 0.0f));
    }
#else
    (void)cur; (void)masks_fp16; (void)inv_det; (void)prev_glyph; (void)glyphs;
    (void)topk_idx; (void)topk_rel; (void)stats; (void)prev_rel_out;
    (void)cells; (void)H; (void)W;
#endif
}

/* Streaming non-WMMA Oklab solver fallback for sm_61 & non-TC Turing (GTX 16xx / T400-T2000).
 * Static SMEM ~20 KB (<< 48 KB, zero smem_rmse buffer), double-precision variance accumulation,
 * 2x4 register-tiled projection, 64->32 warp bitonic merge, identical Top-32 + stats + prev_rel ABI. */
static __global__ __launch_bounds__(128, 2) void oklab_solve_simt_topk_kernel(
    const uint8_t *__restrict__ cur,
    const float *__restrict__ alpha_masks,   /* [glyphs, 72] FP32 */
    const float *__restrict__ inv_det,       /* [glyphs] */
    const int64_t *__restrict__ prev_glyph,  /* [cells] or nullptr */
    int glyphs,
    uint16_t *__restrict__ topk_idx,
    half *__restrict__ topk_rel,
    float *__restrict__ stats,
    float *__restrict__ prev_rel_out,
    int cells, int H, int W) {
    __shared__ union __align__(16) {
        struct {
            float centered[AK_PIXELS][3][AK_OKLAB_TILE]; /* 72 * 3 * 16 * 4 = 13,824 B */
            union {
                float lin_lut[256];                      /*  1,024 B */
                float m[AK_OKLAB_P_CHUNK][AK_OKLAB_TG];  /* 24 * 64 * 4 = 6,144 B */
            } buf;
        } s12;                                           /* 19,968 B */
        struct {
            uint32_t cand_k[AK_OKLAB_TILE][65];          /* 16 * 65 * 4 = 4,160 B */
            double   t_sum[AK_OKLAB_TILE][16];           /* 16 * 16 * 8 = 2,048 B */
            double   t_sumsq[AK_OKLAB_TILE][16];         /* 16 * 16 * 8 = 2,048 B */
            float    t_min1[AK_OKLAB_TILE][16];          /* 16 * 16 * 4 = 1,024 B */
            float    t_min2[AK_OKLAB_TILE][16];          /* 16 * 16 * 4 = 1,024 B */
            uint16_t t_min1_g[AK_OKLAB_TILE][16];        /* 16 * 16 * 2 =   512 B */
        } s3;                                            /* 10,816 B */
    } smem;
    __shared__ float energy[AK_OKLAB_TILE];
    __shared__ int prev_g_s[AK_OKLAB_TILE];
    __shared__ float prev_rmse_s[AK_OKLAB_TILE];

    for (int i = threadIdx.x; i < 256; i += 128) smem.s12.buf.lin_lut[i] = ak_lin_lut[i];
    if (threadIdx.x < AK_OKLAB_TILE) {
        int cell = blockIdx.x * AK_OKLAB_TILE + threadIdx.x;
        int64_t pg = (cell < cells && prev_glyph != nullptr) ? prev_glyph[cell] : -1;
        prev_g_s[threadIdx.x] = (pg >= 0 && pg < glyphs) ? (int)pg : -1;
        prev_rmse_s[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_cell0 = blockIdx.x * AK_OKLAB_TILE;

    /* Step 1: Load 16 cells (4/warp), convert sRGB -> Oklab, center, compute energy. */
    for (int c = warp; c < AK_OKLAB_TILE; c += AK_OKLAB_WARPS) {
        int cell = block_cell0 + c;
        int valid = cell < cells;
        int base = valid ? ak_cell_offset(cell, H, W) : 0;
        float pL[3], pA[3], pB[3];
        float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;

        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (valid && p < AK_PIXELS) {
                int at = base + (p / AK_CELL_W * W + p % AK_CELL_W) * 3;
                ak_linear_to_oklab3_fast(smem.s12.buf.lin_lut[cur[at]],
                                         smem.s12.buf.lin_lut[cur[at + 1]],
                                         smem.s12.buf.lin_lut[cur[at + 2]],
                                         &pL[it], &pA[it], &pB[it]);
                sumL += pL[it];
                sumA += pA[it];
                sumB += pB[it];
            } else {
                pL[it] = pA[it] = pB[it] = 0.0f;
            }
        }
        float muL = ak_warp_sum_f(sumL) * (1.0f / (float)AK_PIXELS);
        float muA = ak_warp_sum_f(sumA) * (1.0f / (float)AK_PIXELS);
        float muB = ak_warp_sum_f(sumB) * (1.0f / (float)AK_PIXELS);

        float en = 0.0f;
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < AK_PIXELS) {
                float cL = valid ? (pL[it] - muL) : 0.0f;
                float cA = valid ? (pA[it] - muA) : 0.0f;
                float cB = valid ? (pB[it] - muB) : 0.0f;
                smem.s12.centered[p][0][c] = cL;
                smem.s12.centered[p][1][c] = cA;
                smem.s12.centered[p][2][c] = cB;
                if (valid) en += cL * cL + cA * cA + cB * cB;
            }
        }
        en = ak_warp_sum_f(en);
        if (lane == 0) energy[c] = en;
    }
    __syncthreads();

    /* Step 2: 2x4 register-tiled projection with streaming top-4 per thread + double sum/sumsq. */
    int c_pair = threadIdx.x & 7;
    int g_quad = threadIdx.x >> 3; /* 0..15 */
    int c0 = 2 * c_pair;
    int g_base = 4 * g_quad;
    float en0 = energy[c0];
    float en1 = energy[c0 + 1];
    float inv_px = 1.0f / (float)AK_PIXELS;

    float b_r[2][4];
    uint16_t b_g[2][4];
    double c_sum[2] = {0.0, 0.0};
    double c_sumsq[2] = {0.0, 0.0};
#pragma unroll
    for (int ci = 0; ci < 2; ci++) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            b_r[ci][k] = 3.4e38f;
            b_g[ci][k] = 0;
        }
    }

    for (int g0 = 0; g0 < glyphs; g0 += AK_OKLAB_TG) {
        float acc[2][4][3];
#pragma unroll
        for (int ci = 0; ci < 2; ci++)
#pragma unroll
            for (int gi = 0; gi < 4; gi++)
                acc[ci][gi][0] = acc[ci][gi][1] = acc[ci][gi][2] = 0.0f;

        for (int p0 = 0; p0 < AK_PIXELS; p0 += AK_OKLAB_P_CHUNK) {
            for (int idx = threadIdx.x; idx < AK_OKLAB_P_CHUNK * AK_OKLAB_TG; idx += 128) {
                int gl = idx / AK_OKLAB_P_CHUNK;
                int dp = idx % AK_OKLAB_P_CHUNK;
                int g_glob = g0 + gl;
                smem.s12.buf.m[dp][gl] = (g_glob < glyphs) ? alpha_masks[(size_t)g_glob * AK_PIXELS + (p0 + dp)] : 0.0f;
            }
            __syncthreads();

#pragma unroll 4
            for (int dp = 0; dp < AK_OKLAB_P_CHUNK; dp++) {
                int p = p0 + dp;
                float4 mv = *(const float4 *)&smem.s12.buf.m[dp][g_base];
                float2 xL = *(const float2 *)&smem.s12.centered[p][0][c0];
                float2 xA = *(const float2 *)&smem.s12.centered[p][1][c0];
                float2 xB = *(const float2 *)&smem.s12.centered[p][2][c0];
                float ms[4] = {mv.x, mv.y, mv.z, mv.w};
#pragma unroll
                for (int gi = 0; gi < 4; gi++) {
                    acc[0][gi][0] = fmaf(ms[gi], xL.x, acc[0][gi][0]);
                    acc[0][gi][1] = fmaf(ms[gi], xA.x, acc[0][gi][1]);
                    acc[0][gi][2] = fmaf(ms[gi], xB.x, acc[0][gi][2]);
                    acc[1][gi][0] = fmaf(ms[gi], xL.y, acc[1][gi][0]);
                    acc[1][gi][1] = fmaf(ms[gi], xA.y, acc[1][gi][1]);
                    acc[1][gi][2] = fmaf(ms[gi], xB.y, acc[1][gi][2]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
            int g = g0 + g_base + gi;
            if (g < glyphs) {
                float idet = inv_det[g];
                float w_exp = (idet > 0.0f) ? idet : 0.0f;
#pragma unroll
                for (int ci = 0; ci < 2; ci++) {
                    int c = c0 + ci;
                    if (block_cell0 + c < cells) {
                        float en = (ci == 0) ? en0 : en1;
                        float n2 = fmaf(acc[ci][gi][0], acc[ci][gi][0],
                                        fmaf(acc[ci][gi][1], acc[ci][gi][1], acc[ci][gi][2] * acc[ci][gi][2]));
                        float err = fmaxf(en * inv_px - w_exp * n2, 0.0f);
                        float rmse = (err > 1e-12f) ? sqrtf(err) : 0.0f;
                        double rd = (double)rmse;
                        c_sum[ci] += rd;
                        c_sumsq[ci] += rd * rd;
                        if (rmse < b_r[ci][3]) {
                            if (rmse < b_r[ci][0]) {
                                b_r[ci][3] = b_r[ci][2]; b_g[ci][3] = b_g[ci][2];
                                b_r[ci][2] = b_r[ci][1]; b_g[ci][2] = b_g[ci][1];
                                b_r[ci][1] = b_r[ci][0]; b_g[ci][1] = b_g[ci][0];
                                b_r[ci][0] = rmse;       b_g[ci][0] = (uint16_t)g;
                            } else if (rmse < b_r[ci][1]) {
                                b_r[ci][3] = b_r[ci][2]; b_g[ci][3] = b_g[ci][2];
                                b_r[ci][2] = b_r[ci][1]; b_g[ci][2] = b_g[ci][1];
                                b_r[ci][1] = rmse;       b_g[ci][1] = (uint16_t)g;
                            } else if (rmse < b_r[ci][2]) {
                                b_r[ci][3] = b_r[ci][2]; b_g[ci][3] = b_g[ci][2];
                                b_r[ci][2] = rmse;       b_g[ci][2] = (uint16_t)g;
                            } else {
                                b_r[ci][3] = rmse;       b_g[ci][3] = (uint16_t)g;
                            }
                        }
                        if (g == prev_g_s[c]) prev_rmse_s[c] = rmse;
                    }
                }
            }
        }
    }
    __syncthreads(); /* smem.s12 is now dead; stage Step-3 stats in smem.s3 */

#pragma unroll
    for (int ci = 0; ci < 2; ci++) {
        int c = c0 + ci;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            smem.s3.cand_k[c][g_quad * 4 + k] =
                (b_r[ci][k] < 3.0e38f) ? ak_pack_cand_key(b_r[ci][k], b_g[ci][k]) : 0xFFFFFFFFu;
        }
        smem.s3.t_min1[c][g_quad]   = b_r[ci][0];
        smem.s3.t_min2[c][g_quad]   = b_r[ci][1];
        smem.s3.t_min1_g[c][g_quad] = b_g[ci][0];
        smem.s3.t_sum[c][g_quad]    = c_sum[ci];
        smem.s3.t_sumsq[c][g_quad]  = c_sumsq[ci];
    }
    __syncthreads();

    /* Step 3: 4 cells/warp — reduce 16 buckets + exact 64 -> Top-32 warp bitonic merge. */
    for (int c = warp; c < AK_OKLAB_TILE; c += AK_OKLAB_WARPS) {
        int cell = block_cell0 + c;
        if (cell >= cells) break;

        float min1 = 3.4e38f, min2 = 3.4e38f, inv_spread = 0.0f;
        uint16_t min1_g = 0;
        if (lane == 0) {
            double sum_d = 0.0, sumsq_d = 0.0;
            for (int q = 0; q < 16; q++) {
                float o1 = smem.s3.t_min1[c][q];
                float o2 = smem.s3.t_min2[c][q];
                uint16_t og = smem.s3.t_min1_g[c][q];
                if (o1 < min1 || (o1 == min1 && og < min1_g)) min1_g = og;
                min2 = fminf(fmaxf(min1, o1), fminf(min2, o2));
                min1 = fminf(min1, o1);
                sum_d += smem.s3.t_sum[c][q];
                sumsq_d += smem.s3.t_sumsq[c][q];
            }
            double var_d = (sumsq_d - (sum_d * sum_d) / (double)glyphs) / (double)(glyphs - 1);
            float std_rmse = (var_d > 1e-12) ? (float)sqrt(var_d) : 0.0f;
            inv_spread = 1.0f / (std_rmse + 1e-3f);
            if (stats != nullptr) {
                stats[(size_t)cell * 3 + 0] = min1;
                stats[(size_t)cell * 3 + 1] = std_rmse;
                stats[(size_t)cell * 3 + 2] = min2 - min1;
            }
            if (prev_rel_out != nullptr) {
                prev_rel_out[cell] = (prev_g_s[c] >= 0) ? fmaxf((prev_rmse_s[c] - min1) * inv_spread, 0.0f) : 0.0f;
            }
        }
        min1 = __shfl_sync(0xffffffff, min1, 0);
        inv_spread = __shfl_sync(0xffffffff, inv_spread, 0);
        min1_g = (uint16_t)__shfl_sync(0xffffffff, (int)min1_g, 0);

        uint32_t a = ak_warp_bitonic_sort32(smem.s3.cand_k[c][lane], lane);
        uint32_t b = ak_warp_bitonic_sort32(smem.s3.cand_k[c][32 + lane], lane);
        uint32_t b_rev = __shfl_sync(0xffffffff, b, 31 - lane);
        a = ak_warp_bitonic_merge32(min(a, b_rev), lane);

        uint16_t best_g;
        float best_r;
        if (a == 0xFFFFFFFFu) {
            best_g = min1_g;
            best_r = min1;
        } else {
            best_g = (uint16_t)(a & 0xFFFFu);
            best_r = __half2float(__ushort_as_half((uint16_t)(a >> 16)));
        }
        topk_idx[(size_t)cell * AK_TOPK_CANDS + lane] = best_g;
        topk_rel[(size_t)cell * AK_TOPK_CANDS + lane] = __float2half_rn(fmaxf((best_r - min1) * inv_spread, 0.0f));
    }
}

/* ============================================================================
 * 2. pixel_enc.0 Kernels (WMMA TC + SIMT fallback)
 * ============================================================================
 * Reads uint8 (cur, prev, shown) directly, computes 3x3 stride-3 conv + bias + FP32 SiLU
 * -> NHWC [N * (H/3) * (W/3), enc0_co] FP16.
 * Weight layout: [ceil16(enc0_co), AK_ENC0_KPAD=96] FP16 (OHWI 81 elems zero-padded to 96).
 * Launch TC:   grid = (total_patches + 63) / 64, block = 128.
 * Launch SIMT: grid = (total_patches + 15) / 16, block = 128.
 */

static __global__ void pixel_enc0_tc_kernel(
    const uint8_t *__restrict__ cur,
    const uint8_t *__restrict__ prev,
    const uint8_t *__restrict__ shown,
    const half *__restrict__ weight_fp16,
    const float *__restrict__ bias,
    half *__restrict__ out_enc,
    int N, int H, int W, int out_ch) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ float lut_u2f[256];
    __shared__ float lut_2m1[256];
    __shared__ half patches[AK_ENC0_WARPS][16][AK_ENC0_KPAD];
    __shared__ float out_tile[AK_ENC0_WARPS][16][16];

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        float u = (float)i * (1.0f / 255.0f);
        lut_u2f[i] = u;
        lut_2m1[i] = u * 2.0f - 1.0f;
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int PH = H / 3, PW = W / 3;
    int total_patches = N * PH * PW;
    int patch0 = (blockIdx.x * AK_ENC0_WARPS + warp) * 16;
    if (patch0 >= total_patches) return;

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
    for (int idx = lane; idx < 16 * (AK_ENC0_KPAD - 81); idx += 32) {
        int m = idx / (AK_ENC0_KPAD - 81);
        int k = 81 + idx % (AK_ENC0_KPAD - 81);
        patches[warp][m][k] = __float2half_rn(0.0f);
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag[AK_ENC0_KPAD / 16];
#pragma unroll
    for (int t = 0; t < AK_ENC0_KPAD / 16; t++) {
        wmma::load_matrix_sync(a_frag[t], &patches[warp][0][t * 16], AK_ENC0_KPAD);
    }

    int oc_col = lane & 15;
    int m_start = lane >> 4;
    for (int c0 = 0; c0 < out_ch; c0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int t = 0; t < AK_ENC0_KPAD / 16; t++) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, weight_fp16 + (size_t)c0 * AK_ENC0_KPAD + t * 16, AK_ENC0_KPAD);
            wmma::mma_sync(acc, a_frag[t], b_frag, acc);
        }
        wmma::store_matrix_sync(&out_tile[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();

        int oc = c0 + oc_col;
        if (oc < out_ch) {
            float b_val = bias ? bias[oc] : 0.0f;
            for (int r = 0; r < 8; r++) {
                int m = m_start + 2 * r;
                int p_idx = patch0 + m;
                if (p_idx >= total_patches) break;
                float v = out_tile[warp][m][oc_col] + b_val;
                out_enc[(size_t)p_idx * out_ch + oc] = __float2half_rn(ak_silu(v));
            }
        }
        __syncwarp();
    }
#else
    (void)cur; (void)prev; (void)shown; (void)weight_fp16; (void)bias; (void)out_enc;
    (void)N; (void)H; (void)W; (void)out_ch;
#endif
}

static __global__ void pixel_enc0_simt_kernel(
    const uint8_t *__restrict__ cur,
    const uint8_t *__restrict__ prev,
    const uint8_t *__restrict__ shown,
    const half *__restrict__ weight_fp16,    /* same [ceil16(out_ch), 96] FP16 layout */
    const float *__restrict__ bias,
    half *__restrict__ out_enc,
    int N, int H, int W, int out_ch) {
    __shared__ float lut_u2f[256];
    __shared__ float lut_2m1[256];
    __shared__ float patches[16][82]; /* 16 * 82 * 4 = 5,248 B (padded to 82 for half2 dot) */

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        float u = (float)i * (1.0f / 255.0f);
        lut_u2f[i] = u;
        lut_2m1[i] = u * 2.0f - 1.0f;
    }
    __syncthreads();

    int PH = H / 3, PW = W / 3;
    int total_patches = N * PH * PW;
    int patch0 = blockIdx.x * 16;
    if (patch0 >= total_patches) return;

    for (int idx = threadIdx.x; idx < 16 * 9; idx += blockDim.x) {
        int m = idx / 9;
        int sub = idx % 9;
        int p_idx = patch0 + m;
        float *dst = &patches[m][sub * 9];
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
            dst[0] = lut_2m1[cr];
            dst[1] = lut_2m1[cg];
            dst[2] = lut_2m1[cb];
            dst[3] = lut_u2f[cr] - lut_u2f[pr];
            dst[4] = lut_u2f[cg] - lut_u2f[pg];
            dst[5] = lut_u2f[cb] - lut_u2f[pb];
            dst[6] = lut_u2f[cr] - lut_u2f[sr];
            dst[7] = lut_u2f[cg] - lut_u2f[sg];
            dst[8] = lut_u2f[cb] - lut_u2f[sb];
        } else {
            for (int k = 0; k < 9; k++) dst[k] = 0.0f;
        }
    }
    if (threadIdx.x < 16) patches[threadIdx.x][81] = 0.0f;
    __syncthreads();

    int total_out = 16 * out_ch;
    for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        int m = idx / out_ch;
        int oc = idx % out_ch;
        int p_idx = patch0 + m;
        if (p_idx >= total_patches) continue;

        const float *px_row = patches[m];
        const half2 *w2 = (const half2 *)(weight_fp16 + (size_t)oc * AK_ENC0_KPAD);
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 8
        for (int k2 = 0; k2 < 40; k2++) {
            float2 wv = __half22float2(w2[k2]);
            acc0 = fmaf(px_row[2 * k2 + 0], wv.x, acc0);
            acc1 = fmaf(px_row[2 * k2 + 1], wv.y, acc1);
        }
        acc0 = fmaf(px_row[80], __half2float(weight_fp16[(size_t)oc * AK_ENC0_KPAD + 80]), acc0 + acc1);
        float v = acc0 + (bias ? bias[oc] : 0.0f);
        out_enc[(size_t)p_idx * out_ch + oc] = __float2half_rn(ak_silu(v));
    }
}

/* ============================================================================
 * 3. Reusable GEMM Kernels (WMMA FP16 + FP32 SIMT fallback)
 * ============================================================================
 * Computes C[M, N] = epi(A[M, K] @ B[N, K]^T + bias[N]) for arbitrary (M, K, N).
 * Weight layout B: [N_pad, K_pad] FP16 row-major, where K_pad = ceil16(K), N_pad = ceil16(N).
 * Grid convention (BOTH WMMA and SIMT):
 *   blockIdx.x -> M tile (grid.x = ceil(M / BM))
 *   blockIdx.y -> N tile (grid.y = ceil(N / BN))
 */

template <int A_MODE>
static __device__ __forceinline__ half ak_load_a_half(
    const half *__restrict__ A, int m, int k, int M, int K, const AnitermGemmAux &aux) {
    if (m >= M || k >= K) return __float2half_rn(0.0f);
    if (A_MODE == AK_A_DENSE) {
        return A[(size_t)m * K + k];
    } else if (A_MODE == AK_A_OCTANT_4X2) {
        int row = m / aux.cols;
        int col = m % aux.cols;
        int oct = k / aux.enc0_co;
        int ci = k % aux.enc0_co;
        int py = row * 4 + (oct >> 1);
        int px = col * 2 + (oct & 1);
        return A[((size_t)py * (2 * aux.cols) + px) * aux.enc0_co + ci];
    } else if (A_MODE == AK_A_CAT_CELL_PROJ) {
        int k_main = K - 6;
        if (k < k_main) return A[(size_t)m * k_main + k];
        int c = k - k_main;
        float f = 0.0f;
        if (c < 3) {
            f = aux.stats[(size_t)m * 3 + c] * 10.0f;
        } else if (c == 3) {
            f = (aux.prev_rel != nullptr) ? (fminf(fmaxf(aux.prev_rel[m], 0.0f), 10.0f) * 0.2f) : 0.0f;
        } else if (c == 4) {
            f = (aux.age != nullptr) ? (log1pf(fmaxf(aux.age[m], 0.0f)) * (1.0f / 3.0f)) : 0.0f;
        } else {
            f = (aux.d_params != nullptr) ? aux.d_params->u_lam : 0.0f;
        }
        return __float2half_rn(f);
    } else if (A_MODE == AK_A_CAT_COLOUR) {
        int k_main = K - 6;
        if (k < k_main) return A[(size_t)m * k_main + k];
        int c = k - k_main;
        float f = (c < 3) ? aux.fg_lab[(size_t)m * 3 + c] : aux.bg_lab[(size_t)m * 3 + (c - 3)];
        return __float2half_rn(f);
    } else { /* AK_A_IM2COL_3X3 */
        int Ci = aux.enc0_co;
        int tap = k / Ci;
        int ci  = k - tap * Ci;
        int ky  = tap / 3;
        int kx  = tap - ky * 3;
        int r   = m / aux.cols;
        int c   = m - r * aux.cols;
        int nr  = r + ky - 1;
        int nc  = c + kx - 1;
        if (nr < 0 || nr >= aux.rows || nc < 0 || nc >= aux.cols) return __float2half_rn(0.0f);
        return A[((size_t)nr * aux.cols + nc) * Ci + ci];
    }
}

template <int EPI>
static __device__ __forceinline__ void ak_gemm_epilogue(
    float acc_val, int m, int n, int N,
    const float *__restrict__ bias,
    half *__restrict__ out_fp16,
    const AnitermGemmAux &aux) {
    float v = acc_val + (bias ? bias[n] : 0.0f);
    if (EPI == AK_EPI_NONE) {
        out_fp16[(size_t)m * N + n] = __float2half_rn(v);
    } else if (EPI == AK_EPI_SILU) {
        out_fp16[(size_t)m * N + n] = __float2half_rn(ak_silu(v));
    } else if (EPI == AK_EPI_RES_GAMMA_FILM) {
        if (aux.film_buf != nullptr) {
            float fs = aux.film_buf[aux.film_off + n];
            float fb = aux.film_buf[aux.film_off + N + n];
            v = v * (1.0f + fs) + fb;
        }
        float r = __half2float(aux.res_fp16[(size_t)m * N + n]);
        out_fp16[(size_t)m * N + n] = __float2half_rn(r + aux.gamma[n] * v);
    } else if (EPI == AK_EPI_TANH_SCALE) {
        aux.out_fp32[(size_t)m * N + n] = tanhf(v) * aux.colour_scale[n];
    } else if (EPI == AK_EPI_FP32_NONE) {
        aux.out_fp32[(size_t)m * N + n] = v;
    } else if (EPI == AK_EPI_HEADS_SCATTER_RERANK) {
        int rr = aux.head_dim;
        if (n < rr) {
            aux.out_head_a[(size_t)m * rr + n] = __float2half_rn(v);
        } else if (n < 2 * rr) {
            aux.out_head_b[(size_t)m * rr + (n - rr)] = __float2half_rn(v);
        } else if (n < 2 * rr + 2) {
            aux.out_err_mod[(size_t)m * 2 + (n - 2 * rr)] = __float2half_rn(v);
        } else if (n == 2 * rr + 2) {
            float kb = (aux.d_params != nullptr) ? aux.d_params->keep_bias : 0.0f;
            aux.out_keep[m] = 6.0f * ak_sigmoid(v) + kb;
        } else if (n == 2 * rr + 3) {
            aux.out_hold[m] = v;
        }
    } else if (EPI == AK_EPI_HEADS_SCATTER_SPATIAL) {
        int bd = aux.head_dim;
        if (n < bd) {
            aux.out_head_a[(size_t)m * bd + n] = __float2half_rn(v);
        } else if (n < bd + 2) {
            aux.out_err_mod[(size_t)m * 2 + (n - bd)] = __float2half_rn(v);
        } else if (n == bd + 2) {
            float kb = (aux.d_params != nullptr) ? aux.d_params->keep_bias : 0.0f;
            aux.out_keep[m] = 6.0f * ak_sigmoid(v) + kb;
        } else if (n == bd + 3) {
            aux.out_hold[m] = v;
        }
    }
}

/* WMMA FP16 GEMM: BM=64, BN in {64, 32, 16}, BK=32, 4 warps (128 threads), +8 skew SMEM. */
template <int BM, int BN, int A_MODE, int EPI>
static __global__ __launch_bounds__(128, 2) void gemm_wmma_kernel(
    const half *__restrict__ A,
    const half *__restrict__ B,      /* [N_pad, K_pad] FP16 */
    const float *__restrict__ bias,  /* [N] FP32 or nullptr */
    half *__restrict__ out_fp16,     /* [M, N] FP16 (unused for TANH_SCALE / HEADS_SCATTER) */
    int M, int K, int N, int K_pad, int N_pad,
    AnitermGemmAux aux) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int BK = 32;
    constexpr int S_STRIDE = BK + 8; /* 40 halfs = 80 B (16B aligned, bank-conflict free) */
    constexpr int WARPS_N = (BN >= 32) ? 2 : 1;
    constexpr int WARPS_M = 4 / WARPS_N;
    constexpr int WM_TILES = (BM / WARPS_M) / 16;
    constexpr int WN_TILES = (BN / WARPS_N) / 16;

    __shared__ union __align__(16) {
        struct {
            half sA[BM][S_STRIDE];
            half sB[BN][S_STRIDE];
        } ab;
        float sC[4][16][20]; /* 4 warps x 16 x 20 floats (80 B stride, 16B aligned) */
    } smem;

    int bm0 = blockIdx.x * BM;
    int bn0 = blockIdx.y * BN;
    if (bm0 >= M || bn0 >= N) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_m = warp / WARPS_N;
    int warp_n = warp % WARPS_N;
    int warp_m0 = warp_m * (WM_TILES * 16);
    int warp_n0 = warp_n * (WN_TILES * 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; mi++)
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ni++)
            wmma::fill_fragment(acc[mi][ni], 0.0f);

    int a_vec8 = (A_MODE == AK_A_DENSE) && ((K & 7) == 0) && (((uintptr_t)A & 15) == 0);
    int oct_vec8 = (A_MODE == AK_A_OCTANT_4X2) && ((aux.enc0_co & 7) == 0) && (((uintptr_t)A & 15) == 0);
    int im2_vec8 = (A_MODE == AK_A_IM2COL_3X3) && ((aux.enc0_co & 7) == 0) && (((uintptr_t)A & 15) == 0);
    int cat_vec8 = (A_MODE == AK_A_CAT_CELL_PROJ || A_MODE == AK_A_CAT_COLOUR) &&
                   (((K - 6) & 7) == 0) && (((uintptr_t)A & 15) == 0);
    int b_vec8 = (((uintptr_t)B & 15) == 0);

    for (int bk = 0; bk < K; bk += BK) {
        /* Load sA[BM][BK] */
        if (A_MODE == AK_A_DENSE && a_vec8) {
#pragma unroll
            for (int idx = threadIdx.x; idx < (BM * BK) / 8; idx += 128) {
                int lm = idx >> 2;
                int lk = (idx & 3) << 3;
                int m_glob = bm0 + lm;
                int k_glob = bk + lk;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m_glob < M && k_glob < K) {
                    v = *(const uint4 *)(A + (size_t)m_glob * K + k_glob);
                }
                *(uint4 *)(&smem.ab.sA[lm][lk]) = v;
            }
        } else if (A_MODE == AK_A_OCTANT_4X2 && oct_vec8) {
#pragma unroll
            for (int idx = threadIdx.x; idx < (BM * BK) / 8; idx += 128) {
                int lm = idx >> 2;
                int lk = (idx & 3) << 3;
                int m_glob = bm0 + lm;
                int k_glob = bk + lk;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m_glob < M && k_glob < K) {
                    int row = m_glob / aux.cols;
                    int col = m_glob % aux.cols;
                    int oct = k_glob / aux.enc0_co;
                    int ci = k_glob % aux.enc0_co;
                    int py = row * 4 + (oct >> 1);
                    int px = col * 2 + (oct & 1);
                    v = *(const uint4 *)(A + ((size_t)py * (2 * aux.cols) + px) * aux.enc0_co + ci);
                }
                *(uint4 *)(&smem.ab.sA[lm][lk]) = v;
            }
        } else if (A_MODE == AK_A_IM2COL_3X3 && im2_vec8) {
            int Ci = aux.enc0_co;
#pragma unroll
            for (int idx = threadIdx.x; idx < (BM * BK) / 8; idx += 128) {
                int lm = idx >> 2;
                int lk = (idx & 3) << 3;
                int m_glob = bm0 + lm;
                int k_glob = bk + lk;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m_glob < M && k_glob < K) {
                    int tap = k_glob / Ci;
                    int ci  = k_glob - tap * Ci;
                    int ky  = tap / 3;
                    int kx  = tap - ky * 3;
                    int r   = m_glob / aux.cols;
                    int c   = m_glob - r * aux.cols;
                    int nr  = r + ky - 1;
                    int nc  = c + kx - 1;
                    if (nr >= 0 && nr < aux.rows && nc >= 0 && nc < aux.cols) {
                        v = *(const uint4 *)(A + ((size_t)nr * aux.cols + nc) * Ci + ci);
                    }
                }
                *(uint4 *)(&smem.ab.sA[lm][lk]) = v;
            }
        } else if ((A_MODE == AK_A_CAT_CELL_PROJ || A_MODE == AK_A_CAT_COLOUR) && cat_vec8 && bk + BK <= K - 6) {
            int k_main = K - 6;
#pragma unroll
            for (int idx = threadIdx.x; idx < (BM * BK) / 8; idx += 128) {
                int lm = idx >> 2;
                int lk = (idx & 3) << 3;
                int m_glob = bm0 + lm;
                int k_glob = bk + lk;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (m_glob < M) {
                    v = *(const uint4 *)(A + (size_t)m_glob * k_main + k_glob);
                }
                *(uint4 *)(&smem.ab.sA[lm][lk]) = v;
            }
        } else {
            for (int idx = threadIdx.x; idx < BM * BK; idx += 128) {
                int lm = idx >> 5;
                int lk = idx & 31;
                smem.ab.sA[lm][lk] = ak_load_a_half<A_MODE>(A, bm0 + lm, bk + lk, M, K, aux);
            }
        }

        /* Load sB[BN][BK] from B[N_pad, K_pad] */
        if (b_vec8) {
#pragma unroll
            for (int idx = threadIdx.x; idx < (BN * BK) / 8; idx += 128) {
                int ln = idx >> 2;
                int lk = (idx & 3) << 3;
                int n_glob = bn0 + ln;
                int k_glob = bk + lk;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (n_glob < N_pad && k_glob < K_pad) {
                    v = *(const uint4 *)(B + (size_t)n_glob * K_pad + k_glob);
                }
                *(uint4 *)(&smem.ab.sB[ln][lk]) = v;
            }
        } else {
            for (int idx = threadIdx.x; idx < BN * BK; idx += 128) {
                int ln = idx >> 5;
                int lk = idx & 31;
                int n_glob = bn0 + ln;
                int k_glob = bk + lk;
                smem.ab.sB[ln][lk] = (n_glob < N_pad && k_glob < K_pad)
                                         ? B[(size_t)n_glob * K_pad + k_glob]
                                         : __float2half_rn(0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f[WM_TILES];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f[WN_TILES];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; mi++) {
                wmma::load_matrix_sync(a_f[mi], &smem.ab.sA[warp_m0 + mi * 16][kk], S_STRIDE);
            }
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ni++) {
                wmma::load_matrix_sync(b_f[ni], &smem.ab.sB[warp_n0 + ni * 16][kk], S_STRIDE);
            }
#pragma unroll
            for (int mi = 0; mi < WM_TILES; mi++) {
#pragma unroll
                for (int ni = 0; ni < WN_TILES; ni++) {
                    wmma::mma_sync(acc[mi][ni], a_f[mi], b_f[ni], acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

    /* Epilogue via sC staging */
#pragma unroll
    for (int mi = 0; mi < WM_TILES; mi++) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ni++) {
            wmma::store_matrix_sync(&smem.sC[warp][0][0], acc[mi][ni], 20, wmma::mem_row_major);
            __syncwarp();
            int tile_m0 = bm0 + warp_m0 + mi * 16;
            int tile_n0 = bn0 + warp_n0 + ni * 16;
#pragma unroll
            for (int e = lane; e < 256; e += 32) {
                int r = e >> 4;
                int c = e & 15;
                int m_glob = tile_m0 + r;
                int n_glob = tile_n0 + c;
                if (m_glob < M && n_glob < N) {
                    ak_gemm_epilogue<EPI>(smem.sC[warp][r][c], m_glob, n_glob, N, bias, out_fp16, aux);
                }
            }
            __syncwarp();
        }
    }
#else
    (void)A; (void)B; (void)bias; (void)out_fp16;
    (void)M; (void)K; (void)N; (void)K_pad; (void)N_pad; (void)aux;
#endif
}

/* SIMT FP32-accumulating fallback GEMM (32x32 block tile, 2x2 register tile, 256 threads/block).
 * Reads the EXACT same [N_pad, K_pad] FP16 weight buffer B as gemm_wmma_kernel. */
template <int A_MODE, int EPI>
static __global__ __launch_bounds__(256, 2) void gemm_simt_kernel(
    const half *__restrict__ A,
    const half *__restrict__ B,      /* [N_pad, K_pad] FP16 */
    const float *__restrict__ bias,  /* [N] FP32 or nullptr */
    half *__restrict__ out_fp16,
    int M, int K, int N, int K_pad, int N_pad,
    AnitermGemmAux aux) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 16;

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];

    int bm0 = blockIdx.x * BM;
    int bn0 = blockIdx.y * BN;
    if (bm0 >= M || bn0 >= N) return;

    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    int r0 = ty * 2;
    int c0 = tx * 2;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int bk = 0; bk < K; bk += BK) {
#pragma unroll
        for (int it = 0; it < 2; it++) {
            int idx = threadIdx.x + it * 256;
            int l = idx >> 4;
            int lk = idx & 15;
            sA[l][lk] = __half2float(ak_load_a_half<A_MODE>(A, bm0 + l, bk + lk, M, K, aux));
            int n_glob = bn0 + l;
            int k_glob = bk + lk;
            sB[l][lk] = (n_glob < N_pad && k_glob < K_pad) ? __half2float(B[(size_t)n_glob * K_pad + k_glob]) : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a0 = sA[r0 + 0][k];
            float a1 = sA[r0 + 1][k];
            float b0 = sB[c0 + 0][k];
            float b1 = sB[c0 + 1][k];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    int m0 = bm0 + r0, m1 = m0 + 1;
    int n0 = bn0 + c0, n1 = n0 + 1;
    if (m0 < M) {
        if (n0 < N) ak_gemm_epilogue<EPI>(acc00, m0, n0, N, bias, out_fp16, aux);
        if (n1 < N) ak_gemm_epilogue<EPI>(acc01, m0, n1, N, bias, out_fp16, aux);
    }
    if (m1 < M) {
        if (n0 < N) ak_gemm_epilogue<EPI>(acc10, m1, n0, N, bias, out_fp16, aux);
        if (n1 < N) ak_gemm_epilogue<EPI>(acc11, m1, n1, N, bias, out_fp16, aux);
    }
}

/* Convenience host-side GEMM launcher dispatching WMMA (BN=64/32/16) or SIMT. */
template <int A_MODE, int EPI>
static inline cudaError_t ak_launch_gemm(
    int use_tc,
    const half *A, const half *B, const float *bias, half *out_fp16,
    int M, int K, int N, int K_pad, int N_pad,
    const AnitermGemmAux &aux, cudaStream_t stream) {
    if (M <= 0 || K <= 0 || N <= 0) return cudaSuccess;
    if (use_tc) {
        if (N <= 16) {
            dim3 grid((M + 63) / 64, (N + 15) / 16);
            gemm_wmma_kernel<64, 16, A_MODE, EPI><<<grid, 128, 0, stream>>>(
                A, B, bias, out_fp16, M, K, N, K_pad, N_pad, aux);
        } else if (N <= 32) {
            dim3 grid((M + 63) / 64, (N + 31) / 32);
            gemm_wmma_kernel<64, 32, A_MODE, EPI><<<grid, 128, 0, stream>>>(
                A, B, bias, out_fp16, M, K, N, K_pad, N_pad, aux);
        } else {
            dim3 grid((M + 63) / 64, (N + 63) / 64);
            gemm_wmma_kernel<64, 64, A_MODE, EPI><<<grid, 128, 0, stream>>>(
                A, B, bias, out_fp16, M, K, N, K_pad, N_pad, aux);
        }
    } else {
        dim3 grid((M + 31) / 32, (N + 31) / 32);
        gemm_simt_kernel<A_MODE, EPI><<<grid, 256, 0, stream>>>(
            A, B, bias, out_fp16, M, K, N, K_pad, N_pad, aux);
    }
    return cudaGetLastError();
}

/* ============================================================================
 * 4. Spatial NHWC Kernels (fully parameterized by W, U, flow_hidden)
 * ============================================================================ */

/* Zero-padded 5x5 depthwise conv with folded BN weights [25, C] + bias [C] (FP32 accum -> FP16). */
static __global__ void dw5x5_nhwc_kernel(
    const half *__restrict__ x,
    const float *__restrict__ dw_w,   /* [25, C] HWc */
    const float *__restrict__ dw_b,   /* [C] */
    half *__restrict__ out,
    int R, int C_grid, int C_ch) {
    size_t total = (size_t)R * C_grid * C_ch;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch = (int)(idx % C_ch);
    int cell = (int)(idx / C_ch);
    int r = cell / C_grid;
    int c = cell % C_grid;

    float acc = dw_b ? dw_b[ch] : 0.0f;
#pragma unroll
    for (int ky = 0; ky < 5; ky++) {
        int nr = r + ky - 2;
        if (nr < 0 || nr >= R) continue;
        size_t row_off = (size_t)nr * C_grid;
#pragma unroll
        for (int kx = 0; kx < 5; kx++) {
            int nc = c + kx - 2;
            if (nc < 0 || nc >= C_grid) continue;
            float xv = __half2float(x[(row_off + nc) * C_ch + ch]);
            acc = fmaf(xv, dw_w[(ky * 5 + kx) * C_ch + ch], acc);
        }
    }
    out[idx] = __float2half_rn(acc);
}

/* Vectorized 4-channel-per-thread 5x5 depthwise conv for C_ch % 4 == 0 (8B half loads + 16B weight loads). */
static __global__ void dw5x5_nhwc_vec4_kernel(
    const half *__restrict__ x,
    const float *__restrict__ dw_w,   /* [25, C] HWc */
    const float *__restrict__ dw_b,   /* [C] */
    half *__restrict__ out,
    int R, int C_grid, int C_ch) {
    int C4 = C_ch >> 2;
    size_t total = (size_t)R * C_grid * C4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch4  = (int)(idx % C4);
    int cell = (int)(idx / C4);
    int r    = cell / C_grid;
    int c    = cell - r * C_grid;

    float4 acc = dw_b ? ((const float4 *)dw_b)[ch4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint2  *x4 = (const uint2 *)x;
    const float4 *w4 = (const float4 *)dw_w;

#pragma unroll
    for (int ky = 0; ky < 5; ky++) {
        int nr = r + ky - 2;
        if (nr < 0 || nr >= R) continue;
        size_t row_off = (size_t)nr * C_grid;
#pragma unroll
        for (int kx = 0; kx < 5; kx++) {
            int nc = c + kx - 2;
            if (nc < 0 || nc >= C_grid) continue;
            uint2 hv = x4[(row_off + nc) * C4 + ch4];
            float2 f01 = __half22float2(*reinterpret_cast<const half2 *>(&hv.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2 *>(&hv.y));
            float4 wv  = w4[(ky * 5 + kx) * C4 + ch4];
            acc.x = fmaf(f01.x, wv.x, acc.x);
            acc.y = fmaf(f01.y, wv.y, acc.y);
            acc.z = fmaf(f23.x, wv.z, acc.z);
            acc.w = fmaf(f23.y, wv.w, acc.w);
        }
    }
    half2 o01 = __floats2half2_rn(acc.x, acc.y);
    half2 o23 = __floats2half2_rn(acc.z, acc.w);
    uint2 ov;
    ov.x = *reinterpret_cast<const unsigned int *>(&o01);
    ov.y = *reinterpret_cast<const unsigned int *>(&o23);
    ((uint2 *)out)[idx] = ov;
}

/* Right/bottom zero-pad packing [R, C_grid, W] -> [Rh*Ch, 4*W] FP16 for unet_down GEMM. */
static __global__ void pack_2x2_nhwc_kernel(
    const half *__restrict__ x,
    half *__restrict__ out,
    int R, int C_grid, int Rh, int Ch, int W) {
    int K4 = 4 * W;
    size_t total = (size_t)Rh * Ch * K4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = (int)(idx % K4);
    int cell = (int)(idx / K4);
    int hr = cell / Ch;
    int hc = cell % Ch;
    int sub = k / W;
    int ch = k % W;
    int sr = hr * 2 + (sub >> 1);
    int sc = hc * 2 + (sub & 1);
    out[idx] = (sr < R && sc < C_grid) ? x[((size_t)sr * C_grid + sc) * W + ch] : __float2half_rn(0.0f);
}

/* Flow2x bilinear warp with pixel-center clamp, FP16 grid quantization, floorf, zero-pad OOB, and conf gate. */
static __global__ void flow_warp_nhwc_kernel(
    const half *__restrict__ state,      /* [Rh, Ch, U] or nullptr */
    const float *__restrict__ flow_raw,  /* [Rh, Ch, 3] FP32 */
    half *__restrict__ warped_out,       /* [Rh, Ch, U] FP16 */
    int Rh, int Ch, int U) {
    size_t total = (size_t)Rh * Ch * U;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    if (state == nullptr) {
        warped_out[idx] = __float2half_rn(0.0f);
        return;
    }

    int u = (int)(idx % U);
    int cell = (int)(idx / U);
    int r = cell / Ch;
    int c = cell % Ch;

    const float *fr = flow_raw + (size_t)cell * 3;
    float r0 = fr[0], r1 = fr[1], r2 = fr[2];
    float denom_x = (float)(Ch > 1 ? Ch : 1);
    float denom_y = (float)(Rh > 1 ? Rh : 1);
    float dx = tanhf(r0) * (6.0f / denom_x);
    float dy = tanhf(r1) * (6.0f / denom_y);
    float conf = ak_sigmoid(r2);

    float xs = ((float)c + 0.5f) * (2.0f / (float)Ch) - 1.0f;
    float ys = ((float)r + 0.5f) * (2.0f / (float)Rh) - 1.0f;
    float lim_x = 1.0f - 1.0f / denom_x;
    float lim_y = 1.0f - 1.0f / denom_y;
    float gx = fminf(fmaxf(xs + dx, -lim_x), lim_x);
    float gy = fminf(fmaxf(ys + dy, -lim_y), lim_y);
    gx = __half2float(__float2half_rn(gx));
    gy = __half2float(__float2half_rn(gy));

    float ix = ((gx + 1.0f) * (float)Ch - 1.0f) * 0.5f;
    float iy = ((gy + 1.0f) * (float)Rh - 1.0f) * 0.5f;
    int x0 = (int)floorf(ix);
    int y0 = (int)floorf(iy);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    float wx1 = ix - (float)x0;
    float wy1 = iy - (float)y0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float v00 = (y0 >= 0 && y0 < Rh && x0 >= 0 && x0 < Ch) ? __half2float(state[((size_t)y0 * Ch + x0) * U + u]) : 0.0f;
    float v01 = (y0 >= 0 && y0 < Rh && x1 >= 0 && x1 < Ch) ? __half2float(state[((size_t)y0 * Ch + x1) * U + u]) : 0.0f;
    float v10 = (y1 >= 0 && y1 < Rh && x0 >= 0 && x0 < Ch) ? __half2float(state[((size_t)y1 * Ch + x0) * U + u]) : 0.0f;
    float v11 = (y1 >= 0 && y1 < Rh && x1 >= 0 && x1 < Ch) ? __half2float(state[((size_t)y1 * Ch + x1) * U + u]) : 0.0f;

    float val = (wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11)) * conf;
    warped_out[idx] = __float2half_rn(val);
}

/* DWConvGRU gates 3x3 depthwise with virtual-concat [u_in, warped] -> buf_2U [Rh, Ch, 2*U] FP16. */
static __global__ void dw3x3_gru_gates_nhwc_kernel(
    const half *__restrict__ u_in,    /* [Rh, Ch, U] */
    const half *__restrict__ warped,  /* [Rh, Ch, U] */
    const float *__restrict__ dw_w,   /* [9, 2*U] HWc */
    const float *__restrict__ dw_b,   /* [2*U] */
    half *__restrict__ buf_2U,        /* [Rh, Ch, 2*U] */
    int Rh, int Ch, int U) {
    int C2 = 2 * U;
    size_t total = (size_t)Rh * Ch * C2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch = (int)(idx % C2);
    int cell = (int)(idx / C2);
    int r = cell / Ch;
    int c = cell % Ch;
    const half *src = (ch < U) ? u_in : warped;
    int cu = (ch < U) ? ch : (ch - U);

    float acc = dw_b ? dw_b[ch] : 0.0f;
#pragma unroll
    for (int ky = 0; ky < 3; ky++) {
        int nr = r + ky - 1;
        if (nr < 0 || nr >= Rh) continue;
        size_t row_off = (size_t)nr * Ch;
#pragma unroll
        for (int kx = 0; kx < 3; kx++) {
            int nc = c + kx - 1;
            if (nc < 0 || nc >= Ch) continue;
            float xv = __half2float(src[(row_off + nc) * U + cu]);
            acc = fmaf(xv, dw_w[(ky * 3 + kx) * C2 + ch], acc);
        }
    }
    buf_2U[idx] = __float2half_rn(acc);
}

/* DWConvGRU candidate 3x3 depthwise with virtual-concat [u_in, half(sigmoid(gates_pre[nr,nc,U+cu]) * warped[nr,nc,cu])]
 * evaluated at neighbor (nr, nc) with OOB zero-pad -> buf_2U [Rh, Ch, 2*U] FP16. */
static __global__ void dw3x3_gru_cand_nhwc_kernel(
    const half *__restrict__ u_in,      /* [Rh, Ch, U] */
    const half *__restrict__ warped,    /* [Rh, Ch, U] */
    const half *__restrict__ gates_pre, /* [Rh, Ch, 2*U] (first U: z_pre, second U: r_pre) */
    const float *__restrict__ dw_w,     /* [9, 2*U] HWc */
    const float *__restrict__ dw_b,     /* [2*U] */
    half *__restrict__ buf_2U,          /* [Rh, Ch, 2*U] */
    int Rh, int Ch, int U) {
    int C2 = 2 * U;
    size_t total = (size_t)Rh * Ch * C2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch = (int)(idx % C2);
    int cell = (int)(idx / C2);
    int r = cell / Ch;
    int c = cell % Ch;
    int is_h = (ch >= U);
    int cu = is_h ? (ch - U) : ch;

    float acc = dw_b ? dw_b[ch] : 0.0f;
#pragma unroll
    for (int ky = 0; ky < 3; ky++) {
        int nr = r + ky - 1;
        if (nr < 0 || nr >= Rh) continue;
        size_t row_off = (size_t)nr * Ch;
#pragma unroll
        for (int kx = 0; kx < 3; kx++) {
            int nc = c + kx - 1;
            if (nc < 0 || nc >= Ch) continue;
            size_t nb = row_off + nc;
            float xv;
            if (!is_h) {
                xv = __half2float(u_in[nb * U + cu]);
            } else {
                float r_gate = ak_sigmoid(__half2float(gates_pre[nb * C2 + U + cu]));
                float w_val = __half2float(warped[nb * U + cu]);
                xv = __half2float(__float2half_rn(r_gate * w_val));
            }
            acc = fmaf(xv, dw_w[(ky * 3 + kx) * C2 + ch], acc);
        }
    }
    buf_2U[idx] = __float2half_rn(acc);
}

/* DWConvGRU final state update: next_state = (1 - z) * warped + z * tanh(n_pre). */
static __global__ void gru_update_nhwc_kernel(
    const half *__restrict__ warped,    /* [Rh, Ch, U] */
    const half *__restrict__ gates_pre, /* [Rh, Ch, 2*U] */
    const half *__restrict__ n_pre,     /* [Rh, Ch, U] */
    half *__restrict__ next_state,      /* [Rh, Ch, U] */
    int Rh, int Ch, int U) {
    size_t total = (size_t)Rh * Ch * U;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int cu = (int)(idx % U);
    size_t cell = idx / U;
    float z = ak_sigmoid(__half2float(gates_pre[cell * (2 * U) + cu]));
    float n = tanhf(__half2float(n_pre[idx]));
    float h = __half2float(warped[idx]);
    next_state[idx] = __float2half_rn((1.0f - z) * h + z * n);
}

/* Bilinear upsample (align_corners=False) of u_up[Rh, Ch, W] -> FP16 round -> add in-place to x[R, C_grid, W]. */
static __global__ void upsample_add_nhwc_kernel(
    const half *__restrict__ u_up,
    half *__restrict__ x,
    int R, int C_grid, int Rh, int Ch, int W) {
    size_t total = (size_t)R * C_grid * W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch = (int)(idx % W);
    int cell = (int)(idx / W);
    int r = cell / C_grid;
    int c = cell % C_grid;

    float sy = ((float)r + 0.5f) * ((float)Rh / (float)R) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), (float)(Rh - 1));
    int y0 = (int)floorf(sy);
    int y1 = (y0 + 1 < Rh) ? (y0 + 1) : (Rh - 1);
    float wy1 = sy - (float)y0;
    float wy0 = 1.0f - wy1;

    float sx = ((float)c + 0.5f) * ((float)Ch / (float)C_grid) - 0.5f;
    sx = fminf(fmaxf(sx, 0.0f), (float)(Ch - 1));
    int x0 = (int)floorf(sx);
    int x1 = (x0 + 1 < Ch) ? (x0 + 1) : (Ch - 1);
    float wx1 = sx - (float)x0;
    float wx0 = 1.0f - wx1;

    float v00 = __half2float(u_up[((size_t)y0 * Ch + x0) * W + ch]);
    float v01 = __half2float(u_up[((size_t)y0 * Ch + x1) * W + ch]);
    float v10 = __half2float(u_up[((size_t)y1 * Ch + x0) * W + ch]);
    float v11 = __half2float(u_up[((size_t)y1 * Ch + x1) * W + ch]);

    float up_v = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    float up_h = __half2float(__float2half_rn(up_v));
    x[idx] = __float2half_rn(__half2float(x[idx]) + up_h);
}

/* Tiny 1-block FiLM lambda MLP reading d_params->u_lam -> film0 + SiLU -> film2 -> film_buf[film_out_dim] FP32.
 * Launch: grid = 1, block = 128 (or 256). Supports film_hidden <= 256. */
static __global__ void film_lambda_kernel(
    const AnitermDevParams *__restrict__ d_params,
    const float *__restrict__ film0_w,  /* [film_hidden] */
    const float *__restrict__ film0_b,  /* [film_hidden] */
    const float *__restrict__ film2_w,  /* [film_out_dim, film_hidden] */
    const float *__restrict__ film2_b,  /* [film_out_dim] */
    float *__restrict__ film_buf,       /* [film_out_dim] */
    int film_hidden, int film_out_dim) {
    __shared__ float s_h[256];
    float u = d_params ? d_params->u_lam : 0.0f;

    for (int h = threadIdx.x; h < film_hidden; h += blockDim.x) {
        s_h[h] = ak_silu(film0_w[h] * u + film0_b[h]);
    }
    __syncthreads();

    for (int o = threadIdx.x; o < film_out_dim; o += blockDim.x) {
        float acc = film2_b[o];
        const float *w_row = film2_w + (size_t)o * film_hidden;
        for (int h = 0; h < film_hidden; h++) {
            acc = fmaf(w_row[h], s_h[h], acc);
        }
        film_buf[o] = acc;
    }
}

/* ============================================================================
 * 5. Picker, Colour Apply & Shown Render Kernels
 * ============================================================================ */

static __device__ __forceinline__ float ak_eval_rerank_cand(
    const float *cell_h, const float *cell_out,
    const float *w_rel, const float *w_inv, const float *w_prev,
    const half *__restrict__ cand_h, int rerank_dim,
    int g, float rel, int is_prev,
    float prior_scale, float e0, float e1, float keep_val) {
    float r_pos = fmaxf(rel, 0.0f);
    float rc = fminf(r_pos, 10.0f);
    float inv_r = __frcp_rn(1.0f + r_pos);
    float dot0 = 0.0f, dot1 = 0.0f;
    size_t brow = (size_t)g * rerank_dim;
    if ((rerank_dim & 1) == 0 && (((uintptr_t)cand_h & 3) == 0)) {
        const half2 *c2 = (const half2 *)(cand_h + brow);
        int pairs = rerank_dim >> 1;
        for (int p = 0; p < pairs; p++) {
            float2 cv = __half22float2(c2[p]);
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
            float cv = __half2float(cand_h[brow + d]);
            float x = cell_h[d] + cv + w_rel[d] * rc + w_inv[d] * inv_r + (is_prev ? w_prev[d] : 0.0f);
            float z = x * __frcp_rn(1.0f + __expf(-x));
            dot0 = fmaf(cell_out[d], z, dot0);
        }
    }
    return fmaf(-prior_scale, rel, fmaf(e0, rel, e1 * inv_r + (dot0 + dot1))) + (is_prev ? keep_val : 0.0f);
}

/* Shared chosen-glyph 2x2 Oklab solver inside warp-per-cell pickers (using precomputed w_fg / w_bg). */
static __device__ __forceinline__ void ak_solve_chosen_oklab_warp(
    const uint8_t *__restrict__ cur, const float *lin_lut,
    const float *__restrict__ alpha_masks, const float *__restrict__ w_fg, const float *__restrict__ w_bg,
    int chosen, int cell, int n, int row, int col, int H, int W, int lane,
    float *__restrict__ fg_lab_out, float *__restrict__ bg_lab_out,
    uint8_t colours_out[2][3], int need_srgb) {
    float pL[3], pA[3], pB[3], pm[3];
    float sumL = 0.0f, sumA = 0.0f, sumB = 0.0f;
    for (int it = 0; it < 3; it++) {
        int p = lane + 32 * it;
        if (p < AK_PIXELS) {
            int at = ak_pixel_offset(n, row, col, p, H, W);
            ak_linear_to_oklab3_fast(lin_lut[cur[at]], lin_lut[cur[at + 1]], lin_lut[cur[at + 2]],
                                     &pL[it], &pA[it], &pB[it]);
            pm[it] = alpha_masks[(size_t)chosen * AK_PIXELS + p];
            sumL += pL[it];
            sumA += pA[it];
            sumB += pB[it];
        }
    }
    float muL = ak_warp_sum_f(sumL) * (1.0f / (float)AK_PIXELS);
    float muA = ak_warp_sum_f(sumA) * (1.0f / (float)AK_PIXELS);
    float muB = ak_warp_sum_f(sumB) * (1.0f / (float)AK_PIXELS);

    float cL = 0.0f, cA = 0.0f, cB = 0.0f;
    for (int it = 0; it < 3; it++) {
        int p = lane + 32 * it;
        if (p < AK_PIXELS) {
            cL = fmaf(pm[it], pL[it] - muL, cL);
            cA = fmaf(pm[it], pA[it] - muA, cA);
            cB = fmaf(pm[it], pB[it] - muB, cB);
        }
    }
    float s1L = ak_warp_sum_f(cL);
    float s1A = ak_warp_sum_f(cA);
    float s1B = ak_warp_sum_f(cB);
    if (lane < 2) {
        int is_bg = lane;
        float w = is_bg ? w_bg[chosen] : w_fg[chosen];
        float l0 = muL + w * s1L;
        float l1 = muA + w * s1A;
        float l2 = muB + w * s1B;
        float *lab_dst = is_bg ? bg_lab_out : fg_lab_out;
        if (lab_dst != nullptr) {
            lab_dst[(size_t)cell * 3 + 0] = l0;
            lab_dst[(size_t)cell * 3 + 1] = l1;
            lab_dst[(size_t)cell * 3 + 2] = l2;
        }
        if (need_srgb) ak_oklab_to_srgb_u8(l0, l1, l2, colours_out[is_bg]);
    }
    __syncwarp();
}

/* v3.2 Warp-per-cell candidate-aware nonlinear reranker over Top-32 shortlist + prev_glyph.
 * Launch: grid = (cells + 7) / 8, block = 256. */
static __global__ void pick_oklab_rerank_kernel(
    const uint8_t *__restrict__ cur,
    const half *__restrict__ cell_h,       /* [cells, rerank_dim] */
    const half *__restrict__ cell_out,     /* [cells, rerank_dim] */
    const half *__restrict__ err_mod,      /* [cells, 2] */
    const half *__restrict__ cand_h,       /* [glyphs, rerank_dim] */
    const float *__restrict__ w_rel,       /* [rerank_dim] */
    const float *__restrict__ w_inv,       /* [rerank_dim] */
    const float *__restrict__ w_prev,      /* [rerank_dim] */
    int rerank_dim,
    const uint16_t *__restrict__ topk_idx, /* [cells, 32] */
    const half *__restrict__ topk_rel,     /* [cells, 32] */
    const float *__restrict__ prev_rel,    /* [cells] or nullptr */
    const float *__restrict__ keep,        /* [cells] (already includes keep_bias) */
    const float *__restrict__ hold,        /* [cells] */
    const int64_t *__restrict__ prev_glyph,/* [cells] */
    const uint8_t *__restrict__ prev_fg,   /* [cells, 3] */
    const uint8_t *__restrict__ prev_bg,   /* [cells, 3] */
    const float *__restrict__ alpha_masks, /* [glyphs, 72] */
    const float *__restrict__ w_fg,        /* [glyphs] */
    const float *__restrict__ w_bg,        /* [glyphs] */
    int glyphs, float prior_scale,
    int64_t *__restrict__ glyph_out,       /* [cells] */
    uint8_t *__restrict__ fg_out,          /* optional, may be nullptr */
    uint8_t *__restrict__ bg_out,          /* optional, may be nullptr */
    uint8_t *__restrict__ shown,           /* optional, may be nullptr */
    float *__restrict__ fg_lab_out,        /* [cells, 3] */
    float *__restrict__ bg_lab_out,        /* [cells, 3] */
    int cells, int H, int W) {
    __shared__ float lin_lut[256];
    __shared__ float s_w_rel[AK_MAX_BASIS_DIM];
    __shared__ float s_w_inv[AK_MAX_BASIS_DIM];
    __shared__ float s_w_prev[AK_MAX_BASIS_DIM];
    __shared__ float s_cell_h[AK_PICK_WARPS][AK_MAX_BASIS_DIM];
    __shared__ float s_cell_out[AK_PICK_WARPS][AK_MAX_BASIS_DIM];
    __shared__ uint8_t colours[AK_PICK_WARPS][2][3];

    if (threadIdx.x < 256) lin_lut[threadIdx.x] = ak_lin_lut[threadIdx.x];
    if (threadIdx.x < rerank_dim) {
        s_w_rel[threadIdx.x] = w_rel[threadIdx.x];
        s_w_inv[threadIdx.x] = w_inv[threadIdx.x];
        s_w_prev[threadIdx.x] = w_prev[threadIdx.x];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * AK_PICK_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / AK_CELL_H, cols = W / AK_CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    int64_t kept = (prev_glyph != nullptr) ? prev_glyph[cell] : -1;
    int held = (kept >= 0 && kept < glyphs && hold != nullptr && hold[cell] > 0.0f);
    int chosen;
    int need_srgb = (fg_out != nullptr || bg_out != nullptr || shown != nullptr);

    if (held) {
        chosen = (int)kept;
        if (lane < 3 && need_srgb) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && lane < 2) {
            const uint8_t *src = (lane == 0) ? prev_fg : prev_bg;
            float L, A, B;
            ak_linear_to_oklab3_fast(lin_lut[src[(size_t)cell * 3 + 0]],
                                     lin_lut[src[(size_t)cell * 3 + 1]],
                                     lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = (lane == 0) ? fg_lab_out : bg_lab_out;
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncwarp();
    } else {
        for (int d = lane; d < rerank_dim; d += 32) {
            s_cell_h[warp][d] = __half2float(cell_h[(size_t)cell * rerank_dim + d]);
            s_cell_out[warp][d] = __half2float(cell_out[(size_t)cell * rerank_dim + d]);
        }
        __syncwarp();
        float e0 = __half2float(err_mod[(size_t)cell * 2 + 0]);
        float e1 = __half2float(err_mod[(size_t)cell * 2 + 1]);
        float keep_val = keep[cell];
        const uint16_t *idx_row = topk_idx + (size_t)cell * AK_TOPK_CANDS;
        const half *rel_row = topk_rel + (size_t)cell * AK_TOPK_CANDS;

        float top = 0.0f;
        int top_glyph = AK_MAX_GLYPHS;
        int saw_kept = 0;

        {
            int g = (int)idx_row[lane];
            float rel = __half2float(rel_row[lane]);
            int is_prev = (g == kept) ? 1 : 0;
            if (is_prev) saw_kept = 1;
            float logit = ak_eval_rerank_cand(
                s_cell_h[warp], s_cell_out[warp], s_w_rel, s_w_inv, s_w_prev,
                cand_h, rerank_dim, g, rel, is_prev, prior_scale, e0, e1, keep_val);
            if (ak_beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
        int any_kept = __any_sync(0xffffffff, saw_kept);
        if (!any_kept && kept >= 0 && kept < glyphs && lane == 0) {
            int g = (int)kept;
            float rel = (prev_rel != nullptr) ? prev_rel[cell] : 0.0f;
            float logit = ak_eval_rerank_cand(
                s_cell_h[warp], s_cell_out[warp], s_w_rel, s_w_inv, s_w_prev,
                cand_h, rerank_dim, g, rel, 1, prior_scale, e0, e1, keep_val);
            if (ak_beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            float o_top = __shfl_xor_sync(0xffffffff, top, step);
            int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
            if (ak_beats(o_top, o_glyph, top, top_glyph)) {
                top = o_top;
                top_glyph = o_glyph;
            }
        }
        chosen = __shfl_sync(0xffffffff, top_glyph, 0);

        ak_solve_chosen_oklab_warp(cur, lin_lut, alpha_masks, w_fg, w_bg, chosen, cell, n, row, col, H, W, lane,
                                   fg_lab_out, bg_lab_out, colours[warp], need_srgb);
    }

    if (glyph_out != nullptr && lane == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && lane < 3) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
    if (bg_out != nullptr && lane < 3) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    if (shown != nullptr) {
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < AK_PIXELS) {
                int at = ak_pixel_offset(n, row, col, p, H, W);
                float m = alpha_masks[(size_t)chosen * AK_PIXELS + p];
                for (int k = 0; k < 3; k++) {
                    float blended = m * (float)colours[warp][0][k] + (1.0f - m) * (float)colours[warp][1][k];
                    shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
                }
            }
        }
    }
}

/* vq1024 Warp-per-cell sparse Top-32 spatial-basis picker + prev_glyph.
 * Launch: grid = (cells + 7) / 8, block = 256. */
static __global__ void pick_oklab_topk_kernel(
    const uint8_t *__restrict__ cur,
    const half *__restrict__ spatial_emb,  /* [cells, basis_dim] */
    const half *__restrict__ err_mod,      /* [cells, 2] */
    const half *__restrict__ mask_basis_t, /* [glyphs, basis_dim] */
    int basis_dim,
    const uint16_t *__restrict__ topk_idx, /* [cells, 32] */
    const half *__restrict__ topk_rel,     /* [cells, 32] */
    const float *__restrict__ prev_rel,    /* [cells] or nullptr */
    const float *__restrict__ keep,        /* [cells] (already includes keep_bias) */
    const float *__restrict__ hold,        /* [cells] */
    const int64_t *__restrict__ prev_glyph,/* [cells] */
    const uint8_t *__restrict__ prev_fg,   /* [cells, 3] */
    const uint8_t *__restrict__ prev_bg,   /* [cells, 3] */
    const float *__restrict__ alpha_masks, /* [glyphs, 72] */
    const float *__restrict__ w_fg,        /* [glyphs] */
    const float *__restrict__ w_bg,        /* [glyphs] */
    int glyphs, float prior_scale,
    int64_t *__restrict__ glyph_out,
    uint8_t *__restrict__ fg_out,
    uint8_t *__restrict__ bg_out,
    uint8_t *__restrict__ shown,
    float *__restrict__ fg_lab_out,
    float *__restrict__ bg_lab_out,
    int cells, int H, int W) {
    __shared__ float lin_lut[256];
    __shared__ float s_emb[AK_PICK_WARPS][AK_MAX_BASIS_DIM];
    __shared__ uint8_t colours[AK_PICK_WARPS][2][3];

    if (threadIdx.x < 256) lin_lut[threadIdx.x] = ak_lin_lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * AK_PICK_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / AK_CELL_H, cols = W / AK_CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    int64_t kept = (prev_glyph != nullptr) ? prev_glyph[cell] : -1;
    int held = (kept >= 0 && kept < glyphs && hold != nullptr && hold[cell] > 0.0f);
    int chosen;
    int need_srgb = (fg_out != nullptr || bg_out != nullptr || shown != nullptr);

    if (held) {
        chosen = (int)kept;
        if (lane < 3 && need_srgb) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
        if ((fg_lab_out != nullptr || bg_lab_out != nullptr) && lane < 2) {
            const uint8_t *src = (lane == 0) ? prev_fg : prev_bg;
            float L, A, B;
            ak_linear_to_oklab3_fast(lin_lut[src[(size_t)cell * 3 + 0]],
                                     lin_lut[src[(size_t)cell * 3 + 1]],
                                     lin_lut[src[(size_t)cell * 3 + 2]], &L, &A, &B);
            float *dst = (lane == 0) ? fg_lab_out : bg_lab_out;
            if (dst != nullptr) {
                dst[(size_t)cell * 3 + 0] = L;
                dst[(size_t)cell * 3 + 1] = A;
                dst[(size_t)cell * 3 + 2] = B;
            }
        }
        __syncwarp();
    } else {
        for (int d = lane; d < basis_dim; d += 32) {
            s_emb[warp][d] = __half2float(spatial_emb[(size_t)cell * basis_dim + d]);
        }
        __syncwarp();
        float e0 = __half2float(err_mod[(size_t)cell * 2 + 0]);
        float e1 = __half2float(err_mod[(size_t)cell * 2 + 1]);
        float keep_val = keep[cell];
        const uint16_t *idx_row = topk_idx + (size_t)cell * AK_TOPK_CANDS;
        const half *rel_row = topk_rel + (size_t)cell * AK_TOPK_CANDS;

        float top = 0.0f;
        int top_glyph = AK_MAX_GLYPHS;
        int saw_kept = 0;

        {
            int g = (int)idx_row[lane];
            float rel = __half2float(rel_row[lane]);
            float dot0 = 0.0f, dot1 = 0.0f;
            size_t brow = (size_t)g * basis_dim;
            if ((basis_dim & 1) == 0 && (((uintptr_t)mask_basis_t & 3) == 0)) {
                const half2 *b2 = (const half2 *)(mask_basis_t + brow);
                int pairs = basis_dim >> 1;
                for (int p = 0; p < pairs; p++) {
                    float2 fv = __half22float2(b2[p]);
                    dot0 = fmaf(s_emb[warp][2 * p], fv.x, dot0);
                    dot1 = fmaf(s_emb[warp][2 * p + 1], fv.y, dot1);
                }
            } else {
                int d = 0;
                for (; d + 1 < basis_dim; d += 2) {
                    dot0 = fmaf(s_emb[warp][d], __half2float(mask_basis_t[brow + d]), dot0);
                    dot1 = fmaf(s_emb[warp][d + 1], __half2float(mask_basis_t[brow + d + 1]), dot1);
                }
                if (d < basis_dim) dot0 = fmaf(s_emb[warp][d], __half2float(mask_basis_t[brow + d]), dot0);
            }
            float logit = fmaf(-prior_scale, rel,
                               fmaf(e0, rel, e1 * __frcp_rn(1.0f + fmaxf(rel, 0.0f)) + (dot0 + dot1)));
            if (g == kept) {
                logit += keep_val;
                saw_kept = 1;
            }
            if (ak_beats(logit, g, top, top_glyph)) {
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
                dot0 = fmaf(s_emb[warp][d], __half2float(mask_basis_t[brow + d]), dot0);
                dot1 = fmaf(s_emb[warp][d + 1], __half2float(mask_basis_t[brow + d + 1]), dot1);
            }
            if (d < basis_dim) dot0 = fmaf(s_emb[warp][d], __half2float(mask_basis_t[brow + d]), dot0);
            float logit = fmaf(-prior_scale, rel,
                               fmaf(e0, rel, e1 * __frcp_rn(1.0f + fmaxf(rel, 0.0f)) + (dot0 + dot1))) + keep_val;
            if (ak_beats(logit, g, top, top_glyph)) {
                top = logit;
                top_glyph = g;
            }
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            float o_top = __shfl_xor_sync(0xffffffff, top, step);
            int o_glyph = __shfl_xor_sync(0xffffffff, top_glyph, step);
            if (ak_beats(o_top, o_glyph, top, top_glyph)) {
                top = o_top;
                top_glyph = o_glyph;
            }
        }
        chosen = __shfl_sync(0xffffffff, top_glyph, 0);

        ak_solve_chosen_oklab_warp(cur, lin_lut, alpha_masks, w_fg, w_bg, chosen, cell, n, row, col, H, W, lane,
                                   fg_lab_out, bg_lab_out, colours[warp], need_srgb);
    }

    if (glyph_out != nullptr && lane == 0) glyph_out[cell] = chosen;
    if (fg_out != nullptr && lane < 3) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
    if (bg_out != nullptr && lane < 3) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    if (shown != nullptr) {
        for (int it = 0; it < 3; it++) {
            int p = lane + 32 * it;
            if (p < AK_PIXELS) {
                int at = ak_pixel_offset(n, row, col, p, H, W);
                float m = alpha_masks[(size_t)chosen * AK_PIXELS + p];
                for (int k = 0; k < 3; k++) {
                    float blended = m * (float)colours[warp][0][k] + (1.0f - m) * (float)colours[warp][1][k];
                    shown[at + k] = (uint8_t)fminf(fmaxf(rintf(blended), 0.0f), 255.0f);
                }
            }
        }
    }
}

/* Applies pre-scaled Oklab deltas d_lab (shift_mode = 0), honours hold > 0.0f, updates age_out = held ? age_in + 1 : 0,
 * writes uint8 fg_out/bg_out, and renders alpha-blended shown frame.
 * Safe when age_out == age_in, fg_out == prev_fg, bg_out == prev_bg.
 * Launch: grid = (cells + 7) / 8, block = 256. */
static __global__ void oklab_apply_render_kernel(
    const int64_t *__restrict__ glyph,
    const float *__restrict__ fg_lab,
    const float *__restrict__ bg_lab,
    const float *__restrict__ d_lab,       /* [cells, 6] FP32 (already tanh * colour_scale) */
    const float *__restrict__ hold,        /* [cells] FP32 */
    const int64_t *__restrict__ prev_glyph,/* [cells] */
    const uint8_t *__restrict__ prev_fg,   /* [cells, 3] */
    const uint8_t *__restrict__ prev_bg,   /* [cells, 3] */
    const float *__restrict__ age_in,      /* [cells] FP32 (may alias age_out) */
    const float *__restrict__ alpha_masks, /* [glyphs, 72] */
    uint8_t *__restrict__ fg_out,
    uint8_t *__restrict__ bg_out,
    uint8_t *__restrict__ shown,
    float *__restrict__ age_out,           /* [cells] FP32 (may alias age_in or be nullptr) */
    int glyphs, int cells, int H, int W) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * AK_PICK_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / AK_CELL_H, cols = W / AK_CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    __shared__ uint8_t colours[AK_PICK_WARPS][2][3];

    int chosen = (int)glyph[cell];
    if (chosen < 0) chosen = 0;
    else if (chosen >= glyphs) chosen = glyphs - 1;

    int64_t pg = (prev_glyph != nullptr) ? prev_glyph[cell] : -1;
    int held = (pg >= 0 && pg < glyphs && hold != nullptr && hold[cell] > 0.0f);

    if (held) {
        if (lane < 3) {
            colours[warp][0][lane] = prev_fg[(size_t)cell * 3 + lane];
            colours[warp][1][lane] = prev_bg[(size_t)cell * 3 + lane];
        }
    } else if (lane < 2) {
        int is_bg = lane;
        const float *src_lab = is_bg ? bg_lab : fg_lab;
        float lab[3];
        for (int k = 0; k < 3; k++) {
            float d = (d_lab != nullptr) ? d_lab[(size_t)cell * 6 + is_bg * 3 + k] : 0.0f;
            lab[k] = src_lab[(size_t)cell * 3 + k] + d;
        }
        ak_oklab_to_srgb_u8(lab[0], lab[1], lab[2], colours[warp][is_bg]);
    }
    if (age_out != nullptr && lane == 0) {
        age_out[cell] = held ? ((age_in != nullptr ? age_in[cell] : 0.0f) + 1.0f) : 0.0f;
    }
    __syncwarp();

    uint8_t f0 = colours[warp][0][0], f1 = colours[warp][0][1], f2 = colours[warp][0][2];
    uint8_t b0 = colours[warp][1][0], b1 = colours[warp][1][1], b2 = colours[warp][1][2];
    if (lane < 3) {
        if (fg_out != nullptr) fg_out[(size_t)cell * 3 + lane] = colours[warp][0][lane];
        if (bg_out != nullptr) bg_out[(size_t)cell * 3 + lane] = colours[warp][1][lane];
    }
    if (shown != nullptr) {
        const float *gm = alpha_masks + (size_t)chosen * AK_PIXELS;
        for (int p = lane; p < AK_PIXELS; p += 32) {
            int at = ak_pixel_offset(n, row, col, p, H, W);
            float m = gm[p], om = 1.0f - m;
            shown[at + 0] = (uint8_t)fminf(fmaxf(rintf(m * (float)f0 + om * (float)b0), 0.0f), 255.0f);
            shown[at + 1] = (uint8_t)fminf(fmaxf(rintf(m * (float)f1 + om * (float)b1), 0.0f), 255.0f);
            shown[at + 2] = (uint8_t)fminf(fmaxf(rintf(m * (float)f2 + om * (float)b2), 0.0f), 255.0f);
        }
    }
}

/* Redraws shown uint8 frame on GPU from (glyph, fg, bg) + alpha_masks for closed-loop sync_shown.
 * Launch: grid = (cells + 7) / 8, block = 256. */
static __global__ void render_shown_kernel(
    const int64_t *__restrict__ glyph,
    const uint8_t *__restrict__ fg,
    const uint8_t *__restrict__ bg,
    const float *__restrict__ alpha_masks,
    uint8_t *__restrict__ shown,
    int glyphs, int cells, int H, int W) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int cell = blockIdx.x * AK_PICK_WARPS + warp;
    if (cell >= cells) return;

    int rows = H / AK_CELL_H, cols = W / AK_CELL_W;
    int n = cell / (rows * cols), row = (cell / cols) % rows, col = cell % cols;
    int g = (int)glyph[cell];
    if (g < 0) g = 0;
    else if (g >= glyphs) g = glyphs - 1;

    const uint8_t *fg_c = fg + (size_t)cell * 3;
    const uint8_t *bg_c = bg + (size_t)cell * 3;
    uint8_t f0 = fg_c[0], f1 = fg_c[1], f2 = fg_c[2];
    uint8_t b0 = bg_c[0], b1 = bg_c[1], b2 = bg_c[2];

    const float *gm = alpha_masks + (size_t)g * AK_PIXELS;
    for (int p = lane; p < AK_PIXELS; p += 32) {
        int at = ak_pixel_offset(n, row, col, p, H, W);
        float m = gm[p], om = 1.0f - m;
        shown[at + 0] = (uint8_t)fminf(fmaxf(rintf(m * (float)f0 + om * (float)b0), 0.0f), 255.0f);
        shown[at + 1] = (uint8_t)fminf(fmaxf(rintf(m * (float)f1 + om * (float)b1), 0.0f), 255.0f);
        shown[at + 2] = (uint8_t)fminf(fmaxf(rintf(m * (float)f2 + om * (float)b2), 0.0f), 255.0f);
    }
}

/* Helper kernel to initialize prev_glyph = -1 and age = 0 on reset/resize. */
static __global__ void init_temporal_state_kernel(
    int64_t *__restrict__ prev_glyph,
    float *__restrict__ age,
    int cells) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        if (prev_glyph != nullptr) prev_glyph[i] = -1;
        if (age != nullptr) age[i] = 0.0f;
    }
}

#endif /* ANITERM_INFER_CUDA_KERNELS_CUH */
