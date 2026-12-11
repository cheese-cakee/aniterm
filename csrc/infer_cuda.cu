/* Native zero-PyTorch, zero-cuBLAS, zero-cuDNN CUDA Graph host runtime for GlyphNetV3 (v0.5.0).
 * Implements all aniterm_cuda_* functions declared in csrc/aniterm_infer.h using
 * csrc/safetensors_v3.h and csrc/infer_cuda_kernels.cuh.
 */

#include "aniterm_infer.h"
#include "safetensors_v3.h"
#include "infer_cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Small host helpers & slab allocator
 * ============================================================================ */

static inline int ceil16_i(int x) {
    return (x + 15) & ~15;
}

static inline size_t align_up_sz(size_t off, size_t align) {
    return (off + align - 1u) & ~(align - 1u);
}

static inline int safe_add_sz(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return 0;
    *out = a + b;
    return 1;
}

typedef struct {
    size_t off;
    size_t align;
    int    overflow;
} SlabLayout;

static inline size_t slab_reserve(SlabLayout *sl, size_t nbytes) {
    if (sl->overflow) return 0;
    size_t aligned = align_up_sz(sl->off, sl->align);
    if (aligned < sl->off) {
        sl->overflow = 1;
        return 0;
    }
    size_t sz = nbytes ? nbytes : sl->align;
    size_t next = 0;
    if (!safe_add_sz(aligned, sz, &next)) {
        sl->overflow = 1;
        return 0;
    }
    sl->off = next;
    return aligned;
}

/* Pack FP32 [N, K] row-major -> FP16 [ceil16(N), ceil16(K)] row-major (zero-padded). */
static void pack_f32_to_f16_pad16(const float *src, int N, int K, uint16_t *dst) {
    int N_pad = ceil16_i(N);
    int K_pad = ceil16_i(K);
    memset(dst, 0, (size_t)N_pad * (size_t)K_pad * sizeof(uint16_t));
    for (int n = 0; n < N; n++) {
        const float *srow = src + (size_t)n * (size_t)K;
        uint16_t *drow = dst + (size_t)n * (size_t)K_pad;
        for (int k = 0; k < K; k++) {
            drow[k] = aniterm_st_f32_to_f16(srow[k]);
        }
    }
}

/* Pack FP32 [N, K] -> FP16 [ceil16(N), K_pad_fixed] row-major (zero-padded). */
static void pack_f32_to_f16_fixed_k(const float *src, int N, int K, int K_pad, uint16_t *dst) {
    int N_pad = ceil16_i(N);
    memset(dst, 0, (size_t)N_pad * (size_t)K_pad * sizeof(uint16_t));
    for (int n = 0; n < N; n++) {
        const float *srow = src + (size_t)n * (size_t)K;
        uint16_t *drow = dst + (size_t)n * (size_t)K_pad;
        for (int k = 0; k < K; k++) {
            drow[k] = aniterm_st_f32_to_f16(srow[k]);
        }
    }
}

/* Pack FP32 [N, K] -> FP16 [N, K] exact stride (no padding). */
static void pack_f32_to_f16_dense(const float *src, size_t count, uint16_t *dst) {
    for (size_t i = 0; i < count; i++) {
        dst[i] = aniterm_st_f32_to_f16(src[i]);
    }
}

/* Match "T4" ONLY when preceded by start/space/'-' and followed by '\0'/space/'-'/'G'/'g' (never "T400"). */
static int word_bounded_T4(const char *name) {
    if (!name) return 0;
    const char *p = name;
    while ((p = strstr(p, "T4")) != NULL) {
        int ok_prev = (p == name) || (p[-1] == ' ') || (p[-1] == '-');
        char next = p[2];
        int ok_next = (next == '\0') || (next == ' ') || (next == '-') || (next == 'G') || (next == 'g');
        if (ok_prev && ok_next) return 1;
        p += 2;
    }
    return 0;
}

static int detect_has_tc(int major, int minor, const char *name) {
    if (major >= 8) return 1;
    if (major == 7 && minor == 0) return 1;
    if (major == 7 && minor == 5) {
        if ((name && strstr(name, "RTX") != NULL) || word_bounded_T4(name)) return 1;
    }
    return 0;
}

/* ============================================================================
 * 2. Device Weight & Workspace Data Structures
 * ============================================================================ */

typedef struct {
    float *dw_w;    /* [25, C] FP32 */
    float *dw_b;    /* [C] FP32 */
    half  *pw1_w;   /* [ceil16(2*C), ceil16(C)] FP16 */
    float *pw1_b;   /* [2*C] FP32 */
    half  *pw2_w;   /* [ceil16(C), ceil16(2*C)] FP16 */
    float *pw2_b;   /* [C] FP32 */
    float *gamma;   /* [C] FP32 */
    int    c;
} DevBlock;

typedef struct {
    uint8_t *img;   /* [H, W_px, 3] */
    int64_t *glyph; /* [cells] */
    uint8_t *fg;    /* [cells, 3] */
    uint8_t *bg;    /* [cells, 3] */
    half    *state; /* [Rh, Ch, U] */
    float   *age;   /* [cells] */
} DevTemporalBuf;

typedef struct {
    void   *d_slab;
    size_t  d_slab_bytes;
    void   *h_slab;
    size_t  h_slab_bytes;
    size_t  frame_bytes;

    /* Ping-pong temporal buffers + shared shown */
    DevTemporalBuf buf[2];
    uint8_t       *shared_shown;

    /* Dedicated non-aliasing device scratch buffers */
    uint16_t *topk_idx;   /* [cells, 32] */
    half     *topk_rel;   /* [cells, 32] */
    float    *stats;      /* [cells, 3] */
    float    *prev_rel;   /* [cells] */
    half     *enc0_out;   /* [4*R, 2*C, enc0_co] */
    half     *enc2_out;   /* [cells, W] */
    half     *feat_x;     /* [cells, W] */
    half     *blk_dw;     /* [max(cells*W, Nh*U)] */
    half     *blk_pw1;    /* [max(cells*2*W, Nh*2*U)] */
    half     *u_pack;     /* [Nh, 4*W] */
    half     *u_in;       /* [Nh, U] */
    half     *flow_mid;   /* [Nh, FH] */
    float    *flow_raw;   /* [Nh, 3] */
    half     *u_warped;   /* [Nh, U] */
    half     *gru_buf2u;  /* [Nh, 2*U] */
    half     *gru_gates;  /* [Nh, 2*U] */
    half     *gru_cand;   /* [Nh, U] */
    half     *u_feat;     /* [Nh, U] */
    half     *u_up_lo;    /* [Nh, W] */
    float    *film_buf;   /* [film_out_dim] or nullptr */
    half     *head_a;     /* [cells, rr] or [cells, bd] */
    half     *head_b;     /* [cells, rr] or nullptr */
    half     *err_mod;    /* [cells, 2] */
    float    *keep_buf;   /* [cells] */
    float    *hold_buf;   /* [cells] */
    float    *fg_lab;     /* [cells, 3] */
    float    *bg_lab;     /* [cells, 3] */
    half     *colour_h;   /* [cells, colour_hidden] */
    float    *d_lab;      /* [cells, 6] */

    /* Pinned cacheable host buffers (inside h_slab) */
    uint8_t *h_in[2];
    int64_t *h_out_glyph;
    uint8_t *h_out_fg;
    uint8_t *h_out_bg;
    int64_t *h_sync_glyph;
    uint8_t *h_sync_fg;
    uint8_t *h_sync_bg;
} CudaWorkspace;

struct aniterm_cuda_ctx {
    int device_id;
    int has_tc;

    /* Model architecture metadata */
    int   width;
    int   unet_width;
    int   enc0_co;
    int   flow_hidden;
    int   colour_hidden;
    int   pre_depth;
    int   unet_depth;
    int   post_depth;
    int   n_glyphs;
    int   use_rerank;
    int   rerank_dim;
    int   basis_dim;
    int   use_film;
    int   film_hidden;
    int   film_out_dim;
    float prior_scale;

    /* Model-lifetime device weights slab */
    void  *d_weights_slab;
    size_t weights_vram_bytes;

    half  *d_masks_fp16;  /* [ceil16(G), 80] */
    float *d_masks_fp32;  /* [G, 72] */
    float *d_inv_det;     /* [G] */
    float *d_w_fg;        /* [G] */
    float *d_w_bg;        /* [G] */

    half  *d_enc0_w;      /* [ceil16(enc0_co), 96] */
    float *d_enc0_b;      /* [enc0_co] */
    half  *d_enc2_w;      /* [ceil16(W), ceil16(8*enc0_co)] */
    float *d_enc2_b;      /* [W] */
    half  *d_cell_proj_w; /* [ceil16(W), ceil16(W+6)] */
    float *d_cell_proj_b; /* [W] */
    half  *d_unet_down_w; /* [ceil16(U), ceil16(4*W)] */
    float *d_unet_down_b; /* [U] */
    half  *d_unet_up_w;   /* [ceil16(W), ceil16(U)] */
    float *d_unet_up_b;   /* [W] */

    half  *d_flow0_w;     /* [ceil16(FH), ceil16(9*U)] FP16 */
    float *d_flow0_b;     /* [FH] */
    half  *d_flow2_w;     /* [16, ceil16(9*FH)] FP16 */
    float *d_flow2_b;     /* [3] */

    float *d_gru_dw_gates_w; /* [9, 2*U] */
    float *d_gru_dw_gates_b; /* [2*U] */
    half  *d_gru_pw_gates_w; /* [ceil16(2*U), ceil16(2*U)] */
    float *d_gru_pw_gates_b; /* [2*U] */
    float *d_gru_dw_cand_w;  /* [9, 2*U] */
    float *d_gru_dw_cand_b;  /* [2*U] */
    half  *d_gru_pw_cand_w;  /* [ceil16(U), ceil16(2*U)] */
    float *d_gru_pw_cand_b;  /* [U] */

    DevBlock pre[ANITERM_V3_MAX_PRE_BLOCKS];
    DevBlock unet[ANITERM_V3_MAX_UNET_BLOCKS];
    DevBlock post[ANITERM_V3_MAX_POST_BLOCKS];

    float *d_film0_w;     /* [film_hidden] */
    float *d_film0_b;     /* [film_hidden] */
    float *d_film2_w;     /* [film_out_dim, film_hidden] */
    float *d_film2_b;     /* [film_out_dim] */

    half  *d_heads_w;     /* [ceil16(N_heads), ceil16(W)] */
    float *d_heads_b;     /* [N_heads] */
    half  *d_cand_h;      /* [G, rr] (rerank only) */
    float *d_w_rel;       /* [rr] */
    float *d_w_inv;       /* [rr] */
    float *d_w_prev;      /* [rr] */
    half  *d_mask_basis_t;/* [G, bd] (spatial only) */

    half  *d_colour0_w;   /* [ceil16(CH), ceil16(W+6)] */
    float *d_colour0_b;   /* [CH] */
    half  *d_colour2_w;   /* [16, ceil16(CH)] */
    float *d_colour2_b;   /* [6] */
    float *d_colour_scale;/* [6] */

    /* Host copy of masks for aniterm_cuda_get_masks */
    float *h_masks_f32;

    /* Stream & persistent device/host params (survive resize) */
    cudaStream_t      stream;
    AnitermDevParams *d_params;
    AnitermDevParams *h_params;
    int               params_dirty;

    /* Resolution-lifetime workspace & ping-pong CUDA Graphs */
    int             rows;
    int             cols;
    int             phase;
    int             fresh;
    CudaWorkspace   ws;
    cudaGraphExec_t graph_exec[2];
};

/* ============================================================================
 * 3. Weight Upload into Single 256B-Aligned Device Slab
 * ============================================================================ */

typedef struct {
    size_t masks_fp16, masks_fp32, inv_det, w_fg, w_bg;
    size_t enc0_w, enc0_b, enc2_w, enc2_b, cell_proj_w, cell_proj_b;
    size_t unet_down_w, unet_down_b, unet_up_w, unet_up_b;
    size_t flow0_w, flow0_b, flow2_w, flow2_b;
    size_t gru_dw_g_w, gru_dw_g_b, gru_pw_g_w, gru_pw_g_b;
    size_t gru_dw_c_w, gru_dw_c_b, gru_pw_c_w, gru_pw_c_b;
    struct { size_t dw_w, dw_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma; } pre[ANITERM_V3_MAX_PRE_BLOCKS];
    struct { size_t dw_w, dw_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma; } unet[ANITERM_V3_MAX_UNET_BLOCKS];
    struct { size_t dw_w, dw_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma; } post[ANITERM_V3_MAX_POST_BLOCKS];
    size_t film0_w, film0_b, film2_w, film2_b;
    size_t heads_w, heads_b, cand_h, w_rel, w_inv, w_prev, mask_basis_t;
    size_t colour0_w, colour0_b, colour2_w, colour2_b, colour_scale;
} WeightOffsets;

static int upload_weights(aniterm_cuda_ctx_t *ctx, const aniterm_v3_weights_t *w) {
    int G  = w->n_glyphs;
    int W  = w->width;
    int U  = w->unet_width;
    int E0 = w->enc0_co;
    int FH = w->flow_hidden;
    int CH = w->colour_hidden;
    int N_heads = w->use_rerank ? (2 * w->rerank_dim + 4) : (w->basis_dim + 4);

    SlabLayout sl = { 0, 256, 0 };
    WeightOffsets off;
    memset(&off, 0, sizeof(off));

    off.masks_fp16  = slab_reserve(&sl, (size_t)ceil16_i(G) * AK_K_PAD * sizeof(half));
    off.masks_fp32  = slab_reserve(&sl, (size_t)G * AK_PIXELS * sizeof(float));
    off.inv_det     = slab_reserve(&sl, (size_t)G * sizeof(float));
    off.w_fg        = slab_reserve(&sl, (size_t)G * sizeof(float));
    off.w_bg        = slab_reserve(&sl, (size_t)G * sizeof(float));

    off.enc0_w      = slab_reserve(&sl, (size_t)ceil16_i(E0) * AK_ENC0_KPAD * sizeof(half));
    off.enc0_b      = slab_reserve(&sl, (size_t)E0 * sizeof(float));
    off.enc2_w      = slab_reserve(&sl, (size_t)ceil16_i(W) * (size_t)ceil16_i(8 * E0) * sizeof(half));
    off.enc2_b      = slab_reserve(&sl, (size_t)W * sizeof(float));
    off.cell_proj_w = slab_reserve(&sl, (size_t)ceil16_i(W) * (size_t)ceil16_i(W + 6) * sizeof(half));
    off.cell_proj_b = slab_reserve(&sl, (size_t)W * sizeof(float));
    off.unet_down_w = slab_reserve(&sl, (size_t)ceil16_i(U) * (size_t)ceil16_i(4 * W) * sizeof(half));
    off.unet_down_b = slab_reserve(&sl, (size_t)U * sizeof(float));
    off.unet_up_w   = slab_reserve(&sl, (size_t)ceil16_i(W) * (size_t)ceil16_i(U) * sizeof(half));
    off.unet_up_b   = slab_reserve(&sl, (size_t)W * sizeof(float));

    off.flow0_w     = slab_reserve(&sl, (size_t)ceil16_i(FH) * (size_t)ceil16_i(9 * U) * sizeof(half));
    off.flow0_b     = slab_reserve(&sl, (size_t)FH * sizeof(float));
    off.flow2_w     = slab_reserve(&sl, 16u * (size_t)ceil16_i(9 * FH) * sizeof(half));
    off.flow2_b     = slab_reserve(&sl, 3u * sizeof(float));

    off.gru_dw_g_w  = slab_reserve(&sl, 9u * (size_t)(2 * U) * sizeof(float));
    off.gru_dw_g_b  = slab_reserve(&sl, (size_t)(2 * U) * sizeof(float));
    off.gru_pw_g_w  = slab_reserve(&sl, (size_t)ceil16_i(2 * U) * (size_t)ceil16_i(2 * U) * sizeof(half));
    off.gru_pw_g_b  = slab_reserve(&sl, (size_t)(2 * U) * sizeof(float));
    off.gru_dw_c_w  = slab_reserve(&sl, 9u * (size_t)(2 * U) * sizeof(float));
    off.gru_dw_c_b  = slab_reserve(&sl, (size_t)(2 * U) * sizeof(float));
    off.gru_pw_c_w  = slab_reserve(&sl, (size_t)ceil16_i(U) * (size_t)ceil16_i(2 * U) * sizeof(half));
    off.gru_pw_c_b  = slab_reserve(&sl, (size_t)U * sizeof(float));

    for (int i = 0; i < w->pre_depth; i++) {
        int c = w->pre[i].c;
        off.pre[i].dw_w  = slab_reserve(&sl, 25u * (size_t)c * sizeof(float));
        off.pre[i].dw_b  = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.pre[i].pw1_w = slab_reserve(&sl, (size_t)ceil16_i(2 * c) * (size_t)ceil16_i(c) * sizeof(half));
        off.pre[i].pw1_b = slab_reserve(&sl, (size_t)(2 * c) * sizeof(float));
        off.pre[i].pw2_w = slab_reserve(&sl, (size_t)ceil16_i(c) * (size_t)ceil16_i(2 * c) * sizeof(half));
        off.pre[i].pw2_b = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.pre[i].gamma = slab_reserve(&sl, (size_t)c * sizeof(float));
    }
    for (int i = 0; i < w->unet_depth; i++) {
        int c = w->unet[i].c;
        off.unet[i].dw_w  = slab_reserve(&sl, 25u * (size_t)c * sizeof(float));
        off.unet[i].dw_b  = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.unet[i].pw1_w = slab_reserve(&sl, (size_t)ceil16_i(2 * c) * (size_t)ceil16_i(c) * sizeof(half));
        off.unet[i].pw1_b = slab_reserve(&sl, (size_t)(2 * c) * sizeof(float));
        off.unet[i].pw2_w = slab_reserve(&sl, (size_t)ceil16_i(c) * (size_t)ceil16_i(2 * c) * sizeof(half));
        off.unet[i].pw2_b = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.unet[i].gamma = slab_reserve(&sl, (size_t)c * sizeof(float));
    }
    for (int i = 0; i < w->post_depth; i++) {
        int c = w->post[i].c;
        off.post[i].dw_w  = slab_reserve(&sl, 25u * (size_t)c * sizeof(float));
        off.post[i].dw_b  = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.post[i].pw1_w = slab_reserve(&sl, (size_t)ceil16_i(2 * c) * (size_t)ceil16_i(c) * sizeof(half));
        off.post[i].pw1_b = slab_reserve(&sl, (size_t)(2 * c) * sizeof(float));
        off.post[i].pw2_w = slab_reserve(&sl, (size_t)ceil16_i(c) * (size_t)ceil16_i(2 * c) * sizeof(half));
        off.post[i].pw2_b = slab_reserve(&sl, (size_t)c * sizeof(float));
        off.post[i].gamma = slab_reserve(&sl, (size_t)c * sizeof(float));
    }

    if (w->use_film) {
        off.film0_w = slab_reserve(&sl, (size_t)w->film_hidden * sizeof(float));
        off.film0_b = slab_reserve(&sl, (size_t)w->film_hidden * sizeof(float));
        off.film2_w = slab_reserve(&sl, (size_t)w->film_out_dim * (size_t)w->film_hidden * sizeof(float));
        off.film2_b = slab_reserve(&sl, (size_t)w->film_out_dim * sizeof(float));
    }

    off.heads_w = slab_reserve(&sl, (size_t)ceil16_i(N_heads) * (size_t)ceil16_i(W) * sizeof(half));
    off.heads_b = slab_reserve(&sl, (size_t)N_heads * sizeof(float));
    if (w->use_rerank) {
        off.cand_h = slab_reserve(&sl, (size_t)G * (size_t)w->rerank_dim * sizeof(half));
        off.w_rel  = slab_reserve(&sl, (size_t)w->rerank_dim * sizeof(float));
        off.w_inv  = slab_reserve(&sl, (size_t)w->rerank_dim * sizeof(float));
        off.w_prev = slab_reserve(&sl, (size_t)w->rerank_dim * sizeof(float));
    } else {
        off.mask_basis_t = slab_reserve(&sl, (size_t)G * (size_t)w->basis_dim * sizeof(half));
    }

    off.colour0_w    = slab_reserve(&sl, (size_t)ceil16_i(CH) * (size_t)ceil16_i(W + 6) * sizeof(half));
    off.colour0_b    = slab_reserve(&sl, (size_t)CH * sizeof(float));
    off.colour2_w    = slab_reserve(&sl, (size_t)ceil16_i(6) * (size_t)ceil16_i(CH) * sizeof(half));
    off.colour2_b    = slab_reserve(&sl, 6u * sizeof(float));
    off.colour_scale = slab_reserve(&sl, 6u * sizeof(float));

    if (sl.overflow || sl.off == 0) return ANITERM_ERR_OOM;

    size_t total_bytes = align_up_sz(sl.off, 256);
    uint8_t *stage = (uint8_t *)calloc(1, total_bytes);
    if (!stage) return ANITERM_ERR_OOM;

    /* Populate host staging slab */
    pack_f32_to_f16_fixed_k(w->masks, G, AK_PIXELS, AK_K_PAD, (uint16_t *)(stage + off.masks_fp16));
    memcpy(stage + off.masks_fp32, w->masks, (size_t)G * AK_PIXELS * sizeof(float));
    memcpy(stage + off.inv_det, w->ok_inv_det, (size_t)G * sizeof(float));
    memcpy(stage + off.w_fg, w->w_fg, (size_t)G * sizeof(float));
    memcpy(stage + off.w_bg, w->w_bg, (size_t)G * sizeof(float));

    pack_f32_to_f16_fixed_k(w->enc0_w, E0, 81, AK_ENC0_KPAD, (uint16_t *)(stage + off.enc0_w));
    memcpy(stage + off.enc0_b, w->enc0_b, (size_t)E0 * sizeof(float));
    pack_f32_to_f16_pad16(w->enc2_w, W, 8 * E0, (uint16_t *)(stage + off.enc2_w));
    memcpy(stage + off.enc2_b, w->enc2_b, (size_t)W * sizeof(float));
    pack_f32_to_f16_pad16(w->cell_proj_w, W, W + 6, (uint16_t *)(stage + off.cell_proj_w));
    memcpy(stage + off.cell_proj_b, w->cell_proj_b, (size_t)W * sizeof(float));
    pack_f32_to_f16_pad16(w->unet_down_w, U, 4 * W, (uint16_t *)(stage + off.unet_down_w));
    memcpy(stage + off.unet_down_b, w->unet_down_b, (size_t)U * sizeof(float));
    pack_f32_to_f16_pad16(w->unet_up_w, W, U, (uint16_t *)(stage + off.unet_up_w));
    memcpy(stage + off.unet_up_b, w->unet_up_b, (size_t)W * sizeof(float));

    pack_f32_to_f16_pad16(w->flow0_w, FH, 9 * U, (uint16_t *)(stage + off.flow0_w));
    memcpy(stage + off.flow0_b, w->flow0_b, (size_t)FH * sizeof(float));
    pack_f32_to_f16_pad16(w->flow2_w, 3, 9 * FH, (uint16_t *)(stage + off.flow2_w));
    memcpy(stage + off.flow2_b, w->flow2_b, 3u * sizeof(float));

    memcpy(stage + off.gru_dw_g_w, w->gru_dw_gates_w, 9u * (size_t)(2 * U) * sizeof(float));
    memcpy(stage + off.gru_dw_g_b, w->gru_dw_gates_b, (size_t)(2 * U) * sizeof(float));
    pack_f32_to_f16_pad16(w->gru_pw_gates_w, 2 * U, 2 * U, (uint16_t *)(stage + off.gru_pw_g_w));
    memcpy(stage + off.gru_pw_g_b, w->gru_pw_gates_b, (size_t)(2 * U) * sizeof(float));
    memcpy(stage + off.gru_dw_c_w, w->gru_dw_cand_w, 9u * (size_t)(2 * U) * sizeof(float));
    memcpy(stage + off.gru_dw_c_b, w->gru_dw_cand_b, (size_t)(2 * U) * sizeof(float));
    pack_f32_to_f16_pad16(w->gru_pw_cand_w, U, 2 * U, (uint16_t *)(stage + off.gru_pw_c_w));
    memcpy(stage + off.gru_pw_c_b, w->gru_pw_cand_b, (size_t)U * sizeof(float));

    for (int i = 0; i < w->pre_depth; i++) {
        int c = w->pre[i].c;
        memcpy(stage + off.pre[i].dw_w, w->pre[i].dw_w, 25u * (size_t)c * sizeof(float));
        memcpy(stage + off.pre[i].dw_b, w->pre[i].dw_b, (size_t)c * sizeof(float));
        pack_f32_to_f16_pad16(w->pre[i].pw1_w, 2 * c, c, (uint16_t *)(stage + off.pre[i].pw1_w));
        memcpy(stage + off.pre[i].pw1_b, w->pre[i].pw1_b, (size_t)(2 * c) * sizeof(float));
        pack_f32_to_f16_pad16(w->pre[i].pw2_w, c, 2 * c, (uint16_t *)(stage + off.pre[i].pw2_w));
        memcpy(stage + off.pre[i].pw2_b, w->pre[i].pw2_b, (size_t)c * sizeof(float));
        memcpy(stage + off.pre[i].gamma, w->pre[i].gamma, (size_t)c * sizeof(float));
    }
    for (int i = 0; i < w->unet_depth; i++) {
        int c = w->unet[i].c;
        memcpy(stage + off.unet[i].dw_w, w->unet[i].dw_w, 25u * (size_t)c * sizeof(float));
        memcpy(stage + off.unet[i].dw_b, w->unet[i].dw_b, (size_t)c * sizeof(float));
        pack_f32_to_f16_pad16(w->unet[i].pw1_w, 2 * c, c, (uint16_t *)(stage + off.unet[i].pw1_w));
        memcpy(stage + off.unet[i].pw1_b, w->unet[i].pw1_b, (size_t)(2 * c) * sizeof(float));
        pack_f32_to_f16_pad16(w->unet[i].pw2_w, c, 2 * c, (uint16_t *)(stage + off.unet[i].pw2_w));
        memcpy(stage + off.unet[i].pw2_b, w->unet[i].pw2_b, (size_t)c * sizeof(float));
        memcpy(stage + off.unet[i].gamma, w->unet[i].gamma, (size_t)c * sizeof(float));
    }
    for (int i = 0; i < w->post_depth; i++) {
        int c = w->post[i].c;
        memcpy(stage + off.post[i].dw_w, w->post[i].dw_w, 25u * (size_t)c * sizeof(float));
        memcpy(stage + off.post[i].dw_b, w->post[i].dw_b, (size_t)c * sizeof(float));
        pack_f32_to_f16_pad16(w->post[i].pw1_w, 2 * c, c, (uint16_t *)(stage + off.post[i].pw1_w));
        memcpy(stage + off.post[i].pw1_b, w->post[i].pw1_b, (size_t)(2 * c) * sizeof(float));
        pack_f32_to_f16_pad16(w->post[i].pw2_w, c, 2 * c, (uint16_t *)(stage + off.post[i].pw2_w));
        memcpy(stage + off.post[i].pw2_b, w->post[i].pw2_b, (size_t)c * sizeof(float));
        memcpy(stage + off.post[i].gamma, w->post[i].gamma, (size_t)c * sizeof(float));
    }

    if (w->use_film) {
        memcpy(stage + off.film0_w, w->film0_w, (size_t)w->film_hidden * sizeof(float));
        memcpy(stage + off.film0_b, w->film0_b, (size_t)w->film_hidden * sizeof(float));
        memcpy(stage + off.film2_w, w->film2_w, (size_t)w->film_out_dim * (size_t)w->film_hidden * sizeof(float));
        memcpy(stage + off.film2_b, w->film2_b, (size_t)w->film_out_dim * sizeof(float));
    }

    /* Stack fused heads weights & biases */
    {
        float *hw_tmp = (float *)malloc((size_t)N_heads * (size_t)W * sizeof(float));
        if (!hw_tmp) {
            free(stage);
            return ANITERM_ERR_OOM;
        }
        float *hb_dst = (float *)(stage + off.heads_b);
        int row = 0;
        if (w->use_rerank) {
            int rr = w->rerank_dim;
            memcpy(hw_tmp + (size_t)row * (size_t)W, w->rerank_cell_w, (size_t)rr * (size_t)W * sizeof(float));
            memcpy(hb_dst + row, w->rerank_cell_b, (size_t)rr * sizeof(float));
            row += rr;
            memcpy(hw_tmp + (size_t)row * (size_t)W, w->rerank_out_w, (size_t)rr * (size_t)W * sizeof(float));
            memcpy(hb_dst + row, w->rerank_out_b, (size_t)rr * sizeof(float));
            row += rr;
        } else {
            int bd = w->basis_dim;
            memcpy(hw_tmp + (size_t)row * (size_t)W, w->spatial_head_w, (size_t)bd * (size_t)W * sizeof(float));
            memcpy(hb_dst + row, w->spatial_head_b, (size_t)bd * sizeof(float));
            row += bd;
        }
        memcpy(hw_tmp + (size_t)row * (size_t)W, w->err_mod_w, 2u * (size_t)W * sizeof(float));
        memcpy(hb_dst + row, w->err_mod_b, 2u * sizeof(float));
        row += 2;
        memcpy(hw_tmp + (size_t)row * (size_t)W, w->keep_w, (size_t)W * sizeof(float));
        hb_dst[row] = w->keep_b[0];
        row += 1;
        memcpy(hw_tmp + (size_t)row * (size_t)W, w->hold_w, (size_t)W * sizeof(float));
        hb_dst[row] = w->hold_b[0];

        pack_f32_to_f16_pad16(hw_tmp, N_heads, W, (uint16_t *)(stage + off.heads_w));
        free(hw_tmp);
    }

    if (w->use_rerank) {
        pack_f32_to_f16_dense(w->cand_h, (size_t)G * (size_t)w->rerank_dim, (uint16_t *)(stage + off.cand_h));
        memcpy(stage + off.w_rel, w->w_rel, (size_t)w->rerank_dim * sizeof(float));
        memcpy(stage + off.w_inv, w->w_inv, (size_t)w->rerank_dim * sizeof(float));
        memcpy(stage + off.w_prev, w->w_prev, (size_t)w->rerank_dim * sizeof(float));
    } else {
        pack_f32_to_f16_dense(w->mask_basis_t, (size_t)G * (size_t)w->basis_dim, (uint16_t *)(stage + off.mask_basis_t));
    }

    pack_f32_to_f16_pad16(w->colour0_w, CH, W + 6, (uint16_t *)(stage + off.colour0_w));
    memcpy(stage + off.colour0_b, w->colour0_b, (size_t)CH * sizeof(float));
    pack_f32_to_f16_pad16(w->colour2_w, 6, CH, (uint16_t *)(stage + off.colour2_w));
    memcpy(stage + off.colour2_b, w->colour2_b, 6u * sizeof(float));
    memcpy(stage + off.colour_scale, w->colour_scale, 6u * sizeof(float));

    /* Allocate device slab and upload in one copy */
    void *d_slab = nullptr;
    cudaError_t cerr = cudaMalloc(&d_slab, total_bytes);
    if (cerr != cudaSuccess) {
        free(stage);
        cudaGetLastError();
        return (cerr == cudaErrorMemoryAllocation) ? ANITERM_ERR_OOM : ANITERM_ERR_CUDA_RUNTIME;
    }
    cerr = cudaMemcpy(d_slab, stage, total_bytes, cudaMemcpyHostToDevice);
    free(stage);
    if (cerr != cudaSuccess) {
        cudaFree(d_slab);
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    /* Bind device pointers */
    uint8_t *base = (uint8_t *)d_slab;
    ctx->d_weights_slab     = d_slab;
    ctx->weights_vram_bytes = total_bytes;

    ctx->d_masks_fp16  = (half  *)(base + off.masks_fp16);
    ctx->d_masks_fp32  = (float *)(base + off.masks_fp32);
    ctx->d_inv_det     = (float *)(base + off.inv_det);
    ctx->d_w_fg        = (float *)(base + off.w_fg);
    ctx->d_w_bg        = (float *)(base + off.w_bg);

    ctx->d_enc0_w      = (half  *)(base + off.enc0_w);
    ctx->d_enc0_b      = (float *)(base + off.enc0_b);
    ctx->d_enc2_w      = (half  *)(base + off.enc2_w);
    ctx->d_enc2_b      = (float *)(base + off.enc2_b);
    ctx->d_cell_proj_w = (half  *)(base + off.cell_proj_w);
    ctx->d_cell_proj_b = (float *)(base + off.cell_proj_b);
    ctx->d_unet_down_w = (half  *)(base + off.unet_down_w);
    ctx->d_unet_down_b = (float *)(base + off.unet_down_b);
    ctx->d_unet_up_w   = (half  *)(base + off.unet_up_w);
    ctx->d_unet_up_b   = (float *)(base + off.unet_up_b);

    ctx->d_flow0_w     = (half  *)(base + off.flow0_w);
    ctx->d_flow0_b     = (float *)(base + off.flow0_b);
    ctx->d_flow2_w     = (half  *)(base + off.flow2_w);
    ctx->d_flow2_b     = (float *)(base + off.flow2_b);

    ctx->d_gru_dw_gates_w = (float *)(base + off.gru_dw_g_w);
    ctx->d_gru_dw_gates_b = (float *)(base + off.gru_dw_g_b);
    ctx->d_gru_pw_gates_w = (half  *)(base + off.gru_pw_g_w);
    ctx->d_gru_pw_gates_b = (float *)(base + off.gru_pw_g_b);
    ctx->d_gru_dw_cand_w  = (float *)(base + off.gru_dw_c_w);
    ctx->d_gru_dw_cand_b  = (float *)(base + off.gru_dw_c_b);
    ctx->d_gru_pw_cand_w  = (half  *)(base + off.gru_pw_c_w);
    ctx->d_gru_pw_cand_b  = (float *)(base + off.gru_pw_c_b);

    for (int i = 0; i < w->pre_depth; i++) {
        ctx->pre[i].c     = w->pre[i].c;
        ctx->pre[i].dw_w  = (float *)(base + off.pre[i].dw_w);
        ctx->pre[i].dw_b  = (float *)(base + off.pre[i].dw_b);
        ctx->pre[i].pw1_w = (half  *)(base + off.pre[i].pw1_w);
        ctx->pre[i].pw1_b = (float *)(base + off.pre[i].pw1_b);
        ctx->pre[i].pw2_w = (half  *)(base + off.pre[i].pw2_w);
        ctx->pre[i].pw2_b = (float *)(base + off.pre[i].pw2_b);
        ctx->pre[i].gamma = (float *)(base + off.pre[i].gamma);
    }
    for (int i = 0; i < w->unet_depth; i++) {
        ctx->unet[i].c     = w->unet[i].c;
        ctx->unet[i].dw_w  = (float *)(base + off.unet[i].dw_w);
        ctx->unet[i].dw_b  = (float *)(base + off.unet[i].dw_b);
        ctx->unet[i].pw1_w = (half  *)(base + off.unet[i].pw1_w);
        ctx->unet[i].pw1_b = (float *)(base + off.unet[i].pw1_b);
        ctx->unet[i].pw2_w = (half  *)(base + off.unet[i].pw2_w);
        ctx->unet[i].pw2_b = (float *)(base + off.unet[i].pw2_b);
        ctx->unet[i].gamma = (float *)(base + off.unet[i].gamma);
    }
    for (int i = 0; i < w->post_depth; i++) {
        ctx->post[i].c     = w->post[i].c;
        ctx->post[i].dw_w  = (float *)(base + off.post[i].dw_w);
        ctx->post[i].dw_b  = (float *)(base + off.post[i].dw_b);
        ctx->post[i].pw1_w = (half  *)(base + off.post[i].pw1_w);
        ctx->post[i].pw1_b = (float *)(base + off.post[i].pw1_b);
        ctx->post[i].pw2_w = (half  *)(base + off.post[i].pw2_w);
        ctx->post[i].pw2_b = (float *)(base + off.post[i].pw2_b);
        ctx->post[i].gamma = (float *)(base + off.post[i].gamma);
    }

    if (w->use_film) {
        ctx->d_film0_w = (float *)(base + off.film0_w);
        ctx->d_film0_b = (float *)(base + off.film0_b);
        ctx->d_film2_w = (float *)(base + off.film2_w);
        ctx->d_film2_b = (float *)(base + off.film2_b);
    }

    ctx->d_heads_w = (half  *)(base + off.heads_w);
    ctx->d_heads_b = (float *)(base + off.heads_b);
    if (w->use_rerank) {
        ctx->d_cand_h = (half  *)(base + off.cand_h);
        ctx->d_w_rel  = (float *)(base + off.w_rel);
        ctx->d_w_inv  = (float *)(base + off.w_inv);
        ctx->d_w_prev = (float *)(base + off.w_prev);
    } else {
        ctx->d_mask_basis_t = (half *)(base + off.mask_basis_t);
    }

    ctx->d_colour0_w    = (half  *)(base + off.colour0_w);
    ctx->d_colour0_b    = (float *)(base + off.colour0_b);
    ctx->d_colour2_w    = (half  *)(base + off.colour2_w);
    ctx->d_colour2_b    = (float *)(base + off.colour2_b);
    ctx->d_colour_scale = (float *)(base + off.colour_scale);

    return ANITERM_OK;
}

/* ============================================================================
 * 4. Graph Recording & Capture (2-Phase Ping-Pong)
 * ============================================================================ */

#define CUDA_CHECK_RET(expr) do { \
    cudaError_t _e = (expr);      \
    if (_e != cudaSuccess) return _e; \
} while (0)

static cudaError_t record_convnext_block(
    const aniterm_cuda_ctx_t *ctx,
    const DevBlock *blk,
    const half *x_in, half *x_out,
    int R, int C_grid,
    int film_off) {
    cudaStream_t s = ctx->stream;
    int tc = ctx->has_tc;
    int M = R * C_grid;
    int C = blk->c;
    if ((C & 3) == 0 && (((uintptr_t)x_in & 7) == 0) && (((uintptr_t)ctx->ws.blk_dw & 7) == 0) &&
        (((uintptr_t)blk->dw_w & 15) == 0)) {
        size_t total4 = (size_t)M * (size_t)(C >> 2);
        dw5x5_nhwc_vec4_kernel<<<(unsigned int)((total4 + 255u) / 256u), 256, 0, s>>>(
            x_in, blk->dw_w, blk->dw_b, ctx->ws.blk_dw, R, C_grid, C);
    } else {
        size_t total = (size_t)M * (size_t)C;
        dw5x5_nhwc_kernel<<<(unsigned int)((total + 255u) / 256u), 256, 0, s>>>(
            x_in, blk->dw_w, blk->dw_b, ctx->ws.blk_dw, R, C_grid, C);
    }
    CUDA_CHECK_RET(cudaGetLastError());

    AnitermGemmAux empty_aux;
    memset(&empty_aux, 0, sizeof(empty_aux));
    CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_SILU>(
        tc, ctx->ws.blk_dw, blk->pw1_w, blk->pw1_b, ctx->ws.blk_pw1,
        M, C, 2 * C, ceil16_i(C), ceil16_i(2 * C), empty_aux, s)));

    AnitermGemmAux aux_res;
    memset(&aux_res, 0, sizeof(aux_res));
    aux_res.res_fp16 = x_in;
    aux_res.gamma    = blk->gamma;
    aux_res.film_buf = ctx->use_film ? ctx->ws.film_buf : nullptr;
    aux_res.film_off = film_off;
    CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_RES_GAMMA_FILM>(
        tc, ctx->ws.blk_pw1, blk->pw2_w, blk->pw2_b, x_out,
        M, 2 * C, C, ceil16_i(2 * C), ceil16_i(C), aux_res, s)));

    return cudaSuccess;
}

static cudaError_t record_step(aniterm_cuda_ctx_t *ctx, int phase) {
    const int src = phase;
    const int dst = phase ^ 1;
    cudaStream_t s = ctx->stream;
    const CudaWorkspace *ws = &ctx->ws;

    const int R     = ctx->rows;
    const int C     = ctx->cols;
    const int cells = R * C;
    const int H     = R * AK_CELL_H;
    const int W_px  = C * AK_CELL_W;
    const int Rh    = (R + 1) / 2;
    const int Ch    = (C + 1) / 2;
    const int Nh    = Rh * Ch;
    const int W_net = ctx->width;
    const int U     = ctx->unet_width;
    const int E0    = ctx->enc0_co;
    const int FH    = ctx->flow_hidden;
    const int CH    = ctx->colour_hidden;
    const int G     = ctx->n_glyphs;
    const int tc    = ctx->has_tc;

    AnitermGemmAux empty_aux;
    memset(&empty_aux, 0, sizeof(empty_aux));

    /* Stage 1: Oklab Top-32 solver */
    {
        unsigned int grid_ok = (unsigned int)((cells + AK_OKLAB_TILE - 1) / AK_OKLAB_TILE);
        if (tc) {
            oklab_solve_tc_topk_kernel<<<grid_ok, 128, 0, s>>>(
                ws->buf[dst].img, ctx->d_masks_fp16, ctx->d_inv_det, ws->buf[src].glyph, G,
                ws->topk_idx, ws->topk_rel, ws->stats, ws->prev_rel, cells, H, W_px);
        } else {
            oklab_solve_simt_topk_kernel<<<grid_ok, 128, 0, s>>>(
                ws->buf[dst].img, ctx->d_masks_fp32, ctx->d_inv_det, ws->buf[src].glyph, G,
                ws->topk_idx, ws->topk_rel, ws->stats, ws->prev_rel, cells, H, W_px);
        }
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 2: pixel_enc.0 (3x3 stride 3 + SiLU) */
    {
        int total_patches = (H / 3) * (W_px / 3);
        if (tc) {
            unsigned int grid_e0 = (unsigned int)((total_patches + 63) / 64);
            pixel_enc0_tc_kernel<<<grid_e0, 128, 0, s>>>(
                ws->buf[dst].img, ws->buf[src].img, ws->shared_shown,
                ctx->d_enc0_w, ctx->d_enc0_b, ws->enc0_out, 1, H, W_px, E0);
        } else {
            unsigned int grid_e0 = (unsigned int)((total_patches + 15) / 16);
            pixel_enc0_simt_kernel<<<grid_e0, 128, 0, s>>>(
                ws->buf[dst].img, ws->buf[src].img, ws->shared_shown,
                ctx->d_enc0_w, ctx->d_enc0_b, ws->enc0_out, 1, H, W_px, E0);
        }
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 3: Optional FiLM lambda MLP */
    if (ctx->use_film) {
        film_lambda_kernel<<<1, 128, 0, s>>>(
            ctx->d_params, ctx->d_film0_w, ctx->d_film0_b, ctx->d_film2_w, ctx->d_film2_b,
            ws->film_buf, ctx->film_hidden, ctx->film_out_dim);
        CUDA_CHECK_RET(cudaGetLastError());
    }
    int film_off = 0;

    /* Stage 4: pixel_enc.2 (4x2 stride 4x2 via AK_A_OCTANT_4X2) */
    {
        AnitermGemmAux aux_e2;
        memset(&aux_e2, 0, sizeof(aux_e2));
        aux_e2.cols    = C;
        aux_e2.enc0_co = E0;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_OCTANT_4X2, AK_EPI_NONE>(
            tc, ws->enc0_out, ctx->d_enc2_w, ctx->d_enc2_b, ws->enc2_out,
            cells, 8 * E0, W_net, ceil16_i(8 * E0), ceil16_i(W_net), aux_e2, s)));
    }

    /* Stage 5: cell_proj (virtual concat [enc2_out, stats*10, prev_rel, age, u_lam]) */
    {
        AnitermGemmAux aux_cp;
        memset(&aux_cp, 0, sizeof(aux_cp));
        aux_cp.stats    = ws->stats;
        aux_cp.prev_rel = ws->prev_rel;
        aux_cp.age      = ws->buf[src].age;
        aux_cp.d_params = ctx->d_params;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_CAT_CELL_PROJ, AK_EPI_NONE>(
            tc, ws->enc2_out, ctx->d_cell_proj_w, ctx->d_cell_proj_b, ws->feat_x,
            cells, W_net + 6, W_net, ceil16_i(W_net + 6), ceil16_i(W_net), aux_cp, s)));
    }

    /* Stage 6: pre_blocks */
    for (int i = 0; i < ctx->pre_depth; i++) {
        CUDA_CHECK_RET(record_convnext_block(ctx, &ctx->pre[i], ws->feat_x, ws->feat_x, R, C, film_off));
        if (ctx->use_film) film_off += 2 * W_net;
    }

    /* Stage 7: unet_down */
    {
        size_t total_pack = (size_t)Nh * (size_t)(4 * W_net);
        pack_2x2_nhwc_kernel<<<(unsigned int)((total_pack + 255u) / 256u), 256, 0, s>>>(
            ws->feat_x, ws->u_pack, R, C, Rh, Ch, W_net);
        CUDA_CHECK_RET(cudaGetLastError());

        CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_NONE>(
            tc, ws->u_pack, ctx->d_unet_down_w, ctx->d_unet_down_b, ws->u_in,
            Nh, 4 * W_net, U, ceil16_i(4 * W_net), ceil16_i(U), empty_aux, s)));
    }

    /* Stage 8: Flow2x (flow0 3x3+SiLU -> flow2 3x3 -> bilinear warp of prev state) via IM2COL WMMA/SIMT GEMM */
    {
        AnitermGemmAux aux_f0;
        memset(&aux_f0, 0, sizeof(aux_f0));
        aux_f0.rows    = Rh;
        aux_f0.cols    = Ch;
        aux_f0.enc0_co = U;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_IM2COL_3X3, AK_EPI_SILU>(
            tc, ws->u_in, ctx->d_flow0_w, ctx->d_flow0_b, ws->flow_mid,
            Nh, 9 * U, FH, ceil16_i(9 * U), ceil16_i(FH), aux_f0, s)));

        AnitermGemmAux aux_f2;
        memset(&aux_f2, 0, sizeof(aux_f2));
        aux_f2.rows     = Rh;
        aux_f2.cols     = Ch;
        aux_f2.enc0_co  = FH;
        aux_f2.out_fp32 = ws->flow_raw;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_IM2COL_3X3, AK_EPI_FP32_NONE>(
            tc, ws->flow_mid, ctx->d_flow2_w, ctx->d_flow2_b, nullptr,
            Nh, 9 * FH, 3, ceil16_i(9 * FH), 16, aux_f2, s)));

        size_t n_warp = (size_t)Nh * (size_t)U;
        flow_warp_nhwc_kernel<<<(unsigned int)((n_warp + 255u) / 256u), 256, 0, s>>>(
            ws->buf[src].state, ws->flow_raw, ws->u_warped, Rh, Ch, U);
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 9: DWConvGRUCell -> writes next_state into buf[dst].state */
    {
        size_t n_2u = (size_t)Nh * (size_t)(2 * U);
        size_t n_u  = (size_t)Nh * (size_t)U;

        dw3x3_gru_gates_nhwc_kernel<<<(unsigned int)((n_2u + 255u) / 256u), 256, 0, s>>>(
            ws->u_in, ws->u_warped, ctx->d_gru_dw_gates_w, ctx->d_gru_dw_gates_b, ws->gru_buf2u, Rh, Ch, U);
        CUDA_CHECK_RET(cudaGetLastError());

        CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_NONE>(
            tc, ws->gru_buf2u, ctx->d_gru_pw_gates_w, ctx->d_gru_pw_gates_b, ws->gru_gates,
            Nh, 2 * U, 2 * U, ceil16_i(2 * U), ceil16_i(2 * U), empty_aux, s)));

        dw3x3_gru_cand_nhwc_kernel<<<(unsigned int)((n_2u + 255u) / 256u), 256, 0, s>>>(
            ws->u_in, ws->u_warped, ws->gru_gates, ctx->d_gru_dw_cand_w, ctx->d_gru_dw_cand_b,
            ws->gru_buf2u, Rh, Ch, U);
        CUDA_CHECK_RET(cudaGetLastError());

        CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_NONE>(
            tc, ws->gru_buf2u, ctx->d_gru_pw_cand_w, ctx->d_gru_pw_cand_b, ws->gru_cand,
            Nh, 2 * U, U, ceil16_i(2 * U), ceil16_i(U), empty_aux, s)));

        gru_update_nhwc_kernel<<<(unsigned int)((n_u + 255u) / 256u), 256, 0, s>>>(
            ws->u_warped, ws->gru_gates, ws->gru_cand, ws->buf[dst].state, Rh, Ch, U);
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 10: unet_blocks (keep buf[dst].state unmodified for next frame!) */
    for (int i = 0; i < ctx->unet_depth; i++) {
        const half *u_src = (i == 0) ? ws->buf[dst].state : ws->u_feat;
        CUDA_CHECK_RET(record_convnext_block(ctx, &ctx->unet[i], u_src, ws->u_feat, Rh, Ch, film_off));
        if (ctx->use_film) film_off += 2 * U;
    }
    const half *u_final = (ctx->unet_depth > 0) ? ws->u_feat : ws->buf[dst].state;

    /* Stage 11: unet_up -> bilinear upsample skip-add -> post_blocks */
    CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_NONE>(
        tc, u_final, ctx->d_unet_up_w, ctx->d_unet_up_b, ws->u_up_lo,
        Nh, U, W_net, ceil16_i(U), ceil16_i(W_net), empty_aux, s)));

    {
        size_t total_up = (size_t)cells * (size_t)W_net;
        upsample_add_nhwc_kernel<<<(unsigned int)((total_up + 255u) / 256u), 256, 0, s>>>(
            ws->u_up_lo, ws->feat_x, R, C, Rh, Ch, W_net);
        CUDA_CHECK_RET(cudaGetLastError());
    }

    for (int i = 0; i < ctx->post_depth; i++) {
        CUDA_CHECK_RET(record_convnext_block(ctx, &ctx->post[i], ws->feat_x, ws->feat_x, R, C, film_off));
        if (ctx->use_film) film_off += 2 * W_net;
    }

    /* Stage 12: Fused stacked heads GEMM */
    {
        AnitermGemmAux aux_h;
        memset(&aux_h, 0, sizeof(aux_h));
        aux_h.d_params    = ctx->d_params;
        aux_h.out_head_a  = ws->head_a;
        aux_h.out_head_b  = ws->head_b;
        aux_h.out_err_mod = ws->err_mod;
        aux_h.out_keep    = ws->keep_buf;
        aux_h.out_hold    = ws->hold_buf;

        if (ctx->use_rerank) {
            int N_heads = 2 * ctx->rerank_dim + 4;
            aux_h.head_dim = ctx->rerank_dim;
            CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_HEADS_SCATTER_RERANK>(
                tc, ws->feat_x, ctx->d_heads_w, ctx->d_heads_b, nullptr,
                cells, W_net, N_heads, ceil16_i(W_net), ceil16_i(N_heads), aux_h, s)));
        } else {
            int N_heads = ctx->basis_dim + 4;
            aux_h.head_dim = ctx->basis_dim;
            CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_HEADS_SCATTER_SPATIAL>(
                tc, ws->feat_x, ctx->d_heads_w, ctx->d_heads_b, nullptr,
                cells, W_net, N_heads, ceil16_i(W_net), ceil16_i(N_heads), aux_h, s)));
        }
    }

    /* Stage 13: Glyph picker + Oklab fg/bg recovery (deferred sRGB/shown to oklab_apply_render) */
    {
        unsigned int grid_pick = (unsigned int)((cells + AK_PICK_WARPS - 1) / AK_PICK_WARPS);
        if (ctx->use_rerank) {
            pick_oklab_rerank_kernel<<<grid_pick, 256, 0, s>>>(
                ws->buf[dst].img, ws->head_a, ws->head_b, ws->err_mod,
                ctx->d_cand_h, ctx->d_w_rel, ctx->d_w_inv, ctx->d_w_prev, ctx->rerank_dim,
                ws->topk_idx, ws->topk_rel, ws->prev_rel, ws->keep_buf, ws->hold_buf,
                ws->buf[src].glyph, ws->buf[src].fg, ws->buf[src].bg,
                ctx->d_masks_fp32, ctx->d_w_fg, ctx->d_w_bg, G, ctx->prior_scale,
                ws->buf[dst].glyph, nullptr, nullptr, nullptr, ws->fg_lab, ws->bg_lab,
                cells, H, W_px);
        } else {
            pick_oklab_topk_kernel<<<grid_pick, 256, 0, s>>>(
                ws->buf[dst].img, ws->head_a, ws->err_mod,
                ctx->d_mask_basis_t, ctx->basis_dim,
                ws->topk_idx, ws->topk_rel, ws->prev_rel, ws->keep_buf, ws->hold_buf,
                ws->buf[src].glyph, ws->buf[src].fg, ws->buf[src].bg,
                ctx->d_masks_fp32, ctx->d_w_fg, ctx->d_w_bg, G, ctx->prior_scale,
                ws->buf[dst].glyph, nullptr, nullptr, nullptr, ws->fg_lab, ws->bg_lab,
                cells, H, W_px);
        }
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 14: Colour MLP (colour0 + SiLU -> colour2 + tanh * colour_scale) */
    {
        AnitermGemmAux aux_c0;
        memset(&aux_c0, 0, sizeof(aux_c0));
        aux_c0.fg_lab = ws->fg_lab;
        aux_c0.bg_lab = ws->bg_lab;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_CAT_COLOUR, AK_EPI_SILU>(
            tc, ws->feat_x, ctx->d_colour0_w, ctx->d_colour0_b, ws->colour_h,
            cells, W_net + 6, CH, ceil16_i(W_net + 6), ceil16_i(CH), aux_c0, s)));

        AnitermGemmAux aux_c2;
        memset(&aux_c2, 0, sizeof(aux_c2));
        aux_c2.colour_scale = ctx->d_colour_scale;
        aux_c2.out_fp32     = ws->d_lab;
        CUDA_CHECK_RET((ak_launch_gemm<AK_A_DENSE, AK_EPI_TANH_SCALE>(
            tc, ws->colour_h, ctx->d_colour2_w, ctx->d_colour2_b, nullptr,
            cells, CH, 6, ceil16_i(CH), 16, aux_c2, s)));
    }

    /* Stage 15: Apply Oklab colour deltas, honour hold, update age, render shared_shown */
    {
        unsigned int grid_apply = (unsigned int)((cells + AK_PICK_WARPS - 1) / AK_PICK_WARPS);
        oklab_apply_render_kernel<<<grid_apply, 256, 0, s>>>(
            ws->buf[dst].glyph, ws->fg_lab, ws->bg_lab, ws->d_lab, ws->hold_buf,
            ws->buf[src].glyph, ws->buf[src].fg, ws->buf[src].bg, ws->buf[src].age,
            ctx->d_masks_fp32, ws->buf[dst].fg, ws->buf[dst].bg, ws->shared_shown, ws->buf[dst].age,
            G, cells, H, W_px);
        CUDA_CHECK_RET(cudaGetLastError());
    }

    /* Stage 16: Async D2H into pinned host output slab */
    CUDA_CHECK_RET(cudaMemcpyAsync(ws->h_out_glyph, ws->buf[dst].glyph,
                                   (size_t)cells * sizeof(int64_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK_RET(cudaMemcpyAsync(ws->h_out_fg, ws->buf[dst].fg,
                                   (size_t)cells * 3u, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK_RET(cudaMemcpyAsync(ws->h_out_bg, ws->buf[dst].bg,
                                   (size_t)cells * 3u, cudaMemcpyDeviceToHost, s));

    return cudaSuccess;
}

static cudaError_t capture_phase_graph(aniterm_cuda_ctx_t *ctx, int phase, cudaGraphExec_t *out_exec) {
    *out_exec = nullptr;
    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return err;
    }

    cudaError_t rec_err = record_step(ctx, phase);
    /* Always end capture so ctx->stream is NEVER left stuck in invalidated capture mode. */
    cudaError_t end_err = cudaStreamEndCapture(ctx->stream, &graph);

    if (rec_err != cudaSuccess || end_err != cudaSuccess || graph == nullptr) {
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        return (rec_err != cudaSuccess) ? rec_err : ((end_err != cudaSuccess) ? end_err : cudaErrorUnknown);
    }

    cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    err = cudaGraphInstantiate(&exec, graph, 0);
#else
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        if (exec) cudaGraphExecDestroy(exec);
        cudaGetLastError();
        return err;
    }

    *out_exec = exec;
    return cudaSuccess;
}

static void free_workspace(aniterm_cuda_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
    }
    for (int i = 0; i < 2; i++) {
        if (ctx->graph_exec[i]) {
            cudaGraphExecDestroy(ctx->graph_exec[i]);
            ctx->graph_exec[i] = nullptr;
        }
    }
    if (ctx->ws.d_slab) {
        cudaFree(ctx->ws.d_slab);
    }
    if (ctx->ws.h_slab) {
        cudaFreeHost(ctx->ws.h_slab);
    }
    memset(&ctx->ws, 0, sizeof(ctx->ws));
    ctx->rows  = 0;
    ctx->cols  = 0;
    ctx->phase = 0;
    ctx->fresh = 1;
}

/* ============================================================================
 * 5. Public C ABI (aniterm_cuda_*)
 * ============================================================================ */

extern "C" ANITERM_EXPORT int aniterm_cuda_probe(int device_id, aniterm_cuda_probe_t *out_probe) {
    if (!out_probe) return ANITERM_ERR_INVALID;
    memset(out_probe, 0, sizeof(*out_probe));

    int drv_ver = 0, rt_ver = 0;
    (void)cudaDriverGetVersion(&drv_ver);
    (void)cudaRuntimeGetVersion(&rt_ver);
    out_probe->driver_ver  = drv_ver;
    out_probe->runtime_ver = rt_ver;

    if (drv_ver <= 0) {
        cudaGetLastError();
        return ANITERM_OK;
    }

    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return ANITERM_OK;
    }
    out_probe->device_count = dev_count;

    if (device_id < 0 || device_id >= dev_count) {
        return ANITERM_ERR_NO_CUDA;
    }

    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    out_probe->available  = 1;
    out_probe->major      = prop.major;
    out_probe->minor      = prop.minor;
    out_probe->has_tc     = detect_has_tc(prop.major, prop.minor, prop.name);
    out_probe->total_vram = prop.totalGlobalMem;
    snprintf(out_probe->name, sizeof(out_probe->name), "%s", prop.name);
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT aniterm_cuda_ctx_t *aniterm_cuda_create(
    const char *safetensors_path, int device_id,
    const int32_t *glyph_subset, int n_subset,
    float lam, float keep_bias, int *out_err) {
    if (out_err) *out_err = ANITERM_OK;
    if (!safetensors_path || !safetensors_path[0]) {
        if (out_err) *out_err = ANITERM_ERR_INVALID;
        return nullptr;
    }

    aniterm_cuda_probe_t probe;
    int prc = aniterm_cuda_probe(device_id, &probe);
    if (prc != ANITERM_OK || !probe.available) {
        if (out_err) *out_err = (prc == ANITERM_ERR_CUDA_RUNTIME) ? ANITERM_ERR_CUDA_RUNTIME : ANITERM_ERR_NO_CUDA;
        return nullptr;
    }

    if (cudaSetDevice(device_id) != cudaSuccess) {
        cudaGetLastError();
        if (out_err) *out_err = ANITERM_ERR_CUDA_RUNTIME;
        return nullptr;
    }

    aniterm_v3_weights_t w;
    int rc = aniterm_v3_weights_load(safetensors_path, glyph_subset, n_subset, &w);
    if (rc != 0) {
        if (out_err) *out_err = rc;
        return nullptr;
    }

    /* Validate model architecture constraints against CUDA kernel limits */
    if (w.width < 1 || w.unet_width < 1 || w.enc0_co < 1 || w.flow_hidden < 1 || w.colour_hidden < 1) {
        aniterm_v3_weights_free(&w);
        if (out_err) *out_err = ANITERM_ERR_FORMAT;
        return nullptr;
    }
    if (w.use_film) {
        int expected_film = 2 * (w.pre_depth * w.width +
                                 w.unet_depth * w.unet_width +
                                 w.post_depth * w.width);
        if (w.film_out_dim != expected_film || w.film_hidden < 1 || w.film_hidden > 256) {
            aniterm_v3_weights_free(&w);
            if (out_err) *out_err = ANITERM_ERR_FORMAT;
            return nullptr;
        }
    }
    if (w.use_rerank) {
        if (w.rerank_dim < 1 || w.rerank_dim > AK_MAX_BASIS_DIM) {
            aniterm_v3_weights_free(&w);
            if (out_err) *out_err = ANITERM_ERR_UNSUPPORTED;
            return nullptr;
        }
    } else {
        if (w.basis_dim < 1 || w.basis_dim > AK_MAX_BASIS_DIM) {
            aniterm_v3_weights_free(&w);
            if (out_err) *out_err = ANITERM_ERR_UNSUPPORTED;
            return nullptr;
        }
    }

    /* Validate that this fatbin actually has a runnable kernel image for the target GPU
     * (prevents device="auto" committing to CUDA on unsupported arches and failing on first frame). */
    {
        cudaFuncAttributes base_attr;
        if (cudaFuncGetAttributes(&base_attr, (const void *)init_temporal_state_kernel) != cudaSuccess) {
            cudaGetLastError();
            aniterm_v3_weights_free(&w);
            if (out_err) *out_err = ANITERM_ERR_NO_CUDA;
            return nullptr;
        }
    }

    aniterm_cuda_ctx_t *ctx = (aniterm_cuda_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        aniterm_v3_weights_free(&w);
        if (out_err) *out_err = ANITERM_ERR_OOM;
        return nullptr;
    }

    ctx->device_id     = device_id;
    ctx->has_tc        = probe.has_tc;
    ctx->width         = w.width;
    ctx->unet_width    = w.unet_width;
    ctx->enc0_co       = w.enc0_co;
    ctx->flow_hidden   = w.flow_hidden;
    ctx->colour_hidden = w.colour_hidden;
    ctx->pre_depth     = w.pre_depth;
    ctx->unet_depth    = w.unet_depth;
    ctx->post_depth    = w.post_depth;
    ctx->n_glyphs      = w.n_glyphs;
    ctx->use_rerank    = w.use_rerank;
    ctx->rerank_dim    = w.rerank_dim;
    ctx->basis_dim     = w.basis_dim;
    ctx->use_film      = w.use_film;
    ctx->film_hidden   = w.film_hidden;
    ctx->film_out_dim  = w.film_out_dim;
    ctx->prior_scale   = w.prior_scale;
    ctx->fresh         = 1;
    ctx->phase         = 0;

    /* Guard against binary compiled only for sm_61 (or JIT'd from compute_61 PTX) running on sm_70+ GPU */
    if (ctx->has_tc) {
        cudaFuncAttributes attr;
        if (cudaFuncGetAttributes(&attr, (const void *)oklab_solve_tc_topk_kernel) == cudaSuccess) {
            if ((attr.ptxVersion > 0 && attr.ptxVersion < 70) ||
                (attr.ptxVersion == 0 && attr.binaryVersion < 70)) {
                ctx->has_tc = 0;
            }
        } else {
            cudaGetLastError();
        }
    }

    /* Keep host copy of raw alpha masks for aniterm_cuda_get_masks */
    size_t masks_bytes = (size_t)w.n_glyphs * AK_PIXELS * sizeof(float);
    ctx->h_masks_f32 = (float *)malloc(masks_bytes);
    if (!ctx->h_masks_f32) {
        aniterm_v3_weights_free(&w);
        aniterm_cuda_destroy(ctx);
        if (out_err) *out_err = ANITERM_ERR_OOM;
        return nullptr;
    }
    memcpy(ctx->h_masks_f32, w.masks, masks_bytes);

    int urc = upload_weights(ctx, &w);
    aniterm_v3_weights_free(&w);
    if (urc != ANITERM_OK) {
        aniterm_cuda_destroy(ctx);
        if (out_err) *out_err = urc;
        return nullptr;
    }

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        aniterm_cuda_destroy(ctx);
        if (out_err) *out_err = ANITERM_ERR_CUDA_RUNTIME;
        return nullptr;
    }

    cudaError_t perr = cudaMalloc(&ctx->d_params, sizeof(AnitermDevParams));
    if (perr != cudaSuccess) {
        cudaGetLastError();
        aniterm_cuda_destroy(ctx);
        if (out_err) *out_err = (perr == cudaErrorMemoryAllocation) ? ANITERM_ERR_OOM : ANITERM_ERR_CUDA_RUNTIME;
        return nullptr;
    }

    perr = cudaHostAlloc(&ctx->h_params, sizeof(AnitermDevParams), cudaHostAllocDefault);
    if (perr != cudaSuccess) {
        cudaGetLastError();
        aniterm_cuda_destroy(ctx);
        if (out_err) *out_err = (perr == cudaErrorMemoryAllocation) ? ANITERM_ERR_OOM : ANITERM_ERR_CUDA_RUNTIME;
        return nullptr;
    }

    ctx->h_params->lam       = lam;
    ctx->h_params->u_lam     = log1pf(fmaxf(lam, 0.0f) / 0.05f);
    ctx->h_params->keep_bias = keep_bias;
    ctx->h_params->_pad      = 0;
    ctx->params_dirty        = 1;

    return ctx;
}

extern "C" ANITERM_EXPORT void aniterm_cuda_destroy(aniterm_cuda_ctx_t *ctx) {
    if (!ctx) return;
    (void)cudaSetDevice(ctx->device_id);
    free_workspace(ctx);
    if (ctx->stream) {
        cudaStreamDestroy(ctx->stream);
        ctx->stream = nullptr;
    }
    if (ctx->d_params) {
        cudaFree(ctx->d_params);
        ctx->d_params = nullptr;
    }
    if (ctx->h_params) {
        cudaFreeHost(ctx->h_params);
        ctx->h_params = nullptr;
    }
    if (ctx->d_weights_slab) {
        cudaFree(ctx->d_weights_slab);
        ctx->d_weights_slab = nullptr;
    }
    free(ctx->h_masks_f32);
    ctx->h_masks_f32 = nullptr;
    free(ctx);
}

extern "C" ANITERM_EXPORT int aniterm_cuda_resize(aniterm_cuda_ctx_t *ctx, int rows, int cols) {
    if (!ctx || rows < 1 || cols < 1) return ANITERM_ERR_INVALID;
    if ((uint64_t)rows > 8192u || (uint64_t)cols > 8192u) return ANITERM_ERR_INVALID;

    uint64_t H64  = (uint64_t)rows * (uint64_t)AK_CELL_H;
    uint64_t W64  = (uint64_t)cols * (uint64_t)AK_CELL_W;
    uint64_t fb64 = H64 * W64 * 3u;
    if (fb64 > (uint64_t)INT32_MAX) return ANITERM_ERR_INVALID;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    if (ctx->rows == rows && ctx->cols == cols &&
        ctx->ws.d_slab != nullptr && ctx->ws.h_slab != nullptr &&
        ctx->graph_exec[0] != nullptr && ctx->graph_exec[1] != nullptr) {
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            cudaGetLastError();
            return ANITERM_ERR_CUDA_RUNTIME;
        }
        ctx->phase = 0;
        ctx->fresh = 1;
        return ANITERM_OK;
    }

    /* Release old graphs & slabs and NULL all pointers BEFORE reallocating (V4 OOM safety). */
    free_workspace(ctx);

    const size_t cells       = (size_t)rows * (size_t)cols;
    const size_t Rh          = (size_t)((rows + 1) / 2);
    const size_t Ch          = (size_t)((cols + 1) / 2);
    const size_t Nh          = Rh * Ch;
    const size_t frame_bytes = (size_t)fb64;
    const size_t W_net       = (size_t)ctx->width;
    const size_t U           = (size_t)ctx->unet_width;
    const size_t E0          = (size_t)ctx->enc0_co;
    const size_t FH          = (size_t)ctx->flow_hidden;
    const size_t CH          = (size_t)ctx->colour_hidden;
    const size_t HD          = (size_t)(ctx->use_rerank ? ctx->rerank_dim : ctx->basis_dim);
    const size_t blk_c_max   = (cells * W_net > Nh * U) ? (cells * W_net) : (Nh * U);

    /* Device slab layout (256B aligned) */
    SlabLayout dsl = { 0, 256, 0 };
    struct {
        size_t img[2], glyph[2], fg[2], bg[2], state[2], age[2], shared_shown;
        size_t topk_idx, topk_rel, stats, prev_rel;
        size_t enc0_out, enc2_out, feat_x, blk_dw, blk_pw1;
        size_t u_pack, u_in, flow_mid, flow_raw, u_warped;
        size_t gru_buf2u, gru_gates, gru_cand, u_feat, u_up_lo;
        size_t film_buf, head_a, head_b, err_mod, keep_buf, hold_buf;
        size_t fg_lab, bg_lab, colour_h, d_lab;
    } doff;
    memset(&doff, 0, sizeof(doff));

    /* Persistent buffers (survive across frames or full step) */
    for (int p = 0; p < 2; p++) {
        doff.img[p]   = slab_reserve(&dsl, frame_bytes);
        doff.glyph[p] = slab_reserve(&dsl, cells * sizeof(int64_t));
        doff.fg[p]    = slab_reserve(&dsl, cells * 3u);
        doff.bg[p]    = slab_reserve(&dsl, cells * 3u);
        doff.state[p] = slab_reserve(&dsl, Nh * U * sizeof(half));
        doff.age[p]   = slab_reserve(&dsl, cells * sizeof(float));
    }
    doff.shared_shown = slab_reserve(&dsl, frame_bytes);
    if (ctx->use_film) {
        doff.film_buf = slab_reserve(&dsl, (size_t)ctx->film_out_dim * sizeof(float));
    }

    /* Frame-live buffers (live across multiple phases) */
    doff.topk_idx = slab_reserve(&dsl, cells * AK_TOPK_CANDS * sizeof(uint16_t));
    doff.topk_rel = slab_reserve(&dsl, cells * AK_TOPK_CANDS * sizeof(half));
    doff.prev_rel = slab_reserve(&dsl, cells * sizeof(float));
    doff.feat_x   = slab_reserve(&dsl, cells * W_net * sizeof(half));

    /* Shared scratch arena: overlaid by 3 strictly disjoint single-stream phases (A, B, C) */
    size_t arena_base = align_up_sz(dsl.off, 256);

    /* Phase A (Stages 1..5): stats, enc0_out, enc2_out — all dead after Stage 5 cell_proj */
    SlabLayout sl_a = { arena_base, 256, dsl.overflow };
    doff.stats    = slab_reserve(&sl_a, cells * 3u * sizeof(float));
    doff.enc0_out = slab_reserve(&sl_a, cells * 8u * E0 * sizeof(half));
    doff.enc2_out = slab_reserve(&sl_a, cells * W_net * sizeof(half));

    /* Phase B (Stages 6..11): u_feat prefix + disjoint sub-arenas B1 (ConvNeXt), B2 (down/flow/gru), B3 (unet_up) */
    SlabLayout sl_b = { arena_base, 256, dsl.overflow };
    doff.u_feat = slab_reserve(&sl_b, Nh * U * sizeof(half));
    size_t b_sub_base = align_up_sz(sl_b.off, 256);

    SlabLayout sl_b1 = { b_sub_base, 256, sl_b.overflow };
    doff.blk_dw  = slab_reserve(&sl_b1, blk_c_max * sizeof(half));
    doff.blk_pw1 = slab_reserve(&sl_b1, blk_c_max * 2u * sizeof(half));

    SlabLayout sl_b2 = { b_sub_base, 256, sl_b.overflow };
    doff.u_pack    = slab_reserve(&sl_b2, Nh * 4u * W_net * sizeof(half));
    doff.u_in      = slab_reserve(&sl_b2, Nh * U * sizeof(half));
    doff.flow_mid  = slab_reserve(&sl_b2, Nh * FH * sizeof(half));
    doff.flow_raw  = slab_reserve(&sl_b2, Nh * 3u * sizeof(float));
    doff.u_warped  = slab_reserve(&sl_b2, Nh * U * sizeof(half));
    doff.gru_buf2u = slab_reserve(&sl_b2, Nh * 2u * U * sizeof(half));
    doff.gru_gates = slab_reserve(&sl_b2, Nh * 2u * U * sizeof(half));
    doff.gru_cand  = slab_reserve(&sl_b2, Nh * U * sizeof(half));

    SlabLayout sl_b3 = { b_sub_base, 256, sl_b.overflow };
    doff.u_up_lo = slab_reserve(&sl_b3, Nh * W_net * sizeof(half));

    size_t b_end = sl_b1.off;
    if (sl_b2.off > b_end) b_end = sl_b2.off;
    if (sl_b3.off > b_end) b_end = sl_b3.off;

    /* Phase C (Stages 12..15): heads, picker, colour MLP — strictly after post_blocks */
    SlabLayout sl_c = { arena_base, 256, dsl.overflow };
    doff.head_a   = slab_reserve(&sl_c, cells * HD * sizeof(half));
    if (ctx->use_rerank) {
        doff.head_b = slab_reserve(&sl_c, cells * HD * sizeof(half));
    }
    doff.err_mod  = slab_reserve(&sl_c, cells * 2u * sizeof(half));
    doff.keep_buf = slab_reserve(&sl_c, cells * sizeof(float));
    doff.hold_buf = slab_reserve(&sl_c, cells * sizeof(float));
    doff.fg_lab   = slab_reserve(&sl_c, cells * 3u * sizeof(float));
    doff.bg_lab   = slab_reserve(&sl_c, cells * 3u * sizeof(float));
    doff.colour_h = slab_reserve(&sl_c, cells * CH * sizeof(half));
    doff.d_lab    = slab_reserve(&sl_c, cells * 6u * sizeof(float));

    size_t arena_end = sl_a.off;
    if (b_end > arena_end) arena_end = b_end;
    if (sl_c.off > arena_end) arena_end = sl_c.off;
    dsl.off      = arena_end;
    dsl.overflow = dsl.overflow || sl_a.overflow || sl_b.overflow || sl_b1.overflow ||
                   sl_b2.overflow || sl_b3.overflow || sl_c.overflow;

    /* Pinned cacheable host slab layout (64B aligned) */
    SlabLayout hsl = { 0, 64, 0 };
    struct {
        size_t h_in[2];
        size_t h_out_glyph, h_out_fg, h_out_bg;
        size_t h_sync_glyph, h_sync_fg, h_sync_bg;
    } hoff;
    memset(&hoff, 0, sizeof(hoff));

    hoff.h_in[0]      = slab_reserve(&hsl, frame_bytes);
    hoff.h_in[1]      = slab_reserve(&hsl, frame_bytes);
    hoff.h_out_glyph  = slab_reserve(&hsl, cells * sizeof(int64_t));
    hoff.h_out_fg     = slab_reserve(&hsl, cells * 3u);
    hoff.h_out_bg     = slab_reserve(&hsl, cells * 3u);
    hoff.h_sync_glyph = slab_reserve(&hsl, cells * sizeof(int64_t));
    hoff.h_sync_fg    = slab_reserve(&hsl, cells * 3u);
    hoff.h_sync_bg    = slab_reserve(&hsl, cells * 3u);

    if (dsl.overflow || hsl.overflow || dsl.off == 0 || hsl.off == 0) {
        return ANITERM_ERR_OOM;
    }

    size_t d_bytes = align_up_sz(dsl.off, 256);
    size_t h_bytes = align_up_sz(hsl.off, 64);

    cudaError_t err = cudaMalloc(&ctx->ws.d_slab, d_bytes);
    if (err != cudaSuccess) {
        cudaGetLastError();
        free_workspace(ctx);
        return (err == cudaErrorMemoryAllocation) ? ANITERM_ERR_OOM : ANITERM_ERR_CUDA_RUNTIME;
    }
    ctx->ws.d_slab_bytes = d_bytes;

    /* Cacheable cudaHostAllocDefault (NEVER cudaHostAllocWriteCombined!) */
    err = cudaHostAlloc(&ctx->ws.h_slab, h_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        cudaGetLastError();
        free_workspace(ctx);
        return (err == cudaErrorMemoryAllocation) ? ANITERM_ERR_OOM : ANITERM_ERR_CUDA_RUNTIME;
    }
    ctx->ws.h_slab_bytes = h_bytes;
    ctx->ws.frame_bytes  = frame_bytes;
    memset(ctx->ws.h_slab, 0, h_bytes);

    /* Bind device workspace pointers */
    uint8_t *db = (uint8_t *)ctx->ws.d_slab;
    for (int p = 0; p < 2; p++) {
        ctx->ws.buf[p].img   = db + doff.img[p];
        ctx->ws.buf[p].glyph = (int64_t *)(db + doff.glyph[p]);
        ctx->ws.buf[p].fg    = db + doff.fg[p];
        ctx->ws.buf[p].bg    = db + doff.bg[p];
        ctx->ws.buf[p].state = (half  *)(db + doff.state[p]);
        ctx->ws.buf[p].age   = (float *)(db + doff.age[p]);
    }
    ctx->ws.shared_shown = db + doff.shared_shown;

    ctx->ws.topk_idx  = (uint16_t *)(db + doff.topk_idx);
    ctx->ws.topk_rel  = (half  *)(db + doff.topk_rel);
    ctx->ws.stats     = (float *)(db + doff.stats);
    ctx->ws.prev_rel  = (float *)(db + doff.prev_rel);
    ctx->ws.enc0_out  = (half  *)(db + doff.enc0_out);
    ctx->ws.enc2_out  = (half  *)(db + doff.enc2_out);
    ctx->ws.feat_x    = (half  *)(db + doff.feat_x);
    ctx->ws.blk_dw    = (half  *)(db + doff.blk_dw);
    ctx->ws.blk_pw1   = (half  *)(db + doff.blk_pw1);
    ctx->ws.u_pack    = (half  *)(db + doff.u_pack);
    ctx->ws.u_in      = (half  *)(db + doff.u_in);
    ctx->ws.flow_mid  = (half  *)(db + doff.flow_mid);
    ctx->ws.flow_raw  = (float *)(db + doff.flow_raw);
    ctx->ws.u_warped  = (half  *)(db + doff.u_warped);
    ctx->ws.gru_buf2u = (half  *)(db + doff.gru_buf2u);
    ctx->ws.gru_gates = (half  *)(db + doff.gru_gates);
    ctx->ws.gru_cand  = (half  *)(db + doff.gru_cand);
    ctx->ws.u_feat    = (half  *)(db + doff.u_feat);
    ctx->ws.u_up_lo   = (half  *)(db + doff.u_up_lo);
    ctx->ws.film_buf  = ctx->use_film ? (float *)(db + doff.film_buf) : nullptr;
    ctx->ws.head_a    = (half  *)(db + doff.head_a);
    ctx->ws.head_b    = ctx->use_rerank ? (half *)(db + doff.head_b) : nullptr;
    ctx->ws.err_mod   = (half  *)(db + doff.err_mod);
    ctx->ws.keep_buf  = (float *)(db + doff.keep_buf);
    ctx->ws.hold_buf  = (float *)(db + doff.hold_buf);
    ctx->ws.fg_lab    = (float *)(db + doff.fg_lab);
    ctx->ws.bg_lab    = (float *)(db + doff.bg_lab);
    ctx->ws.colour_h  = (half  *)(db + doff.colour_h);
    ctx->ws.d_lab     = (float *)(db + doff.d_lab);

    /* Bind pinned host workspace pointers */
    uint8_t *hb = (uint8_t *)ctx->ws.h_slab;
    ctx->ws.h_in[0]      = hb + hoff.h_in[0];
    ctx->ws.h_in[1]      = hb + hoff.h_in[1];
    ctx->ws.h_out_glyph  = (int64_t *)(hb + hoff.h_out_glyph);
    ctx->ws.h_out_fg     = hb + hoff.h_out_fg;
    ctx->ws.h_out_bg     = hb + hoff.h_out_bg;
    ctx->ws.h_sync_glyph = (int64_t *)(hb + hoff.h_sync_glyph);
    ctx->ws.h_sync_fg    = hb + hoff.h_sync_fg;
    ctx->ws.h_sync_bg    = hb + hoff.h_sync_bg;

    ctx->rows = rows;
    ctx->cols = cols;

    /* Zero device slab, initialize temporal glyphs = -1, upload d_params, run 1 warmup step */
    cudaStream_t s = ctx->stream;
    err = cudaMemsetAsync(ctx->ws.d_slab, 0, ctx->ws.d_slab_bytes, s);
    if (err == cudaSuccess) {
        unsigned int grid_init = (unsigned int)((cells + 255u) / 256u);
        init_temporal_state_kernel<<<grid_init, 256, 0, s>>>(ctx->ws.buf[0].glyph, ctx->ws.buf[0].age, (int)cells);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        unsigned int grid_init = (unsigned int)((cells + 255u) / 256u);
        init_temporal_state_kernel<<<grid_init, 256, 0, s>>>(ctx->ws.buf[1].glyph, ctx->ws.buf[1].age, (int)cells);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(ctx->d_params, ctx->h_params, sizeof(AnitermDevParams), cudaMemcpyHostToDevice, s);
    }
    if (err == cudaSuccess) {
        ctx->params_dirty = 0;
        err = record_step(ctx, 0);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(s);
    }
    if (err != cudaSuccess) {
        cudaGetLastError();
        free_workspace(ctx);
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    /* Capture ping-pong CUDA Graphs: phase 0 (0 -> 1) and phase 1 (1 -> 0) */
    err = capture_phase_graph(ctx, 0, &ctx->graph_exec[0]);
    if (err == cudaSuccess) {
        err = capture_phase_graph(ctx, 1, &ctx->graph_exec[1]);
    }
    if (err != cudaSuccess) {
        free_workspace(ctx);
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    ctx->phase = 0;
    ctx->fresh = 1;
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT int aniterm_cuda_get_input_slots(
    aniterm_cuda_ctx_t *ctx, void **slot0, void **slot1, size_t *frame_bytes) {
    if (!ctx || ctx->rows <= 0 || ctx->cols <= 0 || !ctx->ws.h_in[0] || !ctx->ws.h_in[1]) {
        return ANITERM_ERR_INVALID;
    }
    if (slot0) *slot0 = ctx->ws.h_in[0];
    if (slot1) *slot1 = ctx->ws.h_in[1];
    if (frame_bytes) *frame_bytes = ctx->ws.frame_bytes;
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT void aniterm_cuda_set_params(aniterm_cuda_ctx_t *ctx, float lam, float keep_bias) {
    if (!ctx || !ctx->h_params) return;
    float u_lam = log1pf(fmaxf(lam, 0.0f) / 0.05f);
    if (ctx->h_params->lam != lam || ctx->h_params->keep_bias != keep_bias || ctx->h_params->u_lam != u_lam) {
        ctx->h_params->lam       = lam;
        ctx->h_params->u_lam     = u_lam;
        ctx->h_params->keep_bias = keep_bias;
        ctx->h_params->_pad      = 0;
        ctx->params_dirty        = 1;
    }
}

extern "C" ANITERM_EXPORT void aniterm_cuda_reset(aniterm_cuda_ctx_t *ctx) {
    if (!ctx) return;
    if (cudaSetDevice(ctx->device_id) == cudaSuccess && ctx->stream) {
        (void)cudaStreamSynchronize(ctx->stream);
    } else {
        cudaGetLastError();
    }
    ctx->phase = 0;
    ctx->fresh = 1;
}

extern "C" ANITERM_EXPORT int aniterm_cuda_render_slot(
    aniterm_cuda_ctx_t *ctx, int slot,
    int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg) {
    if (!ctx || (slot != 0 && slot != 1) || !out_glyph || !out_fg || !out_bg) {
        return ANITERM_ERR_INVALID;
    }
    if (ctx->rows <= 0 || ctx->cols <= 0 ||
        !ctx->ws.d_slab || !ctx->ws.h_slab ||
        !ctx->graph_exec[0] || !ctx->graph_exec[1]) {
        return ANITERM_ERR_INVALID;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    const int src = ctx->phase;
    const int dst = src ^ 1;
    cudaStream_t s = ctx->stream;
    const size_t cells = (size_t)ctx->rows * (size_t)ctx->cols;
    const size_t Nh = (size_t)((ctx->rows + 1) / 2) * (size_t)((ctx->cols + 1) / 2);

    cudaError_t err = cudaSuccess;
    if (ctx->params_dirty) {
        err = cudaMemcpyAsync(ctx->d_params, ctx->h_params, sizeof(AnitermDevParams), cudaMemcpyHostToDevice, s);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return ANITERM_ERR_CUDA_RUNTIME;
        }
        ctx->params_dirty = 0;
    }

    err = cudaMemcpyAsync(ctx->ws.buf[dst].img, ctx->ws.h_in[slot], ctx->ws.frame_bytes, cudaMemcpyHostToDevice, s);
    if (err == cudaSuccess && ctx->fresh) {
        err = cudaMemcpyAsync(ctx->ws.buf[src].img, ctx->ws.buf[dst].img, ctx->ws.frame_bytes, cudaMemcpyDeviceToDevice, s);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(ctx->ws.shared_shown, ctx->ws.buf[dst].img, ctx->ws.frame_bytes, cudaMemcpyDeviceToDevice, s);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(ctx->ws.buf[src].glyph, 0xFF, cells * sizeof(int64_t), s);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(ctx->ws.buf[src].fg, 0, cells * 3u, s);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(ctx->ws.buf[src].bg, 0, cells * 3u, s);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(ctx->ws.buf[src].state, 0, Nh * (size_t)ctx->unet_width * sizeof(half), s);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(ctx->ws.buf[src].age, 0, cells * sizeof(float), s);
    }
    if (err == cudaSuccess) {
        err = cudaGraphLaunch(ctx->graph_exec[src], s);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(s);
    }
    if (err != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    memcpy(out_glyph, ctx->ws.h_out_glyph, cells * sizeof(int64_t));
    memcpy(out_fg,    ctx->ws.h_out_fg,    cells * 3u);
    memcpy(out_bg,    ctx->ws.h_out_bg,    cells * 3u);

    ctx->fresh = 0;
    ctx->phase = dst;
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT int aniterm_cuda_render_host(
    aniterm_cuda_ctx_t *ctx, const uint8_t *rgb,
    int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg) {
    if (!ctx || !rgb || !out_glyph || !out_fg || !out_bg) {
        return ANITERM_ERR_INVALID;
    }
    if (ctx->rows <= 0 || ctx->cols <= 0 || !ctx->ws.h_in[0]) {
        return ANITERM_ERR_INVALID;
    }
    memcpy(ctx->ws.h_in[0], rgb, ctx->ws.frame_bytes);
    return aniterm_cuda_render_slot(ctx, 0, out_glyph, out_fg, out_bg);
}

extern "C" ANITERM_EXPORT int aniterm_cuda_sync_shown(
    aniterm_cuda_ctx_t *ctx,
    const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
    int rows, int cols) {
    if (!ctx || !ctx->ws.d_slab || !ctx->ws.h_slab || ctx->fresh || rows != ctx->rows || cols != ctx->cols) {
        return ANITERM_OK;
    }
    if (!glyph || !fg || !bg) {
        return ANITERM_ERR_INVALID;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    cudaStream_t s = ctx->stream;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }

    const size_t cells = (size_t)rows * (size_t)cols;
    const int H = rows * AK_CELL_H;
    const int W_px = cols * AK_CELL_W;
    const int cur_phase = ctx->phase;

    memcpy(ctx->ws.h_sync_glyph, glyph, cells * sizeof(int64_t));
    memcpy(ctx->ws.h_sync_fg,    fg,    cells * 3u);
    memcpy(ctx->ws.h_sync_bg,    bg,    cells * 3u);

    cudaError_t err = cudaMemcpyAsync(ctx->ws.buf[cur_phase].glyph, ctx->ws.h_sync_glyph,
                                      cells * sizeof(int64_t), cudaMemcpyHostToDevice, s);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(ctx->ws.buf[cur_phase].fg, ctx->ws.h_sync_fg,
                              cells * 3u, cudaMemcpyHostToDevice, s);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(ctx->ws.buf[cur_phase].bg, ctx->ws.h_sync_bg,
                              cells * 3u, cudaMemcpyHostToDevice, s);
    if (err == cudaSuccess) {
        unsigned int grid = (unsigned int)((cells + AK_PICK_WARPS - 1) / AK_PICK_WARPS);
        render_shown_kernel<<<grid, 256, 0, s>>>(
            ctx->ws.buf[cur_phase].glyph, ctx->ws.buf[cur_phase].fg, ctx->ws.buf[cur_phase].bg,
            ctx->d_masks_fp32, ctx->ws.shared_shown, ctx->n_glyphs, (int)cells, H, W_px);
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) {
        cudaGetLastError();
        return ANITERM_ERR_CUDA_RUNTIME;
    }
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT int aniterm_cuda_get_info(
    const aniterm_cuda_ctx_t *ctx, aniterm_infer_info_t *out_info) {
    if (!ctx || !out_info) return ANITERM_ERR_INVALID;
    memset(out_info, 0, sizeof(*out_info));
    out_info->version    = 3;
    out_info->width      = ctx->width;
    out_info->unet_width = ctx->unet_width;
    out_info->depth      = ctx->pre_depth + ctx->post_depth;
    out_info->n_glyphs   = ctx->n_glyphs;
    out_info->use_rerank = ctx->use_rerank;
    out_info->use_film   = ctx->use_film;
    out_info->has_tc     = ctx->has_tc;
    out_info->rows       = ctx->rows;
    out_info->cols       = ctx->cols;
    out_info->vram_bytes = ctx->weights_vram_bytes
                         + (ctx->d_params ? sizeof(AnitermDevParams) : 0u)
                         + ctx->ws.d_slab_bytes;
    snprintf(out_info->backend, sizeof(out_info->backend), "%s",
             ctx->has_tc ? "cuda-wmma" : "cuda-simt");
    return ANITERM_OK;
}

extern "C" ANITERM_EXPORT int aniterm_cuda_get_masks(
    const aniterm_cuda_ctx_t *ctx, float *out_masks_f32) {
    if (!ctx || !out_masks_f32 || !ctx->h_masks_f32) return ANITERM_ERR_INVALID;
    memcpy(out_masks_f32, ctx->h_masks_f32, (size_t)ctx->n_glyphs * AK_PIXELS * sizeof(float));
    return ANITERM_OK;
}
