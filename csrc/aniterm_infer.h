/* Unified C ABI for zero-PyTorch native GlyphNetV3 inference (CPU/Accelerate + CUDA).
 * Shared by csrc/infer_cpu.c, csrc/infer_cuda.cu, and Python ctypes wrapper aniterm/infer.py.
 */
#ifndef ANITERM_INFER_H
#define ANITERM_INFER_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define ANITERM_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define ANITERM_EXPORT __attribute__((visibility("default")))
#else
#define ANITERM_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define ANITERM_OK                  0
#define ANITERM_ERR_INVALID        -1
#define ANITERM_ERR_OOM            -2
#define ANITERM_ERR_IO             -3
#define ANITERM_ERR_FORMAT         -4
#define ANITERM_ERR_NO_CUDA        -5
#define ANITERM_ERR_CUDA_RUNTIME   -6
#define ANITERM_ERR_UNSUPPORTED    -7

typedef struct {
    int version;       /* 3 */
    int width;         /* e.g. 64 */
    int unet_width;    /* e.g. 96 */
    int depth;         /* pre_d + post_d */
    int n_glyphs;      /* active glyph count (after subsetting) */
    int use_rerank;    /* 1 for v3.2, 0 for vq1024 */
    int use_film;      /* 1 if film_lambda present */
    int has_tc;        /* 1 if CUDA Tensor Cores active (0 on CPU/SIMT) */
    int rows;          /* current configured grid rows (0 if uninitialized) */
    int cols;          /* current configured grid cols */
    size_t vram_bytes; /* total GPU allocation (0 on CPU) */
    char backend[64];  /* e.g. "cuda-wmma", "cuda-simt", "cpu-avx2", "cpu-accelerate", "cpu-neon", "cpu-scalar" */
} aniterm_infer_info_t;

typedef struct {
    int available;     /* 1 if usable NVIDIA GPU found */
    int device_count;
    int major;
    int minor;
    int has_tc;        /* 1 if Tensor Cores available (safe for WMMA) */
    int driver_ver;
    int runtime_ver;
    size_t total_vram;
    char name[256];
} aniterm_cuda_probe_t;

/* ---- CPU / Accelerate native inference engine (exported from _core) ---- */
typedef struct aniterm_cpu_ctx aniterm_cpu_ctx_t;

ANITERM_EXPORT aniterm_cpu_ctx_t *aniterm_cpu_create(
    const char *safetensors_path,
    const int32_t *glyph_subset, int n_subset,
    float lam, float keep_bias,
    int n_threads, int *out_err);

ANITERM_EXPORT void aniterm_cpu_destroy(aniterm_cpu_ctx_t *ctx);
ANITERM_EXPORT int  aniterm_cpu_resize(aniterm_cpu_ctx_t *ctx, int rows, int cols);
ANITERM_EXPORT int  aniterm_cpu_get_input_slots(aniterm_cpu_ctx_t *ctx, void **slot0, void **slot1, size_t *frame_bytes);
ANITERM_EXPORT void aniterm_cpu_set_params(aniterm_cpu_ctx_t *ctx, float lam, float keep_bias);
ANITERM_EXPORT void aniterm_cpu_reset(aniterm_cpu_ctx_t *ctx);
ANITERM_EXPORT int  aniterm_cpu_render_slot(aniterm_cpu_ctx_t *ctx, int slot, int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg);
ANITERM_EXPORT int  aniterm_cpu_render_host(aniterm_cpu_ctx_t *ctx, const uint8_t *rgb, int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg);
ANITERM_EXPORT int  aniterm_cpu_sync_shown(aniterm_cpu_ctx_t *ctx, const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, int rows, int cols);
ANITERM_EXPORT int  aniterm_cpu_get_info(const aniterm_cpu_ctx_t *ctx, aniterm_infer_info_t *out_info);
ANITERM_EXPORT int  aniterm_cpu_get_masks(const aniterm_cpu_ctx_t *ctx, float *out_masks_f32);

/* ---- CUDA native inference engine (exported from _infer_cuda) ---- */
typedef struct aniterm_cuda_ctx aniterm_cuda_ctx_t;

ANITERM_EXPORT int aniterm_cuda_probe(int device_id, aniterm_cuda_probe_t *out_probe);

ANITERM_EXPORT aniterm_cuda_ctx_t *aniterm_cuda_create(
    const char *safetensors_path, int device_id,
    const int32_t *glyph_subset, int n_subset,
    float lam, float keep_bias, int *out_err);

ANITERM_EXPORT void aniterm_cuda_destroy(aniterm_cuda_ctx_t *ctx);
ANITERM_EXPORT int  aniterm_cuda_resize(aniterm_cuda_ctx_t *ctx, int rows, int cols);
ANITERM_EXPORT int  aniterm_cuda_get_input_slots(aniterm_cuda_ctx_t *ctx, void **slot0, void **slot1, size_t *frame_bytes);
ANITERM_EXPORT void aniterm_cuda_set_params(aniterm_cuda_ctx_t *ctx, float lam, float keep_bias);
ANITERM_EXPORT void aniterm_cuda_reset(aniterm_cuda_ctx_t *ctx);
ANITERM_EXPORT int  aniterm_cuda_render_slot(aniterm_cuda_ctx_t *ctx, int slot, int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg);
ANITERM_EXPORT int  aniterm_cuda_render_host(aniterm_cuda_ctx_t *ctx, const uint8_t *rgb, int64_t *out_glyph, uint8_t *out_fg, uint8_t *out_bg);
ANITERM_EXPORT int  aniterm_cuda_sync_shown(aniterm_cuda_ctx_t *ctx, const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, int rows, int cols);
ANITERM_EXPORT int  aniterm_cuda_get_info(const aniterm_cuda_ctx_t *ctx, aniterm_infer_info_t *out_info);
ANITERM_EXPORT int  aniterm_cuda_get_masks(const aniterm_cuda_ctx_t *ctx, float *out_masks_f32);

#ifdef __cplusplus
}
#endif

#endif /* ANITERM_INFER_H */
