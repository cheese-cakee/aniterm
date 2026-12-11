/* Header-only zero-dependency C11/C++ .safetensors loader, FP32 BatchNorm folder,
 * and zero-retrain glyph-tier subsetter for GlyphNetV3 (v3.2 reranker + vq1024 spatial-head + optional FiLM).
 *
 * Strictly validates:
 * - Regular file size >= 8, 0 < header_len <= 1 MiB, header_len <= file_size - 8
 * - RFC-8259 string/escape lexing, bounded nesting depth <= 32, trailing whitespace, duplicate-key rejection
 * - Overflow-checked numel * elem_bytes, I64 & 0-D scalar shapes ([]), sorted [0..data_len] exact contiguity
 * - memcpy-safe unaligned reads (never casts raw file bytes directly to float*)
 */
#ifndef ANITERM_SAFETENSORS_V3_H
#define ANITERM_SAFETENSORS_V3_H

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#define ANITERM_V3_MAX_PRE_BLOCKS   4
#define ANITERM_V3_MAX_UNET_BLOCKS  8
#define ANITERM_V3_MAX_POST_BLOCKS  4
#define ANITERM_V3_MAX_GLYPHS       1024
#define ANITERM_V3_CELL_H           12
#define ANITERM_V3_CELL_W           6
#define ANITERM_V3_PIXELS           72
#define ANITERM_V3_KEEP_MAX         6.0f
#define ANITERM_V3_BN_EPS           1e-5f
#define ANITERM_ST_MAX_HEADER       (1u << 20)
#define ANITERM_ST_MAX_TENSORS      256

typedef struct {
    char     name[96];
    int      dtype;     /* 1=F32, 2=F16, 3=BF16, 4=I64, 5=I32, 6=U8 */
    int      ndim;
    int64_t  shape[8];
    uint64_t off_begin;
    uint64_t off_end;
} aniterm_st_tensor_t;

typedef struct {
    uint8_t *file_buf;
    size_t   file_size;
    size_t   data_base;
    size_t   data_len;
    int      n_tensors;
    aniterm_st_tensor_t tensors[ANITERM_ST_MAX_TENSORS];
} aniterm_st_file_t;

/* Packed GlyphNetV3 weights in FP32 OHWI (1x1/dense) & HWc (depthwise), BN already folded in FP32. */
typedef struct {
    float *dw_w;    /* [25, C] HWc */
    float *dw_b;    /* [C] folded BN bias */
    float *pw1_w;   /* [2*C, C] */
    float *pw1_b;   /* [2*C] */
    float *pw2_w;   /* [C, 2*C] */
    float *pw2_b;   /* [C] */
    float *gamma;   /* [C] LayerScale */
    int    c;
} aniterm_v3_block_t;

typedef struct {
    int width;
    int unet_width;
    int flow_hidden;
    int pre_depth;
    int unet_depth;
    int post_depth;
    int n_glyphs;
    int use_rerank;
    int rerank_dim;
    int basis_dim;
    int use_film;
    int film_hidden;
    int colour_hidden;
    float prior_scale;
    float colour_scale[6];

    /* Stem & U-Net (OHWI row-major: [Co, kh*kw*Ci]) */
    float *enc0_w, *enc0_b;           /* [enc0_co, 3*3*9=81], [enc0_co] */
    int    enc0_co;
    float *enc2_w, *enc2_b;           /* [width, 4*2*enc0_co], [width] */
    float *cell_proj_w, *cell_proj_b; /* [width, width+6], [width] */
    float *unet_down_w, *unet_down_b; /* [unet_width, 2*2*width], [unet_width] */
    float *unet_up_w, *unet_up_b;     /* [width, unet_width], [width] */

    /* Flow2x & DWConvGRU */
    float *flow0_w, *flow0_b;         /* [flow_hidden, 3*3*unet_width], [flow_hidden] */
    float *flow2_w, *flow2_b;         /* [3, 3*3*flow_hidden], [3] */
    float *gru_dw_gates_w, *gru_dw_gates_b; /* [9, 2*unet_width] HWc, [2*unet_width] */
    float *gru_pw_gates_w, *gru_pw_gates_b; /* [2*unet_width, 2*unet_width], [2*unet_width] */
    float *gru_dw_cand_w,  *gru_dw_cand_b;  /* [9, 2*unet_width] HWc, [2*unet_width] */
    float *gru_pw_cand_w,  *gru_pw_cand_b;  /* [unet_width, 2*unet_width], [unet_width] */

    /* ConvNeXtV2 blocks */
    aniterm_v3_block_t pre[ANITERM_V3_MAX_PRE_BLOCKS];
    aniterm_v3_block_t unet[ANITERM_V3_MAX_UNET_BLOCKS];
    aniterm_v3_block_t post[ANITERM_V3_MAX_POST_BLOCKS];

    /* Optional FiLM lambda MLP */
    float *film0_w, *film0_b;         /* [film_hidden, 1], [film_hidden] */
    float *film2_w, *film2_b;         /* [2*total_block_w, film_hidden], [2*total_block_w] */
    int    film_out_dim;

    /* Heads */
    float *err_mod_w, *err_mod_b;     /* [2, width], [2] */
    float *keep_w,    *keep_b;        /* [1, width], [1] */
    float *hold_w,    *hold_b;        /* [1, width], [1] */
    float *colour0_w, *colour0_b;     /* [colour_hidden, width+6], [colour_hidden] */
    float *colour2_w, *colour2_b;     /* [6, colour_hidden], [6] */

    /* Reranker (use_rerank=1) or spatial-basis head (use_rerank=0) */
    float *rerank_cell_w, *rerank_cell_b; /* [rerank_dim, width], [rerank_dim] */
    float *rerank_out_w,  *rerank_out_b;  /* [rerank_dim, width], [rerank_dim] */
    float *cand_h;                        /* [n_glyphs, rerank_dim] */
    float *w_rel, *w_inv, *w_prev;        /* [rerank_dim] */
    float *spatial_head_w, *spatial_head_b; /* [basis_dim, width], [basis_dim] */
    float *mask_basis_t;                  /* [n_glyphs, basis_dim] (transposed from [basis_dim, G]) */

    /* Glyph masks & exact Oklab 2x2 least-squares tables (post-subsetting) */
    float *masks;           /* [n_glyphs, 72] */
    float *masks_hat_c;     /* [n_glyphs, 72] unit-norm centered masks (0 if det <= 1e-6) */
    float *ok_a, *ok_b, *ok_c, *ok_inv_det; /* [n_glyphs] */
    float *w_fg, *w_bg;     /* [n_glyphs] least-squares recovery weights for centered dot product */

    /* Owned allocation list (freed on aniterm_v3_weights_free) */
    void **allocs;
    int    n_allocs;
    int    cap_allocs;
} aniterm_v3_weights_t;

/* ---- Internal helpers ---- */

static inline uint16_t aniterm_st_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t q = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 0x0400u) { q = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
}

static inline float aniterm_st_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static inline float aniterm_st_bf16_to_f32(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static inline void *aniterm_v3_alloc(aniterm_v3_weights_t *w, size_t nbytes) {
    size_t sz = nbytes ? nbytes : 64;
    void *p = calloc(1, sz);
    if (!p) return NULL;
    if (w->n_allocs == w->cap_allocs) {
        int ncap = w->cap_allocs ? w->cap_allocs * 2 : 128;
        void **na = (void **)realloc(w->allocs, (size_t)ncap * sizeof(void *));
        if (!na) { free(p); return NULL; }
        w->allocs = na;
        w->cap_allocs = ncap;
    }
    w->allocs[w->n_allocs++] = p;
    return p;
}

static inline void aniterm_v3_weights_free(aniterm_v3_weights_t *w) {
    if (!w) return;
    for (int i = 0; i < w->n_allocs; i++) free(w->allocs[i]);
    free(w->allocs);
    memset(w, 0, sizeof(*w));
}

/* ---- Strict bounded-depth RFC-8259 JSON lexer for .safetensors header ---- */

typedef struct {
    const char *p;
    const char *end;
    int depth;
} aniterm_json_t;

static inline void aniterm_j_ws(aniterm_json_t *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}

static inline int aniterm_j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        unsigned char c = (unsigned char)p[k];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t)(c - 'A' + 10);
        else return -1;
        v = (v << 4) | d;
    }
    *out = v;
    return 0;
}

static inline void aniterm_j_push(char *out, size_t cap, size_t *n, unsigned char b) {
    if (out && *n + 1 < cap) out[*n] = (char)b;
    (*n)++;
}

static inline int aniterm_j_str(aniterm_json_t *j, char *out, size_t cap) {
    aniterm_j_ws(j);
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++;
    size_t n = 0;
    while (j->p < j->end) {
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') {
            if (out && cap) out[n < cap ? n : cap - 1] = '\0';
            return 0;
        }
        if (c < 0x20) return -1;
        if (c == '\\') {
            if (j->p >= j->end) return -1;
            char e = *j->p++;
            switch (e) {
                case '"': case '\\': case '/': aniterm_j_push(out, cap, &n, (unsigned char)e); continue;
                case 'b': aniterm_j_push(out, cap, &n, '\b'); continue;
                case 'f': aniterm_j_push(out, cap, &n, '\f'); continue;
                case 'n': aniterm_j_push(out, cap, &n, '\n'); continue;
                case 'r': aniterm_j_push(out, cap, &n, '\r'); continue;
                case 't': aniterm_j_push(out, cap, &n, '\t'); continue;
                case 'u': {
                    uint32_t cp = 0;
                    if (j->end - j->p < 4 || aniterm_j_hex4(j->p, &cp) != 0) return -1;
                    j->p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        uint32_t lo = 0;
                        if (j->end - j->p < 6 || j->p[0] != '\\' || j->p[1] != 'u' ||
                            aniterm_j_hex4(j->p + 2, &lo) != 0 || lo < 0xDC00u || lo > 0xDFFFu) return -1;
                        j->p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return -1;
                    }
                    if (cp < 0x80u) {
                        aniterm_j_push(out, cap, &n, (unsigned char)cp);
                    } else if (cp < 0x800u) {
                        aniterm_j_push(out, cap, &n, (unsigned char)(0xC0u | (cp >> 6)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | (cp & 0x3Fu)));
                    } else if (cp < 0x10000u) {
                        aniterm_j_push(out, cap, &n, (unsigned char)(0xE0u | (cp >> 12)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        aniterm_j_push(out, cap, &n, (unsigned char)(0xF0u | (cp >> 18)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | ((cp >> 12) & 0x3Fu)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        aniterm_j_push(out, cap, &n, (unsigned char)(0x80u | (cp & 0x3Fu)));
                    }
                    continue;
                }
                default: return -1;
            }
        }
        aniterm_j_push(out, cap, &n, c);
    }
    return -1;
}

static inline int aniterm_j_u64(aniterm_json_t *j, uint64_t *out) {
    aniterm_j_ws(j);
    if (j->p >= j->end || !isdigit((unsigned char)*j->p)) return -1;
    if (*j->p == '0' && (j->p + 1 < j->end) && isdigit((unsigned char)j->p[1])) return -1;
    uint64_t v = 0;
    while (j->p < j->end && isdigit((unsigned char)*j->p)) {
        uint64_t d = (uint64_t)(*j->p++ - '0');
        if (v > (UINT64_MAX - d) / 10u) return -1;
        v = v * 10u + d;
    }
    *out = v;
    return 0;
}

static inline int aniterm_j_skip(aniterm_json_t *j) {
    aniterm_j_ws(j);
    if (j->p >= j->end) return -1;
    if (++j->depth > 32) return -1;
    char c = *j->p;
    int rc = 0;
    if (c == '"') {
        rc = aniterm_j_str(j, NULL, 0);
    } else if (c == '{') {
        j->p++;
        aniterm_j_ws(j);
        if (j->p < j->end && *j->p == '}') { j->p++; }
        else {
            for (;;) {
                if (aniterm_j_str(j, NULL, 0) != 0) { rc = -1; break; }
                aniterm_j_ws(j);
                if (j->p >= j->end || *j->p != ':') { rc = -1; break; }
                j->p++;
                if (aniterm_j_skip(j) != 0) { rc = -1; break; }
                aniterm_j_ws(j);
                if (j->p < j->end && *j->p == ',') { j->p++; continue; }
                if (j->p < j->end && *j->p == '}') { j->p++; break; }
                rc = -1; break;
            }
        }
    } else if (c == '[') {
        j->p++;
        aniterm_j_ws(j);
        if (j->p < j->end && *j->p == ']') { j->p++; }
        else {
            for (;;) {
                if (aniterm_j_skip(j) != 0) { rc = -1; break; }
                aniterm_j_ws(j);
                if (j->p < j->end && *j->p == ',') { j->p++; continue; }
                if (j->p < j->end && *j->p == ']') { j->p++; break; }
                rc = -1; break;
            }
        }
    } else if (c == 't' && j->end - j->p >= 4 && memcmp(j->p, "true", 4) == 0) {
        j->p += 4;
    } else if (c == 'f' && j->end - j->p >= 5 && memcmp(j->p, "false", 5) == 0) {
        j->p += 5;
    } else if (c == 'n' && j->end - j->p >= 4 && memcmp(j->p, "null", 4) == 0) {
        j->p += 4;
    } else if (c == '-' || isdigit((unsigned char)c)) {
        if (*j->p == '-') j->p++;
        if (j->p >= j->end || !isdigit((unsigned char)*j->p)) { rc = -1; }
        else {
            if (*j->p == '0' && (j->p + 1 < j->end) && isdigit((unsigned char)j->p[1])) rc = -1;
            while (rc == 0 && j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
            if (j->p < j->end && *j->p == '.') {
                j->p++;
                if (j->p >= j->end || !isdigit((unsigned char)*j->p)) rc = -1;
                while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
            }
            if (rc == 0 && j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
                j->p++;
                if (j->p < j->end && (*j->p == '+' || *j->p == '-')) j->p++;
                if (j->p >= j->end || !isdigit((unsigned char)*j->p)) rc = -1;
                while (j->p < j->end && isdigit((unsigned char)*j->p)) j->p++;
            }
        }
    } else {
        rc = -1;
    }
    j->depth--;
    return rc;
}

static inline size_t aniterm_st_dtype_bytes(int dt) {
    switch (dt) {
        case 1: return 4; /* F32 */
        case 2: return 2; /* F16 */
        case 3: return 2; /* BF16 */
        case 4: return 8; /* I64 */
        case 5: return 4; /* I32 */
        case 6: return 1; /* U8 */
        default: return 0;
    }
}

static inline int aniterm_st_span_cmp(const void *a, const void *b) {
    const uint64_t *sa = (const uint64_t *)a;
    const uint64_t *sb = (const uint64_t *)b;
    if (sa[0] < sb[0]) return -1;
    if (sa[0] > sb[0]) return 1;
    if (sa[1] < sb[1]) return -1;
    if (sa[1] > sb[1]) return 1;
    return 0;
}

static inline void aniterm_st_close(aniterm_st_file_t *sf) {
    if (!sf) return;
    free(sf->file_buf);
    memset(sf, 0, sizeof(*sf));
}

static inline int aniterm_j_parse_metadata(aniterm_json_t *j) {
    aniterm_j_ws(j);
    if (j->p >= j->end || *j->p != '{') return -1;
    j->p++;
    aniterm_j_ws(j);
    if (j->p < j->end && *j->p == '}') { j->p++; return 0; }
    char seen_keys[128][96];
    int n_keys = 0;
    for (;;) {
        char mkey[96];
        if (aniterm_j_str(j, mkey, sizeof(mkey)) != 0) return -1;
        for (int k = 0; k < n_keys; k++) {
            if (strcmp(seen_keys[k], mkey) == 0) return -1;
        }
        if (n_keys < 128) snprintf(seen_keys[n_keys++], sizeof(seen_keys[0]), "%s", mkey);
        aniterm_j_ws(j);
        if (j->p >= j->end || *j->p != ':') return -1;
        j->p++;
        /* Safetensors spec: __metadata__ values must be JSON strings */
        if (aniterm_j_str(j, NULL, 0) != 0) return -1;
        aniterm_j_ws(j);
        if (j->p < j->end && *j->p == ',') { j->p++; continue; }
        if (j->p < j->end && *j->p == '}') { j->p++; return 0; }
        return -1;
    }
}

static inline FILE *aniterm_st_fopen_utf8(const char *path) {
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (wlen <= 0) return NULL;
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wpath) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wpath, wlen) <= 0) {
        free(wpath);
        return NULL;
    }
    FILE *fp = _wfopen(wpath, L"rb");
    free(wpath);
    return fp;
#else
    return fopen(path, "rb");
#endif
}

static inline int aniterm_st_open(const char *path, aniterm_st_file_t *sf) {
    memset(sf, 0, sizeof(*sf));
    if (!path || !path[0]) return -1;
    FILE *fp = aniterm_st_fopen_utf8(path);
    if (!fp) return -3;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -3; }
    long fsz_l = ftell(fp);
    if (fsz_l < 8) { fclose(fp); return -4; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -3; }
    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return -2; }
    if (fread(buf, 1, fsz, fp) != fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);

    /* Reject ZIP / legacy .pt files immediately with format error */
    if (buf[0] == 'P' && buf[1] == 'K' && buf[2] == 3 && buf[3] == 4) {
        free(buf);
        return -4;
    }

    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= ((uint64_t)buf[i]) << (8 * i);
    if (hlen == 0 || hlen > ANITERM_ST_MAX_HEADER || hlen > (uint64_t)(fsz - 8)) {
        free(buf);
        return -4;
    }
    sf->file_buf = buf;
    sf->file_size = fsz;
    sf->data_base = 8 + (size_t)hlen;
    sf->data_len = fsz - sf->data_base;

    aniterm_json_t j = { (const char *)(buf + 8), (const char *)(buf + 8 + (size_t)hlen), 0 };
    aniterm_j_ws(&j);
    if (j.p >= j.end || *j.p != '{') { aniterm_st_close(sf); return -4; }
    j.p++;
    aniterm_j_ws(&j);

    int saw_meta = 0;
    if (j.p < j.end && *j.p == '}') {
        j.p++;
    } else {
        for (;;) {
            char key[96];
            if (aniterm_j_str(&j, key, sizeof(key)) != 0) { aniterm_st_close(sf); return -4; }
            aniterm_j_ws(&j);
            if (j.p >= j.end || *j.p != ':') { aniterm_st_close(sf); return -4; }
            j.p++;
            if (strcmp(key, "__metadata__") == 0) {
                if (saw_meta) { aniterm_st_close(sf); return -4; }
                saw_meta = 1;
                if (aniterm_j_parse_metadata(&j) != 0) { aniterm_st_close(sf); return -4; }
            } else {
                if (sf->n_tensors >= ANITERM_ST_MAX_TENSORS) { aniterm_st_close(sf); return -4; }
                for (int k = 0; k < sf->n_tensors; k++) {
                    if (strcmp(sf->tensors[k].name, key) == 0) { aniterm_st_close(sf); return -4; }
                }
                aniterm_st_tensor_t *t = &sf->tensors[sf->n_tensors];
                memset(t, 0, sizeof(*t));
                snprintf(t->name, sizeof(t->name), "%s", key);

                aniterm_j_ws(&j);
                if (j.p >= j.end || *j.p != '{') { aniterm_st_close(sf); return -4; }
                j.p++;
                int has_dt = 0, has_sh = 0, has_off = 0;
                for (;;) {
                    char fkey[32];
                    if (aniterm_j_str(&j, fkey, sizeof(fkey)) != 0) { aniterm_st_close(sf); return -4; }
                    aniterm_j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { aniterm_st_close(sf); return -4; }
                    j.p++;
                    if (strcmp(fkey, "dtype") == 0) {
                        if (has_dt) { aniterm_st_close(sf); return -4; }
                        char dts[16];
                        if (aniterm_j_str(&j, dts, sizeof(dts)) != 0) { aniterm_st_close(sf); return -4; }
                        if (strcmp(dts, "F32") == 0) t->dtype = 1;
                        else if (strcmp(dts, "F16") == 0) t->dtype = 2;
                        else if (strcmp(dts, "BF16") == 0) t->dtype = 3;
                        else if (strcmp(dts, "I64") == 0) t->dtype = 4;
                        else if (strcmp(dts, "I32") == 0) t->dtype = 5;
                        else if (strcmp(dts, "U8") == 0) t->dtype = 6;
                        else { aniterm_st_close(sf); return -4; }
                        has_dt = 1;
                    } else if (strcmp(fkey, "shape") == 0) {
                        if (has_sh) { aniterm_st_close(sf); return -4; }
                        aniterm_j_ws(&j);
                        if (j.p >= j.end || *j.p != '[') { aniterm_st_close(sf); return -4; }
                        j.p++;
                        aniterm_j_ws(&j);
                        t->ndim = 0;
                        if (j.p < j.end && *j.p == ']') { j.p++; }
                        else {
                            for (;;) {
                                if (t->ndim >= 8) { aniterm_st_close(sf); return -4; }
                                uint64_t dv = 0;
                                if (aniterm_j_u64(&j, &dv) != 0 || dv > INT32_MAX) { aniterm_st_close(sf); return -4; }
                                t->shape[t->ndim++] = (int64_t)dv;
                                aniterm_j_ws(&j);
                                if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                                if (j.p < j.end && *j.p == ']') { j.p++; break; }
                                aniterm_st_close(sf); return -4;
                            }
                        }
                        has_sh = 1;
                    } else if (strcmp(fkey, "data_offsets") == 0) {
                        if (has_off) { aniterm_st_close(sf); return -4; }
                        aniterm_j_ws(&j);
                        if (j.p >= j.end || *j.p != '[') { aniterm_st_close(sf); return -4; }
                        j.p++;
                        if (aniterm_j_u64(&j, &t->off_begin) != 0) { aniterm_st_close(sf); return -4; }
                        aniterm_j_ws(&j);
                        if (j.p >= j.end || *j.p != ',') { aniterm_st_close(sf); return -4; }
                        j.p++;
                        if (aniterm_j_u64(&j, &t->off_end) != 0) { aniterm_st_close(sf); return -4; }
                        aniterm_j_ws(&j);
                        if (j.p >= j.end || *j.p != ']') { aniterm_st_close(sf); return -4; }
                        j.p++;
                        has_off = 1;
                    } else {
                        if (aniterm_j_skip(&j) != 0) { aniterm_st_close(sf); return -4; }
                    }
                    aniterm_j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    aniterm_st_close(sf); return -4;
                }
                if (!has_dt || !has_sh || !has_off) { aniterm_st_close(sf); return -4; }

                /* Overflow-safe numel * elem_bytes check (0-D shape=[] -> numel=1) */
                uint64_t numel = 1;
                for (int d = 0; d < t->ndim; d++) {
                    uint64_t dim = (uint64_t)t->shape[d];
                    if (dim != 0 && numel > UINT64_MAX / dim) { aniterm_st_close(sf); return -4; }
                    numel *= dim;
                }
                uint64_t eb = (uint64_t)aniterm_st_dtype_bytes(t->dtype);
                if (eb == 0 || (numel != 0 && numel > UINT64_MAX / eb)) { aniterm_st_close(sf); return -4; }
                uint64_t nb = numel * eb;
                if (t->off_begin > t->off_end || t->off_end > (uint64_t)sf->data_len || (t->off_end - t->off_begin) != nb) {
                    aniterm_st_close(sf);
                    return -4;
                }
                sf->n_tensors++;
            }
            aniterm_j_ws(&j);
            if (j.p < j.end && *j.p == ',') { j.p++; continue; }
            if (j.p < j.end && *j.p == '}') { j.p++; break; }
            aniterm_st_close(sf); return -4;
        }
    }
    aniterm_j_ws(&j);
    if (j.p != j.end) { aniterm_st_close(sf); return -4; }

    /* Verify exact [0..data_len] contiguity on sorted spans (allows out-of-order JSON keys & empty tensors) */
    if (sf->n_tensors > 0) {
        uint64_t spans[ANITERM_ST_MAX_TENSORS][2];
        for (int i = 0; i < sf->n_tensors; i++) {
            spans[i][0] = sf->tensors[i].off_begin;
            spans[i][1] = sf->tensors[i].off_end;
        }
        qsort(spans, (size_t)sf->n_tensors, sizeof(spans[0]), aniterm_st_span_cmp);
        if (spans[0][0] != 0) { aniterm_st_close(sf); return -4; }
        for (int i = 1; i < sf->n_tensors; i++) {
            if (spans[i][0] != spans[i - 1][1]) { aniterm_st_close(sf); return -4; }
        }
        if (spans[sf->n_tensors - 1][1] != (uint64_t)sf->data_len) { aniterm_st_close(sf); return -4; }
    } else if (sf->data_len != 0) {
        aniterm_st_close(sf);
        return -4;
    }
    return 0;
}

static inline const aniterm_st_tensor_t *aniterm_st_find(const aniterm_st_file_t *sf, const char *name) {
    for (int i = 0; i < sf->n_tensors; i++) {
        if (strcmp(sf->tensors[i].name, name) == 0) return &sf->tensors[i];
    }
    return NULL;
}

static inline int aniterm_st_read_f32(const aniterm_st_file_t *sf, const aniterm_st_tensor_t *t, float *dst, size_t expected_n) {
    if (!t || !dst) return -4;
    uint64_t numel = 1;
    for (int d = 0; d < t->ndim; d++) numel *= (uint64_t)t->shape[d];
    if (numel != (uint64_t)expected_n) return -4;
    const uint8_t *src = sf->file_buf + sf->data_base + (size_t)t->off_begin;
    if (t->dtype == 1) {
        memcpy(dst, src, expected_n * sizeof(float));
        return 0;
    }
    if (t->dtype == 2) {
        for (size_t i = 0; i < expected_n; i++) {
            uint16_t h;
            memcpy(&h, src + 2 * i, 2);
            dst[i] = aniterm_st_f16_to_f32(h);
        }
        return 0;
    }
    if (t->dtype == 3) {
        for (size_t i = 0; i < expected_n; i++) {
            uint16_t b;
            memcpy(&b, src + 2 * i, 2);
            dst[i] = aniterm_st_bf16_to_f32(b);
        }
        return 0;
    }
    return -4;
}

/* Permute OIHW [Co, Ci, Kh, Kw] -> OHWI [Co, Kh*Kw*Ci] */
static inline int aniterm_st_load_ohwi(const aniterm_st_file_t *sf, aniterm_v3_weights_t *w,
                                       const char *name, int co, int ci, int kh, int kw, float **out_ptr) {
    const aniterm_st_tensor_t *t = aniterm_st_find(sf, name);
    if (!t || t->ndim != 4 || t->shape[0] != co || t->shape[1] != ci || t->shape[2] != kh || t->shape[3] != kw) return -4;
    size_t n = (size_t)co * (size_t)ci * (size_t)kh * (size_t)kw;
    float *tmp = (float *)malloc(n * sizeof(float));
    if (!tmp) return -2;
    int rc = aniterm_st_read_f32(sf, t, tmp, n);
    if (rc != 0) { free(tmp); return rc; }
    float *dst = (float *)aniterm_v3_alloc(w, n * sizeof(float));
    if (!dst) { free(tmp); return -2; }
    if (kh == 1 && kw == 1) {
        memcpy(dst, tmp, n * sizeof(float));
    } else {
        size_t klen = (size_t)kh * (size_t)kw * (size_t)ci;
        for (int o = 0; o < co; o++) {
            for (int r = 0; r < kh; r++) {
                for (int c = 0; c < kw; c++) {
                    for (int i = 0; i < ci; i++) {
                        size_t src_idx = (((size_t)o * (size_t)ci + (size_t)i) * (size_t)kh + (size_t)r) * (size_t)kw + (size_t)c;
                        size_t dst_idx = (size_t)o * klen + ((size_t)r * (size_t)kw + (size_t)c) * (size_t)ci + (size_t)i;
                        dst[dst_idx] = tmp[src_idx];
                    }
                }
            }
        }
    }
    free(tmp);
    *out_ptr = dst;
    return 0;
}

static inline int aniterm_st_load_1d(const aniterm_st_file_t *sf, aniterm_v3_weights_t *w,
                                     const char *name, size_t n, float **out_ptr) {
    const aniterm_st_tensor_t *t = aniterm_st_find(sf, name);
    if (!t || n == 0) return -4;
    float *dst = (float *)aniterm_v3_alloc(w, n * sizeof(float));
    if (!dst) return -2;
    int rc = aniterm_st_read_f32(sf, t, dst, n);
    if (rc != 0) return rc;
    *out_ptr = dst;
    return 0;
}

static inline int aniterm_st_load_block(const aniterm_st_file_t *sf, aniterm_v3_weights_t *w,
                                        const char *prefix, int idx, int c, aniterm_v3_block_t *blk) {
    char k[96];
    blk->c = c;
    /* Load dw.weight [C, 1, 5, 5] + optional dw.bias + optional BatchNorm2d (fold in FP32!) */
    snprintf(k, sizeof(k), "%s.%d.dw.weight", prefix, idx);
    const aniterm_st_tensor_t *tdw = aniterm_st_find(sf, k);
    if (!tdw || tdw->ndim != 4 || tdw->shape[0] != c || tdw->shape[1] != 1 || tdw->shape[2] != 5 || tdw->shape[3] != 5) return -4;
    float *dw_raw = (float *)malloc((size_t)c * 25 * sizeof(float));
    if (!dw_raw) return -2;
    if (aniterm_st_read_f32(sf, tdw, dw_raw, (size_t)c * 25) != 0) { free(dw_raw); return -4; }

    float *dw_b = (float *)aniterm_v3_alloc(w, (size_t)c * sizeof(float));
    float *dw_w = (float *)aniterm_v3_alloc(w, (size_t)c * 25 * sizeof(float));
    if (!dw_b || !dw_w) { free(dw_raw); return -2; }

    snprintf(k, sizeof(k), "%s.%d.dw.bias", prefix, idx);
    const aniterm_st_tensor_t *tdwb = aniterm_st_find(sf, k);
    if (tdwb) {
        if (aniterm_st_read_f32(sf, tdwb, dw_b, (size_t)c) != 0) { free(dw_raw); return -4; }
    }

    /* Fold eval BatchNorm2d into dw_w / dw_b in FP32 if present */
    snprintf(k, sizeof(k), "%s.%d.norm.weight", prefix, idx);
    const aniterm_st_tensor_t *tbn_w = aniterm_st_find(sf, k);
    if (tbn_w) {
        float *bn_w = (float *)malloc((size_t)c * 4 * sizeof(float));
        if (!bn_w) { free(dw_raw); return -2; }
        float *bn_b = bn_w + c, *bn_m = bn_w + 2 * c, *bn_v = bn_w + 3 * c;
        int ok = (aniterm_st_read_f32(sf, tbn_w, bn_w, (size_t)c) == 0);
        snprintf(k, sizeof(k), "%s.%d.norm.bias", prefix, idx);
        ok = ok && (aniterm_st_read_f32(sf, aniterm_st_find(sf, k), bn_b, (size_t)c) == 0);
        snprintf(k, sizeof(k), "%s.%d.norm.running_mean", prefix, idx);
        ok = ok && (aniterm_st_read_f32(sf, aniterm_st_find(sf, k), bn_m, (size_t)c) == 0);
        snprintf(k, sizeof(k), "%s.%d.norm.running_var", prefix, idx);
        ok = ok && (aniterm_st_read_f32(sf, aniterm_st_find(sf, k), bn_v, (size_t)c) == 0);
        if (!ok) { free(bn_w); free(dw_raw); return -4; }
        for (int ch = 0; ch < c; ch++) {
            float rv = bn_v[ch] > 0.0f ? bn_v[ch] : 0.0f;
            float sc = bn_w[ch] / sqrtf(rv + ANITERM_V3_BN_EPS);
            dw_b[ch] = dw_b[ch] * sc + (bn_b[ch] - bn_m[ch] * sc);
            for (int tap = 0; tap < 25; tap++) {
                dw_w[tap * c + ch] = dw_raw[ch * 25 + tap] * sc;
            }
        }
        free(bn_w);
    } else {
        for (int ch = 0; ch < c; ch++) {
            for (int tap = 0; tap < 25; tap++) {
                dw_w[tap * c + ch] = dw_raw[ch * 25 + tap];
            }
        }
    }
    free(dw_raw);
    blk->dw_w = dw_w;
    blk->dw_b = dw_b;

    snprintf(k, sizeof(k), "%s.%d.pw1.weight", prefix, idx);
    if (aniterm_st_load_ohwi(sf, w, k, 2 * c, c, 1, 1, &blk->pw1_w) != 0) return -4;
    snprintf(k, sizeof(k), "%s.%d.pw1.bias", prefix, idx);
    if (aniterm_st_load_1d(sf, w, k, 2 * c, &blk->pw1_b) != 0) return -4;
    snprintf(k, sizeof(k), "%s.%d.pw2.weight", prefix, idx);
    if (aniterm_st_load_ohwi(sf, w, k, c, 2 * c, 1, 1, &blk->pw2_w) != 0) return -4;
    snprintf(k, sizeof(k), "%s.%d.pw2.bias", prefix, idx);
    if (aniterm_st_load_1d(sf, w, k, c, &blk->pw2_b) != 0) return -4;
    snprintf(k, sizeof(k), "%s.%d.gamma", prefix, idx);
    if (aniterm_st_load_1d(sf, w, k, c, &blk->gamma) != 0) return -4;
    return 0;
}

static inline int aniterm_st_load_dw3(const aniterm_st_file_t *sf, aniterm_v3_weights_t *w,
                                      const char *wname, const char *bname, int c,
                                      float **out_w, float **out_b) {
    const aniterm_st_tensor_t *t = aniterm_st_find(sf, wname);
    if (!t || t->ndim != 4 || t->shape[0] != c || t->shape[1] != 1 || t->shape[2] != 3 || t->shape[3] != 3) return -4;
    float *raw = (float *)malloc((size_t)c * 9 * sizeof(float));
    if (!raw) return -2;
    if (aniterm_st_read_f32(sf, t, raw, (size_t)c * 9) != 0) { free(raw); return -4; }
    float *dw = (float *)aniterm_v3_alloc(w, (size_t)c * 9 * sizeof(float));
    if (!dw) { free(raw); return -2; }
    for (int ch = 0; ch < c; ch++) {
        for (int tap = 0; tap < 9; tap++) dw[tap * c + ch] = raw[ch * 9 + tap];
    }
    free(raw);
    *out_w = dw;
    return aniterm_st_load_1d(sf, w, bname, c, out_b);
}

static inline int aniterm_v3_weights_load(const char *path,
                                          const int32_t *glyph_subset, int n_subset,
                                          aniterm_v3_weights_t *w) {
    memset(w, 0, sizeof(*w));
    aniterm_st_file_t sf;
    int rc = aniterm_st_open(path, &sf);
    if (rc != 0) return rc;

    /* Must be a v3 checkpoint */
    const aniterm_st_tensor_t *t_cp = aniterm_st_find(&sf, "cell_proj.weight");
    const aniterm_st_tensor_t *t_ud = aniterm_st_find(&sf, "unet_down.weight");
    const aniterm_st_tensor_t *t_pe0 = aniterm_st_find(&sf, "pixel_enc.0.weight");
    const aniterm_st_tensor_t *t_fl0 = aniterm_st_find(&sf, "flow.net.0.weight");
    const aniterm_st_tensor_t *t_cm0 = aniterm_st_find(&sf, "colour_mlp.0.weight");
    const aniterm_st_tensor_t *t_m = aniterm_st_find(&sf, "masks");
    if (!t_cp || !t_ud || !t_pe0 || !t_fl0 || !t_cm0 || !t_m || t_m->ndim != 2 || t_m->shape[1] != 72) {
        aniterm_st_close(&sf);
        return -4;
    }

    w->width = (int)t_cp->shape[0];
    w->unet_width = (int)t_ud->shape[0];
    w->enc0_co = (int)t_pe0->shape[0];
    w->flow_hidden = (int)t_fl0->shape[0];
    w->colour_hidden = (int)t_cm0->shape[0];
    int raw_glyphs = (int)t_m->shape[0];
    if (w->width < 1 || w->unet_width < 1 || w->enc0_co < 1 ||
        w->flow_hidden < 1 || w->colour_hidden < 1 ||
        raw_glyphs < 2 || raw_glyphs > ANITERM_V3_MAX_GLYPHS) {
        aniterm_st_close(&sf);
        return -4;
    }

    /* Count pre/unet/post blocks and reject unsupported deeper checkpoints */
    char k[96];
    for (int i = 0; i < ANITERM_V3_MAX_PRE_BLOCKS; i++) {
        snprintf(k, sizeof(k), "pre_blocks.%d.dw.weight", i);
        if (aniterm_st_find(&sf, k)) w->pre_depth = i + 1; else break;
    }
    snprintf(k, sizeof(k), "pre_blocks.%d.dw.weight", ANITERM_V3_MAX_PRE_BLOCKS);
    if (aniterm_st_find(&sf, k)) { aniterm_st_close(&sf); return -7; }

    for (int i = 0; i < ANITERM_V3_MAX_UNET_BLOCKS; i++) {
        snprintf(k, sizeof(k), "unet_blocks.%d.dw.weight", i);
        if (aniterm_st_find(&sf, k)) w->unet_depth = i + 1; else break;
    }
    snprintf(k, sizeof(k), "unet_blocks.%d.dw.weight", ANITERM_V3_MAX_UNET_BLOCKS);
    if (aniterm_st_find(&sf, k)) { aniterm_st_close(&sf); return -7; }

    for (int i = 0; i < ANITERM_V3_MAX_POST_BLOCKS; i++) {
        snprintf(k, sizeof(k), "post_blocks.%d.dw.weight", i);
        if (aniterm_st_find(&sf, k)) w->post_depth = i + 1; else break;
    }
    snprintf(k, sizeof(k), "post_blocks.%d.dw.weight", ANITERM_V3_MAX_POST_BLOCKS);
    if (aniterm_st_find(&sf, k)) { aniterm_st_close(&sf); return -7; }

    /* Validate glyph subset (reject invalid pointer/count pairs and duplicate indices) */
    int eff_g = raw_glyphs;
    if (n_subset < 0 || (!glyph_subset && n_subset > 0)) {
        aniterm_st_close(&sf);
        return -1;
    }
    if (glyph_subset && n_subset > 0) {
        if (n_subset < 2 || n_subset > raw_glyphs) { aniterm_st_close(&sf); return -1; }
        uint8_t seen[ANITERM_V3_MAX_GLYPHS];
        memset(seen, 0, sizeof(seen));
        for (int i = 0; i < n_subset; i++) {
            int idx = glyph_subset[i];
            if (idx < 0 || idx >= raw_glyphs || seen[idx]) { aniterm_st_close(&sf); return -1; }
            seen[idx] = 1;
        }
        eff_g = n_subset;
    }
    w->n_glyphs = eff_g;

    /* Stem & U-Net */
    if (aniterm_st_load_ohwi(&sf, w, "pixel_enc.0.weight", w->enc0_co, 9, 3, 3, &w->enc0_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "pixel_enc.0.bias", w->enc0_co, &w->enc0_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "pixel_enc.2.weight", w->width, w->enc0_co, 4, 2, &w->enc2_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "pixel_enc.2.bias", w->width, &w->enc2_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "cell_proj.weight", w->width, w->width + 6, 1, 1, &w->cell_proj_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "cell_proj.bias", w->width, &w->cell_proj_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "unet_down.weight", w->unet_width, w->width, 2, 2, &w->unet_down_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "unet_down.bias", w->unet_width, &w->unet_down_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "unet_up.weight", w->width, w->unet_width, 1, 1, &w->unet_up_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "unet_up.bias", w->width, &w->unet_up_b) != 0) {
        goto fail;
    }

    /* Flow2x & DWConvGRU */
    if (aniterm_st_load_ohwi(&sf, w, "flow.net.0.weight", w->flow_hidden, w->unet_width, 3, 3, &w->flow0_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "flow.net.0.bias", w->flow_hidden, &w->flow0_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "flow.net.2.weight", 3, w->flow_hidden, 3, 3, &w->flow2_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "flow.net.2.bias", 3, &w->flow2_b) != 0 ||
        aniterm_st_load_dw3(&sf, w, "gru.dw_gates.weight", "gru.dw_gates.bias", 2 * w->unet_width, &w->gru_dw_gates_w, &w->gru_dw_gates_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "gru.pw_gates.weight", 2 * w->unet_width, 2 * w->unet_width, 1, 1, &w->gru_pw_gates_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "gru.pw_gates.bias", 2 * w->unet_width, &w->gru_pw_gates_b) != 0 ||
        aniterm_st_load_dw3(&sf, w, "gru.dw_cand.weight", "gru.dw_cand.bias", 2 * w->unet_width, &w->gru_dw_cand_w, &w->gru_dw_cand_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "gru.pw_cand.weight", w->unet_width, 2 * w->unet_width, 1, 1, &w->gru_pw_cand_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "gru.pw_cand.bias", w->unet_width, &w->gru_pw_cand_b) != 0) {
        goto fail;
    }

    /* ConvNeXtV2 blocks */
    for (int i = 0; i < w->pre_depth; i++) {
        if (aniterm_st_load_block(&sf, w, "pre_blocks", i, w->width, &w->pre[i]) != 0) goto fail;
    }
    for (int i = 0; i < w->unet_depth; i++) {
        if (aniterm_st_load_block(&sf, w, "unet_blocks", i, w->unet_width, &w->unet[i]) != 0) goto fail;
    }
    for (int i = 0; i < w->post_depth; i++) {
        if (aniterm_st_load_block(&sf, w, "post_blocks", i, w->width, &w->post[i]) != 0) goto fail;
    }

    /* Optional FiLM lambda MLP */
    {
        const aniterm_st_tensor_t *tf0 = aniterm_st_find(&sf, "film_lambda.mlp.0.weight");
        const aniterm_st_tensor_t *tf2 = aniterm_st_find(&sf, "film_lambda.mlp.2.weight");
        if (tf0 || tf2) {
            if (!tf0 || !tf2 || tf0->ndim != 2 || tf2->ndim != 2 ||
                tf0->shape[0] < 1 || tf0->shape[0] > 256 || tf0->shape[1] != 1 ||
                tf2->shape[0] < 1 || tf2->shape[0] > 65536 || tf2->shape[1] != tf0->shape[0]) {
                goto fail;
            }
            w->use_film = 1;
            w->film_hidden = (int)tf0->shape[0];
            w->film_out_dim = (int)tf2->shape[0];
            if (aniterm_st_load_1d(&sf, w, "film_lambda.mlp.0.weight", (size_t)w->film_hidden, &w->film0_w) != 0 ||
                aniterm_st_load_1d(&sf, w, "film_lambda.mlp.0.bias", (size_t)w->film_hidden, &w->film0_b) != 0 ||
                aniterm_st_load_1d(&sf, w, "film_lambda.mlp.2.weight", (size_t)w->film_out_dim * (size_t)w->film_hidden, &w->film2_w) != 0 ||
                aniterm_st_load_1d(&sf, w, "film_lambda.mlp.2.bias", (size_t)w->film_out_dim, &w->film2_b) != 0) {
                goto fail;
            }
        }
    }

    /* Common heads + colour MLP + scalars */
    if (aniterm_st_load_ohwi(&sf, w, "err_mod_head.weight", 2, w->width, 1, 1, &w->err_mod_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "err_mod_head.bias", 2, &w->err_mod_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "keep_head.weight", 1, w->width, 1, 1, &w->keep_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "keep_head.bias", 1, &w->keep_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "hold_head.weight", 1, w->width, 1, 1, &w->hold_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "hold_head.bias", 1, &w->hold_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "colour_mlp.0.weight", w->colour_hidden, w->width + 6, 1, 1, &w->colour0_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "colour_mlp.0.bias", w->colour_hidden, &w->colour0_b) != 0 ||
        aniterm_st_load_ohwi(&sf, w, "colour_mlp.2.weight", 6, w->colour_hidden, 1, 1, &w->colour2_w) != 0 ||
        aniterm_st_load_1d(&sf, w, "colour_mlp.2.bias", 6, &w->colour2_b) != 0) {
        goto fail;
    }
    if (aniterm_st_read_f32(&sf, aniterm_st_find(&sf, "prior_scale"), &w->prior_scale, 1) != 0 ||
        aniterm_st_read_f32(&sf, aniterm_st_find(&sf, "colour_scale"), w->colour_scale, 6) != 0) {
        goto fail;
    }

    /* Reranker (v3.2) vs Spatial-basis head (vq1024) */
    {
        const aniterm_st_tensor_t *trc = aniterm_st_find(&sf, "rerank_cell.weight");
        if (trc) {
            w->use_rerank = 1;
            w->rerank_dim = (int)trc->shape[0];
            if (w->rerank_dim < 1 || w->rerank_dim > 64) goto fail;
            if (aniterm_st_load_ohwi(&sf, w, "rerank_cell.weight", w->rerank_dim, w->width, 1, 1, &w->rerank_cell_w) != 0 ||
                aniterm_st_load_1d(&sf, w, "rerank_cell.bias", w->rerank_dim, &w->rerank_cell_b) != 0 ||
                aniterm_st_load_ohwi(&sf, w, "rerank_out.weight", w->rerank_dim, w->width, 1, 1, &w->rerank_out_w) != 0 ||
                aniterm_st_load_1d(&sf, w, "rerank_out.bias", w->rerank_dim, &w->rerank_out_b) != 0 ||
                aniterm_st_load_1d(&sf, w, "w_rel", w->rerank_dim, &w->w_rel) != 0 ||
                aniterm_st_load_1d(&sf, w, "w_inv", w->rerank_dim, &w->w_inv) != 0 ||
                aniterm_st_load_1d(&sf, w, "w_prev", w->rerank_dim, &w->w_prev) != 0) {
                goto fail;
            }
            float *raw_ch = (float *)malloc((size_t)raw_glyphs * (size_t)w->rerank_dim * sizeof(float));
            if (!raw_ch) goto fail;
            if (aniterm_st_read_f32(&sf, aniterm_st_find(&sf, "cand_h"), raw_ch, (size_t)raw_glyphs * (size_t)w->rerank_dim) != 0) {
                free(raw_ch);
                goto fail;
            }
            w->cand_h = (float *)aniterm_v3_alloc(w, (size_t)eff_g * (size_t)w->rerank_dim * sizeof(float));
            if (!w->cand_h) { free(raw_ch); goto fail; }
            for (int i = 0; i < eff_g; i++) {
                int src_g = (glyph_subset && n_subset > 0) ? glyph_subset[i] : i;
                memcpy(w->cand_h + (size_t)i * (size_t)w->rerank_dim,
                       raw_ch + (size_t)src_g * (size_t)w->rerank_dim,
                       (size_t)w->rerank_dim * sizeof(float));
            }
            free(raw_ch);
        } else {
            const aniterm_st_tensor_t *tsh = aniterm_st_find(&sf, "glyph_spatial_head.weight");
            const aniterm_st_tensor_t *tmb = aniterm_st_find(&sf, "mask_basis");
            if (!tsh || !tmb || tmb->ndim != 2 || tmb->shape[1] != raw_glyphs) goto fail;
            w->use_rerank = 0;
            w->basis_dim = (int)tsh->shape[0];
            if (aniterm_st_load_ohwi(&sf, w, "glyph_spatial_head.weight", w->basis_dim, w->width, 1, 1, &w->spatial_head_w) != 0 ||
                aniterm_st_load_1d(&sf, w, "glyph_spatial_head.bias", w->basis_dim, &w->spatial_head_b) != 0) {
                goto fail;
            }
            float *raw_mb = (float *)malloc((size_t)w->basis_dim * (size_t)raw_glyphs * sizeof(float));
            if (!raw_mb) goto fail;
            if (aniterm_st_read_f32(&sf, tmb, raw_mb, (size_t)w->basis_dim * (size_t)raw_glyphs) != 0) {
                free(raw_mb);
                goto fail;
            }
            /* Gather axis-1 & transpose [basis_dim, G] -> [eff_g, basis_dim] */
            w->mask_basis_t = (float *)aniterm_v3_alloc(w, (size_t)eff_g * (size_t)w->basis_dim * sizeof(float));
            if (!w->mask_basis_t) { free(raw_mb); goto fail; }
            for (int i = 0; i < eff_g; i++) {
                int src_g = (glyph_subset && n_subset > 0) ? glyph_subset[i] : i;
                for (int d = 0; d < w->basis_dim; d++) {
                    w->mask_basis_t[(size_t)i * (size_t)w->basis_dim + (size_t)d] = raw_mb[(size_t)d * (size_t)raw_glyphs + (size_t)src_g];
                }
            }
            free(raw_mb);
        }
    }

    /* Subset masks + build exact Oklab 2x2 least-squares & unit-norm centered tables in double -> FP32 */
    {
        float *raw_m = (float *)malloc((size_t)raw_glyphs * 72 * sizeof(float));
        if (!raw_m) goto fail;
        if (aniterm_st_read_f32(&sf, t_m, raw_m, (size_t)raw_glyphs * 72) != 0) { free(raw_m); goto fail; }
        w->masks       = (float *)aniterm_v3_alloc(w, (size_t)eff_g * 72 * sizeof(float));
        w->masks_hat_c = (float *)aniterm_v3_alloc(w, (size_t)eff_g * 72 * sizeof(float));
        w->ok_a        = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        w->ok_b        = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        w->ok_c        = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        w->ok_inv_det  = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        w->w_fg        = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        w->w_bg        = (float *)aniterm_v3_alloc(w, (size_t)eff_g * sizeof(float));
        if (!w->masks || !w->masks_hat_c || !w->ok_a || !w->ok_b || !w->ok_c || !w->ok_inv_det || !w->w_fg || !w->w_bg) {
            free(raw_m);
            goto fail;
        }
        for (int i = 0; i < eff_g; i++) {
            int src_g = (glyph_subset && n_subset > 0) ? glyph_subset[i] : i;
            const float *sm = raw_m + (size_t)src_g * 72;
            float *dm = w->masks + (size_t)i * 72;
            float *hc = w->masks_hat_c + (size_t)i * 72;
            double a = 0.0, b = 0.0, c = 0.0, sum_m = 0.0;
            for (int p = 0; p < 72; p++) {
                double m = (double)sm[p];
                dm[p] = (float)m;
                a += m * m;
                b += m * (1.0 - m);
                c += (1.0 - m) * (1.0 - m);
                sum_m += m;
            }
            double det = a * c - b * b;
            w->ok_a[i] = (float)a;
            w->ok_b[i] = (float)b;
            w->ok_c[i] = (float)c;
            if (det > 1e-6) {
                w->ok_inv_det[i] = (float)(1.0 / det);
                double mean_m = sum_m / 72.0;
                double norm2 = 0.0;
                for (int p = 0; p < 72; p++) {
                    double mc = (double)dm[p] - mean_m;
                    norm2 += mc * mc;
                }
                double inv_norm = (norm2 > 1e-12) ? (1.0 / sqrt(norm2)) : 0.0;
                for (int p = 0; p < 72; p++) hc[p] = (float)(((double)dm[p] - mean_m) * inv_norm);
                /* For centered s1 = dot(x - mu, m) = dot(x - mu, m - mean_m):
                 * fg = mu + ((1 - mean_m) / norm2) * s1, bg = mu - (mean_m / norm2) * s1 */
                w->w_fg[i] = (float)((1.0 - mean_m) / norm2);
                w->w_bg[i] = (float)(-mean_m / norm2);
            } else {
                w->ok_inv_det[i] = 0.0f;
                memset(hc, 0, 72 * sizeof(float));
                w->w_fg[i] = 0.0f;
                w->w_bg[i] = 0.0f;
            }
        }
        free(raw_m);
    }

    aniterm_st_close(&sf);
    return 0;

fail:
    aniterm_st_close(&sf);
    aniterm_v3_weights_free(w);
    return -4;
}

#endif /* ANITERM_SAFETENSORS_V3_H */
