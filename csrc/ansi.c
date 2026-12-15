/* Truecolor ANSI encoding (full frames and frame diffs, byte-identical to aniterm.ansi), fd I/O, and cell rasterizer.
 * v4: pruned symmetric 4-state row Viterbi DP, whole-function AVX2/NEON Pass-1 L-inf perceptual pre-scan,
 * fused Pass 3+4 REP streaming (zero EmittedCell workspace), (cur_r,cur_c) move tracking, 8B-aligned LUTs,
 * zero-malloc count-only batch diff, and bit-exact C float32 cell rasterizer for fast export. */

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#define ANITERM_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define ANITERM_EXPORT __attribute__((visibility("default")))
#else
#define ANITERM_EXPORT
#endif

/* Longest output per cell: SGR with 27;38;2;...;48;2;...m (39B) + 4-byte UTF-8 glyph = 43B, rounded to 48B. */
#define MAX_CELL_BYTES 48
#define MAX_ROW_END_BYTES 8
/* A cursor move to a row and column below 1000 is at most 10 bytes. */
#define MAX_MOVE_BYTES 10
/* Stack workspace threshold for per-row DP. */
#define STACK_ROW_COLS 1024

#define RGB_UNSET 0xFFFFFFFFu

typedef struct {
    char s[4];
    uint8_t len;
    uint8_t pad[3];
} U8Lut;

static U8Lut g_u8_lut[256];
static U8Lut g_coord_lut[1000];
static volatile int g_lut_ready = 0;
static int g_has_avx2 = 0;

static void init_u8_lut(void) {
    if (g_lut_ready) return;
    for (unsigned v = 0; v < 256; v++) {
        char *p = g_u8_lut[v].s;
        if (v >= 100) {
            p[0] = (char)('0' + v / 100);
            p[1] = (char)('0' + (v / 10) % 10);
            p[2] = (char)('0' + v % 10);
            p[3] = ';';
            g_u8_lut[v].len = 3;
        } else if (v >= 10) {
            p[0] = (char)('0' + v / 10);
            p[1] = (char)('0' + v % 10);
            p[2] = ';';
            p[3] = 0;
            g_u8_lut[v].len = 2;
        } else {
            p[0] = (char)('0' + v);
            p[1] = ';';
            p[2] = 0;
            p[3] = 0;
            g_u8_lut[v].len = 1;
        }
    }
    for (unsigned v = 0; v < 1000; v++) {
        char *p = g_coord_lut[v].s;
        if (v >= 100) {
            p[0] = (char)('0' + v / 100);
            p[1] = (char)('0' + (v / 10) % 10);
            p[2] = (char)('0' + v % 10);
            p[3] = 0;
            g_coord_lut[v].len = 3;
        } else if (v >= 10) {
            p[0] = (char)('0' + v / 10);
            p[1] = (char)('0' + v % 10);
            p[2] = 0;
            p[3] = 0;
            g_coord_lut[v].len = 2;
        } else {
            p[0] = (char)('0' + v);
            p[1] = 0;
            p[2] = 0;
            p[3] = 0;
            g_coord_lut[v].len = 1;
        }
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    __builtin_cpu_init();
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#elif defined(_MSC_VER) && defined(_M_X64)
    {
        int cpuinfo[4] = {0, 0, 0, 0};
        __cpuid(cpuinfo, 1);
        int osxsave = (cpuinfo[2] & (1 << 27)) != 0;
        if (osxsave) {
            unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 6ULL) == 6ULL) {
                int ext[4] = {0, 0, 0, 0};
                __cpuidex(ext, 7, 0);
                g_has_avx2 = (ext[1] & (1 << 5)) ? 1 : 0;
            }
        }
    }
#elif defined(__AVX2__)
    g_has_avx2 = 1;
#else
    g_has_avx2 = 0;
#endif
    g_lut_ready = 1;
}

#if !defined(_WIN32)
__attribute__((constructor))
static void aniterm_ansi_ctor(void) {
    init_u8_lut();
}
#endif

static inline uint32_t pack_rgb(const uint8_t *c) {
    return (uint32_t)c[0] | ((uint32_t)c[1] << 8) | ((uint32_t)c[2] << 16);
}

static inline uint32_t pack_rgb3(uint8_t r, uint8_t g, uint8_t b) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16);
}

static inline void unpack_rgb(uint32_t c, uint8_t *dst) {
    dst[0] = (uint8_t)(c & 0xFFu);
    dst[1] = (uint8_t)((c >> 8) & 0xFFu);
    dst[2] = (uint8_t)((c >> 16) & 0xFFu);
}

static inline char *put_rgb_u32(char *p, uint32_t c) {
    uint32_t w;
    unsigned r = c & 0xFFu, g = (c >> 8) & 0xFFu, b = (c >> 16) & 0xFFu;
    memcpy(&w, g_u8_lut[r].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[r].len + 1;
    memcpy(&w, g_u8_lut[g].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[g].len + 1;
    memcpy(&w, g_u8_lut[b].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[b].len;
    return p;
}

static inline char *put_rgb(char *p, const uint8_t *rgb) {
    return put_rgb_u32(p, pack_rgb(rgb));
}

static inline char *put_uint(char *p, unsigned v) {
    if (v < 1000u) {
        uint32_t w;
        memcpy(&w, g_coord_lut[v].s, 4);
        memcpy(p, &w, 4);
        return p + g_coord_lut[v].len;
    }
    char digits[10];
    int n = 0;
    do {
        digits[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (n) *p++ = digits[--n];
    return p;
}

static inline char *put_sgr_u32(char *p, int send_rev, int send_fg, int send_bg, uint32_t f, uint32_t b) {
    if (!send_rev && !send_fg && !send_bg) return p;
    *p++ = '\x1b';
    *p++ = '[';
    if (!send_rev) {
        if (send_fg) {
            memcpy(p, "38;2;", 5);
            p = put_rgb_u32(p + 5, f);
            if (send_bg) {
                memcpy(p, ";48;2;", 6);
                p = put_rgb_u32(p + 6, b);
            }
        } else {
            memcpy(p, "48;2;", 5);
            p = put_rgb_u32(p + 5, b);
        }
        *p++ = 'm';
        return p;
    }
    if (send_rev == 1) {
        *p++ = '7';
    } else {
        *p++ = '2';
        *p++ = '7';
    }
    if (send_fg) {
        memcpy(p, ";38;2;", 6);
        p = put_rgb_u32(p + 6, f);
    }
    if (send_bg) {
        memcpy(p, ";48;2;", 6);
        p = put_rgb_u32(p + 6, b);
    }
    *p++ = 'm';
    return p;
}

ANITERM_EXPORT size_t aniterm_ansi_diff_capacity(int rows, int cols) {
    /* +16 slack covers optional trailing \x1b[27m and branchless 4-byte LUT stores at end of buffer. */
    return (size_t)rows * (size_t)cols * (MAX_MOVE_BYTES + MAX_CELL_BYTES) + 16;
}

static inline uint32_t make_redmean_thresh(int tolerance) {
    if (tolerance <= 0) return 0u;
    if (tolerance >= 255) return UINT32_MAX;
    uint32_t t = (uint32_t)tolerance;
    return ((9u * t * t) << 8) + 255u;
}

static inline int within_colour_u32(uint32_t a, uint32_t b, int tolerance, int perceptual, uint32_t rthresh) {
    if (a == b) return 1;
    if (tolerance <= 0) return 0;
    int ar = (int)(a & 0xFFu), ag = (int)((a >> 8) & 0xFFu), ab = (int)((a >> 16) & 0xFFu);
    int br = (int)(b & 0xFFu), bg = (int)((b >> 8) & 0xFFu), bb = (int)((b >> 16) & 0xFFu);
    int dr = ar - br, dg = ag - bg, db = ab - bb;
    if (!perceptual) {
        return (dr >= -tolerance && dr <= tolerance)
               && (dg >= -tolerance && dg <= tolerance)
               && (db >= -tolerance && db <= tolerance);
    }
    uint32_t rm = (uint32_t)((ar + br) >> 1);
    uint32_t d2 = (512u + rm) * (uint32_t)(dr * dr)
                  + 1024u * (uint32_t)(dg * dg)
                  + (767u - rm) * (uint32_t)(db * db);
    return d2 <= rthresh;
}

static inline int colour_ok_u32(uint32_t cand, uint32_t target, int is_canon, uint32_t orig_f, uint32_t orig_b,
                                int tolerance, int perceptual, uint32_t rthresh) {
    if (is_canon) {
        return within_colour_u32(cand, orig_f, tolerance, perceptual, rthresh)
               && within_colour_u32(cand, orig_b, tolerance, perceptual, rthresh);
    }
    return within_colour_u32(cand, target, tolerance, perceptual, rthresh);
}

static inline int digits(unsigned v) {
    if (v < 1000u) return (int)g_coord_lut[v].len;
    int n = 0;
    do { n++; v /= 10u; } while (v);
    return n;
}

static inline int rgb_bytes_u32(uint32_t c) {
    return (int)g_u8_lut[c & 0xFFu].len
           + (int)g_u8_lut[(c >> 8) & 0xFFu].len
           + (int)g_u8_lut[(c >> 16) & 0xFFu].len + 2;
}

static inline int sgr_code_bytes_u32(int send_rev, int send_fg, int send_bg, uint32_t f, uint32_t b) {
    int n = 0, sum = 0;
    if (send_rev) { sum += send_rev; n++; }
    if (send_fg)  { sum += 5 + rgb_bytes_u32(f); n++; }
    if (send_bg)  { sum += 5 + rgb_bytes_u32(b); n++; }
    return n ? (3 + sum + (n - 1)) : 0;
}

static inline int move_bytes_len(int cur_r, int cur_c, int r, int c, int top, int left) {
    if (cur_r == r && cur_c == c) return 0;
    if (cur_r >= 0) {
        if (r == cur_r + 1 && left + c == 0) return 2;
        if (cur_r == r && c > cur_c) {
            unsigned d = (unsigned)(c - cur_c);
            return d > 1 ? (3 + digits(d)) : 3;
        }
        if (cur_r == r && c < cur_c) {
            unsigned col1 = (unsigned)(left + c + 1);
            return col1 > 1 ? (3 + digits(col1)) : 3;
        }
        if (cur_c == c && r > cur_r) {
            unsigned d = (unsigned)(r - cur_r);
            return d > 1 ? (3 + digits(d)) : 3;
        }
    }
    return 4 + digits((unsigned)(top + r + 1)) + digits((unsigned)(left + c + 1));
}

/* Emit the shortest cursor move from (cur_r, cur_c) to (r, c), where cur_r < 0 indicates unknown/pending-wrap. */
static inline char *emit_move_rc(char *p, int cur_r, int cur_c, int r, int c, int top, int left) {
    if (cur_r == r && cur_c == c) return p;
    if (cur_r >= 0) {
        if (r == cur_r + 1 && left + c == 0) {
            *p++ = '\r';
            *p++ = '\n';
            return p;
        }
        if (cur_r == r && c > cur_c) {
            unsigned d = (unsigned)(c - cur_c);
            *p++ = '\x1b';
            *p++ = '[';
            if (d > 1) p = put_uint(p, d);
            *p++ = 'C';
            return p;
        }
        if (cur_r == r && c < cur_c) {
            unsigned col1 = (unsigned)(left + c + 1);
            *p++ = '\x1b';
            *p++ = '[';
            if (col1 > 1) p = put_uint(p, col1);
            *p++ = 'G';
            return p;
        }
        if (cur_c == c && r > cur_r) {
            unsigned d = (unsigned)(r - cur_r);
            *p++ = '\x1b';
            *p++ = '[';
            if (d > 1) p = put_uint(p, d);
            *p++ = 'B';
            return p;
        }
    }
    *p++ = '\x1b';
    *p++ = '[';
    p = put_uint(p, (unsigned)(top + r + 1));
    *p++ = ';';
    p = put_uint(p, (unsigned)(left + c + 1));
    *p++ = 'H';
    return p;
}

typedef struct {
    int cost;
    int comp;
    int rev_cnt;
    int first_s;
    int valid;
    uint32_t fg; /* RGB_UNSET if !have_fg */
    uint32_t bg; /* RGB_UNSET if !have_bg */
} DPState;

static inline int dp_better(int cost_a, int comp_a, int rev_a, int first_a,
                            int cost_b, int comp_b, int rev_b, int first_b) {
    if (cost_a != cost_b) return cost_a < cost_b;
    if (comp_a != comp_b) return comp_a < comp_b;
    if (rev_a != rev_b) return rev_a < rev_b;
    return first_a < first_b;
}

/* Whole-row scalar Pass 1 scanner helper (handles exact & perceptual diff + canon_solid). */
static inline void scan_cell_scalar(size_t i, int c, const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                    const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                                    int tolerance, int perceptual, uint32_t rthresh, int can_canon,
                                    const int32_t *glyph_comp, const uint8_t *glyph_shows,
                                    int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes,
                                    int same_g, int same_f, int same_b,
                                    int *changed_cols, uint8_t *changed_canon, int *m_io) {
    uint32_t fi = pack_rgb(fg + 3 * i);
    uint32_t bi = pack_rgb(bg + 3 * i);
    int64_t g0 = glyph[i];
    int unchanged = 0;
    int is_canon = 0;

    if (prev_glyph) {
        int64_t pg = prev_glyph[i];
        uint32_t pf = pack_rgb(prev_fg + 3 * i);
        uint32_t pb = pack_rgb(prev_bg + 3 * i);
        int shows0 = glyph_shows[g0];
        if (g0 == pg
            && (!(shows0 & 1) || within_colour_u32(fi, pf, tolerance, perceptual, rthresh))
            && (!(shows0 & 2) || within_colour_u32(bi, pb, tolerance, perceptual, rthresh))) {
            unchanged = 1;
        } else {
            int64_t cg = glyph_comp[g0];
            if (cg >= 0 && cg == pg) {
                int shows1 = glyph_shows[cg];
                unchanged = (!(shows1 & 1) || within_colour_u32(bi, pf, tolerance, perceptual, rthresh))
                            && (!(shows1 & 2) || within_colour_u32(fi, pb, tolerance, perceptual, rthresh));
            }
            if (!unchanged && can_canon && shows0 == 3 && within_colour_u32(fi, bi, tolerance, perceptual, rthresh)) {
                is_canon = 1;
                int64_t space_comp = glyph_comp[0];
                if (pg == 0) {
                    unchanged = within_colour_u32(pb, fi, tolerance, perceptual, rthresh)
                                && within_colour_u32(pb, bi, tolerance, perceptual, rthresh);
                } else if (space_comp >= 0 && pg == space_comp) {
                    unchanged = within_colour_u32(pf, fi, tolerance, perceptual, rthresh)
                                && within_colour_u32(pf, bi, tolerance, perceptual, rthresh);
                }
            }
        }
    } else {
        is_canon = can_canon && (glyph_shows[g0] == 3) && within_colour_u32(fi, bi, tolerance, perceptual, rthresh);
    }
    if (unchanged) {
        if (!same_g) shown_glyph[i] = prev_glyph[i];
        if (!same_f) memcpy(shown_fg + 3 * i, prev_fg + 3 * i, 3);
        if (!same_b) memcpy(shown_bg + 3 * i, prev_bg + 3 * i, 3);
        if (cell_bytes) cell_bytes[i] = 0;
    } else {
        int m = *m_io;
        changed_cols[m] = c;
        changed_canon[m] = (uint8_t)is_canon;
        *m_io = m + 1;
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
/* Whole-function AVX2 Pass 1 scanner: proves 4 cells unchanged per iteration using the exact L-inf
 * sufficient condition max(|dr|,|dg|,|db|) <= tol (valid for both L-inf and redmean since 2303 < 2304). */
__attribute__((target("avx2")))
static int scan_row_avx2(size_t row_off, int cols, size_t total,
                         const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                         const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                         int tolerance, int perceptual, uint32_t rthresh, int can_canon,
                         const int32_t *glyph_comp, const uint8_t *glyph_shows,
                         int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes,
                         int same_g, int same_f, int same_b,
                         int *changed_cols, uint8_t *changed_canon) {
    int m = 0;
    int c = 0;
    if (prev_glyph && tolerance >= 0) {
        uint8_t tol8 = (uint8_t)(tolerance > 255 ? 255 : tolerance);
        __m128i vtol = _mm_set1_epi8((char)tol8);
        __m128i vzero = _mm_setzero_si128();
        /* 128-bit load at 3*i4 reads 16 bytes (cells i4..i4+5 = +6 cells slack). */
        while (c + 4 <= cols && row_off + (size_t)c + 6 <= total) {
            size_t i4 = row_off + (size_t)c;
            __m256i g4 = _mm256_loadu_si256((const __m256i *)(glyph + i4));
            __m256i pg4 = _mm256_loadu_si256((const __m256i *)(prev_glyph + i4));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi64(g4, pg4)) == -1) {
                __m128i f0 = _mm_loadu_si128((const __m128i *)(fg + 3 * i4));
                __m128i pf0 = _mm_loadu_si128((const __m128i *)(prev_fg + 3 * i4));
                __m128i b0 = _mm_loadu_si128((const __m128i *)(bg + 3 * i4));
                __m128i pb0 = _mm_loadu_si128((const __m128i *)(prev_bg + 3 * i4));
                __m128i df = _mm_or_si128(_mm_subs_epu8(f0, pf0), _mm_subs_epu8(pf0, f0));
                __m128i db = _mm_or_si128(_mm_subs_epu8(b0, pb0), _mm_subs_epu8(pb0, b0));
                __m128i exc = _mm_or_si128(_mm_subs_epu8(df, vtol), _mm_subs_epu8(db, vtol));
                /* Only low 12 bytes belong to the 4 cells (mask 0x0FFF). */
                if ((_mm_movemask_epi8(_mm_cmpeq_epi8(exc, vzero)) & 0x0FFF) == 0x0FFF) {
                    if (!same_g) memcpy(shown_glyph + i4, prev_glyph + i4, 4 * sizeof(int64_t));
                    if (!same_f) memcpy(shown_fg + 3 * i4, prev_fg + 3 * i4, 12);
                    if (!same_b) memcpy(shown_bg + 3 * i4, prev_bg + 3 * i4, 12);
                    if (cell_bytes) memset(cell_bytes + i4, 0, 4 * sizeof(int32_t));
                    c += 4;
                    continue;
                }
            }
            for (int k = 0; k < 4; k++) {
                scan_cell_scalar(i4 + (size_t)k, c + k, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                                 tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                                 shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                                 changed_cols, changed_canon, &m);
            }
            c += 4;
        }
    }
    for (; c < cols; c++) {
        scan_cell_scalar(row_off + (size_t)c, c, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                         tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                         shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                         changed_cols, changed_canon, &m);
    }
    return m;
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static int scan_row_neon(size_t row_off, int cols, size_t total,
                         const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                         const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                         int tolerance, int perceptual, uint32_t rthresh, int can_canon,
                         const int32_t *glyph_comp, const uint8_t *glyph_shows,
                         int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes,
                         int same_g, int same_f, int same_b,
                         int *changed_cols, uint8_t *changed_canon) {
    int m = 0;
    int c = 0;
    if (prev_glyph && tolerance >= 0) {
        uint8_t tol8 = (uint8_t)(tolerance > 255 ? 255 : tolerance);
        uint8x16_t vtol = vdupq_n_u8(tol8);
        static const uint8_t mask12[16] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0,0,0,0};
        uint8x16_t vmask = vld1q_u8(mask12);
        while (c + 4 <= cols && row_off + (size_t)c + 6 <= total) {
            size_t i4 = row_off + (size_t)c;
            if (glyph[i4] == prev_glyph[i4] && glyph[i4 + 1] == prev_glyph[i4 + 1]
                && glyph[i4 + 2] == prev_glyph[i4 + 2] && glyph[i4 + 3] == prev_glyph[i4 + 3]) {
                uint8x16_t df = vabdq_u8(vld1q_u8(fg + 3 * i4), vld1q_u8(prev_fg + 3 * i4));
                uint8x16_t db = vabdq_u8(vld1q_u8(bg + 3 * i4), vld1q_u8(prev_bg + 3 * i4));
                uint8x16_t exc = vandq_u8(vorrq_u8(vqsubq_u8(df, vtol), vqsubq_u8(db, vtol)), vmask);
                if (vmaxvq_u8(exc) == 0) {
                    if (!same_g) memcpy(shown_glyph + i4, prev_glyph + i4, 4 * sizeof(int64_t));
                    if (!same_f) memcpy(shown_fg + 3 * i4, prev_fg + 3 * i4, 12);
                    if (!same_b) memcpy(shown_bg + 3 * i4, prev_bg + 3 * i4, 12);
                    if (cell_bytes) memset(cell_bytes + i4, 0, 4 * sizeof(int32_t));
                    c += 4;
                    continue;
                }
            }
            for (int k = 0; k < 4; k++) {
                scan_cell_scalar(i4 + (size_t)k, c + k, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                                 tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                                 shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                                 changed_cols, changed_canon, &m);
            }
            c += 4;
        }
    }
    for (; c < cols; c++) {
        scan_cell_scalar(row_off + (size_t)c, c, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                         tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                         shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                         changed_cols, changed_canon, &m);
    }
    return m;
}
#endif

static int scan_row_scalar(size_t row_off, int cols, size_t total,
                           const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                           const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                           int tolerance, int perceptual, uint32_t rthresh, int can_canon,
                           const int32_t *glyph_comp, const uint8_t *glyph_shows,
                           int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes,
                           int same_g, int same_f, int same_b,
                           int *changed_cols, uint8_t *changed_canon) {
    (void)total;
    int m = 0;
    for (int c = 0; c < cols; c++) {
        scan_cell_scalar(row_off + (size_t)c, c, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                         tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                         shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                         changed_cols, changed_canon, &m);
    }
    return m;
}

/* Changed cells only, with shortest cursor moves, optional canon_solid (fg ~= bg -> space),
 * 2-state or 4-state (orientation, reverse 7m/27m) row Viterbi DP, and REP run-length compression.
 * When `out == NULL`, computes exact wire byte count & updates shown/cell_bytes with zero output writes.
 * Returns (size_t)-1 if any glyph index is outside [0, n_glyphs). Byte-identical to aniterm.ansi.to_ansi_diff. */
ANITERM_EXPORT size_t aniterm_ansi_diff(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                        const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                                        int rows, int cols, int top, int left, int tolerance, int n_glyphs,
                                        int perceptual, int use_rep, int use_reverse, int canon_solid,
                                        const char *glyph_utf8, const uint8_t *glyph_len, const int32_t *glyph_comp,
                                        const uint8_t *glyph_shows, char *out, int64_t *shown_glyph,
                                        uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes) {
    if (n_glyphs <= 0 || rows < 0 || cols < 0) return (size_t)-1;
    size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; i++) {
        if ((uint64_t)glyph[i] >= (uint64_t)n_glyphs) return (size_t)-1;
    }

    int stack_changed[STACK_ROW_COLS];
    uint8_t stack_canon[STACK_ROW_COLS];
    uint8_t stack_back[STACK_ROW_COLS * 4];
    uint8_t stack_chosen[STACK_ROW_COLS];

    int *changed_cols = stack_changed;
    uint8_t *changed_canon = stack_canon;
    uint8_t *back = stack_back;
    uint8_t *chosen_s = stack_chosen;
    int heap_alloc = 0;
    if (cols > STACK_ROW_COLS) {
        changed_cols = malloc((size_t)cols * sizeof(int));
        changed_canon = malloc((size_t)cols * sizeof(uint8_t));
        back = malloc((size_t)cols * 4 * sizeof(uint8_t));
        chosen_s = malloc((size_t)cols * sizeof(uint8_t));
        if (!changed_cols || !changed_canon || !back || !chosen_s) {
            free(changed_cols);
            free(changed_canon);
            free(back);
            free(chosen_s);
            errno = ENOMEM;
            return (size_t)-1;
        }
        heap_alloc = 1;
    }

    if (!g_lut_ready) init_u8_lut();
    const uint32_t rthresh = make_redmean_thresh(tolerance);
    const int same_g = (prev_glyph != NULL && shown_glyph == prev_glyph);
    const int same_f = (prev_fg != NULL && shown_fg == prev_fg);
    const int same_b = (prev_bg != NULL && shown_bg == prev_bg);

    char *p = out;
    size_t total_bytes = 0;
    int cur_r = -1, cur_c = -1;
    uint32_t cur_fg = RGB_UNSET, cur_bg = RGB_UNSET;
    int cur_rev = 0;
    const int n_states = use_reverse ? 4 : 2;
    const int can_canon = canon_solid && (glyph_shows[0] == 2);
    size_t last_emitted_idx = (size_t)-1;

    for (int r = 0; r < rows; r++) {
        size_t row_off = (size_t)r * (size_t)cols;
        int m;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (g_has_avx2) {
            m = scan_row_avx2(row_off, cols, total, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                              tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                              shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                              changed_cols, changed_canon);
        } else {
            m = scan_row_scalar(row_off, cols, total, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                                tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                                shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                                changed_cols, changed_canon);
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        m = scan_row_neon(row_off, cols, total, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                          tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                          shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                          changed_cols, changed_canon);
#else
        m = scan_row_scalar(row_off, cols, total, glyph, fg, bg, prev_glyph, prev_fg, prev_bg,
                            tolerance, perceptual, rthresh, can_canon, glyph_comp, glyph_shows,
                            shown_glyph, shown_fg, shown_bg, cell_bytes, same_g, same_f, same_b,
                            changed_cols, changed_canon);
#endif
        if (m == 0) continue;

        /* Pass 2: 2-state or 4-state row Viterbi DP with (o, rev) symmetry pruning & pointer swap. */
        DPState dp_buf[2][4];
        DPState *dp = dp_buf[0];
        DPState *next_dp = dp_buf[1];
        for (int s = 0; s < n_states; s++) dp[s].valid = 0;

        for (int t = 0; t < m; t++) {
            int col = changed_cols[t];
            int is_canon = changed_canon[t];
            size_t i = row_off + (size_t)col;
            const uint8_t *fi_p = fg + 3 * i, *bi_p = bg + 3 * i;
            uint32_t fi = pack_rgb(fi_p);
            uint32_t bi = pack_rgb(bi_p);
            int64_t og[2];
            uint32_t c0, c1; /* target colours for (o^rev)==0: (c0, c1) and (o^rev)==1: (c1, c0) */
            if (is_canon) {
                uint32_t mid = pack_rgb3(
                    (uint8_t)(((int)fi_p[0] + (int)bi_p[0]) >> 1),
                    (uint8_t)(((int)fi_p[1] + (int)bi_p[1]) >> 1),
                    (uint8_t)(((int)fi_p[2] + (int)bi_p[2]) >> 1));
                og[0] = 0;
                og[1] = glyph_comp[0];
                c0 = mid;
                c1 = mid;
            } else {
                og[0] = glyph[i];
                og[1] = glyph_comp[og[0]];
                c0 = fi;
                c1 = bi;
            }
            int options = og[1] >= 0 ? 2 : 1;

            if (t == 0) {
                /* Precompute at most 4 colour checks against (cur_fg, cur_bg). */
                int cf_ok0 = (cur_fg != RGB_UNSET) && colour_ok_u32(cur_fg, c0, is_canon, fi, bi, tolerance, perceptual, rthresh);
                int cf_ok1 = is_canon ? cf_ok0 : ((cur_fg != RGB_UNSET) && within_colour_u32(cur_fg, c1, tolerance, perceptual, rthresh));
                int cb_ok0 = (cur_bg != RGB_UNSET) && colour_ok_u32(cur_bg, c0, is_canon, fi, bi, tolerance, perceptual, rthresh);
                int cb_ok1 = is_canon ? cb_ok0 : ((cur_bg != RGB_UNSET) && within_colour_u32(cur_bg, c1, tolerance, perceptual, rthresh));

                for (int s = 0; s < n_states; s++) {
                    int o = s & 1, rev = (s >> 1) & 1;
                    if (o >= options) {
                        next_dp[s].valid = 0;
                        back[t * 4 + s] = 0;
                        continue;
                    }
                    int swap = o ^ rev;
                    int shows = glyph_shows[og[o]];
                    int glen = glyph_len[og[o]];
                    uint32_t req_f = swap ? c1 : c0;
                    uint32_t req_b = swap ? c0 : c1;
                    int req_sf = (shows & (rev ? 2 : 1)) != 0;
                    int req_sb = (shows & (rev ? 1 : 2)) != 0;
                    int sfg = req_sf && !(swap ? cf_ok1 : cf_ok0);
                    int sbg = req_sb && !(swap ? cb_ok0 : cb_ok1);
                    int srev = (rev == cur_rev) ? 0 : (rev ? 1 : 2);
                    next_dp[s].cost = sgr_code_bytes_u32(srev, sfg, sbg, req_f, req_b) + glen;
                    next_dp[s].comp = o;
                    next_dp[s].rev_cnt = rev;
                    next_dp[s].first_s = s;
                    next_dp[s].valid = 1;
                    next_dp[s].fg = sfg ? req_f : cur_fg;
                    next_dp[s].bg = sbg ? req_b : cur_bg;
                    back[t * 4 + s] = 0;
                }
            } else {
                /* Precompute symmetric colour match tables per valid prev state (<= 4 checks/ps vs 32). */
                uint8_t fg_ok0[4], fg_ok1[4], bg_ok0[4], bg_ok1[4];
                for (int ps = 0; ps < n_states; ps++) {
                    if (!dp[ps].valid) continue;
                    uint32_t pf = dp[ps].fg, pb = dp[ps].bg;
                    if (is_canon) {
                        uint8_t fok = (pf != RGB_UNSET) && colour_ok_u32(pf, c0, 1, fi, bi, tolerance, perceptual, rthresh);
                        uint8_t bok = (pb != RGB_UNSET) && colour_ok_u32(pb, c0, 1, fi, bi, tolerance, perceptual, rthresh);
                        fg_ok0[ps] = fg_ok1[ps] = fok;
                        bg_ok0[ps] = bg_ok1[ps] = bok;
                    } else {
                        fg_ok0[ps] = (pf != RGB_UNSET) && within_colour_u32(pf, c0, tolerance, perceptual, rthresh);
                        fg_ok1[ps] = (pf != RGB_UNSET) && within_colour_u32(pf, c1, tolerance, perceptual, rthresh);
                        bg_ok0[ps] = (pb != RGB_UNSET) && within_colour_u32(pb, c0, tolerance, perceptual, rthresh);
                        bg_ok1[ps] = (pb != RGB_UNSET) && within_colour_u32(pb, c1, tolerance, perceptual, rthresh);
                    }
                }
                int c0_bytes = 5 + rgb_bytes_u32(c0);
                int c1_bytes = (c1 == c0) ? c0_bytes : (5 + rgb_bytes_u32(c1));

                for (int s = 0; s < n_states; s++) {
                    int o = s & 1, rev = (s >> 1) & 1;
                    if (o >= options) {
                        next_dp[s].valid = 0;
                        back[t * 4 + s] = 0;
                        continue;
                    }
                    int swap = o ^ rev;
                    int shows = glyph_shows[og[o]];
                    int glen = glyph_len[og[o]];
                    uint32_t req_f = swap ? c1 : c0;
                    uint32_t req_b = swap ? c0 : c1;
                    int req_sf = (shows & (rev ? 2 : 1)) != 0;
                    int req_sb = (shows & (rev ? 1 : 2)) != 0;
                    int f_bytes = req_sf ? (swap ? c1_bytes : c0_bytes) : 0;
                    int b_bytes = req_sb ? (swap ? c0_bytes : c1_bytes) : 0;

                    int best_valid = 0, best_prev = 0;
                    int best_cost = 0, best_comp = 0, best_rcnt = 0, best_first = 0;
                    int best_sfg = 0, best_sbg = 0;
                    const uint8_t *f_ok = swap ? fg_ok1 : fg_ok0;
                    const uint8_t *b_ok = swap ? bg_ok0 : bg_ok1;

                    for (int ps = 0; ps < n_states; ps++) {
                        if (!dp[ps].valid) continue;
                        int prev_rev = (ps >> 1) & 1;
                        int sfg = req_sf && !f_ok[ps];
                        int sbg = req_sb && !b_ok[ps];
                        int srev = (rev == prev_rev) ? 0 : (rev ? 1 : 2);
                        int nparts = (srev != 0) + sfg + sbg;
                        int sc = nparts ? (3 + srev + (sfg ? f_bytes : 0) + (sbg ? b_bytes : 0) + (nparts - 1)) : 0;
                        int cost = dp[ps].cost + sc + glen;
                        int comp = dp[ps].comp + o;
                        int rcnt = dp[ps].rev_cnt + rev;
                        int first_s = dp[ps].first_s;
                        if (!best_valid
                            || dp_better(cost, comp, rcnt, first_s, best_cost, best_comp, best_rcnt, best_first)) {
                            best_valid = 1;
                            best_prev = ps;
                            best_cost = cost;
                            best_comp = comp;
                            best_rcnt = rcnt;
                            best_first = first_s;
                            best_sfg = sfg;
                            best_sbg = sbg;
                        }
                    }
                    next_dp[s].cost = best_cost;
                    next_dp[s].comp = best_comp;
                    next_dp[s].rev_cnt = best_rcnt;
                    next_dp[s].first_s = best_first;
                    next_dp[s].valid = best_valid;
                    next_dp[s].fg = best_sfg ? req_f : dp[best_prev].fg;
                    next_dp[s].bg = best_sbg ? req_b : dp[best_prev].bg;
                    back[t * 4 + s] = (uint8_t)best_prev;
                }
            }
            DPState *tmp = dp;
            dp = next_dp;
            next_dp = tmp;
        }

        int cur_s = 0;
        for (int s = 1; s < n_states; s++) {
            if (dp[s].valid
                && (!dp[cur_s].valid
                    || dp_better(dp[s].cost, dp[s].comp, dp[s].rev_cnt, dp[s].first_s,
                                 dp[cur_s].cost, dp[cur_s].comp, dp[cur_s].rev_cnt, dp[cur_s].first_s))) {
                cur_s = s;
            }
        }
        for (int t = m - 1; t >= 0; t--) {
            chosen_s[t] = (uint8_t)cur_s;
            cur_s = back[t * 4 + cur_s];
        }

        /* Fused Pass 3 + Pass 4: stream chosen states straight to output/count with on-the-fly REP. */
        int t = 0;
        while (t < m) {
            int col0 = changed_cols[t];
            int is_canon0 = changed_canon[t];
            size_t i0 = row_off + (size_t)col0;
            int s0 = chosen_s[t], o0 = s0 & 1, rev0 = (s0 >> 1) & 1;
            const uint8_t *fi0_p = fg + 3 * i0, *bi0_p = bg + 3 * i0;
            uint32_t fi0 = pack_rgb(fi0_p), bi0 = pack_rgb(bi0_p);
            int64_t og0;
            uint32_t f0, b0;
            if (is_canon0) {
                uint32_t mid = pack_rgb3(
                    (uint8_t)(((int)fi0_p[0] + (int)bi0_p[0]) >> 1),
                    (uint8_t)(((int)fi0_p[1] + (int)bi0_p[1]) >> 1),
                    (uint8_t)(((int)fi0_p[2] + (int)bi0_p[2]) >> 1));
                og0 = (o0 == 0) ? 0 : glyph_comp[0];
                f0 = b0 = mid;
            } else {
                og0 = (o0 == 0) ? glyph[i0] : glyph_comp[glyph[i0]];
                f0 = (o0 == 0) ? fi0 : bi0;
                b0 = (o0 == 0) ? bi0 : fi0;
            }
            uint8_t shows0 = glyph_shows[og0];
            uint32_t req_f0 = rev0 ? b0 : f0;
            uint32_t req_b0 = rev0 ? f0 : b0;
            int req_sf0 = (shows0 & (rev0 ? 2 : 1)) != 0;
            int req_sb0 = (shows0 & (rev0 ? 1 : 2)) != 0;
            int sfg0 = req_sf0 && !(cur_fg != RGB_UNSET && colour_ok_u32(cur_fg, req_f0, is_canon0, fi0, bi0, tolerance, perceptual, rthresh));
            int sbg0 = req_sb0 && !(cur_bg != RGB_UNSET && colour_ok_u32(cur_bg, req_b0, is_canon0, fi0, bi0, tolerance, perceptual, rthresh));
            int srev0 = (rev0 == cur_rev) ? 0 : (rev0 ? 1 : 2);
            if (sfg0) cur_fg = req_f0;
            if (sbg0) cur_bg = req_b0;
            cur_rev = rev0;

            uint32_t vfg0 = (shows0 & 1) ? (rev0 ? cur_bg : cur_fg) : f0;
            uint32_t vbg0 = (shows0 & 2) ? (rev0 ? cur_fg : cur_bg) : b0;
            shown_glyph[i0] = og0;
            unpack_rgb(vfg0, shown_fg + 3 * i0);
            unpack_rgb(vbg0, shown_bg + 3 * i0);
            last_emitted_idx = i0;

            int run_len = 1;
            if (use_rep) {
                while (t + run_len < m) {
                    int colj = changed_cols[t + run_len];
                    if (colj != col0 + run_len) break;
                    int sj = chosen_s[t + run_len], oj = sj & 1, revj = (sj >> 1) & 1;
                    if (revj != rev0) break;
                    int is_canonj = changed_canon[t + run_len];
                    size_t ij = row_off + (size_t)colj;
                    int64_t ogj = is_canonj ? ((oj == 0) ? 0 : glyph_comp[0])
                                            : ((oj == 0) ? glyph[ij] : glyph_comp[glyph[ij]]);
                    if (ogj != og0) break;
                    const uint8_t *fij_p = fg + 3 * ij, *bij_p = bg + 3 * ij;
                    uint32_t fij = pack_rgb(fij_p), bij = pack_rgb(bij_p);
                    uint32_t fj, bj;
                    if (is_canonj) {
                        uint32_t midj = pack_rgb3(
                            (uint8_t)(((int)fij_p[0] + (int)bij_p[0]) >> 1),
                            (uint8_t)(((int)fij_p[1] + (int)bij_p[1]) >> 1),
                            (uint8_t)(((int)fij_p[2] + (int)bij_p[2]) >> 1));
                        fj = bj = midj;
                    } else {
                        fj = (oj == 0) ? fij : bij;
                        bj = (oj == 0) ? bij : fij;
                    }
                    uint32_t req_fj = revj ? bj : fj;
                    uint32_t req_bj = revj ? fj : bj;
                    if (req_sf0 && !(cur_fg != RGB_UNSET && colour_ok_u32(cur_fg, req_fj, is_canonj, fij, bij, tolerance, perceptual, rthresh))) break;
                    if (req_sb0 && !(cur_bg != RGB_UNSET && colour_ok_u32(cur_bg, req_bj, is_canonj, fij, bij, tolerance, perceptual, rthresh))) break;
                    /* Cell belongs to the constant-SGR run: update shown (preserving unshown channel!). */
                    shown_glyph[ij] = og0;
                    unpack_rgb((shows0 & 1) ? vfg0 : fj, shown_fg + 3 * ij);
                    unpack_rgb((shows0 & 2) ? vbg0 : bj, shown_bg + 3 * ij);
                    last_emitted_idx = ij;
                    run_len++;
                }
            }

            int k = run_len - 1;
            int glen = glyph_len[og0];
            int rep_cost = (k == 1) ? 3 : 3 + digits((unsigned)k);
            int do_rep = use_rep && run_len >= 2 && rep_cost < k * glen;

            if (out != NULL) {
                char *cell_start = p;
                p = emit_move_rc(p, cur_r, cur_c, r, col0, top, left);
                p = put_sgr_u32(p, srev0, sfg0, sbg0, req_f0, req_b0);
                memcpy(p, glyph_utf8 + 4 * og0, 4);
                p += glen;

                if (do_rep) {
                    char *rep_start = p;
                    *p++ = '\x1b';
                    *p++ = '[';
                    if (k > 1) p = put_uint(p, (unsigned)k);
                    *p++ = 'b';
                    int rep_bytes = (int)(p - rep_start);
                    if (cell_bytes) {
                        cell_bytes[i0] = (int32_t)(rep_start - cell_start);
                        int base = rep_bytes / k, rem = rep_bytes % k;
                        for (int j = 1; j <= k; j++) {
                            cell_bytes[row_off + (size_t)(col0 + j)] = (int32_t)(base + (j <= rem ? 1 : 0));
                        }
                    }
                } else {
                    if (cell_bytes) cell_bytes[i0] = (int32_t)(p - cell_start);
                    for (int j = 1; j < run_len; j++) {
                        memcpy(p, glyph_utf8 + 4 * og0, 4);
                        p += glen;
                        if (cell_bytes) cell_bytes[row_off + (size_t)(col0 + j)] = (int32_t)glen;
                    }
                }
            } else {
                int mv = move_bytes_len(cur_r, cur_c, r, col0, top, left);
                int sg = sgr_code_bytes_u32(srev0, sfg0, sbg0, req_f0, req_b0);
                int first_bytes = mv + sg + glen;
                if (do_rep) {
                    total_bytes += (size_t)(first_bytes + rep_cost);
                    if (cell_bytes) {
                        cell_bytes[i0] = (int32_t)first_bytes;
                        int base = rep_cost / k, rem = rep_cost % k;
                        for (int j = 1; j <= k; j++) {
                            cell_bytes[row_off + (size_t)(col0 + j)] = (int32_t)(base + (j <= rem ? 1 : 0));
                        }
                    }
                } else {
                    total_bytes += (size_t)(first_bytes + k * glen);
                    if (cell_bytes) {
                        cell_bytes[i0] = (int32_t)first_bytes;
                        for (int j = 1; j < run_len; j++) {
                            cell_bytes[row_off + (size_t)(col0 + j)] = (int32_t)glen;
                        }
                    }
                }
            }

            int end_col = col0 + run_len - 1;
            if (end_col + 1 < cols) {
                cur_r = r;
                cur_c = end_col + 1;
            } else {
                cur_r = -1;
                cur_c = -1;
            }
            t += run_len;
        }
    }

    /* Always leave terminal reverse-video attribute off at frame end so standalone diffs never leak 7m. */
    if (cur_rev) {
        if (out != NULL) {
            memcpy(p, "\x1b[27m", 5);
            p += 5;
        } else {
            total_bytes += 5;
        }
        if (cell_bytes && last_emitted_idx != (size_t)-1) {
            cell_bytes[last_emitted_idx] += 5;
        }
    }

    if (heap_alloc) {
        free(changed_cols);
        free(changed_canon);
        free(back);
        free(chosen_s);
    }
    return (out != NULL) ? (size_t)(p - out) : total_bytes;
}

/* Batch exact ANSI diff for Stage-2 RL: zero-malloc count-only path computes exact per-cell wire bytes
 * and snapped shown cells without formatting or allocating a scratch buffer. Returns 0 on success, -1 on error. */
ANITERM_EXPORT int aniterm_ansi_diff_batch(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                           const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                                           int batch, int rows, int cols, int tolerance, int n_glyphs,
                                           int perceptual, int use_rep, int use_reverse, int canon_solid,
                                           const char *glyph_utf8, const uint8_t *glyph_len,
                                           const int32_t *glyph_comp, const uint8_t *glyph_shows,
                                           int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg,
                                           int32_t *cell_bytes, int64_t *frame_bytes) {
    if (batch < 0 || rows < 0 || cols < 0 || n_glyphs <= 0) return -1;
    if (batch == 0) return 0;
    size_t cells_per = (size_t)rows * (size_t)cols;
    for (int b = 0; b < batch; b++) {
        size_t off = (size_t)b * cells_per;
        size_t sz = aniterm_ansi_diff(
            glyph + off, fg + 3 * off, bg + 3 * off,
            prev_glyph ? prev_glyph + off : NULL,
            prev_fg ? prev_fg + 3 * off : NULL,
            prev_bg ? prev_bg + 3 * off : NULL,
            rows, cols, 0, 0, tolerance, n_glyphs,
            perceptual, use_rep, use_reverse, canon_solid,
            glyph_utf8, glyph_len, glyph_comp, glyph_shows,
            NULL,
            shown_glyph + off, shown_fg + 3 * off, shown_bg + 3 * off,
            cell_bytes ? cell_bytes + off : NULL);
        if (sz == (size_t)-1) return -1;
        if (frame_bytes) frame_bytes[b] = (int64_t)sz;
    }
    return 0;
}

ANITERM_EXPORT int aniterm_write_all(int fd, const char *buf, size_t n);

/* Writes one frame (plus optional overlay such as subtitles/HUD) inside a SINGLE synchronized-update (?2026h..l)
 * sequence with trailing SGR reset, eliminating bottom-row HUD/subtitle flicker. */
ANITERM_EXPORT int aniterm_write_frame_ext(int fd, const char *buf, size_t n, const char *overlay, size_t overlay_n) {
    if (n == 0 && overlay_n == 0) return 0;
    static const char begin[] = "\x1b[?2026h", end[] = "\x1b[0m\x1b[?2026l";
#ifdef _WIN32
    size_t total = (sizeof begin - 1) + n + overlay_n + (sizeof end - 1);
    char stack_buf[65536];
    char *tmp = total <= sizeof stack_buf ? stack_buf : (char *)malloc(total);
    if (tmp) {
        char *q = tmp;
        memcpy(q, begin, sizeof begin - 1); q += sizeof begin - 1;
        if (n > 0) { memcpy(q, buf, n); q += n; }
        if (overlay_n > 0) { memcpy(q, overlay, overlay_n); q += overlay_n; }
        memcpy(q, end, sizeof end - 1);
        int rc = aniterm_write_all(fd, tmp, total);
        if (tmp != stack_buf) free(tmp);
        return rc;
    }
    if (aniterm_write_all(fd, begin, sizeof begin - 1) < 0) return -1;
    if (n > 0 && aniterm_write_all(fd, buf, n) < 0) return -1;
    if (overlay_n > 0 && aniterm_write_all(fd, overlay, overlay_n) < 0) return -1;
    return aniterm_write_all(fd, end, sizeof end - 1);
#else
    struct iovec parts[4];
    int count = 0;
    parts[count++] = (struct iovec){(void *)begin, sizeof begin - 1};
    if (n > 0) parts[count++] = (struct iovec){(void *)buf, n};
    if (overlay_n > 0) parts[count++] = (struct iovec){(void *)overlay, overlay_n};
    parts[count++] = (struct iovec){(void *)end, sizeof end - 1};
    struct iovec *iov = parts;
    while (count) {
        ssize_t w = writev(fd, iov, count);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) { /* no progress and no error would loop forever */
            errno = EIO;
            return -1;
        }
        while (count && (size_t)w >= iov->iov_len) {
            w -= (ssize_t)iov->iov_len;
            iov++;
            count--;
        }
        if (count) {
            iov->iov_base = (char *)iov->iov_base + w;
            iov->iov_len -= (size_t)w;
        }
    }
    return 0;
#endif
}

ANITERM_EXPORT int aniterm_write_frame(int fd, const char *buf, size_t n) {
    return aniterm_write_frame_ext(fd, buf, n, NULL, 0);
}

/* Writes all n bytes to fd, retrying short writes and EINTR; returns 0, or -1 with errno set. */
ANITERM_EXPORT int aniterm_write_all(int fd, const char *buf, size_t n) {
    while (n) {
#ifdef _WIN32
        int chunk = n > 0x40000000u ? 0x40000000 : (int)n;
        int w = _write(fd, buf, (unsigned int)chunk);
#else
        ssize_t w = write(fd, buf, n);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) { /* no progress and no error would loop forever */
            errno = EIO;
            return -1;
        }
        buf += w;
        n -= (size_t)w;
    }
    return 0;
}

/* Reads exactly n bytes from fd; returns 1 on success, 0 at end of stream, -1 on error with errno set. */
ANITERM_EXPORT int aniterm_read_exact(int fd, char *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
#ifdef _WIN32
        int chunk = (n - got) > 0x40000000u ? 0x40000000 : (int)(n - got);
        int r = _read(fd, buf + got, (unsigned int)chunk);
#else
        ssize_t r = read(fd, buf + got, n - got);
#endif
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            if (got == 0) return 0;
            errno = EIO; /* stream ended mid-frame */
            return -1;
        }
        got += (size_t)r;
    }
    return 1;
}

ANITERM_EXPORT size_t aniterm_ansi_capacity(int rows, int cols) {
    return (size_t)rows * ((size_t)cols * MAX_CELL_BYTES + MAX_ROW_END_BYTES) + 16;
}

/* glyph_utf8 holds each glyph's UTF-8 bytes in a 4-byte slot; glyph_len gives how many are used. */
ANITERM_EXPORT size_t aniterm_ansi(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, int rows, int cols,
                                   const char *glyph_utf8, const uint8_t *glyph_len, char *out) {
    if (!g_lut_ready) init_u8_lut();
    char *p = out;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            const uint8_t *f = fg + 3 * i, *b = bg + 3 * i;
            if (c == 0 || memcmp(f, f - 3, 3) != 0 || memcmp(b, b - 3, 3) != 0) {
                memcpy(p, "\x1b[38;2;", 7);
                p = put_rgb(p + 7, f);
                memcpy(p, ";48;2;", 6);
                p = put_rgb(p + 6, b);
                *p++ = 'm';
            }
            memcpy(p, glyph_utf8 + 4 * glyph[i], 4);
            p += glyph_len[glyph[i]];
        }
        memcpy(p, "\x1b[0m\n", 5);
        p += 5;
    }
    return (size_t)(p - out);
}

/* Bit-exact float32 cell rasterizer matching aniterm.cells.render (rintf(m*fg + (1-m)*bg), 0-LSB parity).
 * Writes directly into a contiguous (rows*12, cols*6, 3) uint8 buffer for fast export & snapshots. */
ANITERM_EXPORT int aniterm_render_cells_rgb(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                                            const float *alpha_masks, int n_glyphs, int rows, int cols,
                                            uint8_t *out_rgb) {
    if (!glyph || !fg || !bg || !alpha_masks || !out_rgb || n_glyphs <= 0 || rows < 0 || cols < 0) {
        return -1;
    }
    const size_t stride_b = (size_t)cols * 6u * 3u;
    for (int r = 0; r < rows; r++) {
        uint8_t *row_out = out_rgb + (size_t)r * 12u * stride_b;
        size_t row_off = (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) {
            size_t idx = row_off + (size_t)c;
            int64_t g = glyph[idx];
            if ((uint64_t)g >= (uint64_t)n_glyphs) g = 0;
            const float *gm = alpha_masks + (size_t)g * 72u;
            const float f0 = (float)fg[3 * idx + 0];
            const float f1 = (float)fg[3 * idx + 1];
            const float f2 = (float)fg[3 * idx + 2];
            const float b0 = (float)bg[3 * idx + 0];
            const float b1 = (float)bg[3 * idx + 1];
            const float b2 = (float)bg[3 * idx + 2];
            uint8_t *cell_out = row_out + (size_t)c * 18u;
            for (int y = 0; y < 12; y++) {
                uint8_t *dst = cell_out + (size_t)y * stride_b;
                const float *my = gm + (size_t)y * 6u;
                for (int x = 0; x < 6; x++) {
                    float m = my[x];
                    float om = 1.0f - m;
                    float r_v = rintf(m * f0 + om * b0);
                    float g_v = rintf(m * f1 + om * b1);
                    float b_v = rintf(m * f2 + om * b2);
                    dst[x * 3 + 0] = (uint8_t)(r_v < 0.0f ? 0.0f : (r_v > 255.0f ? 255.0f : r_v));
                    dst[x * 3 + 1] = (uint8_t)(g_v < 0.0f ? 0.0f : (g_v > 255.0f ? 255.0f : g_v));
                    dst[x * 3 + 2] = (uint8_t)(b_v < 0.0f ? 0.0f : (b_v > 255.0f ? 255.0f : b_v));
                }
            }
        }
    }
    return 0;
}

static int32_t find_glyph(uint32_t key, const uint32_t *sorted_keys, const int32_t *sorted_idx, int n_glyphs) {
    int lo = 0, hi = n_glyphs - 1;
    while (lo <= hi) {
        int mid = lo + ((hi - lo) >> 1);
        uint32_t mk = sorted_keys[mid];
        if (mk == key) return sorted_idx[mid];
        if (mk < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int utf8_char_len(uint8_t b0) {
    if (b0 < 0x80) return 1;
    if ((b0 & 0xE0) == 0xC0) return 2;
    if ((b0 & 0xF0) == 0xE0) return 3;
    if ((b0 & 0xF8) == 0xF0) return 4;
    return -1;
}

/* Fast SGR-coloured ANSI text parser matching ansi.parse_ansi.
 * sorted_keys/sorted_idx map big-endian packed 4-byte padded UTF-8 sequences to glyph indices.
 * Returns 0 on success, -1 on SGR/syntax error, -2 on unknown glyph, -3 on out-of-bounds cell. */
ANITERM_EXPORT int aniterm_parse_ansi(const char *text, size_t len, int rows, int cols, const uint32_t *sorted_keys,
                                      const int32_t *sorted_idx, int n_glyphs, int64_t *glyph, uint8_t *fg_out,
                                      uint8_t *bg_out) {
    if (rows <= 0 || cols <= 0 || n_glyphs <= 0 || !text || !glyph || !fg_out || !bg_out) return -1;
    uint8_t fg[3] = {255, 255, 255};
    uint8_t bg[3] = {0, 0, 0};
    int reverse = 0;
    int r = 0, c = 0;
    size_t pos = 0;

    memset(glyph, 0, (size_t)rows * (size_t)cols * sizeof(int64_t));
    memset(fg_out, 0, (size_t)rows * (size_t)cols * 3);
    memset(bg_out, 0, (size_t)rows * (size_t)cols * 3);

    while (pos < len) {
        if (text[pos] == '\x1b' && pos + 1 < len && text[pos + 1] == '[') {
            size_t q = pos + 2;
            int codes[32];
            int n_codes = 0;
            if (q < len && text[q] == 'm') {
                codes[n_codes++] = 0;
                q++;
            } else {
                while (q < len && text[q] != 'm') {
                    if (text[q] < '0' || text[q] > '9') return -1;
                    unsigned val = 0;
                    while (q < len && text[q] >= '0' && text[q] <= '9') {
                        if (val > 1000000) return -1;
                        val = val * 10 + (unsigned)(text[q] - '0');
                        q++;
                    }
                    if (n_codes >= 32) return -1;
                    codes[n_codes++] = (int)val;
                    if (q < len && text[q] == ';') {
                        q++;
                        if (q >= len || text[q] == 'm') return -1; /* trailing ';' -> int('') ValueError */
                    } else if (q >= len || text[q] != 'm') {
                        return -1;
                    }
                }
                if (q >= len || text[q] != 'm') return -1;
                q++;
            }
            for (int i = 0; i < n_codes; i++) {
                int code = codes[i];
                if (code == 0) {
                    fg[0] = 255; fg[1] = 255; fg[2] = 255;
                    bg[0] = 0; bg[1] = 0; bg[2] = 0;
                    reverse = 0;
                } else if (code == 7) {
                    reverse = 1;
                } else if (code == 27) {
                    reverse = 0;
                } else if (code == 39) {
                    fg[0] = 255; fg[1] = 255; fg[2] = 255;
                } else if (code == 49) {
                    bg[0] = 0; bg[1] = 0; bg[2] = 0;
                } else if (code == 38 || code == 48) {
                    if (i + 4 >= n_codes || codes[i + 1] != 2) return -1;
                    for (int k = 2; k <= 4; k++) {
                        if (codes[i + k] < 0 || codes[i + k] > 255) return -1;
                    }
                    uint8_t *dst = (code == 38) ? fg : bg;
                    dst[0] = (uint8_t)codes[i + 2];
                    dst[1] = (uint8_t)codes[i + 3];
                    dst[2] = (uint8_t)codes[i + 4];
                    i += 4;
                } else {
                    return -1;
                }
            }
            pos = q;
            continue;
        }
        if (text[pos] == '\n') {
            r++;
            c = 0;
            pos++;
            continue;
        }
        int clen = utf8_char_len((uint8_t)text[pos]);
        if (clen < 0 || pos + (size_t)clen > len) return -1;
        uint8_t buf[4] = {0, 0, 0, 0};
        for (int k = 0; k < clen; k++) buf[k] = (uint8_t)text[pos + (size_t)k];
        uint32_t key = ((uint32_t)buf[0] << 24) | ((uint32_t)buf[1] << 16) | ((uint32_t)buf[2] << 8) | buf[3];
        int32_t gidx = find_glyph(key, sorted_keys, sorted_idx, n_glyphs);
        if (gidx < 0) return -2;
        if (r < 0 || r >= rows || c < 0 || c >= cols) return -3;
        size_t idx = (size_t)r * (size_t)cols + (size_t)c;
        glyph[idx] = gidx;
        const uint8_t *sfg = reverse ? bg : fg;
        const uint8_t *sbg = reverse ? fg : bg;
        memcpy(fg_out + 3 * idx, sfg, 3);
        memcpy(bg_out + 3 * idx, sbg, 3);
        c++;
        pos += (size_t)clen;
    }
    return 0;
}

/* Zero-allocation C port of aniterm.demo.generate_demo_frame (uint8 RGB24, 0 temp buffers):
 * twilight sky gradient + moving glowing sun + 3 rotating cyan katana blades with dark outline
 * + 2 cel-shaded mountain silhouettes. */
ANITERM_EXPORT void aniterm_generate_demo_frame(int frame_idx, int height, int width, float fps, uint8_t *out_rgb) {
    if (!out_rgb || height <= 0 || width <= 0) return;
    const double fps_d = (fps > 0.0f) ? (double)fps : 24.0;
    const double t = (double)frame_idx / fps_d;
    const double aspect = (double)width / (height > 1 ? (double)height : 1.0);
    const double pi = 3.14159265358979323846;

    const float sun_x = (float)(0.25 * sin(t * 0.6));
    const float sun_y = (float)(0.08 + 0.06 * cos(t * 0.5));
    const double ang = t * 1.15;
    const float ca = (float)cos(ang);
    const float sa = (float)sin(ang);
    float ca2[3], sa2[3];
    for (int k = 0; k < 3; k++) {
        double a = (double)k * (pi / 3.0);
        ca2[k] = (float)cos(a);
        sa2[k] = (float)sin(a);
    }

    const float t_m1a = (float)(t * 0.45);
    const float t_m1b = (float)(t * 0.3);
    const float t_m2a = (float)(t * 0.9);
    const float t_m2b = (float)(t * 0.5);

    const double inv_hm1 = (height > 1) ? (2.0 / (double)(height - 1)) : 0.0;
    const double inv_wm1 = (width > 1) ? ((2.0 * aspect) / (double)(width - 1)) : 0.0;

    for (int yi = 0; yi < height; yi++) {
        const float y = (height > 1) ? (float)(-1.0 + (double)yi * inv_hm1) : -1.0f;
        float sky_t = (y + 1.0f) * 0.5f;
        if (sky_t < 0.0f) sky_t = 0.0f;
        else if (sky_t > 1.0f) sky_t = 1.0f;

        float sr, sg, sb;
        if (sky_t < 0.58f) {
            float u = sky_t / 0.58f;
            sr = 14.0f + (185.0f - 14.0f) * u;
            sg = 20.0f + (56.0f - 20.0f) * u;
            sb = 48.0f + (102.0f - 48.0f) * u;
        } else {
            float u = (sky_t - 0.58f) / 0.42f;
            sr = 185.0f + (255.0f - 185.0f) * u;
            sg = 56.0f + (168.0f - 56.0f) * u;
            sb = 102.0f + (76.0f - 102.0f) * u;
        }

        const float dy = y - sun_y;
        const float dy2 = dy * dy;
        const float neg_dy_sa = -dy * sa;
        const float dy_ca = dy * ca;
        uint8_t *row_out = out_rgb + (size_t)yi * (size_t)width * 3u;

        for (int xi = 0; xi < width; xi++) {
            const float x = (width > 1) ? (float)(-aspect + (double)xi * inv_wm1) : (float)(-aspect);
            const float dx = x - sun_x;
            const float r2 = dx * dx + dy2;
            const float halo = expf(-r2 * 4.5f);

            float pr = sr + halo * 120.0f;
            float pg = sg + halo * 75.0f;
            float pb = sb + halo * 40.0f;
            if (pr > 255.0f) pr = 255.0f; else if (pr < 0.0f) pr = 0.0f;
            if (pg > 255.0f) pg = 255.0f; else if (pg < 0.0f) pg = 0.0f;
            if (pb > 255.0f) pb = 255.0f; else if (pb < 0.0f) pb = 0.0f;

            if (r2 < 0.075f) {
                pr = 255.0f; pg = 244.0f; pb = 214.0f;
            } else if (r2 < 0.095f) {
                pr = 255.0f; pg = 210.0f; pb = 130.0f;
            }

            const float rx = dx * ca + neg_dy_sa;
            const float ry = dx * sa + dy_ca;
            for (int k = 0; k < 3; k++) {
                float d = fabsf(rx * ca2[k] + ry * sa2[k]);
                float along = rx * (-sa2[k]) + ry * ca2[k];
                if (d < 0.032f && along > 0.14f && along < 1.35f) {
                    pr = 56.0f; pg = 215.0f; pb = 255.0f;
                } else if (d >= 0.032f && d < 0.048f && along > 0.13f && along < 1.36f) {
                    pr = 12.0f; pg = 18.0f; pb = 34.0f;
                }
            }

            const float m1 = 0.42f + 0.18f * sinf(x * 2.1f + t_m1a) + 0.07f * cosf(x * 5.2f - t_m1b);
            if (y > m1) {
                pr = 24.0f; pg = 22.0f; pb = 44.0f;
            }
            if (y > m1 - 0.025f && y <= m1 + 0.015f) {
                pr = 255.0f; pg = 122.0f; pb = 69.0f;
            }

            const float m2 = 0.64f + 0.12f * cosf(x * 3.0f - t_m2a) + 0.05f * sinf(x * 7.5f + t_m2b);
            if (y > m2) {
                pr = 10.0f; pg = 12.0f; pb = 24.0f;
            }
            if (y > m2 - 0.022f && y <= m2 + 0.012f) {
                pr = 10.0f; pg = 10.0f; pb = 18.0f;
            }

            if (pr < 0.0f) pr = 0.0f; else if (pr > 255.0f) pr = 255.0f;
            if (pg < 0.0f) pg = 0.0f; else if (pg > 255.0f) pg = 255.0f;
            if (pb < 0.0f) pb = 0.0f; else if (pb > 255.0f) pb = 255.0f;
            row_out[xi * 3 + 0] = (uint8_t)pr;
            row_out[xi * 3 + 1] = (uint8_t)pg;
            row_out[xi * 3 + 2] = (uint8_t)pb;
        }
    }
}

/* Fast integer C kernel for A/B split-screen left-half half-block ('▀', 6x6 upper/lower average).
 * Mutates caller-owned copies of glyph (int64), fg (uint8[R*C*3]), bg (uint8[R*C*3]) for cols [0, cols/2). */
ANITERM_EXPORT void aniterm_half_block_left(const uint8_t *frame_rgb, int rows, int cols, int64_t hb_idx,
                                            int64_t *glyph, uint8_t *fg, uint8_t *bg) {
    if (!frame_rgb || !glyph || !fg || !bg || rows <= 0 || cols < 2) return;
    const int mid = cols / 2;
    const int stride_px = cols * 6;
    const int stride_b = stride_px * 3;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row_top = frame_rgb + (size_t)r * 12 * (size_t)stride_b;
        const uint8_t *row_bot = row_top + (size_t)6 * (size_t)stride_b;
        int64_t *g_row = glyph + (size_t)r * (size_t)cols;
        uint8_t *f_row = fg + (size_t)r * (size_t)cols * 3;
        uint8_t *b_row = bg + (size_t)r * (size_t)cols * 3;
        for (int c = 0; c < mid; c++) {
            uint32_t tr = 0, tg = 0, tb = 0;
            uint32_t br = 0, bg_s = 0, bb = 0;
            const uint8_t *pt = row_top + (size_t)c * 18;
            const uint8_t *pb = row_bot + (size_t)c * 18;
            for (int y = 0; y < 6; y++) {
                const uint8_t *lt = pt + (size_t)y * (size_t)stride_b;
                const uint8_t *lb = pb + (size_t)y * (size_t)stride_b;
                for (int x = 0; x < 18; x += 3) {
                    tr += lt[x];     tg += lt[x + 1]; tb += lt[x + 2];
                    br += lb[x];     bg_s += lb[x + 1]; bb += lb[x + 2];
                }
            }
            g_row[c] = hb_idx;
            f_row[c * 3 + 0] = (uint8_t)((tr + 18u) / 36u);
            f_row[c * 3 + 1] = (uint8_t)((tg + 18u) / 36u);
            f_row[c * 3 + 2] = (uint8_t)((tb + 18u) / 36u);
            b_row[c * 3 + 0] = (uint8_t)((br + 18u) / 36u);
            b_row[c * 3 + 1] = (uint8_t)((bg_s + 18u) / 36u);
            b_row[c * 3 + 2] = (uint8_t)((bb + 18u) / 36u);
        }
    }
}

/* Sets prev_glyph[r*cols .. (r+1)*cols - 1] = -1 for each valid row index r in row_indices[0..n_rows). */
ANITERM_EXPORT void aniterm_invalidate_rows(int64_t *prev_glyph, int rows, int cols,
                                            const int32_t *row_indices, int n_rows) {
    if (!prev_glyph || !row_indices || rows <= 0 || cols <= 0 || n_rows <= 0) return;
    for (int i = 0; i < n_rows; i++) {
        int32_t r = row_indices[i];
        if (r < 0 || r >= rows) continue;
        int64_t *row = prev_glyph + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) {
            row[c] = -1;
        }
    }
}

/* Computes exact MAE and max absolute byte difference between two RGB buffers (for zero-NumPy parity checks). */
ANITERM_EXPORT void aniterm_rgb_diff_stats(const uint8_t *a, const uint8_t *b, size_t n_bytes,
                                           double *out_mae, int *out_max) {
    if (!a || !b || n_bytes == 0) {
        if (out_mae) *out_mae = 0.0;
        if (out_max) *out_max = 0;
        return;
    }
    uint64_t sum = 0;
    int max_d = 0;
    for (size_t i = 0; i < n_bytes; i++) {
        int d = (int)a[i] - (int)b[i];
        if (d < 0) d = -d;
        sum += (uint64_t)d;
        if (d > max_d) max_d = d;
    }
    if (out_mae) *out_mae = (double)sum / (double)n_bytes;
    if (out_max) *out_max = max_d;
}
