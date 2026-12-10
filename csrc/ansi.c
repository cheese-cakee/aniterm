/* Truecolor ANSI encoding (full frames and frame diffs, byte-identical to aniterm.ansi) and the player's fd I/O.
 * v3: canon_solid (fg ~= bg -> space), 4-state (orientation, reverse 7m/27m) row Viterbi DP,
 * branchless 4-byte U8Lut decimal formatting, AVX2 fast unchanged-cell pre-scan, and batch diff API for RL. */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* Longest output per cell: SGR with 27;38;2;...;48;2;...m (39B) + 4-byte UTF-8 glyph = 43B, rounded to 48B. */
#define MAX_CELL_BYTES 48
#define MAX_ROW_END_BYTES 8

/* A cursor move to a row and column below 1000 is at most 10 bytes. */
#define MAX_MOVE_BYTES 10

/* Stack workspace threshold for per-row DP and emitted-cell tracking. */
#define STACK_ROW_COLS 1024

typedef struct {
    char s[4];
    uint8_t len;
} U8Lut;

static U8Lut g_u8_lut[256];
static int g_lut_ready = 0;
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
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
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

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
__attribute__((target("avx2")))
static inline int avx2_glyph4_eq(const int64_t *a, const int64_t *b) {
    __m256i g4 = _mm256_loadu_si256((const __m256i *)a);
    __m256i pg4 = _mm256_loadu_si256((const __m256i *)b);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi64(g4, pg4)) == -1;
}
#elif defined(__AVX2__)
static inline int avx2_glyph4_eq(const int64_t *a, const int64_t *b) {
    __m256i g4 = _mm256_loadu_si256((const __m256i *)a);
    __m256i pg4 = _mm256_loadu_si256((const __m256i *)b);
    return _mm256_movemask_epi8(_mm256_cmpeq_epi64(g4, pg4)) == -1;
}
#endif

static inline char *put_rgb(char *p, const uint8_t *rgb) {
    /* Branchless 4-byte copies include the trailing ';' for r and g; caller writes terminator after b. */
    uint32_t w;
    memcpy(&w, g_u8_lut[rgb[0]].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[rgb[0]].len + 1;
    memcpy(&w, g_u8_lut[rgb[1]].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[rgb[1]].len + 1;
    memcpy(&w, g_u8_lut[rgb[2]].s, 4);
    memcpy(p, &w, 4);
    p += g_u8_lut[rgb[2]].len;
    return p;
}

static inline char *put_uint(char *p, unsigned v) {
    if (v < 256) {
        uint32_t w;
        memcpy(&w, g_u8_lut[v].s, 4);
        memcpy(p, &w, 4);
        return p + g_u8_lut[v].len;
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

static inline char *put_sgr(char *p, int send_rev, int send_fg, int send_bg, const uint8_t *f, const uint8_t *b) {
    if (!send_rev && !send_fg && !send_bg) return p;
    *p++ = '\x1b';
    *p++ = '[';
    int started = 0;
    if (send_rev) {
        if (send_rev == 1) {
            *p++ = '7';
        } else {
            *p++ = '2';
            *p++ = '7';
        }
        started = 1;
    }
    if (send_fg) {
        if (started) *p++ = ';';
        memcpy(p, "38;2;", 5);
        p = put_rgb(p + 5, f);
        started = 1;
    }
    if (send_bg) {
        if (started) *p++ = ';';
        memcpy(p, "48;2;", 5);
        p = put_rgb(p + 5, b);
    }
    *p++ = 'm';
    return p;
}

size_t aniterm_ansi_diff_capacity(int rows, int cols) {
    /* +16 slack covers optional trailing \x1b[27m and branchless 4-byte LUT stores at end of buffer. */
    return (size_t)rows * (size_t)cols * (MAX_MOVE_BYTES + MAX_CELL_BYTES) + 16;
}

static inline int within_colour(const uint8_t *a, const uint8_t *b, int tolerance, int perceptual) {
    if (tolerance == 0) return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    if (!perceptual) {
        return abs((int)a[0] - (int)b[0]) <= tolerance
               && abs((int)a[1] - (int)b[1]) <= tolerance
               && abs((int)a[2] - (int)b[2]) <= tolerance;
    }
    int dr = (int)a[0] - (int)b[0];
    int dg = (int)a[1] - (int)b[1];
    int db = (int)a[2] - (int)b[2];
    int rm = ((int)a[0] + (int)b[0]) >> 1;
    int64_t d2 = ((int64_t)(512 + rm) * dr * dr + (int64_t)1024 * dg * dg + (int64_t)(767 - rm) * db * db) >> 8;
    return d2 <= (int64_t)9 * tolerance * tolerance;
}

static inline int digits(unsigned v) { return v >= 1000 ? 4 : v >= 100 ? 3 : v >= 10 ? 2 : 1; }

static inline int rgb_bytes(const uint8_t *c) {
    return (int)g_u8_lut[c[0]].len + (int)g_u8_lut[c[1]].len + (int)g_u8_lut[c[2]].len + 2;
}

/* Length of combined CSI SGR sequence: "\x1b[" + [7|27] + [38;2;rgb] + [48;2;rgb] + "m". */
static inline int sgr_code_bytes(int send_rev, int send_fg, int send_bg, const uint8_t *f, const uint8_t *b) {
    int n = 0, sum = 0;
    if (send_rev) {
        sum += send_rev; /* 1 for "7", 2 for "27" */
        n++;
    }
    if (send_fg) {
        sum += 5 + rgb_bytes(f);
        n++;
    }
    if (send_bg) {
        sum += 5 + rgb_bytes(b);
        n++;
    }
    if (!n) return 0;
    return 3 + sum + (n - 1);
}

/* Emit the shortest cursor move from `cursor` to (r, c), where cursor < 0 indicates unknown / pending-wrap. */
static inline char *emit_move(char *p, long cursor, int r, int c, int cols, int top, int left) {
    if (cursor == (long)r * cols + c) return p;
    if (cursor >= 0) {
        int cur_r = (int)(cursor / cols);
        int cur_c = (int)(cursor % cols);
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
    int have_fg;
    int have_bg;
    uint8_t fg[3];
    uint8_t bg[3];
} DPState;

static inline int dp_better(int cost_a, int comp_a, int rev_a, int first_a,
                            int cost_b, int comp_b, int rev_b, int first_b) {
    if (cost_a != cost_b) return cost_a < cost_b;
    if (comp_a != comp_b) return comp_a < comp_b;
    if (rev_a != rev_b) return rev_a < rev_b;
    return first_a < first_b;
}

typedef struct {
    int col;
    int64_t og;
    uint8_t shows;
    uint8_t rev;
    uint8_t send_rev;
    uint8_t send_fg;
    uint8_t send_bg;
    uint8_t req_f[3];
    uint8_t req_b[3];
    uint8_t vfg[3];
    uint8_t vbg[3];
} EmittedCell;

/* Helper: does candidate colour `cand` satisfy the cell's required colour within tolerance?
 * For canonicalized solid cells (is_canon == 1), cand must be within tolerance of BOTH original fg and bg
 * so every blended pixel in the cell remains strictly within tolerance. */
static inline int colour_ok(const uint8_t *cand, const uint8_t *target, int is_canon,
                            const uint8_t *orig_f, const uint8_t *orig_b, int tolerance, int perceptual) {
    if (is_canon) {
        return within_colour(cand, orig_f, tolerance, perceptual)
               && within_colour(cand, orig_b, tolerance, perceptual);
    }
    return within_colour(cand, target, tolerance, perceptual);
}

/* Changed cells only, with shortest cursor moves, optional canon_solid (fg ~= bg -> space),
 * 2-state or 4-state (orientation, reverse 7m/27m) row Viterbi DP, and REP run-length compression.
 * Returns (size_t)-1 if any glyph index is outside [0, n_glyphs). Byte-identical to aniterm.ansi.to_ansi_diff. */
size_t aniterm_ansi_diff(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, const int64_t *prev_glyph,
                         const uint8_t *prev_fg, const uint8_t *prev_bg, int rows, int cols, int top, int left,
                         int tolerance, int n_glyphs, int perceptual, int use_rep, int use_reverse, int canon_solid,
                         const char *glyph_utf8, const uint8_t *glyph_len, const int32_t *glyph_comp,
                         const uint8_t *glyph_shows, char *out, int64_t *shown_glyph, uint8_t *shown_fg,
                         uint8_t *shown_bg, int32_t *cell_bytes) {
    if (n_glyphs <= 0 || rows < 0 || cols < 0) return (size_t)-1;
    size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; i++) {
        if ((uint64_t)glyph[i] >= (uint64_t)n_glyphs) return (size_t)-1;
    }

    int stack_changed[STACK_ROW_COLS];
    uint8_t stack_canon[STACK_ROW_COLS];
    uint8_t stack_back[STACK_ROW_COLS * 4];
    uint8_t stack_chosen[STACK_ROW_COLS];
    EmittedCell stack_em[STACK_ROW_COLS];

    int *changed_cols = stack_changed;
    uint8_t *changed_canon = stack_canon;
    uint8_t *back = stack_back;
    uint8_t *chosen_s = stack_chosen;
    EmittedCell *em = stack_em;
    int heap_alloc = 0;
    if (cols > STACK_ROW_COLS) {
        changed_cols = malloc((size_t)cols * sizeof(int));
        changed_canon = malloc((size_t)cols * sizeof(uint8_t));
        back = malloc((size_t)cols * 4 * sizeof(uint8_t));
        chosen_s = malloc((size_t)cols * sizeof(uint8_t));
        em = malloc((size_t)cols * sizeof(EmittedCell));
        if (!changed_cols || !changed_canon || !back || !chosen_s || !em) {
            free(changed_cols);
            free(changed_canon);
            free(back);
            free(chosen_s);
            free(em);
            errno = ENOMEM;
            return (size_t)-1;
        }
        heap_alloc = 1;
    }

    char *p = out;
    long cursor = -1;                 /* cell index the terminal cursor is on, or -1 if unknown / pending-wrap */
    uint8_t cur_fg[3] = {0, 0, 0};    /* terminal SGR foreground/background registers */
    uint8_t cur_bg[3] = {0, 0, 0};
    int have_fg = 0, have_bg = 0, cur_rev = 0;
    int n_states = use_reverse ? 4 : 2;
    int can_canon = canon_solid && (glyph_shows[0] == 2);
    if (!g_lut_ready) init_u8_lut();
    size_t last_emitted_idx = (size_t)-1;

    for (int r = 0; r < rows; r++) {
        int m = 0;
        size_t row_off = (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; ) {
#if (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)) || defined(__AVX2__)
            if (g_has_avx2 && prev_glyph && c + 4 <= cols) {
                size_t i4 = row_off + (size_t)c;
                if (avx2_glyph4_eq(glyph + i4, prev_glyph + i4)
                    && memcmp(fg + 3 * i4, prev_fg + 3 * i4, 12) == 0
                    && memcmp(bg + 3 * i4, prev_bg + 3 * i4, 12) == 0) {
                    memcpy(shown_glyph + i4, prev_glyph + i4, 4 * sizeof(int64_t));
                    memcpy(shown_fg + 3 * i4, prev_fg + 3 * i4, 12);
                    memcpy(shown_bg + 3 * i4, prev_bg + 3 * i4, 12);
                    if (cell_bytes) memset(cell_bytes + i4, 0, 4 * sizeof(int32_t));
                    c += 4;
                    continue;
                }
            }
#endif
            size_t i = row_off + (size_t)c;
            const uint8_t *fi = fg + 3 * i, *bi = bg + 3 * i;
            int64_t g0 = glyph[i];
            int unchanged = 0;
            int is_canon = 0;

            if (prev_glyph) {
                int64_t pg = prev_glyph[i];
                const uint8_t *pf = prev_fg + 3 * i, *pb = prev_bg + 3 * i;
                int shows0 = glyph_shows[g0];
                if (g0 == pg
                    && (!(shows0 & 1) || within_colour(fi, pf, tolerance, perceptual))
                    && (!(shows0 & 2) || within_colour(bi, pb, tolerance, perceptual))) {
                    unchanged = 1;
                } else {
                    int64_t cg = glyph_comp[g0];
                    if (cg >= 0 && cg == pg) {
                        int shows1 = glyph_shows[cg];
                        unchanged = (!(shows1 & 1) || within_colour(bi, pf, tolerance, perceptual))
                                    && (!(shows1 & 2) || within_colour(fi, pb, tolerance, perceptual));
                    }
                    if (!unchanged && can_canon && shows0 == 3 && within_colour(fi, bi, tolerance, perceptual)) {
                        is_canon = 1;
                        int64_t space_comp = glyph_comp[0];
                        if (pg == 0) {
                            unchanged = within_colour(pb, fi, tolerance, perceptual)
                                        && within_colour(pb, bi, tolerance, perceptual);
                        } else if (space_comp >= 0 && pg == space_comp) {
                            unchanged = within_colour(pf, fi, tolerance, perceptual)
                                        && within_colour(pf, bi, tolerance, perceptual);
                        }
                    }
                }
            } else {
                is_canon = can_canon && (glyph_shows[g0] == 3) && within_colour(fi, bi, tolerance, perceptual);
            }
            if (unchanged) {
                shown_glyph[i] = prev_glyph[i];
                memcpy(shown_fg + 3 * i, prev_fg + 3 * i, 3);
                memcpy(shown_bg + 3 * i, prev_bg + 3 * i, 3);
                if (cell_bytes) cell_bytes[i] = 0;
            } else {
                changed_cols[m] = c;
                changed_canon[m] = (uint8_t)is_canon;
                m++;
            }
            c++;
        }
        if (m == 0) continue;

        /* 2-state or 4-state row Viterbi DP over (orientation o in {0,1}, reverse rev in {0,1}). */
        DPState dp[4];
        for (int s = 0; s < n_states; s++) dp[s].valid = 0;
        for (int t = 0; t < m; t++) {
            int col = changed_cols[t];
            int is_canon = changed_canon[t];
            size_t i = row_off + (size_t)col;
            const uint8_t *fi = fg + 3 * i, *bi = bg + 3 * i;
            uint8_t mid[3];
            int64_t og[2];
            const uint8_t *of[2], *ob[2];
            if (is_canon) {
                mid[0] = (uint8_t)(((int)fi[0] + (int)bi[0]) >> 1);
                mid[1] = (uint8_t)(((int)fi[1] + (int)bi[1]) >> 1);
                mid[2] = (uint8_t)(((int)fi[2] + (int)bi[2]) >> 1);
                og[0] = 0;
                og[1] = glyph_comp[0];
                of[0] = ob[0] = of[1] = ob[1] = mid;
            } else {
                og[0] = glyph[i];
                og[1] = glyph_comp[og[0]];
                of[0] = fi;
                ob[0] = bi;
                of[1] = bi;
                ob[1] = fi;
            }
            int options = og[1] >= 0 ? 2 : 1;
            DPState next_dp[4];

            for (int s = 0; s < n_states; s++) {
                int o = s & 1, rev = (s >> 1) & 1;
                if (o >= options) {
                    next_dp[s].valid = 0;
                    back[t * 4 + s] = 0;
                    continue;
                }
                int shows = glyph_shows[og[o]];
                int glen = glyph_len[og[o]];
                const uint8_t *req_f = rev ? ob[o] : of[o];
                const uint8_t *req_b = rev ? of[o] : ob[o];
                int req_sf = (shows & (rev ? 2 : 1)) != 0;
                int req_sb = (shows & (rev ? 1 : 2)) != 0;

                if (t == 0) {
                    int sfg = req_sf && !(have_fg && colour_ok(cur_fg, req_f, is_canon, fi, bi, tolerance, perceptual));
                    int sbg = req_sb && !(have_bg && colour_ok(cur_bg, req_b, is_canon, fi, bi, tolerance, perceptual));
                    int srev = (rev == cur_rev) ? 0 : (rev ? 1 : 2);
                    next_dp[s].cost = sgr_code_bytes(srev, sfg, sbg, req_f, req_b) + glen;
                    next_dp[s].comp = o;
                    next_dp[s].rev_cnt = rev;
                    next_dp[s].first_s = s;
                    next_dp[s].valid = 1;
                    next_dp[s].have_fg = have_fg || sfg;
                    next_dp[s].have_bg = have_bg || sbg;
                    const uint8_t *nf = sfg ? req_f : cur_fg;
                    const uint8_t *nb = sbg ? req_b : cur_bg;
                    next_dp[s].fg[0] = nf[0]; next_dp[s].fg[1] = nf[1]; next_dp[s].fg[2] = nf[2];
                    next_dp[s].bg[0] = nb[0]; next_dp[s].bg[1] = nb[1]; next_dp[s].bg[2] = nb[2];
                    back[t * 4 + s] = 0;
                } else {
                    int best_valid = 0, best_prev = 0;
                    int best_cost = 0, best_comp = 0, best_rcnt = 0, best_first = 0;
                    int best_sfg = 0, best_sbg = 0;
                    int f_bytes = req_sf ? (5 + rgb_bytes(req_f)) : 0;
                    int b_bytes = req_sb ? (5 + rgb_bytes(req_b)) : 0;
                    for (int ps = 0; ps < n_states; ps++) {
                        if (!dp[ps].valid) continue;
                        int prev_rev = (ps >> 1) & 1;
                        int sfg = req_sf
                                  && !(dp[ps].have_fg
                                       && colour_ok(dp[ps].fg, req_f, is_canon, fi, bi, tolerance, perceptual));
                        int sbg = req_sb
                                  && !(dp[ps].have_bg
                                       && colour_ok(dp[ps].bg, req_b, is_canon, fi, bi, tolerance, perceptual));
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
                    next_dp[s].have_fg = dp[best_prev].have_fg || best_sfg;
                    next_dp[s].have_bg = dp[best_prev].have_bg || best_sbg;
                    const uint8_t *nf = best_sfg ? req_f : dp[best_prev].fg;
                    const uint8_t *nb = best_sbg ? req_b : dp[best_prev].bg;
                    next_dp[s].fg[0] = nf[0]; next_dp[s].fg[1] = nf[1]; next_dp[s].fg[2] = nf[2];
                    next_dp[s].bg[0] = nb[0]; next_dp[s].bg[1] = nb[1]; next_dp[s].bg[2] = nb[2];
                    back[t * 4 + s] = (uint8_t)best_prev;
                }
            }
            for (int s = 0; s < n_states; s++) dp[s] = next_dp[s];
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

        /* Replay chosen (orientation, reverse) states to populate emitted cells and terminal/shown state. */
        for (int t = 0; t < m; t++) {
            int col = changed_cols[t];
            int is_canon = changed_canon[t];
            size_t i = row_off + (size_t)col;
            int s = chosen_s[t], o = s & 1, rev = (s >> 1) & 1;
            const uint8_t *fi = fg + 3 * i, *bi = bg + 3 * i;
            uint8_t mid[3];
            int64_t og;
            const uint8_t *f, *b;
            if (is_canon) {
                mid[0] = (uint8_t)(((int)fi[0] + (int)bi[0]) >> 1);
                mid[1] = (uint8_t)(((int)fi[1] + (int)bi[1]) >> 1);
                mid[2] = (uint8_t)(((int)fi[2] + (int)bi[2]) >> 1);
                og = (o == 0) ? 0 : glyph_comp[0];
                f = mid;
                b = mid;
            } else {
                og = (o == 0) ? glyph[i] : glyph_comp[glyph[i]];
                f = (o == 0) ? fi : bi;
                b = (o == 0) ? bi : fi;
            }
            uint8_t shows = glyph_shows[og];
            const uint8_t *req_f = rev ? b : f;
            const uint8_t *req_b = rev ? f : b;
            int req_sf = (shows & (rev ? 2 : 1)) != 0;
            int req_sb = (shows & (rev ? 1 : 2)) != 0;
            int sfg = req_sf && !(have_fg && colour_ok(cur_fg, req_f, is_canon, fi, bi, tolerance, perceptual));
            int sbg = req_sb && !(have_bg && colour_ok(cur_bg, req_b, is_canon, fi, bi, tolerance, perceptual));
            int srev = (rev == cur_rev) ? 0 : (rev ? 1 : 2);

            if (sfg) { memcpy(cur_fg, req_f, 3); have_fg = 1; }
            if (sbg) { memcpy(cur_bg, req_b, 3); have_bg = 1; }
            cur_rev = rev;

            const uint8_t *vfg = (shows & 1) ? (rev ? cur_bg : cur_fg) : f;
            const uint8_t *vbg = (shows & 2) ? (rev ? cur_fg : cur_bg) : b;

            em[t].col = col;
            em[t].og = og;
            em[t].shows = shows;
            em[t].rev = (uint8_t)rev;
            em[t].send_rev = (uint8_t)srev;
            em[t].send_fg = (uint8_t)sfg;
            em[t].send_bg = (uint8_t)sbg;
            memcpy(em[t].req_f, req_f, 3);
            memcpy(em[t].req_b, req_b, 3);
            memcpy(em[t].vfg, vfg, 3);
            memcpy(em[t].vbg, vbg, 3);

            shown_glyph[i] = og;
            memcpy(shown_fg + 3 * i, vfg, 3);
            memcpy(shown_bg + 3 * i, vbg, 3);
            last_emitted_idx = i;
        }

        /* Emit row cells with optional REP (\x1b[{k}b) run-length compression. */
        int t = 0;
        while (t < m) {
            int run_len = 1;
            if (use_rep) {
                while (t + run_len < m) {
                    const EmittedCell *next = &em[t + run_len];
                    if (next->col != em[t + run_len - 1].col + 1) break;
                    if (next->og != em[t].og) break;
                    if (next->send_rev || next->send_fg || next->send_bg || next->rev != em[t].rev) break;
                    if ((em[t].shows & 1) && memcmp(next->vfg, em[t].vfg, 3) != 0) break;
                    if ((em[t].shows & 2) && memcmp(next->vbg, em[t].vbg, 3) != 0) break;
                    run_len++;
                }
            }
            int k = run_len - 1;
            int glen = glyph_len[em[t].og];
            int rep_cost = (k == 1) ? 3 : 3 + digits((unsigned)k);
            int do_rep = use_rep && run_len >= 2 && rep_cost < k * glen;

            char *cell_start = p;
            p = emit_move(p, cursor, r, em[t].col, cols, top, left);
            p = put_sgr(p, em[t].send_rev, em[t].send_fg, em[t].send_bg, em[t].req_f, em[t].req_b);
            memcpy(p, glyph_utf8 + 4 * em[t].og, (size_t)glen);
            p += glen;

            if (do_rep) {
                char *rep_start = p;
                *p++ = '\x1b';
                *p++ = '[';
                if (k > 1) p = put_uint(p, (unsigned)k);
                *p++ = 'b';
                int rep_bytes = (int)(p - rep_start);
                int end_col = em[t].col + run_len - 1;
                cursor = (end_col + 1 < cols) ? (long)r * cols + end_col + 1 : -1;
                if (cell_bytes) {
                    cell_bytes[row_off + (size_t)em[t].col] = (int32_t)(rep_start - cell_start);
                    int base = rep_bytes / k, rem = rep_bytes % k;
                    for (int j = 1; j <= k; j++) {
                        cell_bytes[row_off + (size_t)em[t + j].col] = (int32_t)(base + (j <= rem ? 1 : 0));
                    }
                }
                t += run_len;
            } else {
                cursor = (em[t].col + 1 < cols) ? (long)r * cols + em[t].col + 1 : -1;
                if (cell_bytes) cell_bytes[row_off + (size_t)em[t].col] = (int32_t)(p - cell_start);
                t += 1;
            }
        }
    }

    /* Always leave terminal reverse-video attribute off at frame end so standalone diffs never leak 7m. */
    if (cur_rev) {
        memcpy(p, "\x1b[27m", 5);
        p += 5;
        if (cell_bytes && last_emitted_idx != (size_t)-1) {
            cell_bytes[last_emitted_idx] += 5;
        }
    }

    if (heap_alloc) {
        free(changed_cols);
        free(changed_canon);
        free(back);
        free(chosen_s);
        free(em);
    }
    return (size_t)(p - out);
}

/* Batch exact ANSI diff for Stage-2 RL: computes per-cell wire bytes and exact snapped shown cells across a batch
 * of `batch` frames using a single reused scratch buffer. Returns 0 on success, -1 on error. */
int aniterm_ansi_diff_batch(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg,
                            const int64_t *prev_glyph, const uint8_t *prev_fg, const uint8_t *prev_bg,
                            int batch, int rows, int cols, int tolerance, int n_glyphs,
                            int perceptual, int use_rep, int use_reverse, int canon_solid,
                            const char *glyph_utf8, const uint8_t *glyph_len,
                            const int32_t *glyph_comp, const uint8_t *glyph_shows,
                            int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg,
                            int32_t *cell_bytes, int64_t *frame_bytes) {
    if (batch < 0 || rows < 0 || cols < 0 || n_glyphs <= 0) return -1;
    if (batch == 0) return 0;
    size_t cap = aniterm_ansi_diff_capacity(rows, cols);
    char *scratch = malloc(cap);
    if (!scratch) {
        errno = ENOMEM;
        return -1;
    }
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
            scratch,
            shown_glyph + off, shown_fg + 3 * off, shown_bg + 3 * off,
            cell_bytes ? cell_bytes + off : NULL);
        if (sz == (size_t)-1) {
            free(scratch);
            return -1;
        }
        if (frame_bytes) frame_bytes[b] = (int64_t)sz;
    }
    free(scratch);
    return 0;
}

int aniterm_write_all(int fd, const char *buf, size_t n);

/* Writes one frame (plus optional overlay such as subtitles/HUD) inside a SINGLE synchronized-update (?2026h..l)
 * sequence with trailing SGR reset, eliminating bottom-row HUD/subtitle flicker. */
int aniterm_write_frame_ext(int fd, const char *buf, size_t n, const char *overlay, size_t overlay_n) {
    if (n == 0 && overlay_n == 0) return 0;
    static const char begin[] = "\x1b[?2026h", end[] = "\x1b[0m\x1b[?2026l";
#ifdef _WIN32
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

int aniterm_write_frame(int fd, const char *buf, size_t n) {
    return aniterm_write_frame_ext(fd, buf, n, NULL, 0);
}

/* Writes all n bytes to fd, retrying short writes and EINTR; returns 0, or -1 with errno set. */
int aniterm_write_all(int fd, const char *buf, size_t n) {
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
int aniterm_read_exact(int fd, char *buf, size_t n) {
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

size_t aniterm_ansi_capacity(int rows, int cols) {
    return (size_t)rows * ((size_t)cols * MAX_CELL_BYTES + MAX_ROW_END_BYTES) + 16;
}

/* glyph_utf8 holds each glyph's UTF-8 bytes in a 4-byte slot; glyph_len gives how many are used. */
size_t aniterm_ansi(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, int rows, int cols,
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
            memcpy(p, glyph_utf8 + 4 * glyph[i], glyph_len[glyph[i]]);
            p += glyph_len[glyph[i]];
        }
        memcpy(p, "\x1b[0m\n", 5);
        p += 5;
    }
    return (size_t)(p - out);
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
int aniterm_parse_ansi(const char *text, size_t len, int rows, int cols, const uint32_t *sorted_keys,
                       const int32_t *sorted_idx, int n_glyphs, int64_t *glyph, uint8_t *fg_out, uint8_t *bg_out) {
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
