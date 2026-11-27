/* Truecolor ANSI encoding (full frames and frame diffs, byte-identical to aniterm.ansi) and the player's fd I/O. */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

/* Longest output per cell: a full colour code (36 bytes) plus a 4-byte UTF-8 glyph. */
#define MAX_CELL_BYTES 40
#define MAX_ROW_END_BYTES 5

/* A cursor move to a row and column below 1000 is at most 10 bytes. */
#define MAX_MOVE_BYTES 10

/* Stack workspace threshold for per-row DP and emitted-cell tracking. */
#define STACK_ROW_COLS 1024

static char *put_u8(char *p, unsigned v) {
    if (v >= 100) {
        *p++ = (char)('0' + v / 100);
        v %= 100;
        *p++ = (char)('0' + v / 10);
    } else if (v >= 10) {
        *p++ = (char)('0' + v / 10);
    }
    *p++ = (char)('0' + v % 10);
    return p;
}

static char *put_rgb(char *p, const uint8_t *rgb) {
    p = put_u8(p, rgb[0]);
    *p++ = ';';
    p = put_u8(p, rgb[1]);
    *p++ = ';';
    return put_u8(p, rgb[2]);
}

static char *put_uint(char *p, unsigned v) {
    char digits[10];
    int n = 0;
    do {
        digits[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (n) *p++ = digits[--n];
    return p;
}

static char *put_colours(char *p, const uint8_t *f, const uint8_t *b) {
    memcpy(p, "\x1b[38;2;", 7);
    p = put_rgb(p + 7, f);
    memcpy(p, ";48;2;", 6);
    p = put_rgb(p + 6, b);
    *p++ = 'm';
    return p;
}

size_t aniterm_ansi_diff_capacity(int rows, int cols) {
    return (size_t)rows * cols * (MAX_MOVE_BYTES + MAX_CELL_BYTES);
}

static int within_colour(const uint8_t *a, const uint8_t *b, int tolerance, int perceptual) {
    if (!perceptual) {
        for (int k = 0; k < 3; k++)
            if (abs((int)a[k] - (int)b[k]) > tolerance) return 0;
        return 1;
    }
    int dr = (int)a[0] - (int)b[0];
    int dg = (int)a[1] - (int)b[1];
    int db = (int)a[2] - (int)b[2];
    int rm = ((int)a[0] + (int)b[0]) >> 1;
    int64_t d2 = ((int64_t)(512 + rm) * dr * dr + (int64_t)1024 * dg * dg + (int64_t)(767 - rm) * db * db) >> 8;
    return d2 <= (int64_t)9 * tolerance * tolerance;
}

static int digits(unsigned v) { return v >= 1000 ? 4 : v >= 100 ? 3 : v >= 10 ? 2 : 1; }

static int rgb_bytes(const uint8_t *c) { return digits(c[0]) + digits(c[1]) + digits(c[2]) + 2; }

/* Length of the colour code that sets the requested halves: "\x1b[38;2;" + rgb (+ ";48;2;" + rgb) + "m". */
static int colour_code_bytes(int send_fg, int send_bg, const uint8_t *f, const uint8_t *b) {
    if (send_fg && send_bg) return 7 + rgb_bytes(f) + 6 + rgb_bytes(b) + 1;
    if (send_fg || send_bg) return 7 + rgb_bytes(send_fg ? f : b) + 1;
    return 0;
}

/* Emit the shortest cursor move from `cursor` to (r, c), where cursor < 0 indicates unknown / pending-wrap. */
static char *emit_move(char *p, long cursor, int r, int c, int cols, int top, int left) {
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
    int first_o;
    int valid;
    int have_fg;
    int have_bg;
    uint8_t fg[3];
    uint8_t bg[3];
} DPState;

static int dp_better(int cost_a, int comp_a, int first_a, int cost_b, int comp_b, int first_b) {
    if (cost_a != cost_b) return cost_a < cost_b;
    if (comp_a != comp_b) return comp_a < comp_b;
    return first_a < first_b;
}

typedef struct {
    int col;
    int64_t og;
    uint8_t shows;
    uint8_t send_fg;
    uint8_t send_bg;
    uint8_t f[3];
    uint8_t b[3];
    uint8_t sfg[3];
    uint8_t sbg[3];
} EmittedCell;

/* Changed cells only, with shortest cursor moves, 2-state row Viterbi DP over {orientation 0, complement 1},
 * and REP run-length compression, for a picture whose top-left cell is at screen (top, left), zero-based.
 * Returns (size_t)-1 if any glyph index is outside [0, n_glyphs). Mirrors ansi.to_ansi_diff. */
size_t aniterm_ansi_diff(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, const int64_t *prev_glyph,
                         const uint8_t *prev_fg, const uint8_t *prev_bg, int rows, int cols, int top, int left,
                         int tolerance, int n_glyphs, int perceptual, int use_rep, const char *glyph_utf8,
                         const uint8_t *glyph_len, const int32_t *glyph_comp, const uint8_t *glyph_shows, char *out,
                         int64_t *shown_glyph, uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes) {
    if (n_glyphs <= 0 || rows < 0 || cols < 0) return (size_t)-1;
    size_t total = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < total; i++) {
        if ((uint64_t)glyph[i] >= (uint64_t)n_glyphs) return (size_t)-1;
    }

    int stack_changed[STACK_ROW_COLS];
    uint8_t stack_back[STACK_ROW_COLS * 2];
    uint8_t stack_chosen[STACK_ROW_COLS];
    EmittedCell stack_em[STACK_ROW_COLS];

    int *changed_cols = stack_changed;
    uint8_t *back = stack_back;
    uint8_t *chosen_o = stack_chosen;
    EmittedCell *em = stack_em;
    int heap_alloc = 0;
    if (cols > STACK_ROW_COLS) {
        changed_cols = malloc((size_t)cols * sizeof(int));
        back = malloc((size_t)cols * 2 * sizeof(uint8_t));
        chosen_o = malloc((size_t)cols * sizeof(uint8_t));
        em = malloc((size_t)cols * sizeof(EmittedCell));
        if (!changed_cols || !back || !chosen_o || !em) {
            free(changed_cols);
            free(back);
            free(chosen_o);
            free(em);
            errno = ENOMEM;
            return (size_t)-1;
        }
        heap_alloc = 1;
    }

    char *p = out;
    long cursor = -1;                 /* cell index the terminal cursor is on, or -1 if unknown / pending-wrap */
    uint8_t cur_fg[3] = {0, 0, 0};    /* colours the terminal holds, each unknown until first set */
    uint8_t cur_bg[3] = {0, 0, 0};
    int have_fg = 0, have_bg = 0;

    for (int r = 0; r < rows; r++) {
        int m = 0;
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            int64_t og[2] = {glyph[i], glyph_comp[glyph[i]]};
            const uint8_t *of[2] = {fg + 3 * i, bg + 3 * i}, *ob[2] = {bg + 3 * i, fg + 3 * i};
            int options = og[1] >= 0 ? 2 : 1, unchanged = 0;
            for (int o = 0; prev_glyph && o < options && !unchanged; o++) {
                int shows = glyph_shows[og[o]];
                unchanged = og[o] == prev_glyph[i]
                            && (!(shows & 1) || within_colour(of[o], prev_fg + 3 * i, tolerance, perceptual))
                            && (!(shows & 2) || within_colour(ob[o], prev_bg + 3 * i, tolerance, perceptual));
            }
            if (unchanged) {
                shown_glyph[i] = prev_glyph[i];
                memcpy(shown_fg + 3 * i, prev_fg + 3 * i, 3);
                memcpy(shown_bg + 3 * i, prev_bg + 3 * i, 3);
                if (cell_bytes) cell_bytes[i] = 0;
            } else {
                changed_cols[m++] = c;
            }
        }
        if (m == 0) continue;

        /* 2-state row Viterbi DP over {orientation 0, complement 1}. */
        DPState dp[2] = {{0}, {0}};
        for (int t = 0; t < m; t++) {
            int c = changed_cols[t];
            size_t i = (size_t)r * cols + c;
            int64_t og[2] = {glyph[i], glyph_comp[glyph[i]]};
            const uint8_t *of[2] = {fg + 3 * i, bg + 3 * i}, *ob[2] = {bg + 3 * i, fg + 3 * i};
            int options = og[1] >= 0 ? 2 : 1;
            DPState next_dp[2] = {{0}, {0}};
            for (int s = 0; s < 2; s++) {
                if (s >= options) {
                    next_dp[s].valid = 0;
                    back[t * 2 + s] = 0;
                    continue;
                }
                int shows = glyph_shows[og[s]];
                int glen = glyph_len[og[s]];
                if (t == 0) {
                    int sfg = (shows & 1) && !(have_fg && within_colour(of[s], cur_fg, tolerance, perceptual));
                    int sbg = (shows & 2) && !(have_bg && within_colour(ob[s], cur_bg, tolerance, perceptual));
                    next_dp[s].cost = colour_code_bytes(sfg, sbg, of[s], ob[s]) + glen;
                    next_dp[s].comp = s;
                    next_dp[s].first_o = s;
                    next_dp[s].valid = 1;
                    next_dp[s].have_fg = have_fg || sfg;
                    next_dp[s].have_bg = have_bg || sbg;
                    memcpy(next_dp[s].fg, sfg ? of[s] : cur_fg, 3);
                    memcpy(next_dp[s].bg, sbg ? ob[s] : cur_bg, 3);
                    back[t * 2 + s] = 0;
                } else {
                    int best_valid = 0, best_prev = 0;
                    DPState best_state;
                    memset(&best_state, 0, sizeof(best_state));
                    for (int ps = 0; ps < 2; ps++) {
                        if (!dp[ps].valid) continue;
                        int sfg = (shows & 1)
                                  && !(dp[ps].have_fg && within_colour(of[s], dp[ps].fg, tolerance, perceptual));
                        int sbg = (shows & 2)
                                  && !(dp[ps].have_bg && within_colour(ob[s], dp[ps].bg, tolerance, perceptual));
                        int cost = dp[ps].cost + colour_code_bytes(sfg, sbg, of[s], ob[s]) + glen;
                        int comp = dp[ps].comp + s;
                        int first_o = dp[ps].first_o;
                        if (!best_valid
                            || dp_better(cost, comp, first_o, best_state.cost, best_state.comp, best_state.first_o)) {
                            best_valid = 1;
                            best_prev = ps;
                            best_state.cost = cost;
                            best_state.comp = comp;
                            best_state.first_o = first_o;
                            best_state.valid = 1;
                            best_state.have_fg = dp[ps].have_fg || sfg;
                            best_state.have_bg = dp[ps].have_bg || sbg;
                            memcpy(best_state.fg, sfg ? of[s] : dp[ps].fg, 3);
                            memcpy(best_state.bg, sbg ? ob[s] : dp[ps].bg, 3);
                        }
                    }
                    next_dp[s] = best_state;
                    back[t * 2 + s] = (uint8_t)best_prev;
                }
            }
            dp[0] = next_dp[0];
            dp[1] = next_dp[1];
        }

        int cur_s = (dp[1].valid
                     && (!dp[0].valid
                         || dp_better(dp[1].cost, dp[1].comp, dp[1].first_o, dp[0].cost, dp[0].comp, dp[0].first_o)))
                        ? 1
                        : 0;
        for (int t = m - 1; t >= 0; t--) {
            chosen_o[t] = (uint8_t)cur_s;
            cur_s = back[t * 2 + cur_s];
        }

        /* Replay chosen orientations to populate emitted cells and terminal/shown state. */
        for (int t = 0; t < m; t++) {
            int c = changed_cols[t];
            size_t i = (size_t)r * cols + c;
            int o = chosen_o[t];
            int64_t og = o == 0 ? glyph[i] : glyph_comp[glyph[i]];
            const uint8_t *f = o == 0 ? fg + 3 * i : bg + 3 * i;
            const uint8_t *b = o == 0 ? bg + 3 * i : fg + 3 * i;
            uint8_t shows = glyph_shows[og];
            int sfg = (shows & 1) && !(have_fg && within_colour(f, cur_fg, tolerance, perceptual));
            int sbg = (shows & 2) && !(have_bg && within_colour(b, cur_bg, tolerance, perceptual));

            em[t].col = c;
            em[t].og = og;
            em[t].shows = shows;
            em[t].send_fg = (uint8_t)sfg;
            em[t].send_bg = (uint8_t)sbg;
            memcpy(em[t].f, f, 3);
            memcpy(em[t].b, b, 3);
            /* A shown colour within tolerance stays the terminal's; one the glyph doesn't show is kept as given. */
            memcpy(em[t].sfg, (shows & 1) && !sfg ? cur_fg : f, 3);
            memcpy(em[t].sbg, (shows & 2) && !sbg ? cur_bg : b, 3);

            shown_glyph[i] = og;
            memcpy(shown_fg + 3 * i, em[t].sfg, 3);
            memcpy(shown_bg + 3 * i, em[t].sbg, 3);
            if (sfg) memcpy(cur_fg, f, 3), have_fg = 1;
            if (sbg) memcpy(cur_bg, b, 3), have_bg = 1;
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
                    if (next->send_fg || next->send_bg) break;
                    if ((em[t].shows & 1) && memcmp(next->sfg, em[t].sfg, 3) != 0) break;
                    if ((em[t].shows & 2) && memcmp(next->sbg, em[t].sbg, 3) != 0) break;
                    run_len++;
                }
            }
            int k = run_len - 1;
            int glen = glyph_len[em[t].og];
            int rep_cost = (k == 1) ? 3 : 3 + digits((unsigned)k);
            int do_rep = use_rep && run_len >= 2 && rep_cost < k * glen;

            char *cell_start = p;
            p = emit_move(p, cursor, r, em[t].col, cols, top, left);
            if (em[t].send_fg && em[t].send_bg) {
                p = put_colours(p, em[t].f, em[t].b);
            } else if (em[t].send_fg || em[t].send_bg) {
                memcpy(p, em[t].send_fg ? "\x1b[38;2;" : "\x1b[48;2;", 7);
                p = put_rgb(p + 7, em[t].send_fg ? em[t].f : em[t].b);
                *p++ = 'm';
            }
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
                    cell_bytes[(size_t)r * cols + em[t].col] = (int32_t)(rep_start - cell_start);
                    int base = rep_bytes / k, rem = rep_bytes % k;
                    for (int j = 1; j <= k; j++) {
                        cell_bytes[(size_t)r * cols + em[t + j].col] = (int32_t)(base + (j <= rem ? 1 : 0));
                    }
                }
                t += run_len;
            } else {
                cursor = (em[t].col + 1 < cols) ? (long)r * cols + em[t].col + 1 : -1;
                if (cell_bytes) cell_bytes[(size_t)r * cols + em[t].col] = (int32_t)(p - cell_start);
                t += 1;
            }
        }
    }

    if (heap_alloc) {
        free(changed_cols);
        free(back);
        free(chosen_o);
        free(em);
    }
    return (size_t)(p - out);
}

/* Writes one frame wrapped in synchronized-update codes with a trailing SGR reset (\x1b[0m), so the terminal
 * shows it all at once and active colours cannot bleed into newly exposed rows on resize; retries short writes
 * and EINTR. Empty frames (n == 0) emit 0 bytes. Returns 0, or -1 with errno. */
int aniterm_write_frame(int fd, const char *buf, size_t n) {
    if (n == 0) return 0;
    static const char begin[] = "\x1b[?2026h", end[] = "\x1b[0m\x1b[?2026l";
    struct iovec parts[3] = {{(void *)begin, sizeof begin - 1}, {(void *)buf, n}, {(void *)end, sizeof end - 1}};
    struct iovec *iov = parts;
    int count = 3;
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
}

/* Writes all n bytes to fd, retrying short writes and EINTR; returns 0, or -1 with errno set. */
int aniterm_write_all(int fd, const char *buf, size_t n) {
    while (n) {
        ssize_t w = write(fd, buf, n);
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
        ssize_t r = read(fd, buf + got, n - got);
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
    return (size_t)rows * ((size_t)cols * MAX_CELL_BYTES + MAX_ROW_END_BYTES);
}

/* glyph_utf8 holds each glyph's UTF-8 bytes in a 4-byte slot; glyph_len gives how many are used. */
size_t aniterm_ansi(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, int rows, int cols,
                    const char *glyph_utf8, const uint8_t *glyph_len, char *out) {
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
