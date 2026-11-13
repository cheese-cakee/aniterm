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

/* A cursor move to a row and column below 1000 is at most 10 bytes. */
#define MAX_MOVE_BYTES 10

size_t aniterm_ansi_diff_capacity(int rows, int cols) {
    return (size_t)rows * cols * (MAX_MOVE_BYTES + MAX_CELL_BYTES);
}

static int within(const uint8_t *a, const uint8_t *b, int tolerance) {
    for (int k = 0; k < 3; k++)
        if (abs((int)a[k] - (int)b[k]) > tolerance) return 0;
    return 1;
}

static int digits(unsigned v) { return v >= 100 ? 3 : v >= 10 ? 2 : 1; }

static int rgb_bytes(const uint8_t *c) { return digits(c[0]) + digits(c[1]) + digits(c[2]) + 2; }

/* Length of the colour code that sets the requested halves: "\x1b[38;2;" + rgb (+ ";48;2;" + rgb) + "m". */
static int colour_code_bytes(int send_fg, int send_bg, const uint8_t *f, const uint8_t *b) {
    if (send_fg && send_bg) return 7 + rgb_bytes(f) + 6 + rgb_bytes(b) + 1;
    if (send_fg || send_bg) return 7 + rgb_bytes(send_fg ? f : b) + 1;
    return 0;
}

/* Changed cells only, with cursor moves, for a picture whose top-left cell is at screen (top, left), zero-based.
 * prev_* is what the screen already shows (prev_glyph NULL: nothing yet). Lossless savings: a colour a glyph does
 * not show is never sent (glyph_shows bit 0: has fg pixels, bit 1: has bg pixels), and each cell may be drawn as
 * its complement glyph_comp[g] (-1 for none) with fg and bg swapped, whichever needs fewer bytes. A colour within
 * `tolerance` per channel of what the screen or the terminal already holds is reused instead of sent.
 * shown_glyph/fg/bg receive what the screen then shows, the next frame's prev; cell_bytes, if not NULL, each
 * cell's share of the output (0 for unsent cells). Mirrors ansi.to_ansi_diff.
 * Precondition (checked by ansi.DiffWriter): top, left >= 0 and top + rows, left + cols < 1000, so each cursor move
 * fits MAX_MOVE_BYTES; out must hold aniterm_ansi_diff_capacity(rows, cols) bytes. */
size_t aniterm_ansi_diff(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, const int64_t *prev_glyph,
                         const uint8_t *prev_fg, const uint8_t *prev_bg, int rows, int cols, int top, int left,
                         int tolerance, const char *glyph_utf8, const uint8_t *glyph_len, const int32_t *glyph_comp,
                         const uint8_t *glyph_shows, char *out, int64_t *shown_glyph, uint8_t *shown_fg,
                         uint8_t *shown_bg, int32_t *cell_bytes) {
    char *p = out;
    long cursor = -1;                  /* cell index the terminal cursor is on, or -1 if unknown */
    uint8_t cur_fg[3], cur_bg[3];      /* colours the terminal holds, each unknown until first set */
    int have_fg = 0, have_bg = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            /* Orientation 0 is the cell as given, 1 its complement with fg and bg swapped. */
            int64_t og[2] = {glyph[i], glyph_comp[glyph[i]]};
            const uint8_t *of[2] = {fg + 3 * i, bg + 3 * i}, *ob[2] = {bg + 3 * i, fg + 3 * i};
            int options = og[1] >= 0 ? 2 : 1, unchanged = 0;
            for (int o = 0; prev_glyph && o < options && !unchanged; o++) {
                int shows = glyph_shows[og[o]];
                unchanged = og[o] == prev_glyph[i] && (!(shows & 1) || within(of[o], prev_fg + 3 * i, tolerance)) &&
                            (!(shows & 2) || within(ob[o], prev_bg + 3 * i, tolerance));
            }
            if (unchanged) {
                shown_glyph[i] = prev_glyph[i];
                memcpy(shown_fg + 3 * i, prev_fg + 3 * i, 3);
                memcpy(shown_bg + 3 * i, prev_bg + 3 * i, 3);
                if (cell_bytes) cell_bytes[i] = 0;
                continue;
            }
            int best = 0, best_cost = 0, send_fg[2], send_bg[2];
            for (int o = 0; o < options; o++) {
                int shows = glyph_shows[og[o]];
                send_fg[o] = (shows & 1) && !(have_fg && within(of[o], cur_fg, tolerance));
                send_bg[o] = (shows & 2) && !(have_bg && within(ob[o], cur_bg, tolerance));
                int cost = colour_code_bytes(send_fg[o], send_bg[o], of[o], ob[o]) + glyph_len[og[o]];
                if (o == 0 || cost < best_cost) best = o, best_cost = cost;
            }
            char *cell_start = p;
            if (cursor >= 0 && cursor / cols == r && cursor < (long)i) {
                /* Same row: "move forward n" is 3-6 bytes against 8-10 for an absolute move; n 1 is implied. */
                *p++ = '\x1b';
                *p++ = '[';
                if (i - cursor > 1) p = put_uint(p, (unsigned)(i - cursor));
                *p++ = 'C';
            } else if (cursor != (long)i) {
                *p++ = '\x1b';
                *p++ = '[';
                p = put_uint(p, (unsigned)(top + r) + 1);
                *p++ = ';';
                p = put_uint(p, (unsigned)(left + c) + 1);
                *p++ = 'H';
            }
            const uint8_t *f = of[best], *b = ob[best];
            if (send_fg[best] && send_bg[best]) {
                p = put_colours(p, f, b);
            } else if (send_fg[best] || send_bg[best]) {
                memcpy(p, send_fg[best] ? "\x1b[38;2;" : "\x1b[48;2;", 7);
                p = put_rgb(p + 7, send_fg[best] ? f : b);
                *p++ = 'm';
            }
            int shows = glyph_shows[og[best]];
            /* A shown colour within tolerance stays the terminal's; one the glyph doesn't show is kept as given. */
            memcpy(shown_fg + 3 * i, (shows & 1) && !send_fg[best] ? cur_fg : f, 3);
            memcpy(shown_bg + 3 * i, (shows & 2) && !send_bg[best] ? cur_bg : b, 3);
            shown_glyph[i] = og[best];
            if (send_fg[best]) memcpy(cur_fg, f, 3), have_fg = 1;
            if (send_bg[best]) memcpy(cur_bg, b, 3), have_bg = 1;
            memcpy(p, glyph_utf8 + 4 * og[best], glyph_len[og[best]]);
            p += glyph_len[og[best]];
            /* Writing the last column leaves the cursor in pending-wrap state, so the next cell always moves. */
            cursor = c + 1 < cols ? (long)i + 1 : -1;
            if (cell_bytes) cell_bytes[i] = (int32_t)(p - cell_start);
        }
    }
    return (size_t)(p - out);
}

/* Writes one frame wrapped in synchronized-update codes, so the terminal shows it all at once, in one writev
 * where possible; retries short writes and EINTR. Returns 0, or -1 with errno set. */
int aniterm_write_frame(int fd, const char *buf, size_t n) {
    static const char begin[] = "\x1b[?2026h", end[] = "\x1b[?2026l";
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
