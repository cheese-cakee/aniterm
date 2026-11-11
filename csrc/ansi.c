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

/* Changed cells only, with cursor moves, for a picture whose top-left cell is at screen (top, left), zero-based.
 * prev_* is what the screen already shows (prev_glyph NULL: nothing yet). A colour within `tolerance` per channel
 * of what the screen or the terminal already holds is reused instead of sent; shown_fg and shown_bg receive the
 * colours actually displayed, the next frame's prev. cell_bytes, if not NULL, receives each cell's share of the
 * output (0 for unsent cells), summing to the return value. Mirrors ansi.to_ansi_diff.
 * Precondition (checked by ansi.DiffWriter): top, left >= 0 and top + rows, left + cols < 1000, so each cursor move
 * fits MAX_MOVE_BYTES; out must hold aniterm_ansi_diff_capacity(rows, cols) bytes. */
size_t aniterm_ansi_diff(const int64_t *glyph, const uint8_t *fg, const uint8_t *bg, const int64_t *prev_glyph,
                         const uint8_t *prev_fg, const uint8_t *prev_bg, int rows, int cols, int top, int left,
                         int tolerance, const char *glyph_utf8, const uint8_t *glyph_len, char *out,
                         uint8_t *shown_fg, uint8_t *shown_bg, int32_t *cell_bytes) {
    char *p = out;
    long cursor = -1;          /* cell index the terminal cursor is on, or -1 if unknown */
    const uint8_t *current = NULL, *current_bg = NULL; /* colours the terminal holds, NULL until set */
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            size_t i = (size_t)r * cols + c;
            const uint8_t *f = fg + 3 * i, *b = bg + 3 * i;
            if (prev_glyph && glyph[i] == prev_glyph[i] && within(f, prev_fg + 3 * i, tolerance) &&
                within(b, prev_bg + 3 * i, tolerance)) {
                memcpy(shown_fg + 3 * i, prev_fg + 3 * i, 3);
                memcpy(shown_bg + 3 * i, prev_bg + 3 * i, 3);
                if (cell_bytes) cell_bytes[i] = 0;
                continue;
            }
            char *cell_start = p;
            if (current && within(f, current, tolerance)) f = current;
            if (current && within(b, current_bg, tolerance)) b = current_bg;
            memcpy(shown_fg + 3 * i, f, 3);
            memcpy(shown_bg + 3 * i, b, 3);
            if (cursor != (long)i) {
                *p++ = '\x1b';
                *p++ = '[';
                p = put_uint(p, (unsigned)(top + r) + 1);
                *p++ = ';';
                p = put_uint(p, (unsigned)(left + c) + 1);
                *p++ = 'H';
            }
            int fg_differs = !current || memcmp(f, current, 3) != 0;
            int bg_differs = !current || memcmp(b, current_bg, 3) != 0;
            if (fg_differs && bg_differs) {
                p = put_colours(p, f, b);
            } else if (fg_differs || bg_differs) {
                /* Only one half changed: its code alone is up to 19 bytes against 36 for both. */
                memcpy(p, fg_differs ? "\x1b[38;2;" : "\x1b[48;2;", 7);
                p = put_rgb(p + 7, fg_differs ? f : b);
                *p++ = 'm';
            }
            current = f;
            current_bg = b;
            memcpy(p, glyph_utf8 + 4 * glyph[i], glyph_len[glyph[i]]);
            p += glyph_len[glyph[i]];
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
