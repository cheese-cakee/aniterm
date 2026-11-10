/* Truecolor ANSI encoder for a frame of cells; byte-identical to aniterm.ansi.to_ansi. */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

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
