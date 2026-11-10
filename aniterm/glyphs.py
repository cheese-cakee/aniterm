"""Glyph table: every character aniterm may draw, as a 12x6 pixel mask (True = foreground)."""

import numpy as np

CELL_H = 12
CELL_W = 6

QUADRANT_CHARS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"


def sextant_char(bits):
    """Unicode character for a 2x3 sextant pattern; bit k is row k//2, column k%2."""
    named = {0: " ", 21: "▌", 42: "▐", 63: "█"}
    if bits in named:
        return named[bits]
    # The Unicode block skips the four patterns that already exist as older characters.
    return chr(0x1FB00 + bits - 1 - (bits > 21) - (bits > 42))


def grid_mask(bits, rows, cols):
    """Mask for a rows x cols sub-cell pattern; bit k is row k//cols, column k%cols."""
    mask = np.zeros((CELL_H, CELL_W), dtype=bool)
    sub_h, sub_w = CELL_H // rows, CELL_W // cols
    for k in range(rows * cols):
        if bits >> k & 1:
            r, c = divmod(k, cols)
            mask[r * sub_h:(r + 1) * sub_h, c * sub_w:(c + 1) * sub_w] = True
    return mask


def build_glyphs():
    """Return (chars, masks) for blocks, quadrants and sextants, without duplicates."""
    chars, masks = [], []
    for bits in range(64):
        chars.append(sextant_char(bits))
        masks.append(grid_mask(bits, rows=3, cols=2))
    for bits, char in enumerate(QUADRANT_CHARS):
        if char not in chars:
            chars.append(char)
            masks.append(grid_mask(bits, rows=2, cols=2))
    return chars, np.stack(masks)


CHARS, MASKS = build_glyphs()
INDEX = {char: i for i, char in enumerate(CHARS)}
HALF_BLOCK = INDEX["▀"]
SPACE = INDEX[" "]
