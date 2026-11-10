"""A frame of terminal cells and its rendering back to pixels."""

from dataclasses import dataclass

import numpy as np

from aniterm.glyphs import CELL_H, CELL_W, MASKS


@dataclass
class Cells:
    glyph: np.ndarray  # (rows, cols) int, index into glyphs.CHARS
    fg: np.ndarray  # (rows, cols, 3) uint8
    bg: np.ndarray  # (rows, cols, 3) uint8


def split_cells(image):
    """(rows*12, cols*6, 3) image -> (rows, cols, 12, 6, 3) blocks."""
    h, w, _ = image.shape
    rows, cols = h // CELL_H, w // CELL_W
    return image.reshape(rows, CELL_H, cols, CELL_W, 3).transpose(0, 2, 1, 3, 4)


def join_cells(blocks):
    """(rows, cols, 12, 6, 3) blocks -> (rows*12, cols*6, 3) image."""
    rows, cols = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, cols * CELL_W, 3)


def render(cells):
    """Draw cells as an ideal terminal would: each glyph mask filled with fg, the rest with bg."""
    mask = MASKS[cells.glyph][..., None]
    blocks = np.where(mask, cells.fg[:, :, None, None, :], cells.bg[:, :, None, None, :])
    return join_cells(blocks)
