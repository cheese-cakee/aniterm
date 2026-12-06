"""A frame of terminal cells and its rendering back to pixels."""

from dataclasses import dataclass

import numpy as np

from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, MASKS


@dataclass
class Cells:
    glyph: np.ndarray  # (rows, cols) int, index into glyphs.CHARS
    fg: np.ndarray  # (rows, cols, 3) uint8
    bg: np.ndarray  # (rows, cols, 3) uint8


def split_cells(image):
    """(rows*12, cols*6, 3) image -> (rows, cols, 12, 6, 3) blocks."""
    h, w, _ = image.shape
    if h % CELL_H or w % CELL_W:
        raise ValueError(f"image size {(h, w)} must be divisible by cell size {(CELL_H, CELL_W)}")
    rows, cols = h // CELL_H, w // CELL_W
    return image.reshape(rows, CELL_H, cols, CELL_W, 3).transpose(0, 2, 1, 3, 4)


def to_uint8(values):
    """Round and clamp float colour values in [0, 255] to uint8."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def join_cells(blocks):
    """(rows, cols, 12, 6, 3) blocks -> (rows*12, cols*6, 3) image."""
    rows, cols = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, cols * CELL_W, 3)


def render(cells, alpha=True, masks=None):
    """Draw cells as an ideal terminal would: alpha-blended via ALPHA_MASKS (or custom masks) when alpha=True."""
    if not alpha:
        m_src = MASKS if masks is None else masks
        mask = m_src[cells.glyph][..., None]
        blocks = np.where(mask, cells.fg[:, :, None, None, :], cells.bg[:, :, None, None, :])
        return join_cells(blocks)
    m_src = ALPHA_MASKS if masks is None else masks
    m = m_src[cells.glyph][..., None]
    fg = cells.fg[:, :, None, None, :].astype(np.float32)
    bg = cells.bg[:, :, None, None, :].astype(np.float32)
    blocks = np.clip(np.rint(m * fg + (1.0 - m) * bg), 0, 255).astype(np.uint8)
    return join_cells(blocks)
