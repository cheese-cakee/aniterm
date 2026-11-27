"""Glyph table: every character aniterm may draw, as binary and fractional-alpha 12x6 pixel masks.

The 76 hand-defined glyphs come first, so their indices never change, then the octants (all 256 2x4 sub-cell
patterns), diagonal wedges, hourglasses, 1/8th blocks/lines, shades/checkerboards, and thin diagonals that
tools/extract_mosaic_masks.py rasterised from Cascadia Mono into mosaic_masks.npz.
"""

from pathlib import Path

import numpy as np

from aniterm.base_glyphs import BASE_CHARS, BASE_MASKS, CELL_H, CELL_W, sextant_char  # noqa: F401

MOSAIC_MASKS_FILE = Path(__file__).with_name("mosaic_masks.npz")


def mosaic_glyphs():
    """Mosaic characters, binary masks (bool), and fractional coverage masks (float32 in [0, 1])."""
    if not MOSAIC_MASKS_FILE.exists():
        raise FileNotFoundError(f"{MOSAIC_MASKS_FILE} is missing; regenerate it with tools/extract_mosaic_masks.py")
    data = np.load(MOSAIC_MASKS_FILE)
    masks = data["masks"].astype(bool)
    alpha_masks = data["alpha_masks"].astype(np.float32) if "alpha_masks" in data else masks.astype(np.float32)
    return [chr(c) for c in data["codepoints"]], masks, alpha_masks


_MOSAIC_CHARS, _MOSAIC_MASKS, _MOSAIC_ALPHA_MASKS = mosaic_glyphs()
CHARS = BASE_CHARS + _MOSAIC_CHARS
MASKS = np.concatenate([BASE_MASKS, _MOSAIC_MASKS])
ALPHA_MASKS = np.concatenate([BASE_MASKS.astype(np.float32), _MOSAIC_ALPHA_MASKS])
INDEX = {char: i for i, char in enumerate(CHARS)}
HALF_BLOCK = INDEX["▀"]
SPACE = INDEX[" "]
