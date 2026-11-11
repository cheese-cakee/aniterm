"""Glyph table: every character aniterm may draw, as a 12x6 pixel mask (True = foreground).

The 76 hand-defined glyphs come first, so their indices never change, then the octants (2x4 sub-cells) and diagonal
wedges that tools/extract_mosaic_masks.py rasterised from a font into mosaic_masks.npz.
"""

from pathlib import Path

import numpy as np

from aniterm.base_glyphs import BASE_CHARS, BASE_MASKS, CELL_H, CELL_W, sextant_char  # noqa: F401

MOSAIC_MASKS_FILE = Path(__file__).with_name("mosaic_masks.npz")


def mosaic_glyphs():
    """Octants and wedges as drawn by the font they were extracted from."""
    if not MOSAIC_MASKS_FILE.exists():
        raise FileNotFoundError(f"{MOSAIC_MASKS_FILE} is missing; regenerate it with tools/extract_mosaic_masks.py")
    data = np.load(MOSAIC_MASKS_FILE)
    return [chr(c) for c in data["codepoints"]], data["masks"]


_MOSAIC_CHARS, _MOSAIC_MASKS = mosaic_glyphs()
CHARS = BASE_CHARS + _MOSAIC_CHARS
MASKS = np.concatenate([BASE_MASKS, _MOSAIC_MASKS])
INDEX = {char: i for i, char in enumerate(CHARS)}
HALF_BLOCK = INDEX["▀"]
SPACE = INDEX[" "]
