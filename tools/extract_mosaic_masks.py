"""Extract 12x6 masks for the octant and wedge glyphs from a font's outlines into aniterm/mosaic_masks.npz.

Usage: python tools/extract_mosaic_masks.py CascadiaMono.ttf   (Cascadia Mono 2404 or later; needs fontTools)
The masks are what a terminal using that font draws. As a check, the script first rasterises the glyphs aniterm
already defines by hand and refuses to write anything unless all of them match.
"""

import sys
from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

from aniterm.base_glyphs import BASE_CHARS, BASE_MASKS, CELL_H, CELL_W

OCTANTS = range(0x1CD00, 0x1CDE6)
WEDGES = range(0x1FB3C, 0x1FB70)
SUPERSAMPLE = 20
OUT = Path(__file__).resolve().parent.parent / "aniterm" / "mosaic_masks.npz"


def signed_area(points):
    """Shoelace area; its sign gives the contour's winding direction."""
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])) / 2


def rasteriser(font):
    """A function codepoint -> 12x6 mask, taking the full block's bounds as the cell box."""
    cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
    full = font["glyf"][cmap[0x2588]]
    w, h = CELL_W * SUPERSAMPLE, CELL_H * SUPERSAMPLE

    def to_pixels(point):
        x, y = point
        return (x - full.xMin) / (full.xMax - full.xMin) * w, (full.yMax - y) / (full.yMax - full.yMin) * h

    def mask(codepoint):
        pen = RecordingPen()
        glyphs[cmap[codepoint]].draw(pen)
        image = Image.new("L", (w, h), 0)
        draw, contour, windings = ImageDraw.Draw(image), [], set()
        for op, points in pen.value:
            if op == "moveTo":
                contour = [to_pixels(points[0])]
            elif op == "lineTo":
                contour.append(to_pixels(points[0]))
            elif op in ("qCurveTo", "curveTo"):
                sys.exit(f"U+{codepoint:04X} has curves; this rasteriser handles straight-edged glyphs only")
            elif len(contour) > 2:  # closePath or endPath
                windings.add(signed_area(contour) > 0)
                draw.polygon(contour, fill=255)
                contour = []
        # Filling each contour separately equals nonzero winding only if no contour is a counter-wound hole.
        if len(windings) > 1:
            sys.exit(f"U+{codepoint:04X} mixes contour directions (a hole?); per-contour filling would be wrong")
        coverage = np.asarray(image, np.float32).reshape(CELL_H, SUPERSAMPLE, CELL_W, SUPERSAMPLE).mean((1, 3))
        return coverage > 127.5

    return mask


def main():
    font = TTFont(sys.argv[1])
    mask = rasteriser(font)
    wrong = [hex(ord(c)) for c, expected in zip(BASE_CHARS, BASE_MASKS) if not np.array_equal(mask(ord(c)), expected)]
    if wrong:
        sys.exit(f"font raster disagrees with the hand-made masks for {wrong}; not writing anything")
    codepoints = list(OCTANTS) + list(WEDGES)
    masks = np.stack([mask(c) for c in codepoints])
    np.savez_compressed(OUT, codepoints=np.array(codepoints, np.int32), masks=masks)
    print(f"wrote {len(codepoints)} masks to {OUT}")


if __name__ == "__main__":
    main()
