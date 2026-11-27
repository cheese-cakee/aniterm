"""Extract 12x6 binary and fractional-alpha masks from a font's outlines into aniterm/mosaic_masks.npz.

Usage: python tools/extract_mosaic_masks.py CascadiaMono.ttf   (Cascadia Mono 2407+ or later; needs fontTools)
The masks are what a terminal using that font draws. As a check, the script first rasterises the glyphs aniterm
already defines by hand and refuses to write anything unless all 76 binary masks match.
"""

import sys
from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aniterm.base_glyphs import BASE_CHARS, BASE_MASKS, CELL_H, CELL_W

OCTANTS = list(range(0x1CD00, 0x1CDE6))
# The 10 2x4 octant bitmasks [1, 2, 3, 20, 40, 63, 64, 128, 192, 252] encoded outside 0x1CD00..0x1CDE5.
EXTRA_OCTANTS = [0x2582, 0x2586, 0x1CEA0, 0x1CEA3, 0x1CEA8, 0x1CEAB, 0x1FB82, 0x1FB85, 0x1FBE6, 0x1FBE7]
WEDGES = list(range(0x1FB3C, 0x1FB70))
HOURGLASSES = [0x1FB9A, 0x1FB9B]
EIGHTHS = [0x2581, 0x2583, 0x2585, 0x2587, 0x2589, 0x258A, 0x258B, 0x258D, 0x258E, 0x258F, 0x2594, 0x2595]
LEGACY_LINES = list(range(0x1FB70, 0x1FB8C))
SHADES_CHECK = [0x2591, 0x2592, 0x2593] + list(range(0x1FB95, 0x1FB9A))
DIAGONALS = [0x2571, 0x2572, 0x2573] + list(range(0x1FBA0, 0x1FBAF))

CANDIDATES = OCTANTS + EXTRA_OCTANTS + WEDGES + HOURGLASSES + EIGHTHS + LEGACY_LINES + SHADES_CHECK + DIAGONALS

SUPERSAMPLE = 20
MAX_GLYPHS = 512
MIN_ALPHA_STD = 0.02
OUT = Path(__file__).resolve().parent.parent / "aniterm" / "mosaic_masks.npz"


def signed_area(points):
    """Shoelace area; its sign gives the contour's winding direction."""
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])) / 2


def quantize_alpha(alpha):
    return np.rint(alpha * 255.0).astype(np.uint8).tobytes()


def rasteriser(font):
    """Return a function codepoint -> (binary_mask, alpha_mask) taking the full block's bounds as the cell box."""
    cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
    full = font["glyf"][cmap[0x2588]]
    w, h = CELL_W * SUPERSAMPLE, CELL_H * SUPERSAMPLE

    def to_pixels(point):
        x, y = point
        return (x - full.xMin) / (full.xMax - full.xMin) * w, (full.yMax - y) / (full.yMax - full.yMin) * h

    def mask(codepoint):
        if codepoint not in cmap:
            return None
        pen = RecordingPen()
        glyphs[cmap[codepoint]].draw(pen)
        winding = np.zeros((h, w), dtype=np.int32)
        contour = []
        for op, points in pen.value:
            if op == "moveTo":
                contour = [to_pixels(points[0])]
            elif op == "lineTo":
                contour.append(to_pixels(points[0]))
            elif op in ("qCurveTo", "curveTo"):
                sys.exit(f"U+{codepoint:04X} has curves; this rasteriser handles straight-edged glyphs only")
            elif len(contour) > 2:  # closePath or endPath
                area = signed_area(contour)
                if area != 0:
                    image = Image.new("L", (w, h), 0)
                    ImageDraw.Draw(image).polygon(contour, fill=255)
                    sign = 1 if area > 0 else -1
                    winding += sign * (np.asarray(image, dtype=np.int32) > 0)
                contour = []
        coverage = ((winding != 0).astype(np.float32) * 255.0).reshape(CELL_H, SUPERSAMPLE, CELL_W, SUPERSAMPLE).mean((1, 3))
        binary = coverage > 127.5
        alpha = (coverage / 255.0).astype(np.float32)
        return binary, alpha

    return mask


def main():
    font = TTFont(sys.argv[1])
    raster = rasteriser(font)
    wrong = []
    for c, expected in zip(BASE_CHARS, BASE_MASKS):
        res = raster(ord(c))
        if res is None or not np.array_equal(res[0], expected):
            wrong.append(hex(ord(c)))
    if wrong:
        sys.exit(f"font raster disagrees with the hand-made masks for {wrong}; not writing anything")

    seen = {quantize_alpha(m.astype(np.float32)) for m in BASE_MASKS}
    codepoints, masks, alpha_masks = [], [], []
    for cp in CANDIDATES:
        res = raster(cp)
        if res is None:
            continue
        binary, alpha = res
        if float(alpha.std()) < MIN_ALPHA_STD:
            continue
        key = quantize_alpha(alpha)
        if key in seen:
            continue
        seen.add(key)
        codepoints.append(cp)
        masks.append(binary)
        alpha_masks.append(alpha)

    total = len(BASE_CHARS) + len(codepoints)
    if total > MAX_GLYPHS:
        sys.exit(f"total glyph count {total} exceeds MAX_GLYPHS={MAX_GLYPHS}")
    np.savez_compressed(
        OUT,
        codepoints=np.array(codepoints, np.int32),
        masks=np.stack(masks).astype(bool),
        alpha_masks=np.stack(alpha_masks).astype(np.float32),
    )
    print(f"wrote {len(codepoints)} mosaic masks (total {total} glyphs) to {OUT}")


if __name__ == "__main__":
    main()
