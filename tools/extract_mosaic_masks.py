"""Extract 12x6 binary and fractional-alpha masks from a font's outlines into aniterm/mosaic_masks.npz.

Usage: python tools/extract_mosaic_masks.py CascadiaMono.ttf   (Cascadia Mono 2407+ or later; needs fontTools)
The masks are what a terminal using that font draws. As a check, the script first rasterises the glyphs aniterm
already defines by hand and refuses to write anything unless all 76 binary masks match.
"""

import sys
import unicodedata
from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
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

# v2 core candidates kept first in exact order so indices 0..413 never shift (v1/v2 checkpoint compatibility).
CANDIDATES = OCTANTS + EXTRA_OCTANTS + WEDGES + HOURGLASSES + EIGHTHS + LEGACY_LINES + SHADES_CHECK + DIAGONALS

# v3 expanded stock Cascadia Mono blocks (all non-Braille in-box non-complement glyphs).
EXTRA_RANGES = (
    (0x2500, 0x257F),   # Box Drawing
    (0x2580, 0x259F),   # Block Elements
    (0x25A0, 0x25FF),   # Geometric Shapes
    (0x2B00, 0x2BFF),   # Misc Symbols and Arrows
    (0xE0B0, 0xE0D7),   # Powerline
    (0x1CC00, 0x1CEBF), # Symbols for Legacy Computing Supplement (Unicode 16)
    (0x1FB00, 0x1FBFF), # Symbols for Legacy Computing
)

SUPERSAMPLE = 20
CURVE_STEPS = 12
MAX_GLYPHS = 1024
MIN_ALPHA_STD = 0.02
OUT = Path(__file__).resolve().parent.parent / "aniterm" / "mosaic_masks.npz"


def signed_area(points):
    """Shoelace area; its sign gives the contour's winding direction."""
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1])) / 2.0


def eval_quad(p0, p1, p2, steps=CURVE_STEPS):
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ))
    return pts


def eval_cubic(p0, p1, p2, p3, steps=CURVE_STEPS):
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((
            mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
        ))
    return pts


def expand_qcurve(start, points):
    """Expand TrueType qCurveTo with implied on-curve midpoints into polyline points."""
    if len(points) == 1:
        return [points[0]]
    pts = []
    cur = start
    if points[-1] is None:
        off = list(points[:-1])
        cur = ((off[-1][0] + off[0][0]) / 2.0, (off[-1][1] + off[0][1]) / 2.0)
        for i in range(len(off)):
            nxt = off[(i + 1) % len(off)]
            mid = ((off[i][0] + nxt[0]) / 2.0, (off[i][1] + nxt[1]) / 2.0)
            pts.extend(eval_quad(cur, off[i], mid))
            cur = mid
        return pts
    for i in range(len(points) - 1):
        ctrl = points[i]
        if i == len(points) - 2:
            end = points[-1]
        else:
            nxt = points[i + 1]
            end = ((ctrl[0] + nxt[0]) / 2.0, (ctrl[1] + nxt[1]) / 2.0)
        pts.extend(eval_quad(cur, ctrl, end))
        cur = end
    return pts


def quantize_alpha(alpha):
    return np.rint(alpha * 255.0).astype(np.uint8).tobytes()


def rasteriser(font):
    """Return a function codepoint -> (binary_mask, alpha_mask, out_of_box) taking the full block's bounds as the cell box."""
    cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
    full = font["glyf"][cmap[0x2588]]
    w, h = CELL_W * SUPERSAMPLE, CELL_H * SUPERSAMPLE

    def to_pixels(point):
        x, y = point
        return (x - full.xMin) / (full.xMax - full.xMin) * w, (full.yMax - y) / (full.yMax - full.yMin) * h

    def mask(codepoint):
        if codepoint not in cmap:
            return None
        pen = DecomposingRecordingPen(glyphs)
        glyphs[cmap[codepoint]].draw(pen)
        winding = np.zeros((h, w), dtype=np.int32)
        contour = []
        out_of_box = False
        for op, points in pen.value:
            if op == "moveTo":
                contour = [to_pixels(points[0])]
            elif op == "lineTo":
                contour.append(to_pixels(points[0]))
            elif op == "qCurveTo":
                px_pts = [None if p is None else to_pixels(p) for p in points]
                if not contour and px_pts[-1] is None:
                    off = px_pts[:-1]
                    contour = [((off[-1][0] + off[0][0]) / 2.0, (off[-1][1] + off[0][1]) / 2.0)]
                contour.extend(expand_qcurve(contour[-1], px_pts))
            elif op == "curveTo":
                px_pts = [to_pixels(p) for p in points]
                contour.extend(eval_cubic(contour[-1], px_pts[0], px_pts[1], px_pts[2]))
            elif op in ("closePath", "endPath"):
                for px, py in contour:
                    if px < -2.0 or px > w + 2.0 or py < -2.0 or py > h + 2.0:
                        out_of_box = True
                if len(contour) > 2:
                    area = signed_area(contour)
                    if abs(area) > 1e-6:
                        image = Image.new("L", (w, h), 0)
                        ImageDraw.Draw(image).polygon(contour, fill=255)
                        sign = 1 if area > 0 else -1
                        winding += sign * (np.asarray(image, dtype=np.int32) > 0)
                contour = []
        coverage = ((winding != 0).astype(np.float32) * 255.0).reshape(CELL_H, SUPERSAMPLE, CELL_W, SUPERSAMPLE).mean((1, 3))
        binary = coverage > 127.5
        alpha = (coverage / 255.0).astype(np.float32)
        return binary, alpha, out_of_box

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
    used_cps = {ord(c) for c in BASE_CHARS}
    codepoints, masks, alpha_masks = [], [], []

    # 1. Exact v2 mosaic candidates (indices 76..413 preserved identically).
    for cp in CANDIDATES:
        res = raster(cp)
        if res is None:
            continue
        binary, alpha, _ = res
        if float(alpha.std()) < MIN_ALPHA_STD:
            continue
        key = quantize_alpha(alpha)
        if key in seen:
            continue
        seen.add(key)
        used_cps.add(cp)
        codepoints.append(cp)
        masks.append(binary)
        alpha_masks.append(alpha)

    # 2. Expanded v3 non-Braille in-box non-complement Cascadia Mono glyphs (indices 414+).
    seen_comp = set(seen)
    for m in BASE_MASKS:
        seen_comp.add(quantize_alpha(1.0 - m.astype(np.float32)))
    for a in alpha_masks:
        seen_comp.add(quantize_alpha(1.0 - a))

    for lo, hi in EXTRA_RANGES:
        for cp in range(lo, hi + 1):
            if cp in used_cps:
                continue
            ch = chr(cp)
            if unicodedata.east_asian_width(ch) in ("W", "F") or unicodedata.category(ch) in ("Mn", "Mc", "Me", "Cc", "Cf"):
                continue
            res = raster(cp)
            if res is None:
                continue
            binary, alpha, out_of_box = res
            if out_of_box or float(alpha.std()) < MIN_ALPHA_STD:
                continue
            key = quantize_alpha(alpha)
            if key in seen or key in seen_comp:
                continue
            seen.add(key)
            seen_comp.add(key)
            seen_comp.add(quantize_alpha(1.0 - alpha))
            used_cps.add(cp)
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
