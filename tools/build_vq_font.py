"""Generate a monospace TrueType (.ttf) PUA font from a custom (N, 12, 6) float32 alpha mask table.

Usage:
    python tools/build_vq_font.py \\
        --masks runs/v3_research/vq_1024_anime_masks.npy \\
        --out runs/v3_research/AnitermVQ1024.ttf \\
        --family "Aniterm VQ1024"

The generated font maps:
  - U+0020 (' ')           -> empty cell (slot 0 when slot 0 is solid bg)
  - U+E000 + i (i=1..N-1)  -> area-exact gradient-anchored TrueType outline for mask i
  - U+E000                 -> mask 0 only if slot 0 is non-solid (else empty)
  - U+2588 ('█')           -> full cell block [0, -240]..[600, 960]

Metrics match Windows Terminal's 1:2 aniterm profile (unitsPerEm=1000, advanceWidth=600,
ascent=960, descent=-240 -> cell 0.6em x 1.2em), so setting
`"face": "Cascadia Mono, Aniterm VQ1024"` seamlessly uses Cascadia Mono for all normal text
and Aniterm VQ1024 for all 1023 PUA anime glyphs.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


UPM = 1000
CELL_W_FU = 600   # 6 cols * 100 font units
CELL_H_FU = 1200  # 12 rows * 100 font units
ASCENT = 960
DESCENT = -240    # ASCENT - DESCENT = 1200 = 1.2 * UPM
PX_FU = 100       # 100 x 100 font units per mask pixel


def _draw_rect(pen, x0, y0, x1, y1):
    """Draw a clockwise (TrueType positive-area) rectangle."""
    if x1 <= x0 or y1 <= y0:
        return
    pen.moveTo((x0, y0))
    pen.lineTo((x0, y1))
    pen.lineTo((x1, y1))
    pen.lineTo((x1, y0))
    pen.closePath()


def build_mask_glyph(mask, edge_anchor=True, min_alpha=0.004):
    """Convert a (12, 6) float32 [0, 1] alpha mask to a TrueType glyph outline.

    Each pixel (r, c) gets a rectangle of exact fractional area alpha inside its
    100x100 font-unit subcell, smoothly shifted toward higher-alpha neighbors so
    anti-aliased boundaries fuse seamlessly without losing exact per-pixel coverage.
    """
    pen = TTGlyphPen(None)
    h, w = mask.shape
    assert (h, w) == (12, 6), f"expected (12, 6) mask, got {mask.shape}"

    for r in range(h):
        # Row 0 is top of cell (y = ASCENT - 100 .. ASCENT), row 11 is bottom (y = DESCENT .. DESCENT + 100).
        py0 = ASCENT - (r + 1) * PX_FU
        for c in range(w):
            a = float(np.clip(mask[r, c], 0.0, 1.0))
            if a < min_alpha:
                continue
            px0 = c * PX_FU
            if a >= 0.996:
                _draw_rect(pen, px0, py0, px0 + PX_FU, py0 + PX_FU)
                continue

            # Area-exact integer dimensions: target area = a * PX_FU^2
            side = math.sqrt(a) * PX_FU
            rw = max(1, min(PX_FU, int(round(side))))
            rh = max(1, min(PX_FU, int(round((a * PX_FU * PX_FU) / rw))))
            # Refine rw/rh among +/-1 neighbors to minimize |rw*rh - target_area|
            target = a * PX_FU * PX_FU
            best_w, best_h, best_err = rw, rh, abs(rw * rh - target)
            for dw in (-1, 0, 1):
                cw = max(1, min(PX_FU, rw + dw))
                ch = max(1, min(PX_FU, int(round(target / cw))))
                err = abs(cw * ch - target)
                if err < best_err:
                    best_w, best_h, best_err = cw, ch, err
            rw, rh = best_w, best_h

            slack_x = PX_FU - rw
            slack_y = PX_FU - rh
            if edge_anchor and (slack_x > 0 or slack_y > 0):
                left = float(mask[r, c - 1]) if c > 0 else a
                right = float(mask[r, c + 1]) if c + 1 < w else a
                up = float(mask[r - 1, c]) if r > 0 else a
                down = float(mask[r + 1, c]) if r + 1 < h else a
                # Shift smoothly in [0, 1] toward the higher-alpha neighbor.
                gx = right - left
                gy = up - down  # +y is up in font coordinates
                tx = 0.5 + 0.5 * math.tanh(3.0 * gx)
                ty = 0.5 + 0.5 * math.tanh(3.0 * gy)
                ox = int(round(tx * slack_x))
                oy = int(round(ty * slack_y))
            else:
                ox = slack_x // 2
                oy = slack_y // 2

            _draw_rect(pen, px0 + ox, py0 + oy, px0 + ox + rw, py0 + oy + rh)

    return pen.glyph()


def build_font(masks, out_path, family="Aniterm VQ1024", pua_base=0xE000, edge_anchor=False):
    """Build and save a standalone monospace TrueType font for `masks` (N, 12, 6)."""
    masks = np.asarray(masks, dtype=np.float32)
    n = masks.shape[0]
    if masks.ndim != 3 or masks.shape[1:] != (12, 6):
        raise ValueError(f"expected (N, 12, 6) masks, got {masks.shape}")

    glyph_order = [".notdef", "space", "fullblock"] + [f"vq{i:04d}" for i in range(n)]
    cmap = {
        0x0020: "space",
        0x2588: "fullblock",
    }
    for i in range(n):
        cmap[pua_base + i] = f"vq{i:04d}"

    glyf = {}
    # Empty .notdef and space
    pen = TTGlyphPen(None)
    glyf[".notdef"] = pen.glyph()
    pen = TTGlyphPen(None)
    glyf["space"] = pen.glyph()
    # Full block U+2588
    pen = TTGlyphPen(None)
    _draw_rect(pen, 0, DESCENT, CELL_W_FU, ASCENT)
    glyf["fullblock"] = pen.glyph()

    for i in range(n):
        glyf[f"vq{i:04d}"] = build_mask_glyph(masks[i], edge_anchor=edge_anchor)

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    # Critical: lsb MUST equal each glyph's xMin so glyphs with empty left columns are not shifted left!
    hmtx = {}
    for name in glyph_order:
        g = glyf[name]
        g.recalcBounds(fb.font["glyf"])
        lsb = int(g.xMin) if g.numberOfContours > 0 else 0
        hmtx[name] = (CELL_W_FU, lsb)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT, lineGap=0)
    # Pure grayscale AA without grid-fitting so DirectWrite/FreeType preserve exact sub-pixel area coverage.
    from fontTools.ttLib import newTable
    gasp = newTable("gasp")
    gasp.gaspRange = {0xFFFF: 0x000A}  # GASP_DOGRAY | GASP_SYMMETRIC_SMOOTHING
    fb.font["gasp"] = gasp
    fb.setupNameTable({
        "familyName": family,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{family}-Regular-1.0",
        "fullName": f"{family} Regular",
        "version": "Version 1.000",
        "psName": family.replace(" ", "") + "-Regular",
    })
    fb.setupOS2(
        version=4,
        sTypoAscender=ASCENT,
        sTypoDescender=DESCENT,
        sTypoLineGap=0,
        usWinAscent=ASCENT,
        usWinDescent=-DESCENT,
        xAvgCharWidth=CELL_W_FU,
        fsSelection=0x00C0,  # REGULAR | USE_TYPO_METRICS
        achVendID="ANIT",
        panose={
            "bFamilyType": 2,
            "bSerifStyle": 0,
            "bWeight": 5,
            "bProportion": 9,  # Monospaced
            "bContrast": 0,
            "bStrokeVariation": 0,
            "bArmStyle": 0,
            "bLetterForm": 0,
            "bMidline": 0,
            "bXHeight": 0,
        },
    )
    fb.setupPost(isFixedPitch=1)
    fb.setupMaxp()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(out_path))
    return out_path


def verify_font_coverage(ttf_path, masks, pua_base=0xE000, cell_sizes=((6, 12), (12, 24), (18, 36))):
    """Rasterize the generated TTF with FreeType/Pillow and report coverage RMSE vs target masks."""
    from PIL import Image, ImageDraw, ImageFont

    masks = np.asarray(masks, dtype=np.float32)
    n = masks.shape[0]
    stats = {}
    for cw, ch in cell_sizes:
        # Font size = ch / 1.2 (since cell height = 1.2 * UPM)
        font_px = max(1, int(round(ch * UPM / CELL_H_FU)))
        font = ImageFont.truetype(str(ttf_path), size=font_px)
        # Measure where fullblock renders so we crop the exact cell box cleanly.
        pad = ch
        img_fb = Image.new("L", (cw + 2 * pad, ch + 2 * pad), 0)
        ImageDraw.Draw(img_fb).text((pad, pad), "\u2588", fill=255, font=font)
        arr_fb = np.asarray(img_fb, dtype=np.float32) / 255.0
        ys, xs = np.where(arr_fb > 0.5)
        y0, x0 = int(ys.min()), int(xs.min())
        y1, x1 = y0 + ch, x0 + cw

        errs = []
        # Check every glyph (or 128 spread samples if huge, here 1024 is fast ~0.4s!)
        for i in range(n):
            im = Image.new("L", (cw + 2 * pad, ch + 2 * pad), 0)
            ImageDraw.Draw(im).text((pad, pad), chr(pua_base + i), fill=255, font=font)
            crop = np.asarray(im, dtype=np.float32)[y0:y1, x0:x1] / 255.0
            # Box-downsample (ch, cw) -> (12, 6)
            sh, sw = ch // 12, cw // 6
            cov = crop.reshape(12, sh, 6, sw).mean(axis=(1, 3))
            errs.append(float(np.sqrt(np.mean((cov - masks[i]) ** 2))))
        stats[f"{cw}x{ch}"] = {
            "rmse_mean": round(float(np.mean(errs)), 4),
            "rmse_p95": round(float(np.quantile(errs, 0.95)), 4),
            "rmse_max": round(float(np.max(errs)), 4),
        }
    return stats


def main():
    p = argparse.ArgumentParser(description="Build monospace TrueType PUA font from (N, 12, 6) alpha masks")
    p.add_argument("--masks", default="runs/v3_research/vq_1024_anime_masks.npy")
    p.add_argument("--out", default="runs/v3_research/AnitermVQ1024.ttf")
    p.add_argument("--family", default="Aniterm VQ1024")
    p.add_argument("--pua-base", type=lambda s: int(s, 0), default=0xE000)
    p.add_argument("--anchor", action="store_true", help="Gradient-anchor sub-pixel boxes toward higher-alpha neighbors")
    p.add_argument("--verify", action="store_true", help="Rasterize with FreeType/Pillow and report coverage RMSE")
    args = p.parse_args()

    raw_loaded = np.load(args.masks)
    if hasattr(raw_loaded, "files"):
        key = "masks" if "masks" in raw_loaded.files else ("alpha_masks" if "alpha_masks" in raw_loaded.files else raw_loaded.files[0])
        masks = np.asarray(raw_loaded[key], dtype=np.float32)
    else:
        masks = np.asarray(raw_loaded, dtype=np.float32)
    out = build_font(masks, args.out, family=args.family, pua_base=args.pua_base, edge_anchor=args.anchor)
    size_kb = out.stat().st_size / 1024.0
    print(f"Wrote {out} ({size_kb:.1f} KB, {len(masks)} glyphs, U+{args.pua_base:04X}..U+{args.pua_base + len(masks) - 1:04X})")
    if args.verify:
        stats = verify_font_coverage(out, masks, pua_base=args.pua_base)
        for k, v in stats.items():
            print(f"  FreeType {k}: mean RMSE={v['rmse_mean']:.4f}, p95={v['rmse_p95']:.4f}, max={v['rmse_max']:.4f}")


if __name__ == "__main__":
    main()
