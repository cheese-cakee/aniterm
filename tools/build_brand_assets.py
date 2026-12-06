"""Generate clean, minimal outlined-SVG wordmarks and Open Graph cards for aniterm.

Design: pure typographic terminal aesthetic — transparent SVG wordmarks (zero card chrome,
zero neon gradients, zero blur blobs, zero pill clutter) + flat matte dark OG cards where
the real Sol Levante terminal frame is the focal point.

Outputs:
  - docs/media/banner-dark.svg      (520x96, transparent, pure <path> outlines)
  - docs/media/banner-light.svg     (520x96, transparent, pure <path> outlines)
  - docs/media/social-preview.png   (1280x640, <1 MB, GitHub Open Graph card)
  - docs/media/hf-thumbnail.png     (1200x630, <1 MB, Hugging Face YAML thumbnail)
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"


def _win_user_fonts(filename):
    users = Path("/mnt/c/Users")
    if not users.is_dir():
        return []
    return sorted(users.glob(f"*/AppData/Local/Microsoft/Windows/Fonts/{filename}"))


WORDMARK_FONT_CANDIDATES = [
    *_win_user_fonts("SF-Mono-Bold.otf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
]
REG_MONO_CANDIDATES = [
    *_win_user_fonts("SF-Mono-Regular.otf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
]
UI_REG_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def pick_font(candidates):
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"None of {candidates} exist")


def text_to_svg_paths(font_path: Path, text: str, font_size: float, x0: float, y0: float, tracking: float = 0.0, fill: str = "#ffffff"):
    """Convert text string into pure SVG <path> elements at baseline (x0, y0)."""
    tt = TTFont(str(font_path))
    upm = tt["head"].unitsPerEm
    scale = font_size / upm
    cmap = tt.getBestCmap()
    gset = tt.getGlyphSet()
    hmtx = tt["hmtx"].metrics

    paths = []
    cur_x = x0
    for ch in text:
        gname = cmap.get(ord(ch))
        if gname is None:
            continue
        adv = hmtx[gname][0] * scale
        if ch != " ":
            pen = SVGPathPen(gset)
            gset[gname].draw(pen)
            d = pen.getCommands()
            if d:
                paths.append(
                    f'<path d="{d}" fill="{fill}" '
                    f'transform="translate({cur_x:.2f},{y0:.2f}) scale({scale:.6f},{-scale:.6f})"/>'
                )
        cur_x += adv + tracking
    return "\n  ".join(paths), cur_x - x0 - (tracking if text else 0.0)


def make_banner_svg(mode: str, out_path: Path):
    """Minimal transparent outlined-SVG typographic wordmark (520x96): `aniterm█`."""
    dark = mode == "dark"
    fg = "#f0f6fc" if dark else "#111827"
    accent = "#ff5f56" if dark else "#dc2626"

    wf = pick_font(WORDMARK_FONT_CANDIDATES)
    font_size = 64.0
    tracking = -2.5
    _, word_w = text_to_svg_paths(wf, "aniterm", font_size, 0.0, 0.0, tracking=tracking, fill=fg)

    cursor_w = 24.0
    cursor_h = 48.0
    cursor_gap = 10.0
    total_w = word_w + cursor_gap + cursor_w
    x0 = (520.0 - total_w) / 2.0
    baseline_y = 68.0

    word_paths, _ = text_to_svg_paths(wf, "aniterm", font_size, x0, baseline_y, tracking=tracking, fill=fg)
    cx = x0 + word_w + cursor_gap
    cy = baseline_y - cursor_h + 2.0

    # Pure transparent SVG: sharp monospace wordmark + single terminal block cursor.
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 96" width="520" height="96" role="img" aria-label="aniterm">
  {word_paths}
  <rect x="{cx:.1f}" y="{cy:.1f}" width="{cursor_w:.1f}" height="{cursor_h:.1f}" fill="{accent}"/>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")


def render_sol_frame():
    """Grab crisp Sol Levante (CC BY 4.0) pure-text terminal frame from docs/media/sol_demo.gif."""
    gif = Image.open(MEDIA / "sol_demo.gif")
    gif.seek(24)
    frame = gif.convert("RGB")
    return frame.crop((0, 28, frame.width, frame.height))


def build_og_card(width: int, height: int, out_path: Path):
    """Flat, restrained dark Open Graph card: typography on left, real terminal frame on right."""
    bg = (13, 17, 23)  # GitHub dark canvas #0d1117
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    f_word = ImageFont.truetype(str(pick_font(WORDMARK_FONT_CANDIDATES)), 74)
    f_sub = ImageFont.truetype(str(pick_font(UI_REG_CANDIDATES)), 26)
    f_mono = ImageFont.truetype(str(pick_font(REG_MONO_CANDIDATES)), 19)

    lx = 68 if width >= 1260 else 56
    mid_y = height // 2

    # Crisp wordmark + solid red block cursor (exact match to SVG banner)
    wy = mid_y - 118
    draw.text((lx, wy), "aniterm", font=f_word, fill=(240, 246, 252))
    wb = draw.textbbox((lx, wy), "aniterm", font=f_word)
    draw.rectangle([wb[2] + 12, wb[1] + 8, wb[2] + 38, wb[3]], fill=(255, 95, 86))

    # Plain, direct copy (zero buzzword pills)
    draw.text((lx, mid_y - 6), "Play anime in your terminal.", font=f_sub, fill=(230, 237, 243))
    draw.text((lx, mid_y + 34), "Pure UTF-8 text and 24-bit ANSI.", font=f_sub, fill=(139, 148, 158))
    draw.text((lx, mid_y + 106), "222+ fps  /  PyTorch  /  CUDA  /  C", font=f_mono, fill=(110, 118, 129))

    # Right side: clean 1px framed real Sol Levante terminal output (no fake traffic lights or drop shadows)
    art = render_sol_frame()
    art_w = 600 if width >= 1260 else 556
    art_h = int(round(art_w * art.height / art.width))
    art = art.resize((art_w, art_h), Image.LANCZOS)

    ax = width - art_w - (64 if width >= 1260 else 52)
    ay = (height - art_h) // 2
    img.paste(art, (ax, ay))
    draw.rectangle([ax - 1, ay - 1, ax + art_w, ay + art_h], outline=(48, 54, 61), width=2)

    img.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({width}x{height}, {out_path.stat().st_size / 1024:.1f} KiB)")


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    make_banner_svg("dark", MEDIA / "banner-dark.svg")
    make_banner_svg("light", MEDIA / "banner-light.svg")
    build_og_card(1280, 640, MEDIA / "social-preview.png")
    build_og_card(1200, 630, MEDIA / "hf-thumbnail.png")


if __name__ == "__main__":
    main()
