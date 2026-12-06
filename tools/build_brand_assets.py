"""Generate outlined-SVG dark/light hero banners and Social/HF Open Graph cards for aniterm.

Outputs:
  - docs/media/banner-dark.svg      (840x180, pure <path> outlines, GitHub & HF dark mode)
  - docs/media/banner-light.svg     (840x180, pure <path> outlines, GitHub & HF light mode)
  - docs/media/social-preview.png   (1280x640, <1 MB, GitHub Open Graph card)
  - docs/media/hf-thumbnail.png     (1200x630, <1 MB, Hugging Face YAML thumbnail)

Strictly obeys GitHub & Hugging Face SVG sanitization rules:
  - Zero <text>, zero <style>, zero external fonts/URLs, zero <foreignObject>
  - Explicit xmlns, viewBox, width, height, and namespaced gradient IDs
"""

from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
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
    *_win_user_fonts("SF-Mono-Heavy.otf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
]
SUB_FONT_CANDIDATES = [
    *_win_user_fonts("SF-Mono-Semibold.otf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
]
UI_BOLD_CANDIDATES = [
    Path("/mnt/c/Windows/Fonts/segoeuib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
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
    """Convert text string into pure SVG <path> elements positioned at baseline (x0, y0)."""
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
    return "\n    ".join(paths), cur_x - x0 - (tracking if text else 0.0)


def octant_icon_svg(x: float, y: float, size: float, grad_id: str, bg_fill: str, border_fill: str):
    """Stylized 2x4 octant/wedge terminal play emblem (pure SVG geometry)."""
    # Inner 2x4 sub-cell grid inside a rounded terminal badge forming a sharp play-triangle / slash motif
    pad = size * 0.19
    inner = size - 2 * pad
    cw = inner / 3.0
    ch = inner / 4.0
    gap = size * 0.032

    def cell(col, row, w=1, h=1, op=1.0):
        rx = x + pad + col * cw + gap * 0.5
        ry = y + pad + row * ch + gap * 0.5
        rw = cw * w - gap
        rh = ch * h - gap
        return f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="{size*0.03:.1f}" fill="url(#{grad_id})" opacity="{op:.2f}"/>'

    # Diagonal wedge polygon for the tip of the play arrow (pure Unicode-16 wedge aesthetic)
    tx0 = x + pad + 2 * cw + gap * 0.5
    ty0 = y + pad + 1 * ch + gap * 0.5
    tw = cw - gap
    th = 2 * ch - gap
    wedge = (
        f'<polygon points="{tx0:.1f},{ty0:.1f} {tx0+tw:.1f},{ty0+th*0.5:.1f} {tx0:.1f},{ty0+th:.1f}" '
        f'fill="url(#{grad_id})"/>'
    )

    parts = [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" rx="{size*0.22:.1f}" fill="{bg_fill}" stroke="{border_fill}" stroke-width="1.5"/>',
        # Left spine (4 vertical octant blocks)
        cell(0, 0, 1, 1, 0.92),
        cell(0, 1, 1, 1, 1.00),
        cell(0, 2, 1, 1, 1.00),
        cell(0, 3, 1, 1, 0.85),
        # Middle step (angled play body)
        cell(1, 0, 1, 1, 0.42),
        cell(1, 1, 1, 1, 0.96),
        cell(1, 2, 1, 1, 0.96),
        cell(1, 3, 1, 1, 0.35),
        # Right diagonal wedge tip
        wedge,
    ]
    return "\n    ".join(parts)


def make_banner_svg(mode: str, out_path: Path):
    """Build dark or light outlined-SVG banner (840x180)."""
    dark = mode == "dark"
    ns = f"aniterm-{mode}"
    bg0 = "#0d1117" if dark else "#f8fafc"
    bg1 = "#131b2b" if dark else "#eef2f8"
    border = "#263248" if dark else "#d0d7de"
    icon_bg = "#0a0f18" if dark else "#ffffff"
    icon_border = "#2d3b54" if dark else "#cbd5e1"
    word_fill = "#f8fafc" if dark else "#0f172a"
    sub_fill = "#94a3b8" if dark else "#475569"
    pill_bg = "#172033" if dark else "#e2e8f0"
    pill_border = "#2a3954" if dark else "#cbd5e1"
    pill_text = "#e2e8f0" if dark else "#1e293b"
    dot_muted = "#243047" if dark else "#d5dde8"

    wf = pick_font(WORDMARK_FONT_CANDIDATES)
    sf = pick_font(SUB_FONT_CANDIDATES)

    # Measure wordmark + subtitle so the entire lockup is mathematically centered
    title_paths, title_w = text_to_svg_paths(wf, "aniterm", 64.0, 0.0, 0.0, tracking=-2.0, fill=word_fill)
    sub_paths, sub_w = text_to_svg_paths(sf, "PURE UTF-8 NEURAL TERMINAL VIDEO", 14.5, 0.0, 0.0, tracking=1.8, fill=sub_fill)
    badge_paths, badge_w = text_to_svg_paths(sf, "v3.2  ·  222+ FPS  ·  CUDA + RL", 12.0, 0.0, 0.0, tracking=0.8, fill=pill_text)

    icon_sz = 84.0
    gap = 28.0
    block_w = icon_sz + gap + max(title_w, sub_w)
    start_x = (840.0 - block_w) / 2.0
    icon_x = start_x
    icon_y = 32.0
    text_x = start_x + icon_sz + gap

    # Re-generate at exact x/y offsets
    title_paths, _ = text_to_svg_paths(wf, "aniterm", 64.0, text_x, 86.0, tracking=-2.0, fill=word_fill)
    sub_paths, _ = text_to_svg_paths(sf, "PURE UTF-8 NEURAL TERMINAL VIDEO", 14.5, text_x + 2.0, 114.0, tracking=1.8, fill=sub_fill)

    pill_pad_x = 16.0
    pill_w = badge_w + 2 * pill_pad_x
    pill_x = (840.0 - pill_w) / 2.0
    pill_y = 134.0
    badge_paths, _ = text_to_svg_paths(sf, "v3.2  ·  222+ FPS  ·  CUDA + RL", 12.0, pill_x + pill_pad_x, pill_y + 18.0, tracking=0.8, fill=pill_text)

    # Subtle decorative terminal-cell grid dots in far left/right corners (restraint, zero clutter)
    grid_dots = []
    for gx in (26, 42, 58, 782, 798, 814):
        for gy in (26, 42, 138, 154):
            grid_dots.append(f'<rect x="{gx}" y="{gy}" width="4" height="7" rx="1" fill="{dot_muted}" opacity="0.55"/>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 180" width="840" height="180" role="img" aria-label="aniterm — Pure UTF-8 Neural Terminal Video">
  <defs>
    <linearGradient id="{ns}-bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{bg0}"/>
      <stop offset="100%" stop-color="{bg1}"/>
    </linearGradient>
    <linearGradient id="{ns}-accent" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ff7a45"/>
      <stop offset="52%" stop-color="#f43f5e"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="{ns}-bar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#ff7a45" stop-opacity="0"/>
      <stop offset="25%" stop-color="#ff7a45"/>
      <stop offset="55%" stop-color="#f43f5e"/>
      <stop offset="80%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </linearGradient>
  </defs>

  <rect x="1" y="1" width="838" height="178" rx="16" fill="url(#{ns}-bg)" stroke="{border}" stroke-width="1.5"/>
  <rect x="140" y="1" width="560" height="2.5" rx="1.2" fill="url(#{ns}-bar)"/>

  <g>
    {" ".join(grid_dots)}
  </g>

  <g>
    {octant_icon_svg(icon_x, icon_y, icon_sz, f"{ns}-accent", icon_bg, icon_border)}
  </g>

  <g>
    {title_paths}
  </g>

  <g>
    {sub_paths}
  </g>

  <g>
    <rect x="{pill_x:.1f}" y="{pill_y:.1f}" width="{pill_w:.1f}" height="26" rx="13" fill="{pill_bg}" stroke="{pill_border}" stroke-width="1"/>
    {badge_paths}
  </g>
</svg>
'''
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} B)")


def draw_octant_icon_pil(img: Image.Image, x: int, y: int, size: int):
    """Draw the matching octant play emblem into a Pillow RGBA canvas."""
    draw = ImageDraw.Draw(img)
    r = int(size * 0.22)
    draw.rounded_rectangle([x, y, x + size, y + size], radius=r, fill=(10, 15, 24, 255), outline=(45, 59, 84, 255), width=2)

    # Create diagonal sunset-to-cyan gradient patch
    grad = Image.new("RGBA", (size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    t = np.clip((xx + yy) / (2.0 * max(1, size - 1)), 0.0, 1.0)
    c0 = np.array([255.0, 122.0, 69.0])
    c1 = np.array([244.0, 63.0, 94.0])
    c2 = np.array([56.0, 189.0, 248.0])
    rgb = np.where(
        t[..., None] < 0.5,
        c0 + (c1 - c0) * (t[..., None] * 2.0),
        c1 + (c2 - c1) * ((t[..., None] - 0.5) * 2.0),
    ).astype(np.uint8)
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)

    pad = size * 0.19
    inner = size - 2 * pad
    cw = inner / 3.0
    ch = inner / 4.0
    gap = size * 0.032

    def cell(col, row, alpha):
        rx = pad + col * cw + gap * 0.5
        ry = pad + row * ch + gap * 0.5
        rw = cw - gap
        rh = ch - gap
        md.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=max(2, int(size * 0.03)), fill=int(255 * alpha))

    cell(0, 0, 0.92); cell(0, 1, 1.0); cell(0, 2, 1.0); cell(0, 3, 0.85)
    cell(1, 0, 0.42); cell(1, 1, 0.96); cell(1, 2, 0.96); cell(1, 3, 0.35)
    tx0 = pad + 2 * cw + gap * 0.5
    ty0 = pad + 1 * ch + gap * 0.5
    tw = cw - gap
    th = 2 * ch - gap
    md.polygon([(tx0, ty0), (tx0 + tw, ty0 + th * 0.5), (tx0, ty0 + th)], fill=255)

    rgba = np.dstack([rgb, np.array(mask)])
    grad = Image.fromarray(rgba, mode="RGBA")
    img.alpha_composite(grad, (x, y))


def render_sol_preview_frame(w_cells=160, h_cells=45):
    """Grab a vibrant, high-contrast Sol Levante frame from our public sol_demo.gif (CC BY 4.0)."""
    gif = Image.open(MEDIA / "sol_demo.gif")
    gif.seek(24)  # Iconic vibrant anime character + fire/action frame verified earlier
    frame = gif.convert("RGB")
    # Crop out the top macOS chrome bar (first 28px of sol_demo.gif) to get pure rendered terminal art
    return frame.crop((0, 28, frame.width, frame.height))


def build_og_card(width: int, height: int, out_path: Path):
    """Build crisp dark Open Graph social preview card inside the shared 1200x560 safe zone."""
    # Deep obsidian-navy vertical/diagonal gradient background
    yy, xx = np.mgrid[0:height, 0:width]
    t = (xx / width * 0.65 + yy / height * 0.35)[..., None]
    bg0 = np.array([11.0, 15.0, 24.0])
    bg1 = np.array([20.0, 28.0, 46.0])
    arr = (bg0 + (bg1 - bg0) * t).astype(np.uint8)
    base = Image.fromarray(arr, mode="RGB").convert("RGBA")

    # Soft ambient sunset/cyan glows
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([width - 560, -140, width + 140, 460], fill=(244, 63, 94, 42))
    gd.ellipse([-140, height - 380, 480, height + 180], fill=(56, 189, 248, 36))
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    base.alpha_composite(glow)

    draw = ImageDraw.Draw(base)

    # Top accent bar
    bar = Image.new("RGBA", (width - 160, 4))
    bt = np.linspace(0, 1, width - 160)[None, :, None]
    c0, c1, c2 = np.array([255.0, 122.0, 69.0]), np.array([244.0, 63.0, 94.0]), np.array([56.0, 189.0, 248.0])
    brgb = np.where(bt < 0.5, c0 + (c1 - c0) * (bt * 2), c1 + (c2 - c1) * ((bt - 0.5) * 2)).astype(np.uint8)
    balpha = (np.sin(np.linspace(0, np.pi, width - 160)) * 255).astype(np.uint8)[None, :, None]
    bar_img = Image.fromarray(np.repeat(np.concatenate([brgb, balpha], axis=2), 4, axis=0), mode="RGBA")
    base.alpha_composite(bar_img, (80, 0))

    # Safe zone margins (>= 48px all around)
    lx = 68 if width >= 1260 else 52
    top_y = (height - 430) // 2

    # Left column: icon + wordmark + headline + stat pills
    draw_octant_icon_pil(base, lx, top_y, 78)

    f_word = ImageFont.truetype(str(pick_font(WORDMARK_FONT_CANDIDATES)), 68)
    f_sub = ImageFont.truetype(str(pick_font(UI_BOLD_CANDIDATES)), 28)
    f_body = ImageFont.truetype(str(pick_font(UI_REG_CANDIDATES)), 21)
    f_pill = ImageFont.truetype(str(pick_font(SUB_FONT_CANDIDATES)), 16)

    draw.text((lx + 96, top_y + 4), "aniterm", font=f_word, fill=(248, 250, 252, 255))
    draw.text((lx, top_y + 112), "Watch anime in your terminal.", font=f_sub, fill=(241, 245, 249, 255))
    draw.text((lx, top_y + 154), "Pure UTF-8 text + 24-bit ANSI colors.", font=f_body, fill=(148, 163, 184, 255))
    draw.text((lx, top_y + 184), "No Sixel. No Kitty graphics. 222+ fps.", font=f_body, fill=(148, 163, 184, 255))

    # Stat pills (2 rows of 2)
    pills = [
        ("v3.2 · PyTorch + RL", (255, 122, 69)),
        ("445 fps · CUDA WMMA", (56, 189, 248)),
        ("739α Stock + VQ-1024α", (244, 63, 94)),
        ("MIT · safetensors", (52, 211, 153)),
    ]
    px, py = lx, top_y + 246
    for idx, (label, accent) in enumerate(pills):
        bbox = draw.textbbox((0, 0), label, font=f_pill)
        tw = bbox[2] - bbox[0]
        pw = tw + 34
        ph = 36
        if idx == 2:
            px, py = lx, py + 48
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=18, fill=(23, 32, 51, 240), outline=(45, 61, 89, 255), width=1)
        draw.ellipse([px + 12, py + 13, px + 21, py + 22], fill=(*accent, 255))
        draw.text((px + 28, py + 8), label, font=f_pill, fill=(226, 232, 240, 255))
        px += pw + 12

    # Command footer
    cmd_y = top_y + 362
    cmd_text = "$ aniterm video.mp4 --perceptual --audio"
    cb = draw.textbbox((0, 0), cmd_text, font=f_pill)
    cw = cb[2] - cb[0] + 28
    draw.rounded_rectangle([lx, cmd_y, lx + cw, cmd_y + 38], radius=8, fill=(10, 14, 22, 240), outline=(42, 57, 84, 255), width=1)
    draw.text((lx + 14, cmd_y + 9), "$ ", font=f_pill, fill=(255, 122, 69, 255))
    draw.text((lx + 32, cmd_y + 9), "aniterm video.mp4 --perceptual --audio", font=f_pill, fill=(203, 213, 225, 255))

    # Right column: crisp terminal window frame showing real Sol Levante terminal output
    term_w = 570 if width >= 1260 else 530
    art = render_sol_preview_frame()
    art_h = int(round(term_w * art.height / art.width))
    art = art.resize((term_w, art_h), Image.LANCZOS)

    chrome_h = 34
    win_h = art_h + chrome_h
    win_x = width - term_w - (58 if width >= 1260 else 48)
    win_y = (height - win_h) // 2

    # Drop shadow
    shad = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shad)
    sd.rounded_rectangle([win_x - 4, win_y + 10, win_x + term_w + 4, win_y + win_h + 14], radius=14, fill=(0, 0, 0, 150))
    shad = shad.filter(ImageFilter.GaussianBlur(18))
    base.alpha_composite(shad)

    # Window body + chrome
    win = Image.new("RGBA", (term_w, win_h), (15, 20, 30, 255))
    wd = ImageDraw.Draw(win)
    wd.rectangle([0, 0, term_w, chrome_h], fill=(22, 29, 44, 255))
    for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 16 + i * 18
        wd.ellipse([cx, 11, cx + 11, 22], fill=(*col, 255))
    f_win = ImageFont.truetype(str(pick_font(SUB_FONT_CANDIDATES)), 13)
    wd.text((78, 9), "aniterm — Sol Levante (288×81, Cascadia Mono)", font=f_win, fill=(148, 163, 184, 255))
    win.paste(art, (0, chrome_h))

    # Round-clip window
    wmask = Image.new("L", (term_w, win_h), 0)
    ImageDraw.Draw(wmask).rounded_rectangle([0, 0, term_w, win_h], radius=12, fill=255)
    base.paste(win, (win_x, win_y), wmask)
    draw.rounded_rectangle([win_x, win_y, win_x + term_w, win_y + win_h], radius=12, outline=(56, 75, 108, 255), width=2)

    out_img = base.convert("RGB")
    out_img.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({width}x{height}, {out_path.stat().st_size / 1024:.1f} KiB)")


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    make_banner_svg("dark", MEDIA / "banner-dark.svg")
    make_banner_svg("light", MEDIA / "banner-light.svg")
    build_og_card(1280, 640, MEDIA / "social-preview.png")
    build_og_card(1200, 630, MEDIA / "hf-thumbnail.png")


if __name__ == "__main__":
    main()
