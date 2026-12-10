"""Glyph table: every character aniterm may draw, as binary and fractional-alpha 12x6 pixel masks.

The 76 hand-defined glyphs come first, so their indices never change, then the octants (all 256 2x4 sub-cell
patterns), diagonal wedges, hourglasses, 1/8th blocks/lines, shades/checkerboards, and thin diagonals that
tools/extract_mosaic_masks.py rasterised from Cascadia Mono into mosaic_masks.npz.
"""

import functools
import os
import shutil
import subprocess
import sys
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

# Exact verified zero-retrain glyph subsets of CHARS (739):
#   blocks   (16):  pure BMP blocks/quadrants (' ', ▌, ▐, █, ▘..▟) — indices [0, 21, 42, 63, 64..75] (zero U13/U16!)
#   sextants (76):  16 BMP + 60 Unicode 13 sextants (0..75) — VS Code, older WT, WezTerm stable, Nerd Fonts
#   octants  (306): 76 + 230 Unicode 16 octants U+1CD00..1CDE5 (0..305) — Ghostty, Kitty, WezTerm nightly built-ins
#   full     (739): all stock Cascadia Mono >= 2404.23 glyphs (0..738)
BMP_BLOCK_INDICES = (0, 21, 42, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75)
GLYPH_TIERS = {
    "blocks": BMP_BLOCK_INDICES,
    "sextants": tuple(range(76)),
    "octants": tuple(range(min(306, len(CHARS)))),
    "full": tuple(range(len(CHARS))),
}
GLYPH_TIER_NAMES = ("auto", "full", "octants", "sextants", "blocks")


@functools.cache
def _has_full_u16_font():
    """Fast local font check (<150 ms) for Cascadia Mono >=2404 / Iosevka >=29 / JuliaMono coverage."""
    fc = shutil.which("fc-list")
    if fc:
        try:
            out = subprocess.check_output(
                [fc, ":charset=1cd00,1ce1a,2b12", "family"],
                stderr=subprocess.DEVNULL,
                timeout=0.5,
            ).decode("utf-8", errors="replace").strip()
            if out:
                return True
        except Exception:
            pass
    if sys.platform == "darwin":
        for folder in (Path.home() / "Library" / "Fonts", Path("/Library/Fonts")):
            if folder.is_dir():
                for p in folder.iterdir():
                    n = p.name.lower()
                    if any(k in n for k in ("cascadia", "iosevka", "juliamono")):
                        return True
    return False


def detect_glyph_tier(env=None):
    """Auto-detect the highest zero-tofu glyph tier for the current terminal without TTY escape probes.

    Returns (tier_name, reason).
    """
    e = os.environ if env is None else env
    override = (e.get("ANITERM_GLYPHS") or "").strip().lower()
    if override in GLYPH_TIERS:
        return override, f"ANITERM_GLYPHS={override}"

    term_prog = (e.get("TERM_PROGRAM") or "").lower()
    term = (e.get("TERM") or "").lower()

    if e.get("WT_SESSION"):
        return "full", "Windows Terminal (Cascadia Mono)"
    if e.get("GHOSTTY_RESOURCES_DIR") or term_prog == "ghostty" or "ghostty" in term:
        if _has_full_u16_font():
            return "full", "Ghostty + Unicode 16 font"
        return "octants", "Ghostty built-in octants (306 glyphs)"
    if e.get("KITTY_WINDOW_ID") or "kitty" in term:
        if _has_full_u16_font():
            return "full", "Kitty + Unicode 16 font"
        return "octants", "Kitty built-in octants (306 glyphs)"
    if e.get("WEZTERM_EXECUTABLE") or term_prog == "wezterm":
        if _has_full_u16_font():
            return "full", "WezTerm + Unicode 16 font"
        return "sextants", "WezTerm safe sextants (76 glyphs; use --glyphs octants on nightly)"
    if term_prog == "vscode":
        return "sextants", "VS Code terminal built-in sextants (76 glyphs)"
    if _has_full_u16_font():
        return "full", "Unicode 16 font detected"
    if term_prog == "apple_terminal":
        return "blocks", "macOS Terminal.app (16 BMP blocks; install Cascadia Mono + Ghostty/iTerm2 for 739)"
    return "blocks", "universal BMP blocks (16 glyphs; run `aniterm setup` for 739-glyph Cascadia Mono)"


def apply_glyph_tier(net, tier="auto", env=None):
    """Subset a stock v2/v3 network to the requested/detected glyph tier without retraining.

    Custom-font models (e.g. VQ-1024 where n_glyphs > len(CHARS)) are returned unchanged.
    Returns (net_out, resolved_tier, reason).
    """
    from aniterm.net import subset_net

    t = (tier or "auto").strip().lower()
    if t not in GLYPH_TIER_NAMES:
        raise ValueError(f"unknown glyph tier {tier!r}; choose from {', '.join(GLYPH_TIER_NAMES)}")

    n_g = int(getattr(net, "n_glyphs", len(CHARS)))
    # Custom-vocab / PUA models (e.g. VQ-1024) stay untouched.
    if n_g != len(CHARS):
        return net, "custom", f"custom {n_g}-glyph vocabulary"

    if t == "auto":
        resolved, reason = detect_glyph_tier(env=env)
    else:
        resolved, reason = t, f"--glyphs {t}"

    if resolved == "full":
        return net, "full", reason
    keep = GLYPH_TIERS[resolved]
    chars = tuple(CHARS[i] for i in keep)
    return subset_net(net, keep, chars=chars), resolved, reason
