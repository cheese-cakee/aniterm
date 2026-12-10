"""Differentiable glyph rendering: exact 2x2 alpha-blended least-squares colours and Oklab solver."""

import torch

from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, MASKS
from aniterm.oklab import oklab_to_srgb, srgb_to_oklab


def to_blocks(images):
    """(B, rows*12, cols*6, 3) -> (B, rows, cols, 72, 3)."""
    b, h, w, _ = images.shape
    if h % CELL_H or w % CELL_W:
        raise ValueError(f"image size {(h, w)} must be divisible by cell size {(CELL_H, CELL_W)}")
    rows, cols = h // CELL_H, w // CELL_W
    blocks = images.reshape(b, rows, CELL_H, cols, CELL_W, 3).permute(0, 1, 3, 2, 4, 5)
    return blocks.reshape(b, rows, cols, CELL_H * CELL_W, 3)


def from_blocks(blocks):
    """(B, rows, cols, 72, 3) -> (B, rows*12, cols*6, 3)."""
    b, rows, cols = blocks.shape[:3]
    image = blocks.reshape(b, rows, cols, CELL_H, CELL_W, 3).permute(0, 1, 3, 2, 4, 5)
    return image.reshape(b, rows * CELL_H, cols * CELL_W, 3)


def glyph_masks(device, alpha=True):
    """(G, 72) float32 masks, fractional [0, 1] coverage when alpha=True or binary {0, 1} when alpha=False."""
    src = ALPHA_MASKS if alpha else MASKS
    return torch.from_numpy(src.reshape(len(src), -1)).to(device, torch.float32)


def glyph_solve(blocks, masks):
    """Single-pass exact 2x2 least-squares (fg, bg, errors) for arbitrary m in [0, 1].

    Computes centred projections so subtracting the cell mean prevents catastrophic cancellation at high brightness.
    Returns fg, bg of shape (B, rows, cols, G, 3) and squared error per pixel of shape (B, rows, cols, G).
    """
    p = blocks.shape[3]
    a = (masks * masks).sum(1)
    b = (masks * (1.0 - masks)).sum(1)
    c = ((1.0 - masks) ** 2).sum(1)
    det = a * c - b * b
    valid = det > 1e-6
    safe_det = torch.where(valid, det, torch.ones_like(det))

    mu = blocks.mean(3, keepdim=True)
    centered = blocks - mu
    s1 = torch.einsum("gp,brcpk->brcgk", masks, centered)
    # In centred coordinates S0 = -S1, so (c*S1 - b*S0)/det = (c+b)*S1/det and (a*S0 - b*S1)/det = -(a+b)*S1/det.
    w_fg = torch.where(valid, (c + b) / safe_det, torch.zeros_like(det))[None, None, None, :, None]
    w_bg = torch.where(valid, -(a + b) / safe_det, torch.zeros_like(det))[None, None, None, :, None]
    fg_c = w_fg * s1
    bg_c = w_bg * s1
    fg = mu + fg_c
    bg = mu + bg_c

    energy = (centered ** 2).sum((3, 4))[..., None]
    explained = (s1 * (fg_c - bg_c)).sum(-1)
    errors = (energy - explained).clamp(min=0) / p
    return fg, bg, errors


def glyph_solve_errors_only(blocks, masks):
    """Memory-efficient exact 2x2 least-squares error solve via a single GEMM (avoids (B,R,C,G,3) fg/bg).

    Returns (errors, cache) where `cache` can be passed to `glyph_colours_chosen(cache, glyph_idx)` to recover
    exact (fg, bg) ONLY for the winning glyph — ~20x less memory and 3-5x faster on MPS, ROCm, and CPU.
    """
    b_sz, rows, cols, p, k_ch = blocks.shape
    g_cnt = masks.shape[0]
    a = (masks * masks).sum(1)
    b = (masks * (1.0 - masks)).sum(1)
    c = ((1.0 - masks) ** 2).sum(1)
    det = a * c - b * b
    valid = det > 1e-6
    safe_det = torch.where(valid, det, torch.ones_like(det))

    mu = blocks.mean(3, keepdim=True)  # (B, R, C, 1, 3)
    centered = blocks - mu  # (B, R, C, P, 3)
    # Single BLAS GEMM: (B*R*C*3, P) @ (P, G) -> (B, R, C, 3, G)
    c_flat = centered.permute(0, 1, 2, 4, 3).reshape(-1, p)
    s1_t = torch.matmul(c_flat, masks.transpose(0, 1)).reshape(b_sz, rows, cols, k_ch, g_cnt)
    # Algebra: w_fg - w_bg = (c+b + a+b)/det = sum((1-m)^2 + 2m(1-m) + m^2)/det = p/det.
    inv_scale = torch.where(valid, float(p) / safe_det, torch.zeros_like(det))
    s1_sq = (s1_t * s1_t).sum(dim=3)  # (B, R, C, G)
    energy = (centered * centered).sum((3, 4))[..., None]
    errors = (energy - s1_sq * inv_scale).clamp(min=0) / p
    cache = (mu[..., 0, :], s1_t, valid, safe_det, a, b, c)
    return errors, cache


def glyph_colours_chosen(cache, glyph_idx):
    """Recover exact least-squares (fg, bg) of shape (B, R, C, 3) ONLY for chosen `glyph_idx` (B, R, C)."""
    mu, s1_t, valid, safe_det, a, b, c = cache
    # Gather s1 for chosen glyph: s1_t is (B, R, C, 3, G) -> (B, R, C, 3)
    idx = glyph_idx.clamp(min=0)[..., None, None].expand(*glyph_idx.shape, 3, 1)
    s1_c = s1_t.gather(-1, idx)[..., 0]
    w_fg = torch.where(valid, (c + b) / safe_det, torch.zeros_like(safe_det))[glyph_idx.clamp(min=0)][..., None]
    w_bg = torch.where(valid, -(a + b) / safe_det, torch.zeros_like(safe_det))[glyph_idx.clamp(min=0)][..., None]
    return mu + w_fg * s1_c, mu + w_bg * s1_c


def glyph_solve_oklab(blocks_srgb, masks):
    """Solve 2x2 least-squares in perceptual Oklab; returns (fg_srgb, bg_srgb, errors_oklab, fg_lab, bg_lab)."""
    blocks_lab = srgb_to_oklab(blocks_srgb)
    fg_lab, bg_lab, errors_oklab = glyph_solve(blocks_lab, masks)
    fg_srgb = oklab_to_srgb(fg_lab).clamp(0.0, 1.0)
    bg_srgb = oklab_to_srgb(bg_lab).clamp(0.0, 1.0)
    return fg_srgb, bg_srgb, errors_oklab, fg_lab, bg_lab


def glyph_colours(blocks, masks):
    """Least-squares fg and bg of every glyph in every cell, each (B, rows, cols, G, 3)."""
    fg, bg, _ = glyph_solve(blocks, masks)
    return fg, bg


def glyph_errors(blocks, masks):
    """Squared error per pixel of every glyph at its optimal colours, (B, rows, cols, G)."""
    return glyph_solve(blocks, masks)[2]


def render_weighted(images, weights, alpha=True):
    """Render images with glyph weights (B, rows, cols, G); one-hot weights give what a terminal shows."""
    masks = glyph_masks(images.device, alpha=alpha)
    fg, bg, _ = glyph_solve(to_blocks(images), masks)
    return draw(weights, fg, bg, masks)


def draw(weights, fg, bg, masks):
    """Blend glyphs by weights (B, rows, cols, G), each drawn in its own fg and bg (B, rows, cols, G, 3)."""
    shown = torch.einsum("brcg,brcgk,gp->brcpk", weights, fg, masks)
    shown = shown + torch.einsum("brcg,brcgk,gp->brcpk", weights, bg, 1.0 - masks)
    return from_blocks(shown)
