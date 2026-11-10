"""Differentiable glyph rendering: each glyph's optimal colours, blended by per-cell glyph weights."""

import torch

from aniterm.glyphs import CELL_H, CELL_W, MASKS


def to_blocks(images):
    """(B, rows*12, cols*6, 3) -> (B, rows, cols, 72, 3)."""
    b, h, w, _ = images.shape
    rows, cols = h // CELL_H, w // CELL_W
    blocks = images.reshape(b, rows, CELL_H, cols, CELL_W, 3).permute(0, 1, 3, 2, 4, 5)
    return blocks.reshape(b, rows, cols, CELL_H * CELL_W, 3)


def from_blocks(blocks):
    """(B, rows, cols, 72, 3) -> (B, rows*12, cols*6, 3)."""
    b, rows, cols = blocks.shape[:3]
    image = blocks.reshape(b, rows, cols, CELL_H, CELL_W, 3).permute(0, 1, 3, 2, 4, 5)
    return image.reshape(b, rows * CELL_H, cols * CELL_W, 3)


def glyph_masks(device):
    """(G, 72) float masks, 1 where a glyph shows its fg colour."""
    return torch.from_numpy(MASKS.reshape(len(MASKS), -1)).to(device, torch.float32)


def glyph_colours(blocks, masks):
    """Least-squares fg and bg of every glyph in every cell, each (B, rows, cols, G, 3)."""
    n_in = masks.sum(1)[:, None]
    n_out = masks.shape[1] - n_in
    sum_in = torch.einsum("gp,brcpk->brcgk", masks, blocks)
    sum_out = blocks.sum(3, keepdim=True) - sum_in
    fg = sum_in / n_in.clamp(min=1)
    bg = sum_out / n_out.clamp(min=1)
    # A glyph with an empty region shows a single colour, so its unused colour copies the other.
    return torch.where(n_in == 0, bg, fg), torch.where(n_out == 0, fg, bg)


def glyph_errors(blocks, masks):
    """Squared error per pixel of every glyph at its optimal colours, (B, rows, cols, G)."""
    fg, bg = glyph_colours(blocks, masks)
    n_in = masks.sum(1)
    n_out = masks.shape[1] - n_in
    energy = (blocks**2).sum((3, 4))[..., None]
    # With mean colours, a region's squared error is its energy minus count * mean^2.
    explained = n_in * (fg**2).sum(-1) + n_out * (bg**2).sum(-1)
    return (energy - explained).clamp(min=0) / masks.shape[1]


def render_weighted(images, weights):
    """Render images with glyph weights (B, rows, cols, G); one-hot weights give exactly what a terminal shows."""
    masks = glyph_masks(images.device)
    fg, bg = glyph_colours(to_blocks(images), masks)
    return draw(weights, fg, bg, masks)


def draw(weights, fg, bg, masks):
    """Blend glyphs by weights (B, rows, cols, G), each drawn in its own fg and bg (B, rows, cols, G, 3)."""
    shown = torch.einsum("brcg,brcgk,gp->brcpk", weights, fg, masks)
    shown = shown + torch.einsum("brcg,brcgk,gp->brcpk", weights, bg, 1 - masks)
    return from_blocks(shown)
