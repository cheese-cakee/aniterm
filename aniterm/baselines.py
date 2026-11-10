"""Non-learned renderers: half-block, exact per-cell solver, and chafa."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from aniterm.ansi import parse_ansi
from aniterm.cells import Cells, split_cells
from aniterm.glyphs import CELL_H, HALF_BLOCK, MASKS
from aniterm.soft_render import glyph_colours, glyph_errors, glyph_masks, to_blocks

CHAFA_SYMBOLS = "space+solid+quad+half+sextant"


def halfblock_cells(image):
    """Each cell shows '▀': mean of its top half as fg, bottom half as bg."""
    blocks = split_cells(image).astype(np.float32)
    top = blocks[:, :, :CELL_H // 2].mean(axis=(2, 3))
    bottom = blocks[:, :, CELL_H // 2:].mean(axis=(2, 3))
    glyph = np.full(blocks.shape[:2], HALF_BLOCK)
    return Cells(glyph, to_uint8(top), to_uint8(bottom))


def exact_cells(image, device="cuda"):
    """Per cell, the glyph and two colours with the least squared error against the image."""
    blocks = torch.from_numpy(split_cells(image)).to(device, torch.float32)
    rows, cols = blocks.shape[:2]
    pixels = blocks.reshape(rows * cols, -1, 3)
    masks = torch.from_numpy(MASKS.reshape(len(MASKS), -1)).to(device, torch.float32)

    n_in = masks.sum(1)[None, :, None]
    n_out = masks.shape[1] - n_in
    sum_in = torch.einsum("gp,npc->ngc", masks, pixels)
    sum_out = pixels.sum(1)[:, None, :] - sum_in
    # Squared error with optimal colours is the total energy minus what each region's mean explains.
    explained = (sum_in**2 / n_in.clamp(min=1)).sum(2) + (sum_out**2 / n_out.clamp(min=1)).sum(2)
    best = explained.argmax(1)

    pick = torch.arange(len(best), device=device)
    fg = sum_in[pick, best] / n_in[0, best].clamp(min=1)
    bg = sum_out[pick, best] / n_out[0, best].clamp(min=1)
    empty_fg = n_in[0, best, 0] == 0
    fg[empty_fg] = bg[empty_fg]
    empty_bg = n_out[0, best, 0] == 0
    bg[empty_bg] = fg[empty_bg]

    def grid(t):
        return t.reshape(rows, cols, *t.shape[1:]).cpu().numpy()

    return Cells(grid(best), to_uint8(grid(fg)), to_uint8(grid(bg)))


def chafa_cells(image, workdir=None):
    """Run chafa at its highest effort on the image, with the same glyph set and grid."""
    rows, cols = image.shape[0] // CELL_H, image.shape[1] // 6
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        path = Path(tmp) / "frame.png"
        Image.fromarray(image).save(path)
        out = subprocess.run(
            ["chafa", "-f", "symbols", "-c", "full", "--symbols", CHAFA_SYMBOLS,
             "-s", f"{cols}x{rows}", "--stretch", "-w", "9", "--font-ratio", "1/2",
             "--polite", "on", "--bg", "000000", str(path)],
            capture_output=True, check=True, text=True,
        ).stdout
    return parse_ansi(out, rows, cols)


def to_uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


class HysteresisRenderer:
    """Exact solver that keeps a cell's previous glyph while it stays within tol RMS (0-255) of the best glyph."""

    def __init__(self, tol, device="cuda"):
        self.tol, self.device, self.prev_glyph = tol, device, None

    def __call__(self, image):
        blocks = to_blocks(torch.from_numpy(np.ascontiguousarray(image)).to(self.device, torch.float32)[None])
        masks = glyph_masks(self.device)
        fg, bg = (c[0] for c in glyph_colours(blocks, masks))
        rms = (glyph_errors(blocks, masks)[0] / 3).sqrt()
        glyph = rms.argmin(-1)
        if self.prev_glyph is not None:
            # Colours always follow the frame: holding them builds up drift that later lands as one visible jump.
            keep = rms.gather(-1, self.prev_glyph[..., None])[..., 0] <= rms.amin(-1) + self.tol
            glyph = torch.where(keep, self.prev_glyph, glyph)
        self.prev_glyph = glyph
        index = glyph[..., None, None].expand(*glyph.shape, 1, 3)
        fg, bg = fg.gather(2, index)[:, :, 0], bg.gather(2, index)[:, :, 0]
        return Cells(glyph.cpu().numpy(), to_uint8(fg.cpu().numpy()), to_uint8(bg.cpu().numpy()))
