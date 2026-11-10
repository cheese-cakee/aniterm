"""Glyph network: sees the whole frame and picks a glyph per cell, starting from the exact per-cell solver."""

import math

import numpy as np
import torch
from torch import nn

from aniterm.baselines import to_uint8
from aniterm.cells import Cells
from aniterm.glyphs import CELL_H, CELL_W, MASKS
from aniterm.soft_render import glyph_colours, glyph_errors, glyph_masks, to_blocks

N_GLYPHS = len(MASKS)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return torch.relu(x + self.body(x))


class GlyphNet(nn.Module):
    """Logits = -k * per-glyph error (the exact solver) + a learned correction from cell context."""

    def __init__(self, width=96, depth=6):
        super().__init__()
        self.stem = nn.Conv2d(3 * CELL_H * CELL_W + N_GLYPHS, width, 1)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(depth)])
        self.head = nn.Conv2d(width, N_GLYPHS, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Large enough that the untrained net's argmax is the exact solver's choice.
        self.log_k = nn.Parameter(torch.tensor(math.log(2000.0)))

    def forward(self, images):
        """images (B, H, W, 3) in [0, 1] -> glyph logits (B, rows, cols, G)."""
        blocks = to_blocks(images)
        errors = glyph_errors(blocks, glyph_masks(images.device))
        features = torch.cat([blocks.flatten(3) * 2 - 1, errors.sqrt() * 10], -1).permute(0, 3, 1, 2)
        correction = self.head(self.blocks(self.stem(features))).permute(0, 2, 3, 1)
        return correction - self.log_k.exp() * errors


def load_net(path, device="cuda"):
    net = GlyphNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.eval()


@torch.no_grad()
def net_cells(net, image):
    """Cells for one uint8 frame: the net's glyph with its least-squares colours."""
    device = next(net.parameters()).device
    images = torch.from_numpy(np.ascontiguousarray(image)).to(device, torch.float32)[None] / 255
    glyph = net(images).argmax(-1)
    fg, bg = glyph_colours(to_blocks(images), glyph_masks(device))
    index = glyph[..., None, None].expand(*glyph.shape, 1, 3)

    def chosen(colours):
        return to_uint8((colours.gather(3, index)[0, :, :, 0] * 255).cpu().numpy())

    return Cells(glyph[0].cpu().numpy(), chosen(fg), chosen(bg))
