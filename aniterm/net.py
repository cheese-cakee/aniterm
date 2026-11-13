"""Glyph network: picks each cell's glyph and a colour shift from the frame, the previous frame and what was shown."""

import numpy as np
import torch
from torch import nn

from aniterm.baselines import to_uint8
from aniterm.cells import Cells, render
from aniterm.glyphs import CELL_H, CELL_W, MASKS
from aniterm.soft_render import glyph_colours, glyph_errors, glyph_masks, to_blocks

N_GLYPHS = len(MASKS)
CELL_PIXELS = 3 * CELL_H * CELL_W
COLOUR_RANGE = 32 / 255  # largest shift the net may apply to a least-squares colour


PRIOR_SCALE = 4.0  # initial logit gap per unit of relative error
KEEP_INIT = -4.0  # keep-head bias: softplus(-4) is about 0.02, so training starts with almost no stickiness
HOLD_INIT = -4.0  # hold-head bias: sigmoid(-4) is about 0.02, so training starts updating nearly every cell


def with_keep(base, keep, prev_glyph):
    """Policy logits: base logits plus each cell's keep bonus on the glyph it showed last frame."""
    if prev_glyph is None:
        return base
    # Only the kept glyph's logit changes, as in the CUDA pick kernel; this also stays exact for a non-finite keep.
    return base.scatter_add(-1, prev_glyph[..., None], keep[..., None])


def relative_errors(errors):
    """Glyph errors measured from the cell's best, in units of the cell's error spread."""
    # Keeps the prior's logit gaps moderate, so the softmax is not saturated.
    return (errors - errors.amin(-1, keepdim=True)) / (errors.std(-1, keepdim=True) + 1e-4)


def reference_logits(images):
    """Logits of the untrained net: the exact solver's preference, used as the RL anchor."""
    masks = glyph_masks(images.device)
    return -PRIOR_SCALE * relative_errors(glyph_errors(to_blocks(images), masks))


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return torch.relu(x + self.body(x))


class GlyphNet(nn.Module):
    """Logits = exact-solver prior + learned correction, plus a learned bonus for keeping last frame's glyph;
    colours = least-squares + bounded learned shift; and a per-cell hold logit: hold keeps exactly what the screen
    shows (glyph and colours, so nothing is sent), as a video codec skips a block."""

    def __init__(self, width=96, depth=6):
        super().__init__()
        self.stem = nn.Conv2d(3 * CELL_PIXELS + N_GLYPHS, width, 1)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(depth)])
        self.glyph_head = nn.Conv2d(width, N_GLYPHS, 1)
        self.colour_head = nn.Conv2d(width, 6, 1)
        self.keep_head = nn.Conv2d(width, 1, 1)
        self.hold_head = nn.Conv2d(width, 1, 1)
        for head in (self.glyph_head, self.colour_head, self.keep_head, self.hold_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.keep_head.bias, KEEP_INIT)
        nn.init.constant_(self.hold_head.bias, HOLD_INIT)
        self.prior_scale = nn.Parameter(torch.tensor(PRIOR_SCALE))

    def forward(self, images, prev_images, prev_shown):
        """(B, H, W, 3) images in [0, 1] -> base glyph logits (B, rows, cols, G), keep bonus (B, rows, cols),
        hold logit (B, rows, cols), and fg, bg (B, rows, cols, G, 3). with_keep combines the first two."""
        masks = glyph_masks(images.device)
        blocks = to_blocks(images)
        fg, bg = glyph_colours(blocks, masks)
        relative = relative_errors(glyph_errors(blocks, masks))
        features = torch.cat([
            blocks.flatten(3) * 2 - 1,
            to_blocks(prev_images).flatten(3) * 2 - 1,
            to_blocks(prev_shown).flatten(3) * 2 - 1,
            relative.clamp(max=10) / 5,
        ], -1).permute(0, 3, 1, 2)
        hidden = self.blocks(self.stem(features))
        base = self.glyph_head(hidden).permute(0, 2, 3, 1) - self.prior_scale * relative
        keep = nn.functional.softplus(self.keep_head(hidden))[:, 0]
        hold = self.hold_head(hidden)[:, 0]
        shift = (torch.tanh(self.colour_head(hidden)) * COLOUR_RANGE).permute(0, 2, 3, 1)[..., None, :]
        return base, keep, hold, (fg + shift[..., :3]).clamp(0, 1), (bg + shift[..., 3:]).clamp(0, 1)


def load_into(net, path, device):
    """Load a checkpoint; one saved before the hold head existed keeps that head at its initial (never hold)."""
    missing, unexpected = net.load_state_dict(torch.load(path, map_location=device), strict=False)
    if unexpected or any(not key.startswith("hold_head.") for key in missing):
        raise RuntimeError(f"checkpoint {path} does not fit GlyphNet: missing {missing}, unexpected {unexpected}")
    return net


def load_net(path, device="cuda"):
    return load_into(GlyphNet().to(device), path, device).eval()


def to_tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32) / 255


class NetRenderer:
    """Renders a frame sequence with the net, feeding each frame's output into the next."""

    def __init__(self, net):
        self.net = net
        self.prev = None
        self.keep_sum, self.held, self.skipped, self.cells = 0.0, 0, 0, 0

    @torch.no_grad()
    def __call__(self, image):
        images = to_tensor(image[None], next(self.net.parameters()).device)
        # The first frame has no history, so it stands in as its own previous frame and output, with no glyph.
        prev_images, prev_shown, prev_glyph, prev_cells = self.prev or (images, images, None, None)
        base, keep, hold, fg, bg = self.net(images, prev_images, prev_shown)
        glyph = with_keep(base, keep, prev_glyph).argmax(-1)
        index = glyph[..., None, None].expand(*glyph.shape, 1, 3)

        def chosen(colours):
            return to_uint8((colours.gather(3, index)[0, :, :, 0] * 255).cpu().numpy())

        cells = Cells(glyph[0].cpu().numpy(), chosen(fg), chosen(bg))
        if prev_cells is not None:
            skip = (hold[0] > 0).cpu().numpy()
            cells = Cells(np.where(skip, prev_cells.glyph, cells.glyph),
                          np.where(skip[..., None], prev_cells.fg, cells.fg),
                          np.where(skip[..., None], prev_cells.bg, cells.bg))
            glyph = torch.from_numpy(cells.glyph).to(glyph.device)[None]
            # How sticky the policy is: a freeze would show here first, as keep and holds rise toward every cell.
            self.keep_sum += keep.sum().item()
            self.held += (glyph == prev_glyph).sum().item()
            self.skipped += int(skip.sum())
            self.cells += glyph.numel()
        self.prev = (images, to_tensor(render(cells)[None], images.device), glyph, cells)
        return cells
