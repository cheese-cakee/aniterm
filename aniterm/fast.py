"""Playback on fused CUDA kernels (csrc/glyph_kernels.cu): NetRenderer's output within float tolerance, faster."""

import functools
from pathlib import Path

import numpy as np
import torch

from aniterm.cells import Cells
from aniterm.glyphs import MASKS
from aniterm.net import COLOUR_RANGE

KERNEL_SOURCE = Path(__file__).resolve().parent.parent / "csrc" / "glyph_kernels.cu"


@functools.cache
def kernels():
    """Compile (once, cached on disk) and load the fused kernels."""
    from torch.utils.cpp_extension import load

    # No fused multiply-add, so the kernels round like the separate PyTorch operations they replace.
    return load("aniterm_glyph_kernels", [str(KERNEL_SOURCE)], extra_cuda_cflags=["-O3", "-fmad=false"])


def glyph_bits(device):
    """(G, 3) int32 bitmasks: bit p of glyph g's word p // 32 is set where the glyph shows fg."""
    flat = MASKS.reshape(len(MASKS), -1).astype(np.uint64)
    bits = np.zeros((len(MASKS), 3), np.uint64)
    for p in range(flat.shape[1]):
        bits[:, p // 32] |= flat[:, p] << np.uint64(p % 32)
    return torch.from_numpy(bits.astype(np.uint32).view(np.int32)).to(device)


class FastRenderer:
    """NetRenderer on fused kernels: uint8 frames in, cells out, history kept on the GPU."""

    def __init__(self, net):
        self.net = net.to(memory_format=torch.channels_last)
        self.device = next(net.parameters()).device
        self.bits = glyph_bits(self.device)
        self.prior_scale = net.prior_scale.item()
        self.staging, self.prev = None, None

    @torch.no_grad()
    def __call__(self, image):
        if self.staging is None:
            self.staging = torch.empty(image.shape, dtype=torch.uint8).pin_memory()
        self.staging.numpy()[...] = image
        cur = self.staging.to(self.device, non_blocking=True)[None]
        # The first frame has no history, so it stands in as its own previous frame and output.
        prev_src, prev_shown = self.prev or (cur, cur)
        features, relative = kernels().features(cur, prev_src, prev_shown, self.bits)
        hidden = self.net.blocks(self.net.stem(features))
        head = self.net.glyph_head(hidden).permute(0, 2, 3, 1).contiguous()
        colour = self.net.colour_head(hidden).permute(0, 2, 3, 1).contiguous()
        glyph, fg, bg, shown = kernels().pick(cur, head, colour, relative, self.bits, self.prior_scale, COLOUR_RANGE)
        self.prev = (cur, shown)
        return Cells(glyph[0].cpu().numpy(), fg[0].cpu().numpy(), bg[0].cpu().numpy())
