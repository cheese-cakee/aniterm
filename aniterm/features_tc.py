"""GlyphNet features on tensor cores (csrc/features_tc.cu): fast.features' outputs, faster, optionally in fp16."""

import ctypes
import functools
from pathlib import Path

import torch

from aniterm.fast import FEATURES, N_GLYPHS, check, check_image, stream
from aniterm.glyphs import CELL_H, CELL_W, MASKS

KERNEL_LIBRARY = Path(__file__).with_name("_features_tc.so")
K_PAD, TILE = 80, 16  # the kernel's pixel and glyph padding to WMMA tile sizes


@functools.cache
def library():
    """The C-ABI kernel from csrc/features_tc.cu; build it with `make`."""
    lib = ctypes.CDLL(str(KERNEL_LIBRARY))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.aniterm_features_tc.argtypes = [pointer] * 5 + [integer] + [pointer] * 2 + [integer] * 4 + [pointer]
    if N_GLYPHS > lib.aniterm_features_tc_max_glyphs():
        raise ValueError(f"{N_GLYPHS} glyphs exceed the kernel's limit of {lib.aniterm_features_tc_max_glyphs()}")
    return lib


def padded_glyphs(glyphs):
    return -(-glyphs // TILE) * TILE


def tc_masks(device, masks=MASKS):
    """uint8 masks (glyphs padded to 16, 80), zero padded, and int32 fg pixel counts per glyph."""
    flat = torch.from_numpy(masks.reshape(len(masks), -1)).to(device)
    padded = torch.zeros(padded_glyphs(len(masks)), K_PAD, dtype=torch.uint8, device=device)
    padded[:len(masks), :flat.shape[1]] = flat
    return padded, flat.sum(1, dtype=torch.int32)


def features_tc(cur, prev, shown, masks, n_in, half_features=False):
    """Net input (N, 648 + glyphs, rows, cols) in channels-last storage (fp16 if half_features, else fp32) and
    relative glyph errors (N, rows, cols, glyphs) fp32, from tc_masks' masks and counts; glyphs must be even, 2..512."""
    for t in (cur, prev, shown):
        check_image(t)
    if prev.shape != cur.shape or shown.shape != cur.shape:
        raise ValueError("images must have the same shape")
    glyphs = n_in.numel()
    if not (n_in.is_cuda and n_in.dtype == torch.int32 and n_in.is_contiguous() and n_in.dim() == 1):
        raise ValueError("expected contiguous int32 CUDA fg pixel counts (glyphs,)")
    if not (masks.is_cuda and masks.dtype == torch.uint8 and masks.is_contiguous()
            and masks.shape == (padded_glyphs(glyphs), K_PAD)):
        raise ValueError(f"expected contiguous uint8 CUDA masks {(padded_glyphs(glyphs), K_PAD)}")
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    dtype = torch.float16 if half_features else torch.float32
    feats = torch.empty(*cells, FEATURES - N_GLYPHS + glyphs, dtype=dtype, device=cur.device)
    relative = torch.empty(*cells, glyphs, device=cur.device)
    check(library().aniterm_features_tc(cur.data_ptr(), prev.data_ptr(), shown.data_ptr(), masks.data_ptr(),
                                        n_in.data_ptr(), glyphs, feats.data_ptr(), relative.data_ptr(), n, h, w,
                                        int(half_features), stream()))
    return feats.permute(0, 3, 1, 2), relative
