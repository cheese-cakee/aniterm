"""Playback on fused CUDA kernels (csrc/glyph_kernels.cu): NetRenderer's output within float tolerance, faster."""

import copy
import ctypes
import functools
from pathlib import Path

import numpy as np
import torch

from aniterm.cells import Cells
from aniterm.glyphs import CELL_H, CELL_W, MASKS
from aniterm.net import COLOUR_RANGE

KERNEL_LIBRARY = Path(__file__).with_name("_glyph_kernels.so")
N_GLYPHS, FEATURES = len(MASKS), 3 * MASKS[0].size * 3 + len(MASKS)


@functools.cache
def library():
    """The C-ABI kernels from csrc/glyph_kernels.cu; build them with `make`."""
    lib = ctypes.CDLL(str(KERNEL_LIBRARY))
    pointer, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.aniterm_features.argtypes = [pointer] * 4 + [integer] + [pointer] * 2 + [integer] * 3 + [pointer]
    lib.aniterm_pick.argtypes = ([pointer, pointer, integer] + [pointer] * 8 + [integer, real, real] + [pointer] * 4
                                 + [integer] * 3 + [pointer])
    if N_GLYPHS > lib.aniterm_max_glyphs():
        raise ValueError(f"{N_GLYPHS} glyphs exceed the kernels' limit of {lib.aniterm_max_glyphs()}")
    return lib


def check(error):
    if error:
        raise RuntimeError(f"CUDA kernel launch failed with cudaError {error}")


def check_image(t):
    if not (t.is_cuda and t.dtype == torch.uint8 and t.is_contiguous() and t.dim() == 4 and t.shape[3] == 3):
        raise ValueError("expected a contiguous uint8 CUDA image (N, H, W, 3)")
    if t.shape[1] % CELL_H or t.shape[2] % CELL_W:
        raise ValueError("image size must be a whole number of cells")


def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def features(cur, prev, shown, bits):
    """Net input (N, 648 + glyphs, rows, cols) in channels-last storage and relative glyph errors
    (N, rows, cols, glyphs)."""
    for t in (cur, prev, shown):
        check_image(t)
    if prev.shape != cur.shape or shown.shape != cur.shape:
        raise ValueError("images must have the same shape")
    n, h, w, _ = cur.shape
    feats = torch.empty(n, h // CELL_H, w // CELL_W, FEATURES, device=cur.device)
    relative = torch.empty(n, h // CELL_H, w // CELL_W, N_GLYPHS, device=cur.device)
    check(library().aniterm_features(cur.data_ptr(), prev.data_ptr(), shown.data_ptr(), bits.data_ptr(), N_GLYPHS,
                                     feats.data_ptr(), relative.data_ptr(), n, h, w, stream()))
    return feats.permute(0, 3, 1, 2), relative


def pick(cur, head, colour_head, relative, keep, hold, prev_glyph, prev_fg, prev_bg, bits, prior_scale, colour_range):
    """Per cell: the argmax glyph (prev_glyph's logit raised by keep; -1 for none), its shifted least-squares fg and
    bg, and the frame drawn from them; where hold > 0 (and there is a previous glyph) the previous cell, exactly."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    if not (head.is_contiguous() and head.dtype in (torch.float16, torch.float32) and head.shape == (*cells, N_GLYPHS)):
        raise ValueError(f"expected a contiguous float16 or float32 glyph head {(*cells, N_GLYPHS)}")
    for t, channels in ((colour_head, 6), (relative, N_GLYPHS), (keep[..., None], 1), (hold[..., None], 1)):
        if not (t.is_contiguous() and t.dtype == torch.float32 and t.shape == (*cells, channels)):
            raise ValueError(f"expected contiguous float32 {(*cells, channels)}, got {tuple(t.shape)}")
    if not (prev_glyph.is_contiguous() and prev_glyph.dtype == torch.int64 and prev_glyph.shape == cells):
        raise ValueError(f"expected contiguous int64 previous glyphs {cells}")
    for t in (prev_fg, prev_bg):
        if not (t.is_contiguous() and t.dtype == torch.uint8 and t.shape == (*cells, 3)):
            raise ValueError(f"expected contiguous uint8 previous colours {(*cells, 3)}")
    glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
    fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
    bg = torch.empty_like(fg)
    shown = torch.empty_like(cur)
    check(library().aniterm_pick(cur.data_ptr(), head.data_ptr(), int(head.dtype == torch.float16),
                                 colour_head.data_ptr(), relative.data_ptr(), keep.data_ptr(), hold.data_ptr(),
                                 prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(), bits.data_ptr(),
                                 N_GLYPHS, prior_scale, colour_range, glyph.data_ptr(), fg.data_ptr(), bg.data_ptr(),
                                 shown.data_ptr(), n, h, w, stream()))
    return glyph, fg, bg, shown


def glyph_bits(device):
    """(G, 3) int32 bitmasks: bit p of glyph g's word p // 32 is set where the glyph shows fg."""
    flat = MASKS.reshape(len(MASKS), -1).astype(np.uint64)
    bits = np.zeros((len(MASKS), 3), np.uint64)
    for p in range(flat.shape[1]):
        bits[:, p // 32] |= flat[:, p] << np.uint64(p % 32)
    return torch.from_numpy(bits.astype(np.uint32).view(np.int32)).to(device)


class FastRenderer:
    """NetRenderer on fused kernels: uint8 frames in, cells out, history kept on the GPU. half runs the network's
    convolutions in fp16 (on a copy, so the caller's net is untouched); the kernels stay fp32."""

    def __init__(self, net, half=False):
        self.net = copy.deepcopy(net).half() if half else net
        self.net = self.net.to(memory_format=torch.channels_last)
        self.dtype = torch.float16 if half else torch.float32
        self.device = next(net.parameters()).device
        self.bits = glyph_bits(self.device)
        self.tc_masks = None  # built on first use: the tensor-core kernel's module imports this one
        self.prior_scale = net.prior_scale.item()
        self.staging, self.prev = None, None

    def features(self, cur, prev_src, prev_shown):
        """Net input (fp16 when the net runs in fp16) and relative errors, from the tensor-core kernel."""
        from aniterm.features_tc import features_tc, tc_masks

        if self.tc_masks is None:
            self.tc_masks = tc_masks(self.device)
        return features_tc(cur, prev_src, prev_shown, *self.tc_masks, half_features=self.dtype == torch.float16)

    def heads(self, feats):
        """The net's glyph, colour, keep and hold heads, laid out per cell as the pick kernel reads them."""
        hidden = self.net.blocks(self.net.stem(feats.to(self.dtype)))
        head = self.net.glyph_head(hidden).permute(0, 2, 3, 1).contiguous()
        colour = self.net.colour_head(hidden).permute(0, 2, 3, 1).float().contiguous()
        keep = torch.nn.functional.softplus(self.net.keep_head(hidden).float())[:, 0].contiguous()
        hold = self.net.hold_head(hidden).float()[:, 0].contiguous()
        return head, colour, keep, hold

    def staging_buffer(self, shape):
        """The pinned host buffer the next frame is uploaded from; a reader can fill it in place."""
        if self.staging is None or tuple(self.staging.shape) != tuple(shape):
            self.staging = torch.empty(tuple(shape), dtype=torch.uint8).pin_memory()
        return self.staging

    def __call__(self, image):
        self.staging_buffer(image.shape).numpy()[...] = image
        return self.render_staged()

    def reset(self):
        """Forget the previous frame, so the next one starts a new sequence."""
        self.prev = None

    @torch.no_grad()
    def render_staged(self):
        """Render the frame currently in the staging buffer."""
        cur = self.staging.to(self.device, non_blocking=True)[None]
        if self.prev is None:
            # The first frame has no history: it stands in as its own previous frame and output, with no glyph.
            cells = (1, cur.shape[1] // CELL_H, cur.shape[2] // CELL_W)
            no_colours = torch.zeros(*cells, 3, dtype=torch.uint8, device=self.device)
            self.prev = (cur, cur, torch.full(cells, -1, device=self.device), no_colours, no_colours)
        prev_src, prev_shown, prev_glyph, prev_fg, prev_bg = self.prev
        feats, relative = self.features(cur, prev_src, prev_shown)
        head, colour, keep, hold = self.heads(feats)
        glyph, fg, bg, shown = pick(cur, head, colour, relative, keep, hold, prev_glyph, prev_fg, prev_bg, self.bits,
                                    self.prior_scale, COLOUR_RANGE)
        self.prev = (cur, shown, glyph, fg, bg)
        return Cells(glyph[0].cpu().numpy(), fg[0].cpu().numpy(), bg[0].cpu().numpy())


class GraphRenderer(FastRenderer):
    """FastRenderer recorded once as a CUDA graph and replayed per frame: one launch instead of dozens."""

    def __init__(self, net, half=False):
        super().__init__(net, half)
        self.graph, self.graph_shape, self.fresh = None, None, True

    def reset(self):
        self.fresh = True

    def capture(self):
        """Allocate fixed buffers for the staging frame's size, warm up, and record one step as a graph."""
        h, w, _ = self.staging.shape
        rows, cols = h // CELL_H, w // CELL_W
        self.cur, self.prev_src, self.prev_shown = (
            torch.empty(1, h, w, 3, dtype=torch.uint8, device=self.device) for _ in range(3))
        self.prev_glyph = torch.full((1, rows, cols), -1, dtype=torch.int64, device=self.device)
        self.prev_fg, self.prev_bg = (torch.zeros(1, rows, cols, 3, dtype=torch.uint8, device=self.device)
                                      for _ in range(2))
        self.glyph_host = torch.empty(rows, cols, dtype=torch.int64).pin_memory()
        self.fg_host = torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory()
        self.bg_host = torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory()
        # Warm up on a side stream first: cuDNN picks its algorithms and allocates, which a capture cannot do.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()
        self.graph_shape, self.fresh = tuple(self.staging.shape), True

    def step(self):
        """Upload, render and download one frame using only the fixed buffers."""
        self.cur.copy_(self.staging[None], non_blocking=True)
        feats, relative = self.features(self.cur, self.prev_src, self.prev_shown)
        head, colour, keep, hold = self.heads(feats)
        glyph, fg, bg, shown = pick(self.cur, head, colour, relative, keep, hold, self.prev_glyph, self.prev_fg,
                                    self.prev_bg, self.bits, self.prior_scale, COLOUR_RANGE)
        self.prev_src.copy_(self.cur)
        self.prev_shown.copy_(shown)
        self.prev_glyph.copy_(glyph)
        self.prev_fg.copy_(fg)
        self.prev_bg.copy_(bg)
        self.glyph_host.copy_(glyph[0], non_blocking=True)
        self.fg_host.copy_(fg[0], non_blocking=True)
        self.bg_host.copy_(bg[0], non_blocking=True)

    @torch.no_grad()
    def render_staged(self):
        if self.graph is None or self.graph_shape != tuple(self.staging.shape):
            self.capture()
        if self.fresh:
            # The first frame has no history, so it stands in as its own previous frame and output.
            self.prev_src.copy_(self.staging[None])
            self.prev_shown.copy_(self.staging[None])
            self.prev_glyph.fill_(-1)
            self.fresh = False
        self.graph.replay()
        torch.cuda.current_stream().synchronize()
        # Copies, because the host buffers are overwritten by the next replay.
        return Cells(self.glyph_host.numpy().copy(), self.fg_host.numpy().copy(), self.bg_host.numpy().copy())
