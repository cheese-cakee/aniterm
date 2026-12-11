"""Playback on fused CUDA kernels (csrc/glyph_kernels.cu): NetRenderer's output within float tolerance, faster."""

import copy
import ctypes
import functools
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aniterm.cells import Cells
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, MASKS
from aniterm.net import COLOUR_RANGE, KEEP_MAX, fold_bn_into_dw

KERNEL_LIBRARY = Path(__file__).with_name("_glyph_kernels.so")
N_GLYPHS, FEATURES = len(MASKS), 3 * MASKS[0].size * 3 + len(MASKS)


@functools.cache
def library():
    """The C-ABI kernels from csrc/glyph_kernels.cu; build them with `make`."""
    lib = ctypes.CDLL(str(KERNEL_LIBRARY))
    pointer, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.aniterm_features.argtypes = [pointer] * 4 + [integer] + [pointer] * 2 + [integer] * 3 + [pointer]
    lib.aniterm_pick.argtypes = (
        [pointer, pointer, integer, pointer, integer, pointer, pointer, integer, pointer, integer]
        + [pointer] * 4
        + [integer, real, real]
        + [pointer] * 4
        + [integer] * 3
        + [pointer]
    )
    lib.aniterm_pick_oklab.argtypes = (
        [pointer, pointer, integer, pointer, integer, integer, pointer, pointer, integer, pointer, integer]
        + [pointer] * 8
        + [integer, real]
        + [pointer] * 6
        + [integer] * 3
        + [pointer]
    )
    lib.aniterm_pick_oklab_fused.argtypes = (
        [pointer, pointer, integer, pointer, integer, pointer, integer, integer]
        + [pointer, pointer, integer, pointer, integer]
        + [pointer] * 8
        + [integer, real]
        + [pointer] * 6
        + [integer] * 3
        + [pointer]
    )
    lib.aniterm_pick_oklab_topk.argtypes = (
        [pointer, pointer, integer, pointer, integer, pointer, integer, integer]
        + [pointer, pointer, pointer, pointer, integer, pointer, integer]
        + [pointer] * 8
        + [integer, real]
        + [pointer] * 6
        + [integer] * 3
        + [pointer]
    )
    lib.aniterm_pack_pix9.argtypes = [pointer] * 4 + [integer] * 4 + [pointer]
    lib.aniterm_pixel_enc0.argtypes = [pointer] * 5 + [integer, pointer] + [integer] * 5 + [pointer]
    lib.aniterm_oklab_apply_render.argtypes = (
        [pointer] * 4 + [integer, integer, pointer, integer] + [pointer] * 7 + [integer] * 3 + [pointer]
    )
    lib.aniterm_render_shown.argtypes = [pointer] * 4 + [integer, pointer] + [integer] * 3 + [pointer]
    lib.aniterm_pick_oklab_rerank.argtypes = (
        [pointer, pointer, integer, pointer, integer, pointer, integer, pointer, integer]
        + [pointer, integer, pointer, pointer, integer]
        + [pointer, pointer, pointer, pointer, integer, pointer, integer]
        + [pointer] * 8
        + [integer, real]
        + [pointer] * 6
        + [integer] * 3
        + [pointer]
    )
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


def _check_float_or_half(t, shape, name):
    if not (t.is_cuda and t.is_contiguous() and t.dtype in (torch.float16, torch.float32) and t.shape == shape):
        raise ValueError(f"expected contiguous float16 or float32 CUDA {name} {shape}, got {tuple(t.shape)} {t.dtype}")


def features(cur, prev, shown, bits):
    """Net input (N, 648 + glyphs, rows, cols) in channels-last storage and relative glyph errors
    (N, rows, cols, glyphs)."""
    for t in (cur, prev, shown):
        check_image(t)
    if prev.shape != cur.shape or shown.shape != cur.shape:
        raise ValueError("images must have the same shape")
    glyphs = int(bits.shape[0])
    n, h, w, _ = cur.shape
    feats_ch = 3 * MASKS[0].size * 3 + glyphs
    feats = torch.empty(n, h // CELL_H, w // CELL_W, feats_ch, device=cur.device)
    relative = torch.empty(n, h // CELL_H, w // CELL_W, glyphs, device=cur.device)
    check(library().aniterm_features(cur.data_ptr(), prev.data_ptr(), shown.data_ptr(), bits.data_ptr(), glyphs,
                                     feats.data_ptr(), relative.data_ptr(), n, h, w, stream()))
    return feats.permute(0, 3, 1, 2), relative


def pick(cur, head, colour_head, relative, keep, hold, prev_glyph, prev_fg, prev_bg, bits, prior_scale, colour_range,
         out=None):
    """Per cell: the argmax glyph (prev_glyph's logit raised by keep; -1 for none), its shifted least-squares fg and
    bg, and the frame drawn from them; where hold > 0 (and there is a previous glyph) the previous cell, exactly.
    head, colour_head, keep, and hold may independently be float16 or float32."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    glyphs = int(head.shape[-1])
    if glyphs <= 0 or glyphs > int(bits.shape[0]):
        raise ValueError(f"glyph head count {glyphs} out of range for bits table of size {bits.shape[0]}")
    _check_float_or_half(head, (*cells, glyphs), "glyph head")
    _check_float_or_half(colour_head, (*cells, 6), "colour head")
    _check_float_or_half(keep, cells, "keep")
    _check_float_or_half(hold, cells, "hold")
    if not (relative.is_cuda and relative.is_contiguous() and relative.dtype == torch.float32
            and relative.shape == (*cells, glyphs)):
        raise ValueError(f"expected contiguous float32 {(*cells, glyphs)}, got {tuple(relative.shape)}")
    if not (prev_glyph.is_contiguous() and prev_glyph.dtype == torch.int64 and prev_glyph.shape == cells):
        raise ValueError(f"expected contiguous int64 previous glyphs {cells}")
    for t in (prev_fg, prev_bg):
        if not (t.is_contiguous() and t.dtype == torch.uint8 and t.shape == (*cells, 3)):
            raise ValueError(f"expected contiguous uint8 previous colours {(*cells, 3)}")
    if out is None:
        glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
        fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
        bg = torch.empty_like(fg)
        shown = torch.empty_like(cur)
    else:
        glyph, fg, bg, shown = out
    check(library().aniterm_pick(
        cur.data_ptr(),
        head.data_ptr(), int(head.dtype == torch.float16),
        colour_head.data_ptr(), int(colour_head.dtype == torch.float16),
        relative.data_ptr(),
        keep.data_ptr(), int(keep.dtype == torch.float16),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(), bits.data_ptr(),
        glyphs, prior_scale, colour_range,
        glyph.data_ptr(), fg.data_ptr(), bg.data_ptr(), shown.data_ptr(),
        n, h, w, stream(),
    ))
    return glyph, fg, bg, shown


def pick_oklab(cur, head, relative, keep, hold, prev_glyph, prev_fg, prev_bg, alpha_masks, a, b, c, inv_det,
               prior_scale, colour_shift=None, shift_mode=0, return_lab=False, out=None):
    """Per cell: argmax glyph (with keep & hold), exact 2x2 Oklab fg_lab/bg_lab for the chosen glyph, optional
    Oklab colour shift, oklab_to_srgb uint8 fg/bg, and alpha-blended uint8 shown."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    glyphs = alpha_masks.shape[0]
    _check_float_or_half(head, (*cells, glyphs), "glyph head")
    _check_float_or_half(keep, cells, "keep")
    _check_float_or_half(hold, cells, "hold")
    if colour_shift is not None:
        _check_float_or_half(colour_shift, (*cells, 6), "colour_shift")
    if not (relative.is_cuda and relative.is_contiguous() and relative.dtype == torch.float32
            and relative.shape == (*cells, glyphs)):
        raise ValueError(f"expected contiguous float32 {(*cells, glyphs)}, got {tuple(relative.shape)}")
    if not (prev_glyph.is_contiguous() and prev_glyph.dtype == torch.int64 and prev_glyph.shape == cells):
        raise ValueError(f"expected contiguous int64 previous glyphs {cells}")
    for t in (prev_fg, prev_bg):
        if not (t.is_contiguous() and t.dtype == torch.uint8 and t.shape == (*cells, 3)):
            raise ValueError(f"expected contiguous uint8 previous colours {(*cells, 3)}")

    if out is None:
        glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
        fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
        bg = torch.empty_like(fg)
        shown = torch.empty_like(cur)
        fg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
        bg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
    else:
        glyph, fg, bg, shown = out[:4]
        fg_lab = out[4] if len(out) > 4 else None
        bg_lab = out[5] if len(out) > 5 else None

    shift_ptr = colour_shift.data_ptr() if colour_shift is not None else 0
    shift_half = int(colour_shift.dtype == torch.float16) if colour_shift is not None else 0
    fg_ptr = fg.data_ptr() if fg is not None else 0
    bg_ptr = bg.data_ptr() if bg is not None else 0
    shown_ptr = shown.data_ptr() if shown is not None else 0
    fg_lab_ptr = fg_lab.data_ptr() if fg_lab is not None else 0
    bg_lab_ptr = bg_lab.data_ptr() if bg_lab is not None else 0

    check(library().aniterm_pick_oklab(
        cur.data_ptr(),
        head.data_ptr(), int(head.dtype == torch.float16),
        shift_ptr, shift_half, int(shift_mode),
        relative.data_ptr(),
        keep.data_ptr(), int(keep.dtype == torch.float16),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(),
        alpha_masks.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), inv_det.data_ptr(),
        glyphs, prior_scale,
        glyph.data_ptr(), fg_ptr, bg_ptr, shown_ptr, fg_lab_ptr, bg_lab_ptr,
        n, h, w, stream(),
    ))
    if return_lab or (out is not None and len(out) > 4):
        return glyph, fg, bg, shown, fg_lab, bg_lab
    return glyph, fg, bg, shown


def pack_pix9(cur, prev, shown, half_out=False, out=None):
    """Fused uint8 (cur, prev, shown) -> 9-ch channels-last (N, 9, H, W) view for GlyphNet v2 pixel_enc."""
    for t in (cur, prev, shown):
        check_image(t)
    if prev.shape != cur.shape or shown.shape != cur.shape:
        raise ValueError("images must have the same shape")
    n, h, w, _ = cur.shape
    dtype = torch.float16 if half_out else torch.float32
    if out is None:
        out = torch.empty(n, h, w, 9, dtype=dtype, device=cur.device)
    elif not (out.is_cuda and out.is_contiguous() and out.dtype == dtype and out.shape == (n, h, w, 9)):
        raise ValueError(f"expected contiguous CUDA {(n, h, w, 9)} {dtype} out, got {tuple(out.shape)} {out.dtype}")
    check(library().aniterm_pack_pix9(
        cur.data_ptr(), prev.data_ptr(), shown.data_ptr(), out.data_ptr(), n, h, w, int(half_out), stream(),
    ))
    return out.permute(0, 3, 1, 2)


def pack_enc0_weight(conv):
    """Pre-pack pixel_enc[0] Conv2d(9, out_ch, (3,3), (3,3)) weight to (padded_out_ch, 96) fp16 for WMMA."""
    out_ch = conv.out_channels
    padded_oc = -(-out_ch // 16) * 16
    w = conv.weight.detach().permute(0, 2, 3, 1).contiguous().reshape(out_ch, 81).to(torch.float16)
    w_pad = torch.zeros(padded_oc, 96, dtype=torch.float16, device=w.device)
    w_pad[:out_ch, :81] = w
    return w_pad.contiguous()


def pixel_enc0(cur, prev, shown, weight_fp16, bias, out_ch, half_out=False, out=None):
    """Fused uint8 (cur, prev, shown) -> 3x3 stride-3 Conv2d + SiLU returning channels-last (N, out_ch, H/3, W/3)."""
    for t in (cur, prev, shown):
        check_image(t)
    if prev.shape != cur.shape or shown.shape != cur.shape:
        raise ValueError("images must have the same shape")
    n, h, w, _ = cur.shape
    dtype = torch.float16 if half_out else torch.float32
    ph, pw = h // 3, w // 3
    if out is None:
        out = torch.empty(n, ph, pw, out_ch, dtype=dtype, device=cur.device)
    elif not (out.is_cuda and out.is_contiguous() and out.dtype == dtype and out.shape == (n, ph, pw, out_ch)):
        raise ValueError(f"expected contiguous CUDA {(n, ph, pw, out_ch)} {dtype} out")
    b_ptr = bias.data_ptr() if bias is not None else 0
    b_half = int(bias.dtype == torch.float16) if bias is not None else 0
    check(library().aniterm_pixel_enc0(
        cur.data_ptr(), prev.data_ptr(), shown.data_ptr(),
        weight_fp16.data_ptr(), b_ptr, b_half, out.data_ptr(),
        n, h, w, out_ch, int(half_out), stream(),
    ))
    return out.permute(0, 3, 1, 2)


def pick_oklab_fused(cur, spatial_emb, err_mod, mask_basis, relative, keep, hold, prev_glyph, prev_fg, prev_bg,
                     alpha_masks, a, b, c, inv_det, prior_scale, return_lab=False, out=None):
    """Fused v2 head matmul + argmax glyph (with keep & hold) + exact 2x2 Oklab fg_lab/bg_lab (no base tensor)."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    basis_dim, glyphs = mask_basis.shape
    if glyphs != alpha_masks.shape[0]:
        raise ValueError(f"mask_basis glyphs {glyphs} != alpha_masks glyphs {alpha_masks.shape[0]}")
    _check_float_or_half(spatial_emb, (*cells, basis_dim), "spatial_emb")
    _check_float_or_half(err_mod, (*cells, 2), "err_mod")
    _check_float_or_half(mask_basis, (basis_dim, glyphs), "mask_basis")
    _check_float_or_half(keep, cells, "keep")
    _check_float_or_half(hold, cells, "hold")
    if not (relative.is_cuda and relative.is_contiguous() and relative.dtype == torch.float32
            and relative.shape == (*cells, glyphs)):
        raise ValueError(f"expected contiguous float32 {(*cells, glyphs)}, got {tuple(relative.shape)}")
    if not (prev_glyph.is_contiguous() and prev_glyph.dtype == torch.int64 and prev_glyph.shape == cells):
        raise ValueError(f"expected contiguous int64 previous glyphs {cells}")
    for t in (prev_fg, prev_bg):
        if not (t.is_contiguous() and t.dtype == torch.uint8 and t.shape == (*cells, 3)):
            raise ValueError(f"expected contiguous uint8 previous colours {(*cells, 3)}")

    if out is None:
        glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
        fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
        bg = torch.empty_like(fg)
        shown = torch.empty_like(cur)
        fg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
        bg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
    else:
        glyph, fg, bg, shown = out[:4]
        fg_lab = out[4] if len(out) > 4 else None
        bg_lab = out[5] if len(out) > 5 else None

    fg_ptr = fg.data_ptr() if fg is not None else 0
    bg_ptr = bg.data_ptr() if bg is not None else 0
    shown_ptr = shown.data_ptr() if shown is not None else 0
    fg_lab_ptr = fg_lab.data_ptr() if fg_lab is not None else 0
    bg_lab_ptr = bg_lab.data_ptr() if bg_lab is not None else 0

    check(library().aniterm_pick_oklab_fused(
        cur.data_ptr(),
        spatial_emb.data_ptr(), int(spatial_emb.dtype == torch.float16),
        err_mod.data_ptr(), int(err_mod.dtype == torch.float16),
        mask_basis.data_ptr(), int(mask_basis.dtype == torch.float16), basis_dim,
        relative.data_ptr(),
        keep.data_ptr(), int(keep.dtype == torch.float16),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(),
        alpha_masks.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), inv_det.data_ptr(),
        glyphs, prior_scale,
        glyph.data_ptr(), fg_ptr, bg_ptr, shown_ptr, fg_lab_ptr, bg_lab_ptr,
        n, h, w, stream(),
    ))
    if return_lab or (out is not None and len(out) > 4):
        return glyph, fg, bg, shown, fg_lab, bg_lab
    return glyph, fg, bg, shown


def pick_oklab_topk(cur, spatial_emb, err_mod, mask_basis_t, topk_idx, topk_rel, prev_rel, keep, hold,
                    prev_glyph, prev_fg, prev_bg, alpha_masks, a, b, c, inv_det, prior_scale,
                    return_lab=False, out=None):
    """v3 sparse Top-64 head evaluation + argmax glyph (with keep & hold) + fast Oklab fg_lab/bg_lab."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    glyphs, basis_dim = mask_basis_t.shape
    if glyphs != alpha_masks.shape[0]:
        raise ValueError(f"mask_basis_t glyphs {glyphs} != alpha_masks glyphs {alpha_masks.shape[0]}")
    _check_float_or_half(spatial_emb, (*cells, basis_dim), "spatial_emb")
    _check_float_or_half(err_mod, (*cells, 2), "err_mod")
    _check_float_or_half(mask_basis_t, (glyphs, basis_dim), "mask_basis_t")
    _check_float_or_half(keep, cells, "keep")
    _check_float_or_half(hold, cells, "hold")

    if out is None:
        glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
        fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
        bg = torch.empty_like(fg)
        shown = torch.empty_like(cur)
        fg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
        bg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
    else:
        glyph, fg, bg, shown = out[:4]
        fg_lab = out[4] if len(out) > 4 else None
        bg_lab = out[5] if len(out) > 5 else None

    fg_ptr = fg.data_ptr() if fg is not None else 0
    bg_ptr = bg.data_ptr() if bg is not None else 0
    shown_ptr = shown.data_ptr() if shown is not None else 0
    fg_lab_ptr = fg_lab.data_ptr() if fg_lab is not None else 0
    bg_lab_ptr = bg_lab.data_ptr() if bg_lab is not None else 0
    prev_rel_ptr = prev_rel.data_ptr() if prev_rel is not None else 0

    check(library().aniterm_pick_oklab_topk(
        cur.data_ptr(),
        spatial_emb.data_ptr(), int(spatial_emb.dtype == torch.float16),
        err_mod.data_ptr(), int(err_mod.dtype == torch.float16),
        mask_basis_t.data_ptr(), int(mask_basis_t.dtype == torch.float16), basis_dim,
        topk_idx.data_ptr(), topk_rel.data_ptr(), prev_rel_ptr,
        keep.data_ptr(), int(keep.dtype == torch.float16),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(),
        alpha_masks.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), inv_det.data_ptr(),
        glyphs, prior_scale,
        glyph.data_ptr(), fg_ptr, bg_ptr, shown_ptr, fg_lab_ptr, bg_lab_ptr,
        n, h, w, stream(),
    ))
    if return_lab or (out is not None and len(out) > 4):
        return glyph, fg, bg, shown, fg_lab, bg_lab
    return glyph, fg, bg, shown


def pick_oklab_rerank(cur, cell_h, cell_out, err_mod, cand_h, w_rel, w_inv, w_prev, topk_idx, topk_rel, prev_rel,
                      keep, hold, prev_glyph, prev_fg, prev_bg, alpha_masks, a, b, c, inv_det, prior_scale,
                      return_lab=False, out=None):
    """v3.2 Fused warp-per-cell candidate-aware nonlinear reranker over Top-32 shortlist + prev_glyph."""
    check_image(cur)
    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    glyphs, rerank_dim = cand_h.shape
    if glyphs != alpha_masks.shape[0]:
        raise ValueError(f"cand_h glyphs {glyphs} != alpha_masks glyphs {alpha_masks.shape[0]}")
    _check_float_or_half(cell_h, (*cells, rerank_dim), "cell_h")
    _check_float_or_half(cell_out, (*cells, rerank_dim), "cell_out")
    _check_float_or_half(err_mod, (*cells, 2), "err_mod")
    _check_float_or_half(cand_h, (glyphs, rerank_dim), "cand_h")
    _check_float_or_half(w_rel, (rerank_dim,), "w_rel")
    _check_float_or_half(w_inv, (rerank_dim,), "w_inv")
    _check_float_or_half(w_prev, (rerank_dim,), "w_prev")
    _check_float_or_half(keep, cells, "keep")
    _check_float_or_half(hold, cells, "hold")

    if out is None:
        glyph = torch.empty(cells, dtype=torch.int64, device=cur.device)
        fg = torch.empty(*cells, 3, dtype=torch.uint8, device=cur.device)
        bg = torch.empty_like(fg)
        shown = torch.empty_like(cur)
        fg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
        bg_lab = torch.empty(*cells, 3, dtype=torch.float32, device=cur.device) if return_lab else None
    else:
        glyph, fg, bg, shown = out[:4]
        fg_lab = out[4] if len(out) > 4 else None
        bg_lab = out[5] if len(out) > 5 else None

    fg_ptr = fg.data_ptr() if fg is not None else 0
    bg_ptr = bg.data_ptr() if bg is not None else 0
    shown_ptr = shown.data_ptr() if shown is not None else 0
    fg_lab_ptr = fg_lab.data_ptr() if fg_lab is not None else 0
    bg_lab_ptr = bg_lab.data_ptr() if bg_lab is not None else 0
    prev_rel_ptr = prev_rel.data_ptr() if prev_rel is not None else 0

    check(library().aniterm_pick_oklab_rerank(
        cur.data_ptr(),
        cell_h.data_ptr(), int(cell_h.dtype == torch.float16),
        cell_out.data_ptr(), int(cell_out.dtype == torch.float16),
        err_mod.data_ptr(), int(err_mod.dtype == torch.float16),
        cand_h.data_ptr(), int(cand_h.dtype == torch.float16),
        w_rel.data_ptr(), int(w_rel.dtype == torch.float16),
        w_inv.data_ptr(), w_prev.data_ptr(), rerank_dim,
        topk_idx.data_ptr(), topk_rel.data_ptr(), prev_rel_ptr,
        keep.data_ptr(), int(keep.dtype == torch.float16),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(),
        alpha_masks.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), inv_det.data_ptr(),
        glyphs, prior_scale,
        glyph.data_ptr(), fg_ptr, bg_ptr, shown_ptr, fg_lab_ptr, bg_lab_ptr,
        n, h, w, stream(),
    ))
    if return_lab or (out is not None and len(out) > 4):
        return glyph, fg, bg, shown, fg_lab, bg_lab
    return glyph, fg, bg, shown


def oklab_apply_render(glyph, fg_lab, bg_lab, d_lab, hold, prev_glyph, prev_fg, prev_bg, alpha_masks, shift_mode=0,
                       out=None):
    """Apply Oklab (d_fg, d_bg) deltas to (fg_lab, bg_lab), honour hold > 0, convert to uint8, and alpha-blend shown."""
    n, rows, cols = glyph.shape
    h, w = rows * CELL_H, cols * CELL_W
    if d_lab is not None:
        _check_float_or_half(d_lab, (n, rows, cols, 6), "d_lab")
    _check_float_or_half(hold, (n, rows, cols), "hold")
    if out is None:
        fg = torch.empty(n, rows, cols, 3, dtype=torch.uint8, device=glyph.device)
        bg = torch.empty_like(fg)
        shown = torch.empty(n, h, w, 3, dtype=torch.uint8, device=glyph.device)
    else:
        fg, bg, shown = out
    d_ptr = d_lab.data_ptr() if d_lab is not None else 0
    d_half = int(d_lab.dtype == torch.float16) if d_lab is not None else 0
    check(library().aniterm_oklab_apply_render(
        glyph.data_ptr(), fg_lab.data_ptr(), bg_lab.data_ptr(),
        d_ptr, d_half, int(shift_mode),
        hold.data_ptr(), int(hold.dtype == torch.float16),
        prev_glyph.data_ptr(), prev_fg.data_ptr(), prev_bg.data_ptr(),
        alpha_masks.data_ptr(),
        fg.data_ptr(), bg.data_ptr(), shown.data_ptr(),
        n, h, w, stream(),
    ))
    return fg, bg, shown


def render_shown_gpu(glyph, fg, bg, masks, shown=None, alpha=False):
    """Re-draw uint8 shown (N, H, W, 3) on GPU from (glyph, fg, bg)."""
    n, rows, cols = glyph.shape
    h, w = rows * CELL_H, cols * CELL_W
    if shown is None:
        shown = torch.empty(n, h, w, 3, dtype=torch.uint8, device=glyph.device)
    check(library().aniterm_render_shown(
        glyph.data_ptr(), fg.data_ptr(), bg.data_ptr(), masks.data_ptr(), int(alpha),
        shown.data_ptr(), n, h, w, stream(),
    ))
    return shown


def glyph_bits(device):
    """(G, 3) int32 bitmasks: bit p of glyph g's word p // 32 is set where the glyph shows fg."""
    flat = MASKS.reshape(len(MASKS), -1).astype(np.uint64)
    bits = np.zeros((len(MASKS), 3), np.uint64)
    for p in range(flat.shape[1]):
        bits[:, p // 32] |= flat[:, p] << np.uint64(p % 32)
    return torch.from_numpy(bits.astype(np.uint32).view(np.int32)).to(device)


class _V1Heads(nn.Module):
    """V1 conv backbone + heads bundled for optional torch.compile."""

    def __init__(self, net):
        super().__init__()
        self.stem = net.stem
        self.blocks = net.blocks
        self.glyph_head = net.glyph_head
        self.colour_head = net.colour_head
        self.keep_head = net.keep_head
        self.hold_head = net.hold_head

    def forward(self, feats):
        hidden = self.blocks(self.stem(feats))
        head = self.glyph_head(hidden).permute(0, 2, 3, 1).contiguous()
        colour = self.colour_head(hidden).permute(0, 2, 3, 1).contiguous()
        keep = torch.nn.functional.softplus(self.keep_head(hidden))[:, 0].contiguous()
        hold = self.hold_head(hidden)[:, 0].contiguous()
        return head, colour, keep, hold


class _V2Backbone(nn.Module):
    """V2 pixel encoder + ConvNeXt + ConvGRU + small per-cell heads (no 414-ch logit tensor materialized)."""

    def __init__(self, net, fused_enc0=False):
        super().__init__()
        self.fused_enc0 = fused_enc0
        self.pixel_enc = net.pixel_enc[2] if fused_enc0 else net.pixel_enc
        self.cell_proj = net.cell_proj
        self.blocks = net.blocks
        self.gru = net.gru
        self.glyph_spatial_head = net.glyph_spatial_head
        self.err_mod_head = net.err_mod_head
        self.keep_head = net.keep_head
        self.hold_head = net.hold_head

    def forward(self, enc_in, stats, prev_glyph, age, state, relative):
        dtype = self.cell_proj.weight.dtype
        enc = self.pixel_enc(enc_in)
        prev_rel = relative.gather(-1, prev_glyph.clamp(min=0)[..., None])[..., 0]
        prev_rel = torch.where(prev_glyph >= 0, prev_rel, torch.zeros_like(prev_rel))
        prev_rel_feat = (prev_rel.clamp(max=10.0) / 5.0).to(dtype)
        age_feat = (torch.log1p(age.to(torch.float32).clamp(min=0.0)) / 3.0).to(dtype)
        summary = torch.stack(
            [stats[..., 0].to(dtype) * 10.0, stats[..., 1].to(dtype) * 10.0, stats[..., 2].to(dtype) * 10.0,
             prev_rel_feat, age_feat],
            dim=1,
        )
        x = self.blocks(self.cell_proj(torch.cat([enc, summary], dim=1)))
        hidden = self.gru(x, state)
        spatial_emb = self.glyph_spatial_head(hidden).permute(0, 2, 3, 1).contiguous()
        err_mod = self.err_mod_head(hidden).permute(0, 2, 3, 1).contiguous()
        keep = (KEEP_MAX * torch.sigmoid(self.keep_head(hidden)[:, 0])).contiguous()
        hold = self.hold_head(hidden)[:, 0].contiguous()
        return hidden, spatial_emb, err_mod, keep, hold


class _V3Backbone(nn.Module):
    """V3 pixel encoder + bottleneck-recurrent ConvNeXt-v2 U-Net + Flow2x + DWConvGRU + FiLM lambda + compact heads."""

    def __init__(self, net, fused_enc0=False):
        super().__init__()
        self.fused_enc0 = fused_enc0
        self.pixel_enc = net.pixel_enc[2] if fused_enc0 else net.pixel_enc
        self.net = net

    def forward(self, enc_in, stats, prev_rel, age, state, lam_buf, keep_bias_buf):
        dtype = self.net.cell_proj.weight.dtype
        enc = self.pixel_enc(enc_in)
        prev_rel_feat = (prev_rel.clamp(max=10.0) / 5.0).to(dtype)
        age_feat = (torch.log1p(age.to(torch.float32).clamp(min=0.0)) / 3.0).to(dtype)
        summary = torch.stack(
            [stats[..., 0].to(dtype) * 10.0, stats[..., 1].to(dtype) * 10.0, stats[..., 2].to(dtype) * 10.0,
             prev_rel_feat, age_feat],
            dim=1,
        )
        hidden, next_state = self.net.forward_trunk(enc, summary, state, lam=lam_buf)
        if getattr(self.net, "use_rerank", False):
            cell_h, cell_out, err_mod, keep, hold = self.net.forward_heads_sparse(hidden)
            keep = keep + keep_bias_buf
            return (hidden, next_state, cell_h.contiguous(), cell_out.contiguous(),
                    err_mod.contiguous(), keep.contiguous(), hold.contiguous())
        spatial_emb, err_mod, keep, hold = self.net.forward_heads_sparse(hidden)
        keep = keep + keep_bias_buf
        return hidden, next_state, spatial_emb.contiguous(), err_mod.contiguous(), keep.contiguous(), hold.contiguous()


class _V2Refine(nn.Module):
    """V2/V3 colour refinement head wrapper for optional torch.compile."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, hidden, fg_lab, bg_lab):
        return self.net.refine_colours_delta(hidden, fg_lab, bg_lab)


def cuda_kernels_compatible(device=None, n_glyphs=739, version=3):
    """Return (ok, reason) checking whether compiled CUDA Tensor-Core kernels can safely run on `device`."""
    from aniterm import features_tc as tc_mod

    if not torch.cuda.is_available():
        return False, "CUDA unavailable"
    if getattr(torch.version, "hip", None):
        return False, "AMD ROCm (HIP) uses PyTorch GPU path"
    if not (KERNEL_LIBRARY.is_file() and tc_mod.KERNEL_LIBRARY.is_file()):
        return False, "CUDA kernels not built (run `make cuda`)"
    try:
        dev = torch.device("cuda" if device is None else device)
        idx = 0 if dev.index is None else int(dev.index)
        major, minor = torch.cuda.get_device_capability(idx)
        name = torch.cuda.get_device_name(idx)
    except Exception as exc:
        return False, f"CUDA device query failed: {exc}"
    if (major, minor) < (7, 5):
        return False, f"{name} (sm_{major}{minor}) lacks Turing+ WMMA Tensor Cores"
    # TU117/TU116 Turing GPUs report sm_75 but physically lack Tensor Cores (sticky illegal instruction on WMMA).
    low_name = name.lower()
    _NO_TC_SM75 = ("gtx 16", "mx450", "mx550", "t400", "t500", "t550", "t600", "t1000", "t1200", "t2000")
    if (major, minor) == (7, 5) and any(tag in low_name for tag in _NO_TC_SM75):
        return False, f"{name} (sm_75 without Tensor Cores) uses PyTorch CUDA path"
    # v3 uses oklab_solve_tc_topk_kernel (~21 KB static SMEM, fits sm_75 64 KB); v2 dense & 1024 features need >64 KB.
    if version < 3 and (major, minor) == (7, 5) and n_glyphs > 600:
        return False, f"{name} (sm_75 64 KB SMEM limit) cannot run dense v2 kernel at {n_glyphs} glyphs"
    try:
        lib = library()
        tc_mod.library()
        if int(n_glyphs) > int(lib.aniterm_max_glyphs()):
            return False, f"{n_glyphs} glyphs exceeds compiled kernel max ({lib.aniterm_max_glyphs()})"
    except OSError as exc:
        return False, f"failed to load CUDA kernels: {exc}"
    return True, "ok"


class FastRenderer:
    """NetRenderer on fused kernels: uint8 frames in, cells out, history kept on the GPU.
    Always operates on a deep copy of `net` so the caller's network is never mutated in-place."""

    def __init__(self, net, half=False, compile=False, lam=0.0, keep_bias=0.0, copy_net=True):
        dev = next(net.parameters()).device
        if dev.type != "cuda":
            raise ValueError(f"FastRenderer requires a CUDA model, got {dev}")
        n_g = int(getattr(net, "n_glyphs", N_GLYPHS))
        max_g = int(library().aniterm_max_glyphs())
        if n_g > max_g:
            raise ValueError(f"Model has {n_g} glyphs, exceeding kernel limit {max_g}")
        self.net = copy.deepcopy(net).eval() if copy_net else net.eval()
        fold_bn_into_dw(self.net)
        if half:
            self.net = self.net.half()
        self.net = self.net.to(memory_format=torch.channels_last)
        self.version = int(getattr(self.net, "version", 1))
        self.n_glyphs = n_g
        self.dtype = torch.float16 if half else torch.float32
        self.device = dev
        self.compile = bool(compile)
        self.bits = glyph_bits(self.device)[:min(self.n_glyphs, len(MASKS))].contiguous() if self.version == 1 else None
        self.tc_masks = None  # built on first use: the tensor-core kernel's module imports this one
        self.oklab_tables = None
        self.prior_scale = float(self.net.prior_scale.item())
        self.staging, self.prev = None, None
        self._sync_hosts = None
        self.lambda_buf = torch.tensor([float(lam)], dtype=torch.float32, device=self.device)
        self.keep_bias_buf = torch.tensor(float(keep_bias), dtype=self.dtype, device=self.device)

        if self.version == 1:
            self._v1_heads = _V1Heads(self.net)
            if self.compile:
                self._v1_heads = torch.compile(self._v1_heads, mode="max-autotune-no-cudagraphs")
        else:
            from aniterm.features_tc import oklab_masks, oklab_tc_masks

            if hasattr(self.net, "masks"):
                masks_np = self.net.masks.detach().float().cpu().numpy().reshape(self.n_glyphs, CELL_H, CELL_W)
            else:
                masks_np = ALPHA_MASKS[:self.n_glyphs]
            self.oklab_tables = oklab_masks(self.device, masks_np)
            self.oklab_tc_masks = oklab_tc_masks(self.device, masks_np)
            self._mask_basis_t = (
                self.net.mask_basis.detach().T.contiguous()
                if hasattr(self.net, "mask_basis") else None
            )
            self._v2_backbone = None
            self._v3_backbone = None
            self._v2_refine = None
            self._v2_compiled = None
            self._enc0_w = None
            self._enc0_b = None
            self._enc0_out_ch = None
            if (hasattr(self.net, "pixel_enc")
                    and (getattr(self.net, "glyph_spatial_head", None) is not None
                         or getattr(self.net, "use_rerank", False))
                    and hasattr(self.net, "mask_basis")):
                pe = self.net.pixel_enc
                fused_enc0 = (
                    (self.dtype == torch.float16)
                    and isinstance(pe, nn.Sequential) and len(pe) == 3
                    and isinstance(pe[0], nn.Conv2d) and isinstance(pe[1], nn.SiLU)
                    and pe[0].in_channels == 9 and pe[0].kernel_size == (3, 3)
                    and pe[0].stride == (3, 3) and pe[0].padding == (0, 0) and pe[0].groups == 1
                )
                if fused_enc0:
                    self._enc0_w = pack_enc0_weight(pe[0])
                    self._enc0_b = pe[0].bias.detach().contiguous() if pe[0].bias is not None else None
                    self._enc0_out_ch = pe[0].out_channels
                if self.version >= 3:
                    self._v3_backbone = _V3Backbone(self.net, fused_enc0=fused_enc0)
                    self._v2_refine = _V2Refine(self.net)
                    if self.compile:
                        self._v3_backbone = torch.compile(self._v3_backbone, mode="max-autotune-no-cudagraphs", dynamic=False)
                        self._v2_refine = torch.compile(self._v2_refine, mode="max-autotune-no-cudagraphs", dynamic=False)
                else:
                    self._v2_backbone = _V2Backbone(self.net, fused_enc0=fused_enc0)
                    self._v2_refine = _V2Refine(self.net) if hasattr(self.net, "refine_colours_delta") else None
                    if self.compile:
                        self._v2_backbone = torch.compile(self._v2_backbone, mode="max-autotune-no-cudagraphs")
                        if self._v2_refine is not None:
                            self._v2_refine = torch.compile(self._v2_refine, mode="max-autotune-no-cudagraphs")
            elif self.compile and hasattr(self.net, "forward_backbone"):
                self._v2_compiled = torch.compile(self.net.forward_backbone, mode="max-autotune-no-cudagraphs")

    def set_lambda(self, lam):
        """Update FiLM rate-distortion lambda in-place on GPU (zero CUDA Graph recapture)."""
        self.lambda_buf.fill_(float(lam))

    def set_keep_bias(self, keep_bias):
        """Update additive temporal keep bias in-place on GPU (zero CUDA Graph recapture)."""
        self.keep_bias_buf.fill_(float(keep_bias))

    def features(self, cur, prev_src, prev_shown, out_feats=None, out_relative=None):
        """Net input (fp16 when the net runs in fp16) and relative errors, from the tensor-core kernel."""
        from aniterm.features_tc import features_tc, tc_masks

        if self.tc_masks is None:
            self.tc_masks = tc_masks(self.device, MASKS[:self.n_glyphs])
        return features_tc(
            cur, prev_src, prev_shown, *self.tc_masks,
            half_features=(self.dtype == torch.float16),
            rmse_mode=(self.version >= 2),
            out_feats=out_feats,
            out_relative=out_relative,
        )

    def heads(self, feats):
        """The net's glyph, colour, keep and hold heads, laid out per cell as the pick kernel reads them."""
        head, colour, keep, hold = self._v1_heads(feats.to(self.dtype))
        return head, colour, (keep + self.keep_bias_buf).contiguous(), hold

    def _run_v3_step(self, cur, prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age,
                     out_pick=None, out_topk=None, out_stats=None, out_prev_rel=None, out_pix9=None, out_lab=None):
        """Execute one GlyphNet v3 frame using Top-64 sparse WMMA Oklab + _V3Backbone + pick_oklab_topk."""
        from aniterm.features_tc import oklab_solve_topk

        topk_idx, topk_rel, stats, prev_rel = oklab_solve_topk(
            cur, *self.oklab_tables, prev_glyph=prev_glyph, masks_fp16=self.oklab_tc_masks,
            out_topk_idx=out_topk[0] if out_topk else None,
            out_topk_rel=out_topk[1] if out_topk else None,
            out_stats=out_stats,
            out_prev_rel=out_prev_rel,
        )
        if self._enc0_w is not None:
            enc_in = pixel_enc0(
                cur, prev_src, prev_shown, self._enc0_w, self._enc0_b, self._enc0_out_ch,
                half_out=(self.dtype == torch.float16), out=out_pix9,
            )
        else:
            enc_in = pack_pix9(cur, prev_src, prev_shown, half_out=(self.dtype == torch.float16), out=out_pix9)
        if out_lab is not None:
            fg_lab, bg_lab = out_lab
        else:
            fg_lab = torch.empty(*prev_glyph.shape, 3, dtype=torch.float32, device=self.device)
            bg_lab = torch.empty_like(fg_lab)
        glyph_dst = out_pick[0] if out_pick else torch.empty(
            prev_glyph.shape, dtype=torch.int64, device=self.device,
        )
        if getattr(self.net, "use_rerank", False):
            hidden, next_state, cell_h, cell_out, err_mod, keep, hold = self._v3_backbone(
                enc_in, stats, prev_rel, age, state, self.lambda_buf, self.keep_bias_buf,
            )
            glyph, _, _, _, fg_lab, bg_lab = pick_oklab_rerank(
                cur, cell_h, cell_out, err_mod,
                self.net.cand_h, self.net.w_rel, self.net.w_inv, self.net.w_prev,
                topk_idx, topk_rel, prev_rel, keep, hold,
                prev_glyph, prev_fg, prev_bg, *self.oklab_tables, self.prior_scale,
                out=(glyph_dst, None, None, None, fg_lab, bg_lab), return_lab=True,
            )
        else:
            hidden, next_state, spatial_emb, err_mod, keep, hold = self._v3_backbone(
                enc_in, stats, prev_rel, age, state, self.lambda_buf, self.keep_bias_buf,
            )
            glyph, _, _, _, fg_lab, bg_lab = pick_oklab_topk(
                cur, spatial_emb, err_mod, self._mask_basis_t, topk_idx, topk_rel, prev_rel, keep, hold,
                prev_glyph, prev_fg, prev_bg, *self.oklab_tables, self.prior_scale,
                out=(glyph_dst, None, None, None, fg_lab, bg_lab), return_lab=True,
            )
        d_lab = self._v2_refine(hidden, fg_lab, bg_lab)
        fg, bg, shown = oklab_apply_render(
            glyph, fg_lab, bg_lab, d_lab, hold, prev_glyph, prev_fg, prev_bg, self.oklab_tables[0],
            shift_mode=0, out=out_pick[1:4] if out_pick else None,
        )
        next_age = torch.where((prev_glyph >= 0) & (hold > 0), age + 1.0, torch.zeros_like(age))
        return glyph, fg, bg, shown, next_state, next_age

    def _run_v2_step(self, cur, prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age,
                     out_pick=None, out_rel=None, out_stats=None, out_pix9=None, out_lab=None):
        """Execute one GlyphNet v2 frame using fused Oklab TC solve + pack_pix9 + pick_oklab_fused."""
        from aniterm.features_tc import oklab_solve

        relative, stats = oklab_solve(
            cur, *self.oklab_tables, out_relative=out_rel, out_stats=out_stats, masks_fp16=self.oklab_tc_masks,
        )
        if self._v2_backbone is not None:
            if self._enc0_w is not None:
                enc_in = pixel_enc0(
                    cur, prev_src, prev_shown, self._enc0_w, self._enc0_b, self._enc0_out_ch,
                    half_out=(self.dtype == torch.float16), out=out_pix9,
                )
            else:
                enc_in = pack_pix9(cur, prev_src, prev_shown, half_out=(self.dtype == torch.float16), out=out_pix9)
            hidden, spatial_emb, err_mod, keep, hold = self._v2_backbone(
                enc_in, stats, prev_glyph, age, state, relative,
            )
            keep = keep + self.keep_bias_buf
            if self._v2_refine is not None:
                if out_lab is not None:
                    fg_lab, bg_lab = out_lab
                else:
                    fg_lab = torch.empty(*prev_glyph.shape, 3, dtype=torch.float32, device=self.device)
                    bg_lab = torch.empty_like(fg_lab)
                glyph_dst = out_pick[0] if out_pick else torch.empty(
                    prev_glyph.shape, dtype=torch.int64, device=self.device,
                )
                glyph, _, _, _, fg_lab, bg_lab = pick_oklab_fused(
                    cur, spatial_emb, err_mod, self.net.mask_basis, relative, keep, hold,
                    prev_glyph, prev_fg, prev_bg, *self.oklab_tables, self.prior_scale,
                    out=(glyph_dst, None, None, None, fg_lab, bg_lab), return_lab=True,
                )
                d_lab = self._v2_refine(hidden, fg_lab, bg_lab)
                fg, bg, shown = oklab_apply_render(
                    glyph, fg_lab, bg_lab, d_lab, hold, prev_glyph, prev_fg, prev_bg, self.oklab_tables[0],
                    shift_mode=0, out=out_pick[1:4] if out_pick else None,
                )
            else:
                glyph, fg, bg, shown = pick_oklab_fused(
                    cur, spatial_emb, err_mod, self.net.mask_basis, relative, keep, hold,
                    prev_glyph, prev_fg, prev_bg, *self.oklab_tables, self.prior_scale, out=out_pick,
                )
            next_age = torch.where(
                (prev_glyph >= 0) & (hold > 0), age + 1.0, torch.zeros_like(age)
            )
            return glyph, fg, bg, shown, hidden, next_age

        if hasattr(self.net, "forward_backbone"):
            bb = self._v2_compiled if self._v2_compiled is not None else self.net.forward_backbone
            prev_rel = relative.gather(-1, prev_glyph.clamp(min=0)[..., None])[..., 0]
            prev_rel = torch.where(prev_glyph >= 0, prev_rel, torch.zeros_like(prev_rel))
            img_dtype = self.dtype
            scale_u8 = 1.0 / 255.0
            hidden, head, keep, hold, next_state = bb(
                cur.to(img_dtype).mul(scale_u8), prev_src.to(img_dtype).mul(scale_u8),
                prev_shown.to(img_dtype).mul(scale_u8), stats, prev_rel, age, state, relative,
            )
            keep = (keep + self.keep_bias_buf).contiguous()
            # forward_backbone already folds -prior_scale * relative into head, so pass prior_scale=0.0.
            if hasattr(self.net, "refine_colours_delta"):
                fg_lab, bg_lab = out_lab if out_lab is not None else (
                    torch.empty(*prev_glyph.shape, 3, dtype=torch.float32, device=self.device),
                    torch.empty(*prev_glyph.shape, 3, dtype=torch.float32, device=self.device),
                )
                glyph_dst = out_pick[0] if out_pick else torch.empty(
                    prev_glyph.shape, dtype=torch.int64, device=self.device,
                )
                glyph, _, _, _, fg_lab, bg_lab = pick_oklab(
                    cur, head, relative, keep, hold, prev_glyph, prev_fg, prev_bg, *self.oklab_tables,
                    0.0, colour_shift=None,
                    out=(glyph_dst, None, None, None, fg_lab, bg_lab),
                    return_lab=True,
                )
                d_lab = self.net.refine_colours_delta(hidden, fg_lab, bg_lab)
                fg, bg, shown = oklab_apply_render(
                    glyph, fg_lab, bg_lab, d_lab, hold, prev_glyph, prev_fg, prev_bg, self.oklab_tables[0],
                    shift_mode=0, out=out_pick[1:4] if out_pick else None,
                )
            else:
                glyph, fg, bg, shown = pick_oklab(
                    cur, head, relative, keep, hold, prev_glyph, prev_fg, prev_bg, *self.oklab_tables,
                    0.0, out=out_pick,
                )
            next_age = torch.where(
                (prev_glyph >= 0) & (hold > 0), age + 1.0, torch.zeros_like(age)
            )
            return glyph, fg, bg, shown, next_state, next_age

        # Fallback for v2 nets that only implement forward_step(...)
        cur_f = cur.float().div(255.0)
        prev_f = prev_src.float().div(255.0)
        shown_f = prev_shown.float().div(255.0)
        pg_arg = prev_glyph if bool((prev_glyph >= 0).any()) else None
        out = self.net.forward_step(cur_f, prev_f, shown_f, state=state, prev_glyph=pg_arg, age=age)
        base = out["base"]
        keep = out["keep"] + self.keep_bias_buf.float()
        hold = out["hold"]
        next_state = out.get("next_state", state)
        # base already includes -prior_scale * relative, so pass prior_scale=0.0
        glyph, fg, bg, shown = pick_oklab(
            cur, base.contiguous(), relative, keep.contiguous(), hold.contiguous(),
            prev_glyph, prev_fg, prev_bg, *self.oklab_tables, 0.0, out=out_pick,
        )
        next_age = torch.where((prev_glyph >= 0) & (hold > 0), age + 1.0, torch.zeros_like(age))
        return glyph, fg, bg, shown, next_state, next_age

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

    def _sync_host_buffers(self, rows, cols):
        if self._sync_hosts is None or tuple(self._sync_hosts[0].shape) != (rows, cols):
            self._sync_hosts = (
                torch.empty(rows, cols, dtype=torch.int64).pin_memory(),
                torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory(),
                torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory(),
            )
        return self._sync_hosts

    @torch.no_grad()
    def sync_shown(self, shown_cells):
        """Push the terminal's actual tolerance-snapped (glyph, fg, bg) back into GPU state and redraw prev_shown."""
        if shown_cells is None or self.prev is None:
            return
        prev_src, prev_shown, prev_glyph, prev_fg, prev_bg = self.prev[:5]
        rows, cols = prev_glyph.shape[1:]
        if tuple(shown_cells.glyph.shape) != (rows, cols):
            return
        hg, hfg, hbg = self._sync_host_buffers(rows, cols)
        np.copyto(hg.numpy(), shown_cells.glyph)
        np.copyto(hfg.numpy(), shown_cells.fg)
        np.copyto(hbg.numpy(), shown_cells.bg)
        prev_glyph[0].copy_(hg, non_blocking=True)
        prev_fg[0].copy_(hfg, non_blocking=True)
        prev_bg[0].copy_(hbg, non_blocking=True)
        masks = self.oklab_tables[0] if self.version >= 2 else self.bits
        render_shown_gpu(prev_glyph, prev_fg, prev_bg, masks, shown=prev_shown, alpha=(self.version >= 2))

    @torch.no_grad()
    def render_staged(self):
        """Render the frame currently in the staging buffer."""
        cur = self.staging.to(self.device, non_blocking=True)[None]
        if self.prev is not None and tuple(self.prev[0].shape[1:3]) != tuple(cur.shape[1:3]):
            self.prev = None
        if self.prev is None:
            cells = (1, cur.shape[1] // CELL_H, cur.shape[2] // CELL_W)
            no_colours = torch.zeros(*cells, 3, dtype=torch.uint8, device=self.device)
            if self.version == 1:
                self.prev = (cur, cur.clone(), torch.full(cells, -1, dtype=torch.int64, device=self.device),
                             no_colours, no_colours.clone())
            else:
                if self.version >= 3 and hasattr(self.net, "state_shape"):
                    state_shape = self.net.state_shape(1, cells[1], cells[2])
                else:
                    state_shape = (1, getattr(self.net, "width", 64), cells[1], cells[2])
                state = torch.zeros(state_shape, dtype=self.dtype, device=self.device)
                age = torch.zeros(*cells, dtype=torch.float32, device=self.device)
                self.prev = (cur, cur.clone(), torch.full(cells, -1, dtype=torch.int64, device=self.device),
                             no_colours, no_colours.clone(), state, age)
        if self.version == 1:
            prev_src, prev_shown, prev_glyph, prev_fg, prev_bg = self.prev
            feats, relative = self.features(cur, prev_src, prev_shown)
            head, colour, keep, hold = self.heads(feats)
            glyph, fg, bg, shown = pick(cur, head, colour, relative, keep, hold, prev_glyph, prev_fg, prev_bg,
                                        self.bits, self.prior_scale, COLOUR_RANGE)
            self.prev = (cur, shown, glyph, fg, bg)
        elif self.version >= 3:
            prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age = self.prev
            glyph, fg, bg, shown, next_state, next_age = self._run_v3_step(
                cur, prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age
            )
            self.prev = (cur, shown, glyph, fg, bg, next_state, next_age)
        else:
            prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age = self.prev
            glyph, fg, bg, shown, next_state, next_age = self._run_v2_step(
                cur, prev_src, prev_shown, prev_glyph, prev_fg, prev_bg, state, age
            )
            self.prev = (cur, shown, glyph, fg, bg, next_state, next_age)
        return Cells(glyph[0].cpu().numpy(), fg[0].cpu().numpy(), bg[0].cpu().numpy())


class GraphRenderer(FastRenderer):
    """FastRenderer recorded as ping-pong dual CUDA graphs: eliminates all GPU-to-GPU state copies per frame."""

    def __init__(self, net, half=False, compile=False, lam=0.0, keep_bias=0.0, copy_net=True):
        super().__init__(net, half=half, compile=compile, lam=lam, keep_bias=keep_bias, copy_net=copy_net)
        self.graph = None
        self.graphs = None
        self.graph_shape = None
        self.fresh = True
        self.buf = None
        self.buf_idx = 0

    def reset(self):
        self.fresh = True

    def _alloc_buf(self, h, w, rows, cols, shared_shown=None):
        buf = {
            "img": torch.empty(1, h, w, 3, dtype=torch.uint8, device=self.device),
            "shown": shared_shown if shared_shown is not None else torch.empty(1, h, w, 3, dtype=torch.uint8, device=self.device),
            "glyph": torch.full((1, rows, cols), -1, dtype=torch.int64, device=self.device),
            "fg": torch.zeros(1, rows, cols, 3, dtype=torch.uint8, device=self.device),
            "bg": torch.zeros(1, rows, cols, 3, dtype=torch.uint8, device=self.device),
        }
        if self.version >= 2:
            if self.version >= 3 and hasattr(self.net, "state_shape"):
                state_shape = self.net.state_shape(1, rows, cols)
            else:
                state_shape = (1, getattr(self.net, "width", 64), rows, cols)
            buf["state"] = torch.zeros(state_shape, dtype=self.dtype, device=self.device)
            buf["age"] = torch.zeros(1, rows, cols, dtype=torch.float32, device=self.device)
        return buf

    def _step(self, src_idx, dst_idx):
        """Render from buf[src_idx] directly into buf[dst_idx] with zero state copies, and download.
        H2D upload of dst["img"] happens outside the captured graph so callers can pass any pinned frame directly."""
        src, dst = self.buf[src_idx], self.buf[dst_idx]
        if self.version == 1:
            feats, relative = self.features(
                dst["img"], src["img"], src["shown"],
                out_feats=self._scratch_feats, out_relative=self._scratch_rel,
            )
            head, colour, keep, hold = self.heads(feats)
            pick(
                dst["img"], head, colour, relative, keep, hold,
                src["glyph"], src["fg"], src["bg"],
                self.bits, self.prior_scale, COLOUR_RANGE,
                out=(dst["glyph"], dst["fg"], dst["bg"], dst["shown"]),
            )
        elif self.version >= 3:
            _, _, _, _, next_state, next_age = self._run_v3_step(
                dst["img"], src["img"], src["shown"],
                src["glyph"], src["fg"], src["bg"], src["state"], src["age"],
                out_pick=(dst["glyph"], dst["fg"], dst["bg"], dst["shown"]),
                out_topk=(self._scratch_topk_idx, self._scratch_topk_rel),
                out_stats=self._scratch_stats,
                out_prev_rel=self._scratch_prev_rel,
                out_pix9=self._scratch_pix9,
                out_lab=(self._scratch_fg_lab, self._scratch_bg_lab),
            )
            dst["state"].copy_(next_state)
            dst["age"].copy_(next_age)
        else:
            _, _, _, _, next_state, next_age = self._run_v2_step(
                dst["img"], src["img"], src["shown"],
                src["glyph"], src["fg"], src["bg"], src["state"], src["age"],
                out_pick=(dst["glyph"], dst["fg"], dst["bg"], dst["shown"]),
                out_rel=self._scratch_rel,
                out_stats=self._scratch_stats,
                out_pix9=self._scratch_pix9,
                out_lab=(self._scratch_fg_lab, self._scratch_bg_lab),
            )
            dst["state"].copy_(next_state)
            dst["age"].copy_(next_age)
        self.glyph_host.copy_(dst["glyph"][0], non_blocking=True)
        self.fg_host.copy_(dst["fg"][0], non_blocking=True)
        self.bg_host.copy_(dst["bg"][0], non_blocking=True)

    def capture(self, shape=None):
        """Allocate ping-pong buffers (sharing one shown buffer), warm up, reclaim warmup VRAM, and capture dual graphs."""
        from aniterm.features_tc import TOPK_CANDS

        target_shape = tuple(shape) if shape is not None else tuple(self.staging.shape)
        # Free old graphs/buffers BEFORE reallocating so resize never doubles peak VRAM or leaves dangling graphs.
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            self.graphs = None
            self.graph = None
            self.graph_shape = None
            self.buf = None
            for attr in (
                "_scratch_feats", "_scratch_rel", "_scratch_topk_idx", "_scratch_topk_rel",
                "_scratch_prev_rel", "_scratch_stats", "_scratch_pix9", "_scratch_fg_lab", "_scratch_bg_lab",
            ):
                if hasattr(self, attr):
                    delattr(self, attr)
            torch.cuda.empty_cache()

            h, w, _ = target_shape
            rows, cols = h // CELL_H, w // CELL_W
            # src["shown"] dies after pixel_enc0 while dst["shown"] writes last in oklab_apply_render -> safe to share.
            shared_shown = torch.empty(1, h, w, 3, dtype=torch.uint8, device=self.device)
            self.buf = [self._alloc_buf(h, w, rows, cols, shared_shown=shared_shown) for _ in range(2)]
            if self.version == 1:
                v1_feats = 3 * MASKS[0].size * 3 + self.n_glyphs
                self._scratch_feats = torch.empty(1, rows, cols, v1_feats, dtype=self.dtype, device=self.device)
                self._scratch_rel = torch.empty(1, rows, cols, self.n_glyphs, dtype=torch.float32, device=self.device)
            elif self.version >= 3:
                self._scratch_topk_idx = torch.empty(1, rows, cols, TOPK_CANDS, dtype=torch.uint16, device=self.device)
                self._scratch_topk_rel = torch.empty(1, rows, cols, TOPK_CANDS, dtype=torch.float16, device=self.device)
                self._scratch_prev_rel = torch.empty(1, rows, cols, dtype=torch.float32, device=self.device)
                self._scratch_stats = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)
                if self._enc0_out_ch is not None:
                    self._scratch_pix9 = torch.empty(
                        1, h // 3, w // 3, self._enc0_out_ch, dtype=self.dtype, device=self.device,
                    )
                else:
                    self._scratch_pix9 = torch.empty(1, h, w, 9, dtype=torch.float32 if self.dtype == torch.float32 else torch.float16, device=self.device)
                self._scratch_fg_lab = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)
                self._scratch_bg_lab = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)
            else:
                glyphs = self.oklab_tables[0].shape[0]
                self._scratch_rel = torch.empty(1, rows, cols, glyphs, dtype=torch.float32, device=self.device)
                self._scratch_stats = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)
                if self._enc0_out_ch is not None:
                    self._scratch_pix9 = torch.empty(
                        1, h // 3, w // 3, self._enc0_out_ch, dtype=self.dtype, device=self.device,
                    )
                else:
                    self._scratch_pix9 = torch.empty(1, h, w, 9, dtype=self.dtype, device=self.device)
                self._scratch_fg_lab = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)
                self._scratch_bg_lab = torch.empty(1, rows, cols, 3, dtype=torch.float32, device=self.device)

            self.glyph_host = torch.empty(rows, cols, dtype=torch.int64).pin_memory()
            self.fg_host = torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory()
            self.bg_host = torch.empty(rows, cols, 3, dtype=torch.uint8).pin_memory()
            self._sync_host_buffers(rows, cols)

            # Warm up on a side stream: cuDNN and torch.compile finalize allocations before capture.
            warmup_iters = 4 if self.compile else 2
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for i in range(warmup_iters):
                    self._step(i & 1, (i & 1) ^ 1)
            torch.cuda.current_stream(self.device).wait_stream(side)
            # Reclaim side-stream warmup activation blocks BEFORE capturing into g0.pool() (-15 to -20 MB VRAM).
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

            g0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g0):
                self._step(0, 1)
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, pool=g0.pool()):
                self._step(1, 0)

            self.graphs = (g0, g1)
            self.graph = g0
            self.graph_shape = target_shape
            self.fresh = True
            self.buf_idx = 0

    @torch.no_grad()
    def sync_shown(self, shown_cells):
        """Update the active ping-pong buffer's (glyph, fg, bg, shown) in-place without invalidating graph pointers."""
        if shown_cells is None or self.graphs is None or self.fresh:
            return
        b = self.buf[self.buf_idx]
        rows, cols = b["glyph"].shape[1:]
        if tuple(shown_cells.glyph.shape) != (rows, cols):
            return
        hg, hfg, hbg = self._sync_host_buffers(rows, cols)
        np.copyto(hg.numpy(), shown_cells.glyph)
        np.copyto(hfg.numpy(), shown_cells.fg)
        np.copyto(hbg.numpy(), shown_cells.bg)
        b["glyph"][0].copy_(hg, non_blocking=True)
        b["fg"][0].copy_(hfg, non_blocking=True)
        b["bg"][0].copy_(hbg, non_blocking=True)
        masks = self.oklab_tables[0] if self.version >= 2 else self.bits
        render_shown_gpu(b["glyph"], b["fg"], b["bg"], masks, shown=b["shown"], alpha=(self.version >= 2))

    @torch.no_grad()
    def render_staged(self, frame_tensor=None):
        src_frame = self.staging if frame_tensor is None else frame_tensor
        with torch.cuda.device(self.device):
            if self.graphs is None or self.graph_shape != tuple(src_frame.shape):
                self.capture(shape=tuple(src_frame.shape))
            if self.fresh:
                # First frame has no history, so it stands in as its own previous frame and output in buf[buf_idx].
                b = self.buf[self.buf_idx]
                b["img"].copy_(src_frame[None], non_blocking=True)
                b["shown"].copy_(src_frame[None], non_blocking=True)
                b["glyph"].fill_(-1)
                b["fg"].zero_()
                b["bg"].zero_()
                if "state" in b:
                    b["state"].zero_()
                    b["age"].zero_()
                self.fresh = False
            dst_idx = self.buf_idx ^ 1
            self.buf[dst_idx]["img"].copy_(src_frame[None], non_blocking=True)
            self.graphs[self.buf_idx].replay()
            self.buf_idx = dst_idx
            torch.cuda.current_stream(self.device).synchronize()
            return Cells(self.glyph_host.numpy().copy(), self.fg_host.numpy().copy(), self.bg_host.numpy().copy())
