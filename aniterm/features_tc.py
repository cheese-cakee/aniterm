"""GlyphNet features on tensor cores (csrc/features_tc.cu) and fused Oklab 2x2 alpha-blended solver."""

import ctypes
import functools
from pathlib import Path

import numpy as np
import torch

from aniterm.fast import FEATURES, N_GLYPHS, check, check_image, stream
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, MASKS

KERNEL_LIBRARY = Path(__file__).with_name("_features_tc.so")
K_PAD, TILE, TOPK_CANDS = 80, 16, 32  # WMMA tile sizes and v3 sparse Top-32 shortlist width
_OKLAB_TC_CACHE = {}


@functools.cache
def library():
    """The C-ABI kernels from csrc/features_tc.cu; build it with `make`."""
    lib = ctypes.CDLL(str(KERNEL_LIBRARY))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.aniterm_features_tc.argtypes = [pointer] * 5 + [integer] + [pointer] * 2 + [integer] * 5 + [pointer]
    lib.aniterm_oklab_solve.argtypes = [pointer] * 6 + [integer] + [pointer] * 3 + [integer] * 3 + [pointer]
    lib.aniterm_oklab_solve_tc.argtypes = [pointer] * 6 + [integer] + [pointer] * 3 + [integer] * 3 + [pointer]
    lib.aniterm_oklab_solve_tc_topk.argtypes = ([pointer] * 7 + [integer] + [pointer] * 4
                                                + [integer] * 3 + [pointer])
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


def oklab_masks(device, masks=ALPHA_MASKS):
    """Precomputed float32 (alpha_masks (G, 72), a, b, c, inv_det) on device for aniterm_oklab_solve.
    Computed on CPU in NumPy before a single H2D transfer to avoid ~75 ms cold CUDA elementwise cubin loads."""
    arr = np.ascontiguousarray(masks.reshape(len(masks), -1), dtype=np.float32)
    om = 1.0 - arr
    a_np = (arr * arr).sum(axis=1, dtype=np.float32)
    b_np = (arr * om).sum(axis=1, dtype=np.float32)
    c_np = (om * om).sum(axis=1, dtype=np.float32)
    det_np = a_np * c_np - b_np * b_np
    safe_det = np.where(det_np > 1e-6, det_np, 1.0).astype(np.float32)
    inv_det_np = np.where(det_np > 1e-6, 1.0 / safe_det, 0.0).astype(np.float32)
    g = len(arr)
    flat_np = np.concatenate([arr.ravel(), a_np, b_np, c_np, inv_det_np])
    flat_dev = torch.from_numpy(flat_np).to(device)
    m_size = arr.size
    m = flat_dev[:m_size].view(g, arr.shape[1])
    a = flat_dev[m_size:m_size + g]
    b = flat_dev[m_size + g:m_size + 2 * g]
    c = flat_dev[m_size + 2 * g:m_size + 3 * g]
    inv_det = flat_dev[m_size + 3 * g:m_size + 4 * g]
    return m, a, b, c, inv_det


def _pack_oklab_tc_masks(alpha_masks):
    glyphs = alpha_masks.shape[0]
    padded = padded_glyphs(glyphs)
    out = torch.zeros(2, padded, K_PAD, dtype=torch.float16, device=alpha_masks.device)
    m_hi = alpha_masks.half()
    out[0, :glyphs, :alpha_masks.shape[1]] = m_hi
    out[1, :glyphs, :alpha_masks.shape[1]] = (alpha_masks - m_hi.float()).half()
    return out.contiguous()


def oklab_tc_masks(device, masks=ALPHA_MASKS):
    """Precomputed fp16 hi+lo masks (2, padded_glyphs, 80) on device for WMMA Tensor-Core Oklab solver."""
    arr = np.ascontiguousarray(masks.reshape(len(masks), -1), dtype=np.float32)
    glyphs = arr.shape[0]
    padded = padded_glyphs(glyphs)
    out_np = np.zeros((2, padded, K_PAD), dtype=np.float16)
    m_hi = arr.astype(np.float16)
    out_np[0, :glyphs, :arr.shape[1]] = m_hi
    out_np[1, :glyphs, :arr.shape[1]] = (arr - m_hi.astype(np.float32)).astype(np.float16)
    return torch.from_numpy(out_np).to(device)


def features_tc(cur, prev, shown, masks, n_in, half_features=False, rmse_mode=False, out_feats=None,
                out_relative=None):
    """Net input (N, 648 + glyphs, rows, cols) in channels-last storage (fp16 if half_features, else fp32) and
    relative glyph errors (N, rows, cols, glyphs) fp32; supports any 2 <= glyphs <= 512."""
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
    feats_shape = (*cells, FEATURES - N_GLYPHS + glyphs)
    rel_shape = (*cells, glyphs)
    feats = out_feats if out_feats is not None else torch.empty(feats_shape, dtype=dtype, device=cur.device)
    relative = out_relative if out_relative is not None else torch.empty(rel_shape, dtype=torch.float32,
                                                                         device=cur.device)
    check(library().aniterm_features_tc(cur.data_ptr(), prev.data_ptr(), shown.data_ptr(), masks.data_ptr(),
                                        n_in.data_ptr(), glyphs, feats.data_ptr(), relative.data_ptr(), n, h, w,
                                        int(half_features), int(rmse_mode), stream()))
    return feats.permute(0, 3, 1, 2), relative


def oklab_solve(cur, alpha_masks, a, b, c, inv_det, return_errors=False, out_relative=None, out_stats=None,
                masks_fp16=None):
    """Fused WMMA Tensor-Core CUDA Oklab 2x2 least-squares solver: returns (relative (N, R, C, G), stats (N, R, C, 3))
    where stats holds [min_rmse, std_rmse, gap_to_2nd], or (relative, stats, errors) when return_errors=True."""
    check_image(cur)
    glyphs = alpha_masks.shape[0]
    if not (alpha_masks.is_cuda and alpha_masks.dtype == torch.float32 and alpha_masks.is_contiguous()
            and alpha_masks.shape == (glyphs, CELL_H * CELL_W)):
        raise ValueError(f"expected contiguous float32 CUDA alpha_masks ({glyphs}, {CELL_H * CELL_W})")
    for vec, name in ((a, "a"), (b, "b"), (c, "c"), (inv_det, "inv_det")):
        if not (vec.is_cuda and vec.dtype == torch.float32 and vec.is_contiguous() and vec.shape == (glyphs,)):
            raise ValueError(f"expected contiguous float32 CUDA {name} ({glyphs},)")
    if masks_fp16 is None:
        key = (alpha_masks.data_ptr(), glyphs, str(alpha_masks.device))
        cached = _OKLAB_TC_CACHE.get(key)
        if cached is not None and cached[0] is alpha_masks:
            masks_fp16 = cached[1]
        else:
            masks_fp16 = _pack_oklab_tc_masks(alpha_masks)
            if len(_OKLAB_TC_CACHE) >= 8:
                _OKLAB_TC_CACHE.clear()
            _OKLAB_TC_CACHE[key] = (alpha_masks, masks_fp16)
    elif not (masks_fp16.is_cuda and masks_fp16.dtype == torch.float16 and masks_fp16.is_contiguous()
              and masks_fp16.shape == (2, padded_glyphs(glyphs), K_PAD)):
        raise ValueError(f"expected contiguous float16 CUDA masks_fp16 {(2, padded_glyphs(glyphs), K_PAD)}")

    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    relative = (out_relative if out_relative is not None
                else torch.empty(*cells, glyphs, dtype=torch.float32, device=cur.device))
    stats = (out_stats if out_stats is not None
             else torch.empty(*cells, 3, dtype=torch.float32, device=cur.device))
    errors = torch.empty(*cells, glyphs, dtype=torch.float32, device=cur.device) if return_errors else None
    err_ptr = errors.data_ptr() if errors is not None else 0
    check(library().aniterm_oklab_solve_tc(cur.data_ptr(), masks_fp16.data_ptr(), a.data_ptr(), b.data_ptr(),
                                           c.data_ptr(), inv_det.data_ptr(), glyphs, relative.data_ptr(),
                                           stats.data_ptr(), err_ptr, n, h, w, stream()))
    return (relative, stats, errors) if return_errors else (relative, stats)


def oklab_solve_topk(cur, alpha_masks, a, b, c, inv_det, prev_glyph=None, masks_fp16=None,
                     out_topk_idx=None, out_topk_rel=None, out_stats=None, out_prev_rel=None):
    """v3 fast 1-term FP16 WMMA Oklab solver returning sparse Top-64 candidates (uint16 idx, fp16 rel),
    stats [min_rmse, std_rmse, gap_to_2nd], and exact prev_rel for prev_glyph."""
    check_image(cur)
    glyphs = alpha_masks.shape[0]
    if masks_fp16 is None:
        key = (alpha_masks.data_ptr(), glyphs, str(alpha_masks.device))
        cached = _OKLAB_TC_CACHE.get(key)
        if cached is not None and cached[0] is alpha_masks:
            masks_fp16 = cached[1]
        else:
            masks_fp16 = _pack_oklab_tc_masks(alpha_masks)
            if len(_OKLAB_TC_CACHE) >= 8:
                _OKLAB_TC_CACHE.clear()
            _OKLAB_TC_CACHE[key] = (alpha_masks, masks_fp16)

    n, h, w, _ = cur.shape
    cells = (n, h // CELL_H, w // CELL_W)
    topk_idx = (out_topk_idx if out_topk_idx is not None
                else torch.empty(*cells, TOPK_CANDS, dtype=torch.uint16, device=cur.device))
    topk_rel = (out_topk_rel if out_topk_rel is not None
                else torch.empty(*cells, TOPK_CANDS, dtype=torch.float16, device=cur.device))
    stats = (out_stats if out_stats is not None
             else torch.empty(*cells, 3, dtype=torch.float32, device=cur.device))
    prev_rel = (out_prev_rel if out_prev_rel is not None
                else torch.empty(*cells, dtype=torch.float32, device=cur.device))
    pg_ptr = prev_glyph.data_ptr() if prev_glyph is not None else 0
    check(library().aniterm_oklab_solve_tc_topk(
        cur.data_ptr(), masks_fp16.data_ptr(), a.data_ptr(), b.data_ptr(), c.data_ptr(), inv_det.data_ptr(),
        pg_ptr, glyphs, topk_idx.data_ptr(), topk_rel.data_ptr(), stats.data_ptr(), prev_rel.data_ptr(),
        n, h, w, stream(),
    ))
    return topk_idx, topk_rel, stats, prev_rel
