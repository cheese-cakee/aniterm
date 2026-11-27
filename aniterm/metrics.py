"""Quality metrics comparing a rendered frame sequence against its source."""

import functools

import cv2
import numpy as np
import torch

from aniterm.cells import split_cells
from aniterm.glyphs import CELL_H, CELL_W

CANNY_LOW, CANNY_HIGH = 50, 150
STATIC_SOURCE_CHANGE = 1.0  # mean abs change (0-255) below which a source cell counts as unchanged
STATIC_FLICKER_CHANGE = 4.0  # mean abs change (0-255) above which a static cell counts as visible flicker
VISIBLE_CHANGE = 8.0  # mean abs change (0-255) above which a cell change counts as visible
EXCESS_CHANGE = 6.0  # |out_change - src_change| above which a cell has visible temporal error
OCCLUSION_THRESHOLD = 12.0  # |warp(prev_src) - src| (0-255) above which a pixel is treated as occluded
_EDGE_ERODE_KERNEL = np.ones((5, 5), np.uint8)
_TEMPORAL_SCALAR_KEYS = (
    "static_out_change",
    "static_flicker",
    "static_cells",
    "subtle_src_change",
    "subtle_out_change",
    "subtle_pops",
    "subtle_cells",
    "fast_error",
    "fast_cells",
    "excess_change",
    "valid_cells",
)


def edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, CANNY_LOW, CANNY_HIGH) > 0


def edge_counts(source, rendered, ignore, tolerance=1):
    """Edge-matching counts (matched_rendered, rendered, matched_source, source) outside ignore."""
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    if ignore.any():
        # Erode ~ignore by 2 px so gradients/NMS from bright overlays inside ignore do not bleed outward.
        valid = cv2.erode(
            (~ignore).astype(np.uint8),
            _EDGE_ERODE_KERNEL,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=1,
        ) > 0
    else:
        valid = ~ignore
    src, out = edges(source) & valid, edges(rendered) & valid
    src_near = cv2.dilate(src.astype(np.uint8), kernel) > 0
    out_near = cv2.dilate(out.astype(np.uint8), kernel) > 0
    return np.array([(out & src_near).sum(), out.sum(), (src & out_near).sum(), src.sum()])


def edge_f1(counts):
    """F1 of rendered edges against source edges from summed edge_counts."""
    matched_out, n_out, matched_src, n_src = counts
    precision = matched_out / max(n_out, 1)
    recall = matched_src / max(n_src, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def cell_change(prev, cur):
    """Mean absolute change per cell between two frames, shape (rows, cols)."""
    diff = np.abs(cur.astype(np.float32) - prev.astype(np.float32))
    return split_cells(diff).mean(axis=(2, 3, 4))


def _ignored_cells(ignore, shape):
    """Boolean (rows, cols) cell mask that is True wherever any pixel in the cell is ignored."""
    if ignore is None:
        return np.zeros(shape, dtype=bool)
    rows, cols = shape
    return ignore.reshape(rows, CELL_H, cols, CELL_W).any(axis=(1, 3))


def temporal_sums(prev_src, src, prev_out, out, ignore):
    """(source change, rendered change, visible rendered pops, cell count) summed over subtly changing source cells."""
    ignored_cells = split_cells(np.repeat(ignore[..., None], 3, axis=2)).any(axis=(2, 3, 4))
    src_change = cell_change(prev_src, src)
    # Real motion is visible anyway; only small source changes reveal a renderer that amplifies them into shimmer.
    subtle = (src_change >= STATIC_SOURCE_CHANGE) & (src_change < VISIBLE_CHANGE) & ~ignored_cells
    out_change = cell_change(prev_out, out)[subtle]
    return np.array([src_change[subtle].sum(), out_change.sum(), (out_change > VISIBLE_CHANGE).sum(), subtle.sum()])


def temporal_regime_sums(prev_src, src, prev_out, out, ignore=None):
    """Full-regime temporal stats across static (<1), subtle (1..8), and fast (>=8) motion, plus excess change."""
    src_change = cell_change(prev_src, src)
    out_change = cell_change(prev_out, out)
    valid = ~_ignored_cells(ignore, src_change.shape)
    static = (src_change < STATIC_SOURCE_CHANGE) & valid
    subtle = (src_change >= STATIC_SOURCE_CHANGE) & (src_change < VISIBLE_CHANGE) & valid
    fast = (src_change >= VISIBLE_CHANGE) & valid
    abs_err = np.abs(out_change - src_change)
    rel_amp = (out_change[valid] / np.maximum(src_change[valid], 1.0)).astype(np.float32)
    return {
        "static_out_change": float(out_change[static].sum()),
        "static_flicker": int((out_change[static] > STATIC_FLICKER_CHANGE).sum()),
        "static_cells": int(static.sum()),
        "subtle_src_change": float(src_change[subtle].sum()),
        "subtle_out_change": float(out_change[subtle].sum()),
        "subtle_pops": int((out_change[subtle] > VISIBLE_CHANGE).sum()),
        "subtle_cells": int(subtle.sum()),
        "fast_error": float(abs_err[fast].sum()),
        "fast_cells": int(fast.sum()),
        "excess_change": int((abs_err[valid] > EXCESS_CHANGE).sum()),
        "valid_cells": int(valid.sum()),
        "amp_samples": rel_amp,
    }


def summarize_temporal(records, amp_samples=None):
    """Aggregate one or more temporal_regime_sums dicts into normalized temporal summary metrics."""
    if isinstance(records, dict):
        records = [records]
    totals = {key: 0.0 for key in _TEMPORAL_SCALAR_KEYS}
    collected = []
    for rec in records:
        for key in _TEMPORAL_SCALAR_KEYS:
            totals[key] += rec[key]
        if amp_samples is None and "amp_samples" in rec:
            collected.append(np.asarray(rec["amp_samples"], dtype=np.float32))
    if amp_samples is not None:
        samples = np.asarray(amp_samples, dtype=np.float32).ravel()
    elif collected:
        samples = np.concatenate(collected)
    else:
        samples = np.empty(0, dtype=np.float32)
    return {
        "static_drift": totals["static_out_change"] / max(totals["static_cells"], 1),
        "static_flicker_pct": 100.0 * totals["static_flicker"] / max(totals["static_cells"], 1),
        "amplification": totals["subtle_out_change"] / max(totals["subtle_src_change"], 1e-9),
        "pop_pct": 100.0 * totals["subtle_pops"] / max(totals["subtle_cells"], 1),
        "fast_lag_error": totals["fast_error"] / max(totals["fast_cells"], 1),
        "excess_change_pct": 100.0 * totals["excess_change"] / max(totals["valid_cells"], 1),
        "rel_amp_mean": float(np.mean(samples)) if samples.size else 0.0,
        "rel_amp_p99": float(np.percentile(samples, 99)) if samples.size else 0.0,
    }


def _to_srgb01(image):
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def _srgb_to_oklab(srgb):
    """Exact IEC 61966-2-1 sRGB -> linear RGB -> Bjorn Ottosson Oklab (..., 3)."""
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    l_cone = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_cone = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_cone = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    lab_l = 0.2104542553 * l_cone + 0.7936177850 * m_cone - 0.0040720468 * s_cone
    lab_a = 1.9779984951 * l_cone - 2.4285922050 * m_cone + 0.4505937099 * s_cone
    lab_b = 0.0259040371 * l_cone + 0.7827717662 * m_cone - 0.8086757660 * s_cone
    return np.stack([lab_l, lab_a, lab_b], axis=-1)


def oklab_delta_e(source, rendered, ignore=None):
    """Mean Euclidean Oklab color distance (Delta E) between source and rendered outside ignore."""
    diff = _srgb_to_oklab(_to_srgb01(source)) - _srgb_to_oklab(_to_srgb01(rendered))
    de = np.sqrt(np.sum(diff * diff, axis=-1))
    if ignore is not None:
        valid = ~ignore
        return float(de[valid].mean()) if valid.any() else 0.0
    return float(de.mean())


def psnr(source, rendered, ignore=None):
    """Peak signal-to-noise ratio (dB, 0-255 scale) between source and rendered outside ignore."""
    src = source.astype(np.float64)
    out = rendered.astype(np.float64)
    if ignore is not None:
        valid = ~ignore
        if not valid.any():
            return float("inf")
        mse = float(np.mean((src[valid] - out[valid]) ** 2))
    else:
        mse = float(np.mean((src - out) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def _luma(image):
    img = image.astype(np.float64)
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def ssim(source, rendered, ignore=None):
    """Wang et al. Gaussian-window (11x11, sigma=1.5) SSIM on luma, masked outside ignore."""
    y1 = _luma(source)
    y2 = _luma(rendered)
    if ignore is not None:
        if not (~ignore).any():
            return 1.0
        # Prevent differences inside ignored boxes from bleeding into adjacent valid windows.
        y2 = np.where(ignore, y1, y2)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = np.maximum(cv2.GaussianBlur(y1 * y1, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu1_sq, 0.0)
    sigma2_sq = np.maximum(cv2.GaussianBlur(y2 * y2, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu2_sq, 0.0)
    sigma12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    if ignore is not None:
        return float(ssim_map[~ignore].mean())
    return float(ssim_map.mean())


@functools.cache
def _dis_flow():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)


def warped_temporal_error(prev_src, src, prev_out, out, ignore=None):
    """Motion-compensated temporal consistency error (tOF, 0-255 scale) via DIS optical flow."""
    src_gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    prev_src_gray = cv2.cvtColor(prev_src, cv2.COLOR_RGB2GRAY)
    flow = _dis_flow().calc(src_gray, prev_src_gray, None)
    h, w = src.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    in_bounds = (map_x >= 0.0) & (map_x <= w - 1) & (map_y >= 0.0) & (map_y <= h - 1)
    warp_prev_src = cv2.remap(prev_src.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    warp_prev_out = cv2.remap(prev_out.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    occluded = np.abs(warp_prev_src - src.astype(np.float32)).mean(axis=-1) > OCCLUSION_THRESHOLD
    valid = in_bounds & ~occluded
    if ignore is not None:
        valid &= ~ignore
        if ignore.any():
            warped_ignore = cv2.remap(ignore.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=1) > 0
            valid &= ~warped_ignore
    if not valid.any():
        return 0.0
    err = np.abs(out.astype(np.float32) - warp_prev_out).mean(axis=-1)
    return float(err[valid].mean())


def ignore_mask(boxes, height, width):
    """Boolean (height, width) mask that is True inside any (x0, y0, x1, y1) box."""
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


class Lpips:
    """LPIPS (AlexNet) perceptual distance on the GPU."""

    def __init__(self, device="cuda"):
        import lpips

        self.model = lpips.LPIPS(net="alex", verbose=False).to(device)
        self.device = device

    def __call__(self, source, rendered):
        with torch.no_grad():
            return self.model(self.tensor(source), self.tensor(rendered)).item()

    def tensor(self, image):
        t = torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float()
        return t / 127.5 - 1
