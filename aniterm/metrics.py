"""Quality metrics comparing a rendered frame sequence against its source."""

import cv2
import numpy as np
import torch

from aniterm.cells import split_cells

CANNY_LOW, CANNY_HIGH = 50, 150
STATIC_SOURCE_CHANGE = 1.0  # mean abs change (0-255) below which a source cell counts as unchanged
VISIBLE_CHANGE = 8.0  # mean abs change (0-255) above which a cell change counts as visible


def edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, CANNY_LOW, CANNY_HIGH) > 0


def edge_counts(source, rendered, ignore, tolerance=1):
    """Edge-matching counts (matched_rendered, rendered, matched_source, source) outside ignore."""
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    src, out = edges(source) & ~ignore, edges(rendered) & ~ignore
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


def temporal_sums(prev_src, src, prev_out, out, ignore):
    """(source change, rendered change, visible rendered pops, cell count) summed over subtly changing source cells."""
    ignored_cells = split_cells(np.repeat(ignore[..., None], 3, axis=2)).any(axis=(2, 3, 4))
    src_change = cell_change(prev_src, src)
    # Real motion is visible anyway; only small source changes reveal a renderer that amplifies them into shimmer.
    subtle = (src_change >= STATIC_SOURCE_CHANGE) & (src_change < VISIBLE_CHANGE) & ~ignored_cells
    out_change = cell_change(prev_out, out)[subtle]
    return np.array([src_change[subtle].sum(), out_change.sum(), (out_change > VISIBLE_CHANGE).sum(), subtle.sum()])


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
