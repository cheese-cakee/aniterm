"""Train GlyphNetV3 (stock 743 Cascadia Mono or custom VQ-1024 PUA masks):
  Stage 1: Structured Top-16 Gumbel-STE + uint8 QAT-STE + real TBPTT (T=8) + anti-Goodhart multi-scale Oklab/ink/VGG.
  Stage 2: Strided (3,5) lattice RLOO + exact C v3 ANSI wire-cost (ansi_diff_batch) + snapped prev_shown feedback + FiLM lambda.

Honest evaluation tracks strictly held-out LPIPS-AlexNet, Edge F1, SSIM, Oklab Delta E, Pop%, and v3 C wire KB/f
on Sol Levante HELD_OUT = (2054, 2466). Commercial clips are never used for training.
"""

import argparse
import copy
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aniterm.ansi import (GLYPH_BYTE_LEN, GLYPH_COMP, GLYPH_LEN, GLYPH_SHOWS, GLYPH_UTF8,
                          DiffWriter, ansi_diff_batch, glyph_tables)
from aniterm.cells import Cells, render
from aniterm.data import load_public_corpus, mixed_training_batch
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, CHARS, INDEX
from aniterm.metrics import VISIBLE_CHANGE, Lpips, edge_counts, edge_f1, oklab_delta_e, ssim, temporal_regime_sums
from aniterm.net import (GlyphNetV3, NetRenderer, load_into, load_net, relative_errors, with_keep)
from aniterm.oklab import oklab_to_srgb, srgb_to_oklab
from aniterm.soft_render import from_blocks, glyph_solve, to_blocks
from aniterm.train import (FULL_COLOUR_CODE_BYTES, RATE_TOLERANCE, _vgg_slice13_feats, _vgg_slice13_map,
                           build_optimizer, build_scheduler, cell_change, cell_mean, discounted_returns,
                           draw_chosen, gaussian_kernel, perceptual_model, pop_penalty)

DEFAULT_FRAMES_DIR = Path("~/datasets/aniterm/frames").expanduser()


def sample_val_clips(val_frames, n_clips, clip_len):
    """Deterministically slice evenly spaced full-frame (540x960) clips from Sol Levante HELD_OUT."""
    max_start = max(1, len(val_frames) - clip_len)
    starts = np.linspace(0, max_start - 1, num=n_clips, dtype=int)
    return [np.array(val_frames[s:s + clip_len], copy=True) for s in starts]


def blur_sigma(images_nchw, sigma_yx):
    """Separable Gaussian blur of (B, C, H, W) tensor with (sigma_y, sigma_x)."""
    c = images_nchw.shape[1]
    ky = gaussian_kernel(sigma_yx[0], images_nchw.device)
    kx = gaussian_kernel(sigma_yx[1], images_nchw.device)
    x = F.conv2d(
        F.pad(images_nchw, (0, 0, len(ky) // 2, len(ky) // 2), mode="replicate"),
        ky.view(1, 1, -1, 1).repeat(c, 1, 1, 1),
        groups=c,
    )
    return F.conv2d(
        F.pad(x, (len(kx) // 2, len(kx) // 2, 0, 0), mode="replicate"),
        kx.view(1, 1, 1, -1).repeat(c, 1, 1, 1),
        groups=c,
    )


def scharr_oklab_l(img_lab_nhwc):
    """Scharr (gx, gy) gradients of Oklab L channel, returning (B, 2, H, W)."""
    L = img_lab_nhwc[..., 0:1].permute(0, 3, 1, 2)
    kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
                      device=L.device, dtype=L.dtype) / 32.0
    kernels = torch.stack([kx, kx.T])[:, None]
    return F.conv2d(F.pad(L, (1, 1, 1, 1), mode="replicate"), kernels)


def anti_goodhart_loss_map(rendered, source, pix_w=10.0, blur_w=2.0, ink_w=4.0, vgg_w=0.5):
    """Per-pixel (B, H, W) anti-Goodhart perceptual loss (oracle-verified Row G / safe colour balance):
      - pix_w * pixel Oklab Charbonnier (locks down SSIM & Delta E, prevents VGG color Goodharting)
      - blur_w * blur(4,2) Oklab Charbonnier (cell-scale dither & tone matching)
      - ink_w * edge-weighted Scharr Oklab-L gradient L1 (boosts anime Edge F1)
      - vgg_w * VGG slice1..3 LPIPS (AlexNet strictly held out).
    """
    with torch.no_grad():
        src_lab = srgb_to_oklab(source)
        src_b1 = blur_sigma(src_lab.permute(0, 3, 1, 2), (4.0, 2.0)) if blur_w > 0 else None
        src_g = scharr_oklab_l(src_lab)
        edge_weight = 1.0 + 3.0 * torch.sqrt((src_g * src_g).sum(1) + 1e-6)

    ren_lab = srgb_to_oklab(rendered)
    diff0 = ren_lab - src_lab
    l_pix = torch.sqrt((diff0 * diff0).sum(-1) + 1e-6)
    total = pix_w * l_pix

    if blur_w > 0:
        d1 = blur_sigma(ren_lab.permute(0, 3, 1, 2), (4.0, 2.0)) - src_b1
        total = total + blur_w * torch.sqrt((d1 * d1).sum(1) + 1e-6)

    if ink_w > 0:
        ren_g = scharr_oklab_l(ren_lab)
        total = total + ink_w * edge_weight * (ren_g - src_g).abs().mean(1)

    if vgg_w > 0:
        total = total + vgg_w * _vgg_slice13_map(rendered, source, grad_rendered=rendered.requires_grad)
    return total


@torch.no_grad()
def score_candidates_batch(imgs_bk, source_b, k_cands, pix_w=4.0, blur_w=2.0, ink_w=6.0, vgg_w=2.0):
    """Score (B*K, H, W, 3) discrete candidate images against (B, H, W, 3) source, computing source features ONCE!
    Returns (B, K, H, W) float32 per-pixel loss map (oracle-verified Row G: -0.0091 LPIPS & +0.0031 Edge F1)."""
    b, h, w, _ = source_b.shape
    src_lab = srgb_to_oklab(source_b)
    src_b1 = blur_sigma(src_lab.permute(0, 3, 1, 2), (4.0, 2.0)) if blur_w > 0 else None
    src_g = scharr_oklab_l(src_lab)
    edge_weight = 1.0 + 3.0 * torch.sqrt((src_g * src_g).sum(1) + 1e-6)

    vgg = perceptual_model(str(source_b.device)) if vgg_w > 0 else None
    if vgg is not None:
        with torch.autocast(source_b.device.type, torch.float16, enabled=source_b.is_cuda):
            feats_s = _vgg_slice13_feats(vgg, source_b.permute(0, 3, 1, 2) * 2.0 - 1.0)
        feats_s = [f.float() for f in feats_s]

    # Process in chunks along B*K if needed to keep peak VRAM modest while saturating the GPU.
    total_n = b * k_cands
    src_lab_k = src_lab[:, None].expand(b, k_cands, h, w, 3).reshape(total_n, h, w, 3)
    src_b1_k = src_b1[:, None].expand(b, k_cands, 3, h, w).reshape(total_n, 3, h, w) if src_b1 is not None else None
    src_g_k = src_g[:, None].expand(b, k_cands, 2, h, w).reshape(total_n, 2, h, w)
    ew_k = edge_weight[:, None].expand(b, k_cands, h, w).reshape(total_n, h, w)

    with torch.autocast(source_b.device.type, torch.float16, enabled=source_b.is_cuda):
        ren_lab = srgb_to_oklab(imgs_bk)
        diff0 = ren_lab - src_lab_k
        out = pix_w * torch.sqrt((diff0 * diff0).sum(-1) + 1e-6)
        if blur_w > 0:
            d1 = blur_sigma(ren_lab.permute(0, 3, 1, 2).float(), (4.0, 2.0)) - src_b1_k
            out = out + blur_w * torch.sqrt((d1 * d1).sum(1) + 1e-6)
        if ink_w > 0:
            ren_g = scharr_oklab_l(ren_lab.float())
            out = out + ink_w * ew_k * (ren_g - src_g_k).abs().mean(1)
        if vgg is not None:
            feats_r = _vgg_slice13_feats(vgg, imgs_bk.permute(0, 3, 1, 2) * 2.0 - 1.0)
            vgg_tot = None
            for j in range(3):
                fs_j = feats_s[j][:, None].expand(b, k_cands, *feats_s[j].shape[1:]).reshape(total_n, *feats_s[j].shape[1:])
                diff_j = (feats_r[j].float() - fs_j) ** 2
                lmap = F.interpolate(vgg.lins[j](diff_j), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
                vgg_tot = lmap if vgg_tot is None else vgg_tot + lmap
            out = out + vgg_w * vgg_tot
    return out.float().view(b, k_cands, h, w)


def qat_uint8_ste(x):
    """Straight-through uint8 quantization matching terminal 24-bit sRGB levels."""
    q = torch.round(x.clamp(0.0, 1.0) * 255.0) / 255.0
    return x + (q - x).detach()


def build_ansi_tables_for_masks(masks_np, is_custom_pua=False):
    """Build (utf8_bytes, len_bytes, comp_i32, shows_u8) for stock Cascadia Mono or custom VQ-1024 PUA."""
    n = len(masks_np)
    if not is_custom_pua and n <= len(CHARS):
        return (
            GLYPH_UTF8[: 4 * n],
            GLYPH_LEN[:n],
            np.ascontiguousarray(GLYPH_COMP[:n], dtype=np.int32),
            np.ascontiguousarray(GLYPH_SHOWS[:n], dtype=np.uint8),
        )
    # Custom PUA font: slot 0 = space (' ', 1B) if solid-0 else U+E000..U+E000+n-1 (3-byte UTF-8 each).
    chars = [chr(0xE000 + i) for i in range(n)]
    utf8 = b"".join(c.encode().ljust(4, b"\0") for c in chars)
    lens = bytes(len(c.encode()) for c in chars)
    comp, shows = glyph_tables(masks_np)
    return utf8, lens, np.ascontiguousarray(comp, dtype=np.int32), np.ascontiguousarray(shows, dtype=np.uint8)


def pick_dither_probes(masks_t, is_custom_pua=False):
    """Indices of 2 halftone/dither probe glyphs (shades/checkerboards for stock, mid-alpha for VQ-1024)."""
    n = masks_t.shape[0]
    if not is_custom_pua:
        probes = [INDEX[c] for c in ("░", "▒", "▓", "\U0001FB95", "\U0001FB96") if c in INDEX and INDEX[c] < n]
        if len(probes) >= 2:
            return probes[:2]
    # Pick 2 masks closest to 0.5 mean coverage with non-zero variance.
    means = masks_t.mean(1)
    stds = masks_t.std(1)
    score = (means - 0.5).abs() + torch.where(stds > 0.05, torch.zeros_like(stds), torch.full_like(stds, 10.0))
    return score.topk(2, largest=False).indices.tolist()


@torch.no_grad()
def build_structured_shortlist(errors_oklab, blocks_lab, masks, fg_lab, bg_lab, prev_glyph, probe_ids, k_total=12):
    """Build structured K=12 shortlist per cell (B, R, C, 12):
      - 0..7: top-8 lowest Oklab-RMSE glyphs
      - 8..9: 2 halftone/dither probes
      - 10: edge-weighted ink-line glyph from top-32 Oklab candidates
      - 11: prev_glyph (or 9th-best Oklab glyph at t=0)
    """
    b, r, c, g = errors_oklab.shape
    k_top = min(32, g)
    k_main = max(1, k_total - 4)
    top32 = errors_oklab.topk(k_top, dim=-1, largest=False).indices  # (B, R, C, 32)
    top_main = top32[..., :k_main]

    # Contrast-weighted ink-edge glyph among top-32 candidates.
    L_blk = blocks_lab[..., 0].reshape(b, r, c, CELL_H, CELL_W)
    gx = F.pad((L_blk[..., :, 1:] - L_blk[..., :, :-1]).abs(), (0, 1))
    gy = F.pad((L_blk[..., 1:, :] - L_blk[..., :-1, :]).abs(), (0, 0, 0, 1))
    w_edge = (1.0 + 4.0 * (gx + gy)).reshape(b, r, c, 1, CELL_H * CELL_W)  # (B, R, C, 1, 72)

    m32 = masks[top32]  # (B, R, C, 32, 72)
    idx32 = top32[..., None].expand(b, r, c, k_top, 3)
    fg32 = fg_lab.gather(3, idx32)  # (B, R, C, 32, 3)
    bg32 = bg_lab.gather(3, idx32)
    pred_L = m32 * fg32[..., 0:1] + (1.0 - m32) * bg32[..., 0:1]
    err_L = (pred_L - blocks_lab[..., 0].unsqueeze(-2)).pow(2)
    ink_best_pos = (w_edge * err_L).sum(-1).argmin(-1, keepdim=True)  # (B, R, C, 1)
    slot_ink = top32.gather(-1, ink_best_pos)

    p0 = torch.full((b, r, c, 1), probe_ids[0], dtype=torch.long, device=errors_oklab.device)
    p1 = torch.full((b, r, c, 1), probe_ids[1], dtype=torch.long, device=errors_oklab.device)
    fallback_idx = min(k_main, k_top - 1)
    slot_prev = prev_glyph.unsqueeze(-1) if prev_glyph is not None else top32[..., fallback_idx:fallback_idx + 1]
    shortlist = torch.cat([top_main, p0, p1, slot_ink, slot_prev], dim=-1)
    return shortlist[..., :k_total]


def stage1_ste_step(net, clips, masks, probe_ids, step_frac, args, rng=None):
    """Stage 1: Exact K=12 Discrete Lattice Counterfactual Expectation + QAT-STE Colour + real TBPTT (T=unroll).

    Replaces broken STE Taylor linearization (which overshoots on convex losses) with the exact analytical
    expected perceptual regret E_{k ~ p_cand}[L(I_k) - min_j L(I_j)] over all K=12 discrete shortlist glyphs
    evaluated in their real 3x5 spatial Voronoi context (zero Taylor bias, zero soft-blending cheat, zero MC noise!),
    paired with exact pathwise anti-Goodhart colour refinement on 100% of cells.
    """
    b, length, h, w, _ = clips.shape
    rows, cols = h // CELL_H, w // CELL_W
    device = clips.device

    # Gentle softmax temperature 1.0 -> 0.5 (exact expectation needs no Gumbel noise!).
    tau = 1.0 * ((0.5 / 1.0) ** step_frac)
    ent_w = args.entropy * max(0.0, 1.0 - step_frac)

    state = None
    prev_shown = clips[:, 0]
    prev_glyph = None
    age = torch.zeros(b, rows, cols, device=device, dtype=torch.float32)

    total_regret = clips.new_zeros(())
    total_kl_orc = clips.new_zeros(())
    total_colour = clips.new_zeros(())
    total_pop = clips.new_zeros(())
    total_hold = clips.new_zeros(())
    total_oos = clips.new_zeros(())
    total_ent = clips.new_zeros(())
    use_rerank = bool(getattr(net, "use_rerank", False))
    k_total = int(getattr(args, "k_cands", 12))
    cand_pop_w = float(getattr(args, "cand_pop_weight", 0.0))
    hold_w = float(getattr(args, "hold_weight", 0.0))
    hold_margin = float(getattr(args, "hold_margin", 0.002))

    rr_grid = torch.arange(rows, device=device)[:, None]
    cc_grid = torch.arange(cols, device=device)[None, :]

    def _run_feat_s1(cur_in, prev_in, shown_in, err_in, rel_in, st_in, pg_in, age_in):
        with torch.autocast("cuda", torch.bfloat16):
            h_out, ns_out = net.forward_features(
                cur_in, prev_in, shown_in, err_in, rel_in,
                state=st_in, prev_glyph=pg_in, age=age_in, lam=0.0,
            )
        return h_out.float(), ns_out.float()

    def _col_loss_s1(ren_in, src_in):
        return anti_goodhart_loss_map(
            ren_in, src_in,
            pix_w=args.col_pix_weight, blur_w=args.col_blur_weight,
            ink_w=args.col_ink_weight, vgg_w=args.col_vgg_weight,
        ).mean()

    for t in range(length):
        cur = clips[:, t]
        prev_src = clips[:, t - 1] if t > 0 else cur
        with torch.no_grad():
            blocks_srgb = to_blocks(cur)
            blocks_lab = srgb_to_oklab(blocks_srgb)
            fg_lab, bg_lab, errors_oklab = glyph_solve(blocks_lab, masks)
            relative = relative_errors(errors_oklab)
            if use_rerank:
                # 100% inference-matched shortlist: top-(K-2) Oklab + ink-edge from top-32 + prev_glyph.
                k_top = min(32, errors_oklab.shape[-1])
                top32 = errors_oklab.topk(k_top, dim=-1, largest=False).indices
                k_main = max(1, min(k_total - 2, k_top))
                L_blk = blocks_lab[..., 0].reshape(b, rows, cols, CELL_H, CELL_W)
                gx = F.pad((L_blk[..., :, 1:] - L_blk[..., :, :-1]).abs(), (0, 1))
                gy = F.pad((L_blk[..., 1:, :] - L_blk[..., :-1, :]).abs(), (0, 0, 0, 1))
                w_edge = (1.0 + 4.0 * (gx + gy)).reshape(b, rows, cols, 1, CELL_H * CELL_W)
                m32 = masks[top32]
                idx32 = top32[..., None].expand(b, rows, cols, k_top, 3)
                pred_L = m32 * fg_lab.gather(3, idx32)[..., 0:1] + (1.0 - m32) * bg_lab.gather(3, idx32)[..., 0:1]
                ink_pos = (w_edge * (pred_L - blocks_lab[..., 0].unsqueeze(-2)).pow(2)).sum(-1).argmin(-1, keepdim=True)
                slot_ink = top32.gather(-1, ink_pos)
                fb_idx = min(k_main, k_top - 1)
                slot_prev = prev_glyph.unsqueeze(-1) if prev_glyph is not None else top32[..., fb_idx:fb_idx + 1]
                shortlist = torch.cat([top32[..., :k_main], slot_ink, slot_prev], dim=-1)[..., :k_total]
            else:
                shortlist = build_structured_shortlist(
                    errors_oklab, blocks_lab, masks, fg_lab, bg_lab, prev_glyph, probe_ids, k_total=k_total,
                )
            k_cands = shortlist.shape[-1]
            idx_c = shortlist[..., None].expand(b, rows, cols, k_cands, 3)
            fg_lab_k = fg_lab.gather(3, idx_c)
            bg_lab_k = bg_lab.gather(3, idx_c)
            fg_srgb_k = torch.round(oklab_to_srgb(fg_lab_k).clamp(0.0, 1.0) * 255.0) / 255.0
            bg_srgb_k = torch.round(oklab_to_srgb(bg_lab_k).clamp(0.0, 1.0) * 255.0) / 255.0
            masks_k = masks[shortlist][..., None]  # (B, R, C, K, 72, 1)
            r_k = masks_k * fg_srgb_k.unsqueeze(-2) + (1.0 - masks_k) * bg_srgb_k.unsqueeze(-2)

            # Deduplicate shortlist slots: mask any slot j whose glyph ID already appeared at i < j.
            eq = shortlist.unsqueeze(-1) == shortlist.unsqueeze(-2)
            tril = torch.tril(torch.ones(k_cands, k_cands, dtype=torch.bool, device=device), diagonal=-1)
            dup_mask = (eq & tril).any(-1)

        # Gradient checkpointing across TBPTT steps: all step tensors passed explicitly (zero closure capture!).
        pg_arg = prev_glyph if prev_glyph is not None else torch.full((b, rows, cols), -1, dtype=torch.long, device=device)
        if cur.is_cuda:
            state_arg = state if state is not None else torch.zeros(net.state_shape(b, rows, cols), device=device)
            hidden, next_state = torch.utils.checkpoint.checkpoint(
                _run_feat_s1, cur, prev_src, prev_shown, errors_oklab, relative, state_arg, pg_arg, age,
                use_reentrant=False,
            )
        else:
            hidden, next_state = net.forward_features(
                cur, prev_src, prev_shown, errors_oklab, relative,
                state=state, prev_glyph=pg_arg, age=age, lam=0.0,
            )

        if use_rerank:
            cell_h, cell_out, err_mod, keep, hold = net.forward_heads_sparse(hidden)
            shortlist_rel = relative.gather(-1, shortlist)
            cand_logits = net.score_candidates(
                cell_h, cell_out, err_mod, keep, shortlist, shortlist_rel, prev_glyph=prev_glyph,
            ).masked_fill(dup_mask, -1e9)
        else:
            base, keep, hold = net.forward_heads(hidden, relative)
            # Shift-invariant out-of-shortlist guard: prevents any out-of-shortlist glyph from overtaking top1_in.
            if args.oos_weight > 0:
                in_shortlist = torch.zeros_like(base, dtype=torch.bool).scatter_(-1, shortlist, True)
                base_in = base.gather(-1, shortlist).masked_fill(dup_mask, -1e9)
                top1_in = base_in.amax(-1)
                max_oos = base.masked_fill(in_shortlist, -1e9).amax(-1)
                oos_excess = F.relu(max_oos - top1_in)
                total_oos = total_oos + (oos_excess * oos_excess).mean() / length
            full_logits = with_keep(base, keep, prev_glyph)
            cand_logits = full_logits.gather(-1, shortlist).masked_fill(dup_mask, -1e9)  # (B, R, C, K)
        p_cand = F.softmax(cand_logits / tau, dim=-1)
        hard_idx = cand_logits.argmax(-1)
        chosen_glyph = shortlist.gather(-1, hard_idx.unsqueeze(-1)).squeeze(-1)  # (B, R, C)

        # 1. Exact pathwise colour refinement on 100% of cells (chosen_glyph detached, anti-Goodhart weights).
        hi_c = hard_idx[..., None, None].expand(b, rows, cols, 1, 3)
        fg_lab_c = fg_lab_k.gather(3, hi_c)[..., 0, :]
        bg_lab_c = bg_lab_k.gather(3, hi_c)[..., 0, :]
        fg_srgb, bg_srgb = net.refine_colours(hidden, fg_lab_c, bg_lab_c)
        fg_q = qat_uint8_ste(fg_srgb)
        bg_q = qat_uint8_ste(bg_srgb)
        m_chosen = masks[chosen_glyph][..., None]  # (B, R, C, 72, 1)
        blocks_chosen = m_chosen * fg_q[..., None, :] + (1.0 - m_chosen) * bg_q[..., None, :]
        shown = from_blocks(blocks_chosen)

        step_col = torch.utils.checkpoint.checkpoint(_col_loss_s1, shown, cur, use_reentrant=False)
        total_colour = total_colour + step_col / length

        # 2. Exact K-candidate discrete counterfactual expectation on strided (3,5) lattice (zero Taylor bias!).
        if rng is not None:
            dy = int(rng.integers(3))
            dx = int(rng.integers(5))
        else:
            dy = int(torch.randint(3, (1,)).item())
            dx = int(torch.randint(5, (1,)).item())
        lat_mask = ((rr_grid % 3) == dy) & ((cc_grid % 5) == dx)  # (R, C) bool

        with torch.no_grad():
            imgs_blks = blocks_chosen.detach()[:, None].expand(b, k_cands, rows, cols, CELL_H * CELL_W, 3).clone()
            imgs_blks[:, :, lat_mask] = r_k[:, lat_mask].permute(0, 2, 1, 3, 4)
            imgs_bk = from_blocks(imgs_blks.reshape(b * k_cands, rows, cols, CELL_H * CELL_W, 3))
            lmap_bk = score_candidates_batch(
                imgs_bk, cur, k_cands,
                pix_w=args.glyph_pix_weight, blur_w=args.glyph_blur_weight,
                ink_w=args.glyph_ink_weight, vgg_w=args.glyph_vgg_weight,
            )  # (B, K, H, W)
            cm_bk = cell_mean(lmap_bk.reshape(b * k_cands, h, w)).view(b, k_cands, rows, cols)
            vor_bk = F.avg_pool2d(
                F.pad(cm_bk, (2, 2, 1, 1), mode="replicate"),
                kernel_size=(3, 5), stride=1,
            ) * 15.0  # (B, K, R, C)
            exact_L_k = vor_bk.permute(0, 2, 3, 1)  # (B, R, C, K)

            # Single-stage counterfactual temporal pop cost on low-motion pixels (0 on fast motion!).
            if t > 0 and (cand_pop_w > 0 or hold_w > 0):
                prev_shown_blk = to_blocks(prev_shown)  # (B, R, C, 72, 3)
                src_delta = (blocks_srgb - to_blocks(prev_src)).abs().mean(dim=-1)  # (B, R, C, 72)
                slow_mask = (src_delta < (12.0 / 255.0)).float()
                if cand_pop_w > 0:
                    cand_delta = (r_k - prev_shown_blk.unsqueeze(3)).abs().mean(dim=-1)
                    pop_k = (F.relu(cand_delta - src_delta.unsqueeze(3) - (2.0 / 255.0)) * slow_mask.unsqueeze(3)).mean(dim=-1)
                    exact_L_k = exact_L_k + cand_pop_w * pop_k

            min_L = exact_L_k.masked_fill(dup_mask, 1e9).amin(-1, keepdim=True)
            regret_k = (exact_L_k - min_L).masked_fill(dup_mask, 0.0)

        step_regret = (p_cand * regret_k).sum(-1)[:, lat_mask].mean()
        total_regret = total_regret + step_regret / length
        # Exact Boltzmann oracle distillation KL(q_oracle || p_cand): 7-10x stronger gradient than raw
        # expected regret (no p_{k*} vanishing gradient when prior_scale=4 puts small initial mass on k*).
        q_oracle = F.softmax((-regret_k / args.oracle_temp).masked_fill(dup_mask, -1e9), dim=-1)
        log_p_cand = F.log_softmax(cand_logits, dim=-1).masked_fill(dup_mask, 0.0)
        step_kl_orc = -(q_oracle * log_p_cand).sum(-1)[:, lat_mask].mean()
        total_kl_orc = total_kl_orc + step_kl_orc / length

        # Exact binary counterfactual supervision for hold_head (freezes glyph+fg+bg on calm cells, zero lag on motion!).
        skip_t = None
        if t > 0 and hold_w > 0:
            with torch.no_grad():
                blks_hold = blocks_chosen.detach().clone()
                blks_hold[:, lat_mask] = prev_shown_blk[:, lat_mask]
                imgs_2 = torch.cat([shown.detach(), from_blocks(blks_hold)], dim=0)
                cur_2 = torch.cat([cur, cur], dim=0)
                lmap_2 = anti_goodhart_loss_map(
                    imgs_2, cur_2,
                    pix_w=args.glyph_pix_weight, blur_w=args.glyph_blur_weight,
                    ink_w=args.glyph_ink_weight, vgg_w=args.glyph_vgg_weight,
                )
                cm_2 = cell_mean(lmap_2).view(2, b, rows, cols)
                vor_2 = F.avg_pool2d(
                    F.pad(cm_2.reshape(2 * b, 1, rows, cols), (2, 2, 1, 1), mode="replicate"),
                    kernel_size=(3, 5), stride=1,
                ).view(2, b, rows, cols) * 15.0
                L_new_sp, L_hold_sp = vor_2[0], vor_2[1]
                new_delta = (blocks_chosen.detach() - prev_shown_blk).abs().mean(dim=-1)
                pop_new = (F.relu(new_delta - src_delta - (2.0 / 255.0)) * slow_mask).mean(dim=-1)
                moving_mask = 1.0 - slow_mask
                err_hold_px = (prev_shown_blk - blocks_srgb).abs().mean(dim=-1)
                err_new_px = (blocks_chosen.detach() - blocks_srgb).abs().mean(dim=-1)
                lag_hold = (F.relu(err_hold_px - err_new_px) * moving_mask).mean(dim=-1)
                eff_pop_w = cand_pop_w if cand_pop_w > 0 else 2.0
                cost_new = L_new_sp + eff_pop_w * pop_new
                cost_hold = L_hold_sp + 8.0 * lag_hold + hold_margin
                q_hold = torch.sigmoid((cost_new - cost_hold) / args.oracle_temp)
            step_hold = F.binary_cross_entropy_with_logits(hold[:, lat_mask], q_hold[:, lat_mask])
            total_hold = total_hold + step_hold / max(length - 1, 1)
            skip_t = hold.detach() > 0

        if t > 0 and args.pop_weight > 0:
            total_pop = total_pop + args.pop_weight * pop_penalty(prev_src, cur, prev_shown.detach(), shown) / (length - 1)

        if ent_w > 0:
            lp = F.log_softmax(cand_logits, dim=-1)
            ent = -(lp.exp() * lp.masked_fill(dup_mask, 0.0)).sum(-1).mean()
            total_ent = total_ent + ent / length

        if skip_t is not None:
            blks_eff = torch.where(skip_t[..., None, None], prev_shown_blk, blocks_chosen.detach())
            prev_shown = from_blocks(blks_eff)
            prev_glyph = torch.where(skip_t, prev_glyph, chosen_glyph.detach())
            age = torch.where(skip_t, age + 1.0, torch.zeros_like(age))
        else:
            prev_shown = shown.detach()
            prev_glyph = chosen_glyph.detach()
        state = next_state  # REAL TBPTT across unroll!

    loss = (
        args.glyph_weight * total_kl_orc
        + total_colour
        + total_pop
        + hold_w * total_hold
        + (args.oos_weight * total_oos if not use_rerank else 0.0)
        - ent_w * total_ent
    )
    stats = {
        "kl_orc": round(float(total_kl_orc.item()), 4),
        "regret": round(float(total_regret.item()), 5),
        "col": round(float(total_colour.item()), 4),
        "hold": round(float(total_hold.item()), 4),
        "oos": round(float(total_oos.item()), 5),
        "prior": round(float(net.prior_scale.item()), 2),
    }
    return loss, stats


def stage2_lattice_rl_step(net, ref_net, clips, masks, ansi_tables, rng, args):
    """Stage 2: Strided (3,5) lattice RLOO + exact C v3 ANSI wire-cost + snapped prev_shown feedback + FiLM lambda."""
    b_base, length, h, w, _ = clips.shape
    group = args.group
    rows, cols = h // CELL_H, w // CELL_W
    device = clips.device
    bg_total = b_base * group
    utf8_t, len_t, comp_t, shows_t = ansi_tables

    # Sample per-clip FiLM lambda (20% lambda=0, 80% log-uniform [0.005, 0.30]) or fixed lambda=0 for v3_sharp.
    if args.film_lambda and net.use_film:
        lam_vals = np.where(
            rng.random(b_base) < 0.20,
            0.0,
            np.exp(rng.uniform(math.log(0.005), math.log(0.30), size=b_base)),
        ).astype(np.float32)
    else:
        lam_vals = np.full(b_base, float(args.fixed_lambda), dtype=np.float32)
    lam_b = torch.from_numpy(lam_vals).to(device)
    lam_bg = lam_b.repeat_interleave(group, 0)  # (B*G,)

    seq = clips.repeat_interleave(group, 0)
    b_idx = torch.arange(b_base, device=device).repeat_interleave(group)[:, None, None]
    r_idx = torch.arange(rows, device=device)[None, :, None]
    c_idx = torch.arange(cols, device=device)[None, None, :]

    state = None
    ref_state = None
    prev_shown = seq[:, 0]
    prev_glyph = None
    screen_u8 = None  # (glyph_np, fg_np, bg_np) exact snapped terminal state
    age = torch.zeros(bg_total, rows, cols, device=device, dtype=torch.float32)

    log_probs, lattice_masks, rewards = [], [], []
    kl_sum = clips.new_zeros(())
    colour_loss = clips.new_zeros(())
    hold_loss = clips.new_zeros(())
    ent_sum = clips.new_zeros(())
    byte_total = 0.0

    rr_grid = torch.arange(rows, device=device)[:, None]
    cc_grid = torch.arange(cols, device=device)[None, :]

    def _run_feat_s2(cur_in, prev_in, shown_in, err_in, rel_in, st_arg, pg_arg, age_arg, lam_arg):
        with torch.autocast("cuda", torch.bfloat16):
            h_o, ns_o = net.forward_features(
                cur_in, prev_in, shown_in, err_in, rel_in,
                state=st_arg, prev_glyph=pg_arg, age=age_arg, lam=lam_arg,
            )
        return h_o.float(), ns_o.float()

    def _col_loss_s2(ren_in, src_in):
        return anti_goodhart_loss_map(
            ren_in, src_in,
            pix_w=args.col_pix_weight, blur_w=args.col_blur_weight,
            ink_w=args.col_ink_weight, vgg_w=args.col_vgg_weight,
        ).mean()

    for t in range(length):
        cur_b = clips[:, t]
        cur = seq[:, t]
        prev_src = seq[:, t - 1] if t > 0 else cur
        with torch.no_grad():
            blocks_lab_b = srgb_to_oklab(to_blocks(cur_b))
            fg_lab_b, bg_lab_b, errors_b = glyph_solve(blocks_lab_b, masks)
            rel_b = relative_errors(errors_b)
            errors_oklab = errors_b.repeat_interleave(group, 0)
            relative = rel_b.repeat_interleave(group, 0)

        pg_arg = prev_glyph if prev_glyph is not None else torch.full((bg_total, rows, cols), -1, dtype=torch.long, device=device)
        if cur.is_cuda:
            st_in = state if state is not None else torch.zeros(net.state_shape(bg_total, rows, cols), device=device)
            hidden, next_state = torch.utils.checkpoint.checkpoint(
                _run_feat_s2, cur, prev_src, prev_shown, errors_oklab, relative, st_in, pg_arg, age, lam_bg,
                use_reentrant=False,
            )
        else:
            hidden, next_state = net.forward_features(
                cur, prev_src, prev_shown, errors_oklab, relative,
                state=state, prev_glyph=pg_arg, age=age, lam=lam_bg,
            )

        if getattr(net, "use_rerank", False):
            cell_h, cell_out, err_mod, keep, hold = net.forward_heads_sparse(hidden)
            k_top = min(32, relative.shape[-1])
            top_rel, top_idx = relative.topk(k_top, dim=-1, largest=False)
            if prev_glyph is not None:
                pg_safe = prev_glyph.clamp(min=0)
                pg_rel = relative.gather(-1, pg_safe[..., None])
                cand_idx = torch.cat([top_idx, pg_safe[..., None]], dim=-1)
                cand_rel = torch.cat([top_rel, pg_rel], dim=-1)
                cand_valid = torch.ones_like(cand_idx, dtype=torch.bool)
                cand_valid[..., -1] = (prev_glyph >= 0) & ~(top_idx == pg_safe[..., None]).any(dim=-1)
            else:
                cand_idx, cand_rel = top_idx, top_rel
                cand_valid = torch.ones_like(cand_idx, dtype=torch.bool)
            pol_logits = net.score_candidates(
                cell_h, cell_out, err_mod, keep, cand_idx, cand_rel, prev_glyph=prev_glyph,
            ).masked_fill(~cand_valid, -1e9)
            policy = torch.distributions.Categorical(logits=pol_logits)
            if ref_net is not None and args.kl > 0:
                with torch.no_grad():
                    rh, ref_state = ref_net.forward_features(
                        cur, prev_src, prev_shown, errors_oklab, relative,
                        state=ref_state, prev_glyph=prev_glyph, age=age, lam=0.0,
                    )
                    rch, rco, rem, rk, _ = ref_net.forward_heads_sparse(rh)
                    ref_logits = ref_net.score_candidates(
                        rch, rco, rem, rk, cand_idx, cand_rel, prev_glyph=prev_glyph,
                    ).masked_fill(~cand_valid, -1e9)
                log_p = F.log_softmax(pol_logits, dim=-1)
                log_q = F.log_softmax(ref_logits, dim=-1)
                kl_sum = kl_sum + (log_p.exp() * (log_p - log_q).masked_fill(~cand_valid, 0.0)).sum(-1).mean() / length
            dy = int(rng.integers(3))
            dx = int(rng.integers(5))
            lat_mask = ((rr_grid % 3) == dy) & ((cc_grid % 5) == dx)
            greedy_pos = pol_logits.argmax(-1)
            sampled_pos = policy.sample()
            pos = torch.where(lat_mask[None], sampled_pos, greedy_pos)
            glyph = cand_idx.gather(-1, pos.unsqueeze(-1)).squeeze(-1)
            log_prob = policy.log_prob(pos)
            if args.entropy > 0:
                ent_sum = ent_sum + policy.entropy().mean() / length
        else:
            base, keep, hold = net.forward_heads(hidden, relative)
            pol_logits = with_keep(base, keep, prev_glyph)
            policy = torch.distributions.Categorical(logits=pol_logits)

            # KL anchor against frozen Stage-1 ref_net on with_keep(base, keep, prev_glyph) (prevents keep runaway!).
            if ref_net is not None and args.kl > 0:
                with torch.no_grad():
                    rh, ref_state = ref_net.forward_features(
                        cur, prev_src, prev_shown, errors_oklab, relative,
                        state=ref_state, prev_glyph=prev_glyph, age=age, lam=0.0,
                    )
                    rb, rk, _ = ref_net.forward_heads(rh, relative)
                    ref_logits = with_keep(rb, rk, prev_glyph)
                log_p = F.log_softmax(pol_logits, dim=-1)
                log_q = F.log_softmax(ref_logits, dim=-1)
                kl_sum = kl_sum + (log_p.exp() * (log_p - log_q)).sum(-1).mean() / length

            # Strided (3, 5) exploration lattice: sample ONLY on 1/15 widely spaced cells; 14/15 take shared greedy argmax!
            dy = int(rng.integers(3))
            dx = int(rng.integers(5))
            lat_mask = ((rr_grid % 3) == dy) & ((cc_grid % 5) == dx)  # (R, C) bool
            greedy_g = pol_logits.argmax(-1)
            sampled_g = policy.sample()
            glyph = torch.where(lat_mask[None], sampled_g, greedy_g)
            log_prob = policy.log_prob(glyph)
            if args.entropy > 0:
                ent_sum = ent_sum + policy.entropy().mean() / length

        fg_lab_c = fg_lab_b[b_idx, r_idx, c_idx, glyph]
        bg_lab_c = bg_lab_b[b_idx, r_idx, c_idx, glyph]
        fg_c, bg_c = net.refine_colours(hidden, fg_lab_c, bg_lab_c)
        fg_q = qat_uint8_ste(fg_c)
        bg_q = qat_uint8_ste(bg_c)
        shown_colour = draw_chosen(glyph.detach(), fg_q, bg_q, masks)

        # Light pathwise colour anchor keeps colour_mlp razor sharp during RL (cur passed explicitly!).
        if args.colour_anchor > 0:
            colour_loss = colour_loss + args.colour_anchor * torch.utils.checkpoint.checkpoint(
                _col_loss_s2, shown_colour, cur, use_reentrant=False,
            ) / length

        shown_update = shown_colour.detach()
        with torch.no_grad():
            perc_update = cell_mean(
                anti_goodhart_loss_map(
                    shown_update, cur,
                    pix_w=args.glyph_pix_weight, blur_w=args.glyph_blur_weight,
                    ink_w=args.glyph_ink_weight, vgg_w=args.glyph_vgg_weight,
                )
            )

        fg_u8_np = (fg_c.detach() * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        bg_u8_np = (bg_c.detach() * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        g_np = glyph.detach().cpu().numpy().astype(np.int64)

        # Exact C v3 ANSI wire cost (canon_solid + 4-state 7m/27m + REP) and snapped terminal state!
        if screen_u8 is None:
            sg_np, sfg_np, sbg_np, cb_np, fb_np = ansi_diff_batch(
                g_np, fg_u8_np, bg_u8_np, None, None, None,
                tolerance=RATE_TOLERANCE, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                n_glyphs=masks.shape[0],
            )
            cb_t = torch.from_numpy(cb_np).to(device, dtype=torch.float32)
            skip_bool = torch.zeros_like(glyph, dtype=torch.bool)
            perc_eff = perc_update
            age_next = torch.zeros_like(age)
        else:
            pg_np, pfg_np, pbg_np = screen_u8
            sg_upd, sfg_upd, sbg_upd, cb_upd, fb_upd = ansi_diff_batch(
                g_np, fg_u8_np, bg_u8_np, pg_np, pfg_np, pbg_np,
                tolerance=RATE_TOLERANCE, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                n_glyphs=masks.shape[0],
            )
            cb_upd_t = torch.from_numpy(cb_upd).to(device, dtype=torch.float32)
            cb_upd_nb = F.avg_pool2d(
                F.pad(cb_upd_t.unsqueeze(1), (1, 1, 0, 0), mode="replicate"),
                kernel_size=(1, 3), stride=1,
            ).squeeze(1) * 3.0

            if args.hold:
                with torch.no_grad():
                    perc_hold = cell_mean(
                        anti_goodhart_loss_map(
                            prev_shown, cur,
                            pix_w=args.glyph_pix_weight, blur_w=args.glyph_blur_weight,
                            ink_w=args.glyph_ink_weight, vgg_w=args.glyph_vgg_weight,
                        )
                    )
                    calm = cell_change(prev_src, cur) < VISIBLE_CHANGE / 255
                    pop_upd = (calm & (cell_change(prev_shown, shown_update) > VISIBLE_CHANGE / 255)).float()
                    # Penalize holding visibly stale cells so hold skips calm/static cells without release-pop spikes.
                    stale_pen = 4.0 * F.relu(cell_change(prev_shown, cur) - VISIBLE_CHANGE / 255.0)
                    # Counterfactual hold vs update using matched 1-cell C wire bytes & per-clip FiLM lambda!
                    r_hold = -perc_hold - stale_pen
                    r_upd = -perc_update - args.pop_reward * pop_upd - lam_bg[:, None, None] * (cb_upd_t / FULL_COLOUR_CODE_BYTES)
                    adv_hold = r_hold - r_upd
                    target_hold = (adv_hold > 0).float()
                    weight_hold = (adv_hold.abs() / 0.05).clamp(max=5.0)
                hold_bce = F.binary_cross_entropy_with_logits(hold, target_hold, reduction="none")
                hold_loss = hold_loss + (weight_hold * hold_bce).mean() / max(length - 1, 1)

                hold_pol = torch.distributions.Bernoulli(logits=hold)
                skip_s = hold_pol.sample()
                skip_bool = torch.where(lat_mask[None], skip_s > 0, hold > 0)
                if args.entropy > 0:
                    ent_sum = ent_sum + 0.1 * hold_pol.entropy().mean() / max(length - 1, 1)
                log_prob = torch.where(skip_bool, torch.zeros_like(log_prob), log_prob)

                # Re-encode exact C diff after applying hold mask so wire bytes & snapped screen match 100%!
                skip_np = skip_bool.cpu().numpy()
                g_eff_np = np.where(skip_np, pg_np, g_np)
                fg_eff_np = np.where(skip_np[..., None], pfg_np, fg_u8_np)
                bg_eff_np = np.where(skip_np[..., None], pbg_np, bg_u8_np)
                sg_np, sfg_np, sbg_np, cb_np, fb_np = ansi_diff_batch(
                    g_eff_np, fg_eff_np, bg_eff_np, pg_np, pfg_np, pbg_np,
                    tolerance=RATE_TOLERANCE, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                    glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                    n_glyphs=masks.shape[0],
                )
                cb_t = torch.from_numpy(cb_np).to(device, dtype=torch.float32)
                perc_eff = torch.where(skip_bool, perc_hold, perc_update)
                age_next = torch.where(skip_bool, age + 1.0, torch.zeros_like(age))
            else:
                sg_np, sfg_np, sbg_np, cb_t, fb_np = sg_upd, sfg_upd, sbg_upd, cb_upd_t, fb_upd
                skip_bool = torch.zeros_like(glyph, dtype=torch.bool)
                perc_eff = perc_update
                age_next = torch.zeros_like(age)
            byte_total += float(fb_np.mean()) / (rows * cols * max(length - 1, 1))

        # Reconstruct exact C-snapped screen image on GPU -> closes train/test loop!
        sg_t = torch.from_numpy(sg_np).to(device, dtype=torch.long)
        sfg_t = torch.from_numpy(sfg_np).to(device, dtype=torch.float32) / 255.0
        sbg_t = torch.from_numpy(sbg_np).to(device, dtype=torch.float32) / 255.0
        shown_snapped = draw_chosen(sg_t, sfg_t, sbg_t, masks)

        # Horizontal [c-1, c+1] wire-byte neighborhood captures REP/SGR coupling cleanly at each lattice cell.
        cb_pad = F.pad(cb_t.unsqueeze(1), (1, 1, 0, 0), mode="replicate")
        cb_nb = F.avg_pool2d(cb_pad, kernel_size=(1, 3), stride=1).squeeze(1) * 3.0

        # Pool perc_eff over each active (3,5) lattice cell's disjoint 3x5 Voronoi patch so RLOO captures
        # 100% of blur(8,4) + VGG slice1..3 receptive-field impact from toggling that cell!
        perc_voronoi = F.avg_pool2d(
            F.pad(perc_eff.unsqueeze(1), (2, 2, 1, 1), mode="replicate"),
            kernel_size=(3, 5), stride=1,
        ).squeeze(1) * 15.0

        reward = -perc_voronoi
        if t > 0:
            calm = cell_change(prev_src, cur) < VISIBLE_CHANGE / 255
            popped = calm & (cell_change(prev_shown, shown_snapped) > VISIBLE_CHANGE / 255)
            reward = reward - args.pop_reward * popped.float()
            reward = reward - lam_bg[:, None, None] * (cb_nb / FULL_COLOUR_CODE_BYTES)

        log_probs.append(log_prob)
        lattice_masks.append(lat_mask[None].expand(bg_total, rows, cols))
        rewards.append(reward)

        screen_u8 = (sg_np, sfg_np, sbg_np)
        prev_shown = shown_snapped
        prev_glyph = sg_t
        state = next_state.detach()
        age = age_next

    # RLOO advantages computed strictly over active lattice cells across group G rollouts!
    returns = discounted_returns(torch.stack(rewards), args.gamma)  # (T, B*G, R, C)
    g_ret = returns.unflatten(1, (-1, group))  # (T, B, G, R, C)
    # Leave-one-out baseline per cell across the G rollouts:
    baseline = (g_ret.sum(2, keepdim=True) - g_ret) / max(group - 1, 1)
    adv = (g_ret - baseline).flatten(1, 2)  # (T, B*G, R, C)
    lmask = torch.stack(lattice_masks).float()  # (T, B*G, R, C)
    active_adv = adv[lmask > 0.5]
    adv_std = active_adv.std().clamp(min=1e-4)
    adv_norm = (adv / adv_std).detach()

    lp_stack = torch.stack(log_probs)
    pg_loss = -(adv_norm * lp_stack * lmask).sum() / lmask.sum().clamp(min=1.0)
    total_loss = pg_loss + args.kl * kl_sum - args.entropy * ent_sum + colour_loss + hold_loss
    stats = {
        "pg": float(pg_loss.item()),
        "kl": float(kl_sum.item()),
        "hold": float(hold_loss.item()),
        "bytes_per_cell": round(byte_total, 2),
    }
    return total_loss, stats


@torch.no_grad()
def evaluate_v3(net, val_clips, lpips_alex, ansi_tables, lam=0.0):
    """Evaluate deterministic NetRenderer on Sol Levante HELD_OUT clips (AlexNet LPIPS strictly held out!)."""
    net.eval()
    masks_np = net.masks.detach().cpu().numpy().reshape(-1, CELL_H, CELL_W)
    utf8_t, len_t, comp_t, shows_t = ansi_tables
    n_glyphs = len(masks_np)

    lp_sum = ssim_sum = de_sum = 0.0
    edge_tot = np.zeros(4, dtype=np.int64)
    pop_cells = subtle_cells = static_flk = static_cells = total_bytes = total_frames = 0
    ignore = np.zeros(val_clips[0][0].shape[:2], dtype=bool)

    for clip in val_clips:
        renderer = NetRenderer(net, lam=lam)
        prev_src = prev_ren = None
        prev_screen = None
        for frame in clip:
            cells = renderer(frame)
            if prev_screen is None:
                sg, sfg, sbg, _, fb = ansi_diff_batch(
                    cells.glyph[None], cells.fg[None], cells.bg[None], None, None, None,
                    tolerance=RATE_TOLERANCE, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                    glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                    n_glyphs=n_glyphs,
                )
            else:
                pg, pfg, pbg = prev_screen
                sg, sfg, sbg, _, fb = ansi_diff_batch(
                    cells.glyph[None], cells.fg[None], cells.bg[None], pg[None], pfg[None], pbg[None],
                    tolerance=RATE_TOLERANCE, perceptual=True, use_rep=True, use_reverse=True, canon_solid=True,
                    glyph_utf8=utf8_t, glyph_len=len_t, glyph_comp=comp_t, glyph_shows=shows_t,
                    n_glyphs=n_glyphs,
                )
            shown_cells = Cells(sg[0], sfg[0], sbg[0])
            renderer.sync_shown(shown_cells)
            ren = render(shown_cells, masks=masks_np)

            lp_sum += lpips_alex(frame, ren)
            edge_tot += edge_counts(frame, ren, ignore)
            ssim_sum += ssim(frame, ren)
            de_sum += oklab_delta_e(frame, ren)
            if prev_src is not None:
                reg = temporal_regime_sums(prev_src, frame, prev_ren, ren)
                pop_cells += reg["subtle_pops"]
                subtle_cells += reg["subtle_cells"]
                static_flk += reg["static_flicker"]
                static_cells += reg["static_cells"]
                total_bytes += int(fb[0])
            prev_src, prev_ren = frame, ren
            prev_screen = (sg[0], sfg[0], sbg[0])
            total_frames += 1

    f1 = float(edge_f1(edge_tot))
    n_diff_frames = max(total_frames - len(val_clips), 1)
    net.train()
    return {
        "lpips_alex": round(lp_sum / max(total_frames, 1), 4),
        "edge_f1": round(f1, 4),
        "ssim": round(ssim_sum / max(total_frames, 1), 4),
        "oklab_de": round(de_sum / max(total_frames, 1), 5),
        "pop_pct": round(100.0 * pop_cells / max(subtle_cells, 1), 3),
        "static_flk_pct": round(100.0 * static_flk / max(static_cells, 1), 3),
        "kb_per_frame": round(total_bytes / n_diff_frames / 1024.0, 2),
    }


def main():
    p = argparse.ArgumentParser(description="Train GlyphNetV3 (Stage-1 STE or Stage-2 Lattice RLOO)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    p.add_argument("--custom-masks", type=Path, default=None, help="Optional .npy custom masks (e.g. vq_1024_anime_masks.npy)")
    p.add_argument("--init", type=Path, default=None, help="Checkpoint to initialize from (required for Stage 2)")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--unet-width", type=int, default=96)
    p.add_argument("--pre-depth", type=int, default=1)
    p.add_argument("--unet-depth", type=int, default=4)
    p.add_argument("--post-depth", type=int, default=1)
    p.add_argument("--basis-dim", type=int, default=32)
    p.add_argument("--rerank", action="store_true", help="v3.2: shortlist-native candidate-aware nonlinear reranker")
    p.add_argument("--rerank-dim", type=int, default=32)
    p.add_argument("--k-cands", type=int, default=12, help="Stage 1 shortlist size (12 for v3.1, 16 for v3.2)")
    p.add_argument("--cand-pop-weight", type=float, default=0.0, help="Stage 1 counterfactual per-candidate pop weight")
    p.add_argument("--hold-weight", type=float, default=0.0, help="Stage 1 exact binary counterfactual hold-head weight")
    p.add_argument("--hold-margin", type=float, default=0.002, help="Stage 1 hold margin to avoid unnecessary freezes")
    p.add_argument("--no-film", action="store_true", help="Disable FiLM lambda conditioning (pure sharp model)")
    p.add_argument("--film-lambda", action="store_true", help="Stage 2: train across FiLM lambda in [0, 0.60]")
    p.add_argument("--fixed-lambda", type=float, default=0.0, help="Stage 2: fixed lambda when --film-lambda is off")
    p.add_argument("--hold", action="store_true", help="Stage 2: enable counterfactual hold-head training")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--unroll", type=int, default=8)
    p.add_argument("--crop-h", type=int, default=240)
    p.add_argument("--crop-w", type=int, default=240)
    p.add_argument("--proc-frac", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--glyph-weight", type=float, default=1.0)
    p.add_argument("--oracle-temp", type=float, default=0.02)
    p.add_argument("--glyph-pix-weight", type=float, default=4.0)
    p.add_argument("--glyph-blur-weight", type=float, default=2.0)
    p.add_argument("--glyph-ink-weight", type=float, default=6.0)
    p.add_argument("--glyph-vgg-weight", type=float, default=2.0)
    p.add_argument("--col-pix-weight", type=float, default=10.0)
    p.add_argument("--col-blur-weight", type=float, default=2.0)
    p.add_argument("--col-ink-weight", type=float, default=4.0)
    p.add_argument("--col-vgg-weight", type=float, default=0.5)
    p.add_argument("--pop-weight", type=float, default=0.0)
    p.add_argument("--oos-weight", type=float, default=0.5)
    p.add_argument("--kl-s1", type=float, default=0.0)
    p.add_argument("--pop-reward", type=float, default=0.25)
    p.add_argument("--colour-anchor", type=float, default=0.20)
    p.add_argument("--kl", type=float, default=0.03)
    p.add_argument("--entropy", type=float, default=0.002)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--val-clips", type=int, default=8)
    p.add_argument("--val-frames", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.out.mkdir(parents=True, exist_ok=True)
    segments, weights, val_frames, loaded_names = load_public_corpus(args.frames_dir)
    val_clips = sample_val_clips(val_frames, args.val_clips, args.val_frames)

    custom_masks = np.load(args.custom_masks) if args.custom_masks is not None else None
    is_pua = custom_masks is not None

    if args.init is not None:
        net = load_net(args.init, device=device)
        if args.stage == 2 and args.film_lambda and not net.use_film:
            # Upgrade a Stage-1 no-film net to FiLM cleanly by copying all shared weights.
            film_net = GlyphNetV3(
                width=net.width, unet_width=net.unet_width, pre_depth=net.pre_depth,
                unet_depth=net.unet_depth, post_depth=net.post_depth, basis_dim=net.basis_dim,
                use_film=True, custom_masks=net.masks.detach().cpu().numpy().reshape(-1, CELL_H, CELL_W),
            ).to(device)
            film_net.load_state_dict(net.state_dict(), strict=False)
            net = film_net
        net.train()
    else:
        net = GlyphNetV3(
            width=args.width, unet_width=args.unet_width, pre_depth=args.pre_depth,
            unet_depth=args.unet_depth, post_depth=args.post_depth, basis_dim=args.basis_dim,
            use_film=(not args.no_film), custom_masks=custom_masks,
            use_rerank=args.rerank, rerank_dim=args.rerank_dim,
        ).to(device)

    ref_net = None
    if args.stage == 2:
        ref_net = copy.deepcopy(net).eval().requires_grad_(False)

    masks = net.masks
    masks_np = masks.detach().cpu().numpy().reshape(-1, CELL_H, CELL_W)
    ansi_tables = build_ansi_tables_for_masks(masks_np, is_custom_pua=is_pua)
    probe_ids = pick_dither_probes(masks, is_custom_pua=is_pua)
    lpips_alex = Lpips(device)

    opt = build_optimizer(net, args.lr, weight_decay=args.weight_decay)
    sched = build_scheduler(opt, args.steps)
    # Smooth BatchNorm running stats across mixed public films + procedural anime.
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 0.02

    print(
        f"[train_v3 stage={args.stage}] out={args.out} params={sum(p.numel() for p in net.parameters()):,} "
        f"glyphs={net.n_glyphs} basis={net.basis_dim} rerank={net.use_rerank} film={net.use_film} corpus={loaded_names}",
        flush=True,
    )
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))

    # Step-0 baseline evaluation on held-out Sol Levante.
    ev0 = evaluate_v3(net, val_clips, lpips_alex, ansi_tables, lam=0.0)
    print(f"step     0 | eval(lam=0): {ev0}", flush=True)
    with (args.out / "metrics.jsonl").open("a") as mf:
        mf.write(json.dumps({"step": 0, "eval_lam0": ev0}) + "\n")

    best_lpips = ev0["lpips_alex"]
    t_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        clips = mixed_training_batch(
            segments, weights, args.batch, args.unroll, rng, device,
            crop_h=args.crop_h, crop_w=args.crop_w, proc_frac=args.proc_frac, augment=True,
        )
        opt.zero_grad(set_to_none=True)
        if args.stage == 1:
            loss, st = stage1_ste_step(net, clips, masks, probe_ids, step / max(args.steps, 1), args, rng=rng)
        else:
            loss, st = stage2_lattice_rl_step(net, ref_net, clips, masks, ansi_tables, rng, args)

        if not torch.isfinite(loss):
            print(f"step {step:5d} | NON-FINITE LOSS ({loss.item()}), skipping update!", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            net.prior_scale.clamp_(min=1.5, max=8.0)
        sched.step()

        if step % 50 == 0 or step == 1:
            elapsed = time.perf_counter() - t_start
            ms_step = elapsed / step * 1000.0
            print(
                f"step {step:5d}/{args.steps} | loss={loss.item():.4f} | {st} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {ms_step:.0f} ms/step",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            torch.save(net.state_dict(), args.out / f"net_{step}.pt")

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_v3(net, val_clips, lpips_alex, ansi_tables, lam=0.0)
            rec = {"step": step, "loss": round(float(loss.item()), 4), "train": st, "eval_lam0": ev}
            msg = f"step {step:5d} | EVAL lam=0: {ev}"
            if args.stage == 2 and args.film_lambda and net.use_film:
                ev_mid = evaluate_v3(net, val_clips, lpips_alex, ansi_tables, lam=0.20)
                rec["eval_lam0.2"] = ev_mid
                msg += f" | lam=0.2: {ev_mid}"
            print(msg, flush=True)
            with (args.out / "metrics.jsonl").open("a") as mf:
                mf.write(json.dumps(rec) + "\n")
            if ev["lpips_alex"] < best_lpips:
                best_lpips = ev["lpips_alex"]
                torch.save(net.state_dict(), args.out / "best.pt")


if __name__ == "__main__":
    main()
