"""Train GlyphNet v2 on Sol Levante: pathwise Oklab + Sobel + VGG perceptual loss, RLOO GRPO,
frozen --init KL anchor, counterfactual hold loss, and EMA-damped dual rate control.

Usage: python -m aniterm.train --out runs/NAME [--steps N] [--pop-weight L]
"""

import argparse
import copy
import functools
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aniterm import baselines
from aniterm.ansi import GLYPH_BYTE_LEN, GLYPH_COMP, GLYPH_SHOWS, DiffWriter, c_arrays, to_ansi_diff_bytes
from aniterm.baselines import HysteresisRenderer, to_uint8
from aniterm.cells import Cells, render
from aniterm.glyphs import CELL_H, CELL_W
try:
    from aniterm.harness import HYSTERESIS_TOL
except ImportError:
    HYSTERESIS_TOL = 0.008
from aniterm.metrics import (VISIBLE_CHANGE, Lpips, edge_counts, edge_f1, oklab_delta_e, ssim,
                             temporal_regime_sums)
from aniterm.net import PRIOR_SCALE, GlyphNet, NetRenderer, load_into, reference_logits, relative_errors, to_tensor, with_keep
from aniterm.oklab import oklab_to_srgb, srgb_to_oklab
from aniterm.soft_render import draw, from_blocks, glyph_masks, glyph_solve, glyph_solve_oklab, to_blocks

FRAMES = Path("~/datasets/aniterm/frames/sol_levante_960x540.rgb").expanduser()
HEIGHT, WIDTH = 540, 960
ANIMATION = (312, 4416)  # frames 13-184 s; the rest of the film is black or scrolling credits
HELD_OUT = (2054, 2466)  # 85.6-102.7 s, a mix of fast and medium motion
VAL_CLIPS, VAL_CLIP_FRAMES = 16, 24
CROP_H, CROP_W = 288, 288
BLUR_SIGMA = (6.0, 3.0)  # (y, x) pixels: half a 12x6 cell, so neighbouring cells blend as at viewing distance
EDGE_WEIGHT = 1.0
BLUR_WEIGHT = 100.0
OKLAB_WEIGHT = 10.0
RATE_TOLERANCE = 2  # the player's default --tolerance
FULL_COLOUR_CODE_BYTES = 36  # \x1b[38;2;R;G;B;48;2;R;G;Bm with three-digit channels, the bulk of a sent cell


def load_frames(path=FRAMES):
    return np.memmap(path, np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)


def split(frames):
    """Training segments of the animation on either side of the held-out block, and the block itself."""
    (start, end), (val_start, val_end) = ANIMATION, HELD_OUT
    return [frames[start:val_start], frames[val_end:end]], frames[val_start:val_end]


def _sample_cadence_indices(n_frames, length, rng, augment):
    """Sample frame indices of length `length`, mixing 1s with anime on-2s/3s cadence and reverse playback."""
    if not augment or n_frames <= length:
        f = int(rng.integers(max(1, n_frames - length + 1)))
        return np.arange(f, f + length) % n_frames

    mode = rng.random()
    if mode < 0.5:
        # Real-time 1s
        f = int(rng.integers(n_frames - length + 1))
        idx = np.arange(f, f + length)
    elif mode < 0.85:
        # Anime cadence on 2s or 3s with random phase
        hold_len = 2 if rng.random() < 0.65 else 3
        phase = int(rng.integers(hold_len))
        span = ((length - 1 + phase) // hold_len) * hold_len + 1
        if span <= n_frames:
            f = int(rng.integers(n_frames - span + 1))
            idx = f + ((np.arange(length) + phase) // hold_len) * hold_len
        else:
            f = int(rng.integers(n_frames - length + 1))
            idx = np.arange(f, f + length)
    else:
        # Mixed random frame holds (simulating irregular cadence / held cels)
        f = int(rng.integers(n_frames - length + 1))
        offsets = [0]
        for _ in range(length - 1):
            step = 0 if rng.random() < 0.4 else 1
            offsets.append(min(offsets[-1] + step, n_frames - 1 - f))
        idx = f + np.array(offsets)

    if rng.random() < 0.5:
        idx = idx[::-1]
    return idx


def _color_jitter_lut(rng):
    """Build a (3, 256) uint8 LUT for clip-consistent gamma, contrast, brightness, and mild channel tint."""
    gamma = float(rng.uniform(0.85, 1.15))
    contrast = float(rng.uniform(0.85, 1.15))
    brightness = float(rng.uniform(-0.06, 0.06))
    tint = rng.uniform(0.95, 1.05, size=3)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    base = np.power(x, gamma)
    # Pivot contrast around mid-grey 0.5
    vals = ((base - 0.5) * contrast + 0.5 + brightness)[None, :] * tint[:, None]
    return np.clip(np.rint(vals * 255.0), 0, 255).astype(np.uint8)


def random_sequences(segments, batch, length, rng, crop_h=CROP_H, crop_w=CROP_W, augment=True):
    """(batch, length, crop_h, crop_w, 3) clips with flips, cadence, reverse playback, and colour jitter."""
    sizes = np.array([max(1, len(s) - length + 1) for s in segments], dtype=np.float64)
    out = np.empty((batch, length, crop_h, crop_w, 3), np.uint8)
    for i in range(batch):
        frames = segments[int(rng.choice(len(segments), p=sizes / sizes.sum()))]
        seg_h, seg_w = frames.shape[1:3]
        idx = _sample_cadence_indices(len(frames), length, rng, augment)
        y = int(rng.integers(seg_h - crop_h + 1))
        x = int(rng.integers(seg_w - crop_w + 1))
        crop = np.array(frames[idx, y:y + crop_h, x:x + crop_w], copy=True)
        if augment:
            if rng.random() < 0.5:
                crop = crop[:, :, ::-1]
            if rng.random() < 0.5:
                crop = crop[:, ::-1, :]
            if rng.random() < 0.7:
                lut = _color_jitter_lut(rng)
                for c in range(3):
                    crop[..., c] = lut[c][crop[..., c]]
        out[i] = crop
    return out


def gaussian_kernel(sigma, device):
    radius = int(3 * sigma)
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def blur(images):
    """Separable Gaussian blur of (B, C, H, W) images."""
    c = images.shape[1]
    ky, kx = (gaussian_kernel(s, images.device) for s in BLUR_SIGMA)
    images = F.conv2d(F.pad(images, (0, 0, len(ky) // 2, len(ky) // 2), mode="replicate"),
                      ky.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(images, (len(kx) // 2, len(kx) // 2, 0, 0), mode="replicate"),
                    kx.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)


def sobel(images):
    """Horizontal and vertical gradients of the luma of (B, 3, H, W) images."""
    luma = (images * torch.tensor([0.299, 0.587, 0.114], device=images.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=images.device, dtype=torch.float32)
    kernels = torch.stack([kx, kx.T])[:, None]
    return F.conv2d(F.pad(luma, (1, 1, 1, 1), mode="replicate"), kernels)


def sobel_edge_map(rendered, source):
    """Per-pixel Sobel luma gradient L1 error of (B, H, W, 3) images in [0, 1], shape (B, H, W)."""
    r, s = rendered.permute(0, 3, 1, 2), source.permute(0, 3, 1, 2)
    with torch.no_grad():
        s_edges = sobel(s)
    return (sobel(r) - s_edges).abs().mean(1)


def oklab_charbonnier_map(rendered, source, eps=1e-6):
    """Per-pixel smooth Charbonnier Oklab Delta E of (B, H, W, 3) sRGB images in [0, 1], shape (B, H, W)."""
    with torch.no_grad():
        src_lab = srgb_to_oklab(source)
    diff = srgb_to_oklab(rendered) - src_lab
    return torch.sqrt((diff * diff).sum(-1) + eps)


def sharpness_map(rendered, source):
    """Per-pixel blurred squared error plus edge error of (B, H, W, 3) images in [0, 1], shape (B, H, W)."""
    r, s = rendered.permute(0, 3, 1, 2), source.permute(0, 3, 1, 2)
    blurred = ((blur(r) - blur(s)) ** 2).mean(1)
    edge = (sobel(r) - sobel(s)).abs().mean(1)
    return BLUR_WEIGHT * blurred + EDGE_WEIGHT * edge


@functools.cache
def perceptual_model(device):
    """LPIPS with VGG features; training truncates to slice1..3 so receptive field stays cell-local."""
    import lpips
    return lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(device).eval().requires_grad_(False)


def _vgg_slice13_feats(model, img_nchw):
    """Extract VGG16 slice1..3 features with LPIPS unit-norm scaling."""
    import lpips
    x = model.scaling_layer(img_nchw)
    h1 = model.net.slice1(x)
    h2 = model.net.slice2(h1)
    h3 = model.net.slice3(h2)
    return [lpips.normalize_tensor(h) for h in (h1, h2, h3)]


def _vgg_slice13_map(rendered, source, grad_rendered):
    """Cell-local VGG slice1..3 LPIPS spatial distance map (B, H, W) for [0, 1] NHWC images."""
    model = perceptual_model(str(rendered.device))
    r = rendered.permute(0, 3, 1, 2) * 2.0 - 1.0
    s = source.permute(0, 3, 1, 2) * 2.0 - 1.0
    hw = r.shape[2:]

    def _score_rendered(r_in, s_in):
        with torch.autocast(r_in.device.type, torch.float16, enabled=r_in.is_cuda):
            with torch.no_grad():
                feats_s = _vgg_slice13_feats(model, s_in)
            feats_r = _vgg_slice13_feats(model, r_in)
            total = None
            for k in range(3):
                diff = (feats_r[k].float() - feats_s[k].float()) ** 2
                layer_map = F.interpolate(model.lins[k](diff), size=hw, mode="bilinear", align_corners=False)[:, 0]
                total = layer_map if total is None else total + layer_map
            return total.float()

    if grad_rendered:
        return _score_rendered(r, s)

    with torch.no_grad():
        return _score_rendered(r, s)


@torch.no_grad()
def perceptual_map(rendered, source):
    """Cell-local VGG slice1..3 perceptual map (B, H, W) for RL rewards."""
    return _vgg_slice13_map(rendered, source, grad_rendered=False)


def perceptual_loss_map(rendered, source):
    """Differentiable cell-local VGG slice1..3 perceptual map (B, H, W) for pathwise colour training."""
    return _vgg_slice13_map(rendered, source, grad_rendered=True)


def pathwise_colour_loss(rendered, source, args):
    """Differentiable Oklab Charbonnier + Sobel edge + optional VGG slice1..3 perceptual loss."""
    oklab_w = getattr(args, "oklab_weight", OKLAB_WEIGHT)
    edge_w = getattr(args, "edge_weight", EDGE_WEIGHT)
    perc_w = getattr(args, "perceptual_weight", 0.0)

    def _compute(r_in):
        loss_map = r_in.new_zeros(r_in.shape[:3])
        if oklab_w:
            loss_map = loss_map + oklab_w * oklab_charbonnier_map(r_in, source)
        if edge_w:
            loss_map = loss_map + edge_w * sobel_edge_map(r_in, source)
        if perc_w:
            loss_map = loss_map + perc_w * _vgg_slice13_map(r_in, source, grad_rendered=False if not r_in.requires_grad else True)
        return loss_map.mean()

    if rendered.requires_grad:
        return torch.utils.checkpoint.checkpoint(_compute, rendered, use_reentrant=False)
    return _compute(rendered)


def sharpness_loss(rendered, source):
    """(B, H, W, 3) images in [0, 1] -> scalar loss."""
    return sharpness_map(rendered, source).mean()


def cell_mean(pixel_map):
    """(B, H, W) map -> (B, rows, cols) mean over each cell."""
    b, h, w = pixel_map.shape
    return pixel_map.reshape(b, h // CELL_H, CELL_H, w // CELL_W, CELL_W).mean((2, 4))


def cell_change(prev, cur):
    """Mean absolute change per cell of (B, H, W, 3) images, shape (B, rows, cols)."""
    return to_blocks((cur - prev).abs()).mean((3, 4))


def pop_penalty(prev_src, src, prev_shown, shown):
    """Mean rendered change on cells whose source moved less than a visible amount."""
    calm = (cell_change(prev_src, src) < VISIBLE_CHANGE / 255).float()
    return (calm * cell_change(prev_shown, shown)).sum() / calm.sum().clamp(min=1)


def draw_chosen(glyph, fg_chosen, bg_chosen, masks):
    """Render chosen glyph (B, R, C) and its colours (B, R, C, 3) cleanly via masks (G, 72) -> (B, H, W, 3)."""
    m = masks[glyph][..., None]
    blocks = m * fg_chosen[..., None, :] + (1.0 - m) * bg_chosen[..., None, :]
    return from_blocks(blocks)


def chosen_levels(glyph, fg, bg):
    """The sampled glyph's fg and bg (B, rows, cols, G, 3) as 0-255 levels (B, rows, cols, 3), rounded as rendered."""
    index = glyph[..., None, None].expand(*glyph.shape, 1, 3)
    return tuple((c.detach().gather(3, index)[..., 0, :] * 255).round().clamp(0, 255) for c in (fg, bg))


@functools.cache
def _glyph_cost_tables(device_str):
    dev = torch.device(device_str)
    comp = torch.as_tensor(np.asarray(GLYPH_COMP), device=dev, dtype=torch.int64)
    shows = torch.as_tensor(np.asarray(GLYPH_SHOWS), device=dev, dtype=torch.int64)
    utf8_len = torch.tensor(GLYPH_BYTE_LEN, device=dev, dtype=torch.float32)
    return comp, shows, utf8_len


def own_cell_update_cost(glyph, fg_u8, bg_u8, prev_glyph, prev_fg_u8, prev_bg_u8, tolerance=RATE_TOLERANCE):
    """Cell-local marginal ANSI byte cost for updating each cell (no neighbor cursor-move externalities)."""
    comp, shows, utf8_len = _glyph_cost_tables(str(glyph.device))
    fg_diff = (fg_u8 - prev_fg_u8).abs().amax(-1) <= tolerance
    bg_diff = (bg_u8 - prev_bg_u8).abs().amax(-1) <= tolerance

    s0 = shows[glyph]
    need_fg0 = (s0 & 1) != 0
    need_bg0 = (s0 & 2) != 0
    same0 = (glyph == prev_glyph) & (~need_fg0 | fg_diff) & (~need_bg0 | bg_diff)

    comp_g = comp[glyph]
    has_comp = comp_g >= 0
    fg_swap = (fg_u8 - prev_bg_u8).abs().amax(-1) <= tolerance
    bg_swap = (bg_u8 - prev_fg_u8).abs().amax(-1) <= tolerance
    same1 = has_comp & (comp_g == prev_glyph) & (~need_fg0 | fg_swap) & (~need_bg0 | bg_swap)

    unchanged = same0 | same1
    send_fg = need_fg0 & ~fg_diff
    send_bg = need_bg0 & ~bg_diff
    cost = utf8_len[glyph] + send_fg.float() * 18.0 + send_bg.float() * 18.0
    return torch.where(unchanged, torch.zeros_like(cost), cost)


def encoded_cell_bytes(glyph, fg, bg, prev_glyph, prev_fg, prev_bg, tolerance=RATE_TOLERANCE):
    """Bytes per cell (B, rows, cols) that the C diff encoder sends to turn screens showing prev_* into glyph, fg,
    bg (0-255 levels), and the glyph, fg and bg each screen then shows (it may hold a complement glyph)."""
    counts, shown_glyph, shown_fg, shown_bg = [], [], [], []
    for g, f, b, pg, pf, pb in zip(*(t.cpu().numpy() for t in (glyph, fg, bg, prev_glyph, prev_fg, prev_bg))):
        # The real encoder, not a model of it: its colour snapping along gradients is what a GPU estimate missed.
        writer = DiffWriter(-1, *g.shape, tolerance=tolerance)
        writer.prev = c_arrays(Cells(pg, pf.astype(np.uint8), pb.astype(np.uint8)), g.shape)
        cell_bytes = np.zeros(g.shape, np.int32)
        writer.encode(Cells(g, f.astype(np.uint8), b.astype(np.uint8)), cell_bytes)
        counts.append(cell_bytes)
        shown_glyph.append(writer.prev[0])
        shown_fg.append(writer.prev[1])
        shown_bg.append(writer.prev[2])

    def to_device(arrays, dtype=torch.float32):
        return torch.from_numpy(np.stack(arrays)).to(glyph.device, dtype)

    return to_device(counts), to_device(shown_glyph, torch.int64), to_device(shown_fg), to_device(shown_bg)


def tau_at(step, steps):
    return 1.0 * (0.3 / 1.0) ** (step / max(steps, 1))


def straight_through(logits, tau, noise):
    """One-hot glyph weights forward, softmax gradients backward; noise scales the Gumbel perturbation."""
    gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-10, 1 - 1e-10)))
    perturbed = logits + noise * gumbel
    soft = torch.softmax(perturbed / tau, -1)
    hard = F.one_hot(perturbed.argmax(-1), logits.shape[-1]).float()
    return hard - soft.detach() + soft


def straight_through_loss(net, seq, masks, args, tau):
    """Pathwise colour + sharpness + pop losses with glyphs trained through straight-through gradients."""
    is_v2 = getattr(net, "version", 1) >= 2
    prev_shown, prev_glyph, state = seq[:, 0], None, None
    age = torch.zeros(seq.shape[0], seq.shape[2] // CELL_H, seq.shape[3] // CELL_W,
                      device=seq.device, dtype=torch.float32)
    loss = seq.new_zeros(())
    for t in range(args.unroll):
        prev_src = seq[:, max(t - 1, 0)]
        prev_shown_in = prev_shown.detach()
        if is_v2:
            out = net.forward_step(seq[:, t], prev_src, prev_shown_in, state=state, prev_glyph=prev_glyph, age=age)
            base, keep = out["base"], out["keep"]
            state = out["next_state"]
        else:
            base, keep, _, fg, bg = net(seq[:, t], prev_src, prev_shown_in)
        weights = straight_through(with_keep(base, keep, prev_glyph), tau, args.noise)
        glyph = weights.detach().argmax(-1)
        if is_v2:
            idx = glyph[..., None, None].expand(*glyph.shape, 1, 3)
            fg_c, bg_c = net.refine_colours(
                out["hidden"],
                out["fg_lab"].gather(3, idx)[..., 0, :],
                out["bg_lab"].gather(3, idx)[..., 0, :],
            )
            fg_all = oklab_to_srgb(out["fg_lab"]).clamp(0.0, 1.0).detach()
            bg_all = oklab_to_srgb(out["bg_lab"]).clamp(0.0, 1.0).detach()
            shown_glyph = draw(weights, fg_all, bg_all, masks)
            shown_colour = draw_chosen(glyph, fg_c, bg_c, masks)
            shown = shown_glyph + (shown_colour - shown_colour.detach())
        else:
            shown = draw(weights, fg, bg, masks)
        loss = loss + pathwise_colour_loss(shown, seq[:, t], args) / args.unroll
        if t > 0:
            loss = loss + args.pop_weight * pop_penalty(prev_src, seq[:, t], prev_shown_in, shown) / max(args.unroll - 1, 1)
        prev_shown, prev_glyph = shown, glyph
    return loss


def discounted_returns(rewards, gamma):
    """(T, ...) per-step rewards -> (T, ...) returns, each step also credited with discounted later rewards."""
    returns, running = torch.empty_like(rewards), torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def group_advantages(returns, group):
    """(T, B*G, rows, cols) returns -> unbiased RLOO advantages (R_i - mean_{j!=i} R_j) with robust std floor."""
    grouped = returns.reshape(returns.shape[0], -1, group, *returns.shape[2:])
    if group > 1:
        loo_mean = (grouped.sum(2, keepdim=True) - grouped) / (group - 1)
        advantages = (grouped - loo_mean).reshape(returns.shape)
    else:
        advantages = torch.zeros_like(returns)
    return advantages / advantages.std().clamp(min=0.05)


def grpo_loss(net, seq, masks, args, ref_net=None):
    """RLOO policy-gradient loss on sampled glyphs, exact counterfactual hold loss, frozen --init KL anchor,
    and pathwise perceptual/Oklab/Sobel loss through chosen-glyph colour refinement."""
    is_v2 = getattr(net, "version", 1) >= 2
    batch_size = seq.shape[0]
    seq_base = seq
    seq = seq.repeat_interleave(args.group, 0)
    rows, cols = seq.shape[2] // CELL_H, seq.shape[3] // CELL_W
    prev_shown, prev_glyph, state, ref_state = seq[:, 0], None, None, None
    age = torch.zeros(seq.shape[0], rows, cols, device=seq.device, dtype=torch.float32)
    b_idx = torch.arange(seq.shape[0], device=seq.device)[:, None, None] // args.group
    r_idx = torch.arange(rows, device=seq.device)[None, :, None]
    c_idx = torch.arange(cols, device=seq.device)[None, None, :]

    colour_loss = seq.new_zeros(())
    hold_loss = seq.new_zeros(())
    kl = seq.new_zeros(())
    entropy_sum = seq.new_zeros(())
    log_probs, rewards = [], []
    byte_total = 0.0
    screen = None

    entropy_w = getattr(args, "entropy", 0.0)
    has_colour_loss = (
        getattr(args, "oklab_weight", OKLAB_WEIGHT) != 0
        or getattr(args, "edge_weight", EDGE_WEIGHT) != 0
        or getattr(args, "perceptual_weight", 0.0) != 0
    )

    for t in range(args.unroll):
        prev_src = seq[:, max(t - 1, 0)]
        prev_shown_in = prev_shown.detach()
        state_in = state.detach() if state is not None else None

        if is_v2:
            with torch.no_grad():
                blocks_lab = srgb_to_oklab(to_blocks(seq_base[:, t]))
                fg_lab_b, bg_lab_b, errors_b = glyph_solve(blocks_lab, masks)
                rel_b = relative_errors(errors_b)
                errors_oklab = errors_b.repeat_interleave(args.group, 0)
                relative = rel_b.repeat_interleave(args.group, 0)
            if torch.is_grad_enabled() and seq.is_cuda:
                def _run_features(cur_in, prev_in, shown_in, errs_in, rel_in, age_in, st_in=state_in, pg_in=prev_glyph):
                    with torch.autocast("cuda", torch.bfloat16):
                        h, ns = net.forward_features(
                            cur_in, prev_in, shown_in, errs_in, rel_in,
                            state=st_in, prev_glyph=pg_in, age=age_in,
                        )
                    return h.float(), ns.float()
                hidden, next_state = torch.utils.checkpoint.checkpoint(
                    _run_features, seq[:, t], prev_src, prev_shown_in, errors_oklab, relative, age,
                    use_reentrant=False,
                )
            else:
                hidden, next_state = net.forward_features(
                    seq[:, t], prev_src, prev_shown_in, errors_oklab, relative,
                    state=state_in, prev_glyph=prev_glyph, age=age,
                )
            base, keep, hold = net.forward_heads(hidden, relative)
        else:
            base, keep, hold, fg, bg = net(seq[:, t], prev_src, prev_shown_in)
            next_state = None

        policy = torch.distributions.Categorical(logits=with_keep(base, keep, prev_glyph))
        if ref_net is not None:
            with torch.no_grad():
                if getattr(ref_net, "version", 1) >= 2:
                    ref_hidden, ref_state = ref_net.forward_features(
                        seq[:, t], prev_src, prev_shown_in, errors_oklab, relative,
                        state=ref_state, prev_glyph=prev_glyph, age=age,
                    )
                    ref_logits, _, _ = ref_net.forward_heads(ref_hidden, relative)
                else:
                    ref_logits = ref_net(seq[:, t], prev_src, prev_shown_in)[0]
        elif is_v2:
            ref_logits = -PRIOR_SCALE * relative
        else:
            ref_logits = reference_logits(seq[:, t], masks=masks)

        log_p = F.log_softmax(base, dim=-1)
        log_q = F.log_softmax(ref_logits, dim=-1)
        kl = kl + (log_p.exp() * (log_p - log_q)).sum(-1).mean() / args.unroll

        glyph = policy.sample()
        log_prob = policy.log_prob(glyph)
        if entropy_w:
            entropy_sum = entropy_sum + policy.entropy().mean() / args.unroll

        if is_v2:
            fg_lab_c = fg_lab_b[b_idx, r_idx, c_idx, glyph]
            bg_lab_c = bg_lab_b[b_idx, r_idx, c_idx, glyph]
            fg_c, bg_c = net.refine_colours(hidden, fg_lab_c, bg_lab_c)
        else:
            idx = glyph[..., None, None].expand(*glyph.shape, 1, 3)
            fg_c = fg.gather(3, idx)[..., 0, :]
            bg_c = bg.gather(3, idx)[..., 0, :]

        shown_colour = draw_chosen(glyph.detach(), fg_c, bg_c, masks)
        if has_colour_loss:
            colour_loss = colour_loss + pathwise_colour_loss(shown_colour, seq[:, t], args) / args.unroll

        fg_u8 = (fg_c.detach() * 255.0).round().clamp(0, 255)
        bg_u8 = (bg_c.detach() * 255.0).round().clamp(0, 255)
        shown_update = shown_colour.detach()
        sharp_update = cell_mean(sharpness_map(shown_update, seq[:, t]))
        lp_update = cell_mean(perceptual_map(shown_update, seq[:, t])) if args.perceptual_reward else None

        if args.hold and t > 0:
            sharp_hold = cell_mean(sharpness_map(prev_shown_in, seq[:, t]))
            r_hold = -sharp_hold
            r_update = -sharp_update
            if args.perceptual_reward:
                lp_hold = cell_mean(perceptual_map(prev_shown_in, seq[:, t]))
                r_hold = r_hold - args.perceptual_reward * lp_hold
                r_update = r_update - args.perceptual_reward * lp_update
            calm = cell_change(prev_src, seq[:, t]) < VISIBLE_CHANGE / 255
            popped_update = (calm & (cell_change(prev_shown_in, shown_update) > VISIBLE_CHANGE / 255)).float()
            r_update = r_update - args.pop_reward * popped_update
            if args.rate_reward:
                own_bytes = own_cell_update_cost(glyph, fg_u8, bg_u8, *screen, tolerance=RATE_TOLERANCE)
                r_update = r_update - args.rate_reward * own_bytes / FULL_COLOUR_CODE_BYTES
            adv_hold = (r_hold - r_update).detach()
            target_hold = (adv_hold > 0).float()
            weight_hold = (adv_hold.abs() / 0.05).clamp(max=5.0)
            hold_bce = F.binary_cross_entropy_with_logits(hold, target_hold, reduction="none")
            hold_loss = hold_loss + (weight_hold * hold_bce).mean() / max(args.unroll - 1, 1)

            hold_policy = torch.distributions.Bernoulli(logits=hold)
            skip = hold_policy.sample()
            if entropy_w:
                entropy_sum = entropy_sum + 0.1 * hold_policy.entropy().mean() / max(args.unroll - 1, 1)
            skip_bool = skip > 0
            pixel_skip = skip_bool.repeat_interleave(CELL_H, 1).repeat_interleave(CELL_W, 2)[..., None]
            shown = torch.where(pixel_skip, prev_shown_in, shown_colour)
            # Only non-held cells chose a new glyph on screen.
            log_prob = (1.0 - skip) * log_prob
            glyph_eff = torch.where(skip_bool, prev_glyph, glyph)
            age_next = torch.where(skip_bool, age + 1.0, torch.zeros_like(age))
            sharpness = torch.where(skip_bool, sharp_hold, sharp_update)
            lp_cell = torch.where(skip_bool, lp_hold, lp_update) if args.perceptual_reward else None
        else:
            shown = shown_colour
            glyph_eff = glyph
            skip_bool = torch.zeros_like(glyph, dtype=torch.bool)
            age_next = torch.zeros_like(age)
            sharpness = sharp_update
            lp_cell = lp_update

        shown_det = shown.detach()
        reward = -sharpness
        if args.perceptual_reward:
            reward = reward - args.perceptual_reward * lp_cell
        if t > 0:
            calm = cell_change(prev_src, seq[:, t]) < VISIBLE_CHANGE / 255
            popped = calm & (cell_change(prev_shown_in, shown_det) > VISIBLE_CHANGE / 255)
            reward = reward - args.pop_reward * popped.float()
            if args.pop_weight:
                pops = pop_penalty(prev_src, seq[:, t], prev_shown_in, shown_colour)
                colour_loss = colour_loss + args.pop_weight * pops / max(args.unroll - 1, 1)
        if args.rate_reward:
            screen_now = (glyph_eff, fg_u8, bg_u8)
            if args.hold and t > 0:
                screen_now = tuple(
                    torch.where(skip_bool[..., None] if now.dim() == 4 else skip_bool, old, now)
                    for now, old in zip(screen_now, screen)
                )
            if t > 0:
                sent_bytes, *screen_now = encoded_cell_bytes(*screen_now, *screen)
                reward = reward - args.rate_reward * sent_bytes / FULL_COLOUR_CODE_BYTES
                byte_total += sent_bytes.float().mean().item() / max(args.unroll - 1, 1)
            screen = screen_now

        log_probs.append(log_prob)
        rewards.append(reward)
        prev_shown = shown_det
        prev_glyph = glyph_eff
        state = next_state.detach() if next_state is not None else None
        age = age_next

    advantages = group_advantages(discounted_returns(torch.stack(rewards), args.gamma), args.group)
    pg_loss = -(advantages * torch.stack(log_probs)).mean()
    total_loss = pg_loss + args.kl * kl - entropy_w * entropy_sum + colour_loss + hold_loss
    return total_loss, byte_total


def dual_step(rate, sent, budget, step_size):
    """Lagrange multiplier update for a byte budget: multiplicative and bounded per step."""
    return rate * math.exp(step_size * max(-1.0, min(1.0, (sent - budget) / budget)))


def build_optimizer(net, lr, weight_decay=0.01):
    """AdamW with weight_decay on >=2D weights and 0.0 on biases, norms, LayerScale, and prior_scale."""
    decay, no_decay = [], []
    for param in net.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)


def build_scheduler(opt, steps, warmup_frac=0.05):
    """Linear warmup for warmup_frac of steps followed by cosine annealing to zero."""
    warmup = max(1, int(round(warmup_frac * steps))) if steps > 1 and warmup_frac > 0 else 0

    def lr_lambda(step):
        if warmup > 0 and step < warmup:
            return max(1e-3, (step + 1) / warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def exact_oklab_cells(image, device="cuda"):
    """Exact per-cell Oklab solver baseline using fractional ALPHA_MASKS."""
    with torch.no_grad():
        blocks = to_blocks(to_tensor(image[None], device))
        masks = glyph_masks(device, alpha=True)
        fg_srgb, bg_srgb, errors, _, _ = glyph_solve_oklab(blocks, masks)
        glyph = errors.argmin(-1)
        idx = glyph[..., None, None].expand(*glyph.shape, 1, 3)
        fg = to_uint8((fg_srgb.gather(3, idx)[0, :, :, 0] * 255.0).cpu().numpy())
        bg = to_uint8((bg_srgb.gather(3, idx)[0, :, :, 0] * 255.0).cpu().numpy())
        return Cells(glyph[0].cpu().numpy(), fg, bg)


@functools.cache
def alex_lpips(device):
    """The harness's perceptual metric (AlexNet LPIPS), for validation only; training uses truncated VGG."""
    return Lpips(device)


class Tally:
    """Running perceptual, structural, and temporal regime metrics for one renderer on validation clips."""

    def __init__(self):
        self.loss, self.lpips, self.oklab_de, self.ssim, self.frames = 0.0, 0.0, 0.0, 0.0, 0
        self.edges = np.zeros(4)
        self.regime = {
            "static_out_change": 0.0,
            "static_cells": 0,
            "subtle_pops": 0,
            "subtle_cells": 0,
            "fast_error": 0.0,
            "fast_cells": 0,
        }

    def add(self, source, out, prev_source, prev_out, device):
        no_ignore = np.zeros(source.shape[:2], bool)
        out_t, src_t = to_tensor(out[None], device), to_tensor(source[None], device)
        self.loss += sharpness_loss(out_t, src_t).item()
        self.lpips += alex_lpips(device)(source, out)
        # GPU Oklab Delta E matches CPU oklab_delta_e within 1e-6 and runs ~200x faster during validation.
        self.oklab_de += (srgb_to_oklab(out_t) - srgb_to_oklab(src_t)).pow(2).sum(-1).sqrt().mean().item()
        self.ssim += ssim(source, out, no_ignore)
        self.frames += 1
        self.edges += edge_counts(source, out, no_ignore)
        if prev_source is not None:
            rec = temporal_regime_sums(prev_source, source, prev_out, out, no_ignore)
            for key in self.regime:
                self.regime[key] += rec[key]

    def summary(self):
        n = max(self.frames, 1)
        return {
            "loss": round(self.loss / n, 5),
            "oklab_de": round(self.oklab_de / n, 5),
            "ssim": round(self.ssim / n, 4),
            "lpips": round(self.lpips / n, 4),
            "edge_f1": round(float(edge_f1(self.edges)), 4),
            "pop_pct": round(100.0 * self.regime["subtle_pops"] / max(self.regime["subtle_cells"], 1), 3),
            "static_drift": round(self.regime["static_out_change"] / max(self.regime["static_cells"], 1), 4),
            "fast_error": round(self.regime["fast_error"] / max(self.regime["fast_cells"], 1), 4),
        }


def _make_ema_renderer(device="cuda"):
    for attr in ("EmaExactRenderer", "ema_exact_cells"):
        entry = getattr(baselines, attr, None)
        if entry is not None:
            return entry(device=device) if isinstance(entry, type) else entry
    return None


@torch.no_grad()
def validate(net, clips, device, baseline_cache=None):
    """Score net on both t=0 raw cells and t=2 on-screen encoded cells, alongside Oklab exact,
    hysteresis, and ema_exact (computed once and reused when baseline_cache is a dict)."""
    net.eval()
    has_ema = any(hasattr(baselines, attr) for attr in ("EmaExactRenderer", "ema_exact_cells"))
    base_names = ["exact", "hysteresis"] + (["ema_exact"] if has_ema else [])
    run_baselines = baseline_cache is None or not all(k in baseline_cache for k in base_names)
    names = ["net", "net_t2"] + (base_names if run_baselines else [])
    tallies = {name: Tally() for name in names}
    keep_sum, held, skipped, cells, sent_bytes = 0.0, 0, 0, 0, 0

    for clip in clips:
        net_r = NetRenderer(net)
        renderers = {"net": net_r}
        if run_baselines:
            renderers["exact"] = lambda f: exact_oklab_cells(f, device=device)
            renderers["hysteresis"] = HysteresisRenderer(HYSTERESIS_TOL, device=device)
            if has_ema:
                renderers["ema_exact"] = _make_ema_renderer(device=device)

        prev = {name: None for name in names}
        screen = None
        for i, frame in enumerate(clip):
            frame_cells = net_r(frame)
            out_raw = render(frame_cells)
            tallies["net"].add(frame, out_raw, clip[i - 1] if i else None, prev["net"], device)
            prev["net"] = out_raw

            text, screen = to_ansi_diff_bytes(frame_cells, screen, tolerance=RATE_TOLERANCE)
            sent_bytes += len(text) if i else 0
            out_t2 = render(screen)
            tallies["net_t2"].add(frame, out_t2, clip[i - 1] if i else None, prev["net_t2"], device)
            prev["net_t2"] = out_t2

            for base_name in names[2:]:
                base_out = render(renderers[base_name](frame))
                tallies[base_name].add(frame, base_out, clip[i - 1] if i else None, prev[base_name], device)
                prev[base_name] = base_out

        keep_sum += net_r.keep_sum
        held += net_r.held
        skipped += net_r.skipped
        cells += net_r.cells

    net.train()
    summary = {name: t.summary() for name, t in tallies.items()}
    if run_baselines and baseline_cache is not None:
        for base_name in base_names:
            baseline_cache[base_name] = summary[base_name]
    elif not run_baselines:
        for base_name in base_names:
            summary[base_name] = baseline_cache[base_name]
    rate_stats = dict(
        keep_mean=round(keep_sum / max(cells, 1), 4),
        held_pct=round(100.0 * held / max(cells, 1), 2),
        skipped_pct=round(100.0 * skipped / max(cells, 1), 2),
        bytes_per_cell=round(sent_bytes / max(cells, 1), 3),
    )
    summary["net"].update(rate_stats)
    summary["net_t2"].update(rate_stats)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--pop-weight", type=float, default=1.0)
    parser.add_argument("--oklab-weight", type=float, default=OKLAB_WEIGHT)
    parser.add_argument("--edge-weight", type=float, default=EDGE_WEIGHT)
    parser.add_argument("--perceptual-weight", type=float, default=1.0,
                        help="pathwise VGG slice1..3 perceptual loss weight through colour refinement")
    parser.add_argument("--unroll", type=int, default=8, help="frames the net renders in sequence per sample")
    parser.add_argument("--crop-h", type=int, default=CROP_H, help="training crop height (multiple of 12)")
    parser.add_argument("--crop-w", type=int, default=CROP_W, help="training crop width (multiple of 6)")
    parser.add_argument("--noise", type=float, default=1.0, help="Gumbel noise scale; 0 is plain straight-through")
    parser.add_argument("--group", type=int, default=0,
                        help="glyph rollouts per sequence for RLOO GRPO; 0 = straight-through")
    parser.add_argument("--seed", type=int, default=0, help="seeds both the net's init and the data sampling")
    parser.add_argument("--width", type=int, default=64, help="GlyphNet channels")
    parser.add_argument("--depth", type=int, default=4, help="GlyphNet ConvNeXt blocks")
    parser.add_argument("--perceptual-reward", type=float, default=0.0,
                        help="GRPO reward lost per unit of cell-local VGG slice1..3 LPIPS")
    parser.add_argument("--pop-reward", type=float, default=0.05, help="GRPO reward lost per visible pop")
    parser.add_argument("--gamma", type=float, default=0.5, help="GRPO discount on later rewards")
    parser.add_argument("--rate-reward", type=float, default=0.0,
                        help="GRPO reward lost per 36 estimated bytes sent (one full colour code)")
    parser.add_argument("--kl", type=float, default=0.0, help="GRPO penalty on KL from reference policy")
    parser.add_argument("--entropy", type=float, default=0.01, help="entropy bonus preventing absorbing freezes")
    parser.add_argument("--init", type=Path, help="start from this checkpoint and freeze it as the KL anchor")
    parser.add_argument("--hold", action="store_true", help="learn a per-cell hold (skip) action via counterfactual BCE")
    parser.add_argument("--byte-budget", type=float,
                        help="target bytes per cell; --rate-reward starts EMA-damped dual ascent")
    parser.add_argument("--dual-step", type=float, default=0.01, help="largest log-change of the rate per update")
    parser.add_argument("--dual-every", type=int, default=10, help="steps between EMA dual updates")
    parser.add_argument("--dual-ema", type=float, default=0.9, help="EMA smoothing factor for sent bytes")
    parser.add_argument("--hold-bias", type=float,
                        help="start the hold head at this bias (logit) after loading, so training explores holding")
    parser.add_argument("--no-augment", action="store_true", help="disable V-flip, colour jitter, cadence, reverse")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="skip scoring static exact/hysteresis/ema_exact baselines inside validate()")
    parser.add_argument("--val-every", type=int, default=1000, help="validation checkpoint interval")
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_segments, val_frames = split(load_frames())
    starts = np.linspace(0, len(val_frames) - VAL_CLIP_FRAMES, VAL_CLIPS).astype(int)
    val_clips = [val_frames[s:s + VAL_CLIP_FRAMES] for s in starts]

    net = GlyphNet(args.width, args.depth).to(device)
    ref_net = None
    if args.init:
        load_into(net, args.init, device)
        ref_net = copy.deepcopy(net).eval().requires_grad_(False)
    if args.hold_bias is not None:
        torch.nn.init.constant_(net.hold_head.bias, args.hold_bias)

    masks = glyph_masks(device)
    opt = build_optimizer(net, lr=args.lr, weight_decay=args.weight_decay)
    sched = build_scheduler(opt, args.steps, warmup_frac=args.warmup_frac)
    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    train_bytes = None
    ema_bytes = None
    baseline_cache = {"exact": {}, "hysteresis": {}, "ema_exact": {}} if args.skip_baselines else {}
    import time as _time
    t_mark = _time.perf_counter()

    for step in range(args.steps + 1):
        if step % args.val_every == 0 or step == args.steps:
            entry = {"step": step, "rate_reward": args.rate_reward, "train_bytes_per_cell": train_bytes,
                     **validate(net, val_clips, device, baseline_cache=baseline_cache)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            torch.save(net.state_dict(), args.out / f"net_{step}.pt")
            (args.out / "log.json").write_text(json.dumps(log, indent=2))
            t_mark = _time.perf_counter()
        if step == args.steps:
            break

        seq = to_tensor(
            random_sequences(
                train_segments, args.batch, args.unroll, rng,
                crop_h=args.crop_h, crop_w=args.crop_w, augment=not args.no_augment,
            ),
            device,
        )
        if args.group:
            loss, train_bytes = grpo_loss(net, seq, masks, args, ref_net=ref_net)
            if args.byte_budget:
                ema_bytes = train_bytes if ema_bytes is None else (
                    args.dual_ema * ema_bytes + (1.0 - args.dual_ema) * train_bytes
                )
                if (step + 1) % max(1, args.dual_every) == 0:
                    args.rate_reward = max(
                        1e-4, min(10.0, dual_step(args.rate_reward, ema_bytes, args.byte_budget, args.dual_step))
                    )
        else:
            loss = straight_through_loss(net, seq, masks, args, tau_at(step, args.steps))

        opt.zero_grad()
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        if (step + 1) % 200 == 0:
            dt = _time.perf_counter() - t_mark
            print(f"# step {step + 1}/{args.steps} loss={loss.item():.4f} rate={args.rate_reward:.4f} "
                  f"lr={sched.get_last_lr()[0]:.2e} ({200 / max(dt, 1e-6):.2f} step/s)", flush=True)
            t_mark = _time.perf_counter()

    (args.out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
