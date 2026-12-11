"""Glyph network v2: 2D strided pixel encoder, ConvNeXt + ConvGRU backbone, mask-aware glyph head, and Oklab colour refinement."""

import math

import numpy as np
import torch
from torch import nn

from aniterm.cells import Cells, render, to_uint8
from aniterm.glyphs import ALPHA_MASKS, CELL_H, CELL_W, MASKS
from aniterm.oklab import oklab_to_srgb, srgb_to_oklab
from aniterm.soft_render import glyph_colours, glyph_errors, glyph_masks, glyph_solve, glyph_solve_oklab, to_blocks

N_GLYPHS = len(MASKS)
CELL_PIXELS = 3 * CELL_H * CELL_W
COLOUR_RANGE = 32 / 255  # legacy v1 sRGB shift range

PRIOR_SCALE = 4.0  # initial logit gap per unit of relative error
KEEP_INIT = -4.0  # legacy v1 keep-head bias
KEEP_INIT_V2 = -2.0  # v2 bounded keep-head bias
KEEP_MAX = 6.0  # upper bound on v2 keep bonus: KEEP_MAX * sigmoid(...)
HOLD_INIT = -4.0  # hold-head bias: sigmoid(-4) is about 0.018
OKLAB_DL_MAX = 0.08
OKLAB_DAB_MAX = 0.05
OKLAB_DL_MAX_V3 = 0.09
OKLAB_DAB_MAX_V3 = 0.055


def with_keep(base, keep, prev_glyph):
    """Policy logits: base logits plus each cell's keep bonus on the glyph it showed last frame."""
    if prev_glyph is None:
        return base
    # Only the kept glyph's logit changes, as in the CUDA pick kernel; this also stays exact for a non-finite keep.
    return base.scatter_add(-1, prev_glyph[..., None], keep[..., None])


def relative_errors(errors):
    """Glyph errors measured from the cell's best, in units of the cell's RMSE spread."""
    rmse = errors.clamp(min=0).sqrt()
    return (rmse - rmse.amin(-1, keepdim=True)) / (rmse.std(-1, keepdim=True) + 1e-3)


def relative_errors_v1(errors):
    """Legacy squared-MSE relative errors used by GlyphNetV1."""
    return (errors - errors.amin(-1, keepdim=True)) / (errors.std(-1, keepdim=True) + 1e-4)


def reference_logits(images, masks=None):
    """Logits of the untrained exact Oklab solver's preference, used as the RL anchor when training from scratch."""
    if masks is None:
        masks = glyph_masks(images.device)
    _, _, errors, _, _ = glyph_solve_oklab(to_blocks(images), masks)
    return -PRIOR_SCALE * relative_errors(errors)


def reference_logits_v1(images):
    """Legacy sRGB MSE reference logits for GlyphNetV1."""
    masks = glyph_masks(images.device, alpha=False)
    return -PRIOR_SCALE * relative_errors_v1(glyph_errors(to_blocks(images), masks))


class Residual(nn.Module):
    """Legacy v1 3x3 ReLU residual block."""

    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return torch.relu(x + self.body(x))


class GlyphNetV1(nn.Module):
    """Legacy v1 GlyphNet kept for loading existing v1 checkpoints (e.g. keep2_r0.1_kl0.5/net_6000.pt)."""

    version = 1

    def __init__(self, width=96, depth=6, n_glyphs=N_GLYPHS):
        super().__init__()
        self.version = 1
        self.width = width
        self.depth = depth
        self.n_glyphs = n_glyphs
        self.stem = nn.Conv2d(3 * CELL_PIXELS + n_glyphs, width, 1)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(depth)])
        self.glyph_head = nn.Conv2d(width, n_glyphs, 1)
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
        masks = glyph_masks(images.device, alpha=False)[:self.n_glyphs]
        blocks = to_blocks(images)
        fg, bg = glyph_colours(blocks, masks)
        relative = relative_errors_v1(glyph_errors(blocks, masks))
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


class ConvNeXtBlock(nn.Module):
    """Pre-norm depthwise-separable ConvNeXt block with 1D LayerScale gamma."""

    def __init__(self, width):
        super().__init__()
        num_groups = 8 if width % 8 == 0 else math.gcd(8, width)
        self.dw = nn.Conv2d(width, width, 5, padding=2, padding_mode="replicate", groups=width)
        self.norm = nn.GroupNorm(num_groups, width)
        self.pw1 = nn.Conv2d(width, 2 * width, 1)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv2d(2 * width, width, 1)
        self.gamma = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        y = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + self.gamma.view(1, -1, 1, 1) * y


class ConvGRUCell(nn.Module):
    """3x3 ConvGRU cell updating the per-cell recurrent latent state."""

    def __init__(self, width):
        super().__init__()
        self.gates = nn.Conv2d(2 * width, 2 * width, 3, padding=1, padding_mode="replicate")
        self.cand = nn.Conv2d(2 * width, width, 3, padding=1, padding_mode="replicate")

    def forward(self, x, state=None):
        if state is None:
            state = torch.zeros_like(x)
        z, r = torch.sigmoid(self.gates(torch.cat([x, state], dim=1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * state], dim=1)))
        return (1.0 - z) * state + z * n


def _init_head(conv, std=0.01, bias=0.0):
    nn.init.normal_(conv.weight, mean=0.0, std=std)
    if conv.bias is not None:
        nn.init.constant_(conv.bias, bias)


class GlyphNet(nn.Module):
    """GlyphNet v2: Oklab single-pass solver, 2D strided pixel encoder, ConvNeXt + ConvGRU backbone,
    mask-basis factorized glyph head, bounded keep bonus, and chosen-glyph Oklab colour refinement."""

    version = 2

    def __init__(self, width=64, depth=4, n_glyphs=N_GLYPHS):
        super().__init__()
        self.version = 2
        self.width = width
        self.depth = depth
        self.n_glyphs = n_glyphs

        masks_t = torch.from_numpy(ALPHA_MASKS[:n_glyphs].reshape(n_glyphs, -1)).to(torch.float32)
        self.register_buffer("masks", masks_t)
        u, _, _ = torch.linalg.svd(masks_t, full_matrices=False)
        basis_dim = min(16, u.shape[1])
        self.register_buffer("mask_basis", u[:, :basis_dim].T.contiguous())

        # Exact 12x6 octant-aligned downsample: (H, W) -> (H/3, W/3) [4x2 octants/cell] -> (H/12, W/6) [cells]
        # Non-overlapping strided convs avoid full-resolution replicate-pad allocations (5x faster at 580x163).
        self.pixel_enc = nn.Sequential(
            nn.Conv2d(9, max(16, width // 2), kernel_size=(3, 3), stride=(3, 3), padding=0),
            nn.SiLU(),
            nn.Conv2d(max(16, width // 2), width, kernel_size=(4, 2), stride=(4, 2), padding=0),
        )
        self.cell_proj = nn.Conv2d(width + 5, width, 1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(width) for _ in range(depth)])
        self.gru = ConvGRUCell(width)

        self.glyph_spatial_head = nn.Conv2d(width, basis_dim, 1)
        self.err_mod_head = nn.Conv2d(width, 2, 1)
        self.keep_head = nn.Conv2d(width, 1, 1)
        self.hold_head = nn.Conv2d(width, 1, 1)
        self.colour_mlp = nn.Sequential(
            nn.Conv2d(width + 6, max(16, width // 2), 1),
            nn.SiLU(),
            nn.Conv2d(max(16, width // 2), 6, 1),
        )

        _init_head(self.glyph_spatial_head, std=0.01, bias=0.0)
        _init_head(self.err_mod_head, std=0.01, bias=0.0)
        _init_head(self.keep_head, std=0.01, bias=KEEP_INIT_V2)
        _init_head(self.hold_head, std=0.01, bias=HOLD_INIT)
        _init_head(self.colour_mlp[-1], std=0.01, bias=0.0)
        self.register_buffer(
            "colour_scale",
            torch.tensor([OKLAB_DL_MAX, OKLAB_DAB_MAX, OKLAB_DAB_MAX,
                          OKLAB_DL_MAX, OKLAB_DAB_MAX, OKLAB_DAB_MAX], dtype=torch.float32),
        )

        self.prior_scale = nn.Parameter(torch.tensor(PRIOR_SCALE))

    def forward_features(self, images, prev_images, prev_shown, errors_oklab, relative,
                         state=None, prev_glyph=None, age=None):
        """Encode 2D pixel diffs + cell error/staleness summaries through ConvNeXt + ConvGRU."""
        dtype = self.cell_proj.weight.dtype
        pix = torch.cat([images * 2.0 - 1.0, images - prev_images, images - prev_shown], dim=-1)
        enc = self.pixel_enc(pix.permute(0, 3, 1, 2).to(dtype))

        rmse = errors_oklab.float().clamp(min=0).sqrt()
        min_rmse = rmse.amin(-1)
        std_rmse = rmse.std(-1)
        if rmse.shape[-1] >= 2:
            top2 = rmse.topk(2, dim=-1, largest=False).values
            gap_to_2nd = top2[..., 1] - top2[..., 0]
        else:
            gap_to_2nd = torch.zeros_like(min_rmse)
        if prev_glyph is not None:
            prev_rel = relative.float().gather(-1, prev_glyph.clamp(min=0)[..., None])[..., 0]
            prev_rel = torch.where(prev_glyph >= 0, prev_rel, torch.zeros_like(prev_rel)).clamp(max=10.0) / 5.0
        else:
            prev_rel = torch.zeros_like(min_rmse)
        if age is not None:
            age_feat = torch.log1p(age.to(torch.float32).clamp(min=0.0)) / 3.0
        else:
            age_feat = torch.zeros_like(min_rmse)

        summary = torch.stack(
            [min_rmse * 10.0, std_rmse * 10.0, gap_to_2nd * 10.0, prev_rel, age_feat],
            dim=1,
        ).to(dtype)
        st = state.to(dtype) if state is not None else None
        x = self.cell_proj(torch.cat([enc, summary], dim=1))
        x = self.blocks(x)
        hidden = self.gru(x, st)
        return hidden, hidden

    def forward_heads(self, hidden, relative):
        """Compute base glyph logits, bounded keep bonus, and hold logits from recurrent hidden state."""
        spatial_emb = self.glyph_spatial_head(hidden).permute(0, 2, 3, 1)
        spatial_logits = torch.matmul(spatial_emb.float(), self.mask_basis.float())
        err_mod = self.err_mod_head(hidden).permute(0, 2, 3, 1).float()
        rel_f = relative.float()
        err_res = err_mod[..., :1] * rel_f + err_mod[..., 1:2] * (1.0 / (1.0 + rel_f.clamp(min=0.0)))
        base = -self.prior_scale.float() * rel_f + spatial_logits + err_res
        keep = KEEP_MAX * torch.sigmoid(self.keep_head(hidden)[:, 0].float())
        hold = self.hold_head(hidden)[:, 0].float()
        return base, keep, hold

    def forward_backbone(self, images, prev_images, prev_shown, stats, prev_rel, age, state, relative):
        """CUDA-graph / torch.compile-friendly v2 backbone taking precomputed Oklab stats & relative errors."""
        dtype = self.cell_proj.weight.dtype
        pix = torch.cat([images * 2.0 - 1.0, images - prev_images, images - prev_shown], dim=-1).to(dtype)
        enc = self.pixel_enc(pix.permute(0, 3, 1, 2))
        prev_rel_feat = (prev_rel.clamp(max=10.0) / 5.0).to(dtype)
        age_feat = (torch.log1p(age.to(torch.float32).clamp(min=0.0)) / 3.0).to(dtype)
        summary = torch.stack(
            [stats[..., 0].to(dtype) * 10.0, stats[..., 1].to(dtype) * 10.0, stats[..., 2].to(dtype) * 10.0,
             prev_rel_feat, age_feat],
            dim=1,
        )
        x = self.blocks(self.cell_proj(torch.cat([enc, summary], dim=1)))
        hidden = self.gru(x, state)
        base, keep, hold = self.forward_heads(hidden, relative.to(dtype))
        return hidden, base.contiguous(), keep.float().contiguous(), hold.float().contiguous(), hidden

    def refine_colours_delta(self, hidden, fg_lab_chosen, bg_lab_chosen):
        """Predict bounded Oklab deltas (B, R, C, 6): (dL in +-0.08, da/db in +-0.05) for fg and bg."""
        dtype = hidden.dtype
        inp = torch.cat(
            [hidden, fg_lab_chosen.to(dtype).permute(0, 3, 1, 2), bg_lab_chosen.to(dtype).permute(0, 3, 1, 2)],
            dim=1,
        )
        raw = torch.tanh(self.colour_mlp(inp)).permute(0, 2, 3, 1)
        return (raw * self.colour_scale.to(raw.dtype)).float().contiguous()

    def refine_colours(self, hidden, fg_lab_chosen, bg_lab_chosen):
        """Predict bounded Oklab deltas (dL in +-0.08, da/db in +-0.05) for the chosen glyph's colours."""
        delta = self.refine_colours_delta(hidden, fg_lab_chosen, bg_lab_chosen)
        fg_srgb = oklab_to_srgb(fg_lab_chosen + delta[..., :3]).clamp(0.0, 1.0)
        bg_srgb = oklab_to_srgb(bg_lab_chosen + delta[..., 3:]).clamp(0.0, 1.0)
        return fg_srgb, bg_srgb

    def forward_step(self, images, prev_images, prev_shown, state=None, prev_glyph=None, age=None,
                     return_all_srgb=False):
        """Full single-frame forward step returning heads, Oklab solver outputs, and recurrent next_state."""
        with torch.no_grad():
            blocks_lab = srgb_to_oklab(to_blocks(images))
            fg_lab, bg_lab, errors_oklab = glyph_solve(blocks_lab, self.masks)
            relative = relative_errors(errors_oklab)
        hidden, next_state = self.forward_features(
            images, prev_images, prev_shown, errors_oklab, relative,
            state=state, prev_glyph=prev_glyph, age=age,
        )
        base, keep, hold = self.forward_heads(hidden, relative)
        out = {
            "base": base,
            "keep": keep,
            "hold": hold,
            "fg_lab": fg_lab,
            "bg_lab": bg_lab,
            "hidden": hidden,
            "next_state": next_state,
            "errors": errors_oklab,
            "relative": relative,
        }
        if return_all_srgb:
            out["fg"] = oklab_to_srgb(fg_lab).clamp(0.0, 1.0)
            out["bg"] = oklab_to_srgb(bg_lab).clamp(0.0, 1.0)
        return out

    def forward(self, images, prev_images, prev_shown, state=None, prev_glyph=None, age=None):
        """Backwards-compatible 5-tuple interface: (base, keep, hold, fg, bg)."""
        out = self.forward_step(
            images, prev_images, prev_shown,
            state=state, prev_glyph=prev_glyph, age=age, return_all_srgb=True,
        )
        return out["base"], out["keep"], out["hold"], out["fg"], out["bg"]


class RMSGRN(nn.Module):
    """Resolution-invariant Global Response Normalization using spatial RMS (safe across 20x40 to 580x163)."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        gx = torch.sqrt(x.float().pow(2).mean(dim=(2, 3), keepdim=True) + 1e-6)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return x + self.gamma * (x * nx.to(x.dtype)) + self.beta


class ConvNeXtV2Block(nn.Module):
    """Zero-pad 5x5 DW ConvNeXt-v2 block with resolution-invariant foldable BatchNorm2d, LayerScale, and FiLM."""

    def __init__(self, width):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.pw1 = nn.Conv2d(width, 2 * width, 1)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv2d(2 * width, width, 1)
        self.gamma = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x, film=None):
        y = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        if film is not None:
            scale, shift = film
            y = y * (1.0 + scale) + shift
        return x + self.gamma.view(1, -1, 1, 1) * y


def fold_bn_into_dw(net):
    """Fuse eval-mode BatchNorm2d into preceding Conv2d in-place for 0.00 ms normalization at inference."""
    for m in net.modules():
        if isinstance(m, ConvNeXtV2Block) and isinstance(m.norm, nn.BatchNorm2d):
            bn = m.norm
            dw = m.dw
            inv_std = torch.rsqrt(bn.running_var.float() + bn.eps)
            scale = bn.weight.float() * inv_std
            bias = bn.bias.float() - bn.running_mean.float() * scale
            new_dw = nn.Conv2d(
                dw.in_channels, dw.out_channels, dw.kernel_size,
                stride=dw.stride, padding=dw.padding, groups=dw.groups, bias=True,
            ).to(device=dw.weight.device, dtype=dw.weight.dtype)
            with torch.no_grad():
                new_dw.weight.copy_((dw.weight.float() * scale.view(-1, 1, 1, 1)).to(dw.weight.dtype))
                if dw.bias is not None:
                    new_dw.bias.copy_((dw.bias.float() * scale + bias).to(dw.weight.dtype))
                else:
                    new_dw.bias.copy_(bias.to(dw.weight.dtype))
            m.dw = new_dw
            m.norm = nn.Identity()
    return net


class Flow2x(nn.Module):
    """Bottleneck motion & cut-gate estimator warping h_{t-1} directly at 2x U-Net resolution."""

    def __init__(self, width, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0, 2.0]))

    def warp(self, u_in, state):
        if state is None:
            return torch.zeros_like(u_in)
        b, _, rows_h, cols_h = u_in.shape
        raw = self.net(u_in)
        # +/-3 bottleneck cells = +/-6 full-res cells max per-frame camera pan.
        dx = torch.tanh(raw[:, 0]) * (3.0 * 2.0 / max(cols_h, 1))
        dy = torch.tanh(raw[:, 1]) * (3.0 * 2.0 / max(rows_h, 1))
        conf = torch.sigmoid(raw[:, 2:3])
        cache = getattr(self, "_grid_cache", None)
        grid_key = (rows_h, cols_h, u_in.device)
        if cache is not None and cache[0] == grid_key:
            ys, xs = cache[1], cache[2]
        else:
            ys = ((torch.arange(rows_h, device=u_in.device, dtype=torch.float32) + 0.5) * (2.0 / rows_h) - 1.0).view(1, rows_h, 1)
            xs = ((torch.arange(cols_h, device=u_in.device, dtype=torch.float32) + 0.5) * (2.0 / cols_h) - 1.0).view(1, 1, cols_h)
            self._grid_cache = (grid_key, ys, xs)
        # Clamp to pixel centers so padding_mode="zeros" matches "border" exactly and avoids PyTorch MPS errors.
        lim_x = 1.0 - 1.0 / max(cols_h, 1)
        lim_y = 1.0 - 1.0 / max(rows_h, 1)
        gy = (ys.expand(b, rows_h, cols_h) + dy.float()).clamp(-lim_y, lim_y)
        gx = (xs.expand(b, rows_h, cols_h) + dx.float()).clamp(-lim_x, lim_x)
        grid = torch.stack([gx, gy], dim=-1).to(state.dtype)
        warped = nn.functional.grid_sample(state, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return warped * conf


class DWConvGRUCell(nn.Module):
    """3x3 depthwise-separable ConvGRU cell (zero-padded, fast cuDNN kernel, 8x fewer FLOPs than dense ConvGRU)."""

    def __init__(self, width):
        super().__init__()
        self.dw_gates = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width)
        self.pw_gates = nn.Conv2d(2 * width, 2 * width, 1)
        self.dw_cand = nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width)
        self.pw_cand = nn.Conv2d(2 * width, width, 1)

    def forward(self, x, state):
        xh = torch.cat([x, state], dim=1)
        z, r = torch.sigmoid(self.pw_gates(self.dw_gates(xh))).chunk(2, dim=1)
        xrh = torch.cat([x, r * state], dim=1)
        n = torch.tanh(self.pw_cand(self.dw_cand(xrh)))
        return (1.0 - z) * state + z * n


class FiLMLambda(nn.Module):
    """Zero-overhead scalar rate-distortion FiLM generator from log1p(lambda / 0.05)."""

    def __init__(self, block_widths, hidden=32):
        super().__init__()
        self.block_widths = tuple(block_widths)
        total = sum(self.block_widths)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * total),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, u):
        # u: (B, 1) float/half tensor = log1p(lambda / 0.05)
        raw = self.mlp(u)
        out = []
        off = 0
        for w in self.block_widths:
            scale = raw[:, off:off + w].unsqueeze(-1).unsqueeze(-1)
            shift = raw[:, off + w:off + 2 * w].unsqueeze(-1).unsqueeze(-1)
            out.append((scale, shift))
            off += 2 * w
        return out


class GlyphNetV3(nn.Module):
    """GlyphNet v3: bottleneck-recurrent multi-scale ConvNeXt-v2 + 2x U-Net + Flow2x + DWConvGRU +
    rank-32 mask-basis head + optional FiLM lambda conditioning + Oklab colour refinement."""

    version = 3

    def __init__(self, width=64, unet_width=96, pre_depth=1, unet_depth=4, post_depth=1,
                 basis_dim=32, n_glyphs=N_GLYPHS, use_film=True, custom_masks=None,
                 use_rerank=False, rerank_dim=32, init_basis=True):
        super().__init__()
        self.version = 3
        self.width = int(width)
        self.unet_width = int(unet_width)
        self.pre_depth = int(pre_depth)
        self.unet_depth = int(unet_depth)
        self.post_depth = int(post_depth)
        self.depth = self.pre_depth + self.post_depth
        self.use_film = bool(use_film)
        self.use_rerank = bool(use_rerank)

        if custom_masks is not None:
            m_arr = np.ascontiguousarray(custom_masks, dtype=np.float32)
            self.n_glyphs = int(m_arr.shape[0])
            masks_t = torch.from_numpy(m_arr.reshape(self.n_glyphs, -1))
        else:
            self.n_glyphs = int(n_glyphs)
            masks_t = torch.from_numpy(ALPHA_MASKS[:self.n_glyphs].reshape(self.n_glyphs, -1)).to(torch.float32)

        self.register_buffer("masks", masks_t)
        if init_basis:
            u, _, _ = torch.linalg.svd(masks_t, full_matrices=False)
            eff_basis = min(int(basis_dim), u.shape[1])
            self.basis_dim = eff_basis
            self.register_buffer("mask_basis", u[:, :eff_basis].T.contiguous())
        else:
            u = None
            eff_basis = min(int(basis_dim), masks_t.shape[0], masks_t.shape[1])
            self.basis_dim = eff_basis
            self.register_buffer("mask_basis", torch.empty(eff_basis, self.n_glyphs, dtype=torch.float32))

        self.pixel_enc = nn.Sequential(
            nn.Conv2d(9, max(32, width // 2), kernel_size=(3, 3), stride=(3, 3), padding=0),
            nn.SiLU(),
            nn.Conv2d(max(32, width // 2), width, kernel_size=(4, 2), stride=(4, 2), padding=0),
        )
        self.cell_proj = nn.Conv2d(width + 6, width, 1)
        self.flow = Flow2x(unet_width)
        self.pre_blocks = nn.ModuleList([ConvNeXtV2Block(width) for _ in range(self.pre_depth)])
        self.unet_down = nn.Conv2d(width, unet_width, kernel_size=2, stride=2)
        self.unet_blocks = nn.ModuleList([ConvNeXtV2Block(unet_width) for _ in range(self.unet_depth)])
        self.unet_up = nn.Conv2d(unet_width, width, 1)
        self.post_blocks = nn.ModuleList([ConvNeXtV2Block(width) for _ in range(self.post_depth)])
        self.gru = DWConvGRUCell(unet_width)

        block_widths = ([width] * self.pre_depth + [unet_width] * self.unet_depth + [width] * self.post_depth)
        self.film_lambda = FiLMLambda(block_widths) if self.use_film else None

        if self.use_rerank:
            eff_rr = min(int(rerank_dim), 64)
            self.rerank_dim = eff_rr
            self.glyph_spatial_head = None
            self.rerank_cell = nn.Conv2d(width, eff_rr, 1)
            self.rerank_out = nn.Conv2d(width, eff_rr, 1)
            cand_init = torch.zeros(self.n_glyphs, eff_rr, dtype=torch.float32)
            if u is not None:
                k_copy = min(eff_rr, u.shape[1])
                cand_init[:, :k_copy] = u[:, :k_copy] * (self.n_glyphs ** 0.5) * 0.5
            self.cand_h = nn.Parameter(cand_init.contiguous())
            self.w_rel = nn.Parameter(torch.linspace(-0.3, 0.3, eff_rr))
            self.w_inv = nn.Parameter(torch.linspace(0.3, -0.3, eff_rr))
            self.w_prev = nn.Parameter(torch.full((eff_rr,), 0.25))
            _init_head(self.rerank_cell, std=0.05, bias=0.0)
            _init_head(self.rerank_out, std=1e-3, bias=0.0)
        else:
            self.rerank_dim = 0
            self.glyph_spatial_head = nn.Conv2d(width, eff_basis, 1)
            _init_head(self.glyph_spatial_head, std=0.01, bias=0.0)
        self.err_mod_head = nn.Conv2d(width, 2, 1)
        self.keep_head = nn.Conv2d(width, 1, 1)
        self.hold_head = nn.Conv2d(width, 1, 1)
        colour_hidden = max(48, width * 3 // 4)
        self.colour_mlp = nn.Sequential(
            nn.Conv2d(width + 6, colour_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(colour_hidden, 6, 1),
        )

        _init_head(self.err_mod_head, std=0.01, bias=0.0)
        _init_head(self.keep_head, std=0.01, bias=KEEP_INIT_V2)
        _init_head(self.hold_head, std=0.01, bias=HOLD_INIT)
        _init_head(self.colour_mlp[-1], std=0.01, bias=0.0)
        self.register_buffer(
            "colour_scale",
            torch.tensor([OKLAB_DL_MAX_V3, OKLAB_DAB_MAX_V3, OKLAB_DAB_MAX_V3,
                          OKLAB_DL_MAX_V3, OKLAB_DAB_MAX_V3, OKLAB_DAB_MAX_V3], dtype=torch.float32),
        )
        self.prior_scale = nn.Parameter(torch.tensor(PRIOR_SCALE))

    def _lambda_u(self, lam, batch, device, dtype):
        if lam is None:
            return torch.zeros(batch, 1, device=device, dtype=dtype)
        if not torch.is_tensor(lam):
            lam_t = torch.full((batch, 1), float(lam), device=device, dtype=torch.float32)
        else:
            lam_t = lam.to(device=device, dtype=torch.float32).reshape(-1, 1)
            if lam_t.shape[0] == 1 and batch > 1:
                lam_t = lam_t.expand(batch, 1)
        return torch.log1p(lam_t.clamp(min=0.0) / 0.05).to(dtype)

    def state_shape(self, batch, rows, cols):
        """Bottleneck recurrent state shape: (B, unet_width, ceil(rows/2), ceil(cols/2))."""
        return (batch, self.unet_width, (rows + 1) // 2, (cols + 1) // 2)

    def forward_trunk(self, enc, summary, state, lam=None):
        """Run multi-scale ConvNeXt-v2 + bottleneck-recurrent (Flow2x + DWConvGRU) U-Net trunk.
        Returns (hidden, next_state) where next_state lives at 2x bottleneck resolution."""
        b, _, rows, cols = enc.shape
        dtype = enc.dtype
        u = self._lambda_u(lam, b, enc.device, dtype)
        u_map = u.view(b, 1, 1, 1).expand(b, 1, rows, cols)
        x = self.cell_proj(torch.cat([enc, summary, u_map], dim=1))

        films = self.film_lambda(u) if self.film_lambda is not None else None
        fi = 0
        for blk in self.pre_blocks:
            x = blk(x, films[fi] if films is not None else None)
            fi += 1

        pad_r = rows % 2
        pad_c = cols % 2
        x_pad = nn.functional.pad(x, (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else x
        u_in = self.unet_down(x_pad)
        warped = self.flow.warp(u_in, state)
        u_rec = self.gru(u_in, warped)
        u_feat = u_rec
        for blk in self.unet_blocks:
            u_feat = blk(u_feat, films[fi] if films is not None else None)
            fi += 1
        u_up = nn.functional.interpolate(self.unet_up(u_feat), size=(rows, cols), mode="bilinear", align_corners=False)
        x = x + u_up

        for blk in self.post_blocks:
            x = blk(x, films[fi] if films is not None else None)
            fi += 1

        return x, u_rec

    def forward_features(self, images, prev_images, prev_shown, errors_oklab, relative,
                         state=None, prev_glyph=None, age=None, lam=None):
        pix = torch.cat([images * 2.0 - 1.0, images - prev_images, images - prev_shown], dim=-1)
        dtype = self.cell_proj.weight.dtype
        enc = self.pixel_enc(pix.permute(0, 3, 1, 2).to(dtype))

        rmse = errors_oklab.clamp(min=0).sqrt()
        min_rmse = rmse.amin(-1)
        std_rmse = rmse.std(-1)
        if rmse.shape[-1] >= 2:
            top2 = rmse.topk(2, dim=-1, largest=False).values
            gap_to_2nd = top2[..., 1] - top2[..., 0]
        else:
            gap_to_2nd = torch.zeros_like(min_rmse)
        if prev_glyph is not None:
            prev_rel = relative.gather(-1, prev_glyph.clamp(min=0)[..., None])[..., 0]
            prev_rel = torch.where(prev_glyph >= 0, prev_rel, torch.zeros_like(prev_rel)).clamp(max=10.0) / 5.0
        else:
            prev_rel = torch.zeros_like(min_rmse)
        if age is not None:
            age_feat = torch.log1p(age.to(torch.float32).clamp(min=0.0)) / 3.0
        else:
            age_feat = torch.zeros_like(min_rmse)

        summary = torch.stack(
            [min_rmse * 10.0, std_rmse * 10.0, gap_to_2nd * 10.0, prev_rel, age_feat],
            dim=1,
        ).to(dtype)
        st = state.to(dtype) if state is not None else None
        hidden, next_state = self.forward_trunk(enc, summary, st, lam=lam)
        return hidden, next_state

    def forward_heads_sparse(self, hidden):
        """Return compact per-cell heads without materializing (B, R, C, N_GLYPHS)."""
        err_mod = self.err_mod_head(hidden).permute(0, 2, 3, 1)
        keep = KEEP_MAX * torch.sigmoid(self.keep_head(hidden)[:, 0])
        hold = self.hold_head(hidden)[:, 0]
        if self.use_rerank:
            cell_h = self.rerank_cell(hidden).permute(0, 2, 3, 1)
            cell_out = self.rerank_out(hidden).permute(0, 2, 3, 1)
            return cell_h, cell_out, err_mod, keep, hold
        spatial_emb = self.glyph_spatial_head(hidden).permute(0, 2, 3, 1)
        return spatial_emb, err_mod, keep, hold

    def score_candidates(self, cell_h, cell_out, err_mod, keep, cand_idx, cand_rel, prev_glyph=None, keep_bias=0.0):
        """Exact nonlinear candidate reranker over shortlist (B, R, C, K); matches pick_oklab_rerank_kernel."""
        r_f = cand_rel.float()
        r_pos = r_f.clamp(min=0.0)
        rc = r_pos.clamp(max=10.0)
        inv_r = 1.0 / (1.0 + r_pos)
        ch = self.cand_h.float()[cand_idx]
        if prev_glyph is not None:
            is_prev = ((cand_idx == prev_glyph[..., None]) & (prev_glyph[..., None] >= 0)).float()
        else:
            is_prev = torch.zeros_like(r_pos)
        x = (
            cell_h.float().unsqueeze(-2)
            + ch
            + self.w_rel.float() * rc.unsqueeze(-1)
            + self.w_inv.float() * inv_r.unsqueeze(-1)
            + self.w_prev.float() * is_prev.unsqueeze(-1)
        )
        nl = (cell_out.float().unsqueeze(-2) * nn.functional.silu(x)).sum(dim=-1)
        em = err_mod.float()
        eff_keep = keep.float() + float(keep_bias)
        return (
            -self.prior_scale.float() * r_f
            + em[..., :1] * r_f
            + em[..., 1:2] * inv_r
            + nl
            + eff_keep.unsqueeze(-1) * is_prev
        )

    def forward_heads(self, hidden, relative):
        if self.use_rerank:
            cell_h, cell_out, err_mod, keep, hold = self.forward_heads_sparse(hidden)
            k_top = min(32, relative.shape[-1])
            top_rel, top_idx = relative.topk(k_top, dim=-1, largest=False)
            cand_logits = self.score_candidates(cell_h, cell_out, err_mod, keep, top_idx, top_rel, prev_glyph=None)
            base = torch.full_like(relative, -1e4)
            base.scatter_(-1, top_idx, cand_logits)
            return base, keep.float(), hold.float()
        spatial_emb, err_mod, keep, hold = self.forward_heads_sparse(hidden)
        spatial_logits = torch.matmul(spatial_emb.float(), self.mask_basis.float())
        rel_f = relative.float()
        em = err_mod.float()
        err_res = em[..., :1] * rel_f + em[..., 1:2] * (1.0 / (1.0 + rel_f.clamp(min=0.0)))
        base = -self.prior_scale.float() * rel_f + spatial_logits + err_res
        return base, keep.float(), hold.float()

    def refine_colours_delta(self, hidden, fg_lab_chosen, bg_lab_chosen):
        dtype = hidden.dtype
        inp = torch.cat(
            [hidden, fg_lab_chosen.to(dtype).permute(0, 3, 1, 2), bg_lab_chosen.to(dtype).permute(0, 3, 1, 2)],
            dim=1,
        )
        raw = torch.tanh(self.colour_mlp(inp)).permute(0, 2, 3, 1)
        return (raw * self.colour_scale.to(raw.dtype)).float().contiguous()

    def refine_colours(self, hidden, fg_lab_chosen, bg_lab_chosen):
        delta = self.refine_colours_delta(hidden, fg_lab_chosen, bg_lab_chosen)
        fg_srgb = oklab_to_srgb(fg_lab_chosen + delta[..., :3]).clamp(0.0, 1.0)
        bg_srgb = oklab_to_srgb(bg_lab_chosen + delta[..., 3:]).clamp(0.0, 1.0)
        return fg_srgb, bg_srgb

    def forward_step(self, images, prev_images, prev_shown, state=None, prev_glyph=None, age=None,
                     lam=None, return_all_srgb=False, precomputed=None):
        if precomputed is not None:
            fg_lab, bg_lab, errors_oklab, relative = precomputed
        else:
            with torch.no_grad():
                blocks_lab = srgb_to_oklab(to_blocks(images))
                fg_lab, bg_lab, errors_oklab = glyph_solve(blocks_lab, self.masks)
                relative = relative_errors(errors_oklab)
        hidden, next_state = self.forward_features(
            images, prev_images, prev_shown, errors_oklab, relative,
            state=state, prev_glyph=prev_glyph, age=age, lam=lam,
        )
        if self.use_rerank:
            cell_h, cell_out, err_mod, keep, hold = self.forward_heads_sparse(hidden)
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
            cand_logits = self.score_candidates(
                cell_h, cell_out, err_mod, keep, cand_idx, cand_rel, prev_glyph=prev_glyph,
            )
            cand_logits = cand_logits.masked_fill(~cand_valid, -1e9)
            out = {
                "base": None,
                "cand_idx": cand_idx,
                "cand_rel": cand_rel,
                "cand_valid": cand_valid,
                "cand_logits": cand_logits,
                "cell_h": cell_h,
                "cell_out": cell_out,
                "err_mod": err_mod,
                "keep": keep.float(),
                "hold": hold.float(),
                "fg_lab": fg_lab,
                "bg_lab": bg_lab,
                "hidden": hidden,
                "next_state": next_state,
                "errors": errors_oklab,
                "relative": relative,
            }
        else:
            base, keep, hold = self.forward_heads(hidden, relative)
            out = {
                "base": base,
                "keep": keep,
                "hold": hold,
                "fg_lab": fg_lab,
                "bg_lab": bg_lab,
                "hidden": hidden,
                "next_state": next_state,
                "errors": errors_oklab,
                "relative": relative,
            }
        if return_all_srgb:
            out["fg"] = oklab_to_srgb(fg_lab).clamp(0.0, 1.0)
            out["bg"] = oklab_to_srgb(bg_lab).clamp(0.0, 1.0)
        return out

    def forward(self, images, prev_images, prev_shown, state=None, prev_glyph=None, age=None, lam=None):
        out = self.forward_step(
            images, prev_images, prev_shown,
            state=state, prev_glyph=prev_glyph, age=age, lam=lam, return_all_srgb=True,
        )
        return out["base"], out["keep"], out["hold"], out["fg"], out["bg"]


def is_v3_state(state):
    """Whether a checkpoint state dict belongs to GlyphNetV3."""
    return "unet_down.weight" in state or "gru.dw_gates.weight" in state


def is_v2_state(state):
    """Whether a checkpoint state dict belongs to GlyphNet v2 (not v1 or v3)."""
    return (not is_v3_state(state)) and ("pixel_enc.0.weight" in state or "gru.gates.weight" in state)


def state_version(state):
    if is_v3_state(state):
        return 3
    if is_v2_state(state):
        return 2
    return 1


def net_size(state):
    """(width, depth) of the GlyphNet (v1, v2, or v3) a state dict was saved from."""
    if is_v3_state(state):
        pre = sum(key.startswith("pre_blocks.") and key.endswith(".dw.weight") for key in state)
        post = sum(key.startswith("post_blocks.") and key.endswith(".dw.weight") for key in state)
        return state["cell_proj.weight"].shape[0], pre + post
    if is_v2_state(state):
        depth = sum(key.endswith(".dw.weight") for key in state)
        return state["cell_proj.weight"].shape[0], depth
    depth = sum(key.endswith(".body.0.weight") for key in state)
    return state["stem.weight"].shape[0], depth


def load_state_into(net, state, path="<state>"):
    """Load an already-deserialized state dict into net, validating version and allowed missing keys."""
    net_ver = getattr(net, "version", 1)
    st_ver = state_version(state)
    if net_ver != st_ver:
        raise RuntimeError(f"checkpoint {path} version mismatch (ckpt v{st_ver} vs {type(net).__name__} v{net_ver})")
    missing, unexpected = net.load_state_dict(state, strict=False)
    allowed_missing = ("hold_head.",) if net_ver == 1 else ()
    if unexpected or any(not key.startswith(allowed_missing) for key in missing):
        raise RuntimeError(
            f"checkpoint {path} does not fit {type(net).__name__}: missing {missing}, unexpected {unexpected}"
        )
    return net


def load_into(net, path, device):
    """Load a checkpoint securely (.safetensors or weights_only=True .pt); v1 checkpoints without hold_head keep its init."""
    from aniterm.weights import load_state_file, resolve_net_path

    state = load_state_file(resolve_net_path(path), device=device)
    return load_state_into(net, state, path)


_LEGACY_743_WIDE_INDICES = (521, 522, 533, 534)  # U+25FD, U+25FE, U+2B1B, U+2B1C (wcwidth=2 in Windows Terminal)


def load_net(path, device="cuda", offline=False):
    """Auto-detect v1/v2/v3 checkpoint (.safetensors, .pt, or release preset name) and rebuild the matching network."""
    from aniterm.weights import load_state_file, resolve_net_path

    state = load_state_file(resolve_net_path(path, offline=offline), device="cpu")
    ver = state_version(state)
    if ver == 3:
        if "masks" in state and state["masks"].shape[0] == 743 and N_GLYPHS == 739:
            keep = [i for i in range(743) if i not in _LEGACY_743_WIDE_INDICES]
            cand_masks = state["masks"][keep]
            stock_flat = torch.from_numpy(ALPHA_MASKS.reshape(N_GLYPHS, -1))
            if torch.allclose(cand_masks.float(), stock_flat, atol=1e-5):
                state = dict(state)
                state["masks"] = cand_masks.contiguous()
                state["mask_basis"] = state["mask_basis"][:, keep].contiguous()
                if "cand_h" in state and state["cand_h"].shape[0] == 743:
                    state["cand_h"] = state["cand_h"][keep].contiguous()
        width = state["cell_proj.weight"].shape[0]
        unet_width = state["unet_down.weight"].shape[0]
        pre_depth = sum(k.startswith("pre_blocks.") and k.endswith(".dw.weight") for k in state)
        unet_depth = sum(k.startswith("unet_blocks.") and k.endswith(".dw.weight") for k in state)
        post_depth = sum(k.startswith("post_blocks.") and k.endswith(".dw.weight") for k in state)
        basis_dim = state["mask_basis"].shape[0]
        use_film = any(k.startswith("film_lambda.") for k in state)
        use_rerank = "rerank_cell.weight" in state
        rerank_dim = state["rerank_cell.weight"].shape[0] if use_rerank else 32
        custom_masks = state["masks"].float().cpu().numpy() if "masks" in state else None
        net = GlyphNetV3(
            width=width, unet_width=unet_width, pre_depth=pre_depth, unet_depth=unet_depth,
            post_depth=post_depth, basis_dim=basis_dim, use_film=use_film, custom_masks=custom_masks,
            use_rerank=use_rerank, rerank_dim=rerank_dim, init_basis=False,
        ).to(device)
    elif ver == 2:
        if "masks" in state and state["masks"].shape[0] == 743 and N_GLYPHS == 739:
            keep = [i for i in range(743) if i not in _LEGACY_743_WIDE_INDICES]
            cand_masks = state["masks"][keep]
            stock_flat = torch.from_numpy(ALPHA_MASKS.reshape(N_GLYPHS, -1))
            if torch.allclose(cand_masks.float(), stock_flat, atol=1e-5):
                state = dict(state)
                state["masks"] = cand_masks.contiguous()
                state["mask_basis"] = state["mask_basis"][:, keep].contiguous()
        width, depth = net_size(state)
        n_glyphs = state["masks"].shape[0] if "masks" in state else N_GLYPHS
        net = GlyphNet(width, depth, n_glyphs=min(n_glyphs, N_GLYPHS)).to(device)
    else:
        width, depth = net_size(state)
        n_glyphs = state["glyph_head.weight"].shape[0]
        net = GlyphNetV1(width, depth, n_glyphs=n_glyphs).to(device)
    return load_state_into(net, state, path).eval()


def subset_net(net, keep_indices, chars=None):
    """Return a deep copy of a v2/v3 network restricted to `keep_indices` glyphs without retraining or SVD shift.

    Updates `masks`, `mask_basis`, `cand_h` (as nn.Parameter), `n_glyphs`, and attaches `glyph_chars` so
    `tables_for_net(net)` maps indices to exact Unicode characters (never falling back to PUA tofu).
    """
    import copy as _copy
    from aniterm.glyphs import CHARS

    keep = [int(i) for i in keep_indices]
    if not keep:
        raise ValueError("keep_indices must be non-empty")
    out = _copy.deepcopy(net)
    if hasattr(out, "masks"):
        max_g = int(out.masks.shape[0])
        if any(i < 0 or i >= max_g for i in keep):
            raise ValueError(f"keep_indices out of range for net with {max_g} glyphs")
        idx_t = torch.tensor(keep, dtype=torch.long, device=out.masks.device)
        out.masks = out.masks.index_select(0, idx_t).contiguous()
        if hasattr(out, "mask_basis"):
            out.mask_basis = out.mask_basis.index_select(1, idx_t.to(out.mask_basis.device)).contiguous()
        if hasattr(out, "cand_h") and isinstance(out.cand_h, nn.Parameter):
            out.cand_h = nn.Parameter(
                out.cand_h.detach().index_select(0, idx_t.to(out.cand_h.device)).contiguous(),
                requires_grad=out.cand_h.requires_grad,
            )
        out.n_glyphs = len(keep)
    if chars is not None:
        out.glyph_chars = tuple(chars)
    elif len(CHARS) >= max(keep) + 1:
        out.glyph_chars = tuple(CHARS[i] for i in keep)
    return out


def to_tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32) / 255


class NetRenderer:
    """Renders a frame sequence with GlyphNet (v1, v2, or v3), carrying recurrent state, staleness age,
    optional FiLM lambda, custom vocab masks, and closed-loop sync_shown support."""

    def __init__(self, net, lam=0.0, keep_bias=0.0, fast_fallback=False):
        self.net = net
        self.version = int(getattr(net, "version", 1))
        self.is_v2 = self.version >= 2
        self.lam = float(lam)
        self.keep_bias = float(keep_bias)
        self.fast_fallback = bool(fast_fallback)
        if self.fast_fallback:
            import copy as _copy
            self.net = _copy.deepcopy(net).eval()
            fold_bn_into_dw(self.net)
        self.masks_np = (
            self.net.masks.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
            if hasattr(self.net, "masks") else ALPHA_MASKS
        )
        self.prev = None
        self.state = None
        self.age = None
        self.keep_sum, self.held, self.skipped, self.cells = 0.0, 0, 0, 0

    def set_lambda(self, lam):
        self.lam = float(lam)

    def set_keep_bias(self, keep_bias):
        self.keep_bias = float(keep_bias)

    def reset(self):
        """Reset temporal history, recurrent hidden state, and cell staleness counters."""
        self.prev = None
        self.state = None
        self.age = None

    def _render_cells(self, cells):
        return render(cells, masks=self.masks_np)

    def _render_shown_device(self, glyph_t, fg_srgb, bg_srgb):
        """Render shown image directly on-device (eliminates CPU NumPy round-trip on MPS/ROCm/CUDA)."""
        from aniterm.soft_render import from_blocks
        # masks: (G, 72) -> gather (B, R, C, 72, 1)
        m = self.net.masks.float()[glyph_t.clamp(min=0)][..., None]
        fg_b = fg_srgb[..., None, :]
        bg_b = bg_srgb[..., None, :]
        blended = (m * fg_b + (1.0 - m) * bg_b).clamp(0.0, 1.0)
        # Quantize to 8-bit grid just like uint8 terminal display
        blended = torch.round(blended * 255.0) / 255.0
        return from_blocks(blended)

    @torch.no_grad()
    def sync_shown(self, shown_cells):
        """Update prev_shown, prev_glyph, and prev_cells from the terminal's tolerance-snapped Cells."""
        if self.prev is None or shown_cells is None:
            return
        prev_images, _, _, prev_cells = self.prev
        if prev_cells is None or shown_cells.glyph.shape != prev_cells.glyph.shape:
            return
        device = prev_images.device
        prev_glyph = torch.from_numpy(np.ascontiguousarray(shown_cells.glyph, dtype=np.int64)).to(device)[None]
        if self.fast_fallback and hasattr(self.net, "masks"):
            fg_t = torch.from_numpy(np.ascontiguousarray(shown_cells.fg)).to(device, torch.float32)[None] / 255.0
            bg_t = torch.from_numpy(np.ascontiguousarray(shown_cells.bg)).to(device, torch.float32)[None] / 255.0
            self._prev_fg_t = fg_t
            self._prev_bg_t = bg_t
            prev_shown = self._render_shown_device(prev_glyph, fg_t, bg_t)
        else:
            prev_shown = to_tensor(self._render_cells(shown_cells)[None], device)
        self.prev = (prev_images, prev_shown, prev_glyph, shown_cells)

    @torch.no_grad()
    def __call__(self, image):
        device = next(self.net.parameters()).device
        images = to_tensor(image[None], device)
        # Auto-reset temporal history when frame dimensions change (e.g. SIGWINCH resize).
        if self.prev is not None and tuple(self.prev[0].shape[1:3]) != tuple(images.shape[1:3]):
            self.reset()
        prev_images, prev_shown, prev_glyph, prev_cells = self.prev or (images, images, None, None)

        if self.is_v2:
            rows, cols = image.shape[0] // CELL_H, image.shape[1] // CELL_W
            age = self.age if self.age is not None else torch.zeros(1, rows, cols, device=device, dtype=torch.float32)
            if self.fast_fallback and hasattr(self.net, "masks"):
                from aniterm.oklab import srgb_to_oklab
                from aniterm.soft_render import glyph_colours_chosen, glyph_solve_errors_only, to_blocks

                blocks_lab = srgb_to_oklab(to_blocks(images))
                errors_oklab, cache = glyph_solve_errors_only(blocks_lab, self.net.masks.float())
                relative = relative_errors(errors_oklab)
                use_amp = device.type in ("cuda", "mps") and (
                    device.type == "cuda"
                    or (hasattr(torch.amp, "autocast_mode") and torch.amp.autocast_mode.is_autocast_available(device.type))
                )
                amp_ctx = torch.autocast(device_type=device.type, dtype=torch.float16) if use_amp else torch.no_grad()
                with amp_ctx:
                    if self.version >= 3:
                        lam_t = torch.full((1,), float(self.lam), device=device, dtype=torch.float32)
                        hidden, next_state = self.net.forward_features(
                            images, prev_images, prev_shown, errors_oklab, relative,
                            state=self.state, prev_glyph=prev_glyph, age=age, lam=lam_t,
                        )
                    else:
                        hidden, next_state = self.net.forward_features(
                            images, prev_images, prev_shown, errors_oklab, relative,
                            state=self.state, prev_glyph=prev_glyph, age=age,
                        )
                self.state = next_state
                if self.version >= 3 and getattr(self.net, "use_rerank", False):
                    cell_h, cell_out, err_mod, keep, hold = self.net.forward_heads_sparse(hidden)
                    k_top = min(32, relative.shape[-1])
                    cand_rel, cand_idx = relative.topk(k_top, dim=-1, largest=False)
                    if prev_glyph is not None:
                        # Sync-free GPU replacement (avoids need_pg.any() GPU->CPU stall on MPS/ROCm/CUDA).
                        pg = prev_glyph.clamp(min=0)
                        has_pg = prev_glyph >= 0
                        in_top = (cand_idx == pg[..., None]).any(dim=-1)
                        need_pg = has_pg & ~in_top
                        pg_rel = relative.gather(-1, pg[..., None])[..., 0]
                        cand_idx = cand_idx.clone()
                        cand_rel = cand_rel.clone()
                        cand_idx[..., -1] = torch.where(need_pg, pg, cand_idx[..., -1])
                        cand_rel[..., -1] = torch.where(need_pg, pg_rel, cand_rel[..., -1])
                    cand_logits = self.net.score_candidates(
                        cell_h, cell_out, err_mod, keep, cand_idx, cand_rel,
                        prev_glyph=prev_glyph, keep_bias=self.keep_bias,
                    )
                    best_k = cand_logits.argmax(-1)
                    glyph = cand_idx.gather(-1, best_k[..., None])[..., 0]
                else:
                    base, keep, hold = self.net.forward_heads(hidden, relative)
                    eff_keep = keep + self.keep_bias if self.keep_bias != 0.0 else keep
                    glyph = with_keep(base, eff_keep, prev_glyph).argmax(-1)
                fg_lab_c, bg_lab_c = glyph_colours_chosen(cache, glyph)
                fg_c, bg_c = self.net.refine_colours(hidden.float(), fg_lab_c, bg_lab_c)
                if prev_cells is not None:
                    skip_t = hold > 0
                    prev_fg_t = getattr(self, "_prev_fg_t", None)
                    prev_bg_t = getattr(self, "_prev_bg_t", None)
                    if prev_fg_t is None or prev_fg_t.shape != fg_c.shape or prev_fg_t.device != device:
                        prev_fg_t = torch.from_numpy(np.ascontiguousarray(prev_cells.fg)).to(device, torch.float32)[None] / 255.0
                        prev_bg_t = torch.from_numpy(np.ascontiguousarray(prev_cells.bg)).to(device, torch.float32)[None] / 255.0
                    glyph = torch.where(skip_t, prev_glyph, glyph)
                    fg_c = torch.where(skip_t[..., None], prev_fg_t, fg_c)
                    bg_c = torch.where(skip_t[..., None], prev_bg_t, bg_c)
                    self.age = torch.where(skip_t, age + 1.0, torch.zeros_like(age))
                else:
                    self.age = age
                fg_u8_t = torch.round((fg_c * 255.0).clamp(0.0, 255.0)).to(torch.uint8)
                bg_u8_t = torch.round((bg_c * 255.0).clamp(0.0, 255.0)).to(torch.uint8)
                fg_q_t = fg_u8_t.float() / 255.0
                bg_q_t = bg_u8_t.float() / 255.0
                self._prev_fg_t = fg_q_t
                self._prev_bg_t = bg_q_t
                next_shown = self._render_shown_device(glyph, fg_q_t, bg_q_t)
                cells = Cells(glyph[0].cpu().numpy(), fg_u8_t[0].cpu().numpy(), bg_u8_t[0].cpu().numpy())
                self.prev = (images, next_shown, glyph, cells)
                return cells
            else:
                kwargs = {"state": self.state, "prev_glyph": prev_glyph, "age": age}
                if self.version >= 3:
                    kwargs["lam"] = self.lam
                out = self.net.forward_step(images, prev_images, prev_shown, **kwargs)
                self.state = out["next_state"]
                keep, hold = out["keep"], out["hold"]
                if getattr(self.net, "use_rerank", False):
                    cand_logits = self.net.score_candidates(
                        out["cell_h"], out["cell_out"], out["err_mod"], keep,
                        out["cand_idx"], out["cand_rel"], prev_glyph=prev_glyph, keep_bias=self.keep_bias,
                    ).masked_fill(~out["cand_valid"], -1e9)
                    best_k = cand_logits.argmax(-1)
                    glyph = out["cand_idx"].gather(-1, best_k[..., None])[..., 0]
                else:
                    base = out["base"]
                    eff_keep = keep + self.keep_bias if self.keep_bias != 0.0 else keep
                    glyph = with_keep(base, eff_keep, prev_glyph).argmax(-1)
                index = glyph[..., None, None].expand(*glyph.shape, 1, 3)
                fg_lab_c = out["fg_lab"].gather(3, index)[..., 0, :]
                bg_lab_c = out["bg_lab"].gather(3, index)[..., 0, :]
                fg_c, bg_c = self.net.refine_colours(out["hidden"], fg_lab_c, bg_lab_c)
            cells = Cells(
                glyph[0].cpu().numpy(),
                to_uint8((fg_c[0] * 255).cpu().numpy()),
                to_uint8((bg_c[0] * 255).cpu().numpy()),
            )
        else:
            base, keep, hold, fg, bg = self.net(images, prev_images, prev_shown)
            eff_keep = keep + self.keep_bias if self.keep_bias != 0.0 else keep
            glyph = with_keep(base, eff_keep, prev_glyph).argmax(-1)
            index = glyph[..., None, None].expand(*glyph.shape, 1, 3)

            def chosen(colours):
                return to_uint8((colours.gather(3, index)[0, :, :, 0] * 255).cpu().numpy())

            cells = Cells(glyph[0].cpu().numpy(), chosen(fg), chosen(bg))
            age = None

        if prev_cells is not None:
            skip_t = hold > 0
            skip = skip_t[0].cpu().numpy()
            cells = Cells(
                np.where(skip, prev_cells.glyph, cells.glyph),
                np.where(skip[..., None], prev_cells.fg, cells.fg),
                np.where(skip[..., None], prev_cells.bg, cells.bg),
            )
            glyph = torch.from_numpy(cells.glyph).to(glyph.device)[None]
            if self.is_v2:
                self.age = torch.where(skip_t, age + 1.0, torch.zeros_like(age))
            self.keep_sum += keep.sum().item()
            self.held += (glyph == prev_glyph).sum().item()
            self.skipped += int(skip.sum())
            self.cells += glyph.numel()
        elif self.is_v2:
            self.age = age

        if self.fast_fallback and self.is_v2 and hasattr(self.net, "masks"):
            fg_shown = torch.from_numpy(cells.fg).to(device, torch.float32)[None] / 255.0
            bg_shown = torch.from_numpy(cells.bg).to(device, torch.float32)[None] / 255.0
            next_shown = self._render_shown_device(glyph, fg_shown, bg_shown)
        else:
            next_shown = to_tensor(self._render_cells(cells)[None], images.device)
        self.prev = (images, next_shown, glyph, cells)
        return cells
