"""Glyph network v2: 2D strided pixel encoder, ConvNeXt + ConvGRU backbone, mask-aware glyph head, and Oklab colour refinement."""

import math

import numpy as np
import torch
from torch import nn

from aniterm.baselines import to_uint8
from aniterm.cells import Cells, render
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
        pix = torch.cat([images * 2.0 - 1.0, images - prev_images, images - prev_shown], dim=-1)
        enc = self.pixel_enc(pix.permute(0, 3, 1, 2))

        rmse = errors_oklab.clamp(min=0).sqrt()
        min_rmse = rmse.amin(-1)
        std_rmse = rmse.std(-1)
        if rmse.shape[-1] >= 2:
            top2 = rmse.topk(2, dim=-1, largest=False).values
            gap_to_2nd = top2[..., 1] - top2[..., 0]
        else:
            gap_to_2nd = torch.zeros_like(min_rmse)
        if prev_glyph is not None:
            prev_rel = relative.gather(-1, prev_glyph[..., None])[..., 0].clamp(max=10.0) / 5.0
        else:
            prev_rel = torch.zeros_like(min_rmse)
        if age is not None:
            age_feat = torch.log1p(age.to(images.dtype).clamp(min=0.0)) / 3.0
        else:
            age_feat = torch.zeros_like(min_rmse)

        summary = torch.stack(
            [min_rmse * 10.0, std_rmse * 10.0, gap_to_2nd * 10.0, prev_rel, age_feat],
            dim=1,
        )
        x = self.cell_proj(torch.cat([enc, summary], dim=1))
        x = self.blocks(x)
        hidden = self.gru(x, state)
        return hidden, hidden

    def forward_heads(self, hidden, relative):
        """Compute base glyph logits, bounded keep bonus, and hold logits from recurrent hidden state."""
        spatial_emb = self.glyph_spatial_head(hidden).permute(0, 2, 3, 1)
        spatial_logits = torch.matmul(spatial_emb, self.mask_basis)
        err_mod = self.err_mod_head(hidden).permute(0, 2, 3, 1)
        err_res = err_mod[..., :1] * relative + err_mod[..., 1:2] * (1.0 / (1.0 + relative.clamp(min=0.0)))
        base = -self.prior_scale * relative + spatial_logits + err_res
        keep = KEEP_MAX * torch.sigmoid(self.keep_head(hidden)[:, 0])
        hold = self.hold_head(hidden)[:, 0]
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


def is_v2_state(state):
    """Whether a checkpoint state dict belongs to GlyphNet v2 rather than legacy GlyphNetV1."""
    return "pixel_enc.0.weight" in state or "gru.gates.weight" in state


def net_size(state):
    """(width, depth) of the GlyphNet (v1 or v2) a state dict was saved from."""
    if is_v2_state(state):
        depth = sum(key.endswith(".dw.weight") for key in state)
        return state["cell_proj.weight"].shape[0], depth
    depth = sum(key.endswith(".body.0.weight") for key in state)
    return state["stem.weight"].shape[0], depth


def load_state_into(net, state, path="<state>"):
    """Load an already-deserialized state dict into net, validating version and allowed missing keys."""
    is_v2_net = getattr(net, "version", 1) >= 2
    if is_v2_net != is_v2_state(state):
        raise RuntimeError(f"checkpoint {path} version mismatch for {type(net).__name__}")
    missing, unexpected = net.load_state_dict(state, strict=False)
    allowed_missing = () if is_v2_net else ("hold_head.",)
    if unexpected or any(not key.startswith(allowed_missing) for key in missing):
        raise RuntimeError(
            f"checkpoint {path} does not fit {type(net).__name__}: missing {missing}, unexpected {unexpected}"
        )
    return net


def load_into(net, path, device):
    """Load a checkpoint securely (weights_only=True); v1 checkpoints without hold_head keep its init."""
    state = torch.load(path, map_location=device, weights_only=True)
    return load_state_into(net, state, path)


def load_net(path, device="cuda"):
    """Auto-detect v1 vs v2 checkpoint in a single weights_only=True load and rebuild the matching network."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    width, depth = net_size(state)
    if is_v2_state(state):
        n_glyphs = state["masks"].shape[0] if "masks" in state else N_GLYPHS
        net = GlyphNet(width, depth, n_glyphs=n_glyphs).to(device)
    else:
        n_glyphs = state["glyph_head.weight"].shape[0]
        net = GlyphNetV1(width, depth, n_glyphs=n_glyphs).to(device)
    return load_state_into(net, state, path).eval()


def to_tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32) / 255


class NetRenderer:
    """Renders a frame sequence with GlyphNet (v1 or v2), carrying ConvGRU state, staleness age,
    and closed-loop sync_shown support."""

    def __init__(self, net):
        self.net = net
        self.is_v2 = getattr(net, "version", 1) >= 2
        self.prev = None
        self.state = None
        self.age = None
        self.keep_sum, self.held, self.skipped, self.cells = 0.0, 0, 0, 0

    def reset(self):
        """Reset temporal history, ConvGRU hidden state, and cell staleness counters."""
        self.prev = None
        self.state = None
        self.age = None

    @torch.no_grad()
    def sync_shown(self, shown_cells):
        """Update prev_shown, prev_glyph, and prev_cells from the terminal's tolerance-snapped Cells."""
        if self.prev is None or shown_cells is None:
            return
        prev_images, _, _, prev_cells = self.prev
        if prev_cells is None or shown_cells.glyph.shape != prev_cells.glyph.shape:
            return
        device = prev_images.device
        prev_shown = to_tensor(render(shown_cells)[None], device)
        prev_glyph = torch.from_numpy(np.ascontiguousarray(shown_cells.glyph, dtype=np.int64)).to(device)[None]
        self.prev = (prev_images, prev_shown, prev_glyph, shown_cells)

    @torch.no_grad()
    def __call__(self, image):
        device = next(self.net.parameters()).device
        images = to_tensor(image[None], device)
        # The first frame has no history, so it stands in as its own previous frame and output, with no glyph.
        prev_images, prev_shown, prev_glyph, prev_cells = self.prev or (images, images, None, None)

        if self.is_v2:
            rows, cols = image.shape[0] // CELL_H, image.shape[1] // CELL_W
            age = self.age if self.age is not None else torch.zeros(1, rows, cols, device=device, dtype=torch.float32)
            out = self.net.forward_step(
                images, prev_images, prev_shown,
                state=self.state, prev_glyph=prev_glyph, age=age,
            )
            self.state = out["next_state"]
            base, keep, hold = out["base"], out["keep"], out["hold"]
            glyph = with_keep(base, keep, prev_glyph).argmax(-1)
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
            glyph = with_keep(base, keep, prev_glyph).argmax(-1)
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

        self.prev = (images, to_tensor(render(cells)[None], images.device), glyph, cells)
        return cells
