"""Train GlyphNet on Sol Levante: blurred-MSE + edge loss for sharpness, plus a pop penalty for stability.

Usage: python -m aniterm.train --out runs/NAME [--steps N] [--pop-weight L]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aniterm.baselines import HysteresisRenderer, exact_cells
from aniterm.cells import render
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.harness import HYSTERESIS_TOL
from aniterm.metrics import VISIBLE_CHANGE, edge_counts, edge_f1, temporal_sums
from aniterm.net import GlyphNet, NetRenderer, reference_logits, to_tensor, with_keep
from aniterm.soft_render import draw, glyph_masks, to_blocks

FRAMES = Path("~/datasets/aniterm/frames/sol_levante_960x540.rgb").expanduser()
HEIGHT, WIDTH = 540, 960
ANIMATION = (312, 4416)  # frames 13-184 s; the rest of the film is black or scrolling credits
HELD_OUT = (2054, 2466)  # 85.6-102.7 s, a mix of fast and medium motion
VAL_CLIPS, VAL_CLIP_FRAMES = 16, 24
CROP_H, CROP_W = 240, 240
BLUR_SIGMA = (6.0, 3.0)  # (y, x) pixels: half a 12x6 cell, so neighbouring cells blend as at viewing distance
EDGE_WEIGHT = 1.0
BLUR_WEIGHT = 100.0


def load_frames(path=FRAMES):
    return np.memmap(path, np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)


def split(frames):
    """Training segments of the animation on either side of the held-out block, and the block itself."""
    (start, end), (val_start, val_end) = ANIMATION, HELD_OUT
    return [frames[start:val_start], frames[val_end:end]], frames[val_start:val_end]


def random_sequences(segments, batch, length, rng):
    """(batch, length, CROP_H, CROP_W, 3) crops of consecutive frames, the same window in each."""
    sizes = np.array([len(s) - length + 1 for s in segments])
    out = np.empty((batch, length, CROP_H, CROP_W, 3), np.uint8)
    for i in range(batch):
        frames = segments[rng.choice(len(segments), p=sizes / sizes.sum())]
        f = rng.integers(len(frames) - length + 1)
        y, x = rng.integers(HEIGHT - CROP_H + 1), rng.integers(WIDTH - CROP_W + 1)
        crop = frames[f:f + length, y:y + CROP_H, x:x + CROP_W]
        out[i] = crop[:, :, ::-1] if rng.random() < 0.5 else crop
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


def sharpness_map(rendered, source):
    """Per-pixel blurred squared error plus edge error of (B, H, W, 3) images in [0, 1], shape (B, H, W)."""
    r, s = rendered.permute(0, 3, 1, 2), source.permute(0, 3, 1, 2)
    blurred = ((blur(r) - blur(s)) ** 2).mean(1)
    edge = (sobel(r) - sobel(s)).abs().mean(1)
    return BLUR_WEIGHT * blurred + EDGE_WEIGHT * edge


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


def tau_at(step, steps):
    return 1.0 * (0.3 / 1.0) ** (step / steps)


def straight_through(logits, tau, noise):
    """One-hot glyph weights forward, softmax gradients backward; noise scales the Gumbel perturbation."""
    gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-10, 1 - 1e-10)))
    perturbed = logits + noise * gumbel
    soft = torch.softmax(perturbed / tau, -1)
    hard = F.one_hot(perturbed.argmax(-1), logits.shape[-1]).float()
    return hard - soft.detach() + soft


def straight_through_loss(net, seq, masks, args, tau):
    """Sharpness and pop losses with glyphs trained through straight-through gradients."""
    prev_shown, prev_glyph, loss = seq[:, 0], None, 0.0
    for t in range(args.unroll):
        prev_src = seq[:, max(t - 1, 0)]
        base, keep, fg, bg = net(seq[:, t], prev_src, prev_shown)
        weights = straight_through(with_keep(base, keep, prev_glyph), tau, args.noise)
        shown = draw(weights, fg, bg, masks)
        loss = loss + sharpness_loss(shown, seq[:, t]) / args.unroll
        if t > 0:
            loss = loss + args.pop_weight * pop_penalty(prev_src, seq[:, t], prev_shown, shown) / (args.unroll - 1)
        prev_shown, prev_glyph = shown, weights.detach().argmax(-1)
    return loss


def discounted_returns(rewards, gamma):
    """(T, ...) per-step rewards -> (T, ...) returns, each step also credited with discounted later rewards."""
    returns, running = torch.empty_like(rewards), torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def group_advantages(returns, group):
    """(T, B*G, rows, cols) returns -> advantages relative to the mean of each cell's G rollouts, unit scale."""
    grouped = returns.reshape(returns.shape[0], -1, group, *returns.shape[2:])
    advantages = (grouped - grouped.mean(2, keepdim=True)).reshape(returns.shape)
    return advantages / (advantages.std() + 1e-8)


def grpo_loss(net, seq, masks, args):
    """Policy-gradient loss on sampled glyphs from per-cell rewards, plus ordinary losses for the colours."""
    seq = seq.repeat_interleave(args.group, 0)
    prev_shown, prev_glyph, colour_loss, kl, log_probs, rewards = seq[:, 0], None, 0.0, 0.0, [], []
    for t in range(args.unroll):
        prev_src = seq[:, max(t - 1, 0)]
        base, keep, fg, bg = net(seq[:, t], prev_src, prev_shown)
        policy = torch.distributions.Categorical(logits=with_keep(base, keep, prev_glyph))
        # The anchor holds only the base logits to the exact solver; the keep bonus is shaped by reward alone,
        # since anchoring it too would penalise the very stickiness it exists to learn.
        reference = torch.distributions.Categorical(logits=reference_logits(seq[:, t]))
        anchored = torch.distributions.Categorical(logits=base)
        kl = kl + torch.distributions.kl_divergence(anchored, reference).mean() / args.unroll
        glyph = policy.sample()
        shown = draw(F.one_hot(glyph, base.shape[-1]).float(), fg, bg, masks)
        sharpness = cell_mean(sharpness_map(shown, seq[:, t]))
        colour_loss = colour_loss + sharpness.mean() / args.unroll
        reward = -sharpness.detach()
        if t > 0:
            calm = cell_change(prev_src, seq[:, t]) < VISIBLE_CHANGE / 255
            popped = calm & (cell_change(prev_shown, shown).detach() > VISIBLE_CHANGE / 255)
            reward = reward - args.pop_reward * popped.float()
            colour_loss = colour_loss + args.pop_weight * pop_penalty(prev_src, seq[:, t], prev_shown, shown) / (args.unroll - 1)
        log_probs.append(policy.log_prob(glyph))
        rewards.append(reward)
        prev_shown, prev_glyph = shown, glyph
    advantages = group_advantages(discounted_returns(torch.stack(rewards), args.gamma), args.group)
    return -(advantages * torch.stack(log_probs)).mean() + args.kl * kl + colour_loss


class Tally:
    """Running sharpness and stability totals for one renderer on validation clips."""

    def __init__(self):
        self.loss, self.frames = 0.0, 0
        self.edges, self.temporal = np.zeros(4), np.zeros(4)

    def add(self, source, out, prev_source, prev_out, device):
        no_ignore = np.zeros(source.shape[:2], bool)
        self.loss += sharpness_loss(to_tensor(out[None], device), to_tensor(source[None], device)).item()
        self.frames += 1
        self.edges += edge_counts(source, out, no_ignore)
        if prev_source is not None:
            self.temporal += temporal_sums(prev_source, source, prev_out, out, no_ignore)

    def summary(self):
        return {"loss": round(self.loss / self.frames, 5), "edge_f1": round(float(edge_f1(self.edges)), 4),
                "pop_pct": round(float(100 * self.temporal[2] / max(self.temporal[3], 1)), 3)}


@torch.no_grad()
def validate(net, clips, device):
    """Sharpness and pop rate of the net, run recurrently, and of the exact and hysteresis baselines."""
    net.eval()
    tallies = {"net": Tally(), "exact": Tally(), "hysteresis": Tally()}
    keep_sum, held, cells = 0.0, 0, 0
    for clip in clips:
        renderers = {"net": NetRenderer(net), "exact": exact_cells, "hysteresis": HysteresisRenderer(HYSTERESIS_TOL)}
        prev = {name: None for name in renderers}
        for i, frame in enumerate(clip):
            for name, fn in renderers.items():
                out = render(fn(frame))
                tallies[name].add(frame, out, clip[i - 1] if i else None, prev[name], device)
                prev[name] = out
        keep_sum, held, cells = (keep_sum + renderers["net"].keep_sum, held + renderers["net"].held,
                                 cells + renderers["net"].cells)
    net.train()
    summary = {name: t.summary() for name, t in tallies.items()}
    summary["net"].update(keep_mean=round(keep_sum / max(cells, 1), 4), held_pct=round(100 * held / max(cells, 1), 2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--pop-weight", type=float, default=1.0)
    parser.add_argument("--unroll", type=int, default=8, help="frames the net renders in sequence per sample")
    parser.add_argument("--noise", type=float, default=1.0, help="Gumbel noise scale; 0 is plain straight-through")
    parser.add_argument("--group", type=int, default=0, help="glyph rollouts per sequence for GRPO; 0 = straight-through")
    parser.add_argument("--pop-reward", type=float, default=0.05, help="GRPO reward lost per visible pop")
    parser.add_argument("--gamma", type=float, default=0.5, help="GRPO discount on later rewards")
    parser.add_argument("--kl", type=float, default=0.0, help="GRPO penalty on KL from the exact-solver policy")
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_segments, val_frames = split(load_frames())
    starts = np.linspace(0, len(val_frames) - VAL_CLIP_FRAMES, VAL_CLIPS).astype(int)
    val_clips = [val_frames[s:s + VAL_CLIP_FRAMES] for s in starts]
    net = GlyphNet().to(device)
    masks = glyph_masks(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    log = []

    for step in range(args.steps + 1):
        if step % 1000 == 0 or step == args.steps:
            entry = {"step": step, **validate(net, val_clips, device)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            torch.save(net.state_dict(), args.out / f"net_{step}.pt")
        if step == args.steps:
            break
        # Rendered as at playback: the first frame is its own history, then each output feeds the next frame.
        seq = to_tensor(random_sequences(train_segments, args.batch, args.unroll, rng), device)
        if args.group:
            loss = grpo_loss(net, seq, masks, args)
        else:
            loss = straight_through_loss(net, seq, masks, args, tau_at(step, args.steps))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    (args.out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
