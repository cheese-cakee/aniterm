"""Train GlyphNet on Sol Levante crops with a blurred-MSE + edge loss through the straight-through renderer.

Usage: python -m aniterm.train --out runs/NAME [--steps N]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aniterm.baselines import exact_cells
from aniterm.cells import render
from aniterm.metrics import edge_counts, edge_f1
from aniterm.net import GlyphNet, net_cells
from aniterm.soft_render import render_weighted

FRAMES = Path("~/datasets/aniterm/frames/sol_levante_960x540.rgb").expanduser()
HEIGHT, WIDTH = 540, 960
VAL_FRACTION = 0.1
CROP_H, CROP_W = 240, 240
BLUR_SIGMA = (6.0, 3.0)  # (y, x) pixels: half a 12x6 cell, so neighbouring cells blend as at viewing distance
EDGE_WEIGHT = 1.0
BLUR_WEIGHT = 100.0


def load_frames(path=FRAMES):
    return np.memmap(path, np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)


def split(frames):
    """Training frames and the held-out tail of the film."""
    cut = int(len(frames) * (1 - VAL_FRACTION))
    return frames[:cut], frames[cut:]


def random_crops(frames, batch, rng):
    out = np.empty((batch, CROP_H, CROP_W, 3), np.uint8)
    for i in range(batch):
        f = rng.integers(len(frames))
        y, x = rng.integers(HEIGHT - CROP_H + 1), rng.integers(WIDTH - CROP_W + 1)
        crop = frames[f, y:y + CROP_H, x:x + CROP_W]
        out[i] = crop[:, ::-1] if rng.random() < 0.5 else crop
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


def loss_fn(rendered, source):
    """(B, H, W, 3) images in [0, 1] -> scalar loss."""
    r, s = rendered.permute(0, 3, 1, 2), source.permute(0, 3, 1, 2)
    return BLUR_WEIGHT * F.mse_loss(blur(r), blur(s)) + EDGE_WEIGHT * F.l1_loss(sobel(r), sobel(s))


def tau_at(step, steps):
    return 1.0 * (0.3 / 1.0) ** (step / steps)


def to_tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device, torch.float32) / 255


@torch.no_grad()
def validate(net, frames, device):
    """Loss and edge F1 of the net and of the exact solver on held-out frames."""
    net.eval()
    result = {"net": [0.0, np.zeros(4)], "exact": [0.0, np.zeros(4)]}
    for frame in frames:
        source = to_tensor(frame[None], device)
        for name, cells in (("net", net_cells(net, frame)), ("exact", exact_cells(frame))):
            out = render(cells)
            result[name][0] += loss_fn(to_tensor(out[None], device), source).item() / len(frames)
            result[name][1] += edge_counts(frame, out, np.zeros(frame.shape[:2], bool))
    net.train()
    return {name: {"loss": round(loss, 5), "edge_f1": round(float(edge_f1(e)), 4)} for name, (loss, e) in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_frames, val_frames = split(load_frames())
    val_sample = val_frames[np.linspace(0, len(val_frames) - 1, 12).astype(int)]
    net = GlyphNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    log = []

    for step in range(args.steps + 1):
        if step % 500 == 0 or step == args.steps:
            entry = {"step": step, **validate(net, val_sample, device)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            torch.save(net.state_dict(), args.out / "net.pt")
        if step == args.steps:
            break
        source = to_tensor(random_crops(train_frames, args.batch, rng), device)
        weights = F.gumbel_softmax(net(source), tau=tau_at(step, args.steps), hard=True)
        loss = loss_fn(render_weighted(source, weights), source)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    (args.out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
