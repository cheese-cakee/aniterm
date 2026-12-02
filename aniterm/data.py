"""Multi-film CC-BY training data loader and on-the-fly GPU procedural anime stress generator for aniterm v3.

All public training material is CC-BY only (Sol Levante excluding HELD_OUT + Blender Open Movies).
Commercial clips stay strictly in data/private/ for local-only evaluation.
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HEIGHT, WIDTH = 540, 960
ANIMATION = (312, 4416)  # Sol Levante animation body (excludes opening black & closing credits)
HELD_OUT = (2054, 2466)  # Sol Levante held-out test block (NEVER trained on)

# Default sampling weights favoring 2D hand-drawn / cel-ink films while keeping broad motion & gradient diversity.
FILM_WEIGHTS = {
    "sol_levante_960x540.rgb": 0.28,
    "hero_960x540.rgb": 0.20,
    "wing_it_960x540.rgb": 0.14,
    "charge_960x540.rgb": 0.12,
    "sprite_fright_960x540.rgb": 0.10,
    "spring_960x540.rgb": 0.08,
    "sintel_960x540.rgb": 0.08,
}

# Explicit (start_frac, end_frac) trim windows skipping title cards and scrolling end credits on Blender films.
FILM_TRIMS = {
    "hero_960x540.rgb": (0.04, 0.88),
    "wing_it_960x540.rgb": (0.04, 0.85),
    "charge_960x540.rgb": (0.04, 0.86),
    "sprite_fright_960x540.rgb": (0.03, 0.84),
    "spring_960x540.rgb": (0.03, 0.85),
    "sintel_960x540.rgb": (0.03, 0.84),
}


def load_rgb_memmap(path, height=HEIGHT, width=WIDTH):
    path = Path(path)
    frame_bytes = height * width * 3
    n_frames = path.stat().st_size // frame_bytes
    if n_frames <= 0:
        raise ValueError(f"{path} is too small for {width}x{height} rgb24 frames")
    return np.memmap(path, np.uint8, "r", shape=(n_frames, height, width, 3))


def load_public_corpus(frames_dir):
    """Load Sol Levante train/val splits plus any extra CC-BY 960x540 .rgb films in frames_dir.

    Returns (train_segments, segment_weights, val_frames, loaded_names).
    Sol Levante's HELD_OUT = (2054, 2466) is ALWAYS strictly excluded from train_segments.
    """
    frames_dir = Path(frames_dir).expanduser()
    sol_path = frames_dir / "sol_levante_960x540.rgb"
    if not sol_path.exists():
        raise FileNotFoundError(f"Required Sol Levante frames not found at {sol_path}")
    sol = load_rgb_memmap(sol_path)
    (start, end), (val_start, val_end) = ANIMATION, HELD_OUT
    sol_a = sol[start:val_start]
    sol_b = sol[val_end:end]
    val_frames = sol[val_start:val_end]

    sol_w = FILM_WEIGHTS["sol_levante_960x540.rgb"]
    frac_a = len(sol_a) / max(len(sol_a) + len(sol_b), 1)
    segments = [sol_a, sol_b]
    weights = [sol_w * frac_a, sol_w * (1.0 - frac_a)]
    loaded = [f"sol_levante({len(sol_a) + len(sol_b)}f)"]

    for rgb_path in sorted(frames_dir.glob("*_960x540.rgb")):
        if rgb_path.name == "sol_levante_960x540.rgb":
            continue
        arr = load_rgb_memmap(rgb_path)
        lo_f, hi_f = FILM_TRIMS.get(rgb_path.name, (0.05, 0.85))
        s0, s1 = int(len(arr) * lo_f), int(len(arr) * hi_f)
        if s1 - s0 < 64:
            continue
        segments.append(arr[s0:s1])
        weights.append(FILM_WEIGHTS.get(rgb_path.name, 0.08))
        loaded.append(f"{rgb_path.stem.replace('_960x540', '')}({s1 - s0}f)")

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    return segments, w_arr, val_frames, loaded


def _sample_cadence_indices(n_frames, length, rng, augment):
    if not augment or n_frames <= length:
        f = int(rng.integers(max(1, n_frames - length + 1)))
        return np.arange(f, f + length) % n_frames

    mode = rng.random()
    if mode < 0.50:
        f = int(rng.integers(n_frames - length + 1))
        idx = np.arange(f, f + length)
    elif mode < 0.82:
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
    gamma = float(rng.uniform(0.85, 1.15))
    contrast = float(rng.uniform(0.85, 1.15))
    brightness = float(rng.uniform(-0.06, 0.06))
    tint = rng.uniform(0.95, 1.05, size=3)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    base = np.power(x, gamma)
    vals = ((base - 0.5) * contrast + 0.5 + brightness)[None, :] * tint[:, None]
    return np.clip(np.rint(vals * 255.0), 0, 255).astype(np.uint8)


def sample_film_clips(segments, weights, batch, length, rng, crop_h=240, crop_w=240, augment=True,
                      hard_cut_prob=0.12):
    """Sample (batch, length, crop_h, crop_w, 3) uint8 clips from the multi-film CC-BY corpus.

    Includes optional synthetic hard-cut splices (for training Flow2x cut-gating) and random 2x zoom crops
    (for multi-scale generalization across 11pt, 6pt, and 3pt).
    """
    out = np.empty((batch, length, crop_h, crop_w, 3), np.uint8)
    n_segs = len(segments)
    for i in range(batch):
        seg_i = int(rng.choice(n_segs, p=weights))
        frames = segments[seg_i]
        seg_h, seg_w = frames.shape[1:3]
        idx = _sample_cadence_indices(len(frames), length, rng, augment)
        y = int(rng.integers(seg_h - crop_h + 1))
        x = int(rng.integers(seg_w - crop_w + 1))
        crop = np.array(frames[idx, y:y + crop_h, x:x + crop_w], copy=True)

        # Occasional hard scene cut mid-clip so Flow2x learns to drop conf -> 0 cleanly on cuts.
        if augment and length >= 4 and rng.random() < hard_cut_prob:
            cut_t = int(rng.integers(1, length - 1))
            seg_j = int(rng.choice(n_segs, p=weights))
            f2 = segments[seg_j]
            idx2 = _sample_cadence_indices(len(f2), length - cut_t, rng, augment)
            y2 = int(rng.integers(f2.shape[1] - crop_h + 1))
            x2 = int(rng.integers(f2.shape[2] - crop_w + 1))
            crop[cut_t:] = f2[idx2, y2:y2 + crop_h, x2:x2 + crop_w]

        if augment:
            if rng.random() < 0.5:
                crop = crop[:, :, ::-1]
            if rng.random() < 0.5:
                crop = crop[:, ::-1, :]
            if rng.random() < 0.7:
                lut = _color_jitter_lut(rng)
                for ch in range(3):
                    crop[..., ch] = lut[ch, crop[..., ch]]
        out[i] = crop
    return out


@torch.no_grad()
def generate_procedural_anime_clips(batch, length, crop_h, crop_w, device):
    """On-the-fly GPU procedural anime stress generator (<2 ms, zero disk):
    smooth drifting gradients/radial bloom, crisp 1-2px anti-aliased cel-ink shapes & speedlines,
    analytic affine camera pans, anime on-2s/3s foreground cadence, and hard cuts/sakuga flashes.

    Returns (batch, length, crop_h, crop_w, 3) float32 in [0, 1] quantized to uint8-exact levels.
    """
    if batch <= 0:
        return torch.empty(0, length, crop_h, crop_w, 3, device=device, dtype=torch.float32)

    ys = torch.linspace(-1.0, 1.0, crop_h, device=device).view(1, 1, crop_h, 1)
    xs = torch.linspace(-1.0, 1.0, crop_w, device=device).view(1, 1, 1, crop_w)
    px_scale = 2.0 / float(min(crop_h, crop_w))

    # Clip-consistent smooth background gradient + radial bloom drifting under analytic pan velocity.
    c0 = torch.rand(batch, 1, 1, 1, 3, device=device) * 0.85 + 0.05
    c1 = torch.rand(batch, 1, 1, 1, 3, device=device) * 0.85 + 0.05
    angle = torch.rand(batch, 1, 1, 1, device=device) * (2.0 * math.pi)
    vx = (torch.rand(batch, 1, 1, 1, device=device) * 2.0 - 1.0) * 0.08  # ~1-3 cells/frame pan
    vy = (torch.rand(batch, 1, 1, 1, device=device) * 2.0 - 1.0) * 0.08
    t_idx = torch.arange(length, device=device, dtype=torch.float32).view(1, length, 1, 1)

    # Background moves smoothly every frame (1s); foreground cels randomly step on 1s, 2s, or 3s!
    cadence = torch.randint(1, 4, (batch, 1, 1, 1), device=device, dtype=torch.float32)
    t_fg = torch.floor(t_idx / cadence) * cadence

    x_bg = xs - vx * t_idx
    y_bg = ys - vy * t_idx
    proj = (x_bg * torch.cos(angle) + y_bg * torch.sin(angle)) * 0.5 + 0.5
    grad_w = proj.clamp(0.0, 1.0).unsqueeze(-1)
    img = c0 * (1.0 - grad_w) + c1 * grad_w

    # Radial anime bloom / glow orb (teaches smooth multi-cell dithering).
    bx = (torch.rand(batch, 1, 1, 1, device=device) * 1.4 - 0.7) + vx * 0.5 * t_idx
    by = (torch.rand(batch, 1, 1, 1, device=device) * 1.4 - 0.7) + vy * 0.5 * t_idx
    br = torch.rand(batch, 1, 1, 1, device=device) * 0.5 + 0.25
    bloom_col = torch.rand(batch, 1, 1, 1, 3, device=device) * 0.6 + 0.4
    r2 = ((xs - bx) ** 2 + (ys - by) ** 2) / (br ** 2)
    bloom = torch.exp(-r2 * 2.5).unsqueeze(-1) * 0.55
    img = (img + bloom * bloom_col).clamp(0.0, 1.0)

    # 3 layered cel-shaded shapes with crisp 1-2px anti-aliased dark/colored anime ink outlines!
    for _ in range(3):
        cx = (torch.rand(batch, 1, 1, 1, device=device) * 1.4 - 0.7) + vx * 1.3 * t_fg
        cy = (torch.rand(batch, 1, 1, 1, device=device) * 1.4 - 0.7) + vy * 1.3 * t_fg
        rx = torch.rand(batch, 1, 1, 1, device=device) * 0.42 + 0.12
        ry = torch.rand(batch, 1, 1, 1, device=device) * 0.42 + 0.12
        theta = torch.rand(batch, 1, 1, 1, device=device) * math.pi
        dx = xs - cx
        dy = ys - cy
        ct, st = torch.cos(theta), torch.sin(theta)
        u = dx * ct + dy * st
        v = -dx * st + dy * ct
        # Mix ellipses and rounded cel boxes via Lp norm (p=2 ellipse, p=6 rounded box).
        is_box = (torch.rand(batch, 1, 1, 1, device=device) > 0.5)
        dist_ell = torch.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-6) - 1.0
        dist_box = torch.maximum(u.abs() / rx, v.abs() / ry) - 1.0
        sdf = torch.where(is_box, dist_box, dist_ell) * torch.minimum(rx, ry)

        fill_col = torch.rand(batch, 1, 1, 1, 3, device=device) * 0.9 + 0.05
        shadow_col = fill_col * 0.58  # two-tone anime cel shadow
        ink_col = torch.rand(batch, 1, 1, 1, 3, device=device) * 0.15  # dark ink outline
        ink_w = (torch.rand(batch, 1, 1, 1, device=device) * 1.5 + 1.0) * px_scale

        # Soft anti-aliased fill + shadow split + crisp ink stroke.
        fill_alpha = torch.sigmoid(-sdf / (0.65 * px_scale)).unsqueeze(-1)
        shadow_mask = torch.sigmoid((u + v * 0.6 - 0.05) / (0.8 * px_scale)).unsqueeze(-1)
        cel_col = fill_col * (1.0 - shadow_mask) + shadow_col * shadow_mask
        img = img * (1.0 - fill_alpha) + cel_col * fill_alpha

        ink_alpha = torch.sigmoid((ink_w - sdf.abs()) / (0.55 * px_scale)).unsqueeze(-1)
        img = img * (1.0 - ink_alpha) + ink_col * ink_alpha

    # Crisp diagonal anime speedlines / thin 1px ink strokes (25% of clips).
    has_lines = (torch.rand(batch, device=device) < 0.35)
    if has_lines.any():
        l_ang = torch.rand(batch, 1, 1, 1, device=device) * math.pi
        l_freq = torch.rand(batch, 1, 1, 1, device=device) * 14.0 + 6.0
        l_phase = torch.rand(batch, 1, 1, 1, device=device) * 6.28 + t_fg * 0.9
        coord = (xs * torch.cos(l_ang) + ys * torch.sin(l_ang)) * l_freq + l_phase
        stripe = torch.abs(torch.sin(coord))
        line_alpha = (torch.sigmoid((0.08 - stripe) / 0.025) * has_lines.view(batch, 1, 1, 1).float()).unsqueeze(-1)
        line_col = (torch.rand(batch, 1, 1, 1, 3, device=device) > 0.5).float()
        img = img * (1.0 - line_alpha * 0.9) + line_col * (line_alpha * 0.9)

    # Sakuga impact flash or hard color cut (15% of clips).
    if length >= 4:
        flash_mask = torch.rand(batch, device=device) < 0.15
        for b in torch.nonzero(flash_mask, as_tuple=False).flatten().tolist():
            ft = int(torch.randint(1, length - 1, (1,), device=device).item())
            if torch.rand(1, device=device).item() < 0.5:
                img[b, ft] = 1.0 - img[b, ft]  # impact invert frame
            else:
                img[b, ft:] = (1.0 - img[b, ft:]).roll(1, dims=-1)  # hard cut

    # Match exact uint8 quantization of real decoded video frames.
    return torch.round(img.clamp(0.0, 1.0) * 255.0) / 255.0


def mixed_training_batch(segments, weights, batch, length, rng, device, crop_h=240, crop_w=240,
                         proc_frac=0.25, augment=True):
    """Return (batch, length, crop_h, crop_w, 3) float32 CUDA clips mixing public CC-BY films + GPU procedural anime."""
    n_proc = int(round(batch * proc_frac)) if augment and proc_frac > 0 else 0
    n_film = batch - n_proc
    parts = []
    if n_film > 0:
        film_u8 = sample_film_clips(segments, weights, n_film, length, rng, crop_h=crop_h, crop_w=crop_w,
                                    augment=augment)
        parts.append(torch.from_numpy(film_u8).to(device, dtype=torch.float32) / 255.0)
    if n_proc > 0:
        parts.append(generate_procedural_anime_clips(n_proc, length, crop_h, crop_w, device))
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)
