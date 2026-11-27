"""IEC 61966-2-1 sRGB <-> linear RGB <-> Bjorn Ottosson Oklab color conversions in PyTorch and NumPy."""

import numpy as np
import torch


def _cbrt_torch(x):
    """Cube root with 1 Newton-Raphson step and zero-safe autograd at 0."""
    nonzero = x.abs() > 1e-24
    safe = torch.where(nonzero, x.abs(), torch.ones_like(x))
    y = safe.pow(1.0 / 3.0)
    y = (2.0 * y + safe / (y * y)) / 3.0
    return torch.where(nonzero, x.sign() * y, torch.zeros_like(x))


def srgb_to_linear(srgb):
    """IEC 61966-2-1 transfer function: sRGB float32 [0, 1] -> linear RGB."""
    return torch.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(linear):
    """Inverse IEC 61966-2-1 transfer function: linear RGB -> sRGB (unclamped outside [0, 1])."""
    return torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * (linear.clamp(min=0.0031308) ** (1.0 / 2.4)) - 0.055,
    )


def srgb_to_oklab(srgb):
    """Convert float32 sRGB (..., 3) in [0, 1] to Bjorn Ottosson Oklab (..., 3)."""
    lin = srgb_to_linear(srgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = _cbrt_torch(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = _cbrt_torch(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = _cbrt_torch(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return torch.stack(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ],
        dim=-1,
    )


def oklab_to_srgb(lab):
    """Convert Oklab (..., 3) to float32 sRGB (..., 3) (not clamped to [0, 1])."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    linear = torch.stack(
        [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ],
        dim=-1,
    )
    return linear_to_srgb(linear)


def srgb_to_linear_np(srgb):
    """IEC 61966-2-1 transfer function for float32 NumPy arrays."""
    srgb = np.asarray(srgb, dtype=np.float32)
    return np.where(
        srgb <= np.float32(0.04045),
        srgb / np.float32(12.92),
        ((np.maximum(srgb, np.float32(0.04045)) + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    ).astype(np.float32)


def linear_to_srgb_np(linear):
    """Inverse IEC 61966-2-1 transfer function for float32 NumPy arrays."""
    linear = np.asarray(linear, dtype=np.float32)
    return np.where(
        linear <= np.float32(0.0031308),
        np.float32(12.92) * linear,
        np.float32(1.055) * (np.maximum(linear, np.float32(0.0031308)) ** np.float32(1.0 / 2.4)) - np.float32(0.055),
    ).astype(np.float32)


def srgb_to_oklab_np(srgb):
    """Convert float32 sRGB (..., 3) in [0, 1] to Bjorn Ottosson Oklab (..., 3) in NumPy."""
    lin = srgb_to_linear_np(srgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.float32(0.4122214708) * r + np.float32(0.5363325363) * g + np.float32(0.0514459929) * b)
    m_ = np.cbrt(np.float32(0.2119034982) * r + np.float32(0.6806995451) * g + np.float32(0.1073969566) * b)
    s_ = np.cbrt(np.float32(0.0883024619) * r + np.float32(0.2817188376) * g + np.float32(0.6299787005) * b)
    return np.stack(
        [
            np.float32(0.2104542553) * l_ + np.float32(0.7936177850) * m_ - np.float32(0.0040720468) * s_,
            np.float32(1.9779984951) * l_ - np.float32(2.4285922050) * m_ + np.float32(0.4505937099) * s_,
            np.float32(0.0259040371) * l_ + np.float32(0.7827717662) * m_ - np.float32(0.8086757660) * s_,
        ],
        axis=-1,
    ).astype(np.float32)


def oklab_to_srgb_np(lab):
    """Convert Oklab (..., 3) to float32 sRGB (..., 3) in NumPy (not clamped to [0, 1])."""
    lab = np.asarray(lab, dtype=np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + np.float32(0.3963377774) * a + np.float32(0.2158037573) * b
    m_ = L - np.float32(0.1055613458) * a - np.float32(0.0638541728) * b
    s_ = L - np.float32(0.0894841775) * a - np.float32(1.2914855480) * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    linear = np.stack(
        [
            np.float32(4.0767416621) * l - np.float32(3.3077115913) * m + np.float32(0.2309699292) * s,
            np.float32(-1.2684380046) * l + np.float32(2.6097574011) * m - np.float32(0.3413193965) * s,
            np.float32(-0.0041960863) * l - np.float32(0.7034186147) * m + np.float32(1.7076147010) * s,
        ],
        axis=-1,
    ).astype(np.float32)
    return linear_to_srgb_np(linear)


def _to_float_srgb_np(image):
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / np.float32(255.0)
    return arr.astype(np.float32)


def oklab_delta_e_np(a, b):
    """Per-pixel Euclidean distance in Oklab between uint8 or float32 [0, 1] sRGB images."""
    lab_a = srgb_to_oklab_np(_to_float_srgb_np(a))
    lab_b = srgb_to_oklab_np(_to_float_srgb_np(b))
    diff = lab_a - lab_b
    return np.sqrt(np.sum(diff * diff, axis=-1))
