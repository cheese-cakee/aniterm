import numpy as np
import torch

from aniterm.oklab import (
    linear_to_srgb,
    linear_to_srgb_np,
    oklab_delta_e_np,
    oklab_to_srgb,
    oklab_to_srgb_np,
    srgb_to_linear,
    srgb_to_linear_np,
    srgb_to_oklab,
    srgb_to_oklab_np,
)


def _sample_srgb(seed=0):
    rng = np.random.default_rng(seed)
    random_rgb = rng.random((500, 3), dtype=np.float32)
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.04045, 0.04045, 0.04045],
            [0.02, 0.5, 0.98],
        ],
        dtype=np.float32,
    )
    return np.concatenate([corners, random_rgb], axis=0)


def test_torch_and_numpy_match_within_tolerance():
    srgb_np = _sample_srgb()
    srgb_pt = torch.from_numpy(srgb_np)

    lin_np = srgb_to_linear_np(srgb_np)
    lin_pt = srgb_to_linear(srgb_pt)
    assert np.abs(lin_pt.numpy() - lin_np).max() < 1e-6

    assert np.abs(linear_to_srgb(lin_pt).numpy() - linear_to_srgb_np(lin_np)).max() < 1e-6

    lab_np = srgb_to_oklab_np(srgb_np)
    lab_pt = srgb_to_oklab(srgb_pt)
    assert np.abs(lab_pt.numpy() - lab_np).max() < 1e-6

    # Same-input inverse agrees to < 1e-6 in linear space and < 5e-6 in dark-slope sRGB.
    rec_pt = oklab_to_srgb(lab_pt)
    rec_np_same = oklab_to_srgb_np(lab_pt.numpy())
    assert np.abs(srgb_to_linear_np(rec_pt.numpy()) - srgb_to_linear_np(rec_np_same)).max() < 1e-6
    assert np.abs(rec_pt.numpy() - rec_np_same).max() < 5e-6


def test_round_trip_error_below_1e5_in_linear_and_srgb_interior():
    srgb_np = _sample_srgb(seed=1)
    srgb_pt = torch.from_numpy(srgb_np)

    rec_lin_pt = linear_to_srgb(srgb_to_linear(srgb_pt))
    assert (rec_lin_pt - srgb_pt).abs().max().item() < 1e-6

    # In float32, linear round-trip is < 2e-6 everywhere; linear_to_srgb's 12.92x dark slope makes sRGB <= 2e-5 at 0.
    rec_lab_pt = oklab_to_srgb(srgb_to_oklab(srgb_pt))
    assert (srgb_to_linear(rec_lab_pt.clamp(0, 1)) - srgb_to_linear(srgb_pt)).abs().max().item() < 1e-5
    assert (rec_lab_pt - srgb_pt).abs().max().item() < 2e-5
    assert np.quantile((rec_lab_pt - srgb_pt).abs().numpy(), 0.99) < 1e-5

    rec_lab_np = oklab_to_srgb_np(srgb_to_oklab_np(srgb_np))
    assert np.abs(srgb_to_linear_np(np.clip(rec_lab_np, 0, 1)) - srgb_to_linear_np(srgb_np)).max() < 1e-5
    assert np.abs(rec_lab_np - srgb_np).max() < 2e-5


def test_autograd_is_finite_everywhere_including_zero_and_one():
    srgb = torch.tensor(
        [[0.0, 0.0, 0.0], [0.02, 0.04045, 0.1], [0.5, 0.7, 0.9], [1.0, 1.0, 1.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    rec = oklab_to_srgb(srgb_to_oklab(srgb))
    rec.sum().backward()
    assert torch.isfinite(srgb.grad).all()


def test_oklab_delta_e_np_supports_uint8_and_float32():
    rng = np.random.default_rng(2)
    a_u8 = rng.integers(0, 256, (12, 18, 3), dtype=np.uint8)
    b_u8 = rng.integers(0, 256, (12, 18, 3), dtype=np.uint8)
    assert np.all(oklab_delta_e_np(a_u8, a_u8) == 0.0)

    de_u8 = oklab_delta_e_np(a_u8, b_u8)
    de_f32 = oklab_delta_e_np(a_u8.astype(np.float32) / 255.0, b_u8.astype(np.float32) / 255.0)
    assert de_u8.shape == (12, 18)
    assert np.abs(de_u8 - de_f32).max() < 1e-6
    assert (de_u8 > 0).all()


def test_linear_preserves_highlight_energy_on_rim_light_over_dark_hair():
    # A 1px white rim light over 2px dark hair: 1/3 white [255,255,255], 2/3 dark [15,10,10].
    white = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    hair = np.array([15 / 255, 10 / 255, 10 / 255], dtype=np.float32)
    pixels = np.stack([white, hair, hair], axis=0)

    target_linear_energy = srgb_to_linear_np(pixels).mean()
    srgb_mean_energy = srgb_to_linear_np(pixels.mean(axis=0)).mean()
    linear_mean_energy = srgb_to_linear_np(linear_to_srgb_np(srgb_to_linear_np(pixels).mean(axis=0))).mean()

    # Gamma-encoded sRGB mean loses >60% of physical highlight energy; linear averaging preserves it exactly.
    assert abs(linear_mean_energy - target_linear_energy) < 1e-6
    assert srgb_mean_energy < 0.4 * target_linear_energy
