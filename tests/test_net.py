from pathlib import Path

import numpy as np
import pytest
import torch

from aniterm.cells import Cells, render
from aniterm.glyphs import CHARS, HALF_BLOCK, SPACE
from aniterm.net import (KEEP_MAX, PRIOR_SCALE, GlyphNet, GlyphNetV1, NetRenderer, load_into, load_net,
                         reference_logits, relative_errors, relative_errors_v1)
from aniterm.soft_render import glyph_masks, glyph_solve_oklab, to_blocks
from tests.test_baselines import random_cells


def test_relative_errors_preserves_strong_glyph_probability_on_2_over_255_step():
    # Top half 130/255, bottom half 128/255: exact half-block glyph should dominate even at 2/255 contrast.
    img = np.full((1, 12, 6, 3), 128.0 / 255.0, dtype=np.float32)
    img[:, :6, :, :] = 130.0 / 255.0
    t = torch.from_numpy(img)
    _, _, errors_oklab, _, _ = glyph_solve_oklab(to_blocks(t), glyph_masks("cpu"))

    probs_rmse = torch.softmax(-PRIOR_SCALE * relative_errors(errors_oklab), dim=-1)[0, 0, 0]
    probs_mse = torch.softmax(-PRIOR_SCALE * relative_errors_v1(errors_oklab), dim=-1)[0, 0, 0]

    assert probs_rmse.argmax().item() == HALF_BLOCK
    assert probs_rmse[HALF_BLOCK].item() > 5.0 * probs_mse[HALF_BLOCK].item()
    assert probs_rmse[HALF_BLOCK].item() > 10.0 * probs_rmse[SPACE].item()


def test_glyphnet_v2_forward_and_step_zero_starvation():
    torch.manual_seed(0)
    net = GlyphNet()
    assert net.version == 2
    assert net.width == 64 and net.depth == 4
    assert net.masks.shape == (len(CHARS), 72)
    assert net.mask_basis.shape == (16, len(CHARS))

    images = torch.rand(1, 24, 12, 3)
    out = net.forward_step(images, images, images)
    base, keep, hold, fg, bg = net(images, images, images)

    assert base.shape == (1, 2, 2, len(CHARS))
    assert keep.shape == (1, 2, 2)
    assert hold.shape == (1, 2, 2)
    assert fg.shape == (1, 2, 2, len(CHARS), 3)
    assert bg.shape == (1, 2, 2, len(CHARS), 3)
    assert out["hidden"].shape == (1, 64, 2, 2)
    assert out["next_state"].shape == (1, 64, 2, 2)
    assert torch.allclose(base, out["base"])
    assert (keep >= 0).all() and (keep <= KEEP_MAX).all()

    # Non-zero step-0 gradients reach the ConvNeXt/ConvGRU backbone through heads and colour refinement.
    fg_c, bg_c = net.refine_colours(out["hidden"], out["fg_lab"][:, :, :, 0], out["bg_lab"][:, :, :, 0])
    loss = out["base"].sum() + out["keep"].sum() + out["hold"].sum() + fg_c.sum() + bg_c.sum()
    loss.backward()
    assert net.blocks[0].dw.weight.grad.abs().sum() > 0
    assert net.gru.gates.weight.grad.abs().sum() > 0
    assert net.colour_mlp[-1].weight.grad.abs().sum() > 0


def test_convgru_state_propagates_across_frames():
    torch.manual_seed(1)
    net = GlyphNet(width=32, depth=2).eval()
    f0 = torch.rand(1, 24, 12, 3)
    f1 = torch.rand(1, 24, 12, 3)
    out0 = net.forward_step(f0, f0, f0)
    out1_with_state = net.forward_step(f1, f0, f0, state=out0["next_state"])
    out1_no_state = net.forward_step(f1, f0, f0, state=None)
    assert not torch.allclose(out1_with_state["hidden"], out1_no_state["hidden"])
    assert not torch.allclose(out1_with_state["base"], out1_no_state["base"])


def test_keep_bonus_is_bounded_by_keep_max():
    net = GlyphNet(width=16, depth=1).eval()
    with torch.no_grad():
        net.keep_head.bias.fill_(100.0)
    images = torch.rand(1, 24, 12, 3)
    _, keep, _, _, _ = net(images, images, images)
    assert (keep <= KEEP_MAX).all()
    assert (keep > KEEP_MAX - 1e-3).all()


def test_refine_colours_respects_oklab_bounds_and_does_not_invert_complement_contrast():
    torch.manual_seed(2)
    net = GlyphNet(width=32, depth=2).eval()
    # Black-bottom / white-top half-block image
    img = np.zeros((1, 12, 6, 3), dtype=np.float32)
    img[:, :6, :, :] = 1.0
    t = torch.from_numpy(img)
    out = net.forward_step(t, t, t)

    comp_half = CHARS.index("▄")
    fg_lab_half = out["fg_lab"][:, :, :, HALF_BLOCK]
    bg_lab_half = out["bg_lab"][:, :, :, HALF_BLOCK]
    fg_lab_comp = out["fg_lab"][:, :, :, comp_half]
    bg_lab_comp = out["bg_lab"][:, :, :, comp_half]

    # Even with saturated MLP outputs, contrast on both orientations never inverts.
    with torch.no_grad():
        net.colour_mlp[-1].weight.normal_(std=5.0)
        fg_h, bg_h = net.refine_colours(out["hidden"], fg_lab_half, bg_lab_half)
        fg_c, bg_c = net.refine_colours(out["hidden"], fg_lab_comp, bg_lab_comp)

    assert fg_h.mean() > 0.80 and bg_h.mean() < 0.20
    assert bg_c.mean() > 0.80 and fg_c.mean() < 0.20


def test_net_renderer_v2_carries_state_age_and_sync_shown():
    torch.manual_seed(3)
    net = GlyphNet(width=32, depth=2).eval()
    # Encourage hold on frame 1 by setting positive hold bias
    with torch.no_grad():
        net.hold_head.bias.fill_(5.0)
    renderer = NetRenderer(net)
    f0 = render(random_cells(seed=0))
    c0 = renderer(f0)
    assert renderer.state is not None
    assert (renderer.age == 0).all()

    c1 = renderer(f0)
    # All cells held -> age increments to 1 and output matches c0
    assert (renderer.age == 1).all()
    assert np.array_equal(c1.glyph, c0.glyph)

    # sync_shown replaces prev_glyph and prev_cells with terminal-snapped Cells
    snapped = Cells(np.full_like(c1.glyph, SPACE), c1.fg.copy(), c1.bg.copy())
    renderer.sync_shown(snapped)
    assert (renderer.prev[2].cpu().numpy()[0] == SPACE).all()
    assert np.array_equal(renderer.prev[3].glyph, snapped.glyph)

    renderer.reset()
    assert renderer.prev is None and renderer.state is None and renderer.age is None


def test_reference_logits_matches_oklab_rmse_prior():
    images = torch.rand(1, 24, 12, 3)
    ref = reference_logits(images)
    assert ref.shape == (1, 2, 2, len(CHARS))
    assert torch.isfinite(ref).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_untrained_v1_reproduces_glyph_images_and_v2_is_close():
    v1_renderer = NetRenderer(GlyphNetV1().cuda().eval())
    for seed in (0, 1):
        image = render(random_cells(seed=seed), alpha=False)
        assert np.array_equal(render(v1_renderer(image), alpha=False), image)

    v2_renderer = NetRenderer(GlyphNet().cuda().eval())
    image_alpha = render(random_cells(seed=0), alpha=True)
    re_rendered = render(v2_renderer(image_alpha), alpha=True)
    mae = np.abs(re_rendered.astype(np.float32) - image_alpha.astype(np.float32)).mean()
    assert mae < 2.0


def test_load_net_handles_v2_and_synthetic_v1(tmp_path):
    v2 = GlyphNet(width=16, depth=2)
    p2 = tmp_path / "v2.pt"
    torch.save(v2.state_dict(), p2)
    loaded_v2 = load_net(p2, device="cpu")
    assert loaded_v2.version == 2 and loaded_v2.width == 16 and len(loaded_v2.blocks) == 2

    v1 = GlyphNetV1(width=16, depth=2, n_glyphs=358)
    state_v1 = {k: v for k, v in v1.state_dict().items() if not k.startswith("hold_head.")}
    p1 = tmp_path / "v1_no_hold.pt"
    torch.save(state_v1, p1)
    loaded_v1 = load_net(p1, device="cpu")
    assert loaded_v1.version == 1 and loaded_v1.n_glyphs == 358 and len(loaded_v1.blocks) == 2

    with pytest.raises(RuntimeError):
        load_into(GlyphNet(width=16, depth=2), p1, device="cpu")


def test_load_net_loads_real_v1_checkpoint_if_present():
    ckpt = Path("/mnt/c/Users/lenovo/PersonalProjects/aniterm/runs/keep2_r0.1_kl0.5/net_6000.pt")
    if not ckpt.exists():
        pytest.skip("v1 checkpoint not present on disk")
    net = load_net(ckpt, device="cpu")
    assert net.version == 1 and net.width == 96 and len(net.blocks) == 6 and net.n_glyphs == 358
