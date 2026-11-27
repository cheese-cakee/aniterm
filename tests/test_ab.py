import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aniterm import ab, bench, harness
from aniterm.ab import (
    DEFAULT_NET,
    TOLERANCE,
    CellWriter,
    as_cells,
    audit_log,
    make_trials,
    net_frames,
    read_cells,
    render_method_frames,
    show,
)
from aniterm.cells import render
from aniterm.glyphs import CHARS
from aniterm.net import GlyphNet, GlyphNetV1
from tests.test_baselines import random_cells

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_cell_files_read_back_every_frame_exactly(tmp_path):
    frames = [random_cells(seed=s) for s in range(3)]
    rows, cols = frames[0].glyph.shape
    out = CellWriter(tmp_path / "x.cells", rows, cols, 23.976, {"method": "test"})
    for cells in frames:
        out.write(cells)
    out.close()
    header, stored = read_cells(tmp_path / "x.cells")
    assert header["frames"] == 3 and header["fps"] == 23.976
    for cells, record in zip(frames, stored):
        back = as_cells(record)
        assert all(np.array_equal(a, b) for a, b in ((cells.glyph, back.glyph), (cells.fg, back.fg),
                                                      (cells.bg, back.bg)))


def test_as_cells_avoids_copy_when_already_contiguous():
    cells = random_cells(rows=4, cols=6, seed=1)
    glyph_i64 = np.ascontiguousarray(cells.glyph, dtype=np.int64)
    record = {"glyph": glyph_i64, "fg": cells.fg, "bg": cells.bg}
    out = as_cells(record)
    assert out.glyph is glyph_i64
    assert out.fg is cells.fg
    assert out.bg is cells.bg


def openings(n):
    return [{"name": f"op{i}"} for i in range(n)]


def test_trials_show_each_opening_once_and_each_method_first_in_half():
    trials = make_trials(openings(20), ["net", "chafa"], seed=1)
    assert sorted(t["opening"] for t in trials) == sorted(f"op{i}" for i in range(20))
    assert sum(t["a"] == "net" for t in trials) == 10


def test_trials_are_the_same_for_the_same_seed_so_a_session_can_resume():
    assert make_trials(openings(20), ["net", "chafa"], 7) == make_trials(openings(20), ["net", "chafa"], 7)


def test_tolerance_defaults_to_zero():
    assert TOLERANCE == 0
    assert inspect.signature(show).parameters["tolerance"].default == 0


def test_render_method_frames_resolves_dynamic_methods(monkeypatch):
    seen = []

    class FakeEma:
        def __call__(self, frame):
            seen.append(frame.shape)
            return random_cells(rows=frame.shape[0] // 12, cols=frame.shape[1] // 6, seed=0)

    monkeypatch.setitem(harness.METHODS, "ema_exact", FakeEma)
    frames = [np.zeros((24, 18, 3), dtype=np.uint8), np.ones((24, 18, 3), dtype=np.uint8)]
    rendered = list(render_method_frames(frames, "ema_exact", None, workers=1))
    assert len(rendered) == 2
    assert seen == [(24, 18, 3), (24, 18, 3)]


def test_audit_log_flags_asymmetric_skips_and_busy_drops(tmp_path):
    clean = {
        "opening": "op_clean",
        "a": "net",
        "b": "chafa_wedge",
        "preferred": "net",
        "playback": {
            "a": {"frames": 480, "written": 480, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
            "b": {"frames": 480, "written": 480, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
        },
    }
    busy = {
        "opening": "op_busy",
        "a": "net",
        "b": "chafa_wedge",
        "preferred": "net",
        "playback": {
            "a": {"frames": 480, "written": 470, "skipped_late": 0, "skipped_terminal_busy": 10, "stopped_at_frame": None},
            "b": {"frames": 480, "written": 480, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
        },
    }
    asym = {
        "opening": "op_asym",
        "a": "net",
        "b": "chafa_wedge",
        "preferred": "net",
        "playback": {
            "a": {"frames": 480, "written": 480, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
            "b": {"frames": 480, "written": 220, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": 220},
        },
    }
    log_path = tmp_path / "session.jsonl"
    log_path.write_text("\n".join(json.dumps(x) for x in (clean, busy, asym)) + "\n")

    report = audit_log(log_path)
    assert report["total"] == 3
    assert report["clean"] == 1
    assert report["flagged"] == 2
    assert report["all_clean"] is False
    by_name = {item["opening"]: item["reasons"] for item in report["issues"]}
    assert "busy_drops" in by_name["op_busy"]
    assert "asymmetric_skip" in by_name["op_asym"]
    assert "early_stop" in by_name["op_asym"]

    clean_log = tmp_path / "clean.jsonl"
    clean_log.write_text(json.dumps(clean) + "\n")
    clean_report = audit_log(clean_log)
    assert clean_report["all_clean"] is True
    assert clean_report["flagged"] == 0


def test_render_method_frames_runs_exact_srgb_and_viterbi_sequentially(monkeypatch):
    def fail_pool(*_args, **_kwargs):
        raise AssertionError("CUDA/stateful methods must not fork via rival_frames")

    monkeypatch.setattr(ab, "rival_frames", fail_pool)
    seen = []

    def fake_exact_srgb(frame):
        seen.append(frame.shape)
        return random_cells(rows=frame.shape[0] // 12, cols=frame.shape[1] // 6, seed=0)

    monkeypatch.setitem(harness.METHODS, "exact_srgb", fake_exact_srgb)
    frames = [np.zeros((24, 18, 3), dtype=np.uint8), np.ones((24, 18, 3), dtype=np.uint8)]
    out = list(render_method_frames(frames, "exact_srgb", None, workers=4))
    assert len(out) == 2 and seen == [(24, 18, 3), (24, 18, 3)]

    class FakeViterbi:
        def render_sequence(self, seq):
            return [random_cells(rows=f.shape[0] // 12, cols=f.shape[1] // 6, seed=i) for i, f in enumerate(seq)]

    monkeypatch.setattr("aniterm.baselines.ViterbiExactRenderer", FakeViterbi)
    v_out = list(render_method_frames(frames, "viterbi", None, workers=4))
    assert len(v_out) == 2


def test_net_frames_supports_v2_and_v1_checkpoints_cpu(tmp_path):
    frames = [render(random_cells(rows=2, cols=3, seed=s), alpha=True) for s in (0, 1)]

    v2_path = tmp_path / "v2.pt"
    torch.save(GlyphNet(width=16, depth=2, n_glyphs=len(CHARS)).state_dict(), v2_path)
    v2_cells = list(net_frames(frames, v2_path, device="cpu"))
    assert len(v2_cells) == 2
    assert all(c.glyph.shape == (2, 3) and 0 <= c.glyph.min() <= c.glyph.max() < len(CHARS) for c in v2_cells)

    # Round-trip v2 414-glyph cells through CellWriter / read_cells.
    cell_file = tmp_path / "v2.cells"
    writer = CellWriter(cell_file, 2, 3, 24.0, {"method": "net", "net": str(v2_path)})
    for c in v2_cells:
        writer.write(c)
    writer.close()
    header, stored = read_cells(cell_file)
    assert header["frames"] == 2 and header["net"] == str(v2_path)
    for orig, rec in zip(v2_cells, stored):
        back = as_cells(rec)
        assert np.array_equal(orig.glyph, back.glyph)
        assert np.array_equal(orig.fg, back.fg) and np.array_equal(orig.bg, back.bg)

    v1_path = tmp_path / "v1_358.pt"
    torch.save(GlyphNetV1(width=16, depth=2, n_glyphs=358).state_dict(), v1_path)
    v1_cells = list(net_frames(frames, v1_path, device="cpu"))
    assert len(v1_cells) == 2
    assert all(c.glyph.shape == (2, 3) and 0 <= c.glyph.min() <= c.glyph.max() < 358 for c in v1_cells)


@needs_cuda
def test_net_frames_v2_and_v1_358_cuda_graph_roundtrip(tmp_path):
    frames = [render(random_cells(rows=3, cols=4, seed=s), alpha=True) for s in (2, 3)]
    v2_path = tmp_path / "v2_gpu.pt"
    torch.save(GlyphNet(width=16, depth=2, n_glyphs=len(CHARS)).state_dict(), v2_path)
    gpu_cells = list(net_frames(frames, v2_path, half=True, compile=False, device="cuda"))
    assert len(gpu_cells) == 2
    assert all(c.glyph.shape == (3, 4) and 0 <= c.glyph.min() <= c.glyph.max() < len(CHARS) for c in gpu_cells)

    v1_path = tmp_path / "v1_358_gpu.pt"
    torch.save(GlyphNetV1(width=16, depth=2, n_glyphs=358).state_dict(), v1_path)
    v1_gpu_cells = list(net_frames(frames, v1_path, half=True, compile=False, device="cuda"))
    assert len(v1_gpu_cells) == 2
    assert all(c.glyph.shape == (3, 4) and 0 <= c.glyph.min() <= c.glyph.max() < 358 for c in v1_gpu_cells)


def test_real_v2_checkpoint_ab_roundtrip_and_audit(tmp_path):
    ckpt = Path("/mnt/c/Users/lenovo/PersonalProjects/aniterm") / DEFAULT_NET
    if not ckpt.exists():
        pytest.skip("v2 checkpoint not present on disk")
    frames = [render(random_cells(rows=2, cols=3, seed=s), alpha=True) for s in (5, 6)]
    cells = list(net_frames(frames, ckpt, device="cpu"))
    assert len(cells) == 2
    assert all(c.glyph.shape == (2, 3) and 0 <= c.glyph.max() < len(CHARS) for c in cells)

    log_path = tmp_path / "v2_session.jsonl"
    entry = {
        "opening": "sol_levante_sanity",
        "a": "net",
        "b": "hysteresis",
        "choice": "a",
        "preferred": "net",
        "tolerance": 0,
        "methods": {"a": "net", "b": "hysteresis"},
        "playback": {
            "a": {"frames": 2, "written": 2, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
            "b": {"frames": 2, "written": 2, "skipped_late": 0, "skipped_terminal_busy": 0, "stopped_at_frame": None},
        },
    }
    log_path.write_text(json.dumps(entry) + "\n")
    report = audit_log(log_path)
    assert report["total"] == 1 and report["clean"] == 1 and report["all_clean"] is True


def test_bench_helpers_and_v1_v2_metadata_and_parity():
    assert bench.parse_grid("288x81") == (288, 81)
    with pytest.raises(ValueError):
        bench.parse_grid("0x10")

    order = []
    runners = {
        "a": (lambda x: order.append(("a", x)), [[0], [1], [2]], False),
        "b": (lambda x: order.append(("b", x)), [[0], [1], [2]], False),
    }
    samples = bench.interleaved_bench(runners, rounds=3)
    assert order == [("a", 0), ("b", 0), ("b", 1), ("a", 1), ("a", 2), ("b", 2)]
    assert len(samples["a"]) == 3 and len(samples["b"]) == 3
    s = bench.stats([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["min"] == 1.0 and s["max"] == 4.0

    v2_info = bench.checkpoint_info(GlyphNet(width=64, depth=4), Path("v2.pt"))
    assert v2_info == {
        "net_version": 2, "net_width": 64, "net_depth": 4, "n_glyphs": len(CHARS), "checkpoint": "v2.pt",
    }
    v1_info = bench.checkpoint_info(GlyphNetV1(width=96, depth=6, n_glyphs=358), Path("v1.pt"))
    assert v1_info == {
        "net_version": 1, "net_width": 96, "net_depth": 6, "n_glyphs": 358, "checkpoint": "v1.pt",
    }

    c0 = random_cells(rows=4, cols=6, seed=7)
    c1 = random_cells(rows=4, cols=6, seed=8)
    for is_v2 in (False, True):
        p = bench.parity_check(c1, c1, (c1, c0), is_v2=is_v2, tolerance=2, perceptual=True)
        assert p["alpha_masks"] is is_v2
        assert p["graph_fp16_vs_net_fp32_mae"] == 0.0
        assert p["graph_fp16_vs_net_fp32_max"] == 0
        assert p["c_vs_py_diff_exact"] is True
