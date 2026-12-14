"""Strict zero-PyTorch / zero-NumPy / zero-safetensors runtime isolation tests.

Every test executes inside a fresh Python subprocess whose `sys.meta_path` raises
`ModuleNotFoundError` for any `torch*`, `numpy*`, or `safetensors*` import, and asserts
that none of those packages ever appear in `sys.modules`.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aniterm.infer import native_cpu_available
from aniterm.weights import cache_dir

_REPO_ROOT = Path(__file__).resolve().parent.parent

_BLOCKER_PREAMBLE = r"""
import sys
from importlib.abc import MetaPathFinder

_BLOCKED = ("torch", "numpy", "safetensors")


class _ForbiddenImportBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in _BLOCKED:
            raise ModuleNotFoundError(
                f"blocked forbidden runtime import in zero-deps test: {fullname}",
                name=fullname,
            )
        return None


sys.meta_path.insert(0, _ForbiddenImportBlocker())


def _assert_clean():
    leaked = [m for m in sys.modules if m.split(".", 1)[0] in _BLOCKED]
    assert not leaked, f"forbidden modules leaked into sys.modules: {leaked}"
    assert "torch" not in sys.modules
    assert "numpy" not in sys.modules
    assert "safetensors" not in sys.modules
"""


def _run_blocked(code: str, *, env_extra: dict[str, str] | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(_REPO_ROOT)
    if env_extra:
        env.update(env_extra)
    script = _BLOCKER_PREAMBLE + "\n" + code
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0, (
        f"zero-deps subprocess failed (rc={res.returncode}):\n"
        f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
    )
    return res


def test_zero_deps_all_runtime_module_imports():
    """All 17 runtime modules import cleanly with torch, numpy, and safetensors completely blocked."""
    code = """
import aniterm
import aniterm.cli
import aniterm.play
import aniterm.demo
import aniterm.export
import aniterm.doctor
import aniterm.bench
import aniterm.weights
import aniterm.infer
import aniterm.ansi
import aniterm.glyphs
import aniterm.cells
import aniterm.controls
import aniterm.subtitles
import aniterm.sources
import aniterm.audio
import aniterm.update

assert "urllib.request" not in sys.modules, "bare import of aniterm.update must not load urllib.request"
assert "ssl" not in sys.modules, "bare import of aniterm.update must not load ssl"
_assert_clean()
print("ALL_IMPORTS_OK")
"""
    res = _run_blocked(code)
    assert "ALL_IMPORTS_OK" in res.stdout


def test_zero_deps_cold_startup_does_not_eager_load_update():
    """Cold CLI `--version` and `--help` must not eagerly load update, weights, config, network, json, or metadata."""
    forbidden = {
        "aniterm.update",
        "aniterm.weights",
        "aniterm.config",
        "urllib.request",
        "ssl",
        "json",
        "importlib.metadata",
    }
    for argv in (["--version"], ["--help"]):
        code = f"""
from aniterm.cli import main as cli_main

rc = cli_main({argv!r})
assert rc == 0, rc
forbidden = {forbidden!r}
leaked = sorted(m for m in forbidden if m in sys.modules)
assert not leaked, f"cold startup for {argv!r} eagerly loaded: {{leaked}}"
_assert_clean()
print("COLD_STARTUP_OK")
"""
        res = _run_blocked(code)
        assert "COLD_STARTUP_OK" in res.stdout


def test_zero_deps_cli_commands_and_doctor_json():
    """CLI --version, --help, setup/bench/update/upgrade --help, update --check --offline --json, and doctor run with zero torch/numpy."""
    code = """
import contextlib
import io
import json
from aniterm.cli import main as cli_main


def _invoke(argv):
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = 0 if exc.code is None else int(exc.code)
    _assert_clean()
    return rc, buf_out.getvalue(), buf_err.getvalue()


rc, out, _ = _invoke(["--version"])
assert rc == 0 and "aniterm" in out, (rc, out)

rc, out, _ = _invoke(["--help"])
assert rc == 0 and "aniterm" in out and "doctor" in out, (rc, out)

rc, out, _ = _invoke(["setup", "--help"])
assert rc == 0 and "setup" in out.lower(), (rc, out)

rc, out, _ = _invoke(["bench", "--help"])
assert rc == 0 and "bench" in out.lower(), (rc, out)

rc, out, _ = _invoke(["update", "--help"])
assert rc == 0 and "update" in out.lower(), (rc, out)

rc, out, _ = _invoke(["upgrade", "--help"])
assert rc == 0 and "update" in out.lower(), (rc, out)

rc, out, err = _invoke(["update", "--check", "--offline", "--json"])
upd = json.loads(out)
assert rc == 0 and upd.get("ok") is True and upd.get("offline") is True, (rc, upd, err)
assert "current_version" in upd and "install_method" in upd, upd

rc, out, err = _invoke(["doctor", "--no-swatch", "--json"])
data = json.loads(out)
assert rc == 0, f"doctor returned non-zero rc={rc}: {json.dumps(data, indent=2)} stderr={err}"
check_names = {c["check"] for c in data.get("checks", [])}
assert "cuda" in data or "cuda" in check_names, f"'cuda' key missing from doctor JSON: {data}"
_assert_clean()
print("CLI_AND_DOCTOR_OK")
"""
    res = _run_blocked(
        code,
        env_extra={"COLORTERM": "truecolor", "LANG": "C.UTF-8", "ANITERM_GLYPHS": "full"},
    )
    assert "CLI_AND_DOCTOR_OK" in res.stdout


def _make_synthetic_v3_safetensors(out_path: Path, n_glyphs: int = 739) -> Path:
    """Create a tiny valid v3.2 reranker .safetensors using pure stdlib (for headless CI without cached weights)."""
    import struct
    from aniterm.glyphs import ALPHA_MASKS_F32_BYTES
    from aniterm.weights import save_safetensors

    W, U, E0, FH, CH, RR = 8, 8, 4, 4, 8, 4
    G = n_glyphs

    def z(shape, val=0.0):
        n = 1
        for d in shape:
            n *= d
        return ("F32", list(shape), struct.pack("<f", val) * n)

    def blk(prefix, c):
        return {
            f"{prefix}.dw.weight": z((c, 1, 5, 5), 0.01),
            f"{prefix}.bn.weight": z((c,), 1.0),
            f"{prefix}.bn.bias": z((c,), 0.0),
            f"{prefix}.bn.running_mean": z((c,), 0.0),
            f"{prefix}.bn.running_var": z((c,), 1.0),
            f"{prefix}.pw1.weight": z((2 * c, c, 1, 1), 0.01),
            f"{prefix}.pw1.bias": z((2 * c,), 0.0),
            f"{prefix}.pw2.weight": z((c, 2 * c, 1, 1), 0.01),
            f"{prefix}.pw2.bias": z((c,), 0.0),
            f"{prefix}.gamma": z((c,), 0.1),
        }

    tensors = {
        "masks": ("F32", [G, 72], ALPHA_MASKS_F32_BYTES[: G * 72 * 4]),
        "pixel_enc.0.weight": z((E0, 9, 3, 3), 0.01),
        "pixel_enc.0.bias": z((E0,), 0.0),
        "pixel_enc.2.weight": z((W, E0, 4, 2), 0.01),
        "pixel_enc.2.bias": z((W,), 0.0),
        "cell_proj.weight": z((W, W + 6, 1, 1), 0.01),
        "cell_proj.bias": z((W,), 0.0),
        "unet_down.weight": z((U, W, 2, 2), 0.01),
        "unet_down.bias": z((U,), 0.0),
        "unet_up.weight": z((W, U, 1, 1), 0.01),
        "unet_up.bias": z((W,), 0.0),
        "flow.net.0.weight": z((FH, U, 3, 3), 0.01),
        "flow.net.0.bias": z((FH,), 0.0),
        "flow.net.2.weight": z((3, FH, 3, 3), 0.01),
        "flow.net.2.bias": z((3,), 0.0),
        "gru.dw_gates.weight": z((2 * U, 1, 3, 3), 0.01),
        "gru.dw_gates.bias": z((2 * U,), 0.0),
        "gru.pw_gates.weight": z((2 * U, 2 * U, 1, 1), 0.01),
        "gru.pw_gates.bias": z((2 * U,), 0.0),
        "gru.dw_cand.weight": z((2 * U, 1, 3, 3), 0.01),
        "gru.dw_cand.bias": z((2 * U,), 0.0),
        "gru.pw_cand.weight": z((U, 2 * U, 1, 1), 0.01),
        "gru.pw_cand.bias": z((U,), 0.0),
        "err_mod_head.weight": z((2, W, 1, 1), 0.01),
        "err_mod_head.bias": z((2,), 0.0),
        "keep_head.weight": z((1, W, 1, 1), 0.01),
        "keep_head.bias": z((1,), 0.0),
        "hold_head.weight": z((1, W, 1, 1), 0.01),
        "hold_head.bias": z((1,), 0.0),
        "colour_mlp.0.weight": z((CH, W + 6, 1, 1), 0.01),
        "colour_mlp.0.bias": z((CH,), 0.0),
        "colour_mlp.2.weight": z((6, CH, 1, 1), 0.01),
        "colour_mlp.2.bias": z((6,), 0.0),
        "prior_scale": z((), 2.0),
        "colour_scale": z((6,), 0.05),
        "rerank_cell.weight": z((RR, W, 1, 1), 0.01),
        "rerank_cell.bias": z((RR,), 0.0),
        "rerank_out.weight": z((RR, W, 1, 1), 0.01),
        "rerank_out.bias": z((RR,), 0.0),
        "w_rel": z((RR,), 0.01),
        "w_inv": z((RR,), 0.01),
        "w_prev": z((RR,), 0.01),
        "cand_h": z((G, RR), 0.01),
    }
    tensors.update(blk("pre_blocks.0", W))
    tensors.update(blk("unet_blocks.0", U))
    tensors.update(blk("post_blocks.0", W))
    save_safetensors(tensors, out_path)
    return out_path


@pytest.mark.skipif(not native_cpu_available(), reason="native CPU engine (_core) not built")
def test_zero_deps_native_render_diffwriter_and_png(tmp_path):
    """NativeRenderer (3 frames) + live A/B half-block split + DiffWriter + write_rgb_png run with ZERO torch/numpy."""
    ckpt = cache_dir() / "aniterm_v32.safetensors"
    if not ckpt.is_file():
        ckpt = _make_synthetic_v3_safetensors(tmp_path / "synth_v32.safetensors")

    png_out = tmp_path / "zero_deps_frame.png"
    code = f"""
from pathlib import Path
from aniterm.ansi import DiffWriter, PyDiffWriter
from aniterm.cells import _GridBuf
from aniterm.demo import generate_demo_frame
from aniterm.export import render_cells_rgb, write_rgb_png
from aniterm.glyphs import CELL_H, CELL_W
from aniterm.infer import NativeRenderer
from aniterm.play import _half_block_left_half

ckpt = Path({str(ckpt)!r})
png_out = Path({str(png_out)!r})
rows, cols = 12, 16
h, w = rows * CELL_H, cols * CELL_W

writer = DiffWriter(-1, rows, cols, tolerance=2, perceptual=True)
assert writer.rows == rows and writer.cols == cols
py_w = PyDiffWriter(-1, rows, cols)
assert py_w.rows == rows and py_w.cols == cols

# Multi-axis _GridBuf slicing & assignment regression check
gb = _GridBuf((3, 4), "int64")
gb[:, 0] = 99
assert [gb[r, 0] for r in range(3)] == [99, 99, 99]
assert gb[0, 1] == 0
assert gb[:, :2].shape == (3, 2)

sizes = []
last_cells = None
with NativeRenderer(ckpt, glyph_tier="full", device="cpu") as renderer:
    assert renderer.n_glyphs == 739
    old_s0 = renderer.staging_buffer((h, w, 3))
    for i in range(3):
        frame = generate_demo_frame(i * 3, h, w, fps=24.0)
        cells = renderer(frame)
        assert tuple(cells.glyph.shape) == (rows, cols)
        # Live 'A' split-screen half-block compare must work with zero NumPy
        ab_cells = _half_block_left_half(frame, cells)
        assert tuple(ab_cells.glyph.shape) == (rows, cols)
        sz = writer.encode(ab_cells)
        assert sz > 0 if i == 0 else sz >= 0
        raw_ansi = writer.buffer.raw[:sz]
        raw_ansi.decode("utf-8")
        sizes.append(sz)
        last_cells = cells

    # Stale staging view after resize must raise RuntimeError (no UAF)
    _ = renderer.staging_buffer((h + CELL_H, w, 3))
    try:
        renderer.render_staged(old_s0)
        raise AssertionError("stale staging view should have raised RuntimeError")
    except RuntimeError as exc:
        assert "stale" in str(exc).lower()

rgb = render_cells_rgb(last_cells)
out_p = write_rgb_png(png_out, rgb)
assert out_p == png_out and png_out.is_file()
png_bytes = png_out.read_bytes()
assert png_bytes[:8] == b"\\x89PNG\\r\\n\\x1a\\n"
assert b"IHDR" in png_bytes and b"IDAT" in png_bytes and b"IEND" in png_bytes
assert len(png_bytes) > 64

_assert_clean()
print("NATIVE_PIPELINE_OK", sizes)
"""
    res = _run_blocked(code)
    assert "NATIVE_PIPELINE_OK" in res.stdout
    assert png_out.is_file() and png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_zero_deps_legacy_pt_sniff_raises_actionable_error(tmp_path):
    """Legacy .pt / ZIP files raise a clear actionable RuntimeError mentioning PyTorch and .safetensors."""
    legacy_pt = tmp_path / "legacy_model.pt"
    legacy_pt.write_bytes(b"PK\x03\x04" + b"\x14\x00\x00\x00" + b"\x00" * 64)

    disguised = tmp_path / "disguised_zip.safetensors"
    disguised.write_bytes(b"PK\x03\x04" + b"\x14\x00\x00\x00" + b"\x00" * 64)

    code = f"""
from pathlib import Path
from aniterm.infer import NativeRenderer
from aniterm.weights import load_state_file

for p in (Path({str(legacy_pt)!r}), Path({str(disguised)!r})):
    try:
        NativeRenderer(p, device="cpu")
    except RuntimeError as exc:
        msg = str(exc)
        assert "pytorch" in msg.lower(), f"missing PyTorch hint in: {{msg!r}}"
        assert ".safetensors" in msg.lower(), f"missing .safetensors hint in: {{msg!r}}"
    else:
        raise AssertionError(f"Expected RuntimeError for legacy file {{p}}")

try:
    load_state_file(Path({str(legacy_pt)!r}))
except RuntimeError as exc:
    msg = str(exc)
    assert "pytorch" in msg.lower() and ".safetensors" in msg.lower(), msg
else:
    raise AssertionError("Expected RuntimeError from load_state_file on legacy .pt without torch")

_assert_clean()
print("LEGACY_PT_SNIFF_OK")
"""
    res = _run_blocked(code)
    assert "LEGACY_PT_SNIFF_OK" in res.stdout


def test_zero_deps_demo_hud_hide_non_16_9(tmp_path):
    """Pressing `i` (hud toggle) in `aniterm demo` on a non-16:9 terminal (80x24) must not raise NameError."""
    ckpt = cache_dir() / "aniterm_v32.safetensors"
    if not ckpt.is_file():
        ckpt = _make_synthetic_v3_safetensors(tmp_path / "synth_v32.safetensors")

    code = f"""
import os
from pathlib import Path
import shutil
import aniterm.controls as controls
import aniterm.demo as demo
import aniterm.play as play

ckpt = Path({str(ckpt)!r})
chunks = []

class FakeKeyReader:
    def __init__(self):
        self.calls = 0
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def poll(self, timeout=0.0):
        self.calls += 1
        if self.calls == 2:
            return ["hud"]
        if self.calls == 3:
            return ["hud"]
        if self.calls >= 4:
            return ["quit"]
        return []

controls.KeyReader = FakeKeyReader
play.write_all = lambda fd, data: chunks.append(bytes(data))
shutil.get_terminal_size = lambda fallback=(160, 45): os.terminal_size((80, 24))

rc = demo.run_demo(
    net_spec=str(ckpt),
    duration=1.0,
    fps=24.0,
    glyph_tier="blocks",
    synthetic=True,
)
assert rc == 0, rc
joined = b"".join(chunks)
assert b"\\x1b[24;1H\\x1b[0m\\x1b[2K" in joined, "HUD clear escape sequence missing on non-16:9 terminal"
_assert_clean()
print("DEMO_HUD_TOGGLE_OK", rc)
"""
    res = _run_blocked(code, env_extra={"CUDA_VISIBLE_DEVICES": ""})
    assert "DEMO_HUD_TOGGLE_OK" in res.stdout


def test_zero_deps_export_split_png(tmp_path):
    """`aniterm export ... -o split.png --split` writes a 2x-wide side-by-side PNG with coral divider."""
    import shutil
    import struct
    import zlib

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    ckpt = cache_dir() / "aniterm_v32.safetensors"
    if not ckpt.is_file():
        ckpt = _make_synthetic_v3_safetensors(tmp_path / "synth_v32.safetensors")

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=10:duration=0.3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )
    out_single = tmp_path / "single.png"
    out_split = tmp_path / "split.png"

    code = f"""
from aniterm.export import export_clip

export_clip(
    {str(clip)!r}, {str(out_single)!r},
    cols=24, rows=12,
    net_spec={str(ckpt)!r}, glyph_tier="blocks",
    split=False, quiet=True,
)
export_clip(
    {str(clip)!r}, {str(out_split)!r},
    cols=24, rows=12,
    net_spec={str(ckpt)!r}, glyph_tier="blocks",
    split=True, quiet=True,
)
_assert_clean()
print("EXPORT_SPLIT_PNG_OK")
"""
    res = _run_blocked(code, env_extra={"CUDA_VISIBLE_DEVICES": ""})
    assert "EXPORT_SPLIT_PNG_OK" in res.stdout

    def _read_ihdr(path):
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert data[12:16] == b"IHDR"
        w, h = struct.unpack(">II", data[16:24])
        pos = 8
        idat = bytearray()
        while pos < len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            tag = data[pos + 4 : pos + 8]
            if tag == b"IDAT":
                idat.extend(data[pos + 8 : pos + 8 + length])
            pos += 12 + length
        raw = zlib.decompress(bytes(idat))
        return w, h, raw

    w1, h1, _ = _read_ihdr(out_single)
    w2, h2, raw2 = _read_ihdr(out_split)
    assert (w1, h1) == (144, 144)
    assert (w2, h2) == (288, 144)
    stride2 = 1 + w2 * 3
    mid_row = (h2 // 2) * stride2 + 1
    assert raw2[mid_row + (w1 - 1) * 3 : mid_row + (w1 + 1) * 3] == bytes((255, 95, 86)) * 2
