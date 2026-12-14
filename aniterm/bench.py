"""Interleaved per-frame latency benchmark of the native C/CUDA (and optional PyTorch) playback path.

Usage: aniterm bench [CHECKPOINT] [--net v3.2] [--out runs/NAME] [--frames N] [--warmup N] [--rounds R] [--grid COLSxROWS] [--json]
"""

import argparse
import importlib.util
import inspect
import json
import locale
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

from aniterm._constants import ASSETS, DEFAULT_PRESET

GPU_FIELDS = (
    "name",
    "driver_version",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.max.sm",
    "clocks.current.memory",
    "clocks.max.memory",
)


def _has_module(name):
    """Check whether a module can be imported without importing or executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _probe_field(probe, key, default=None):
    if probe is None:
        return default
    val = probe.get(key, default) if isinstance(probe, dict) else getattr(probe, key, default)
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="replace").rstrip("\x00")
    return val


def _fmt_cuda_ver(ver):
    if not ver:
        return None
    if isinstance(ver, str):
        return ver
    try:
        iv = int(ver)
    except (TypeError, ValueError):
        return str(ver)
    if iv >= 1000:
        return f"{iv // 1000}.{(iv % 1000) // 10}"
    return str(iv)


class _Uint8DType:
    name = "uint8"


class _FrameBatch(list):
    """Zero-NumPy list of contiguous uint8 RGB frames exposing .shape and .dtype.name."""

    dtype = _Uint8DType()

    def __init__(self, frames, height, width):
        super().__init__(frames)
        self._height = int(height)
        self._width = int(width)

    @property
    def shape(self):
        return (len(self), self._height, self._width, 3)

    def __getitem__(self, item):
        res = super().__getitem__(item)
        if isinstance(item, slice):
            return _FrameBatch(res, self._height, self._width)
        return res


def parse_grid(spec):
    """Parse 'COLSxROWS' string into validated (cols, rows)."""
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"expected COLSxROWS grid, got {spec!r}")
    cols, rows = int(parts[0]), int(parts[1])
    if cols <= 0 or rows <= 0:
        raise ValueError(f"grid dimensions must be positive, got {cols}x{rows}")
    return cols, rows


def _probe_native_cuda():
    try:
        from aniterm import _native

        probe_fn = getattr(_native, "probe_cuda", None)
        if callable(probe_fn):
            return probe_fn()
    except Exception:
        pass
    return None


def environment(include_torch=False):
    """Capture live GPU clocks, temperature, power, driver, and native runtime versions (zero torch by default)."""
    probe = _probe_native_cuda()
    native_cuda = None
    native_name = ""
    native_driver = ""
    native_rt = None
    if probe is not None and bool(_probe_field(probe, "available", 0)):
        major = int(_probe_field(probe, "major", 0) or 0)
        minor = int(_probe_field(probe, "minor", 0) or 0)
        native_name = _probe_field(probe, "name", "") or ""
        native_driver = _fmt_cuda_ver(_probe_field(probe, "driver_ver", 0)) or ""
        native_rt = _fmt_cuda_ver(_probe_field(probe, "runtime_ver", 0))
        native_cuda = {
            "available": True,
            "name": native_name,
            "sm": f"sm_{major}{minor}" if (major or minor) else "",
            "has_tc": bool(_probe_field(probe, "has_tc", 0)),
            "vram_bytes": int(_probe_field(probe, "total_vram", 0) or 0),
            "driver": native_driver,
            "runtime": native_rt,
        }

    gpu_info = {}
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            values = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
            gpu_info = dict(zip(GPU_FIELDS, values))
    except FileNotFoundError:
        pass

    torch_ver = None
    cuda_ver = native_rt
    if include_torch and _has_module("torch"):
        import torch

        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda or cuda_ver

    return {
        "gpu": gpu_info.get("name", "") or native_name,
        "driver": gpu_info.get("driver_version", "") or native_driver,
        "gpu_telemetry": gpu_info,
        "native_cuda": native_cuda,
        "torch": torch_ver,
        "cuda": cuda_ver,
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
    }


def load_frames(*args, **kwargs):
    """Lazy proxy to `aniterm.train.load_frames` (keeps `aniterm bench` usable without [eval]/[train] deps)."""
    from aniterm.train import load_frames as _lf

    return _lf(*args, **kwargs)


_DEFAULT_LOAD_FRAMES = load_frames


def split(*args, **kwargs):
    """Lazy proxy to `aniterm.train.split`."""
    from aniterm.train import split as _sp

    return _sp(*args, **kwargs)


def _generate_procedural_frames(height, width, count):
    from aniterm.demo import generate_demo_frame

    return _FrameBatch([generate_demo_frame(i, height, width) for i in range(count)], height, width)


def load_bench_frames(cols, rows, count, *, allow_torch=True, quiet=False):
    """Load held-out Sol Levante frames (or zero-NumPy procedural frames when dataset/torch/cv2 is absent)."""
    from aniterm.glyphs import CELL_H, CELL_W

    width, height = cols * CELL_W, rows * CELL_H
    can_try_dataset = (load_frames is not _DEFAULT_LOAD_FRAMES) or (
        allow_torch and _has_module("torch") and _has_module("numpy")
    )
    if not can_try_dataset:
        if not quiet:
            print(
                "[aniterm] benchmarking on procedural anime frames (zero PyTorch/NumPy path).",
                file=sys.stderr,
            )
        return _generate_procedural_frames(height, width, count)

    try:
        raw = load_frames()
        _, held_out = split(raw)
    except (FileNotFoundError, ImportError):
        if not quiet:
            print(
                "[aniterm] local Sol Levante dataset not found; benchmarking on procedural anime frames.",
                file=sys.stderr,
            )
        return _generate_procedural_frames(height, width, count)

    import numpy as np

    selected = held_out[:count]
    if selected.shape[1:3] == (height, width):
        return np.ascontiguousarray(selected)
    try:
        import cv2
    except ImportError:
        return _generate_procedural_frames(height, width, count)

    resized = np.empty((len(selected), height, width, 3), dtype=np.uint8)
    for i, frame in enumerate(selected):
        resized[i] = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def _sync_device():
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


def time_ms(fn, items, warmup=0, sync=True):
    """Per-item wall time in ms of fn over items, syncing GPU only when sync=True and GPU is active."""
    samples = []
    for i, item in enumerate(items):
        if sync:
            _sync_device()
        start = time.perf_counter()
        fn(item)
        if sync:
            _sync_device()
        if i >= warmup:
            samples.append((time.perf_counter() - start) * 1000)
    return samples


def interleaved_bench(runners, rounds):
    """Run interleaved A/B/B/A timing rounds across named (fn, items_for_round, sync) benchmarks."""
    names = list(runners)
    samples = {name: [] for name in names}
    for round_idx in range(rounds):
        order = names if round_idx % 2 == 0 else list(reversed(names))
        for name in order:
            fn, round_items, sync = runners[name]
            samples[name].extend(time_ms(fn, round_items[round_idx], warmup=0, sync=sync))
    return samples


def _percentile(sorted_vals, pct):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def stats(samples):
    """Pure-Python sorted-quantile latency summary (zero NumPy)."""
    xs = sorted(float(v) for v in samples)
    return {
        "n": len(xs),
        "median": round(_percentile(xs, 50), 3),
        "iqr": [round(_percentile(xs, 25), 3), round(_percentile(xs, 75), 3)],
        "p99": round(_percentile(xs, 99), 3),
        "min": round(_percentile(xs, 0), 3),
        "max": round(_percentile(xs, 100), 3),
    }


def _chunks(seq, rounds):
    return [seq[i * len(seq) // rounds:(i + 1) * len(seq) // rounds] for i in range(rounds)]


def checkpoint_info(net, checkpoint_path=None):
    """Describe loaded GlyphNet or NativeRenderer version, dimensions, and glyph vocabulary size."""
    meta = getattr(net, "info", None)
    if meta is not None:
        ver = _probe_field(meta, "version", getattr(net, "version", 1))
        width = _probe_field(meta, "width", getattr(net, "width", 0))
        depth = _probe_field(meta, "depth", getattr(net, "depth", 0))
        n_glyphs = _probe_field(meta, "n_glyphs", getattr(net, "n_glyphs", None))
    else:
        ver = getattr(net, "version", 1)
        width = getattr(net, "width", 0)
        depth = getattr(net, "depth", 0)
        n_glyphs = getattr(net, "n_glyphs", None)

    if n_glyphs is None:
        from aniterm.glyphs import CHARS

        n_glyphs = len(CHARS)

    info = {
        "net_version": int(ver),
        "net_width": int(width),
        "net_depth": int(depth),
        "n_glyphs": int(n_glyphs),
    }
    if checkpoint_path is not None:
        info["checkpoint"] = str(checkpoint_path)
    return info


def _buf_equal(a, b):
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(a, np_mod.ndarray) and isinstance(b, np_mod.ndarray):
        return bool(np_mod.array_equal(a, b))
    try:
        return memoryview(a).tobytes() == memoryview(b).tobytes()
    except TypeError:
        return bool(a == b)


def _cells_equal(a, b):
    return _buf_equal(a.glyph, b.glyph) and _buf_equal(a.fg, b.fg) and _buf_equal(a.bg, b.bg)


def parity_check(graph_cells, ref_cells, pair, is_v2, tolerance=0, perceptual=False, use_rep=True,
                 masks=None, custom_tables=None):
    """Verify pixel parity (graph fp16 vs NetRenderer fp32) and exact C-vs-Python ANSI diff parity."""
    from aniterm.ansi import to_ansi_diff, to_ansi_diff_bytes
    from aniterm.cells import render

    g_img = render(graph_cells, alpha=is_v2, masks=masks)
    r_img = render(ref_cells, alpha=is_v2, masks=masks)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(g_img, np_mod.ndarray) and isinstance(r_img, np_mod.ndarray):
        diff = np_mod.abs(g_img.astype(np_mod.float32) - r_img.astype(np_mod.float32))
        mae = float(diff.mean())
        max_diff = int(diff.max())
    else:
        gb = memoryview(g_img).cast("B")
        rb = memoryview(r_img).cast("B")
        total = 0
        max_diff = 0
        for x, y in zip(gb, rb):
            d = abs(x - y)
            total += d
            if d > max_diff:
                max_diff = d
        mae = total / max(1, len(gb))

    c_bytes, c_shown = to_ansi_diff_bytes(
        pair[0], pair[1], tolerance=tolerance, perceptual=perceptual, use_rep=use_rep, custom_tables=custom_tables,
    )
    py_text, py_shown = to_ansi_diff(
        pair[0], pair[1], tolerance=tolerance, perceptual=perceptual, use_rep=use_rep, custom_tables=custom_tables,
    )
    ansi_exact = c_bytes == py_text.encode("utf-8") and _cells_equal(c_shown, py_shown)
    return {
        "alpha_masks": bool(is_v2),
        "graph_fp16_vs_net_fp32_mae": round(mae, 4),
        "graph_fp16_vs_net_fp32_max": max_diff,
        "c_vs_py_diff_exact": bool(ansi_exact),
    }


def _import_native_renderer():
    for mod_name in ("aniterm.infer", "aniterm._native"):
        try:
            mod = __import__(mod_name, fromlist=["NativeRenderer"])
            cls = getattr(mod, "NativeRenderer", None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


def _make_native_renderer(ckpt_path, backend="auto", glyph_tier="full"):
    cls = _import_native_renderer()
    if cls is None:
        return None
    params = inspect.signature(cls.__init__).parameters
    kwargs = {}
    if "glyph_tier" in params and glyph_tier is not None:
        kwargs["glyph_tier"] = glyph_tier
    if backend != "auto":
        if "backend" in params:
            kwargs["backend"] = backend
        elif "device" in params:
            kwargs["device"] = backend
    return cls(str(ckpt_path), **kwargs)


def _native_runner_key(renderer, requested="auto"):
    backend_str = str(
        getattr(renderer, "backend", "") or _probe_field(getattr(renderer, "info", None), "backend", "")
    ).lower()
    if "cuda" in backend_str or requested == "cuda":
        return "native_cuda"
    return "native_cpu"


def _to_numpy_frames(frames, height, width):
    import numpy as np

    if isinstance(frames, np.ndarray):
        return frames
    arrs = [
        f if isinstance(f, np.ndarray) else np.frombuffer(f, dtype=np.uint8).reshape(height, width, 3)
        for f in frames
    ]
    return np.stack(arrs)


_STAGE_SPECS = (
    ("native_cuda", "Native CUDA", "renderer"),
    ("native_cpu", "Native CPU", "renderer"),
    ("graph_fp16", "Graph fp16", "renderer"),
    ("graph_fp16_compile", "Graph fp16 (cmp)", "renderer"),
    ("net_fp32", "Net fp32", "renderer"),
    ("exact_frame", "Exact frame", "renderer"),
    ("c_diff_writer", "C diff writer", "diff"),
    ("c_diff_bytes", "C diff bytes", "diff"),
    ("py_diff_oracle", "Python oracle", "oracle"),
)

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_FRAMES_RE = re.compile(
    r"(\d+)\s+timed\s+across\s+(\d+)\s+interleaved\s+rounds\s+after\s+(\d+)\s+warmup"
)
_FILENAME_TO_PRESET = {entry[0]: name for name, entry in ASSETS.items()}


def _supports_unicode(stream=None, env=None) -> bool:
    """Return True if locale and stream encoding can render Unicode box/status characters cleanly."""
    e = os.environ if env is None else env
    lc_all = e.get("LC_ALL", "").strip()
    if lc_all:
        if lc_all.upper() in ("C", "POSIX"):
            return False
    else:
        for var in ("LC_CTYPE", "LANG"):
            val = e.get(var, "").strip()
            if val:
                if val.upper() in ("C", "POSIX"):
                    return False
                break
    target = sys.stdout if stream is None else stream
    enc = getattr(target, "encoding", None) or locale.getpreferredencoding(False) or "ascii"
    try:
        "─·×–→°✓✗".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _maroon_prefix_safe(env=None) -> str:
    """Resolve aniterm maroon SGR prefix using ui.py helpers (24-bit -> 256-color -> ANSI 31)."""
    from aniterm import ui

    fn = getattr(ui, "_maroon_prefix", None)
    if callable(fn):
        return fn(env)
    if ui.supports_truecolor(env):
        r, g, b = ui.WORDMARK_MAROON_RGB
        return f"\x1b[38;2;{r};{g};{b}m"
    if ui.supports_256color(env):
        return "\x1b[38;5;124m"
    return "\x1b[31m"


def _parse_metric_number(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or "n/a" in s.lower() or "not supported" in s.lower():
        return None
    m = _NUM_RE.search(s)
    return float(m.group(0)) if m else None


def _model_label(results):
    ckpt = results.get("checkpoint")
    if ckpt:
        fname = Path(str(ckpt)).name
        if fname in _FILENAME_TO_PRESET:
            return _FILENAME_TO_PRESET[fname]
    ver = results.get("net_version")
    return f"v{ver}" if ver is not None else "unknown"


def _fmt_ms(val):
    return f"{float(val):.2f} ms"


def _fmt_iqr(iqr, dash):
    if isinstance(iqr, (list, tuple)) and len(iqr) == 2:
        return f"{float(iqr[0]):.2f}{dash}{float(iqr[1]):.2f} ms"
    return "-"


def _fmt_fps(med_ms, empty):
    if med_ms is None or med_ms <= 0:
        return empty
    fps = 1000.0 / float(med_ms)
    if fps >= 100.0:
        return f"{fps:,.0f} fps"
    if fps >= 10.0:
        return f"{fps:.1f} fps"
    return f"{fps:.2f} fps"


def _fmt_rate(kind, med_ms, oracle_med_ms, mul, empty):
    if med_ms is None or med_ms <= 0:
        return empty
    if kind == "diff" and oracle_med_ms is not None and oracle_med_ms > 0:
        ratio = float(oracle_med_ms) / float(med_ms)
        if ratio >= 10.0:
            return f"{ratio:.0f}{mul} vs Py"
        return f"{ratio:.1f}{mul} vs Py"
    return _fmt_fps(med_ms, empty)


def _format_telemetry_delta(env_before, env_after, sep, arrow, deg):
    tb = (env_before or {}).get("gpu_telemetry") or {}
    ta = (env_after or {}).get("gpu_telemetry") or {}
    parts = []

    t0 = _parse_metric_number(tb.get("temperature.gpu"))
    t1 = _parse_metric_number(ta.get("temperature.gpu"))
    if t0 is not None and t1 is not None:
        parts.append(f"{t0:.0f}{deg}C {arrow} {t1:.0f}{deg}C")
    elif t1 is not None or t0 is not None:
        t = t1 if t1 is not None else t0
        parts.append(f"{t:.0f}{deg}C")

    p0 = _parse_metric_number(tb.get("power.draw"))
    p1 = _parse_metric_number(ta.get("power.draw"))
    if p0 is not None and p1 is not None:
        parts.append(f"{p0:.1f}W {arrow} {p1:.1f}W")
    elif p1 is not None or p0 is not None:
        p = p1 if p1 is not None else p0
        parts.append(f"{p:.1f}W")

    c0 = _parse_metric_number(tb.get("clocks.current.sm"))
    c1 = _parse_metric_number(ta.get("clocks.current.sm"))
    if c0 is not None and c1 is not None:
        if int(round(c0)) == int(round(c1)):
            parts.append(f"{c1:.0f} MHz")
        else:
            parts.append(f"{c0:.0f} {arrow} {c1:.0f} MHz")
    elif c1 is not None or c0 is not None:
        c = c1 if c1 is not None else c0
        parts.append(f"{c:.0f} MHz")

    if not parts:
        return ""
    return f"GPU {sep.join(parts)}"


def format_bench_report(
    results,
    *,
    color_mode="auto",
    stream=None,
    env=None,
    out_path=None,
    profile_path=None,
    frame_source=None,
):
    """Render a compact, maroon-accented human benchmark report (TTY/NO_COLOR/LC_ALL=C safe)."""
    from aniterm.ui import Style, use_color

    target = sys.stdout if stream is None else stream
    color_on = use_color(color_mode, target)
    st = Style(color_on)
    unicode_ok = _supports_unicode(target, env=env)

    rule_ch = "─" if unicode_ok else "-"
    sep = " · " if unicode_ok else " | "
    title_sep = " · " if unicode_ok else " - "
    mul = "×" if unicode_ok else "x"
    dash = "–" if unicode_ok else "-"
    arrow = "→" if unicode_ok else "->"
    deg = "°" if unicode_ok else ""
    empty = "—" if unicode_ok else "-"

    maroon_pfx = _maroon_prefix_safe(env) if color_on else ""

    def maroon(text):
        if not color_on:
            return str(text)
        return f"{maroon_pfx}{text}\x1b[0m"

    def maroon_bold(text):
        if not color_on:
            return str(text)
        if maroon_pfx == "\x1b[31m":
            return f"\x1b[31m{text}\x1b[0m"
        return f"{maroon_pfx}\x1b[1m{text}\x1b[0m"

    def pad_right(raw, width, styler=None):
        pad = " " * max(0, width - len(raw))
        return pad + (styler(raw) if styler else raw)

    def pad_left(raw, width, styler=None):
        pad = " " * max(0, width - len(raw))
        return (styler(raw) if styler else raw) + pad

    env_before = results.get("environment") or {}
    env_after = results.get("environment_after") or {}
    native_cuda = env_before.get("native_cuda") or {}
    native_backends = list(results.get("native_backends") or [])
    model_lbl = _model_label(results)

    # Gather stage rows in canonical order (plus any unexpected extra stages containing median/iqr/p99).
    seen_keys = set()
    rows_data = []
    oracle_stats = results.get("py_diff_oracle")
    oracle_med = oracle_stats.get("median") if isinstance(oracle_stats, dict) else None

    for key, label, kind in _STAGE_SPECS:
        val = results.get(key)
        if isinstance(val, dict) and "median" in val:
            seen_keys.add(key)
            med = val.get("median")
            rows_data.append((
                key,
                label,
                kind,
                _fmt_ms(med),
                _fmt_iqr(val.get("iqr"), dash),
                _fmt_ms(val.get("p99", med)),
                _fmt_rate(kind, med, oracle_med, mul, empty),
                med,
            ))

    for key, val in results.items():
        if key in seen_keys or not isinstance(val, dict):
            continue
        if "median" in val and "iqr" in val and "p99" in val:
            med = val.get("median")
            rows_data.append((
                key,
                key.replace("_", " "),
                "renderer",
                _fmt_ms(med),
                _fmt_iqr(val.get("iqr"), dash),
                _fmt_ms(val.get("p99", med)),
                _fmt_fps(med, empty),
                med,
            ))

    # Compute crisp aligned column widths and align right edge flush with the rule.
    stage_w = max([16] + [len(r[1]) for r in rows_data])
    med_w = max([9] + [len(r[3]) for r in rows_data])
    iqr_w = max([14] + [len(r[4]) for r in rows_data])
    p99_w = max([9] + [len(r[5]) for r in rows_data])
    rate_w = max([11] + [len(r[6]) for r in rows_data])
    min_rule_w = 72
    table_w = stage_w + 2 + med_w + 2 + iqr_w + 2 + p99_w + 2 + rate_w
    if table_w < min_rule_w:
        extra = min_rule_w - table_w
        add_stage = extra // 2
        add_rate = extra - add_stage
        stage_w += add_stage
        rate_w += add_rate
        table_w = min_rule_w
    rule_w = table_w
    rule = st.dim(rule_ch * rule_w)

    lines = []

    # 1. Header block
    jp_bench = f"  {maroon('ベンチマーク')}" if unicode_ok else ""
    lines.append(f"  {maroon_bold('aniterm bench')}{st.dim(title_sep)}{st.bold(model_lbl)}{jp_bench}")
    lines.append(f"  {rule}")

    gpu_name = env_before.get("gpu") or native_cuda.get("name") or ""
    if gpu_name:
        gpu_meta = []
        sm = native_cuda.get("sm") or ""
        if sm:
            gpu_meta.append(f"{sm} Tensor Cores" if native_cuda.get("has_tc") else sm)
        vram_bytes = int(native_cuda.get("vram_bytes") or 0)
        if vram_bytes > 0:
            gpu_meta.append(f"{vram_bytes / (1024 ** 3):.1f} GiB")
        gpu_detail = f" ({sep.join(gpu_meta)})" if gpu_meta else ""
        lines.append(f"  {st.dim('GPU     ')} {st.bold(gpu_name)}{st.dim(gpu_detail)}")
    else:
        cpu_str = env_before.get("cpu") or platform.machine() or "CPU"
        py_str = env_before.get("python") or platform.python_version()
        lines.append(f"  {st.dim('Hardware')} {st.bold(cpu_str)} {st.dim(f'(Python {py_str})')}")

    # Engine status line
    torch_ver = env_before.get("torch")
    cuda_ver = env_before.get("cuda")
    driver_ver = env_before.get("driver")
    engine_parts = []
    if "native_cuda" in native_backends and "native_cpu" in native_backends:
        engine_parts.append("Native CUDA + CPU (zero PyTorch)" if not torch_ver else f"Native CUDA + CPU + PyTorch {torch_ver}")
    elif "native_cuda" in native_backends:
        engine_parts.append("Native CUDA (zero PyTorch)" if not torch_ver else f"Native CUDA + PyTorch {torch_ver}")
    elif "native_cpu" in native_backends:
        engine_parts.append("Native CPU (zero PyTorch)" if not torch_ver else f"Native CPU + PyTorch {torch_ver}")
    elif torch_ver:
        engine_parts.append(f"PyTorch {torch_ver}")
    else:
        engine_parts.append("Native")
    if cuda_ver:
        engine_parts.append(f"CUDA {cuda_ver}")
    if driver_ver:
        engine_parts.append(f"driver {driver_ver}")
    lines.append(f"  {st.dim('Engine  ')} {engine_parts[0]}" + (st.dim(sep + sep.join(engine_parts[1:])) if len(engine_parts) > 1 else ""))

    # Model line
    n_glyphs = results.get("n_glyphs")
    net_w = results.get("net_width")
    net_d = results.get("net_depth")
    model_meta = []
    if n_glyphs:
        model_meta.append(f"{n_glyphs} glyphs")
    if net_w and net_d:
        model_meta.append(f"w{net_w} d{net_d}")
    ckpt = results.get("checkpoint")
    if ckpt and Path(str(ckpt)).name not in _FILENAME_TO_PRESET:
        model_meta.append(Path(str(ckpt)).name)
    model_str = f"{model_lbl} ({sep.join(model_meta)})" if model_meta else model_lbl
    lines.append(f"  {st.dim('Model   ')} {model_str}")

    # Grid & frame sample line
    grid_raw = str(results.get("grid") or "")
    grid_disp = grid_raw.replace("x", mul) if grid_raw else "?"
    px_raw = str(results.get("pixels") or "")
    px_disp = px_raw.replace("x", mul) if px_raw else ""
    grid_parts = [f"{grid_disp} ({px_disp} px)" if px_disp else grid_disp]
    frames_raw = str(results.get("frames") or "")
    fm = _FRAMES_RE.match(frames_raw)
    if fm:
        n_f, n_r, n_w = fm.groups()
        grid_parts.append(f"{n_f} frames")
        grid_parts.append(f"{n_r} rounds")
        grid_parts.append(f"{n_w} warmup")
    elif frames_raw:
        grid_parts.append(frames_raw)
    if frame_source:
        grid_parts.append(frame_source)
    lines.append(f"  {st.dim('Grid    ')} {grid_parts[0]}" + (st.dim(sep + sep.join(grid_parts[1:])) if len(grid_parts) > 1 else ""))

    # Non-default diff options line (only when customized)
    diff_opts = []
    if results.get("tolerance", 0):
        diff_opts.append(f"tolerance={results['tolerance']}")
    if results.get("perceptual"):
        diff_opts.append("perceptual")
    if results.get("use_rep") is False:
        diff_opts.append("no-rep")
    if diff_opts:
        lines.append(f"  {st.dim('Diff    ')} {sep.join(diff_opts)}")

    # 2. Timing table
    lines.append("")
    hdr = (
        f"  {pad_left('Stage', stage_w, st.bold)}"
        f"  {pad_right('median', med_w, st.bold)}"
        f"  {pad_right('IQR', iqr_w, st.bold)}"
        f"  {pad_right('p99', p99_w, st.bold)}"
        f"  {pad_right('rate', rate_w, st.bold)}"
    )
    lines.append(hdr)
    lines.append(f"  {rule}")

    primary_key = rows_data[0][0] if rows_data else None
    for key, label, kind, med_s, iqr_s, p99_s, rate_s, med_val in rows_data:
        if kind == "oracle":
            row = (
                f"  {pad_left(label, stage_w, st.dim)}"
                f"  {pad_right(med_s, med_w, st.dim)}"
                f"  {pad_right(iqr_s, iqr_w, st.dim)}"
                f"  {pad_right(p99_s, p99_w, st.dim)}"
                f"  {pad_right(rate_s, rate_w, st.dim)}"
            )
        elif key == primary_key and kind == "renderer":
            rate_style = st.green if (med_val and (1000.0 / med_val) >= 60.0) else st.bold
            row = (
                f"  {pad_left(label, stage_w, st.bold)}"
                f"  {pad_right(med_s, med_w, st.bold)}"
                f"  {pad_right(iqr_s, iqr_w, st.dim)}"
                f"  {pad_right(p99_s, p99_w, st.dim)}"
                f"  {pad_right(rate_s, rate_w, rate_style)}"
            )
        elif kind == "diff":
            row = (
                f"  {pad_left(label, stage_w)}"
                f"  {pad_right(med_s, med_w)}"
                f"  {pad_right(iqr_s, iqr_w, st.dim)}"
                f"  {pad_right(p99_s, p99_w, st.dim)}"
                f"  {pad_right(rate_s, rate_w, st.cyan)}"
            )
        else:
            rate_style = st.green if (med_val and (1000.0 / med_val) >= 60.0) else None
            row = (
                f"  {pad_left(label, stage_w)}"
                f"  {pad_right(med_s, med_w)}"
                f"  {pad_right(iqr_s, iqr_w, st.dim)}"
                f"  {pad_right(p99_s, p99_w, st.dim)}"
                f"  {pad_right(rate_s, rate_w, rate_style)}"
            )
        lines.append(row)

    lines.append(f"  {rule}")

    # 3. Summary footer (parity + GPU telemetry delta + saved path)
    footer_parts = []
    parity = results.get("parity") or {}
    if "c_vs_py_diff_exact" in parity:
        if parity["c_vs_py_diff_exact"]:
            ok_icon = st.green("✓") if (color_on and unicode_ok) else ("✓" if unicode_ok else "[OK]")
            footer_parts.append(f"{ok_icon} C vs Python diff exact")
        else:
            fail_icon = st.red("✗") if (color_on and unicode_ok) else ("✗" if unicode_ok else "[FAIL]")
            footer_parts.append(f"{fail_icon} C vs Python diff MISMATCH")
    elif "skipped" in parity:
        warn_icon = st.yellow("!") if color_on else "[!]"
        footer_parts.append(f"{warn_icon} Parity skipped ({parity['skipped']})")

    if "graph_fp16_vs_net_fp32_mae" in parity:
        mae = parity["graph_fp16_vs_net_fp32_mae"]
        mx = parity.get("graph_fp16_vs_net_fp32_max", 0)
        footer_parts.append(st.dim(f"fp16 vs fp32 MAE {mae:.4f} (max {mx})"))

    telemetry_str = _format_telemetry_delta(env_before, env_after, sep, arrow, deg)
    if telemetry_str:
        footer_parts.append(st.dim(telemetry_str))

    if footer_parts:
        lines.append("  " + st.dim(sep).join(footer_parts))

    if out_path is not None:
        saved = str(out_path)
        if profile_path is not None:
            saved = f"{saved} (+ {Path(profile_path).name})"
        lines.append(f"  {st.dim('Saved   ')} {saved}")

    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aniterm bench", description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=None, help="Optional checkpoint path or preset")
    parser.add_argument("--net", default=None, help=f"Checkpoint path or preset (default: {DEFAULT_PRESET})")
    parser.add_argument("--out", default=None, help="Optional directory to save bench.json & profile.txt")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--grid", default="160x45", help="target cell grid COLSxROWS (e.g. 160x45, 288x81, 580x163)")
    parser.add_argument("--backend", choices=("auto", "cuda", "cpu", "all"), default="auto",
                        help="native inference backend to benchmark (default: auto)")
    parser.add_argument("--tolerance", type=int, default=0, help="DiffWriter tolerance for ANSI diff benchmarks")
    parser.add_argument("--perceptual", action="store_true", help="use perceptual redmean tolerance in ANSI diff")
    parser.add_argument("--no-rep", action="store_true", help="disable ECMA-48 REP run-length compression in ANSI diff")
    parser.add_argument("--compare-torch", action="store_true",
                        help="also benchmark legacy PyTorch GraphRenderer/NetRenderer/FastRenderer (requires torch)")
    parser.add_argument("--compile", action="store_true",
                        help="(legacy PyTorch option) also benchmark torch.compile GraphRenderer")
    parser.add_argument("--oracle-frames", type=int, default=30, help="max timed frames for Python to_ansi_diff oracle")
    parser.add_argument("--json", dest="as_json", action="store_true",
                        help="print raw machine-readable JSON to stdout")
    parser.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                        help="CLI colour mode (default: auto)")
    args = parser.parse_args(argv)

    from aniterm.ansi import DiffWriter, c_encoder_available, tables_for_net, to_ansi_diff, to_ansi_diff_bytes
    from aniterm.glyphs import CELL_H, CELL_W
    from aniterm.weights import resolve_net_path

    if args.out is not None:
        from aniterm.sources import normalize_local_path

        args.out = Path(normalize_local_path(args.out))

    ckpt_spec = args.net or args.checkpoint or DEFAULT_PRESET
    ckpt_path = resolve_net_path(ckpt_spec)
    cols, rows = parse_grid(args.grid)
    height, width = rows * CELL_H, cols * CELL_W
    use_rep = not args.no_rep

    # 1. Try native zero-PyTorch C/CUDA renderer(s) first.
    native_renderers = {}
    native_err = None
    try:
        if args.backend == "all":
            probe = _probe_native_cuda()
            if probe is not None and bool(_probe_field(probe, "available", 0)):
                r_cuda = _make_native_renderer(ckpt_path, backend="cuda")
                if r_cuda is not None:
                    native_renderers["native_cuda"] = r_cuda
            r_cpu = _make_native_renderer(ckpt_path, backend="cpu")
            if r_cpu is not None:
                native_renderers["native_cpu"] = r_cpu
        else:
            r_nat = _make_native_renderer(ckpt_path, backend=args.backend)
            if r_nat is not None:
                native_renderers[_native_runner_key(r_nat, args.backend)] = r_nat
    except Exception as exc:
        native_err = exc

    want_torch = bool(args.compare_torch or args.compile)
    has_torch = _has_module("torch")
    if want_torch and not has_torch:
        raise RuntimeError(
            "--compare-torch / --compile require PyTorch; install with `pip install aniterm-cli[train]`."
        )
    if args.backend == "cuda" and "native_cuda" not in native_renderers:
        detail = f" ({native_err})" if native_err is not None else ""
        raise RuntimeError(f"Requested --backend cuda is unavailable{detail}.")
    if args.frames < 1:
        raise ValueError("--frames must be >= 1")
    use_torch = (want_torch or not native_renderers) and has_torch
    if not native_renderers and not use_torch:
        detail = f" ({native_err})" if native_err is not None else ""
        raise RuntimeError(
            f"Native inference engine is unavailable{detail}; build with `make` or install optional PyTorch extras."
        )

    for r_nat in native_renderers.values():
        if callable(getattr(r_nat, "staging_buffer", None)):
            r_nat.staging_buffer((height, width, 3))

    frames = load_bench_frames(cols, rows, args.frames + args.warmup, allow_torch=use_torch, quiet=True)
    frame_source = "procedural" if isinstance(frames, _FrameBatch) else "Sol Levante"
    warmup_frames, timed_frames = frames[:args.warmup], frames[args.warmup:]

    primary_native = native_renderers.get("native_cuda") or native_renderers.get("native_cpu")
    custom_tables = None
    net = None
    graph_renderer = None
    compiled_renderer = None
    net_renderer = None
    exact_fn = None
    has_graph = False
    is_v2 = True
    masks_np = None
    sync_gpu = False
    torch_frames = None
    torch_warmup = None
    torch_timed = None

    try:
        if primary_native is not None:
            custom_tables = getattr(primary_native, "custom_tables", None)
            if custom_tables is None:
                try:
                    custom_tables = tables_for_net(primary_native)
                except Exception:
                    custom_tables = None

        if use_torch:
            import torch
            from aniterm.baselines import exact_cells
            from aniterm.fast import FastRenderer, GraphRenderer, cuda_kernels_compatible
            from aniterm.net import NetRenderer, load_net
            from aniterm.play import cuda_kernels_built

            torch_frames = _to_numpy_frames(frames, height, width)
            torch_warmup, torch_timed = torch_frames[:args.warmup], torch_frames[args.warmup:]

            has_cuda = torch.cuda.is_available()
            has_mps = (not has_cuda) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
            sync_gpu = has_cuda or has_mps
            net = load_net(ckpt_path, device=device)
            is_v2 = int(getattr(net, "version", 1)) >= 2
            has_graph = (
                has_cuda
                and cuda_kernels_built()
                and cuda_kernels_compatible(
                    n_glyphs=int(getattr(net, "n_glyphs", 739)),
                    version=int(getattr(net, "version", 1)),
                )[0]
            )
            if custom_tables is None:
                custom_tables = tables_for_net(net)
            masks_np = (
                net.masks.detach().float().cpu().numpy().reshape(-1, CELL_H, CELL_W)
                if hasattr(net, "masks") else None
            )
            graph_renderer = GraphRenderer(net, half=True) if has_graph else None
            compiled_renderer = GraphRenderer(net, half=True, compile=True) if (has_graph and args.compile) else None
            net_renderer = NetRenderer(net)
            exact_fn = lambda f: exact_cells(f, oklab=is_v2, alpha=is_v2, device=device)

        # Pre-render consecutive real cell frames so ANSI diff benchmarks measure genuine frame-to-frame diffs.
        if primary_native is not None:
            cell_frames = [primary_native(f) for f in frames]
            if hasattr(primary_native, "reset"):
                primary_native.reset()
        else:
            pre_renderer = GraphRenderer(net, half=True) if has_graph else NetRenderer(net)
            cell_frames = [pre_renderer(f) for f in torch_frames]

        cell_pairs = [(cell_frames[i], cell_frames[i - 1]) for i in range(1, len(cell_frames))]
        warmup_pairs = cell_pairs[:max(0, args.warmup - 1)]
        timed_pairs = cell_pairs[max(0, args.warmup - 1):]
        rounds = max(1, min(args.rounds, len(timed_frames), len(timed_pairs)))

        diff_writer = (
            DiffWriter(
                -1, rows, cols, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            )
            if c_encoder_available() else None
        )

        # Warm up all candidates before interleaved timing.
        for r_nat in native_renderers.values():
            for f in warmup_frames:
                r_nat(f)

        last_graph_cells = last_net_cells = None
        if use_torch:
            for f in torch_warmup:
                if graph_renderer is not None:
                    last_graph_cells = graph_renderer(f)
                if compiled_renderer is not None:
                    compiled_renderer(f)
                last_net_cells = net_renderer(f)
                exact_fn(f)
            if last_net_cells is None:
                if graph_renderer is not None:
                    last_graph_cells = graph_renderer(torch_timed[0])
                last_net_cells = net_renderer(torch_timed[0])
                if compiled_renderer is not None:
                    compiled_renderer(torch_timed[0])

        for cur, prev in warmup_pairs:
            if diff_writer is not None:
                diff_writer.encode(cur)
                to_ansi_diff_bytes(
                    cur, prev, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                    custom_tables=custom_tables,
                )
            to_ansi_diff(
                cur, prev, tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            )

        if not timed_pairs:
            parity = {"skipped": "need >= 2 frames for diff parity"}
        elif last_graph_cells is not None and last_net_cells is not None:
            parity = parity_check(
                last_graph_cells, last_net_cells, timed_pairs[0], is_v2=is_v2,
                tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                masks=masks_np, custom_tables=custom_tables,
            )
        elif diff_writer is not None:
            c_bytes, c_shown = to_ansi_diff_bytes(
                timed_pairs[0][0], timed_pairs[0][1],
                tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            )
            py_text, py_shown = to_ansi_diff(
                timed_pairs[0][0], timed_pairs[0][1],
                tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            )
            parity = {
                "c_vs_py_diff_exact": bool(c_bytes == py_text.encode("utf-8") and _cells_equal(c_shown, py_shown)),
            }
        else:
            parity = {"skipped": "C encoder unavailable"}

        frame_chunks = _chunks(timed_frames, rounds)
        pair_chunks = _chunks(timed_pairs, rounds)
        oracle_per_round = max(1, args.oracle_frames // rounds)
        oracle_chunks = [chunk[:oracle_per_round] for chunk in pair_chunks]

        runners = {}
        for name, r_nat in native_renderers.items():
            runners[name] = (r_nat, frame_chunks, False)

        if use_torch:
            torch_frame_chunks = _chunks(torch_timed, rounds)
            if graph_renderer is not None:
                runners["graph_fp16"] = (graph_renderer, torch_frame_chunks, True)
            if compiled_renderer is not None:
                runners["graph_fp16_compile"] = (compiled_renderer, torch_frame_chunks, True)
            runners["net_fp32"] = (net_renderer, torch_frame_chunks, sync_gpu)
            runners["exact_frame"] = (exact_fn, torch_frame_chunks, sync_gpu)

        if diff_writer is not None:
            runners["c_diff_writer"] = (lambda pair: diff_writer.encode(pair[0]), pair_chunks, False)
            runners["c_diff_bytes"] = (
                lambda pair: to_ansi_diff_bytes(
                    pair[0], pair[1], tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                    custom_tables=custom_tables,
                ),
                pair_chunks,
                False,
            )
        runners["py_diff_oracle"] = (
            lambda pair: to_ansi_diff(
                pair[0], pair[1], tolerance=args.tolerance, perceptual=args.perceptual, use_rep=use_rep,
                custom_tables=custom_tables,
            ),
            oracle_chunks,
            False,
        )

        env_before = environment(include_torch=use_torch)
        samples = interleaved_bench(runners, rounds)
        env_after = environment(include_torch=use_torch)

        meta_target = primary_native if primary_native is not None else net
        results = {
            "environment": env_before,
            "environment_after": env_after,
            **checkpoint_info(meta_target, ckpt_path),
            "native_backends": list(native_renderers.keys()),
            "grid": f"{cols}x{rows}",
            "pixels": f"{width}x{height}",
            "frames": f"{len(timed_frames)} timed across {rounds} interleaved rounds after {args.warmup} warmup",
            "tolerance": args.tolerance,
            "perceptual": bool(args.perceptual),
            "use_rep": use_rep,
            "compile": bool(args.compile),
            "parity": parity,
            **{name: stats(vals) for name, vals in samples.items()},
        }

        table = ""
        if use_torch and has_graph:
            prof_renderer = FastRenderer(net, half=True, compile=args.compile)
            for f in torch_warmup[:5]:
                prof_renderer(f)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                for frame in torch_timed[:min(30, len(torch_timed))]:
                    prof_renderer(frame)
            table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15)

        saved_json = None
        saved_profile = None
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            saved_json = args.out / "bench.json"
            saved_json.write_text(json.dumps(results, indent=2))
            if table:
                saved_profile = args.out / "profile.txt"
                saved_profile.write_text(table)
        if args.as_json:
            print(json.dumps(results, indent=2))
        else:
            from aniterm.ui import safe_print

            report = format_bench_report(
                results,
                color_mode=args.color,
                stream=sys.stdout,
                out_path=saved_json,
                profile_path=saved_profile,
                frame_source=frame_source,
            )
            safe_print(report)
            if table:
                print()
                safe_print(table)
    finally:
        for r_nat in native_renderers.values():
            close_fn = getattr(r_nat, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
