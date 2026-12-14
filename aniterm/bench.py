"""Interleaved per-frame latency benchmark of the native C/CUDA (and optional PyTorch) playback path.

Usage: aniterm bench [CHECKPOINT] [--net v3.2] [--out runs/NAME] [--frames N] [--warmup N] [--rounds R] [--grid COLSxROWS]
"""

import argparse
import importlib.util
import inspect
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from aniterm._constants import DEFAULT_PRESET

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


def load_bench_frames(cols, rows, count, *, allow_torch=True):
    """Load held-out Sol Levante frames (or zero-NumPy procedural frames when dataset/torch/cv2 is absent)."""
    from aniterm.glyphs import CELL_H, CELL_W

    width, height = cols * CELL_W, rows * CELL_H
    can_try_dataset = (load_frames is not _DEFAULT_LOAD_FRAMES) or (
        allow_torch and _has_module("torch") and _has_module("numpy")
    )
    if not can_try_dataset:
        print(
            "[aniterm] benchmarking on procedural anime frames (zero PyTorch/NumPy path).",
            file=sys.stderr,
        )
        return _generate_procedural_frames(height, width, count)

    try:
        raw = load_frames()
        _, held_out = split(raw)
    except (FileNotFoundError, ImportError):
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

    frames = load_bench_frames(cols, rows, args.frames + args.warmup, allow_torch=use_torch)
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

        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "bench.json").write_text(json.dumps(results, indent=2))
            if table:
                (args.out / "profile.txt").write_text(table)
        print(json.dumps(results, indent=2))
        if table:
            print(table)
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
