"""Tests for `aniterm bench` human-readable report formatting, color/ASCII fallbacks, and `--json` contract."""

import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from aniterm import bench

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _sample_results(**overrides):
    data = {
        "environment": {
            "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
            "driver": "617.42",
            "gpu_telemetry": {
                "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
                "driver_version": "617.42",
                "temperature.gpu": "41",
                "power.draw": "14.90 W",
                "power.limit": "[N/A]",
                "clocks.current.sm": "2400 MHz",
                "clocks.max.sm": "3105 MHz",
            },
            "native_cuda": {
                "available": True,
                "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
                "sm": "sm_89",
                "has_tc": True,
                "vram_bytes": 6438780928,
                "driver": "13.4",
                "runtime": "12.6",
            },
            "torch": None,
            "cuda": "12.6",
            "python": "3.12.3",
            "cpu": "x86_64",
        },
        "environment_after": {
            "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
            "driver": "617.42",
            "gpu_telemetry": {
                "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
                "driver_version": "617.42",
                "temperature.gpu": "42",
                "power.draw": "16.50 W",
                "power.limit": "[N/A]",
                "clocks.current.sm": "2400 MHz",
                "clocks.max.sm": "3105 MHz",
            },
            "native_cuda": {
                "available": True,
                "name": "NVIDIA GeForce RTX 4050 Laptop GPU",
                "sm": "sm_89",
                "has_tc": True,
                "vram_bytes": 6438780928,
                "driver": "13.4",
                "runtime": "12.6",
            },
            "torch": None,
            "cuda": "12.6",
            "python": "3.12.3",
            "cpu": "x86_64",
        },
        "net_version": 3,
        "net_width": 64,
        "net_depth": 2,
        "n_glyphs": 739,
        "checkpoint": "/home/user/.cache/aniterm/aniterm_v32.safetensors",
        "native_backends": ["native_cuda"],
        "grid": "160x45",
        "pixels": "960x540",
        "frames": "60 timed across 5 interleaved rounds after 10 warmup",
        "tolerance": 0,
        "perceptual": False,
        "use_rep": True,
        "compile": False,
        "parity": {"c_vs_py_diff_exact": True},
        "native_cuda": {"n": 60, "median": 1.669, "iqr": [1.62, 1.71], "p99": 1.88, "min": 1.59, "max": 1.91},
        "c_diff_writer": {"n": 60, "median": 0.171, "iqr": [0.16, 0.18], "p99": 0.21, "min": 0.15, "max": 0.23},
        "c_diff_bytes": {"n": 60, "median": 0.412, "iqr": [0.38, 0.45], "p99": 0.58, "min": 0.36, "max": 0.60},
        "py_diff_oracle": {"n": 30, "median": 25.13, "iqr": [24.87, 25.41], "p99": 28.27, "min": 24.18, "max": 28.51},
    }
    data.update(overrides)
    return data


class _FakeStream(io.StringIO):
    def __init__(self, *, tty=False, encoding="utf-8"):
        super().__init__()
        self._tty = tty
        self._encoding = encoding

    def isatty(self):
        return self._tty

    @property
    def encoding(self):
        return self._encoding


def test_format_bench_report_plain_non_tty_content_and_alignment(monkeypatch):
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("LC_ALL", "C.UTF-8")

    stream = _FakeStream(tty=False, encoding="utf-8")
    report = bench.format_bench_report(
        _sample_results(),
        color_mode="auto",
        stream=stream,
        out_path=Path("runs/demo/bench.json"),
        frame_source="procedural",
    )

    assert "\x1b" not in report, "non-TTY auto mode must not emit ANSI escapes"
    assert "aniterm bench · v3.2" in report
    assert "NVIDIA GeForce RTX 4050 Laptop GPU" in report
    assert "sm_89 Tensor Cores" in report
    assert "6.0 GiB" in report
    assert "Native CUDA (zero PyTorch)" in report
    assert "739 glyphs" in report
    assert "160×45 (960×540 px)" in report
    assert "60 frames · 5 rounds · 10 warmup · procedural" in report
    assert "Native CUDA" in report and "599 fps" in report
    assert "C diff writer" in report and "147× vs Py" in report
    assert "C diff bytes" in report and "61× vs Py" in report
    assert "Python oracle" in report and "39.8 fps" in report
    assert "✓ C vs Python diff exact" in report
    assert "41°C → 42°C" in report
    assert "14.9W → 16.5W" in report
    assert "2400 MHz" in report
    assert "runs/demo/bench.json" in report

    # Table header, rule, and every stage row share identical visible width (flush right edge).
    lines = report.splitlines()
    rule_lines = [ln for ln in lines if "────────" in ln]
    assert len(rule_lines) == 3
    rule_width = len(rule_lines[0])
    stage_lines = [ln for ln in lines if any(s in ln for s in ("Stage", "Native CUDA", "C diff writer", "C diff bytes", "Python oracle")) and "Engine" not in ln]
    assert len(stage_lines) == 5
    for ln in stage_lines:
        assert len(ln) == rule_width, f"misaligned row width {len(ln)} != {rule_width}: {ln!r}"


def test_format_bench_report_color_tiers_and_no_color(monkeypatch):
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    tty_stream = _FakeStream(tty=True, encoding="utf-8")

    # 1. Truecolor maroon (#B01C33)
    tc_env = {"COLORTERM": "truecolor", "TERM": "xterm-256color"}
    monkeypatch.delenv("NO_COLOR", raising=False)
    rep_tc = bench.format_bench_report(_sample_results(), color_mode="always", stream=tty_stream, env=tc_env)
    assert "\x1b[38;2;176;28;51m" in rep_tc
    assert "\x1b[38;2;176;28;51mベンチマーク\x1b[0m" in rep_tc

    # Visible alignment stays identical after stripping ANSI escapes
    plain_lines = [_strip_ansi(ln) for ln in rep_tc.splitlines()]
    rule_w = len([ln for ln in plain_lines if "────────" in ln][0])
    for ln in plain_lines:
        if any(s in ln for s in ("Stage", "Native CUDA", "C diff writer", "C diff bytes", "Python oracle")) and "Engine" not in ln:
            assert len(ln) == rule_w

    # 2. 256-color fallback (ANSI 124)
    env_256 = {"TERM": "xterm-256color"}
    rep_256 = bench.format_bench_report(_sample_results(), color_mode="always", stream=tty_stream, env=env_256)
    assert "\x1b[38;5;124m" in rep_256
    assert "\x1b[38;2;" not in rep_256

    # 3. 16-color fallback (plain ANSI 31, never 1;31)
    env_16 = {"TERM": "xterm"}
    rep_16 = bench.format_bench_report(_sample_results(), color_mode="always", stream=tty_stream, env=env_16)
    assert "\x1b[31m" in rep_16
    assert "\x1b[31m\x1b[1m" not in rep_16

    # 4. NO_COLOR disables all ANSI escapes even on a TTY
    monkeypatch.setenv("NO_COLOR", "1")
    rep_nc = bench.format_bench_report(_sample_results(), color_mode="auto", stream=tty_stream, env=tc_env)
    assert "\x1b" not in rep_nc


def test_format_bench_report_lc_all_c_and_ascii_stream_fallback(monkeypatch):
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    # LC_ALL=C triggers pure ASCII fallback even on a UTF-8 stream
    utf8_stream = _FakeStream(tty=False, encoding="utf-8")
    rep_c = bench.format_bench_report(
        _sample_results(),
        color_mode="never",
        stream=utf8_stream,
        env={"LC_ALL": "C"},
    )
    assert rep_c.isascii(), f"LC_ALL=C output must be pure ASCII:\n{rep_c}"
    assert "[OK] C vs Python diff exact" in rep_c
    assert "41C -> 42C" in rep_c
    assert "147x vs Py" in rep_c
    assert "160x45 (960x540 px)" in rep_c

    # Narrow ASCII stream encoding also triggers pure ASCII fallback
    ascii_stream = _FakeStream(tty=False, encoding="ascii")
    rep_ascii = bench.format_bench_report(
        _sample_results(),
        color_mode="never",
        stream=ascii_stream,
        env={"LANG": "C.UTF-8"},
    )
    assert rep_ascii.isascii()


def test_format_bench_report_edge_cases(monkeypatch):
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    stream = _FakeStream(tty=False, encoding="utf-8")

    # CPU-only, no GPU telemetry, parity skipped, custom diff options, zero median guard
    cpu_res = {
        "environment": {
            "gpu": "",
            "driver": "",
            "gpu_telemetry": {},
            "native_cuda": None,
            "torch": None,
            "cuda": None,
            "python": "3.12.3",
            "cpu": "arm64",
        },
        "environment_after": {"gpu_telemetry": {}},
        "net_version": 3,
        "net_width": 64,
        "net_depth": 2,
        "n_glyphs": 1024,
        "checkpoint": "/tmp/custom_net.safetensors",
        "native_backends": ["native_cpu"],
        "grid": "160x45",
        "pixels": "960x540",
        "frames": "10 timed across 2 interleaved rounds after 2 warmup",
        "tolerance": 2,
        "perceptual": True,
        "use_rep": False,
        "parity": {"skipped": "C encoder unavailable"},
        "native_cpu": {"n": 10, "median": 0.0, "iqr": [0.0, 0.0], "p99": 0.0},
    }
    rep_cpu = bench.format_bench_report(cpu_res, color_mode="never", stream=stream)
    assert "Hardware" in rep_cpu and "arm64" in rep_cpu
    assert "Native CPU (zero PyTorch)" in rep_cpu
    assert "custom_net.safetensors" in rep_cpu
    assert "tolerance=2" in rep_cpu and "perceptual" in rep_cpu and "no-rep" in rep_cpu
    assert "Parity skipped (C encoder unavailable)" in rep_cpu
    assert "GPU " not in rep_cpu

    # Parity failure + legacy PyTorch stages + MAE/max
    fail_res = _sample_results(
        parity={
            "alpha_masks": True,
            "graph_fp16_vs_net_fp32_mae": 0.125,
            "graph_fp16_vs_net_fp32_max": 3,
            "c_vs_py_diff_exact": False,
        },
        graph_fp16={"n": 10, "median": 2.1, "iqr": [2.0, 2.2], "p99": 2.5},
        net_fp32={"n": 10, "median": 4.2, "iqr": [4.0, 4.4], "p99": 4.9},
    )
    rep_fail = bench.format_bench_report(fail_res, color_mode="never", stream=stream)
    assert "✗ C vs Python diff MISMATCH" in rep_fail
    assert "fp16 vs fp32 MAE 0.1250 (max 3)" in rep_fail
    assert "Graph fp16" in rep_fail
    assert "Net fp32" in rep_fail


def test_bench_cli_human_and_json_and_out(tmp_path):
    """Live fast end-to-end check of `aniterm bench`, `--json`, and `--out`."""
    # 1. Human mode (default): clean summary table, NOT raw JSON
    r_human = subprocess.run(
        [sys.executable, "-m", "aniterm.cli", "bench", "--frames", "6", "--warmup", "2", "--rounds", "2"],
        capture_output=True,
        text=True,
    )
    assert r_human.returncode == 0, r_human.stderr
    assert not r_human.stdout.lstrip().startswith("{"), "default bench output must be formatted table, not raw JSON"
    assert "aniterm bench" in r_human.stdout
    assert "Stage" in r_human.stdout and "median" in r_human.stdout and "rate" in r_human.stdout
    assert "C vs Python diff exact" in r_human.stdout

    # 2. --json mode + --out: spotless valid JSON on stdout, zero noise on stderr, matching bench.json on disk
    out_dir = tmp_path / "bench_out"
    r_json = subprocess.run(
        [
            sys.executable, "-m", "aniterm.cli", "bench",
            "--frames", "6", "--warmup", "2", "--rounds", "2",
            "--out", str(out_dir), "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert r_json.returncode == 0, r_json.stderr
    assert r_json.stderr == "", f"--json must not emit stderr chatter: {r_json.stderr!r}"
    payload = json.loads(r_json.stdout)
    assert payload["grid"] == "160x45"
    assert payload["pixels"] == "960x540"
    assert payload["parity"]["c_vs_py_diff_exact"] is True
    assert "native_cuda" in payload or "native_cpu" in payload
    assert "py_diff_oracle" in payload

    saved = out_dir / "bench.json"
    assert saved.is_file()
    assert json.loads(saved.read_text()) == payload

    # 3. --out in human mode prints the Saved path footer
    out_dir2 = tmp_path / "bench_human_out"
    r_out = subprocess.run(
        [
            sys.executable, "-m", "aniterm.cli", "bench",
            "--frames", "4", "--warmup", "1", "--rounds", "2",
            "--out", str(out_dir2),
        ],
        capture_output=True,
        text=True,
    )
    assert r_out.returncode == 0, r_out.stderr
    assert (out_dir2 / "bench.json").is_file()
    assert "bench.json" in r_out.stdout


def test_bench_help_lists_json_and_color():
    r = subprocess.run(
        [sys.executable, "-m", "aniterm.cli", "bench", "--help"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0
    assert "--json" in r.stdout
    assert "--color" in r.stdout
