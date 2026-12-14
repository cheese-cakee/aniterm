"""Regression tests for `aniterm.sources` yt-dlp format selectors and error reporting."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from aniterm.sources import (
    _build_ytdlp_format_selector,
    _resolve_ytdlp_cached,
    _resolve_ytdlp_live,
    _summarize_ytdlp_error,
)


def _find_ytdlp_python():
    """Return an interpreter capable of `import yt_dlp` (in-process sentinel or local Python path)."""
    try:
        import yt_dlp  # noqa: F401

        return "in-process"
    except ImportError:
        pass

    candidates = [
        Path.home() / ".local" / "share" / "uv" / "tools" / "aniterm-cli" / "bin" / "python",
        Path.home() / ".local" / "share" / "uv" / "tools" / "yt-dlp" / "bin" / "python",
    ]
    ytdlp_bin = shutil.which("yt-dlp")
    if ytdlp_bin:
        try:
            first_line = Path(ytdlp_bin).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                parts = first_line[2:].strip().split()
                if parts:
                    interp = parts[1] if Path(parts[0]).name == "env" and len(parts) > 1 else parts[0]
                    candidates.insert(0, Path(interp))
        except OSError:
            pass

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            probe = subprocess.run(
                [str(cand), "-c", "import yt_dlp"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0:
                return str(cand)
    return None


def _run_ytdlp_selector_check(selectors, sample_cases=None):
    """Validate format selectors via real `yt_dlp.YoutubeDL().build_format_selector(...)` (zero network)."""
    runner = _find_ytdlp_python()
    if runner is None:
        pytest.skip("yt_dlp is not installed in this environment")

    payload = {"selectors": list(selectors), "sample_cases": sample_cases or []}
    if runner == "in-process":
        import yt_dlp

        ydl = yt_dlp.YoutubeDL({"quiet": True})
        for fmt in payload["selectors"]:
            ydl.build_format_selector(fmt)
        out = {}
        for case in payload["sample_cases"]:
            sel = ydl.build_format_selector(case["fmt"])
            chosen = list(sel({"formats": case["formats"], "incomplete_formats": False}))
            out[case["name"]] = [c.get("format_id") for c in chosen]
        return out

    script = (
        "import json, sys, yt_dlp\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ydl = yt_dlp.YoutubeDL({'quiet': True})\n"
        "for fmt in payload['selectors']:\n"
        "    ydl.build_format_selector(fmt)\n"
        "out = {}\n"
        "for case in payload['sample_cases']:\n"
        "    sel = ydl.build_format_selector(case['fmt'])\n"
        "    chosen = list(sel({'formats': case['formats'], 'incomplete_formats': False}))\n"
        "    out[case['name']] = [c.get('format_id') for c in chosen]\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [runner, "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"yt_dlp.YoutubeDL().build_format_selector failed:\n{proc.stderr or proc.stdout}"
        )
    return json.loads(proc.stdout)


def _capture_emitted_selectors(monkeypatch, tmp_path, heights=(360, 720, 1080, 2160)):
    """Capture the exact `-f` strings emitted by `_resolve_ytdlp_live` and `_resolve_ytdlp_cached`."""
    emitted = []

    def _fake_run(cmd, **kw):
        fmt_idx = cmd.index("-f") + 1
        emitted.append(cmd[fmt_idx])
        if "-o" in cmd:
            out_tpl = cmd[cmd.index("-o") + 1]
            out_file = Path(out_tpl.replace("%(ext)s", "mkv"))
            out_file.write_bytes(b"fake-mkv")
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Demo Title\n{out_file}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Live Title\nhttps://cdn.example/live.m3u8\n", stderr="")

    with monkeypatch.context() as mp:
        mp.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
        mp.setattr("aniterm.sources.subprocess.run", _fake_run)

        for mh in heights:
            _resolve_ytdlp_live(f"https://example.com/live/{mh}", max_height=mh, quiet=True)
            _resolve_ytdlp_cached(
                f"https://example.com/watch?v=vid{mh}",
                max_height=mh,
                cache_root=tmp_path / f"cache_{mh}",
                quiet=True,
            )
    return emitted


def test_ytdlp_format_selectors_have_no_field_to_field_filters(monkeypatch, tmp_path):
    """All emitted format selectors must use numeric `aspect_ratio`, never invalid `width>=height`."""
    emitted = _capture_emitted_selectors(monkeypatch, tmp_path)
    assert len(emitted) == 8
    for fmt in emitted:
        assert "width>=height" not in fmt
        assert "height>width" not in fmt
        assert "[aspect_ratio>=1]" in fmt
        assert "[aspect_ratio<1]" in fmt


def test_ytdlp_format_selectors_accepted_by_real_ytdlp_parser(monkeypatch, tmp_path):
    """Pass EVERY emitted selector through `yt_dlp.YoutubeDL().build_format_selector(...)` (zero network)."""
    emitted = _capture_emitted_selectors(monkeypatch, tmp_path)
    helper_selectors = [
        _build_ytdlp_format_selector(mh, live=live)
        for mh in (480, 720, 1080, 1440)
        for live in (False, True)
    ]

    cached_1080 = _build_ytdlp_format_selector(1080, live=False)
    live_1080 = _build_ytdlp_format_selector(1080, live=True)

    sample_cases = [
        {
            "name": "cached_landscape",
            "fmt": cached_1080,
            "formats": [
                {"format_id": "v1080", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "none", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "v2160", "ext": "webm", "url": "https://x/2", "vcodec": "vp9", "acodec": "none", "width": 3840, "height": 2160, "aspect_ratio": 1.78},
                {"format_id": "a1", "ext": "webm", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
            ],
        },
        {
            "name": "cached_portrait",
            "fmt": cached_1080,
            "formats": [
                {"format_id": "v1080p", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "none", "width": 1080, "height": 1920, "aspect_ratio": 0.56},
                {"format_id": "v2160p", "ext": "webm", "url": "https://x/2", "vcodec": "vp9", "acodec": "none", "width": 2160, "height": 3840, "aspect_ratio": 0.56},
                {"format_id": "a1", "ext": "webm", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
            ],
        },
        {
            "name": "cached_square",
            "fmt": cached_1080,
            "formats": [
                {"format_id": "v1080sq", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "none", "width": 1080, "height": 1080, "aspect_ratio": 1.0},
                {"format_id": "a1", "ext": "webm", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
            ],
        },
        {
            "name": "cached_missing_aspect_ratio",
            "fmt": cached_1080,
            "formats": [
                {"format_id": "v720", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "none", "width": 1280, "height": 720},
                {"format_id": "a1", "ext": "webm", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
            ],
        },
        {
            "name": "live_landscape",
            "fmt": live_1080,
            "formats": [
                {"format_id": "hls1080", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "mp4a", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "hls2160", "ext": "mp4", "url": "https://x/2", "vcodec": "avc1", "acodec": "mp4a", "width": 3840, "height": 2160, "aspect_ratio": 1.78},
            ],
        },
        {
            "name": "live_portrait",
            "fmt": live_1080,
            "formats": [
                {"format_id": "hls1080p", "ext": "mp4", "url": "https://x/1", "vcodec": "avc1", "acodec": "mp4a", "width": 1080, "height": 1920, "aspect_ratio": 0.56},
                {"format_id": "hls2160p", "ext": "mp4", "url": "https://x/2", "vcodec": "avc1", "acodec": "mp4a", "width": 2160, "height": 3840, "aspect_ratio": 0.56},
            ],
        },
    ]

    chosen = _run_ytdlp_selector_check(emitted + helper_selectors, sample_cases=sample_cases)
    assert chosen["cached_landscape"] == ["v1080+a1"]
    assert chosen["cached_portrait"] == ["v1080p+a1"]
    assert chosen["cached_square"] == ["v1080sq+a1"]
    assert chosen["cached_missing_aspect_ratio"] == ["v720+a1"]
    assert chosen["live_landscape"] == ["hls1080"]
    assert chosen["live_portrait"] == ["hls1080p"]


def test_ytdlp_validator_rejects_broken_width_ge_height():
    """Sanity check: verify our yt_dlp validator actually rejects the old `width>=height` syntax."""
    broken = "bv*[height<=1080][width>=height]+ba/b"
    with pytest.raises((SyntaxError, AssertionError), match="Invalid filter specification"):
        _run_ytdlp_selector_check([broken])


def test_summarize_ytdlp_error_preserves_traceback_tail_and_syntax_error():
    """Long Python tracebacks from yt-dlp must NEVER hide the final exception behind `err[:400]`."""
    frames = "\n".join(
        f'  File "/very/long/site-packages/yt_dlp/YoutubeDL_{i}.py", line {100 + i}, in step_{i}\n'
        f"    return run_step_{i}(selector, formats, context)"
        for i in range(15)
    )
    tb = (
        "Traceback (most recent call last):\n"
        f"{frames}\n"
        "SyntaxError: Invalid filter specification 'width>=height'\n"
    )
    assert len(tb) > 1200

    summary = _summarize_ytdlp_error(tb)
    first_line = summary.splitlines()[0]
    assert "SyntaxError: Invalid filter specification 'width>=height'" in first_line
    assert "step_14" in summary


def test_summarize_ytdlp_error_prioritizes_ytdlp_error_lines():
    """Verbose WARNING/info prefixes must not crowd out the final `ERROR:` line."""
    noisy = (
        "\n".join(f"WARNING: [youtube] noise line {i} " + ("x" * 60) for i in range(10))
        + "\nERROR: [youtube] 5yb2N3pnztU: Sign in to confirm you're not a bot.\n"
    )
    summary = _summarize_ytdlp_error(noisy)
    assert summary == "ERROR: [youtube] 5yb2N3pnztU: Sign in to confirm you're not a bot."


def test_resolve_ytdlp_cached_and_live_surface_tail_errors(monkeypatch, tmp_path):
    """Both `_resolve_ytdlp_cached` and `_resolve_ytdlp_live` must preserve tail errors on failure."""
    long_tb = (
        "Traceback (most recent call last):\n"
        + ("  File '/opt/yt_dlp/a.py', line 17, in main\n    call()\n" * 12)
        + "SyntaxError: Invalid filter specification 'bad'\n"
    )

    def _fail(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=long_tb)

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _fail)

    with pytest.raises(RuntimeError) as exc_cached:
        _resolve_ytdlp_cached("https://example.com/watch?v=abc", cache_root=tmp_path, quiet=True)
    assert "SyntaxError: Invalid filter specification 'bad'" in str(exc_cached.value).splitlines()[0]

    with pytest.raises(RuntimeError) as exc_live:
        _resolve_ytdlp_live("https://example.com/live", quiet=True)
    assert "SyntaxError: Invalid filter specification 'bad'" in str(exc_live.value).splitlines()[0]
