"""Regression tests for `aniterm.sources` yt-dlp format selectors and error reporting."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from aniterm.sources import (
    MediaSource,
    _build_ytdlp_format_selector,
    _detect_ytdlp_js_runtimes,
    _is_youtube_retryable_error,
    _is_youtube_url,
    _media_source_from_ytdlp_info,
    _resolve_ytdlp_cached,
    _resolve_ytdlp_live,
    _resolve_ytdlp_stream,
    _summarize_ytdlp_error,
    _youtube_js_args,
    expand_inputs,
    is_capture,
    media_cache_dir,
    resolve_source,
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
        _build_ytdlp_format_selector(mh, live=live, prefer_hls=prefer_hls, prefer_https=prefer_https)
        for mh in (480, 720, 1080, 1440)
        for live, prefer_hls, prefer_https in (
            (False, False, False),
            (False, True, False),
            (False, False, True),
            (True, False, False),
        )
    ]

    cached_1080 = _build_ytdlp_format_selector(1080, live=False)
    cached_hls_1080 = _build_ytdlp_format_selector(1080, live=False, prefer_hls=True)
    stream_https_1080 = _build_ytdlp_format_selector(1080, live=False, prefer_https=True)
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
            "name": "cached_hls_prefers_m3u8_audio_and_video",
            "fmt": cached_hls_1080,
            "formats": [
                {"format_id": "v_https", "ext": "mp4", "protocol": "https", "url": "https://x/1", "vcodec": "av01", "acodec": "none", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "v_hls", "ext": "mp4", "protocol": "m3u8_native", "url": "https://x/2.m3u8", "vcodec": "vp09", "acodec": "none", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "a_https", "ext": "webm", "protocol": "https", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
                {"format_id": "a_hls", "ext": "mp4", "protocol": "m3u8_native", "url": "https://x/4.m3u8", "vcodec": "none", "acodec": "mp4a"},
            ],
        },
        {
            "name": "stream_https_prefers_direct_https_over_m3u8",
            "fmt": stream_https_1080,
            "formats": [
                {"format_id": "v_https", "ext": "mp4", "protocol": "https", "url": "https://x/1", "vcodec": "av01", "acodec": "none", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "v_hls", "ext": "mp4", "protocol": "m3u8_native", "url": "https://x/2.m3u8", "vcodec": "vp09", "acodec": "none", "width": 1920, "height": 1080, "aspect_ratio": 1.78},
                {"format_id": "a_https", "ext": "webm", "protocol": "https", "url": "https://x/3", "vcodec": "none", "acodec": "opus"},
                {"format_id": "a_hls", "ext": "mp4", "protocol": "m3u8_native", "url": "https://x/4.m3u8", "vcodec": "none", "acodec": "mp4a"},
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
    assert chosen["cached_hls_prefers_m3u8_audio_and_video"] == ["v_hls+a_hls"]
    assert chosen["stream_https_prefers_direct_https_over_m3u8"] == ["v_https+a_https"]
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


def test_is_youtube_url_matches_only_youtube_hosts():
    for yt in (
        "https://youtu.be/EvRTJbVcFQA",
        "https://www.youtube.com/watch?v=5yb2N3pnztU",
        "https://m.youtube.com/watch?v=5yb2N3pnztU",
        "https://music.youtube.com/watch?v=5yb2N3pnztU",
        "https://www.youtube-nocookie.com/embed/5yb2N3pnztU",
    ):
        assert _is_youtube_url(yt), yt

    for non_yt in (
        "https://vimeo.com/12345",
        "https://www.twitch.tv/someone",
        "https://notyoutube.com/watch?v=123",
        "https://example.com/youtube.com/video",
        "not a url",
    ):
        assert not _is_youtube_url(non_yt), non_yt


def test_detect_ytdlp_js_runtimes_checks_path_and_nvm_fallback(monkeypatch, tmp_path):
    """JS runtime detector respects deno > node > bun > quickjs priority and finds nvm node off-PATH."""
    fake_home = tmp_path / "home"
    nvm_old = fake_home / ".nvm" / "versions" / "node" / "v20.11.0" / "bin" / "node"
    nvm_new = fake_home / ".nvm" / "versions" / "node" / "v26.13.1" / "bin" / "node"
    for p in (nvm_old, nvm_new):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o755)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    orig_is_file = Path.is_file

    def _only_fake_home(self):
        if str(self).startswith(("/usr/local/bin/", "/opt/homebrew/bin/")):
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _only_fake_home)

    runtimes = _detect_ytdlp_js_runtimes()
    assert runtimes == [("node", str(nvm_new))]
    assert _youtube_js_args(runtimes) == [
        "--js-runtimes",
        f"node:{nvm_new}",
        "--remote-components",
        "ejs:github",
    ]

    # When deno is on PATH, deno takes top priority over node
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("deno", "node") else None)
    runtimes_prio = _detect_ytdlp_js_runtimes()
    assert [rt for rt, _ in runtimes_prio[:2]] == ["deno", "node"]
    assert _youtube_js_args(runtimes_prio)[:2] == ["--js-runtimes", "deno:/usr/bin/deno"]


def test_youtube_passthrough_vs_non_youtube_js_args(monkeypatch, tmp_path):
    """YouTube URLs get `--js-runtimes` + `--remote-components ejs:github`; non-YouTube URLs stay untouched."""
    seen_cmds = []

    def _ok_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        out_tpl = cmd[cmd.index("-o") + 1]
        out_file = Path(out_tpl.replace("%(ext)s", "mkv"))
        out_file.write_bytes(b"fake-mkv")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"Title\n{out_file}\n", stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _ok_run)

    _resolve_ytdlp_cached("https://youtu.be/EvRTJbVcFQA", cache_root=tmp_path / "yt", quiet=True)
    _resolve_ytdlp_cached("https://vimeo.com/123456", cache_root=tmp_path / "vimeo", quiet=True)

    yt_cmd, vimeo_cmd = seen_cmds
    assert "--js-runtimes" in yt_cmd and "node:/opt/node/bin/node" in yt_cmd
    assert "--remote-components" in yt_cmd and "ejs:github" in yt_cmd
    assert "--js-runtimes" not in vimeo_cmd
    assert "--remote-components" not in vimeo_cmd
    assert "--extractor-args" not in vimeo_cmd


def test_youtube_cached_403_auto_retries_and_isolates_partials(monkeypatch, tmp_path):
    """HTTP 403 on primary attempt automatically falls back through IPv4/clients/HLS and keeps cache clean."""
    seen_cmds = []

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        out_tpl = cmd[cmd.index("-o") + 1]
        out_dir = Path(out_tpl).parent
        if len(seen_cmds) <= 2:
            # Leave partial files behind in failed attempts
            (out_dir / "partial.f251.webm").write_bytes(b"partial")
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="ERROR: unable to download video data: HTTP Error 403: Forbidden\n",
            )
        # Succeed on fallback 2 (HLS-first + visionos,android_vr)
        out_file = Path(out_tpl.replace("%(ext)s", "mkv"))
        out_file.write_bytes(b"clean-1080p-mkv")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"EvRTJbVcFQA Title\n{out_file}\n", stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)

    src = _resolve_ytdlp_cached("https://youtu.be/EvRTJbVcFQA", cache_root=tmp_path, quiet=True)
    assert src.title == "EvRTJbVcFQA Title"
    assert Path(src.video_url).read_bytes() == b"clean-1080p-mkv"
    assert len(seen_cmds) == 3

    # Attempt 0: primary with JS runtime + EJS
    assert "--js-runtimes" in seen_cmds[0]
    assert "--force-ipv4" not in seen_cmds[0]
    # Attempt 1: IPv4 + rm-cache-dir + default,web_safari,android_vr
    assert "--force-ipv4" in seen_cmds[1] and "--rm-cache-dir" in seen_cmds[1]
    assert "youtube:player_client=default,web_safari,android_vr" in seen_cmds[1]
    # Attempt 2: IPv4 + HLS-first selector + visionos,android_vr
    assert "--force-ipv4" in seen_cmds[2]
    assert "youtube:player_client=visionos,android_vr" in seen_cmds[2]
    assert "[protocol^=m3u8]" in seen_cmds[2][seen_cmds[2].index("-f") + 1]

    # LRU cache contains ONLY the published final file + .meta (zero leftover partials or retry dirs)
    cdir = media_cache_dir(tmp_path)
    names = sorted(p.name for p in cdir.iterdir())
    assert len(names) == 2 and all(not n.startswith(".dl-") and ".f251" not in n for n in names)


def test_youtube_old_ytdlp_strips_unsupported_js_options(monkeypatch, tmp_path):
    """Older yt-dlp versions rejecting `--js-runtimes` must transparently retry without JS flags."""
    seen_cmds = []

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if "--js-runtimes" in cmd:
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="yt-dlp: error: no such option: --js-runtimes\n")
        out_tpl = cmd[cmd.index("-o") + 1]
        out_file = Path(out_tpl.replace("%(ext)s", "mkv"))
        out_file.write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, stdout=f"Old yt-dlp OK\n{out_file}\n", stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)

    src = _resolve_ytdlp_cached("https://youtu.be/EvRTJbVcFQA", cache_root=tmp_path, quiet=True)
    assert src.title == "Old yt-dlp OK"
    assert len(seen_cmds) == 2
    assert "--js-runtimes" in seen_cmds[0]
    assert "--js-runtimes" not in seen_cmds[1] and "--remote-components" not in seen_cmds[1]


def test_youtube_403_respects_cookies_and_skips_permanent_errors(monkeypatch, tmp_path):
    """Never retry unauthenticated fallbacks when cookies were passed or on permanent Private/Unavailable errors."""
    calls = []

    def _fail_403(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: unable to download video data: HTTP Error 403: Forbidden\n")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _fail_403)

    with pytest.raises(RuntimeError, match="HTTP Error 403"):
        _resolve_ytdlp_cached("https://youtu.be/EvRTJbVcFQA", cookies_from_browser="chrome", cache_root=tmp_path, quiet=True)
    assert len(calls) == 1

    calls.clear()

    def _fail_private(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: [youtube] xyz: Private video.\n")

    monkeypatch.setattr("aniterm.sources.subprocess.run", _fail_private)
    assert not _is_youtube_retryable_error("ERROR: [youtube] xyz: Private video.")
    with pytest.raises(RuntimeError, match="Private video"):
        _resolve_ytdlp_cached("https://youtu.be/EvRTJbVcFQA", cache_root=tmp_path / "p", quiet=True)
    assert len(calls) == 1


def test_youtube_live_403_auto_retries(monkeypatch):
    """`_resolve_ytdlp_live` also applies JS args and retries YouTube 403/format failures cleanly."""
    seen_cmds = []

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if len(seen_cmds) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: HTTP Error 403: Forbidden\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="Live Anime\nhttps://manifest.googlevideo.com/live.m3u8\n", stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)

    src = _resolve_ytdlp_live("https://www.youtube.com/watch?v=live123", quiet=True)
    assert src.is_live and src.video_url == "https://manifest.googlevideo.com/live.m3u8"
    assert src.original_url == "https://www.youtube.com/watch?v=live123"
    assert len(seen_cmds) == 2
    assert "--js-runtimes" in seen_cmds[0]
    assert "--force-ipv4" in seen_cmds[1]
    assert "youtube:player_client=default,web_safari,android_vr" in seen_cmds[1]


def test_resolve_source_youtube_uses_fast_direct_stream_and_preserves_original_url(monkeypatch, tmp_path):
    """Uncached YouTube URLs default to fast direct dual-URL streaming with canonical `original_url` & metadata."""
    seen_cmds = []
    seen_kwargs = []
    payload = {
        "title": "BLEACH TYBW OP",
        "duration": 90.0,
        "requested_formats": [
            {
                "format_id": "399",
                "url": "https://rr1.googlevideo.com/videoplayback?itag=399",
                "protocol": "https",
                "width": 1920,
                "height": 1080,
                "fps": 24.0,
                "http_headers": {"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
            },
            {
                "format_id": "251",
                "url": "https://rr1.googlevideo.com/videoplayback?itag=251",
                "protocol": "https",
                "http_headers": {"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
            },
        ],
    }

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)
    monkeypatch.setattr("aniterm.sources._verify_stream_source_accessible", lambda src: (True, ""))

    src = resolve_source("https://youtu.be/EvRTJbVcFQA", max_height=1080, cache_root=tmp_path, quiet=True)
    assert len(seen_cmds) == 1
    assert "-J" in seen_cmds[0]
    assert "youtube:player_client=visionos,android_vr" in seen_cmds[0]
    assert src.video_url == "https://rr1.googlevideo.com/videoplayback?itag=399"
    assert src.audio_url == "https://rr1.googlevideo.com/videoplayback?itag=251"
    assert src.original_url == "https://youtu.be/EvRTJbVcFQA"
    assert src.title == "BLEACH TYBW OP"
    assert src.duration == 90.0
    assert src.fps_override == 24.0
    assert abs(src.aspect_override - (16.0 / 9.0)) < 1e-4
    assert src.seekable is True and src.is_live is False
    assert src.headers["User-Agent"] == "Mozilla/5.0"
    assert "-headers" in src.input_args


def test_resolve_source_cache_hit_skips_ytdlp_and_preserves_original_url(monkeypatch, tmp_path):
    """If the URL is already cached on disk, `resolve_source` returns it instantly with `original_url` set."""
    import hashlib

    url = "https://www.youtube.com/watch?v=5yb2N3pnztU"
    cdir = media_cache_dir(tmp_path)
    key = hashlib.sha256(f"{url}|h=1080".encode("utf-8")).hexdigest()[:16]
    cached_file = cdir / f"{key}.mkv"
    cached_file.write_bytes(b"cached-video-data")
    (cdir / f"{key}.meta").write_text("SPECIALZ", encoding="utf-8")

    monkeypatch.setattr(
        "aniterm.sources._resolve_ytdlp_stream",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache hit must not call _resolve_ytdlp_stream")),
    )

    src = resolve_source(url, max_height=1080, cache_root=tmp_path, quiet=True)
    assert src.video_url == str(cached_file)
    assert src.title == "SPECIALZ"
    assert src.original_url == url
    assert src.seekable is True


def test_resolve_source_falls_back_to_cached_when_direct_stream_protocol_unsupported(monkeypatch, tmp_path):
    """When direct stream fails (e.g. non-ffmpeg dash segments), `resolve_source` falls back to cached download."""
    url = "https://youtu.be/EvRTJbVcFQA"
    fallback_called = []

    monkeypatch.setattr(
        "aniterm.sources._resolve_ytdlp_stream",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("yt-dlp format protocol 'http_dash_segments' requires local download")),
    )

    def _fake_cached(u, **kw):
        fallback_called.append(u)
        return MediaSource(video_url=str(tmp_path / "fallback.mkv"), title="Fallback", original_url=u)

    monkeypatch.setattr("aniterm.sources._resolve_ytdlp_cached", _fake_cached)

    src = resolve_source(url, max_height=1080, cache_root=tmp_path, quiet=True)
    assert fallback_called == [url]
    assert src.original_url == url and src.title == "Fallback"

    # Permanent errors (e.g. Private video) must NOT waste time falling back to cached download
    fallback_called.clear()
    monkeypatch.setattr(
        "aniterm.sources._resolve_ytdlp_stream",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("yt-dlp failed: ERROR: Private video")),
    )
    with pytest.raises(RuntimeError, match="Private video"):
        resolve_source(url, max_height=1080, cache_root=tmp_path, quiet=True)
    assert fallback_called == []


def test_resolve_ytdlp_stream_retries_on_403_with_hls_fallback(monkeypatch):
    """`_resolve_ytdlp_stream` retries YouTube 403/extraction failures with IPv4 + HLS + JS fallback."""
    seen_cmds = []
    ok_payload = {
        "title": "Recovered HLS",
        "duration": 90.0,
        "requested_formats": [
            {"format_id": "616", "url": "https://manifest.googlevideo.com/v.m3u8", "protocol": "m3u8_native", "width": 1920, "height": 1080, "fps": 24.0},
            {"format_id": "234", "url": "https://manifest.googlevideo.com/a.m3u8", "protocol": "m3u8_native"},
        ],
    }

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        if len(seen_cmds) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: HTTP Error 403: Forbidden\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(ok_payload), stderr="")

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources._detect_ytdlp_js_runtimes", lambda: [("node", "/opt/node/bin/node")])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)
    monkeypatch.setattr("aniterm.sources._verify_stream_source_accessible", lambda src: (True, ""))

    src = _resolve_ytdlp_stream("https://youtu.be/EvRTJbVcFQA", max_height=1080, quiet=True)
    assert len(seen_cmds) == 2
    assert "youtube:player_client=visionos,android_vr" in seen_cmds[0]
    assert "[protocol^=m3u8]" in seen_cmds[0][seen_cmds[0].index("-f") + 1]
    assert "--force-ipv4" in seen_cmds[1]
    assert "--js-runtimes" in seen_cmds[1]
    assert "youtube:player_client=default,web_safari,android_vr" in seen_cmds[1]
    assert src.video_url == "https://manifest.googlevideo.com/v.m3u8"
    assert src.audio_url == "https://manifest.googlevideo.com/a.m3u8"
    assert src.original_url == "https://youtu.be/EvRTJbVcFQA"


def test_resolve_ytdlp_stream_preflight_catches_cdn_403_and_retries_hls(monkeypatch):
    """If primary HTTPS DASH URLs return CDN HTTP 403 on 1-byte preflight, auto-advance to HLS fallback."""
    seen_cmds = []
    https_payload = {
        "title": "Blocked HTTPS DASH",
        "duration": 90.0,
        "requested_formats": [
            {"format_id": "399", "url": "https://rr1.googlevideo.com/blocked_v", "protocol": "https", "width": 1920, "height": 1080, "fps": 24.0},
            {"format_id": "251", "url": "https://rr1.googlevideo.com/blocked_a", "protocol": "https"},
        ],
    }
    hls_payload = {
        "title": "Working HLS 1080p",
        "duration": 90.0,
        "requested_formats": [
            {"format_id": "616", "url": "https://manifest.googlevideo.com/ok_v.m3u8", "protocol": "m3u8_native", "width": 1920, "height": 1080, "fps": 24.0},
            {"format_id": "234", "url": "https://manifest.googlevideo.com/ok_a.m3u8", "protocol": "m3u8_native"},
        ],
    }

    def _run(cmd, **kw):
        seen_cmds.append(list(cmd))
        payload = https_payload if len(seen_cmds) == 1 else hls_payload
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    def _probe(src):
        if "blocked" in src.video_url:
            return False, "HTTP Error 403: Forbidden"
        return True, ""

    monkeypatch.setattr("aniterm.sources._find_ytdlp_cmd", lambda: ["yt-dlp"])
    monkeypatch.setattr("aniterm.sources.subprocess.run", _run)
    monkeypatch.setattr("aniterm.sources._verify_stream_source_accessible", _probe)

    src = _resolve_ytdlp_stream("https://youtu.be/EvRTJbVcFQA", max_height=1080, quiet=True)
    assert len(seen_cmds) == 2
    assert src.video_url == "https://manifest.googlevideo.com/ok_v.m3u8"
    assert src.audio_url == "https://manifest.googlevideo.com/ok_a.m3u8"
    assert src.original_url == "https://youtu.be/EvRTJbVcFQA"


def test_media_source_from_ytdlp_info_rejects_non_direct_protocol():
    with pytest.raises(RuntimeError, match="requires local download"):
        _media_source_from_ytdlp_info(
            {"url": "https://cdn.example/seg", "protocol": "http_dash_segments"},
            "https://example.com/watch",
        )


def test_bare_dev_video_capture_recognition_and_resolve():
    """Bare Linux V4L2 paths like `/dev/video0` must be recognized as capture sources, not missing files."""
    for valid in ("/dev/video0", "/dev/video12", " /dev/video2 ", "webcam", "v4l2:///dev/video0", "avfoundation://0", "dshow://video=Cam", "x11grab://:0.0"):
        assert is_capture(valid), f"expected capture: {valid!r}"

    for invalid in ("/dev/video", "/dev/video0.mp4", "/dev/video0/extra", "/tmp/dev/video0", "video0", "clip.mp4"):
        assert not is_capture(invalid), f"unexpected capture: {invalid!r}"

    assert expand_inputs(["/dev/video0"]) == ["/dev/video0"]

    src0 = resolve_source("/dev/video0")
    assert src0.is_capture is True
    assert src0.is_live is True
    assert src0.seekable is False
    assert src0.video_url == "/dev/video0"
    assert src0.input_args[:2] == ["-f", "v4l2"]
    assert src0.title == "live:/dev/video0"

    src2 = resolve_source("/dev/video2", title="Capture Card", fps_override=60.0)
    assert src2.is_capture is True
    assert src2.video_url == "/dev/video2"
    assert src2.input_args[:2] == ["-f", "v4l2"]
    assert src2.title == "Capture Card"
    assert src2.fps_override == 60.0


def test_ffmpeg_passthrough_args_version_matrix(monkeypatch):
    """FFmpeg >= 5.1 (incl. Arch FFmpeg n8.0+) uses `-fps_mode passthrough`; < 5.1 falls back to `-vsync 0`."""
    import subprocess
    from types import SimpleNamespace
    from aniterm import sources

    cases = [
        ("ffmpeg version n8.0.1 Copyright (c) 2000-2025 the FFmpeg developers\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version 8.0 Copyright (c) 2000-2025 the FFmpeg developers\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version 7.1.1-1ubuntu1 Copyright (c) 2000-2024\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version 5.1.6 Copyright (c) 2000-2024\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version N-118000-gdeadbeef Copyright (c) 2000-2025\n", ("-fps_mode", "passthrough")),
        ("ffmpeg version 5.0.3 Copyright (c) 2000-2023\n", ("-vsync", "0")),
        ("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021\n", ("-vsync", "0")),
    ]
    for banner, expected in cases:
        sources._ffmpeg_major_minor.cache_clear()
        monkeypatch.setattr(subprocess, "run", lambda *a, _b=banner, **kw: SimpleNamespace(stdout=_b, stderr="", returncode=0))
        assert sources.ffmpeg_passthrough_args() == expected, f"failed for {banner!r}"

    # Missing ffmpeg defaults safely to modern `-fps_mode passthrough`
    sources._ffmpeg_major_minor.cache_clear()
    def _raise_oserr(*a, **kw):
        raise FileNotFoundError("ffmpeg")
    monkeypatch.setattr(subprocess, "run", _raise_oserr)
    assert sources.ffmpeg_passthrough_args() == ("-fps_mode", "passthrough")
    sources._ffmpeg_major_minor.cache_clear()


def test_probe_media_info_uses_ffprobe44_compatible_flags(monkeypatch):
    """Ubuntu 22.04 / Debian 11 `ffprobe 4.4` fails on `stream_side_data=rotation`; use `-show_format -show_streams`."""
    import json
    import subprocess
    from types import SimpleNamespace
    from aniterm.subtitles import probe_media_info

    seen_cmds = []
    seen_kwargs = []
    payload = {
        "format": {"duration": "90.5"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "avg_frame_rate": "24000/1001",
                "width": 1080,
                "height": 1920,
                "sample_aspect_ratio": "1:1",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "tags": {"language": "jpn", "title": "Japanese"},
            },
        ],
    }

    def _fake_run(cmd, **kw):
        seen_cmds.append(list(cmd))
        seen_kwargs.append(dict(kw))
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    info = probe_media_info("clip.mp4")
    assert len(seen_cmds) == 1
    assert seen_kwargs[0].get("encoding") == "utf-8" and seen_kwargs[0].get("errors") == "replace"
    cmd = seen_cmds[0]
    assert "-show_format" in cmd and "-show_streams" in cmd and "-of" in cmd
    assert "-show_entries" not in cmd
    assert not any("stream_side_data" in tok for tok in cmd)
    assert info["duration"] == pytest.approx(90.5)
    assert info["width"] == 1920 and info["height"] == 1080
    assert len(info["audio_tracks"]) == 1 and info["audio_tracks"][0].language == "jpn"


def test_parse_cookies_from_browser_spec_profiles_keyrings_containers():
    """`--cookies-from-browser` supports `BROWSER[+KEYRING][:PROFILE][::CONTAINER]` in-process."""
    from aniterm.sources import _parse_cookies_from_browser_spec

    assert _parse_cookies_from_browser_spec("chrome") == ("chrome", None, None, None)
    assert _parse_cookies_from_browser_spec("chrome:Profile 1") == ("chrome", "Profile 1", None, None)
    assert _parse_cookies_from_browser_spec("firefox+gnomekeyring:default::Work") == (
        "firefox",
        "default",
        "GNOMEKEYRING",
        "Work",
    )
    assert _parse_cookies_from_browser_spec("firefox::Personal") == ("firefox", None, None, "Personal")
    assert _parse_cookies_from_browser_spec("Chrome:C:\\Users\\me\\Profile 1") == (
        "chrome",
        "C:\\Users\\me\\Profile 1",
        None,
        None,
    )
    assert _parse_cookies_from_browser_spec("chrom+bad") == ("chrom", None, "BAD", None)
    assert _parse_cookies_from_browser_spec("") is None


def test_setup_windows_msvc_adds_c11_atomics_flags(monkeypatch, tmp_path):
    """MSVC `cl.exe` sdist builds must pass `/std:c11` and `/experimental:c11atomics` for `<stdatomic.h>`."""
    import importlib.util
    import setuptools
    import shutil
    import subprocess
    from pathlib import Path

    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)
    setup_path = Path(__file__).resolve().parents[1] / "setup.py"
    spec = importlib.util.spec_from_file_location("_aniterm_setup_under_test", setup_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cmds = []
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, **kw: cmds.append(list(cmd)))
    monkeypatch.setattr(mod, "PKG", tmp_path)
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    # 1. Pure MSVC cl.exe (no clang-cl)
    monkeypatch.setattr(shutil, "which", lambda name: r"C:\MSVC\cl.exe" if name == "cl" else None)
    mod._build_native_windows()
    assert len(cmds) == 2
    assert "/std:c11" in cmds[0]
    assert "/std:c11" in cmds[1] and "/experimental:c11atomics" in cmds[1]
    assert "-Wno-unused-function" not in cmds[1]

    # 2. clang-cl preserves existing flags without MSVC-only /experimental:c11atomics
    cmds.clear()
    monkeypatch.setattr(shutil, "which", lambda name: r"C:\LLVM\clang-cl.exe" if name == "clang-cl" else None)
    mod._build_native_windows()
    assert len(cmds) == 2
    assert "-Wno-unused-function" in cmds[1]
    assert "/experimental:c11atomics" not in cmds[1]


