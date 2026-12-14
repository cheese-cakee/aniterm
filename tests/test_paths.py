"""Deterministic tests for cross-platform path normalization, input expansion, source resolution, and hub parsing."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from aniterm import sources
from aniterm.cli import _hub_parse_line
from aniterm.sources import expand_inputs, normalize_local_path, resolve_source


@pytest.fixture
def sim_wsl(monkeypatch):
    """Simulate a WSL2 Ubuntu Linux environment with `/mnt/<drive>` mounts and no subprocess calls."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sources, "_is_wsl", lambda env=None: True)
    monkeypatch.setattr(
        sources,
        "_wsl_drive_mount_root",
        lambda drv: f"/mnt/{drv.lower()}" if drv and len(drv) == 1 and drv.isalpha() else None,
    )
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    # Default _run_wslpath to None so tests never fork `/usr/bin/wslpath` accidentally.
    monkeypatch.setattr(sources, "_run_wslpath", lambda win_path: None)


# ---------------------------------------------------------------------------
# 1. normalize_local_path on simulated WSL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Quoted & unquoted Windows drive paths
        (
            r'"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"',
            "/mnt/c/Users/lenovo/Downloads/aniterm_teaser.mp4",
        ),
        (
            r"C:\Users\lenovo\Downloads\aniterm_teaser.mp4",
            "/mnt/c/Users/lenovo/Downloads/aniterm_teaser.mp4",
        ),
        (
            r"C:\Users\My Folder\ep 01.mp4",
            "/mnt/c/Users/My Folder/ep 01.mp4",
        ),
        (
            "C:/Users/lenovo/a.mp4",
            "/mnt/c/Users/lenovo/a.mp4",
        ),
        (
            "d:/Anime/Season 2/01.mkv",
            "/mnt/d/Anime/Season 2/01.mkv",
        ),
        # PowerShell call-operator drag-and-drop (single quotes with '' escape & double quotes)
        (
            "& 'C:\\Users\\O''Connor\\ep.mp4'",
            "/mnt/c/Users/O'Connor/ep.mp4",
        ),
        (
            '& "C:\\Users\\My Folder\\ep 01.mp4"',
            "/mnt/c/Users/My Folder/ep 01.mp4",
        ),
        # WSL UNC paths (both wsl.localhost and legacy wsl$, case-insensitive distro)
        (
            r"\\wsl.localhost\Ubuntu\home\u\v.mp4",
            "/home/u/v.mp4",
        ),
        (
            r"\\wsl$\Ubuntu\home\u\v.mp4",
            "/home/u/v.mp4",
        ),
        (
            r"\\wsl.localhost\ubuntu\home\u\My Vid.mp4",
            "/home/u/My Vid.mp4",
        ),
        # Win32 extended-length \\?\ and \\?\UNC\ prefixes
        (
            r"\\?\C:\Users\lenovo\v.mp4",
            "/mnt/c/Users/lenovo/v.mp4",
        ),
        (
            r"\\?\UNC\wsl.localhost\Ubuntu\home\u\v.mp4",
            "/home/u/v.mp4",
        ),
        # file: URIs (must preserve '+' and NOT use unquote_plus)
        (
            "file:///C:/Users/My%20Dir/a+b.mp4",
            "/mnt/c/Users/My Dir/a+b.mp4",
        ),
        (
            "file:///home/u/My%20Vid.mp4",
            "/home/u/My Vid.mp4",
        ),
        (
            "file://localhost/home/u/My%20Vid+1.mp4",
            "/home/u/My Vid+1.mp4",
        ),
        (
            "file://wsl.localhost/Ubuntu/home/u/My%20Vid.mp4",
            "/home/u/My Vid.mp4",
        ),
        # Bracketed paste escapes, BOM, bidi invisible marks, and CRLF
        (
            '\x1b[200~  \ufeff\u202a"C:\\Users\\lenovo\\Downloads\\aniterm_teaser.mp4"\u202c\r\n\x1b[201~',
            "/mnt/c/Users/lenovo/Downloads/aniterm_teaser.mp4",
        ),
        (
            "\x1b[200~\ufeff\u200e/home/u/clip.mp4\u200f\r\n\x1b[201~",
            "/home/u/clip.mp4",
        ),
    ],
)
def test_normalize_local_path_wsl_variants(sim_wsl, raw, expected):
    out = normalize_local_path(raw)
    assert out == expected
    # Strict idempotency on every variant.
    assert normalize_local_path(out) == out


@pytest.mark.parametrize(
    "smuggled",
    [
        "file:///home/u/..%2f..%2fetc/passwd",
        "file:///home/u/..%2F..%2Fetc/passwd",
        "file:///C:/Users/lenovo%5c..%5csecret.mp4",
        "file:///C:/Users/lenovo%5C..%5Csecret.mp4",
        "file:///home/u/vid%00.mp4",
    ],
)
def test_normalize_local_path_rejects_file_uri_separator_smuggling(sim_wsl, smuggled):
    out = normalize_local_path(smuggled)
    assert out == smuggled
    assert normalize_local_path(out) == out


@pytest.mark.parametrize(
    "untouched",
    [
        "https://youtube.com/watch?v=123",
        "http://example.com/stream.m3u8",
        "rtsp://1.2.3.4/live",
        "rtmp://1.2.3.4/app/stream",
        "/dev/video0",
        "-",
        "pipe:0",
        "webcam",
        "v4l2:///dev/video0",
        "Re:Zero.mp4",
    ],
)
def test_normalize_local_path_exclusions_untouched(sim_wsl, untouched):
    out = normalize_local_path(untouched)
    assert out == untouched
    assert normalize_local_path(out) == out


def test_normalize_local_path_idempotency_comprehensive(sim_wsl):
    samples = [
        "",
        None,
        "-",
        "pipe:0",
        "webcam",
        "Re:Zero.mp4",
        "https://youtube.com/watch?v=123",
        "rtsp://1.2.3.4/live",
        "/dev/video0",
        r'"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"',
        r"C:\Users\My Folder\ep 01.mp4",
        "C:/Users/lenovo/a.mp4",
        "& 'C:\\Users\\O''Connor\\ep.mp4'",
        r"\\wsl.localhost\Ubuntu\home\u\v.mp4",
        r"\\wsl$\Ubuntu\home\u\v.mp4",
        r"\\?\C:\Users\lenovo\v.mp4",
        "file:///C:/Users/My%20Dir/a+b.mp4",
        "file:///home/u/My%20Vid.mp4",
        "file:///home/u/..%2fetc/passwd",
        "\x1b[200~\ufeff\u202aC:\\Users\\a.mp4\r\n\x1b[201~",
        "/home/u/already/posix.mp4",
        "/tmp/trailing\\ ",
    ]
    for item in samples:
        once = normalize_local_path(item)
        twice = normalize_local_path(once)
        assert twice == once, f"not idempotent for {item!r}: once={once!r}, twice={twice!r}"


def test_normalize_local_path_preserves_existing_literal_file_and_edge_types(sim_wsl, tmp_path, monkeypatch):
    # Stage 3: existing literal local file (e.g. containing ':' or literal backslash) stays untouched.
    literal_colon = tmp_path / "Re:Zero.mp4"
    literal_colon.write_bytes(b"vid")
    monkeypatch.chdir(tmp_path)
    assert normalize_local_path("Re:Zero.mp4") == "Re:Zero.mp4"
    assert normalize_local_path(literal_colon) == str(literal_colon)
    assert normalize_local_path(str(literal_colon).encode("utf-8")) == str(literal_colon)

    # Leading ~ expands to home directory.
    assert normalize_local_path("~/videos/ep01.mp4") == os.path.expanduser("~/videos/ep01.mp4")

    # Different WSL distro delegates to _run_wslpath.
    seen = []
    monkeypatch.setattr(sources, "_run_wslpath", lambda p: (seen.append(p), "/mnt/wsl/Debian/home/u/v.mp4")[1])
    assert normalize_local_path(r"\\wsl.localhost\Debian\home\u\v.mp4") == "/mnt/wsl/Debian/home/u/v.mp4"
    assert seen == [r"\\wsl.localhost\Debian\home\u\v.mp4"]


def test_normalize_local_path_non_wsl_linux_does_not_rewrite_drive(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sources, "_is_wsl", lambda env=None: False)
    assert normalize_local_path(r"C:\Users\lenovo\v.mp4") == r"C:\Users\lenovo\v.mp4"
    assert normalize_local_path("file:///home/u/My%20Vid.mp4") == "/home/u/My Vid.mp4"


# ---------------------------------------------------------------------------
# 2. expand_inputs ([SubsPlease] brackets, .m3u with Windows paths) & resolve_source
# ---------------------------------------------------------------------------


def test_expand_inputs_brackets_and_m3u_windows_paths(monkeypatch, tmp_path):
    # Simulate WSL mount root pointing into tmp_path so Windows paths resolve to real files!
    drive_c = tmp_path / "mnt_c"
    videos_dir = drive_c / "Users" / "lenovo" / "Videos"
    videos_dir.mkdir(parents=True)

    ep1 = videos_dir / "[SubsPlease] Anime Title - 01 (1080p) [1A2B3C4D].mkv"
    ep2 = videos_dir / "[SubsPlease] Anime Title - 02 (1080p) [5E6F7A8B].mp4"
    ep10 = videos_dir / "[SubsPlease] Anime Title - 10 (1080p) [9C0D1E2F].mp4"
    for fp in (ep1, ep2, ep10):
        fp.write_bytes(b"fake-video")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sources, "_is_wsl", lambda env=None: True)
    monkeypatch.setattr(sources, "_wsl_drive_mount_root", lambda drv: str(drive_c) if drv.upper() == "C" else None)
    monkeypatch.setattr(sources, "_run_wslpath", lambda _p: None)

    # Direct file with [SubsPlease] brackets MUST NOT be mistaken for a glob pattern!
    win_ep1 = r'"C:\Users\lenovo\Videos\[SubsPlease] Anime Title - 01 (1080p) [1A2B3C4D].mkv"'
    assert expand_inputs([win_ep1]) == [str(ep1)]

    # Directory expansion via Windows path returns natural-sorted order (01, 02, 10).
    assert expand_inputs([r"C:\Users\lenovo\Videos"]) == [str(ep1), str(ep2), str(ep10)]

    # .m3u playlist containing BOM, comments, Windows absolute paths, relative paths, and URLs.
    rel_ep = tmp_path / "local_ep.mp4"
    rel_ep.write_bytes(b"fake-local")
    playlist = tmp_path / "anime.m3u"
    playlist.write_text(
        "\ufeff#EXTM3U\r\n"
        "#EXTINF:1440,Episode 1\r\n"
        r"C:\Users\lenovo\Videos\[SubsPlease] Anime Title - 01 (1080p) [1A2B3C4D].mkv" + "\r\n"
        r'"C:\Users\lenovo\Videos\[SubsPlease] Anime Title - 02 (1080p) [5E6F7A8B].mp4"' + "\r\n"
        "local_ep.mp4\r\n"
        "https://example.com/stream.m3u8\r\n",
        encoding="utf-8",
    )
    expanded = expand_inputs([str(playlist)])
    assert expanded == [
        str(ep1),
        str(ep2),
        str(rel_ep),
        "https://example.com/stream.m3u8",
    ]


def test_resolve_source_normalizes_spec_audio_and_sub_urls(monkeypatch, tmp_path):
    drive_c = tmp_path / "mnt_c"
    media = drive_c / "Users" / "My Folder"
    media.mkdir(parents=True)
    vid = media / "ep 01.mp4"
    aud = media / "ep 01.m4a"
    sub = media / "ep 01.ass"
    for fp in (vid, aud, sub):
        fp.write_bytes(b"data")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sources, "_is_wsl", lambda env=None: True)
    monkeypatch.setattr(sources, "_wsl_drive_mount_root", lambda drv: str(drive_c) if drv.upper() == "C" else None)
    monkeypatch.setattr(sources, "_run_wslpath", lambda _p: None)

    src = resolve_source(
        r'"C:\Users\My Folder\ep 01.mp4"',
        audio_url=r"C:\Users\My Folder\ep 01.m4a",
        sub_url="file:///C:/Users/My%20Folder/ep%2001.ass",
    )
    assert src.video_url == str(vid.resolve())
    assert src.audio_url == str(aud)
    assert src.sub_url == str(sub)
    assert src.seekable is True
    assert src.is_live is False

    # Stdin, capture, and direct URL exclusions still resolve cleanly.
    stdin_src = resolve_source("-")
    assert stdin_src.video_url == "pipe:0" and stdin_src.is_stdin is True

    cam_src = resolve_source("webcam")
    assert cam_src.is_capture is True and cam_src.is_live is True

    url_src = resolve_source("https://example.com/video.mp4")
    assert url_src.video_url == "https://example.com/video.mp4"

    with pytest.raises(FileNotFoundError):
        resolve_source(r"C:\Users\My Folder\missing.mp4")


# ---------------------------------------------------------------------------
# 3. _hub_parse_line contract (Windows, WSL, PowerShell, trailing \, POSIX \ )
# ---------------------------------------------------------------------------


def test_hub_parse_line_windows_quoted_and_unquoted(sim_wsl):
    # Quoted Windows path
    toks = _hub_parse_line(r'"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"')
    assert toks == [r"C:\Users\lenovo\Downloads\aniterm_teaser.mp4"]
    assert normalize_local_path(toks[0]) == "/mnt/c/Users/lenovo/Downloads/aniterm_teaser.mp4"

    # Quoted Windows path + trailing flag
    toks_flag = _hub_parse_line(r'"C:\Users\lenovo\Downloads\aniterm_teaser.mp4" --loop')
    assert toks_flag == [r"C:\Users\lenovo\Downloads\aniterm_teaser.mp4", "--loop"]
    assert normalize_local_path(toks_flag[0]) == "/mnt/c/Users/lenovo/Downloads/aniterm_teaser.mp4"

    # Unquoted Windows path containing spaces (and stopping before flags)
    toks_unquoted = _hub_parse_line(r"C:\My Folder\ep 01.mp4")
    assert toks_unquoted == [r"C:\My Folder\ep 01.mp4"]
    assert normalize_local_path(toks_unquoted[0]) == "/mnt/c/My Folder/ep 01.mp4"

    toks_unquoted_flag = _hub_parse_line(r"C:\My Folder\ep 01.mp4 --no-audio")
    assert toks_unquoted_flag == [r"C:\My Folder\ep 01.mp4", "--no-audio"]
    assert normalize_local_path(toks_unquoted_flag[0]) == "/mnt/c/My Folder/ep 01.mp4"


def test_hub_parse_line_trailing_backslash_before_quote(sim_wsl):
    # Windows quoted directory ending with backslash must NOT escape the closing quote!
    toks = _hub_parse_line(r'"C:\Downloads\" --loop')
    assert toks == ["C:\\Downloads\\", "--loop"]
    assert normalize_local_path(toks[0]).rstrip("/") == "/mnt/c/Downloads"
    assert toks[1] == "--loop"


def test_hub_parse_line_powershell_and_wsl_unc(sim_wsl):
    # PowerShell `& 'C:\Users\O''Connor\ep.mp4'`
    toks_ps = _hub_parse_line("& 'C:\\Users\\O''Connor\\ep.mp4'")
    assert toks_ps == ["C:\\Users\\O'Connor\\ep.mp4"]
    assert normalize_local_path(toks_ps[0]) == "/mnt/c/Users/O'Connor/ep.mp4"

    # WSL UNC path `\\wsl.localhost\Ubuntu\...`
    toks_unc = _hub_parse_line(r"\\wsl.localhost\Ubuntu\home\u\v.mp4")
    assert toks_unc == [r"\\wsl.localhost\Ubuntu\home\u\v.mp4"]
    assert normalize_local_path(toks_unc[0]) == "/home/u/v.mp4"

    toks_unc_quoted = _hub_parse_line(r'"\\wsl.localhost\Ubuntu\home\u\My Vid.mp4" --no-audio')
    assert toks_unc_quoted == [r"\\wsl.localhost\Ubuntu\home\u\My Vid.mp4", "--no-audio"]
    assert normalize_local_path(toks_unc_quoted[0]) == "/home/u/My Vid.mp4"

    # Bracketed paste + BOM + CRLF around Windows path
    toks_bp = _hub_parse_line('\x1b[200~\ufeff"C:\\Users\\lenovo\\v.mp4"\r\n\x1b[201~')
    assert toks_bp == [r"C:\Users\lenovo\v.mp4"]
    assert normalize_local_path(toks_bp[0]) == "/mnt/c/Users/lenovo/v.mp4"


def test_hub_parse_line_posix_drag_and_drop_and_prefix_strip(sim_wsl):
    # POSIX escaped-space drag-and-drop (macOS / Linux terminals)
    assert _hub_parse_line(r"/home/u/My\ Folder/ep\ 01.mp4") == ["/home/u/My Folder/ep 01.mp4"]
    assert _hub_parse_line(r"/home/u/My\ Folder/ep\ 01.mp4 --loop") == [
        "/home/u/My Folder/ep 01.mp4",
        "--loop",
    ]

    # Leading `aniterm` token stripped; empty input returns [].
    assert _hub_parse_line("aniterm doctor --json") == ["doctor", "--json"]
    assert _hub_parse_line("   ") == []


# ---------------------------------------------------------------------------
# 4. Downstream path edge cases (make_renderer, .m3u relative \, weights.cache_dir)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_spec", "expected_norm"),
    [
        (r'"C:\Users\lenovo\net.pt"', "/mnt/c/Users/lenovo/net.pt"),
        (r"'C:\Users\lenovo\net.pt'", "/mnt/c/Users/lenovo/net.pt"),
        ("& 'C:\\Users\\lenovo\\net.pt'", "/mnt/c/Users/lenovo/net.pt"),
        ("C:\\Users\\lenovo\\net.pt ", "/mnt/c/Users/lenovo/net.pt"),
        (r'"C:\Users\lenovo\weights.PTH"', "/mnt/c/Users/lenovo/weights.PTH"),
        (Path("/tmp/model.pt"), "/tmp/model.pt"),
    ],
)
def test_make_renderer_normalizes_pt_spec_before_dispatch(sim_wsl, monkeypatch, raw_spec, expected_norm):
    from aniterm import play

    torch_calls = []

    def fake_torch(net_path, **kwargs):
        torch_calls.append((net_path, kwargs))
        return ("torch", net_path)

    monkeypatch.setattr(play, "_make_torch_renderer", fake_torch)
    res = play.make_renderer(raw_spec, lam=0.25)
    assert res == ("torch", expected_norm)
    assert len(torch_calls) == 1
    assert torch_calls[0][0] == expected_norm
    assert torch_calls[0][1]["lam"] == 0.25


@pytest.mark.parametrize(
    ("raw_spec", "expected_norm"),
    [
        ("v3.2", "v3.2"),
        ("vq1024", "vq1024"),
        ("v3.2-lite", "v3.2-lite"),
        (r'"C:\Users\lenovo\net.safetensors"', "/mnt/c/Users/lenovo/net.safetensors"),
    ],
)
def test_make_renderer_presets_and_safetensors_route_to_native(sim_wsl, monkeypatch, raw_spec, expected_norm):
    from aniterm import infer, play

    assert normalize_local_path(raw_spec) == expected_norm

    native_calls = []

    class FakeNativeRenderer:
        def __init__(self, spec, *, glyph_tier="auto", lam=0.0, keep_bias=0.0, offline=False):
            native_calls.append((spec, glyph_tier, lam, keep_bias, offline))
            self.spec = spec

    monkeypatch.setattr(infer, "NativeRenderer", FakeNativeRenderer)
    monkeypatch.setattr(
        play,
        "_make_torch_renderer",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not invoke torch renderer")),
    )

    r = play.make_renderer(raw_spec, offline=True)
    assert isinstance(r, FakeNativeRenderer)
    assert r.spec == expected_norm
    assert native_calls == [(expected_norm, "auto", 0.0, 0.0, True)]


def test_expand_inputs_m3u_relative_windows_backslashes_on_wsl(sim_wsl, tmp_path):
    ova_dir = tmp_path / "OVA"
    ova_dir.mkdir()
    ova_ep = ova_dir / "01.mkv"
    ova_ep.write_bytes(b"ova")

    pl_dir = tmp_path / "playlists"
    s1_dir = pl_dir / "Season 1"
    s1_dir.mkdir(parents=True)
    s1_ep = s1_dir / "ep01.mp4"
    s1_ep.write_bytes(b"ep01")

    # Literal POSIX filename containing a backslash must be preserved when it exists.
    literal_bs = pl_dir / r"literal\file.mp4"
    literal_bs.write_bytes(b"literal")

    playlist = pl_dir / "show.m3u8"
    playlist.write_text(
        "#EXTM3U\r\n"
        r"Season 1\ep01.mp4" + "\r\n"
        r"..\OVA\01.mkv" + "\r\n"
        r"literal\file.mp4" + "\r\n"
        r"missing\ep99.mp4" + "\r\n",
        encoding="utf-8",
    )

    expanded = expand_inputs([str(playlist)])
    assert expanded[0] == str(s1_ep)
    assert Path(expanded[1]).resolve() == ova_ep.resolve()
    assert Path(expanded[1]).exists()
    assert expanded[2] == str(literal_bs)
    assert expanded[3] == str(pl_dir / r"missing\ep99.mp4")


def test_expand_inputs_m3u_relative_backslashes_untouched_on_non_wsl_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sources, "_is_wsl", lambda env=None: False)

    s1_dir = tmp_path / "Season 1"
    s1_dir.mkdir()
    (s1_dir / "ep01.mp4").write_bytes(b"ep01")

    playlist = tmp_path / "show.m3u"
    playlist.write_text(r"Season 1\ep01.mp4" + "\n", encoding="utf-8")

    assert expand_inputs([str(playlist)]) == [str(tmp_path / r"Season 1\ep01.mp4")]


def test_weights_cache_dir_normalizes_windows_paths(sim_wsl, monkeypatch):
    from aniterm import weights

    monkeypatch.delenv("ANITERM_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    # Explicit override normalization
    assert weights.cache_dir(r'"C:\Users\lenovo\aniterm_cache"') == Path("/mnt/c/Users/lenovo/aniterm_cache")
    assert weights.cache_dir("& 'C:\\Users\\O''Connor\\cache'") == Path("/mnt/c/Users/O'Connor/cache")
    assert weights.cache_dir("file:///C:/Users/lenovo/cache%20dir") == Path("/mnt/c/Users/lenovo/cache dir")

    # ANITERM_CACHE_DIR env var normalization
    monkeypatch.setenv("ANITERM_CACHE_DIR", r"C:\Users\lenovo\env_cache")
    assert weights.cache_dir() == Path("/mnt/c/Users/lenovo/env_cache")

    monkeypatch.setenv("ANITERM_CACHE_DIR", r'"D:\Cache\aniterm"')
    assert weights.cache_dir() == Path("/mnt/d/Cache/aniterm")

    # Explicit override wins over ANITERM_CACHE_DIR
    assert weights.cache_dir(r"C:\Override\dir") == Path("/mnt/c/Override/dir")

    # Empty ANITERM_CACHE_DIR falls back cleanly to XDG_CACHE_HOME / ~/.cache/aniterm
    monkeypatch.setenv("ANITERM_CACHE_DIR", "")
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg_test")
    assert weights.cache_dir() == Path("/tmp/xdg_test/aniterm")
