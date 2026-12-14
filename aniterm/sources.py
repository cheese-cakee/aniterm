"""Media source resolution: local files, directories, playlists, HTTP/HLS, stdin, webcams, yt-dlp cache & ani-cli.

Follows the neutral player firewall (mpv / Mihon pattern): zero bundled site scrapers or piracy domains.
External tools (`yt-dlp`, `ani-cli`) compose cleanly via CLI delegation or the `aniterm-mpv` drop-in alias.
"""

from dataclasses import dataclass, field
import glob
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".mts", ".m2ts", ".flv", ".ogv", ".mpg", ".mpeg", ".wmv",
}
DIRECT_MEDIA_EXTS = VIDEO_EXTENSIONS | {".m3u8", ".mpd"}
PLAYLIST_EXTENSIONS = {".m3u", ".m3u8"}
URL_SCHEMES = ("http://", "https://", "rtmp://", "rtmps://", "rtsp://", "rtp://", "udp://", "file://")
CAPTURE_SCHEMES = ("v4l2://", "avfoundation://", "dshow://", "x11grab://")

MEDIA_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB LRU media cache for yt-dlp downloads


@dataclass
class MediaSource:
    """Normalized media target consumed by aniterm's probe / decoder / audio / subtitle pipeline."""

    video_url: str
    title: str = ""
    audio_url: str | None = None
    sub_url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    seekable: bool = True
    is_live: bool = False
    is_stdin: bool = False
    is_capture: bool = False
    input_args: list[str] = field(default_factory=list)
    fps_override: float | None = None
    aspect_override: float | None = None


def _natural_key(s):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(s))]


def is_url(spec):
    low = str(spec).strip().lower()
    return low.startswith(URL_SCHEMES)


def is_capture(spec):
    low = str(spec).strip().lower()
    return low == "webcam" or low.startswith(CAPTURE_SCHEMES)


def is_direct_media_url(url):
    """Heuristic: URL ends in a known media/HLS extension (excluding webpage URLs like youtube.com)."""
    clean = str(url).split("?", 1)[0].split("#", 1)[0].lower()
    if clean.startswith(("rtmp://", "rtmps://", "rtsp://", "rtp://", "udp://")):
        return True
    return any(clean.endswith(ext) for ext in DIRECT_MEDIA_EXTS)


def ffmpeg_input_spec(path_or_url):
    """Return an ffmpeg-safe input string (`file:` prefix for local files with `:` or leading `-`)."""
    s = str(path_or_url)
    if s in ("-", "pipe:0") or "://" in s or s.startswith("file:"):
        return s
    return f"file:{s}"


def build_ffmpeg_header_args(headers, is_network=False, url=None):
    """Build safe ffmpeg/ffprobe input flags for HTTP headers & reconnect resilience (HTTP/HTTPS only)."""
    args = []
    use_http_reconnect = is_network
    if url is not None:
        low = str(url).strip().lower()
        use_http_reconnect = low.startswith(("http://", "https://"))
    if use_http_reconnect:
        args += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5", "-rw_timeout", "15000000"]
    if headers and (url is None or use_http_reconnect):
        lines = []
        for k, v in headers.items():
            k_clean = str(k).replace("\r", "").replace("\n", "").strip()
            v_clean = str(v).replace("\r", "").replace("\n", "").strip()
            if k_clean:
                lines.append(f"{k_clean}: {v_clean}\r\n")
        if lines:
            args += ["-headers", "".join(lines)]
    return args


def parse_header_list(header_specs, referrer=None, user_agent=None):
    """Merge repeatable `Key: Value` strings + referrer/user-agent into a clean header dict.

    Preserves commas inside header values (e.g. `User-Agent: ... (KHTML, like Gecko)` or `Accept`).
    """
    headers = {}
    for raw in header_specs or ():
        item = str(raw).strip()
        if ":" in item:
            k, _, v = item.partition(":")
            k, v = k.strip(), v.strip()
            if k:
                headers[k] = v
    if referrer:
        headers.setdefault("Referer", str(referrer).strip())
    if user_agent:
        headers.setdefault("User-Agent", str(user_agent).strip())
    return headers


def media_cache_dir(cache_root=None):
    from aniterm.weights import cache_dir

    d = cache_dir(cache_root) / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def prune_media_cache(cache_root=None, max_bytes=MEDIA_CACHE_MAX_BYTES, exclude=None):
    """Evict oldest cached yt-dlp files whenever total size exceeds `max_bytes` (never deleting `exclude`)."""
    d = media_cache_dir(cache_root)
    keep_resolved = Path(exclude).resolve() if exclude is not None else None
    entries = []
    for p in d.iterdir():
        if p.name.startswith(".") or p.suffix == ".meta":
            continue
        try:
            st = p.stat()
            if p.is_file():
                entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0])
    total = sum(sz for _, sz, _ in entries)
    for _, sz, p in entries:
        if total <= max_bytes:
            break
        if keep_resolved is not None and p.resolve() == keep_resolved:
            continue
        p.unlink(missing_ok=True)
        p.with_suffix(".meta").unlink(missing_ok=True)
        total -= sz


def _find_ytdlp_cmd():
    """Locate yt-dlp: prefer fresh bundled venv module first, then system PATH, then uvx."""
    import importlib.util

    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    ytdlp = shutil.which("yt-dlp")
    if ytdlp:
        return [ytdlp]
    uvx = shutil.which("uvx")
    if uvx:
        return [uvx, "yt-dlp"]
    return None


def _resolve_ytdlp_live(url, *, max_height=1080, cookies_from_browser=None, headers=None, quiet=False):
    """Resolve a live webpage URL (YouTube Live / Twitch) to a direct stream URL via `yt-dlp -g`."""
    ytdlp_cmd = _find_ytdlp_cmd()
    if not ytdlp_cmd:
        raise RuntimeError(
            "Live URL playback requires `yt-dlp`.\n"
            "  Install with: pip install yt-dlp   (or: uv tool install yt-dlp)"
        )
    if not quiet:
        print(f"[aniterm] resolving <= {int(max_height)}p live stream via yt-dlp ...", file=sys.stderr)
    mh = int(max_height)
    fmt = f"b[height<={mh}][width>=height]/b[width<={mh}][height>width]/b[height<={mh}]/b"
    cmd = [*ytdlp_cmd, "--no-playlist", "--no-warnings", "-f", fmt, "--print", "title", "--get-url"]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", str(cookies_from_browser)]
    for k, v in (headers or {}).items():
        k_c = str(k).replace("\r", "").replace("\n", "").strip()
        v_c = str(v).replace("\r", "").replace("\n", "").strip()
        if k_c:
            cmd += ["--add-header", f"{k_c}: {v_c}"]
    cmd.append(str(url))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"yt-dlp live resolve failed for {url}: {err[:400]}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"yt-dlp returned no live stream URL for {url}")
    stream_url = lines[-1]
    title = lines[0] if len(lines) >= 2 and not is_url(lines[0]) else ""
    hdrs = dict(headers or {})
    return MediaSource(
        video_url=stream_url,
        title=title or "live",
        headers=hdrs,
        seekable=False,
        is_live=True,
        input_args=build_ffmpeg_header_args(hdrs, is_network=True, url=stream_url),
    )


def _resolve_ytdlp_cached(
    url,
    *,
    max_height=1080,
    cookies_from_browser=None,
    headers=None,
    cache_root=None,
    quiet=False,
):
    """Download a non-live web video URL via `yt-dlp` into an isolated temp dir, then atomically publish to LRU cache.

    Returns a MediaSource pointing at the cached local `.mkv`/`.mp4` file (zero pipe desync, zero partial-cache poisoning).
    """
    ytdlp_cmd = _find_ytdlp_cmd()
    if not ytdlp_cmd:
        raise RuntimeError(
            "URL playback requires `yt-dlp`.\n"
            "  Install with: pip install yt-dlp   (or: uv tool install yt-dlp)"
        )

    cdir = media_cache_dir(cache_root)
    key = hashlib.sha256(f"{url}|h={int(max_height)}".encode("utf-8")).hexdigest()[:16]
    meta_path = cdir / f"{key}.meta"
    # Reuse cached file immediately if already downloaded
    for existing in cdir.glob(f"{key}.*"):
        if (
            existing.is_file()
            and existing.stat().st_size > 0
            and not existing.name.endswith((".part", ".ytdl", ".meta"))
            and ".f" not in existing.stem[len(key):]
        ):
            try:
                os.utime(existing, None)
            except OSError:
                pass
            saved_title = ""
            if meta_path.is_file():
                try:
                    saved_title = meta_path.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    pass
            return MediaSource(video_url=str(existing), title=saved_title or existing.stem, seekable=True, is_live=False)

    js_rt = shutil.which("deno") or shutil.which("node") or shutil.which("bun")
    if not quiet:
        note = "" if js_rt else " (tip: install deno/node if YouTube rejects formats)"
        print(f"[aniterm] fetching <= {int(max_height)}p media via yt-dlp{note} ...", file=sys.stderr)

    mh = int(max_height)
    fmt = (
        f"bv*[height<={mh}][width>=height]+ba/"
        f"bv*[width<={mh}][height>width]+ba/"
        f"bv*[height<={mh}]+ba/b[height<={mh}]/b"
    )
    with tempfile.TemporaryDirectory(dir=cdir, prefix=".dl-") as tmpdir:
        tmp_root = Path(tmpdir)
        out_tpl = str(tmp_root / f"{key}.%(ext)s")
        cmd = [
            *ytdlp_cmd,
            "--no-playlist",
            "--no-warnings",
            "-f", fmt,
            "--merge-output-format", "mkv",
            "-o", out_tpl,
            "--print", "after_move:filepath",
            "--print", "title",
        ]
        if cookies_from_browser:
            cmd += ["--cookies-from-browser", str(cookies_from_browser)]
        for k, v in (headers or {}).items():
            k_c = str(k).replace("\r", "").replace("\n", "").strip()
            v_c = str(v).replace("\r", "").replace("\n", "").strip()
            if k_c:
                cmd += ["--add-header", f"{k_c}: {v_c}"]
        cmd.append(str(url))

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            hint = ""
            if "403" in err or "Sign in" in err or "bot" in err.lower():
                hint = "\n  Try passing: --cookies-from-browser chrome   (or firefox/edge)"
            elif not js_rt:
                hint = "\n  YouTube requires a JS runtime in 2026: install deno (https://deno.land) or Node 20+"
            raise RuntimeError(f"yt-dlp failed for {url}: {err[:400]}{hint}")

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        title = lines[0] if len(lines) >= 2 else ""
        dl_path = Path(lines[-1]) if lines else None
        if dl_path is None or not dl_path.is_file():
            matches = [
                p for p in tmp_root.glob(f"{key}.*")
                if p.is_file() and not p.name.endswith((".part", ".ytdl", ".meta"))
            ]
            if not matches:
                raise RuntimeError(f"yt-dlp completed but no output file was found in {tmp_root}")
            dl_path = matches[0]

        dest_path = cdir / f"{key}{dl_path.suffix or '.mkv'}"
        os.replace(dl_path, dest_path)
        if title:
            tmp_meta = tmp_root / f"{key}.meta"
            try:
                tmp_meta.write_text(title, encoding="utf-8")
                os.replace(tmp_meta, meta_path)
            except OSError:
                pass

    prune_media_cache(cache_root=cache_root, exclude=dest_path)
    return MediaSource(
        video_url=str(dest_path.resolve()),
        title=title or dest_path.stem,
        seekable=True,
        is_live=False,
    )


def _capture_source(spec, fps_override=None):
    low = str(spec).strip().lower()
    if low == "webcam":
        if sys.platform == "darwin":
            fmt, inp = "avfoundation", "0"
        elif sys.platform == "win32":
            fmt, inp = "dshow", "video=Integrated Camera"
        else:
            fmt, inp = "v4l2", "/dev/video0"
    else:
        fmt, _, inp = str(spec).partition("://")
    in_args = ["-f", fmt, "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32768", "-analyzeduration", "250000"]
    return MediaSource(
        video_url=inp,
        title=f"live:{spec}",
        seekable=False,
        is_live=True,
        is_capture=True,
        input_args=in_args,
        fps_override=fps_override or 30.0,
        aspect_override=16.0 / 9.0,
    )


def expand_inputs(raw_specs):
    """Expand files, directories, globs, and local `.m3u` playlists into an ordered list of input strings."""
    items = []
    for raw in raw_specs:
        s = str(raw).strip()
        if not s:
            continue
        if s in ("-", "pipe:0") or is_url(s) or is_capture(s):
            items.append(s)
            continue
        p = Path(s).expanduser()
        if p.is_dir():
            found = [
                str(child)
                for child in sorted(p.iterdir(), key=_natural_key)
                if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
            ]
            if not found:
                raise FileNotFoundError(f"No video files found in directory: {s}")
            items.extend(found)
        elif p.is_file() and p.suffix.lower() in PLAYLIST_EXTENSIONS:
            base = p.parent
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if is_url(line):
                    items.append(line)
                else:
                    lp = Path(line).expanduser()
                    cand = lp if lp.is_absolute() else (base / lp)
                    items.append(str(cand))
        elif p.is_file():
            items.append(str(p))
        elif any(ch in s for ch in "*?["):
            matched = sorted(glob.glob(os.path.expanduser(s)), key=_natural_key)
            if not matched:
                raise FileNotFoundError(f"No files matched pattern: {s}")
            items.extend(matched)
        else:
            items.append(s)
    return items


def resolve_source(
    spec,
    *,
    headers=None,
    title=None,
    audio_url=None,
    sub_url=None,
    direct=False,
    live=False,
    max_height=1080,
    cookies_from_browser=None,
    fps_override=None,
    aspect_override=None,
    cache_root=None,
    quiet=False,
):
    """Resolve one input spec (file, URL, stdin `-`, webcam) into a normalized MediaSource."""
    s = str(spec).strip()
    hdrs = dict(headers or {})

    if s in ("-", "pipe:0"):
        return MediaSource(
            video_url="pipe:0",
            title=title or "stdin",
            audio_url=audio_url,
            sub_url=sub_url,
            headers=hdrs,
            seekable=False,
            is_live=bool(live),
            is_stdin=True,
            fps_override=fps_override or 24.0,
            aspect_override=aspect_override or (16.0 / 9.0),
        )

    if is_capture(s):
        src = _capture_source(s, fps_override=fps_override)
        if title:
            src.title = title
        return src

    if is_url(s):
        if direct or is_direct_media_url(s):
            return MediaSource(
                video_url=s,
                title=title or Path(s.split("?", 1)[0]).name or "stream",
                audio_url=audio_url,
                sub_url=sub_url,
                headers=hdrs,
                seekable=not live,
                is_live=bool(live),
                input_args=build_ffmpeg_header_args(hdrs, is_network=True, url=s),
                fps_override=fps_override,
                aspect_override=aspect_override,
            )
        if live:
            src = _resolve_ytdlp_live(
                s,
                max_height=max_height,
                cookies_from_browser=cookies_from_browser,
                headers=hdrs,
                quiet=quiet,
            )
        else:
            src = _resolve_ytdlp_cached(
                s,
                max_height=max_height,
                cookies_from_browser=cookies_from_browser,
                headers=hdrs,
                cache_root=cache_root,
                quiet=quiet,
            )
        if title:
            src.title = title
        if audio_url:
            src.audio_url = audio_url
        if sub_url:
            src.sub_url = sub_url
        return src

    p = Path(s).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {s}")
    return MediaSource(
        video_url=str(p.resolve()),
        title=title or p.stem,
        audio_url=audio_url,
        sub_url=sub_url,
        headers=hdrs,
        seekable=not live,
        is_live=bool(live),
        fps_override=fps_override,
        aspect_override=aspect_override,
    )


def translate_mpv_args(argv):
    """Translate `ani-cli` / `mpv`-style argv into native `aniterm play` argv.

    Handles `--referrer`, `--http-header-fields`, `--force-media-title`, `--sub-file`, `--audio-file`,
    `--start`, and safely ignores unknown mpv flags (like `--demuxer-lavf-format=hls`, `--no-terminal`, etc.).
    """
    out = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            out.extend(argv[i + 1 :])
            break
        if tok in ("-h", "--help", "-V", "--version"):
            out.append(tok)
            i += 1
            continue
        if tok.startswith("--referrer="):
            out += ["--referrer", tok.split("=", 1)[1]]
        elif tok == "--referrer" and i + 1 < n:
            out += ["--referrer", argv[i + 1]]
            i += 1
        elif tok.startswith("--http-header-fields="):
            out += ["--header", tok.split("=", 1)[1]]
        elif tok == "--http-header-fields" and i + 1 < n:
            out += ["--header", argv[i + 1]]
            i += 1
        elif tok.startswith("--user-agent="):
            out += ["--user-agent", tok.split("=", 1)[1]]
        elif tok == "--user-agent" and i + 1 < n:
            out += ["--user-agent", argv[i + 1]]
            i += 1
        elif tok.startswith("--force-media-title="):
            out += ["--title", tok.split("=", 1)[1]]
        elif tok == "--force-media-title" and i + 1 < n:
            out += ["--title", argv[i + 1]]
            i += 1
        elif tok.startswith("--sub-file="):
            out += ["--sub-file", tok.split("=", 1)[1]]
        elif tok == "--sub-file" and i + 1 < n:
            out += ["--sub-file", argv[i + 1]]
            i += 1
        elif tok.startswith("--audio-file="):
            out += ["--audio-file", tok.split("=", 1)[1]]
        elif tok == "--audio-file" and i + 1 < n:
            out += ["--audio-file", argv[i + 1]]
            i += 1
        elif tok.startswith("--start="):
            val = tok.split("=", 1)[1].lstrip("+")
            if val.replace(".", "", 1).isdigit():
                out += ["--start", val]
        elif tok == "--start" and i + 1 < n:
            val = argv[i + 1].lstrip("+")
            if val.replace(".", "", 1).isdigit():
                out += ["--start", val]
            i += 1
        elif tok.startswith("-"):
            # Safely drop unknown mpv flags (e.g. --demuxer-lavf-format=hls, --msg-level=..., --vo=...)
            if "=" not in tok and tok in ("--demuxer-lavf-format", "--msg-level", "--title", "--vo", "--ao") and i + 1 < n:
                i += 1
        else:
            out.append(tok)
        i += 1
    return out
