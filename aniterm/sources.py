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
from urllib.parse import unquote, urlparse

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".mts", ".m2ts", ".flv", ".ogv", ".mpg", ".mpeg", ".wmv",
}
DIRECT_MEDIA_EXTS = VIDEO_EXTENSIONS | {".m3u8", ".mpd"}
PLAYLIST_EXTENSIONS = {".m3u", ".m3u8"}
URL_SCHEMES = ("http://", "https://", "rtmp://", "rtmps://", "rtsp://", "rtp://", "udp://")
CAPTURE_SCHEMES = ("v4l2://", "avfoundation://", "dshow://", "x11grab://")

MEDIA_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB LRU media cache for yt-dlp downloads

_INVISIBLE_MARKS_RE = re.compile(r"[\ufeff\u202a\u202b\u202c\u200e\u200f]")
_NET_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:")
_POWERSHELL_CALL_RE = re.compile(r"^&[ \t]+('.*'|\".*\")$")
_FILE_URI_WIN_DRIVE_RE = re.compile(r"^/([A-Za-z]:[/\\])")
_WSL_UNC_RE = re.compile(r"^(?:\\\\|//|\\)(?:wsl\.localhost|wsl\$)[\\/]([^\\/]+)(?:[\\/](.*))?$", re.IGNORECASE)
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_SMB_UNC_RE = re.compile(r'^\\\\[^\\/?*<>|"]+\\[^\\/?*<>|"]+')
_MSYS_DRIVE_RE = re.compile(r"^/([A-Za-z])/(.*)$")
_PROC_MOUNT_OCTAL_RE = re.compile(r"\\([0-7]{3})")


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


def _is_wsl(env=None) -> bool:
    """Return True when running inside WSL (WSL1 or WSL2) on Linux."""
    if sys.platform != "linux":
        return False
    e = os.environ if env is None else env
    if e.get("WSL_DISTRO_NAME") or e.get("WSL_INTEROP"):
        return True
    for proc_path in ("/proc/sys/kernel/osrelease", "/proc/version"):
        try:
            with open(proc_path, "r", encoding="utf-8", errors="ignore") as f:
                if "microsoft" in f.read().lower():
                    return True
        except OSError:
            pass
    return False


def _unescape_proc_mount(field: str) -> str:
    return _PROC_MOUNT_OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), field)


def _wsl_drive_mount_root(drive_letter: str) -> str | None:
    """Resolve a Windows drive letter (e.g. 'C') to its WSL mountpoint without forking."""
    if not drive_letter or len(drive_letter) != 1 or not drive_letter.isascii() or not drive_letter.isalpha():
        return None
    drv_up = drive_letter.upper()
    drv_lo = drive_letter.lower()
    drive_targets = (f"{drv_up}:", f"{drv_up}:\\")
    path_targets = (f"path={drv_up}:", f"path={drv_up}:\\")

    # 1) Parse /proc/mounts for drvfs / 9p drvfs mounts matching {DRIVE}:\ or path={DRIVE}:\
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 4:
                    continue
                fstype = parts[2].lower()
                opts_raw = _unescape_proc_mount(parts[3])
                if fstype != "drvfs" and not (fstype == "9p" and "drvfs" in opts_raw.lower()):
                    continue
                src_up = _unescape_proc_mount(parts[0]).upper()
                matched = src_up in drive_targets
                if not matched:
                    for tok in re.split(r"[,;]", opts_raw):
                        if tok.strip().upper() in (t.upper() for t in path_targets):
                            matched = True
                            break
                if matched:
                    return _unescape_proc_mount(parts[1])
    except OSError:
        pass

    # 2) Fallback: parse /etc/wsl.conf [automount] root (default /mnt/) and verify dir exists
    root = "/mnt/"
    try:
        in_automount = False
        with open("/etc/wsl.conf", "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith(("#", ";")):
                    continue
                if line.startswith("[") and "]" in line:
                    in_automount = line[1 : line.index("]")].strip().lower() == "automount"
                    continue
                if in_automount and "=" in line:
                    k, _, v = line.partition("=")
                    if k.strip().lower() == "root":
                        val = v.split("#", 1)[0].split(";", 1)[0].strip().strip("\"'")
                        if val:
                            root = val
    except OSError:
        pass

    cand = os.path.join(root, drv_lo)
    if os.path.isdir(cand):
        return cand
    return None


def _run_wslpath(win_path: str) -> str | None:
    """Invoke `/usr/bin/wslpath -u -- <win_path>` with a 2s timeout, rejecting failures/empty/'.'."""
    try:
        proc = subprocess.run(
            ["/usr/bin/wslpath", "-u", "--", win_path],
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.rstrip("\r\n")
    if not out or out == ".":
        return None
    return out


def _strip_edge_whitespace(s: str) -> str:
    """Strip leading/trailing whitespace while preserving a POSIX trailing escaped space (`\\ `)."""
    s = s.lstrip()
    if not s:
        return ""
    if sys.platform == "win32" or _WIN_DRIVE_RE.match(s) or s.startswith("\\\\"):
        return s.rstrip()
    end = len(s)
    while end > 0 and s[end - 1].isspace():
        if s[end - 1] == " ":
            bs = 0
            idx = end - 2
            while idx >= 0 and s[idx] == "\\":
                bs += 1
                idx -= 1
            if bs % 2 == 1:
                break
        end -= 1
    return s[:end]


def _is_early_bypass(s: str) -> bool:
    if not s or s in ("-", "pipe:0") or s.startswith("pipe:") or "\x00" in s or "\n" in s:
        return True
    if is_capture(s):
        return True
    if _NET_SCHEME_RE.match(s) and not s.lower().startswith("file:"):
        return True
    return False


def normalize_local_path(raw) -> str:
    """Normalize drag-and-drop / pasted local paths across Windows, macOS, Linux, and WSL2.

    Strictly idempotent, zero heavy imports, and preserves URLs, capture specs, pipes,
    and existing literal POSIX filenames unchanged.
    """
    if raw is None:
        return ""
    if isinstance(raw, os.PathLike):
        raw = os.fspath(raw)
    if isinstance(raw, bytes):
        s = os.fsdecode(raw)
    else:
        s = str(raw)
    if not s:
        return ""

    # Stage 0: strip leaked bracketed-paste escapes, BOM/invisible bidi marks, CR, and edge whitespace
    s = s.replace("\x1b[200~", "").replace("\x1b[201~", "")
    s = _INVISIBLE_MARKS_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "")
    s = _strip_edge_whitespace(s)

    # Early bypass: empty, stdin/pipe, NUL/newline, capture devices, or non-file network URLs
    if _is_early_bypass(s):
        return s

    # Stage 1: PowerShell `& '...'` / `& "..."` prefix, matching outer quotes, and Win32 \\?\ prefixes
    m_ps = _POWERSHELL_CALL_RE.match(s)
    if m_ps:
        s = m_ps.group(1)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        s = s[1:-1].replace("''", "'")
    elif len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    if _is_early_bypass(s):
        return s
    if s.startswith("\\\\?\\"):
        rest_ext = s[4:]
        if rest_ext[:4].upper() == "UNC\\":
            s = "\\\\" + rest_ext[4:]
        else:
            s = rest_ext

    # Stage 2: Decode file: URIs safely (never unquote_plus; reject %2f/%5c path-separator smuggling)
    if s.lower().startswith("file:"):
        parsed = urlparse(s)
        raw_netloc = parsed.netloc or ""
        raw_path = parsed.path or ""
        low_raw = (raw_netloc + raw_path).lower()
        if "%2f" in low_raw or "%5c" in low_raw or "%00" in low_raw:
            return s
        dec_netloc = unquote(raw_netloc)
        dec_path = unquote(raw_path)
        if "\x00" in dec_netloc or "\x00" in dec_path or "\n" in dec_netloc or "\n" in dec_path:
            return s
        netloc_low = dec_netloc.lower()
        if netloc_low in ("wsl.localhost", "wsl$"):
            s = f"\\\\{dec_netloc}{dec_path.replace('/', chr(92))}"
        elif len(dec_netloc) == 2 and dec_netloc[0].isascii() and dec_netloc[0].isalpha() and dec_netloc[1] == ":":
            s = f"{dec_netloc}{dec_path}"
        elif dec_netloc and netloc_low != "localhost":
            s = f"\\\\{dec_netloc}{dec_path.replace('/', chr(92))}"
        else:
            s = dec_path
        s = _FILE_URI_WIN_DRIVE_RE.sub(r"\1", s)
        if sys.platform == "win32":
            s = s.replace("/", "\\")

    # Stage 3: Preserve existing literal local paths unchanged (e.g. Re:Zero.mp4 or literal backslashes)
    try:
        if os.path.exists(s):
            return s
    except (OSError, ValueError):
        pass

    # Stage 4 (WSL only): positive Windows allowlist translation
    if sys.platform == "linux" and _is_wsl():
        # 4a) WSL UNC: \\wsl.localhost\<distro>\... or \\wsl$\<distro>\...
        m_unc = _WSL_UNC_RE.match(s)
        if m_unc:
            distro, rest = m_unc.group(1), m_unc.group(2) or ""
            cur_distro = os.environ.get("WSL_DISTRO_NAME", "")
            if cur_distro and distro.lower() == cur_distro.lower():
                return "/" + rest.replace("\\", "/").lstrip("/")
            unc = s
            if unc.startswith("//"):
                unc = "\\\\" + unc[2:].replace("/", "\\")
            elif unc.startswith("\\") and not unc.startswith("\\\\"):
                unc = "\\" + unc
            translated = _run_wslpath(unc)
            return translated if translated is not None else s

        # 4b) Windows drive absolute: C:\... or C:/...
        m_drv = _WIN_DRIVE_RE.match(s)
        if m_drv:
            drive, rest = m_drv.group(1), m_drv.group(2)
            mount = _wsl_drive_mount_root(drive)
            if mount:
                rest_posix = rest.replace("\\", "/").lstrip("/")
                return f"{mount.rstrip('/')}/{rest_posix}"
            s_win = f"{drive}:\\{rest.replace('/', chr(92))}"
            translated = _run_wslpath(s_win)
            return translated if translated is not None else s

        # 4c) General SMB UNC: \\server\share\... (never Win32 device namespace \\.\...)
        if not s.startswith("\\\\.\\") and _SMB_UNC_RE.match(s):
            translated = _run_wslpath(s)
            return translated if translated is not None else s

        # Optional MSYS /c/Users/... (only if literal does not exist and translated target exists)
        m_msys = _MSYS_DRIVE_RE.match(s)
        if m_msys:
            drive, rest = m_msys.group(1), m_msys.group(2)
            mount = _wsl_drive_mount_root(drive)
            if mount:
                cand = f"{mount.rstrip('/')}/{rest.lstrip('/')}"
                try:
                    if not os.path.exists(s) and os.path.exists(cand):
                        return cand
                except (OSError, ValueError):
                    pass

    # Stage 5: Expand leading ~
    if s.startswith("~"):
        return os.path.expanduser(s)
    return s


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


def _build_ytdlp_format_selector(max_height=1080, *, live=False):
    """Build a valid yt-dlp format selector capped at `max_height` on the short edge.

    Uses yt-dlp's numeric `aspect_ratio` field because `YoutubeDL._build_format_filter`
    rejects field-to-field comparisons like `width>=height` with `SyntaxError`.
    """
    mh = max(1, int(max_height))
    if live:
        return f"b[height<={mh}][aspect_ratio>=1]/b[width<={mh}][aspect_ratio<1]/b[height<={mh}]/b"
    return (
        f"bv*[height<={mh}][aspect_ratio>=1]+ba/"
        f"bv*[width<={mh}][aspect_ratio<1]+ba/"
        f"bv*[height<={mh}]+ba/b[height<={mh}]/b"
    )


def _summarize_ytdlp_error(stderr, stdout="", max_chars=400):
    """Extract a readable yt-dlp error summary while preserving the final error/exception lines."""
    raw = (stderr or stdout or "").strip()
    if not raw:
        return "no error output"
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if "Traceback (most recent call last):" in raw and len(lines) > 1:
        exc_line = lines[-1]
        if len(raw) <= max_chars:
            return f"{exc_line}\n{raw}"
        tail = raw[-max_chars:].lstrip()
        return f"{exc_line}\n... {tail}"
    error_lines = [ln for ln in lines if ln.startswith("ERROR:")]
    if error_lines:
        joined = "\n".join(error_lines)
        if len(joined) <= max_chars:
            return joined
        return f"... {joined[-max_chars:].lstrip()}"
    if len(raw) <= max_chars:
        return raw
    return f"... {raw[-max_chars:].lstrip()}"


def _resolve_ytdlp_live(url, *, max_height=1080, cookies_from_browser=None, headers=None, quiet=False):
    """Resolve a live webpage URL (YouTube Live / Twitch) to a direct stream URL via `yt-dlp -g`."""
    ytdlp_cmd = _find_ytdlp_cmd()
    if not ytdlp_cmd:
        raise RuntimeError(
            "Live URL playback requires `yt-dlp`.\n"
            "  Install with: pip install yt-dlp   (or: uv tool install yt-dlp)"
        )
    mh = max(1, int(max_height))
    if not quiet:
        print(f"[aniterm] resolving <= {mh}p live stream via yt-dlp ...", file=sys.stderr)
    fmt = _build_ytdlp_format_selector(mh, live=True)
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
        summary = _summarize_ytdlp_error(proc.stderr, proc.stdout)
        raise RuntimeError(f"yt-dlp live resolve failed for {url}: {summary}")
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

    mh = max(1, int(max_height))
    fmt = _build_ytdlp_format_selector(mh, live=False)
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
            raw_err = (proc.stderr or proc.stdout or "").strip()
            summary = _summarize_ytdlp_error(proc.stderr, proc.stdout)
            hint = ""
            if "403" in raw_err or "Sign in" in raw_err or "bot" in raw_err.lower():
                hint = "\n  Try passing: --cookies-from-browser chrome   (or firefox/edge)"
            elif not js_rt:
                hint = "\n  YouTube requires a JS runtime in 2026: install deno (https://deno.land) or Node 20+"
            raise RuntimeError(f"yt-dlp failed for {url}: {summary}{hint}")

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
        s = normalize_local_path(raw)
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
            for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = raw_line.strip().lstrip("\ufeff")
                if not stripped or stripped.startswith("#"):
                    continue
                line = normalize_local_path(raw_line)
                if not line:
                    continue
                if is_url(line):
                    items.append(line)
                else:
                    lp = Path(line).expanduser()
                    if lp.is_absolute():
                        cand = lp
                    else:
                        cand = base / lp
                        if sys.platform == "linux" and _is_wsl() and "\\" in line and not cand.exists():
                            alt = base / Path(line.replace("\\", "/"))
                            if alt.exists():
                                cand = alt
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
    s = normalize_local_path(spec)
    if audio_url:
        audio_url = normalize_local_path(audio_url) or None
    if sub_url:
        sub_url = normalize_local_path(sub_url) or None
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
