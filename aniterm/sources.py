"""Media source resolution: local files, directories, playlists, HTTP/HLS, stdin, webcams, yt-dlp cache & ani-cli.

Follows the neutral player firewall (mpv / Mihon pattern): zero bundled site scrapers or piracy domains.
External tools (`yt-dlp`, `ani-cli`) compose cleanly via CLI delegation or the `aniterm-mpv` drop-in alias.
"""

from dataclasses import dataclass, field
import functools
import glob
import hashlib
import json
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
_V4L2_DEVICE_RE = re.compile(r"^/dev/video\d+$")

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
    original_url: str | None = None
    duration: float | None = None


def _natural_key(s):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(s))]


def is_url(spec):
    low = str(spec).strip().lower()
    return low.startswith(URL_SCHEMES)


def is_capture(spec):
    raw = str(spec).strip()
    low = raw.lower()
    return low == "webcam" or low.startswith(CAPTURE_SCHEMES) or bool(_V4L2_DEVICE_RE.match(raw))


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


_FFMPEG_VER_RE = re.compile(r"ffmpeg version\s+n?(\d+)\.(\d+)", re.IGNORECASE)


@functools.lru_cache(maxsize=1)
def _ffmpeg_major_minor():
    """Return cached `(major, minor)` tuple from `ffmpeg -version`, or `None` if unavailable/git."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError, TypeError, AttributeError):
        return None
    first = (getattr(proc, "stdout", None) or getattr(proc, "stderr", None) or "").splitlines()[:1]
    if not first:
        return None
    m = _FFMPEG_VER_RE.search(first[0])
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def ffmpeg_passthrough_args():
    """Return version-safe frame passthrough output flags (`-fps_mode passthrough` on FFmpeg >= 5.1, `-vsync 0` on < 5.1).

    FFmpeg 8.0 removed the deprecated `-vsync` option completely (`Unrecognized option 'vsync'`).
    """
    ver = _ffmpeg_major_minor()
    if ver is not None and ver < (5, 1):
        return ("-vsync", "0")
    return ("-fps_mode", "passthrough")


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


def _is_youtube_url(url) -> bool:
    """Return True when `url` points to a YouTube host (youtube.com, youtu.be, youtube-nocookie.com)."""
    try:
        host = (urlparse(str(url).strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return host in ("youtube.com", "youtu.be", "youtube-nocookie.com") or host.endswith(
        (".youtube.com", ".youtu.be", ".youtube-nocookie.com")
    )


def _detect_ytdlp_js_runtimes():
    """Return available `(runtime_name, executable_path)` pairs for yt-dlp EJS in priority order.

    Checks `PATH` first, then common version-manager locations (`~/.deno`, `~/.nvm`, `~/.volta`,
    `~/.fnm`, `~/.bun`, `/usr/local/bin`, `/opt/homebrew/bin`) so non-login shells (e.g. Cinema
    Window launched via `wt.exe -> wsl.exe`) still find installed JS runtimes.
    """
    home = Path.home()
    nvm_nodes = sorted(
        (p for p in (home / ".nvm" / "versions" / "node").glob("v*/bin/node") if p.is_file()),
        key=lambda p: _natural_key(p.parent.parent.name),
        reverse=True,
    )
    extra_candidates = {
        "deno": [home / ".deno" / "bin" / "deno", Path("/usr/local/bin/deno"), Path("/opt/homebrew/bin/deno")],
        "node": [
            *nvm_nodes,
            home / ".volta" / "bin" / "node",
            home / ".fnm" / "current" / "bin" / "node",
            Path("/usr/local/bin/node"),
            Path("/opt/homebrew/bin/node"),
        ],
        "bun": [home / ".bun" / "bin" / "bun", Path("/usr/local/bin/bun"), Path("/opt/homebrew/bin/bun")],
        "quickjs": [Path("/usr/local/bin/qjs"), Path("/opt/homebrew/bin/qjs")],
    }
    specs = (
        ("deno", ("deno",)),
        ("node", ("node",)),
        ("bun", ("bun",)),
        ("quickjs", ("qjs", "quickjs")),
    )
    found = []
    for rt_name, bins in specs:
        exe = None
        for b in bins:
            hit = shutil.which(b)
            if hit:
                exe = hit
                break
        if exe is None:
            for cand in extra_candidates.get(rt_name, ()):
                if cand.is_file() and os.access(cand, os.X_OK):
                    exe = str(cand)
                    break
        if exe:
            found.append((rt_name, exe))
    return found


def _youtube_js_args(js_runtimes=None):
    """Build `--js-runtimes` + `--remote-components ejs:github` flags for YouTube EJS solving."""
    runtimes = _detect_ytdlp_js_runtimes() if js_runtimes is None else list(js_runtimes)
    if not runtimes:
        return []
    rt_name, rt_path = runtimes[0]
    return ["--js-runtimes", f"{rt_name}:{rt_path}", "--remote-components", "ejs:github"]


def _is_ytdlp_unsupported_js_option(err_text) -> bool:
    low = (err_text or "").lower()
    return "no such option" in low and ("--js-runtimes" in low or "--remote-components" in low)


def _is_youtube_retryable_error(err_text) -> bool:
    """Return True when a YouTube yt-dlp failure looks like a 403/SABR/client/format block worth retrying."""
    low = (err_text or "").lower()
    if not low:
        return False
    permanent_markers = (
        "private video",
        "video unavailable",
        "members-only",
        "join this channel",
        "removed by the uploader",
        "account associated with this video has been terminated",
        "copyright claim",
        "unsupported url",
        "sign in to confirm your age",
    )
    if any(m in low for m in permanent_markers):
        return False
    retry_markers = (
        "http error 403",
        "403: forbidden",
        "unable to download video data",
        "requested format is not available",
        "sabr",
        "n challenge",
        "nsig",
        "signature extraction",
        "fragment",
        "sign in to confirm you're not a bot",
    )
    return any(m in low for m in retry_markers)


def _build_ytdlp_format_selector(max_height=1080, *, live=False, prefer_hls=False, prefer_https=False):
    """Build a valid yt-dlp format selector capped at `max_height` on the short edge.

    Uses yt-dlp's numeric `aspect_ratio` field because `YoutubeDL._build_format_filter`
    rejects field-to-field comparisons like `width>=height` with `SyntaxError`.
    """
    mh = max(1, int(max_height))
    if live:
        return f"b[height<={mh}][aspect_ratio>=1]/b[width<={mh}][aspect_ratio<1]/b[height<={mh}]/b"
    if prefer_hls:
        return (
            f"bv*[height<={mh}][aspect_ratio>=1][protocol^=m3u8]+ba[protocol^=m3u8]/"
            f"bv*[width<={mh}][aspect_ratio<1][protocol^=m3u8]+ba[protocol^=m3u8]/"
            f"bv*[height<={mh}][aspect_ratio>=1]+ba/"
            f"bv*[width<={mh}][aspect_ratio<1]+ba/"
            f"bv*[height<={mh}]+ba/b[height<={mh}]/b"
        )
    if prefer_https:
        return (
            f"bv*[height<={mh}][aspect_ratio>=1][protocol=https]+ba[protocol=https]/"
            f"bv*[width<={mh}][aspect_ratio<1][protocol=https]+ba[protocol=https]/"
            f"bv*[height<={mh}][aspect_ratio>=1]+ba/"
            f"bv*[width<={mh}][aspect_ratio<1]+ba/"
            f"bv*[height<={mh}]+ba/b[height<={mh}]/b"
        )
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
    is_yt = _is_youtube_url(url)
    js_args = _youtube_js_args() if is_yt else []

    def _build_live_cmd(extra_args):
        cmd = [*ytdlp_cmd, "--no-playlist", "--no-warnings", *extra_args, "-f", fmt, "--print", "title", "--get-url"]
        if cookies_from_browser:
            cmd += ["--cookies-from-browser", str(cookies_from_browser)]
        for k, v in (headers or {}).items():
            k_c = str(k).replace("\r", "").replace("\n", "").strip()
            v_c = str(v).replace("\r", "").replace("\n", "").strip()
            if k_c:
                cmd += ["--add-header", f"{k_c}: {v_c}"]
        cmd.append(str(url))
        return cmd

    proc = subprocess.run(_build_live_cmd(js_args), capture_output=True, text=True)
    raw_err = (proc.stderr or proc.stdout or "").strip()
    if proc.returncode != 0 and js_args and _is_ytdlp_unsupported_js_option(raw_err):
        js_args = []
        proc = subprocess.run(_build_live_cmd([]), capture_output=True, text=True)
        raw_err = (proc.stderr or proc.stdout or "").strip()

    if proc.returncode != 0 and is_yt and not cookies_from_browser and _is_youtube_retryable_error(raw_err):
        fallbacks = (
            ("IPv4 + fallback clients", ["--force-ipv4", "--rm-cache-dir", *js_args, "--extractor-args", "youtube:player_client=default,web_safari,android_vr"]),
            ("IPv4 + android_vr/visionos", ["--force-ipv4", *js_args, "--extractor-args", "youtube:player_client=android_vr,visionos"]),
        )
        for label, extra in fallbacks:
            if not quiet:
                print(f"[aniterm] YouTube live resolve failed; retrying ({label}) ...", file=sys.stderr)
            cand_proc = subprocess.run(_build_live_cmd(extra), capture_output=True, text=True)
            if cand_proc.returncode == 0:
                proc = cand_proc
                break
            proc = cand_proc
            raw_err = (proc.stderr or proc.stdout or "").strip()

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
        original_url=str(url),
    )


_DIRECT_FFMPEG_PROTOCOLS = frozenset(("http", "https", "m3u8", "m3u8_native", "rtmp", "rtmps", "rtsp"))


def _find_cached_ytdlp_media(url, *, max_height=1080, cache_root=None):
    """Return an instant local MediaSource if `url` at `max_height` is already in the LRU cache."""
    cdir = media_cache_dir(cache_root)
    key = hashlib.sha256(f"{url}|h={int(max_height)}".encode("utf-8")).hexdigest()[:16]
    meta_path = cdir / f"{key}.meta"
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
            return MediaSource(
                video_url=str(existing),
                title=saved_title or existing.stem,
                seekable=True,
                is_live=False,
                original_url=str(url),
            )
    return None


def _media_source_from_ytdlp_info(info, url, *, headers=None):
    """Convert a `yt-dlp -J` / `YoutubeDL.extract_info(..., download=False)` dict into a direct-stream MediaSource."""
    if not isinstance(info, dict):
        raise RuntimeError(f"yt-dlp returned invalid metadata for {url}")
    if "entries" in info and not info.get("url") and not info.get("requested_formats"):
        entries = [e for e in (info.get("entries") or ()) if isinstance(e, dict)]
        if not entries:
            raise RuntimeError(f"yt-dlp returned no playable entries for {url}")
        info = entries[0]

    req = info.get("requested_formats") or [info]
    v_fmt = req[0] if isinstance(req[0], dict) else info
    a_fmt = req[1] if len(req) > 1 and isinstance(req[1], dict) else None

    v_url = str(v_fmt.get("url") or info.get("url") or "").strip()
    if not v_url or not is_url(v_url):
        raise RuntimeError(f"yt-dlp returned no direct stream URL for {url}")
    v_proto = str(v_fmt.get("protocol") or "").lower().strip()
    if v_proto and v_proto not in _DIRECT_FFMPEG_PROTOCOLS:
        raise RuntimeError(f"yt-dlp format protocol {v_proto!r} requires local download for {url}")

    a_url = str(a_fmt.get("url") or "").strip() if a_fmt else None
    if a_url:
        a_proto = str(a_fmt.get("protocol") or "").lower().strip()
        if not is_url(a_url) or (a_proto and a_proto not in _DIRECT_FFMPEG_PROTOCOLS):
            raise RuntimeError(f"yt-dlp audio protocol {a_proto!r} requires local download for {url}")
        if a_url == v_url:
            a_url = None

    stream_headers = dict(v_fmt.get("http_headers") or info.get("http_headers") or {})
    for k, v in (headers or {}).items():
        stream_headers[k] = v

    title = str(info.get("title") or "").strip()
    raw_dur = info.get("duration")
    duration = float(raw_dur) if isinstance(raw_dur, (int, float)) and raw_dur > 0 else None
    raw_fps = v_fmt.get("fps") or info.get("fps")
    fps = float(raw_fps) if isinstance(raw_fps, (int, float)) and 1.0 <= raw_fps <= 240.0 else None
    w = v_fmt.get("width") or info.get("width")
    h = v_fmt.get("height") or info.get("height")
    aspect = (
        float(w) / float(h)
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0
        else None
    )
    is_stream_live = bool(info.get("is_live"))
    return MediaSource(
        video_url=v_url,
        title=title or "stream",
        audio_url=a_url,
        headers=stream_headers,
        seekable=not is_stream_live,
        is_live=is_stream_live,
        input_args=build_ffmpeg_header_args(stream_headers, is_network=True, url=v_url),
        fps_override=fps,
        aspect_override=aspect,
        original_url=str(url),
        duration=duration,
    )


_COOKIES_BROWSER_RE = re.compile(
    r"(?P<name>[^+:]+)(?:\s*\+\s*(?P<keyring>[^:]+))?(?:\s*:\s*(?!:)(?P<profile>.+?))?(?:\s*::\s*(?P<container>.+))?"
)


def _parse_cookies_from_browser_spec(spec):
    """Parse yt-dlp `--cookies-from-browser` syntax (`BROWSER[+KEYRING][:PROFILE][::CONTAINER]`)."""
    raw = str(spec or "").strip()
    if not raw:
        return None
    m = _COOKIES_BROWSER_RE.fullmatch(raw)
    if not m:
        return (raw.lower(), None, None, None)
    browser = m.group("name").strip().lower()
    if not browser:
        return None
    keyring = m.group("keyring")
    keyring = keyring.strip().upper() if keyring and keyring.strip() else None
    profile = m.group("profile")
    profile = profile.strip() if profile and profile.strip() else None
    container = m.group("container")
    container = container.strip() if container and container.strip() else None
    return (browser, profile, keyring, container)


def _extract_ytdlp_info_inproc(
    url,
    fmt,
    *,
    player_clients=None,
    js_runtimes=None,
    force_ipv4=False,
    cookies_from_browser=None,
    headers=None,
):
    """Extract direct stream metadata in-process via `yt_dlp.YoutubeDL` (saves ~0.6s subprocess startup)."""
    import yt_dlp

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": fmt,
    }
    if force_ipv4:
        opts["source_address"] = "0.0.0.0"
    if player_clients:
        opts["extractor_args"] = {"youtube": {"player_client": list(player_clients)}}
    if js_runtimes:
        rt_name, rt_path = js_runtimes[0]
        opts["js_runtimes"] = {rt_name: {"path": rt_path}}
        opts["remote_components"] = {"ejs:github"}
    if cookies_from_browser:
        parsed_cookies = _parse_cookies_from_browser_spec(cookies_from_browser)
        if parsed_cookies:
            opts["cookiesfrombrowser"] = parsed_cookies
    if headers:
        opts["http_headers"] = dict(headers)

    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(str(url), download=False)


def _verify_stream_source_accessible(src, timeout=4.0):
    """Lightweight HTTP preflight on non-HLS direct YouTube stream URLs to catch CDN 403s before ffmpeg.

    HLS (`m3u8`/`hls_playlist`) manifests were already fetched by yt-dlp and don't hit the HTTPS DASH
    PO-token 403 gate, so skipping redundant manifest re-fetches saves ~1.5s on startup.
    """
    import urllib.error
    import urllib.request

    urls = [src.video_url]
    if src.audio_url and src.audio_url != src.video_url:
        urls.append(src.audio_url)
    for target in urls:
        low_u = str(target).lower()
        if not low_u.startswith(("http://", "https://")):
            continue
        if ".m3u8" in low_u or "hls_playlist" in low_u:
            continue
        hdrs = dict(src.headers or {})
        req = urllib.request.Request(target, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read(16)
        except urllib.error.HTTPError as exc:
            return False, f"HTTP Error {exc.code}: {exc.reason}"
        except OSError as exc:
            return False, f"stream probe failed: {exc}"
    return True, ""


def _resolve_ytdlp_stream(
    url,
    *,
    max_height=1080,
    cookies_from_browser=None,
    headers=None,
    quiet=False,
):
    """Resolve a web video URL to fast direct 1080p stream URLs (video + audio + headers) without full download.

    Starts playback in ~2–3s (like `mpv`/`ani-cli`) instead of downloading and merging the entire file first.
    Uses `visionos,android_vr` HTTPS-first on YouTube to avoid `tv_samsung`'s 4s pre-roll ad sleep (which
    causes immediate `ffmpeg` HTTP 403s on audio), with automatic fallback to `default,web_safari,android_vr`
    (with JS/EJS + HLS) and `android_vr`.
    """
    ytdlp_cmd = _find_ytdlp_cmd()
    if not ytdlp_cmd:
        raise RuntimeError(
            "URL playback requires `yt-dlp`.\n"
            "  Install with: pip install yt-dlp   (or: uv tool install yt-dlp)"
        )

    mh = max(1, int(max_height))
    is_yt = _is_youtube_url(url)
    js_runtimes = _detect_ytdlp_js_runtimes() if is_yt else []
    js_args = _youtube_js_args(js_runtimes) if is_yt else []
    if not quiet:
        print(f"[aniterm] resolving <= {mh}p stream via yt-dlp ...", file=sys.stderr)

    fmt_https = _build_ytdlp_format_selector(mh, live=False, prefer_https=True)
    fmt_hls = _build_ytdlp_format_selector(mh, live=False, prefer_hls=True)
    fmt_std = _build_ytdlp_format_selector(mh, live=False)
    use_inproc = ytdlp_cmd == [sys.executable, "-m", "yt_dlp"]

    def _run_attempt(fmt_spec, *, player_clients=None, use_js=False, force_ipv4=False):
        if use_inproc:
            try:
                info = _extract_ytdlp_info_inproc(
                    url,
                    fmt_spec,
                    player_clients=player_clients,
                    js_runtimes=(js_runtimes if use_js else None),
                    force_ipv4=force_ipv4,
                    cookies_from_browser=cookies_from_browser,
                    headers=headers,
                )
                return _media_source_from_ytdlp_info(info, url, headers=headers), ""
            except Exception as exc:
                return None, str(exc)

        extra = []
        if force_ipv4:
            extra.append("--force-ipv4")
        if use_js and js_args:
            extra.extend(js_args)
        if player_clients:
            extra += ["--extractor-args", f"youtube:player_client={','.join(player_clients)}"]
        cmd = [*ytdlp_cmd, "--no-playlist", "--no-warnings", *extra, "-f", fmt_spec, "-J"]
        if cookies_from_browser:
            cmd += ["--cookies-from-browser", str(cookies_from_browser)]
        for k, v in (headers or {}).items():
            k_c = str(k).replace("\r", "").replace("\n", "").strip()
            v_c = str(v).replace("\r", "").replace("\n", "").strip()
            if k_c:
                cmd += ["--add-header", f"{k_c}: {v_c}"]
        cmd.append(str(url))

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and use_js and js_args and _is_ytdlp_unsupported_js_option(proc.stderr or proc.stdout):
            # Older yt-dlp without --js-runtimes/--remote-components
            stripped = [a for a in extra if a not in js_args]
            cmd2 = [*ytdlp_cmd, "--no-playlist", "--no-warnings", *stripped, "-f", fmt_spec, "-J"]
            if cookies_from_browser:
                cmd2 += ["--cookies-from-browser", str(cookies_from_browser)]
            for k, v in (headers or {}).items():
                k_c = str(k).replace("\r", "").replace("\n", "").strip()
                v_c = str(v).replace("\r", "").replace("\n", "").strip()
                if k_c:
                    cmd2 += ["--add-header", f"{k_c}: {v_c}"]
            cmd2.append(str(url))
            proc = subprocess.run(cmd2, capture_output=True, text=True)
        if proc.returncode != 0:
            return None, (proc.stderr or proc.stdout or "").strip()
        try:
            info = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return None, f"invalid yt-dlp JSON output: {exc}"
        try:
            return _media_source_from_ytdlp_info(info, url, headers=headers), ""
        except RuntimeError as exc:
            return None, str(exc)

    if is_yt and not cookies_from_browser:
        attempts = (
            ("primary", fmt_hls, ("visionos", "android_vr"), False, False),
            ("IPv4 + EJS HLS fallback", fmt_hls, ("default", "web_safari", "android_vr"), True, True),
            ("IPv4 + android_vr", fmt_std, ("android_vr",), False, True),
        )
    elif is_yt:
        attempts = (("cookies", fmt_https, None, True, False),)
    else:
        attempts = (("default", fmt_https, None, False, False),)

    last_err = ""
    for idx, (label, fmt_spec, clients, use_js, force_ipv4) in enumerate(attempts):
        if idx > 0 and not quiet:
            print(f"[aniterm] YouTube stream resolve failed; retrying ({label}) ...", file=sys.stderr)
        src, err_text = _run_attempt(fmt_spec, player_clients=clients, use_js=use_js, force_ipv4=force_ipv4)
        if src is not None:
            if is_yt and not cookies_from_browser:
                ok_probe, probe_err = _verify_stream_source_accessible(src)
                if not ok_probe:
                    last_err = probe_err
                    continue
            return src
        last_err = err_text
        if idx == 0 and is_yt and not _is_youtube_retryable_error(last_err) and "requires local download" not in last_err and "no direct stream" not in last_err:
            # Don't waste time retrying genuinely permanent errors (Private video, Unavailable, etc.)
            low = last_err.lower()
            if any(m in low for m in ("private video", "video unavailable", "members-only", "copyright claim", "sign in to confirm your age")):
                break

    summary = _summarize_ytdlp_error(last_err)
    hint = ""
    if "403" in last_err or "Sign in" in last_err or "bot" in last_err.lower():
        hint = "\n  Try passing: --cookies-from-browser chrome   (or firefox/edge)"
    elif is_yt and not js_runtimes:
        hint = "\n  YouTube requires a JS runtime in 2026: install deno (https://deno.land) or Node 20+"
    raise RuntimeError(f"yt-dlp failed for {url}: {summary}{hint}")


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
    cached = _find_cached_ytdlp_media(url, max_height=max_height, cache_root=cache_root)
    if cached is not None:
        return cached

    is_yt = _is_youtube_url(url)
    js_runtimes = _detect_ytdlp_js_runtimes() if is_yt else []
    js_args = _youtube_js_args(js_runtimes) if is_yt else []
    if not quiet:
        note = "" if (not is_yt or js_runtimes) else " (tip: install deno/node if YouTube rejects formats)"
        print(f"[aniterm] fetching <= {int(max_height)}p media via yt-dlp{note} ...", file=sys.stderr)

    mh = max(1, int(max_height))
    fmt_default = _build_ytdlp_format_selector(mh, live=False)
    fmt_hls = _build_ytdlp_format_selector(mh, live=False, prefer_hls=True)

    def _build_cached_cmd(out_dir, fmt_spec, extra_args):
        out_tpl = str(out_dir / f"{key}.%(ext)s")
        cmd = [
            *ytdlp_cmd,
            "--no-playlist",
            "--no-warnings",
            *extra_args,
            "-f", fmt_spec,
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
        return cmd

    with tempfile.TemporaryDirectory(dir=cdir, prefix=".dl-") as tmpdir:
        tmp_root = Path(tmpdir)
        attempt_dir = tmp_root
        proc = subprocess.run(_build_cached_cmd(attempt_dir, fmt_default, js_args), capture_output=True, text=True)
        raw_err = (proc.stderr or proc.stdout or "").strip()

        if proc.returncode != 0 and js_args and _is_ytdlp_unsupported_js_option(raw_err):
            js_args = []
            attempt_dir = tmp_root / "compat"
            attempt_dir.mkdir(exist_ok=True)
            proc = subprocess.run(_build_cached_cmd(attempt_dir, fmt_default, []), capture_output=True, text=True)
            raw_err = (proc.stderr or proc.stdout or "").strip()

        if proc.returncode != 0 and is_yt and not cookies_from_browser and _is_youtube_retryable_error(raw_err):
            fallbacks = (
                (
                    "IPv4 + fallback clients",
                    fmt_default,
                    ["--force-ipv4", "--rm-cache-dir", *js_args, "--extractor-args", "youtube:player_client=default,web_safari,android_vr"],
                ),
                (
                    "IPv4 + HLS stream",
                    fmt_hls,
                    ["--force-ipv4", *js_args, "--extractor-args", "youtube:player_client=visionos,android_vr"],
                ),
                (
                    "IPv4 + android_vr",
                    fmt_default,
                    ["--force-ipv4", "--extractor-args", "youtube:player_client=android_vr"],
                ),
            )
            for idx, (label, fb_fmt, fb_extra) in enumerate(fallbacks, start=1):
                if not quiet:
                    print(f"[aniterm] YouTube fetch failed (HTTP 403/format); retrying ({label}) ...", file=sys.stderr)
                fb_dir = tmp_root / f"retry-{idx}"
                fb_dir.mkdir(exist_ok=True)
                cand_proc = subprocess.run(_build_cached_cmd(fb_dir, fb_fmt, fb_extra), capture_output=True, text=True)
                if cand_proc.returncode == 0:
                    proc = cand_proc
                    attempt_dir = fb_dir
                    break
                proc = cand_proc
                raw_err = (proc.stderr or proc.stdout or "").strip()

        if proc.returncode != 0:
            summary = _summarize_ytdlp_error(proc.stderr, proc.stdout)
            hint = ""
            if "403" in raw_err or "Sign in" in raw_err or "bot" in raw_err.lower():
                hint = "\n  Try passing: --cookies-from-browser chrome   (or firefox/edge)"
            elif is_yt and not js_runtimes:
                hint = "\n  YouTube requires a JS runtime in 2026: install deno (https://deno.land) or Node 20+"
            raise RuntimeError(f"yt-dlp failed for {url}: {summary}{hint}")

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        title = lines[0] if len(lines) >= 2 else ""
        dl_path = Path(lines[-1]) if lines else None
        if dl_path is None or not dl_path.is_file():
            matches = [
                p for p in attempt_dir.glob(f"{key}.*")
                if p.is_file() and not p.name.endswith((".part", ".ytdl", ".meta"))
            ]
            if not matches:
                raise RuntimeError(f"yt-dlp completed but no output file was found in {attempt_dir}")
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
        original_url=str(url),
    )


def _capture_source(spec, fps_override=None):
    raw = str(spec).strip()
    low = raw.lower()
    if low == "webcam":
        if sys.platform == "darwin":
            fmt, inp = "avfoundation", "0"
        elif sys.platform == "win32":
            fmt, inp = "dshow", "video=Integrated Camera"
        else:
            fmt, inp = "v4l2", "/dev/video0"
    elif _V4L2_DEVICE_RE.match(raw):
        fmt, inp = "v4l2", raw
    else:
        fmt, _, inp = raw.partition("://")
    in_args = ["-f", fmt, "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32768", "-analyzeduration", "250000"]
    return MediaSource(
        video_url=inp,
        title=f"live:{raw}",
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
                original_url=s,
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
            src = _find_cached_ytdlp_media(s, max_height=max_height, cache_root=cache_root)
            if src is None:
                try:
                    src = _resolve_ytdlp_stream(
                        s,
                        max_height=max_height,
                        cookies_from_browser=cookies_from_browser,
                        headers=hdrs,
                        quiet=quiet,
                    )
                except RuntimeError as stream_exc:
                    low_err = str(stream_exc).lower()
                    permanent = any(
                        m in low_err
                        for m in (
                            "requires `yt-dlp`",
                            "private video",
                            "video unavailable",
                            "members-only",
                            "copyright claim",
                            "sign in to confirm your age",
                        )
                    )
                    if permanent:
                        raise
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
        if fps_override is not None:
            src.fps_override = fps_override
        if aspect_override is not None:
            src.aspect_override = aspect_override
        if not src.original_url:
            src.original_url = s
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
