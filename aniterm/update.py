"""Zero-dependency update checker and explicit installer-aware upgrader (`aniterm update`).

Design highlights:
  - Strict stdlib-only top-level imports (`json`, `os`, `re`, `stat`, `sys`, `time`, `Path`,
    and constants from `aniterm._constants`) so importing `aniterm.update` adds negligible
    startup overhead (<1 ms) and never pulls in PyTorch/NumPy/network stacks eagerly.
  - Strict ASCII PEP 440 version parser and comparator (no `packaging` dependency) that
    rejects non-ASCII and control/ANSI escape characters.
  - HTTPS-only, bounded (`<=1 MiB`, `<=5` redirects, monotonic wall-clock deadline) fetcher
    with PyPI JSON API primary and GitHub Releases 3-part semver fallback.
  - Atomic, symlink-safe local cache (`cache_dir() / "update_check.json"`) with passive,
    single-flight non-blocking background refresh (NEVER auto-installs in background).
  - 7-step Python install-method detector (`editable`, `uv-tool`, `pipx`, `ephemeral`,
    `uv-pip`/`pip-venv`, `pip-user`, `system`/`unknown`) with PEP 668 `EXTERNALLY-MANAGED`
    awareness, Windows locked-`.exe` protection (no `.bat`/`.cmd` wrappers), and post-upgrade
    on-disk version verification.
"""

import json
import os
import re
import stat
import sys
import time
from pathlib import Path

from aniterm._constants import (
    GITHUB_LATEST_RELEASE_API,
    GITHUB_RELEASES_URL,
    PACKAGE_NAME,
    PYPI_JSON_URL,
    UPDATE_CHECK_TTL_SECONDS,
    UPDATE_USER_AGENT,
    __version__ as _PKG_VERSION,
)

# --- Constants ---

CACHE_FILENAME = "update_check.json"
CACHE_SCHEMA_VERSION = 1
CACHE_MAX_BYTES = 16384
CACHE_CLOCK_SKEW_SECONDS = 300
ERROR_BACKOFF_SECONDS = 3600
STALE_TMP_AGE_SECONDS = 300

MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB hard cap
READ_CHUNK_BYTES = 16_384       # 16 KiB read chunks
MAX_REDIRECTS = 5
PASSIVE_TIMEOUT_SECONDS = 1.8
ACTIVE_TIMEOUT_SECONDS = 15.0

_LOCAL_TEST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CI_ENV_VARS = ("CI", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "TF_BUILD")

# Strict ASCII PEP 440 regex (at most one leading v/V, no trailing newline via \Z).
_PEP440_RE = re.compile(
    r"\A"
    r"[vV]?"
    r"(?:(?P<epoch>[0-9]+)!)?"
    r"(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<pre>"
    r"[-_\.]?"
    r"(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)"
    r"[-_\.]?"
    r"(?P<pre_n>[0-9]+)?"
    r")?"
    r"(?P<post>"
    r"(?:-(?P<post_n1>[0-9]+))"
    r"|"
    r"(?:[-_\.]?(?P<post_l>post|rev|r)[-_\.]?(?P<post_n2>[0-9]+)?)"
    r")?"
    r"(?P<dev>"
    r"[-_\.]?"
    r"(?P<dev_l>dev)"
    r"[-_\.]?"
    r"(?P<dev_n>[0-9]+)?"
    r")?"
    r"(?:\+(?P<local>[A-Za-z0-9]+(?:[-_\.][A-Za-z0-9]+)*))?"
    r"\Z",
    re.IGNORECASE,
)

# Strict CLI target version validation (prevents flag/URL/path injection, GHSA-632h-h47v-g4x4).
TARGET_VERSION_RE = re.compile(r"\A[0-9][0-9A-Za-z.+-]*\Z")

# GitHub Releases 3-part semver tag filter (rejects 2-part weight release tags like `v3.2`).
_GITHUB_SEMVER_TAG_RE = re.compile(r"\A[vV]?[0-9]+\.[0-9]+\.[0-9]+")

# Safe package/tool identifier pattern for subprocess argv arguments.
_SAFE_PKG_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")

_PRE_MAP = {
    "a": "a",
    "alpha": "a",
    "b": "b",
    "beta": "b",
    "c": "rc",
    "pre": "rc",
    "preview": "rc",
    "rc": "rc",
}

# Lazy-initialized single-flight state for passive background refresh.
_REFRESH_STATE = {"lock": None, "active": set()}


# --- Helpers ---


def get_current_version() -> str:
    """Return the currently running aniterm version string."""
    return _PKG_VERSION


def _env_truthy(env, key: str) -> bool:
    val = env.get(key, "")
    if val is None:
        return False
    return str(val).strip().lower() not in ("", "0", "false", "no")


def _is_finite_number(val) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    f = float(val)
    return f == f and abs(f) != float("inf")


def _is_safe_ascii_text(val, *, max_len: int = 256) -> bool:
    if not isinstance(val, str) or len(val) > max_len or not val.isascii():
        return False
    return all(0x20 <= ord(ch) <= 0x7E for ch in val)


def _sanitize_https_url(val) -> str | None:
    if not _is_safe_ascii_text(val, max_len=512):
        return None
    if not val.startswith("https://"):
        return None
    return val


_ANSI_ESC_RE = re.compile(
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # 7-bit OSC sequences (BEL or ST terminated)
    r"|\x1b\[[0-9;?]*[ -/]*[@-~]"         # 7-bit CSI sequences
    r"|\x1b[@-Z\\-_]"                     # 2-byte ESC sequences
    r"|\x9d[^\x07\x9c]*(?:\x07|\x9c)"     # 8-bit OSC sequences
    r"|\x9b[0-9;?]*[ -/]*[@-~]"           # 8-bit CSI sequences
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_WS_RE = re.compile(r"\s+")


def _sanitize_error_text(text: str, max_len: int = 240) -> str:
    """Strip ANSI CSI/OSC escape sequences and C0/DEL/C1 control chars from error text."""
    s = str(text or "")
    s = _ANSI_ESC_RE.sub("", s)
    if "\x1b]" in s:
        s = s.split("\x1b]", 1)[0]
    if "\x9d" in s:
        s = s.split("\x9d", 1)[0]
    s = _CTRL_CHARS_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    if max_len > 0 and len(s) > max_len:
        s = s[:max_len].rstrip()
    return s


def _is_tty(stream) -> bool:
    if stream is None:
        return False
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _maybe_normalize_cache_override(raw) -> Path:
    if isinstance(raw, str):
        stripped = raw.strip()
        lower = stripped.lower()
        has_quotes = len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"')
        if "\\" in stripped or ":" in stripped or "file://" in lower or has_quotes:
            from .sources import normalize_local_path

            raw = normalize_local_path(raw)
    return Path(raw).expanduser()


def _resolve_cache_dir(cache_root=None, *, env=None) -> Path:
    """Resolve aniterm cache directory without eagerly importing `aniterm.weights`."""
    if cache_root is not None:
        return _maybe_normalize_cache_override(cache_root)
    e = os.environ if env is None else env
    env_dir = e.get("ANITERM_CACHE_DIR")
    if env_dir:
        return _maybe_normalize_cache_override(env_dir)
    xdg = e.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "aniterm"
    return Path.home() / ".cache" / "aniterm"


def _strip_single_v(ver: str) -> str:
    if len(ver) >= 2 and ver[0] in ("v", "V") and ver[1].isdigit():
        return ver[1:]
    return ver


def _shell_join(argv: list[str]) -> str:
    parts = []
    for tok in argv:
        if tok and all(ch.isalnum() or ch in "._-/:=@+" for ch in tok):
            parts.append(tok)
        else:
            escaped = tok.replace('"', '\\"')
            parts.append(f'"{escaped}"')
    return " ".join(parts)


# --- 2. Strict stdlib PEP 440 parser & comparator ---


def _parse_pep440_parts(ver: str):
    """Parse a strict ASCII PEP 440 version string into structured components or None."""
    if not isinstance(ver, str) or not ver or len(ver) > 128 or not ver.isascii():
        return None
    m = _PEP440_RE.match(ver)
    if m is None:
        return None

    epoch = int(m.group("epoch")) if m.group("epoch") is not None else 0
    release_raw = tuple(int(part) for part in m.group("release").split("."))
    # Trailing-zero normalization per PEP 440: 0.6 == 0.6.0 == 0.6.0.0.
    end = len(release_raw)
    while end > 0 and release_raw[end - 1] == 0:
        end -= 1
    release_norm = release_raw[:end]

    pre = None
    if m.group("pre_l") is not None:
        pre_l = _PRE_MAP[m.group("pre_l").lower()]
        pre_n = int(m.group("pre_n")) if m.group("pre_n") is not None else 0
        pre = (pre_l, pre_n)

    post = None
    if m.group("post") is not None:
        if m.group("post_n1") is not None:
            post = int(m.group("post_n1"))
        elif m.group("post_n2") is not None:
            post = int(m.group("post_n2"))
        else:
            post = 0

    dev = None
    if m.group("dev_l") is not None:
        dev = int(m.group("dev_n")) if m.group("dev_n") is not None else 0

    local_raw = m.group("local")
    if local_raw is None:
        local_key = ()
    else:
        segs = []
        for seg in re.split(r"[-_.]", local_raw):
            if seg.isdigit():
                segs.append((1, int(seg), ""))
            else:
                segs.append((0, 0, seg.lower()))
        local_key = tuple(segs)

    # Exact PEP 440 precedence:
    # 1.0.dev0 < 1.0a1.dev0 < 1.0a1 < 1.0a1.post0.dev0 < 1.0a1.post0 < 1.0b0 < 1.0rc0 < 1.0 < 1.0.post0.dev0 < 1.0.post0
    if pre is None and post is None and dev is not None:
        pre_key = (-1, "", 0)
    elif pre is None:
        pre_key = (1, "", 0)
    else:
        pre_key = (0, pre[0], pre[1])

    post_key = (-1, 0) if post is None else (0, post)
    dev_key = (1, 0) if dev is None else (0, dev)

    return (epoch, release_norm, pre_key, post_key, dev_key, local_key), (pre is not None or dev is not None)


def parse_version(ver: str):
    """Parse a strict ASCII PEP 440 version into a comparable sort-key tuple, or None if invalid.

    Supports epochs, trailing-zero release normalization (`0.6 == 0.6.0`, `0.6.10 > 0.6.2`),
    `dev < a < b < rc < final < post`, local labels, and at most one leading `v`/`V`.
    Rejects non-ASCII, control chars, ANSI escape sequences, and unparseable strings.
    """
    parsed = _parse_pep440_parts(ver)
    return None if parsed is None else parsed[0]


def is_prerelease(ver: str) -> bool:
    """Return True iff `ver` is a valid PEP 440 pre-release or dev release."""
    parsed = _parse_pep440_parts(ver)
    return False if parsed is None else parsed[1]


def is_newer(latest: str, current: str, *, include_prerelease: bool = False) -> bool:
    """Return True iff `latest` is a valid PEP 440 version strictly newer than `current`."""
    p_latest = _parse_pep440_parts(latest)
    p_current = _parse_pep440_parts(current)
    if p_latest is None or p_current is None:
        return False
    if not include_prerelease and p_latest[1]:
        return False
    return p_latest[0] > p_current[0]


def validate_target_version(target: str) -> str | None:
    """Strictly validate a user-supplied CLI target version for `aniterm update [target]`.

    Enforces `^[0-9][0-9A-Za-z.+-]*$` (ASCII-only, no leading `-` or scheme/path chars)
    and valid PEP 440 syntax to prevent URL/flag injection.
    """
    if not isinstance(target, str) or not target or len(target) > 64 or not target.isascii():
        return None
    if TARGET_VERSION_RE.match(target) is None:
        return None
    if parse_version(target) is None:
        return None
    return target


# --- 3. HTTPS-only bounded HTTP fetcher ---


def _validate_fetch_url(url: str, *, allow_local_http: bool = False) -> str:
    """Validate that `url` is strictly HTTPS (or loopback HTTP only when explicitly allowed)."""
    import urllib.parse

    if not isinstance(url, str) or not url or not url.isascii() or len(url) > 2048:
        raise ValueError("invalid update URL")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("control characters in update URL")
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("missing host in update URL")
    if scheme == "https":
        return url
    if allow_local_http and scheme == "http" and host in _LOCAL_TEST_HOSTS:
        return url
    raise ValueError(f"non-HTTPS URL rejected: {scheme or 'unknown'}://{host}")


def _build_safe_opener(
    *,
    allow_local_http: bool = False,
    max_redirects: int = MAX_REDIRECTS,
    deadline: float | None = None,
):
    """Build a minimal urllib OpenerDirector with HTTPS-only (no file/ftp/data/unrestricted http)."""
    import ssl
    import urllib.error
    import urllib.parse
    import urllib.request

    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        max_redirections = max_redirects
        max_repeats = max_redirects

        def __init__(self, req_deadline: float | None = None):
            self._deadline = req_deadline

        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not isinstance(newurl, str) or not newurl or not newurl.isascii():
                raise urllib.error.URLError("invalid redirect Location")
            if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in newurl):
                raise urllib.error.URLError("control characters in redirect Location")
            resolved = urllib.parse.urljoin(req.full_url, newurl)

            # Unconditionally reject any HTTPS -> non-HTTPS scheme downgrade (even for loopback).
            orig_scheme = (urllib.parse.urlsplit(req.full_url).scheme or "").lower()
            new_scheme = (urllib.parse.urlsplit(resolved).scheme or "").lower()
            if orig_scheme == "https" and new_scheme != "https":
                raise urllib.error.URLError(
                    f"HTTPS redirect downgrade rejected: {orig_scheme} -> {new_scheme or 'unknown'}"
                )

            try:
                _validate_fetch_url(resolved, allow_local_http=allow_local_http)
            except ValueError as exc:
                raise urllib.error.URLError(str(exc)) from exc

            count = getattr(req, "_aniterm_redirects", 0) + 1
            if count > max_redirects:
                raise urllib.error.HTTPError(
                    resolved, code, f"too many redirects (>{max_redirects})", headers, None
                )

            if code in (301, 302, 303):
                new_method = "GET"
            elif code in (307, 308):
                new_method = req.get_method()
            else:
                raise urllib.error.HTTPError(resolved, code, msg, headers, None)

            # Strip any inherited headers and keep only minimal non-sensitive headers.
            new_req = urllib.request.Request(
                resolved,
                headers={
                    "Accept": "application/json",
                    "User-Agent": UPDATE_USER_AGENT,
                },
                method=new_method,
            )
            new_req.unredirected_hdrs = {}
            new_req._aniterm_redirects = count
            return new_req

        def http_error_302(self, req, fp, code, msg, headers):
            # Close redirect response immediately WITHOUT reading its body (0 bytes drained)
            # so a malicious server cannot OOM or hang the client with a huge 3xx payload.
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass

            if self._deadline is not None:
                rem = self._deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("request timed out")

            newurl = None
            if headers is not None:
                for key in ("location", "Location", "uri", "URI"):
                    val = headers.get(key)
                    if val:
                        newurl = val
                        break
                if newurl is None and hasattr(headers, "items"):
                    for k, v in headers.items():
                        if isinstance(k, str) and k.lower() in ("location", "uri") and v:
                            newurl = v
                            break

            if not newurl:
                raise urllib.error.HTTPError(
                    req.full_url,
                    code,
                    _sanitize_error_text(f"{msg} (missing redirect Location)"),
                    headers,
                    None,
                )

            new = self.redirect_request(req, None, code, msg, headers, newurl)
            if new is None:
                return None

            if self._deadline is not None:
                rem = self._deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("request timed out")
                return self.parent.open(new, timeout=max(0.05, rem))

            return self.parent.open(new, timeout=getattr(req, "timeout", ACTIVE_TIMEOUT_SECONDS))

        http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    opener = urllib.request.OpenerDirector()
    ctx = ssl.create_default_context()
    opener.add_handler(urllib.request.HTTPSHandler(context=ctx))
    if allow_local_http:
        opener.add_handler(urllib.request.HTTPHandler())
    opener.add_handler(_SafeRedirectHandler(req_deadline=deadline))
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    return opener


def _fetch_json(
    url: str,
    *,
    timeout: float,
    allow_local_http: bool = False,
    max_bytes: int = MAX_RESPONSE_BYTES,
    max_redirects: int = MAX_REDIRECTS,
):
    """Fetch and decode bounded JSON over HTTPS within a monotonic wall-clock deadline."""
    import urllib.error
    import urllib.request

    checked_url = _validate_fetch_url(url, allow_local_http=allow_local_http)
    timeout_s = max(0.05, float(timeout))
    deadline = time.monotonic() + timeout_s

    opener = _build_safe_opener(
        allow_local_http=allow_local_http,
        max_redirects=max_redirects,
        deadline=deadline,
    )
    req = urllib.request.Request(
        checked_url,
        headers={
            "Accept": "application/json",
            "User-Agent": UPDATE_USER_AGENT,
        },
        method="GET",
    )
    req._aniterm_redirects = 0

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("update check timed out")

    try:
        with opener.open(req, timeout=remaining) as resp:
            # Validate final URL post-redirects as defense in depth.
            final_url = getattr(resp, "url", checked_url) or checked_url
            _validate_fetch_url(final_url, allow_local_http=allow_local_http)

            # Content-Length pre-check before reading body.
            content_length = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
            if content_length is not None:
                try:
                    declared = int(str(content_length).strip())
                except ValueError as exc:
                    raise ValueError("invalid Content-Length header") from exc
                if declared < 0 or declared > max_bytes:
                    raise ValueError(f"response Content-Length {declared} exceeds {max_bytes} bytes")

            read_fn = getattr(resp, "read1", None)
            if not callable(read_fn):
                read_fn = resp.read

            chunks = []
            total = 0
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("update check timed out")
                # Tighten underlying socket timeout so slow-trickle responses obey wall-clock deadline.
                raw_sock = getattr(getattr(resp, "fp", None), "raw", None)
                sock = getattr(raw_sock, "_sock", None)
                if sock is not None and hasattr(sock, "settimeout"):
                    try:
                        sock.settimeout(max(0.05, rem))
                    except Exception:
                        pass
                chunk = read_fn(READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"response exceeded {max_bytes} bytes")
                chunks.append(chunk)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        clean_msg = _sanitize_error_text(getattr(exc, "msg", "") or getattr(exc, "reason", ""))
        raise urllib.error.HTTPError(
            exc.url,
            exc.code,
            clean_msg or f"HTTP {exc.code}",
            exc.headers,
            None,
        ) from None

    payload = b"".join(chunks)
    return json.loads(payload.decode("utf-8"))


def _parse_pypi_payload(data, *, include_prerelease: bool = False) -> tuple[str, str | None] | None:
    """Extract highest non-yanked valid PEP 440 version from PyPI JSON payload."""
    if not isinstance(data, dict):
        return None
    releases = data.get("releases")
    info = data.get("info") if isinstance(data.get("info"), dict) else {}

    best_key = None
    best_ver = None

    if isinstance(releases, dict) and releases:
        for ver_str, files in releases.items():
            if not isinstance(ver_str, str) or not isinstance(files, list) or not files:
                continue
            parsed = _parse_pep440_parts(ver_str)
            if parsed is None:
                continue
            key, is_pre = parsed
            if is_pre and not include_prerelease:
                continue
            has_valid_file = any(
                isinstance(f, dict) and not bool(f.get("yanked", False)) for f in files
            )
            if not has_valid_file:
                continue
            if best_key is None or key > best_key:
                best_key = key
                best_ver = _strip_single_v(ver_str)

    if best_ver is None and info:
        cand = info.get("version")
        if isinstance(cand, str) and not bool(info.get("yanked", False)):
            parsed = _parse_pep440_parts(cand)
            if parsed is not None and (include_prerelease or not parsed[1]):
                # Do not fall back to info.version if releases explicitly lists it as all-yanked.
                yanked_in_releases = False
                if isinstance(releases, dict) and cand in releases:
                    rel_files = releases.get(cand)
                    if isinstance(rel_files, list) and rel_files:
                        yanked_in_releases = not any(
                            isinstance(f, dict) and not bool(f.get("yanked", False))
                            for f in rel_files
                        )
                if not yanked_in_releases:
                    best_ver = _strip_single_v(cand)

    if best_ver is None:
        return None

    rel_url = (
        _sanitize_https_url(info.get("release_url"))
        or _sanitize_https_url(info.get("project_url"))
        or f"https://pypi.org/project/{PACKAGE_NAME}/{best_ver}/"
    )
    return best_ver, rel_url


def _parse_github_payload(data, *, include_prerelease: bool = False) -> tuple[str, str | None] | None:
    """Extract valid 3-part semver tag from GitHub Releases API JSON (rejects 2-part tags like `v3.2`)."""
    if not isinstance(data, dict):
        return None
    if data.get("draft") is not False:
        return None
    prerelease_flag = data.get("prerelease")
    if prerelease_flag is True and not include_prerelease:
        return None
    if not isinstance(prerelease_flag, bool):
        return None

    tag = data.get("tag_name")
    if not isinstance(tag, str) or not tag.isascii():
        return None
    if _GITHUB_SEMVER_TAG_RE.match(tag) is None:
        return None
    parsed = _parse_pep440_parts(tag)
    if parsed is None:
        return None
    if parsed[1] and not include_prerelease:
        return None

    clean_ver = _strip_single_v(tag)
    rel_url = _sanitize_https_url(data.get("html_url")) or GITHUB_RELEASES_URL
    return clean_ver, rel_url


def fetch_latest_version(
    *,
    url: str | None = None,
    timeout: float = ACTIVE_TIMEOUT_SECONDS,
    include_prerelease: bool = False,
    env=None,
) -> dict:
    """Fetch the latest available aniterm release version from PyPI (primary) or GitHub (fallback).

    Honors explicit `url` or `ANITERM_UPDATE_URL` override (auto-detecting PyPI or GitHub JSON
    and allowing `http://127.0.0.1` / `http://localhost` ONLY for explicit overrides).
    Never raises on network/validation failures; returns a structured result dict.
    """
    e = os.environ if env is None else env
    override_url = url if url is not None else (e.get("ANITERM_UPDATE_URL") or "").strip() or None
    deadline = time.monotonic() + max(0.05, float(timeout))
    now_ts = time.time()

    if override_url is not None:
        import urllib.parse

        try:
            parsed_override = urllib.parse.urlsplit(override_url)
            allow_local = (
                (parsed_override.scheme or "").lower() == "http"
                and (parsed_override.hostname or "").lower() in _LOCAL_TEST_HOSTS
            )
            data = _fetch_json(
                override_url,
                timeout=max(0.05, deadline - time.monotonic()),
                allow_local_http=allow_local,
            )
        except Exception as exc:
            return {
                "ok": False,
                "latest_version": None,
                "source": None,
                "release_url": None,
                "checked_at": now_ts,
                "error": _sanitize_error_text(str(exc) or exc.__class__.__name__) or exc.__class__.__name__,
            }

        if isinstance(data, dict) and ("releases" in data or "info" in data):
            parsed = _parse_pypi_payload(data, include_prerelease=include_prerelease)
            if parsed is not None:
                return {
                    "ok": True,
                    "latest_version": parsed[0],
                    "source": "pypi",
                    "release_url": parsed[1],
                    "checked_at": time.time(),
                    "error": None,
                }
            return {
                "ok": False,
                "latest_version": None,
                "source": "pypi",
                "release_url": None,
                "checked_at": time.time(),
                "error": "no eligible non-yanked release found in PyPI response",
            }

        if isinstance(data, dict) and "tag_name" in data:
            parsed = _parse_github_payload(data, include_prerelease=include_prerelease)
            if parsed is not None:
                return {
                    "ok": True,
                    "latest_version": parsed[0],
                    "source": "github",
                    "release_url": parsed[1],
                    "checked_at": time.time(),
                    "error": None,
                }
            return {
                "ok": False,
                "latest_version": None,
                "source": "github",
                "release_url": None,
                "checked_at": time.time(),
                "error": "no eligible 3-part semver release found in GitHub response",
            }

        return {
            "ok": False,
            "latest_version": None,
            "source": None,
            "release_url": None,
            "checked_at": time.time(),
            "error": "unrecognized update JSON payload",
        }

    # Standard production path: PyPI primary -> GitHub Releases fallback (strict HTTPS only).
    errors = []
    sources = (
        ("pypi", PYPI_JSON_URL, _parse_pypi_payload),
        ("github", GITHUB_LATEST_RELEASE_API, _parse_github_payload),
    )
    for src_name, src_url, parser_fn in sources:
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            errors.append(f"{src_name}: timed out")
            break
        try:
            data = _fetch_json(src_url, timeout=rem, allow_local_http=False)
            parsed = parser_fn(data, include_prerelease=include_prerelease)
            if parsed is not None:
                return {
                    "ok": True,
                    "latest_version": parsed[0],
                    "source": src_name,
                    "release_url": parsed[1],
                    "checked_at": time.time(),
                    "error": None,
                }
            errors.append(f"{src_name}: no eligible release")
        except Exception as exc:
            errors.append(
                _sanitize_error_text(f"{src_name}: {exc or exc.__class__.__name__}")
                or f"{src_name}: {exc.__class__.__name__}"
            )

    return {
        "ok": False,
        "latest_version": None,
        "source": None,
        "release_url": None,
        "checked_at": time.time(),
        "error": _sanitize_error_text("; ".join(errors) or "update check failed"),
    }


# --- 4. Atomic, symlink-safe cache ---


def update_cache_path(cache_root=None, *, env=None) -> Path:
    """Return the path to the update check cache file (`cache_dir() / "update_check.json"`)."""
    return _resolve_cache_dir(cache_root, env=env) / CACHE_FILENAME


def _sweep_stale_tmp_files(directory: Path, *, now: float | None = None) -> None:
    """Best-effort cleanup of stale `.update_check.*.tmp` files older than 5 minutes."""
    now_ts = time.time() if now is None else float(now)
    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name
                if not (name.startswith(".update_check.") and name.endswith(".tmp")):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode) and (now_ts - st.st_mtime) > STALE_TMP_AGE_SECONDS:
                        os.unlink(entry.path)
                except OSError:
                    continue
    except OSError:
        pass


def write_update_cache(record: dict, cache_root=None, *, env=None) -> bool:
    """Atomically and symlink-safely write `update_check.json` (0600 on POSIX).

    Swallows read-only filesystem / permission `OSError` and returns False on failure.
    """
    import secrets

    if not isinstance(record, dict):
        return False

    to_write = dict(record)
    to_write.setdefault("schema_version", CACHE_SCHEMA_VERSION)
    try:
        payload = (json.dumps(to_write, indent=2, sort_keys=True) + "\n").encode("utf-8")
    except (TypeError, ValueError):
        return False
    if len(payload) > CACHE_MAX_BYTES:
        return False

    target = update_cache_path(cache_root, env=env)
    tmp_path = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f".update_check.{secrets.token_hex(8)}.tmp"
        tmp_path = target.parent / tmp_name

        if os.name == "posix":
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(tmp_path, flags, 0o600)
        else:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(tmp_path, flags, 0o600)

        try:
            with os.fdopen(fd, "wb") as f:
                fd = -1
                f.write(payload)
                f.flush()
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

        os.replace(tmp_path, target)
        tmp_path = None
        _sweep_stale_tmp_files(target.parent)
        return True
    except OSError:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False


def read_update_cache(
    cache_root=None,
    *,
    current_version: str | None = None,
    now: float | None = None,
    env=None,
) -> dict | None:
    """Safely read and validate `update_check.json`, recomputing live `update_available`.

    Refuses symlinks (`O_NOFOLLOW` on POSIX), non-regular files, oversized files (`>16384` B),
    corrupt/wrong-schema payloads, invalid PEP 440 versions, and non-finite timestamps.
    Marks entries with future clock skew (`checked_at > now + 300`) as stale.
    """
    target = update_cache_path(cache_root, env=env)
    now_ts = time.time() if now is None else float(now)

    raw_bytes = None
    try:
        if os.name == "posix":
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(target, flags)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > CACHE_MAX_BYTES:
                    return None
                with os.fdopen(fd, "rb") as f:
                    fd = -1
                    raw_bytes = f.read(CACHE_MAX_BYTES + 1)
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        else:
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                return None
            if st.st_size <= 0 or st.st_size > CACHE_MAX_BYTES:
                return None
            with open(target, "rb") as f:
                raw_bytes = f.read(CACHE_MAX_BYTES + 1)
    except OSError:
        return None

    if not raw_bytes or len(raw_bytes) > CACHE_MAX_BYTES:
        return None

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    schema_ver = data.get("schema_version")
    if type(schema_ver) is not int or schema_ver != CACHE_SCHEMA_VERSION:
        return None

    checked_at = data.get("checked_at")
    if not _is_finite_number(checked_at) or float(checked_at) < 0:
        return None
    checked_at_f = float(checked_at)

    latest = data.get("latest_version")
    if latest is not None:
        if not isinstance(latest, str) or parse_version(latest) is None:
            return None
        latest = _strip_single_v(latest)

    ttl_raw = data.get("ttl_seconds")
    if ttl_raw is not None and _is_finite_number(ttl_raw) and 0 < float(ttl_raw) <= 7 * 86400:
        ttl_f = float(ttl_raw)
    elif data.get("last_error"):
        ttl_f = float(ERROR_BACKOFF_SECONDS)
    else:
        ttl_f = float(UPDATE_CHECK_TTL_SECONDS)

    clock_skew = checked_at_f > (now_ts + CACHE_CLOCK_SKEW_SECONDS)
    stale = clock_skew or ((now_ts - checked_at_f) >= ttl_f)

    source = data.get("source")
    if source is not None and not _is_safe_ascii_text(source, max_len=32):
        source = None

    release_url = _sanitize_https_url(data.get("release_url"))

    last_error = data.get("last_error")
    if last_error is not None and not _is_safe_ascii_text(last_error, max_len=256):
        last_error = None

    live_current = get_current_version() if current_version is None else current_version
    update_available = bool(latest is not None and is_newer(latest, live_current))

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "checked_at": checked_at_f,
        "ttl_seconds": ttl_f,
        "stale": bool(stale),
        "latest_version": latest,
        "current_version": live_current,
        "update_available": update_available,
        "source": source,
        "release_url": release_url,
        "last_error": last_error,
    }


# --- 5. Centralized opt-out gate & passive non-blocking refresh ---


def should_skip_passive_check(
    *,
    env=None,
    stdin_tty: bool | None = None,
    stdout_tty: bool | None = None,
    stderr_tty: bool | None = None,
    cfg: dict | None = None,
) -> tuple[bool, str]:
    """Centralized opt-out gate for passive background update checks and notices."""
    e = os.environ if env is None else env

    if _env_truthy(e, "ANITERM_OFFLINE"):
        return True, "ANITERM_OFFLINE"
    if _env_truthy(e, "ANITERM_NO_UPDATE_CHECK"):
        return True, "ANITERM_NO_UPDATE_CHECK"
    if _env_truthy(e, "NO_UPDATE_NOTIFIER"):
        return True, "NO_UPDATE_NOTIFIER"
    for ci_var in _CI_ENV_VARS:
        if _env_truthy(e, ci_var):
            return True, ci_var

    if isinstance(cfg, dict) and cfg.get("check_updates") is False:
        return True, "config:check_updates=false"

    in_tty = _is_tty(sys.stdin) if stdin_tty is None else bool(stdin_tty)
    out_tty = _is_tty(sys.stdout) if stdout_tty is None else bool(stdout_tty)
    err_tty = _is_tty(sys.stderr) if stderr_tty is None else bool(stderr_tty)
    if not (in_tty and out_tty and err_tty):
        return True, "non-tty"

    return False, ""


def _spawn_background_refresh(
    *,
    cache_root=None,
    env=None,
    prev_cache: dict | None = None,
    timeout: float = PASSIVE_TIMEOUT_SECONDS,
) -> bool:
    """Spawn a single-flight daemon thread to refresh `update_check.json`. Never auto-installs."""
    import threading

    if _REFRESH_STATE["lock"] is None:
        _REFRESH_STATE["lock"] = threading.Lock()
    lock = _REFRESH_STATE["lock"]
    cache_key = str(update_cache_path(cache_root, env=env))

    with lock:
        if cache_key in _REFRESH_STATE["active"]:
            return False
        _REFRESH_STATE["active"].add(cache_key)

    e = os.environ if env is None else env
    env_snapshot = {
        k: e[k]
        for k in ("ANITERM_UPDATE_URL", "ANITERM_CACHE_DIR", "XDG_CACHE_HOME")
        if k in e
    }
    prev_latest = prev_cache.get("latest_version") if isinstance(prev_cache, dict) else None
    prev_source = prev_cache.get("source") if isinstance(prev_cache, dict) else None
    prev_url = prev_cache.get("release_url") if isinstance(prev_cache, dict) else None

    def _worker():
        try:
            res = fetch_latest_version(timeout=timeout, env=env_snapshot)
            if res.get("ok") and res.get("latest_version"):
                record = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "checked_at": res["checked_at"],
                    "ttl_seconds": UPDATE_CHECK_TTL_SECONDS,
                    "latest_version": res["latest_version"],
                    "source": res.get("source"),
                    "release_url": res.get("release_url"),
                    "last_error": None,
                }
            else:
                # 1h error backoff preserving previous known latest_version.
                err_msg = _sanitize_error_text(res.get("error") or "fetch failed", max_len=240)
                record = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "checked_at": res.get("checked_at", time.time()),
                    "ttl_seconds": ERROR_BACKOFF_SECONDS,
                    "latest_version": prev_latest,
                    "source": prev_source,
                    "release_url": prev_url,
                    "last_error": err_msg,
                }
            write_update_cache(record, cache_root=cache_root, env=env_snapshot)
        except Exception:
            pass
        finally:
            with lock:
                _REFRESH_STATE["active"].discard(cache_key)

    t = threading.Thread(target=_worker, name="aniterm-update-check", daemon=True)
    t.start()
    return True


def get_update_notice(
    *,
    cache_root=None,
    current_version: str | None = None,
    start_refresh: bool = True,
    env=None,
    cfg: dict | None = None,
    stdin_tty: bool | None = None,
    stdout_tty: bool | None = None,
    stderr_tty: bool | None = None,
) -> dict | None:
    """Read local update cache (<0.2 ms) and optionally trigger a non-blocking refresh.

    Returns a notice dict when a newer version is cached (relative to `current_version`),
    or None if skipped, up to date, or no cache exists yet. NEVER blocks on network I/O
    and NEVER auto-installs in the background.
    """
    if cfg is None:
        try:
            from .config import load_config

            cfg = load_config()
        except Exception:
            cfg = None

    skip, _ = should_skip_passive_check(
        env=env,
        stdin_tty=stdin_tty,
        stdout_tty=stdout_tty,
        stderr_tty=stderr_tty,
        cfg=cfg,
    )
    if skip:
        return None

    cached = read_update_cache(
        cache_root=cache_root,
        current_version=current_version,
        env=env,
    )
    if (cached is None or cached.get("stale")) and start_refresh:
        _spawn_background_refresh(
            cache_root=cache_root,
            env=env,
            prev_cache=cached,
            timeout=PASSIVE_TIMEOUT_SECONDS,
        )

    if cached is None or not cached.get("update_available"):
        return None

    cur = cached["current_version"]
    latest = cached["latest_version"]
    return {
        "current_version": cur,
        "latest_version": latest,
        "source": cached.get("source"),
        "release_url": cached.get("release_url"),
        "command": "aniterm update",
        "message": f"Update available: v{cur} -> v{latest}  (run `aniterm update`)",
    }


def format_update_notice(notice: dict | None, *, color_mode: str = "auto", stream=None) -> str:
    """Format a single-line passive update notice for interactive CLI views."""
    if not isinstance(notice, dict):
        return ""
    cur = notice.get("current_version")
    latest = notice.get("latest_version")
    if not (cur and latest):
        return ""
    from aniterm.ui import Style, use_color

    st = Style(use_color(color_mode, stream if stream is not None else sys.stderr))
    arrow = "→" if st.enabled else "->"
    cmd = notice.get("command") or "aniterm update"
    return (
        f"{st.yellow('Update available:')} "
        f"{st.dim(f'v{cur}')} {arrow} {st.green(f'v{latest}')}  "
        f"{st.dim(f'(run `{cmd}`)')}"
    )


# --- 6. 7-step Python install-method detection & safe perform_upgrade ---


def _safe_dist(package_name: str):
    import importlib.metadata

    try:
        return importlib.metadata.distribution(package_name)
    except Exception:
        return None


def _dist_direct_url(dist) -> dict | None:
    if dist is None:
        return None
    try:
        raw = dist.read_text("direct_url.json")
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _dist_installer(dist) -> str:
    if dist is None:
        return ""
    try:
        raw = dist.read_text("INSTALLER")
    except Exception:
        return ""
    return (raw or "").strip().lower()


_PYPROJECT_ANITERM_RE = re.compile(r"""(?m)^\s*name\s*=\s*['"]aniterm(?:-cli)?['"]""")
_VERSION_SPEC_OPS = ("==", "<=", ">=", "!=", "~=", "<", ">")
_WINDOWS_SCRIPT_NAMES = frozenset(
    {
        "aniterm",
        "aniterm-cli",
        "aniterm-mpv",
        "aniterm-weights",
        "aniterm-script.py",
        "aniterm-script.pyw",
    }
)


def _basename_cross_platform(p: str) -> str:
    return p.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _has_version_constraint(spec: str) -> bool:
    return any(op in spec for op in _VERSION_SPEC_OPS)


def _has_git_checkout_ancestor(pkg_path: Path, max_depth: int = 2) -> bool:
    try:
        resolved = pkg_path.resolve()
    except OSError:
        resolved = pkg_path
    parts_lower = {p.lower() for p in resolved.parts}
    if "site-packages" in parts_lower or "dist-packages" in parts_lower:
        return False
    cur = resolved if resolved.is_dir() else resolved.parent
    for _ in range(max_depth):
        try:
            pyproject = cur / "pyproject.toml"
            if (cur / ".git").exists() and pyproject.is_file():
                with open(pyproject, "r", encoding="utf-8", errors="ignore") as f:
                    head = f.read(4096)
                if _PYPROJECT_ANITERM_RE.search(head):
                    return True
        except OSError:
            pass
        if cur.parent == cur:
            break
        cur = cur.parent
    return False


def _read_uv_receipt(receipt_path: Path, default_name: str) -> tuple[str, bool]:
    """Return `(tool_name, is_pinned)` from a uv tool `uv-receipt.toml`."""
    import tomllib

    try:
        data = tomllib.loads(receipt_path.read_text(encoding="utf-8"))
        reqs = data.get("tool", {}).get("requirements") if isinstance(data, dict) else None
        if isinstance(reqs, list) and reqs:
            selected = reqs[0]
            norm_default = re.sub(r"[-_.]+", "-", default_name).lower()
            for entry in reqs:
                ename = None
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    ename = entry["name"]
                elif isinstance(entry, str):
                    ename = re.split(r"[=<>!~;\[ ]", entry, maxsplit=1)[0].strip()
                if ename and re.sub(r"[-_.]+", "-", ename).lower() == norm_default:
                    selected = entry
                    break

            cand = None
            pinned = False
            if isinstance(selected, dict):
                cand = selected.get("name")
                spec = selected.get("specifier")
                if isinstance(spec, str) and spec.strip():
                    pinned = True
            elif isinstance(selected, str):
                cand = re.split(r"[=<>!~;\[ ]", selected, maxsplit=1)[0].strip()
                rest = selected[len(cand) :].strip()
                if rest and _has_version_constraint(rest):
                    pinned = True

            if isinstance(cand, str) and _SAFE_PKG_NAME_RE.match(cand):
                return cand, pinned
            return default_name, pinned
    except Exception:
        pass
    return default_name, False


def _read_uv_receipt_tool_name(receipt_path: Path, default_name: str) -> str:
    return _read_uv_receipt(receipt_path, default_name)[0]


def _read_pipx_metadata(meta_path: Path, default_name: str) -> tuple[str, bool]:
    """Return `(pipx_pkg, is_pinned)` from `pipx_metadata.json`."""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            main_pkg = data.get("main_package")
            if isinstance(main_pkg, dict):
                pkg_name = main_pkg.get("package")
                chosen = (
                    pkg_name
                    if isinstance(pkg_name, str) and _SAFE_PKG_NAME_RE.match(pkg_name)
                    else default_name
                )
                pkg_or_url = main_pkg.get("package_or_url")
                pinned = isinstance(pkg_or_url, str) and _has_version_constraint(pkg_or_url)
                return chosen, pinned
    except Exception:
        pass
    return default_name, False


def _is_ephemeral_cache_prefix(prefix_path: Path) -> bool:
    parts = [p.lower() for p in prefix_path.parts]
    joined = "/".join(parts)
    # uvx / `uv tool run` ephemeral cache buckets (without uv-receipt.toml).
    if "uv" in parts and any(
        marker in joined
        for marker in (
            "/archive-v",
            "/environments-v",
            "/uv/cache/",
            "/uv/ephemeral",
        )
    ):
        return True
    # `pipx run` ephemeral cache buckets (without pipx_metadata.json), including macOS ~/Library/Caches/pipx.
    if "pipx" in parts and any(tok in parts for tok in (".cache", "cache", "caches")):
        return True
    return False


def _is_externally_managed(prefix_path: Path, *, custom_prefix: bool = False) -> bool:
    import sysconfig

    candidates = [
        prefix_path / "EXTERNALLY-MANAGED",
        prefix_path / "Lib" / "EXTERNALLY-MANAGED",
        prefix_path
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "EXTERNALLY-MANAGED",
    ]
    if not custom_prefix:
        try:
            stdlib = sysconfig.get_path("stdlib")
            if stdlib:
                candidates.insert(0, Path(stdlib) / "EXTERNALLY-MANAGED")
        except Exception:
            pass
    for cand in candidates:
        try:
            if cand.is_file():
                return True
        except OSError:
            continue
    return False


def _is_homebrew_path(path: Path) -> bool:
    s = str(path).lower().replace("\\", "/")
    return any(tok in s for tok in ("/homebrew/", "/cellar/", "/linuxbrew/", "/opt/homebrew/"))


def _is_windows_exe_invocation(argv0: str | None = None) -> bool:
    orig_argv = list(getattr(sys, "orig_argv", None) or ()) if argv0 is None else []
    raw = (sys.argv[0] if sys.argv else "") if argv0 is None else argv0
    raw_str = str(raw or "")
    name = _basename_cross_platform(raw_str).lower() if raw_str else ""

    # Invoked via `python -m aniterm ...` -> safe for in-place upgrade (no locked aniterm.exe shim).
    if name == "__main__.py" or (argv0 is None and "-m" in orig_argv):
        return False

    if name:
        if name.endswith(".exe") and "aniterm" in name:
            return True
        if name in _WINDOWS_SCRIPT_NAMES:
            return True
        if not name.endswith((".py", ".pyw")):
            try:
                if Path(f"{raw_str}.exe").is_file():
                    return True
            except OSError:
                pass

    if argv0 is None:
        for tok in orig_argv:
            tok_name = _basename_cross_platform(str(tok or "")).lower()
            if tok_name.endswith(".exe") and "aniterm" in tok_name:
                return True

    return False


def _apply_windows_safety(info: dict, *, platform: str, argv0: str | None) -> dict:
    """On Windows, refuse locked-`.exe` self-overwrite and never generate `.bat`/`.cmd` wrappers."""
    if platform != "win32":
        return info
    if not info.get("can_upgrade"):
        return info
    if info.get("method") in ("uv-tool", "pipx") or _is_windows_exe_invocation(argv0):
        info["can_upgrade"] = False
        info["windows_locked"] = True
        info["command"] = None
        info["reason"] = (
            "Windows locks running .exe shims during in-place self-upgrade. "
            "Run the command below in a fresh prompt to finish upgrading."
        )
    return info


def detect_install_method(
    *,
    package_name: str = PACKAGE_NAME,
    target: str | None = None,
    include_prerelease: bool = False,
    prefix: str | Path | None = None,
    base_prefix: str | Path | None = None,
    executable: str | Path | None = None,
    argv0: str | None = None,
    platform: str | None = None,
    dist=None,
    pkg_file: str | Path | None = None,
    which=None,
    has_pip: bool | None = None,
    user_site: str | Path | None = None,
) -> dict:
    """Detect how aniterm was installed using 7-step ordered precedence.

    Precedence:
      1) Editable / VCS / Git checkout -> refuse overwrite (`git pull --ff-only`)
      2) `uv tool` (`uv-receipt.toml`) -> `uv tool upgrade` / `uv tool install --upgrade <tool>==<target>`
      3) `pipx` (`pipx_metadata.json`) -> `pipx upgrade` / `pipx install --force <pkg>==<target>`
      4) `uvx` / `pipx run` ephemeral cache -> refuse in-place
      5) Virtualenv (`uv pip` or `pip`)
      6) `pip --user` (checks PEP 668 `EXTERNALLY-MANAGED` first)
      7) System / Homebrew / unknown (checks PEP 668 & writability)
    """
    import importlib.util
    import shutil
    import site

    if target is not None and validate_target_version(target) is None:
        raise ValueError(f"invalid target version: {target!r}")
    if not _SAFE_PKG_NAME_RE.match(package_name):
        raise ValueError(f"invalid package name: {package_name!r}")

    plat = sys.platform if platform is None else platform
    custom_prefix = prefix is not None
    prefix_path = Path(sys.prefix if prefix is None else prefix)
    base_prefix_path = Path(sys.base_prefix if base_prefix is None else base_prefix)
    exe_path = Path(sys.executable if executable is None else executable)
    pkg_path = Path(__file__ if pkg_file is None else pkg_file)
    try:
        pkg_resolved = pkg_path.resolve()
    except OSError:
        pkg_resolved = pkg_path

    which_fn = shutil.which if which is None else which
    dist_obj = _safe_dist(package_name) if dist is None else dist
    pkg_spec = f"{package_name}=={target}" if target else package_name

    def _pip_available() -> bool:
        if has_pip is not None:
            return bool(has_pip)
        try:
            return importlib.util.find_spec("pip") is not None
        except Exception:
            return False

    def _result(
        method: str,
        *,
        can_upgrade: bool,
        command: list[str] | None,
        display_command: str,
        reason: str = "",
        pkg: str = package_name,
        externally_managed: bool = False,
    ) -> dict:
        info = {
            "method": method,
            "can_upgrade": bool(can_upgrade),
            "command": command,
            "display_command": display_command,
            "reason": reason,
            "package_name": pkg,
            "prefix": str(prefix_path),
            "executable": str(exe_path),
            "externally_managed": bool(externally_managed),
            "windows_locked": False,
        }
        return _apply_windows_safety(info, platform=plat, argv0=argv0)

    # 1) Editable / VCS / Git checkout.
    direct_url = _dist_direct_url(dist_obj)
    if direct_url is not None:
        dir_info = direct_url.get("dir_info")
        if (isinstance(dir_info, dict) and dir_info.get("editable") is True) or (
            "vcs_info" in direct_url
        ):
            return _result(
                "editable",
                can_upgrade=False,
                command=None,
                display_command="git pull --ff-only",
                reason="Editable or VCS install detected; update via git instead of overwriting.",
            )
    if _has_git_checkout_ancestor(pkg_resolved):
        return _result(
            "editable",
            can_upgrade=False,
            command=None,
            display_command="git pull --ff-only",
            reason="Running from a local git checkout; update via git instead of overwriting.",
        )

    # 2) `uv tool`.
    uv_receipt = prefix_path / "uv-receipt.toml"
    if uv_receipt.is_file():
        tool_name, uv_pinned = _read_uv_receipt(uv_receipt, package_name)
        uv_bin = which_fn("uv")
        if target:
            base_cmd = ["uv", "tool", "install", "--upgrade"]
            if include_prerelease:
                base_cmd.append("--prerelease=allow")
            base_cmd.append(f"{tool_name}=={target}")
        elif uv_pinned:
            # Receipt contains a version pin (e.g. specifier = "==0.6.1"): use `install --upgrade`
            # with the unpinned tool name so the old pin is cleared instead of wedging `upgrade`.
            base_cmd = ["uv", "tool", "install", "--upgrade"]
            if include_prerelease:
                base_cmd.append("--prerelease=allow")
            base_cmd.append(tool_name)
        else:
            base_cmd = ["uv", "tool", "upgrade"]
            if include_prerelease:
                base_cmd.append("--prerelease=allow")
            base_cmd.append(tool_name)
        display_cmd = _shell_join(base_cmd)
        if not uv_bin:
            return _result(
                "uv-tool",
                can_upgrade=False,
                command=None,
                display_command=display_cmd,
                reason="`uv` executable was not found in PATH.",
                pkg=tool_name,
            )
        return _result(
            "uv-tool",
            can_upgrade=True,
            command=[uv_bin, *base_cmd[1:]],
            display_command=display_cmd,
            pkg=tool_name,
        )

    # 3) `pipx`.
    pipx_meta = prefix_path / "pipx_metadata.json"
    if pipx_meta.is_file():
        default_pipx_pkg = prefix_path.name if _SAFE_PKG_NAME_RE.match(prefix_path.name) else package_name
        pipx_pkg, pipx_pinned = _read_pipx_metadata(pipx_meta, default_pipx_pkg)
        pipx_bin = which_fn("pipx")
        if target:
            base_cmd = ["pipx", "install", "--force"]
            if include_prerelease:
                base_cmd.append("--pip-args=--pre")
            base_cmd.append(f"{pipx_pkg}=={target}")
        elif pipx_pinned:
            # `main_package.package_or_url` has a version pin: reinstall unpinned with `--force`
            # so the old pin is cleared instead of wedging `pipx upgrade`.
            base_cmd = ["pipx", "install", "--force"]
            if include_prerelease:
                base_cmd.append("--pip-args=--pre")
            base_cmd.append(pipx_pkg)
        else:
            base_cmd = ["pipx", "upgrade"]
            if include_prerelease:
                base_cmd.append("--pip-args=--pre")
            base_cmd.append(pipx_pkg)
        display_cmd = _shell_join(base_cmd)
        if not pipx_bin:
            return _result(
                "pipx",
                can_upgrade=False,
                command=None,
                display_command=display_cmd,
                reason="`pipx` executable was not found in PATH.",
                pkg=pipx_pkg,
            )
        return _result(
            "pipx",
            can_upgrade=True,
            command=[pipx_bin, *base_cmd[1:]],
            display_command=display_cmd,
            pkg=pipx_pkg,
        )

    # 4) `uvx` / `pipx run` ephemeral cache environment.
    if _is_ephemeral_cache_prefix(prefix_path):
        hint = f"uvx --refresh {package_name}  # or: uv tool install {package_name}"
        return _result(
            "ephemeral",
            can_upgrade=False,
            command=None,
            display_command=hint,
            reason="Running from an ephemeral uvx/pipx environment; cannot upgrade in-place.",
        )

    # 5) Virtualenv (`uv pip` or `pip`).
    in_venv = (
        prefix_path != base_prefix_path
        or (prefix_path / "pyvenv.cfg").is_file()
        or hasattr(sys, "real_prefix")
    )
    if in_venv:
        installer = _dist_installer(dist_obj)
        uv_bin = which_fn("uv")
        if installer == "uv" and uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", str(exe_path), "--upgrade"]
            if include_prerelease:
                cmd.append("--prerelease=allow")
            cmd.append(pkg_spec)
            disp = _shell_join(["uv", *cmd[1:]])
            return _result("uv-pip", can_upgrade=True, command=cmd, display_command=disp)
        if _pip_available():
            cmd = [str(exe_path), "-m", "pip", "install", "--upgrade"]
            if include_prerelease:
                cmd.append("--pre")
            cmd.append(pkg_spec)
            return _result(
                "pip-venv",
                can_upgrade=True,
                command=cmd,
                display_command=_shell_join(cmd),
            )
        if uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", str(exe_path), "--upgrade"]
            if include_prerelease:
                cmd.append("--prerelease=allow")
            cmd.append(pkg_spec)
            disp = _shell_join(["uv", *cmd[1:]])
            return _result("uv-pip", can_upgrade=True, command=cmd, display_command=disp)
        return _result(
            "pip-venv",
            can_upgrade=False,
            command=None,
            display_command=_shell_join(["uv", "pip", "install", "--python", str(exe_path), "--upgrade", pkg_spec]),
            reason="Neither `pip` nor `uv` is available for this virtual environment.",
        )

    # 6) `pip --user` (check PEP 668 EXTERNALLY-MANAGED first!).
    ext_managed = _is_externally_managed(prefix_path, custom_prefix=custom_prefix)
    try:
        user_site_raw = site.getusersitepackages() if user_site is None else user_site
        user_site_path = Path(user_site_raw).resolve() if user_site_raw else None
    except Exception:
        user_site_path = None

    in_user_site = False
    if user_site_path is not None:
        try:
            in_user_site = pkg_resolved.is_relative_to(user_site_path)
        except Exception:
            in_user_site = False

    if in_user_site:
        if ext_managed:
            return _result(
                "pip-user",
                can_upgrade=False,
                command=None,
                display_command=f"uv tool install {package_name}",
                reason="Python environment is externally managed (PEP 668 EXTERNALLY-MANAGED).",
                externally_managed=True,
            )
        if _pip_available():
            cmd = [str(exe_path), "-m", "pip", "install", "--user", "--upgrade"]
            if include_prerelease:
                cmd.append("--pre")
            cmd.append(pkg_spec)
            return _result(
                "pip-user",
                can_upgrade=True,
                command=cmd,
                display_command=_shell_join(cmd),
            )
        return _result(
            "pip-user",
            can_upgrade=False,
            command=None,
            display_command=_shell_join([str(exe_path), "-m", "pip", "install", "--user", "--upgrade", pkg_spec]),
            reason="`pip` is not available in this Python environment.",
        )

    # 7) System / Homebrew / unknown.
    if ext_managed or _is_homebrew_path(prefix_path) or _is_homebrew_path(pkg_resolved):
        reason = (
            "Python environment is externally managed (PEP 668 EXTERNALLY-MANAGED)."
            if ext_managed
            else "Managed Homebrew/system Python detected; refusing in-place overwrite."
        )
        return _result(
            "system",
            can_upgrade=False,
            command=None,
            display_command=f"uv tool install {package_name}",
            reason=reason,
            externally_managed=ext_managed,
        )

    writable = False
    try:
        target_dir = pkg_resolved.parent if pkg_resolved.exists() else prefix_path
        writable = os.access(target_dir, os.W_OK)
    except OSError:
        writable = False

    if writable and _pip_available():
        cmd = [str(exe_path), "-m", "pip", "install", "--upgrade"]
        if include_prerelease:
            cmd.append("--pre")
        cmd.append(pkg_spec)
        return _result(
            "system",
            can_upgrade=True,
            command=cmd,
            display_command=_shell_join(cmd),
        )

    if not writable:
        disp = _shell_join([str(exe_path), "-m", "pip", "install", "--user", "--upgrade", pkg_spec])
        return _result(
            "system",
            can_upgrade=False,
            command=None,
            display_command=disp,
            reason="System install directory is not writable without elevated privileges.",
        )

    return _result(
        "unknown",
        can_upgrade=False,
        command=None,
        display_command=f"uv tool install {package_name}",
        reason="Could not determine a safe in-place upgrade method.",
    )


def verify_installed_version(
    *,
    executable: str | Path | None = None,
    package_name: str = PACKAGE_NAME,
    runner=None,
    timeout: float = 15.0,
) -> str | None:
    """Verify the installed package version on disk in a fresh subprocess."""
    import subprocess

    exe = str(sys.executable if executable is None else executable)
    run_fn = subprocess.run if runner is None else runner
    probe_code = f"import importlib.metadata; print(importlib.metadata.version({package_name!r}))"
    try:
        proc = run_fn(
            [exe, "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception:
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    out = (getattr(proc, "stdout", "") or "").strip()
    if not out:
        return None
    line = out.splitlines()[-1].strip()
    if parse_version(line) is None:
        return None
    return _strip_single_v(line)


def perform_upgrade(
    install_info: dict,
    *,
    current_version: str | None = None,
    target_version: str | None = None,
    expected_version: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    cache_root=None,
    env=None,
    runner=None,
    verify_fn=None,
) -> dict:
    """Execute a detected safe upgrade command, verify on-disk version, and refresh cache.

    Never invokes a shell (`shell=False`). Never generates `.bat`/`.cmd` wrappers on Windows.
    """
    import subprocess

    cur = get_current_version() if current_version is None else current_version
    cmd = install_info.get("command")
    display_cmd = install_info.get("display_command") or (_shell_join(cmd) if cmd else "")
    method = install_info.get("method") or "unknown"

    if dry_run:
        return {
            "ok": True,
            "status": "dry_run",
            "method": method,
            "old_version": cur,
            "new_version": expected_version or target_version,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": bool(install_info.get("windows_locked")),
            "message": f"Would run: {display_cmd}" if display_cmd else install_info.get("reason", ""),
        }

    if install_info.get("windows_locked"):
        return {
            "ok": True,
            "status": "manual_required",
            "method": method,
            "old_version": cur,
            "new_version": None,
            "command": None,
            "display_command": display_cmd,
            "windows_locked": True,
            "message": "Run that command in a fresh prompt to finish upgrading.",
        }

    if not install_info.get("can_upgrade") or not cmd:
        return {
            "ok": False,
            "status": "refused",
            "method": method,
            "old_version": cur,
            "new_version": None,
            "command": None,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": install_info.get("reason") or "Automatic upgrade is not supported for this install.",
        }

    run_fn = subprocess.run if runner is None else runner
    try:
        proc = run_fn(cmd, check=False)
    except OSError as exc:
        return {
            "ok": False,
            "status": "exec_error",
            "method": method,
            "old_version": cur,
            "new_version": None,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": f"Failed to run upgrade command: {exc}",
        }

    rc = int(getattr(proc, "returncode", 1))
    if rc != 0:
        return {
            "ok": False,
            "status": "failed",
            "returncode": rc,
            "method": method,
            "old_version": cur,
            "new_version": None,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": f"Upgrade command exited with status {rc}.",
        }

    # Post-upgrade on-disk verification so stale no-ops never falsely claim "Updated!".
    if verify_fn is not None:
        verified = verify_fn()
    else:
        verified = verify_installed_version(
            executable=install_info.get("executable"),
            package_name=install_info.get("package_name") or PACKAGE_NAME,
        )

    if verified is None:
        return {
            "ok": False,
            "status": "unverified",
            "method": method,
            "old_version": cur,
            "new_version": None,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": "Upgrade command succeeded, but the installed version on disk could not be verified.",
        }

    # Refresh cache with verified state.
    latest_for_cache = expected_version or target_version or verified
    if parse_version(verified) and parse_version(latest_for_cache):
        if parse_version(verified) > parse_version(latest_for_cache):
            latest_for_cache = verified
    write_update_cache(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "checked_at": time.time(),
            "ttl_seconds": UPDATE_CHECK_TTL_SECONDS,
            "latest_version": latest_for_cache,
            "source": "upgrade",
            "release_url": None,
            "last_error": None,
        },
        cache_root=cache_root,
        env=env,
    )

    if target_version is not None:
        if parse_version(verified) != parse_version(target_version):
            return {
                "ok": False,
                "status": "mismatch",
                "method": method,
                "old_version": cur,
                "new_version": verified,
                "command": cmd,
                "display_command": display_cmd,
                "windows_locked": False,
                "message": f"Expected v{target_version} on disk, but found v{verified}.",
            }
        return {
            "ok": True,
            "status": "updated",
            "method": method,
            "old_version": cur,
            "new_version": verified,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": f"Installed aniterm v{verified} (was v{cur}).",
        }

    if not force and parse_version(cur) is not None and parse_version(verified) <= parse_version(cur):
        return {
            "ok": False,
            "status": "unchanged",
            "method": method,
            "old_version": cur,
            "new_version": verified,
            "command": cmd,
            "display_command": display_cmd,
            "windows_locked": False,
            "message": f"Upgrade command completed, but installed version on disk is still v{verified}.",
        }

    return {
        "ok": True,
        "status": "updated",
        "method": method,
        "old_version": cur,
        "new_version": verified,
        "command": cmd,
        "display_command": display_cmd,
        "windows_locked": False,
        "message": f"Updated aniterm: v{cur} -> v{verified}",
    }


# --- 7. CLI (`aniterm update`) ---


def _build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="aniterm update",
        description="Check for newer aniterm releases and upgrade safely for your install method.",
    )
    p.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional exact version to install (e.g. 0.6.1)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Only check whether an update is available without installing",
    )
    p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show detected install method and planned upgrade command without executing",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Run upgrade even if already on the latest version",
    )
    p.add_argument(
        "--pre",
        action="store_true",
        help="Include pre-release versions (alpha, beta, rc, dev)",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Do not make network requests (use local cache only)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Override cache directory for update_check.json",
    )
    p.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="Color output mode (auto, always, never)",
    )
    return p


def _emit_json(obj: dict) -> None:
    from aniterm.ui import safe_print

    safe_print(json.dumps(obj, indent=2))


def main(argv=None) -> int:
    """Entry point for `aniterm update [target] [flags]`."""
    from aniterm.ui import Style, format_error, safe_print, use_color

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    color_mode = args.color
    st = Style(use_color(color_mode, sys.stdout))
    arrow = "→" if st.enabled else "->"
    current = get_current_version()
    offline = bool(args.offline or _env_truthy(os.environ, "ANITERM_OFFLINE"))

    # 1. Validate optional positional target version strictly before any action.
    target = None
    if args.target is not None:
        target = validate_target_version(args.target)
        if target is None:
            msg = f"Invalid target version: {args.target!r}"
            fix = "Pass a strict PEP 440 version starting with a digit, e.g. `aniterm update 0.6.1`."
            if args.json:
                _emit_json({"ok": False, "status": "invalid_target", "error": msg})
            else:
                safe_print(format_error(msg, fix=fix, color_mode=color_mode), file=sys.stderr)
            return 2

    # 2. Detect install method early so both --check and --dry-run report it.
    install_info = detect_install_method(
        target=target,
        include_prerelease=bool(args.pre or (target is not None and is_prerelease(target))),
    )
    install_method = install_info["method"]

    # 3. Determine target/latest version.
    latest = target
    source = "target" if target is not None else None
    release_url = None
    fetch_err = None

    if target is None:
        if offline:
            cached = read_update_cache(cache_root=args.cache_dir, current_version=current)
            if cached is not None:
                latest = cached.get("latest_version")
                source = cached.get("source") or "cache"
                release_url = cached.get("release_url")
            else:
                fetch_err = "offline mode enabled and no cached update info exists"
        else:
            prev_cache = read_update_cache(cache_root=args.cache_dir, current_version=current)
            res = fetch_latest_version(
                timeout=ACTIVE_TIMEOUT_SECONDS,
                include_prerelease=bool(args.pre),
            )
            if res.get("ok") and res.get("latest_version"):
                latest = res["latest_version"]
                source = res.get("source")
                release_url = res.get("release_url")
                write_update_cache(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "checked_at": res["checked_at"],
                        "ttl_seconds": UPDATE_CHECK_TTL_SECONDS,
                        "latest_version": latest,
                        "source": source,
                        "release_url": release_url,
                        "last_error": None,
                    },
                    cache_root=args.cache_dir,
                )
            else:
                fetch_err = _sanitize_error_text(res.get("error") or "failed to check for updates") or "failed to check for updates"
                write_update_cache(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "checked_at": res.get("checked_at", time.time()),
                        "ttl_seconds": ERROR_BACKOFF_SECONDS,
                        "latest_version": prev_cache.get("latest_version") if prev_cache else None,
                        "source": prev_cache.get("source") if prev_cache else None,
                        "release_url": prev_cache.get("release_url") if prev_cache else None,
                        "last_error": fetch_err,
                    },
                    cache_root=args.cache_dir,
                )

    update_available = bool(
        latest is not None
        and is_newer(latest, current, include_prerelease=bool(args.pre or target is not None))
    )

    # 4. Handle --check mode.
    if args.check:
        if fetch_err and not offline:
            safe_fetch_err = _sanitize_error_text(fetch_err) or "failed to check for updates"
            if args.json:
                _emit_json(
                    {
                        "ok": False,
                        "status": "check_failed",
                        "current_version": current,
                        "latest_version": None,
                        "update_available": False,
                        "install_method": install_info["method"],
                        "error": safe_fetch_err,
                    }
                )
            else:
                safe_print(
                    format_error(
                        f"Could not check for updates: {safe_fetch_err}",
                        fix="Check your network connection or try again later.",
                        color_mode=color_mode,
                    ),
                    file=sys.stderr,
                )
            return 1

        payload = {
            "ok": True,
            "status": "update_available" if update_available else "up_to_date",
            "current_version": current,
            "latest_version": latest,
            "update_available": update_available,
            "source": source,
            "release_url": release_url,
            "offline": offline,
            "install_method": install_info["method"],
            "can_upgrade": install_info["can_upgrade"],
            "display_command": install_info["display_command"],
        }
        if args.json:
            _emit_json(payload)
        else:
            if latest is None:
                safe_print(f"{st.warn()} Offline mode: no cached release info (current: {st.bold(f'v{current}')})")
            elif update_available:
                meta = f"(via {source}, install: {install_method})"
                safe_print(
                    f"{st.cyan('aniterm')} {st.dim(f'v{current}')} {arrow} {st.green(f'v{latest}')} "
                    f"{st.dim(meta)}"
                )
                safe_print(f"  Run {st.bold('aniterm update')} to upgrade.")
            else:
                meta = f"(latest: v{latest}, install: {install_method})"
                safe_print(
                    f"{st.ok()} aniterm {st.bold(f'v{current}')} is up to date "
                    f"{st.dim(meta)}"
                )
        return 0

    # 5. Handle --dry-run (allowed even offline so users can inspect the command).
    if args.dry_run:
        res = perform_upgrade(
            install_info,
            current_version=current,
            target_version=target,
            expected_version=latest,
            force=bool(args.force),
            dry_run=True,
            cache_root=args.cache_dir,
        )
        if args.json:
            _emit_json(res)
        else:
            ver_label = f"v{current} {arrow} v{latest}" if latest else f"v{current}"
            safe_print(f"{st.bold('aniterm update')} {st.dim(ver_label)}  {st.dim(f'[{install_method}]')}")
            if install_info.get("display_command"):
                safe_print(f"  Command: {st.cyan(install_info['display_command'])}")
            if install_info.get("reason"):
                safe_print(f"  Note:    {st.dim(install_info['reason'])}")
        return 0

    # 6. Bail cleanly if offline or network fetch failed when performing an actual upgrade.
    if offline:
        msg = "Cannot upgrade while offline mode is enabled."
        fix = "Unset ANITERM_OFFLINE / remove --offline, or pass --dry-run to view the command."
        if args.json:
            _emit_json({"ok": False, "status": "offline", "error": msg})
        else:
            safe_print(format_error(msg, fix=fix, color_mode=color_mode), file=sys.stderr)
        return 1

    if fetch_err:
        safe_fetch_err = _sanitize_error_text(fetch_err) or "failed to check for updates"
        if args.json:
            _emit_json({"ok": False, "status": "check_failed", "error": safe_fetch_err})
        else:
            safe_print(
                format_error(
                    f"Could not determine latest version: {safe_fetch_err}",
                    fix="Check your network connection or specify an explicit version (`aniterm update 0.6.1`).",
                    color_mode=color_mode,
                ),
                file=sys.stderr,
            )
        return 1

    # 7. Already up to date (unless --force or explicit target).
    if target is None and not update_available and not args.force:
        if args.json:
            _emit_json(
                {
                    "ok": True,
                    "status": "up_to_date",
                    "current_version": current,
                    "latest_version": latest,
                    "install_method": install_info["method"],
                }
            )
        else:
            safe_print(f"{st.ok()} aniterm {st.bold(f'v{current}')} is already up to date.")
        return 0

    # 8. Windows locked-.exe guidance (clean exit 0, no .bat/.cmd wrappers).
    if install_info.get("windows_locked"):
        res = perform_upgrade(
            install_info,
            current_version=current,
            target_version=target,
            expected_version=latest,
            force=bool(args.force),
            dry_run=False,
            cache_root=args.cache_dir,
        )
        if args.json:
            _emit_json(res)
        else:
            safe_print(
                f"{st.cyan('aniterm')} {st.dim(f'v{current}')} {arrow} {st.green(f'v{latest}')} "
                f"{st.dim(f'[{install_method}]')}"
            )
            safe_print(f"  {st.bold(install_info['display_command'])}")
            safe_print(f"  {st.dim('Run that command in a fresh prompt to finish upgrading.')}")
        return 0

    # 9. Non-upgradable install methods (editable, ephemeral, PEP 668, non-writable).
    if not install_info.get("can_upgrade"):
        reason = install_info.get("reason") or "Automatic upgrade is not available for this install method."
        disp = install_info.get("display_command")
        if args.json:
            _emit_json(
                {
                    "ok": False,
                    "status": "refused",
                    "current_version": current,
                    "latest_version": latest,
                    "install_method": install_info["method"],
                    "display_command": disp,
                    "error": reason,
                }
            )
        else:
            safe_print(
                format_error(
                    f"{reason} (install: {install_info['method']})",
                    fix=disp,
                    color_mode=color_mode,
                ),
                file=sys.stderr,
            )
        return 1

    # 10. Show summary & prompt in interactive TTY unless -y/--yes.
    if not args.json:
        safe_print(
            f"{st.cyan('aniterm')} {st.dim(f'v{current}')} {arrow} {st.green(f'v{latest}')} "
            f"{st.dim(f'[{install_method}]')}"
        )
        safe_print(f"  Command: {st.dim(install_info['display_command'])}")

    if not args.yes:
        if args.json or not (_is_tty(sys.stdin) and _is_tty(sys.stdout)):
            msg = "Confirmation required in non-interactive mode."
            fix = "Re-run with `-y` / `--yes` to proceed without prompting."
            if args.json:
                _emit_json({"ok": False, "status": "confirmation_required", "error": msg})
            else:
                safe_print(format_error(msg, fix=fix, color_mode=color_mode), file=sys.stderr)
            return 1
        try:
            reply = input("Proceed? [Y/n] ").strip().lower()
        except KeyboardInterrupt:
            safe_print("\nCancelled.", file=sys.stderr)
            return 130
        except EOFError:
            safe_print("Cancelled.", file=sys.stderr)
            return 1
        if reply not in ("", "y", "yes"):
            safe_print("Cancelled.")
            return 0

    # 11. Run upgrade & verify installed version on disk.
    res = perform_upgrade(
        install_info,
        current_version=current,
        target_version=target,
        expected_version=latest,
        force=bool(args.force),
        dry_run=False,
        cache_root=args.cache_dir,
    )

    if args.json:
        _emit_json(res)
    elif res.get("ok"):
        safe_print(f"{st.ok()} {res['message']}")
    else:
        safe_print(
            format_error(
                res.get("message") or "Upgrade failed.",
                fix=res.get("display_command") or None,
                color_mode=color_mode,
            ),
            file=sys.stderr,
        )

    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
