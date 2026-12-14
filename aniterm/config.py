"""Persistent user config (`~/.config/aniterm/config.toml`), quality presets, and watch-later history."""

import json
import os
from pathlib import Path
import re
import tempfile
import time
import tomllib
from urllib.parse import parse_qs, urlparse

from aniterm._constants import GLYPH_TIER_NAMES, PRESETS

_CACHE_HASH_TITLE_RE = re.compile(r"^[0-9a-f]{16}$", re.IGNORECASE)


def _is_placeholder_title(title) -> bool:
    """Return True if a title is blank or a 16-hex media cache filename hash."""
    t = str(title or "").strip()
    return (not t) or bool(_CACHE_HASH_TITLE_RE.fullmatch(t))


def config_path(override=None):
    if override is not None:
        return Path(override)
    env = os.environ.get("ANITERM_CONFIG")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "aniterm" / "config.toml"


def load_config(path=None):
    """Load and validate ~/.config/aniterm/config.toml (invalid values safely ignored, never crashing CLI)."""
    p = config_path(path)
    if not p.is_file():
        return {}
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
    except Exception:
        return {}

    clean = {}
    if isinstance(raw.get("net"), str):
        clean["net"] = raw["net"]
    if raw.get("preset") in PRESETS:
        clean["preset"] = raw["preset"]
    if raw.get("glyphs") in GLYPH_TIER_NAMES:
        clean["glyphs"] = raw["glyphs"]
    for bkey in ("audio", "perceptual", "hud", "mouse", "check_updates"):
        if isinstance(raw.get(bkey), bool):
            clean[bkey] = raw[bkey]
    for ikey, lo, hi in (("volume", 0, 150), ("tolerance", 0, 255), ("max_height", 144, 4320)):
        val = raw.get(ikey)
        if isinstance(val, int) and not isinstance(val, bool) and lo <= val <= hi:
            clean[ikey] = val
    for fkey in ("av_offset", "keep_bias", "lam"):
        val = raw.get(fkey)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            clean[fkey] = float(val)
    if isinstance(raw.get("cookies_from_browser"), str):
        clean["cookies_from_browser"] = raw["cookies_from_browser"]
    return clean


def history_path(cache_root=None):
    from aniterm.weights import cache_dir

    return cache_dir(cache_root) / "history.json"


def load_history(cache_root=None):
    p = history_path(cache_root)
    if not p.is_file():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _is_http_url(src: str) -> bool:
    low = str(src).strip().lower()
    return low.startswith(("http://", "https://"))


def _youtube_video_id(src: str) -> str | None:
    """Extract canonical 11-char-style YouTube video ID across watch/youtu.be/shorts/embed URLs."""
    s = str(src).strip()
    if not _is_http_url(s):
        return None
    try:
        parsed = urlparse(s)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    path_parts = [p for p in (parsed.path or "").split("/") if p]
    if host == "youtu.be" or host.endswith(".youtu.be"):
        return path_parts[0] if path_parts else None
    if host in ("youtube.com", "youtube-nocookie.com") or host.endswith((".youtube.com", ".youtube-nocookie.com")):
        qs = parse_qs(parsed.query)
        if qs.get("v") and qs["v"][0]:
            return qs["v"][0]
        if len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live", "v"):
            return path_parts[1]
    return None


def _history_match_key(source) -> tuple[str, str]:
    """Return a canonical deduplication/lookup key for local paths and YouTube/HTTP URLs."""
    src = str(source).strip()
    yt_id = _youtube_video_id(src)
    if yt_id:
        return ("yt", yt_id)
    if _is_http_url(src):
        return ("url", src)
    return ("path", src)


def save_watch_position(source, pos_s, duration_s=None, title="", cache_root=None, max_items=30):
    """Persist playback position for `aniterm -c` resume (clears entry if finished near EOF)."""
    src = str(source).strip()
    if not src or src in ("-", "pipe:0") or src.startswith("live:"):
        return
    src_key = _history_match_key(src)
    prev_title = ""
    entries = []
    for e in load_history(cache_root):
        if e.get("source") == src or _history_match_key(e.get("source", "")) == src_key:
            if not prev_title and not _is_placeholder_title(e.get("title")):
                prev_title = str(e.get("title")).strip()
        else:
            entries.append(e)
    eof_margin = min(8.0, max(1.0, 0.15 * float(duration_s))) if duration_s else 0.0
    finished = bool(duration_s and duration_s > 0.0 and pos_s >= float(duration_s) - eof_margin)
    if not finished and pos_s >= 2.0:
        resolved_title = str(title or "").strip()
        if _is_placeholder_title(resolved_title) and prev_title:
            resolved_title = prev_title
        if not resolved_title:
            resolved_title = src if _is_http_url(src) else Path(src).stem
        entries.insert(
            0,
            {
                "source": src,
                "title": resolved_title,
                "pos_s": round(float(pos_s), 2),
                "duration_s": round(float(duration_s), 2) if duration_s else None,
                "updated_at": int(time.time()),
            },
        )
    entries = entries[:max_items]
    p = history_path(cache_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=p.parent, prefix=".history.") as f:
            tmp = Path(f.name)
            json.dump(entries, f, indent=2)
        os.replace(tmp, p)
        tmp = None
    except Exception:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def get_resume_entry(source=None, cache_root=None):
    """Return latest history dict (local file OR YouTube/HTTP URL) or matching `source`, or None if empty."""
    entries = load_history(cache_root)
    if not entries:
        return None
    if source is None:
        return entries[0]
    src = str(source).strip()
    for e in entries:
        if e.get("source") == src:
            return e
    src_key = _history_match_key(src)
    for e in entries:
        if _history_match_key(e.get("source", "")) == src_key:
            return e
    return None
