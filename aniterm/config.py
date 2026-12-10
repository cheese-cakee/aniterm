"""Persistent user config (`~/.config/aniterm/config.toml`), quality presets, and watch-later history."""

import json
import os
from pathlib import Path
import tempfile
import time
import tomllib

from aniterm.weights import cache_dir

PRESETS = {
    "crisp": {"tolerance": 0, "perceptual": True, "keep_bias": 0.0, "description": "Maximum edge detail (zero diff snapping)"},
    "balanced": {"tolerance": 2, "perceptual": True, "keep_bias": 0.0, "description": "Default v3.2 balance of sharpness & stability"},
    "smooth": {"tolerance": 4, "perceptual": True, "keep_bias": 2.0, "description": "Extra steady & lower bandwidth (great for SSH/tmux)"},
}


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

    from aniterm.glyphs import GLYPH_TIER_NAMES

    clean = {}
    if isinstance(raw.get("net"), str):
        clean["net"] = raw["net"]
    if raw.get("preset") in PRESETS:
        clean["preset"] = raw["preset"]
    if raw.get("glyphs") in GLYPH_TIER_NAMES:
        clean["glyphs"] = raw["glyphs"]
    for bkey in ("audio", "perceptual", "hud", "mouse"):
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


def save_watch_position(source, pos_s, duration_s=None, title="", cache_root=None, max_items=30):
    """Persist playback position for `aniterm -c` resume (clears entry if finished near EOF)."""
    src = str(source)
    if not src or src in ("-", "pipe:0") or src.startswith("live:"):
        return
    entries = [e for e in load_history(cache_root) if e.get("source") != src]
    finished = bool(duration_s and duration_s > 20.0 and pos_s >= duration_s - 8.0)
    if not finished and pos_s >= 2.0:
        entries.insert(
            0,
            {
                "source": src,
                "title": title or Path(src).stem,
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
    """Return latest history dict (or matching `source`), or None if empty."""
    entries = load_history(cache_root)
    if not entries:
        return None
    if source is None:
        return entries[0]
    src = str(source)
    for e in entries:
        if e.get("source") == src:
            return e
    return None
