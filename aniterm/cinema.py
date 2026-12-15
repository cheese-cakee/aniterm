"""Always-Cinema-Quality launcher & enforcer (`288x81`, `Cascadia Mono 6pt`, 739 stock glyphs).

Ensures interactive playback (`aniterm demo`, `aniterm play`, `aniterm <video/url>`, `aniterm-mpv`)
always runs at full cinema sharpness instead of falling back to a blurry 10pt / low-glyph tab:

  1. If the active terminal is already cinema-ready (`>=160x45` and highest supported glyph tier —
     `full` 739 when Unicode-16 font is available, or `octants` 306 in Ghostty/Kitty when no U16
     font is installed), plays immediately in-place with zero relaunch overhead.
  2. Otherwise, automatically spawns a maximized 6pt pitch-black (`#000000`, 100% opacity, safe `"8, 2, 8, 2"` WT padding)
     Cinema Window via ranked host terminal launchers (`wt.exe` on Windows/WSL2 with an auto-installed
     JSON Fragment profile, or `kitty` / `ghostty` / `wezterm` / `alacritty` on macOS/Linux) using a
     shell-free JSON payload handshake (safe for spaces, brackets, `;`, URLs, and UTF-8 paths).
  3. Inside the spawned Cinema Window, verifies the settled window actually achieved cinema quality
     before starting playback, and refuses blurry fallback if no cinema launcher can run.
"""

import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

CINEMA_MIN_COLS = 160
CINEMA_MIN_ROWS = 45
CINEMA_FONT_SIZE = 6
# DPI-matched CPU Cinema font sizes: 7pt @ 96-DPI Win/Linux (9.33 DIPs -> ~52-56 rows at 1080p@150%)
# matches 9pt @ 72-DPI macOS (9.0 logical px -> ~64 rows), keeping CPU real-time and >= 45 rows.
CINEMA_CPU_FONT_SIZE = 7
CINEMA_MACOS_CPU_FONT_SIZE = 9
CINEMA_FONT_FACE = "Cascadia Mono"
# Safe Windows Terminal padding (`left, top, right, bottom` in px): avoids Windows 11 maximized
# DWM left-edge clipping of cols 0-1 while keeping ~314x81 cells (full 288x81 16:9 cinema fit).
CINEMA_WT_PADDING = "8, 2, 8, 2"

_FORWARD_ENV_EXACT = (
    "PATH",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "CUDA_VISIBLE_DEVICES",
    "NO_COLOR",
    "FORCE_COLOR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)
_FORWARD_ENV_PREFIXES = ("XDG_", "ANITERM_")
_FORWARD_ENV_SKIP = {"ANITERM_IN_CINEMA", "ANITERM_NO_RELAUNCH", "ANITERM_GLYPHS"}
_SCRUB_PARENT_TERM_ENV = (
    "TERM_PROGRAM",
    "TERM_PROGRAM_VERSION",
    "WT_SESSION",
    "WT_PROFILE_ID",
    "KITTY_WINDOW_ID",
    "GHOSTTY_RESOURCES_DIR",
    "WEZTERM_EXECUTABLE",
    "WEZTERM_PANE",
    "ALACRITTY_SOCKET",
    "ALACRITTY_WINDOW_ID",
    "VTE_VERSION",
    "TMUX",
    "STY",
    "ZELLIJ",
    "ZELLIJ_SESSION_NAME",
    "COLUMNS",
    "LINES",
    "ANITERM_GLYPHS",
)
_TILING_WM_TOKENS = ("hyprland", "sway", "i3", "niri", "dwm", "bspwm", "awesome", "qtile", "xmonad", "river")


def _is_tiling_wm(env=None) -> bool:
    """Return True when running under a Linux tiling WM/compositor that ignores --maximize."""
    if sys.platform in ("win32", "darwin"):
        return False
    e = os.environ if env is None else env
    if any(e.get(k) for k in ("HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "I3SOCK", "NIRI_SOCKET")):
        return True
    for key in ("XDG_CURRENT_DESKTOP", "DESKTOP_SESSION", "XDG_SESSION_DESKTOP"):
        val = (e.get(key) or "").lower()
        if val:
            parts = [p.strip() for p in re.split(r"[:;,/\s]+", val) if p.strip()]
            if any(p in _TILING_WM_TOKENS for p in parts):
                return True
    return False


def _is_ssh(env) -> bool:
    return bool(env.get("SSH_CONNECTION") or env.get("SSH_TTY") or env.get("SSH_CLIENT"))


def _has_gui_display(env) -> bool:
    if sys.platform in ("win32", "darwin"):
        return True
    if env.get("WT_SESSION") or env.get("WSL_INTEROP") or env.get("WSL_DISTRO_NAME"):
        return True
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def _is_interactive_tty() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def _local_u16_font_family() -> str | None:
    from aniterm.glyphs import _detect_u16_font_family

    return _detect_u16_font_family()


def _has_native_cuda() -> bool:
    """Return True when native CUDA inference is available on this host."""
    try:
        from aniterm._native import probe_cuda

        return bool(probe_cuda().get("available", False))
    except Exception:
        return False


def _cinema_font_size(env=None) -> int:
    """Pick Cinema font size: `ANITERM_CINEMA_FONT_SIZE` (4..16), else 6pt CUDA / 9pt macOS CPU / 7pt Win+Linux CPU."""
    e = os.environ if env is None else env
    raw = (e.get("ANITERM_CINEMA_FONT_SIZE") or "").strip()
    if raw:
        try:
            return max(4, min(16, int(raw)))
        except ValueError:
            pass
    if _has_native_cuda():
        return CINEMA_FONT_SIZE
    return CINEMA_MACOS_CPU_FONT_SIZE if sys.platform == "darwin" else CINEMA_CPU_FONT_SIZE


def _cinema_target_grid(font_size: int) -> tuple[int, int]:
    """Return initial `(cols, rows)` hint for Kitty/WezTerm/Ghostty (`288x81` on GPU 6pt, `192x54` on CPU)."""
    if int(font_size) <= CINEMA_FONT_SIZE:
        return 288, 81
    return 192, 54


def _active_cinema_terminal_kind(env) -> str | None:
    """Identify the currently active cinema-capable terminal, or `None`."""
    term_prog = (env.get("TERM_PROGRAM") or "").lower()
    term = (env.get("TERM") or "").lower()
    if env.get("KITTY_WINDOW_ID") or "kitty" in term:
        return "kitty"
    if env.get("GHOSTTY_RESOURCES_DIR") or term_prog == "ghostty" or "ghostty" in term:
        return "ghostty"
    if env.get("WEZTERM_EXECUTABLE") or term_prog == "wezterm":
        return "wezterm"
    if env.get("ALACRITTY_SOCKET") or env.get("ALACRITTY_WINDOW_ID") or "alacritty" in term:
        return "alacritty"
    return None


def _launcher_best_tier_rank(kind: str, has_u16: bool) -> int:
    """Rank best achievable glyph tier (`blocks=1 < sextants=2 < octants=3 < full=4`) for a launcher."""
    if kind == "wt" or has_u16:
        return 4
    if kind in ("ghostty", "kitty"):
        return 3
    if kind == "wezterm":
        return 2
    return 1


def _is_already_octant_cinema_terminal(env) -> bool:
    """Return True if already inside Ghostty/Kitty where built-in octants (306) are best when no U16 font exists."""
    return _active_cinema_terminal_kind(env) in ("ghostty", "kitty")


def is_cinema_ready(env=None, size=None) -> tuple[bool, int, int, str]:
    """Return `(ready, cols, rows, glyph_tier)` for the current terminal."""
    from aniterm.glyphs import detect_glyph_tier

    e = os.environ if env is None else env
    if size is None:
        sz = shutil.get_terminal_size((80, 24))
        cols, rows = int(sz.columns), int(sz.lines)
    else:
        cols, rows = int(size[0]), int(size[1])
    tier, _ = detect_glyph_tier(env=e)
    grid_ok = cols >= CINEMA_MIN_COLS and rows >= CINEMA_MIN_ROWS
    if tier == "full":
        return grid_ok, cols, rows, tier
    # Without a local U16 font, spawning another window of the same terminal cannot unlock `full`:
    # treat an already >=160x45 Ghostty/Kitty (octants) or WezTerm/Alacritty (when no strictly
    # higher-tier launcher would be spawned instead) as ready to prevent duplicate-window loops.
    if grid_ok and _local_u16_font_family() is None:
        if tier == "octants" and _is_already_octant_cinema_terminal(e):
            return True, cols, rows, tier
        active_kind = _active_cinema_terminal_kind(e)
        if active_kind in ("wezterm", "alacritty") and not (e.get("ANITERM_GLYPHS") or "").strip():
            launchers = detect_cinema_launchers(env=e)
            active_rank = _launcher_best_tier_rank(active_kind, False)
            if (
                not launchers
                or launchers[0][0] == active_kind
                or not any(_launcher_best_tier_rank(k, False) > active_rank for k, _ in launchers)
            ):
                return True, cols, rows, tier
    return False, cols, rows, tier


def should_manage_cinema(argv, env=None) -> bool:
    """Return True when cinema-window enforcement applies to this invocation."""
    e = os.environ if env is None else env
    if e.get("ANITERM_IN_CINEMA") == "1":
        return False
    if e.get("ANITERM_NO_RELAUNCH") == "1":
        return False
    if _is_ssh(e) or not _has_gui_display(e):
        return False
    if not _is_interactive_tty():
        return False
    tokens = [str(t) for t in (argv or ())]
    if any(t in ("-h", "--help", "-", "pipe:0") for t in tokens):
        return False
    return True


def _argv_requests_vq1024(argv) -> bool:
    tokens = [str(t) for t in (argv or ())]
    for i, tok in enumerate(tokens):
        if tok == "--net" and i + 1 < len(tokens) and tokens[i + 1].strip().lower() == "vq1024":
            return True
        if tok.startswith("--net=") and tok.split("=", 1)[1].strip().lower() == "vq1024":
            return True
    return False


_WT_CINEMA_CONFLICT_KEYS = (
    "font",
    "fontFace",
    "fontSize",
    "fontWeight",
    "background",
    "colorScheme",
    "backgroundImage",
    "backgroundImageOpacity",
    "opacity",
    "useAcrylic",
    "acrylicOpacity",
    "padding",
    "scrollbarState",
)
_WT_LEGACY_KEYS_TO_DROP = ("fontFace", "fontSize", "fontWeight", "acrylicOpacity")


def _wt_settings_has_vq1024(settings_path: Path, target_guid: str) -> bool:
    """Return True if `settings_path` already configures `Aniterm VQ1024` on our profile GUID."""
    from aniterm.glyphs import _parse_jsonc

    try:
        data = _parse_jsonc(settings_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not isinstance(profiles.get("list"), list):
        return False
    want = target_guid.strip().lower()
    for prof in profiles["list"]:
        if not isinstance(prof, dict):
            continue
        if str(prof.get("guid") or "").strip().lower() != want:
            continue
        font = prof.get("font")
        face = str(font.get("face") if isinstance(font, dict) else prof.get("fontFace") or "")
        return "vq1024" in face.lower()
    return False


def _wt_profile_entry_matches(
    entry: dict,
    desired_profile: dict,
    *,
    clear_bg_image: bool,
    force_normal_weight: bool,
) -> bool:
    """Return True if a WT `settings.json` `profiles.list` entry already enforces all Cinema properties."""
    if str(entry.get("guid") or "").strip().lower() != str(desired_profile["guid"]).strip().lower():
        return False
    if entry.get("hidden") is True:
        return False
    for legacy in _WT_LEGACY_KEYS_TO_DROP:
        if legacy in entry:
            return False
    want_font = desired_profile.get("font") or {}
    cur_font = entry.get("font")
    if not isinstance(cur_font, dict):
        return False
    for fk in ("face", "size", "cellWidth", "cellHeight", "builtinGlyphs"):
        if cur_font.get(fk) != want_font.get(fk):
            return False
    if force_normal_weight and str(cur_font.get("weight") or "").lower() != "normal":
        return False
    for key in ("commandline", "background", "opacity", "useAcrylic", "padding", "scrollbarState"):
        if entry.get(key) != desired_profile.get(key):
            return False
    if clear_bg_image and ("backgroundImage" not in entry or entry.get("backgroundImage") is not None):
        return False
    return True


def _sync_wt_settings_cinema_profile(settings_path: Path, desired_profile: dict) -> bool:
    """Ensure WT `settings.json` `profiles.list` explicitly enforces Cinema properties when needed.

    In Windows Terminal (`SettingsLoader::FinalizeLayering`), layering precedence is:
        `settings.json profiles.list[*]` > `settings.json profiles.defaults` > JSON Fragments.
    Whenever `profiles.defaults` sets any font/size/opacity/acrylic/padding/theme property, WT
    silently clobbers `Fragments/aniterm/profile.json` unless our `{ANITERM_WT_GUID}` entry in
    `profiles.list` declares those properties explicitly.

    Safety guarantees:
      - No-op (0 bytes written) when `profiles.defaults` has no conflicting keys and any existing
        entry for our GUID does not conflict.
      - Never mutates any other profile, `defaultProfile`, `profiles.defaults`, `schemes`, or
        `actions`/`keybindings`.
      - Creates a one-time backup `<settings.json>.aniterm.bak` before its first write.
      - Serializes, round-trip verifies JSON, and replaces atomically via a sibling temp file.
    """
    from aniterm.glyphs import _parse_jsonc

    try:
        raw_bytes = settings_path.read_bytes()
        data = _parse_jsonc(raw_bytes.decode("utf-8", errors="replace"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        return False

    defaults = profiles.get("defaults")
    if defaults is None:
        defaults = {}
    elif not isinstance(defaults, dict):
        return False

    plist = profiles.get("list")
    if plist is not None and not isinstance(plist, list):
        return False

    target_guid = str(desired_profile["guid"]).strip().lower()
    existing_idx = None
    existing_entry = None
    if isinstance(plist, list):
        for idx, prof in enumerate(plist):
            if isinstance(prof, dict) and str(prof.get("guid") or "").strip().lower() == target_guid:
                existing_idx = idx
                existing_entry = prof
                break

    has_defaults_conflict = any(k in defaults for k in _WT_CINEMA_CONFLICT_KEYS)
    has_entry_conflict = False
    if existing_entry is not None:
        has_entry_conflict = bool(
            existing_entry.get("hidden") is True
            or any(k in existing_entry for k in _WT_CINEMA_CONFLICT_KEYS)
        )

    if not has_defaults_conflict and not has_entry_conflict:
        return False

    clear_bg_image = bool(defaults.get("backgroundImage"))
    def_font = defaults.get("font") if isinstance(defaults.get("font"), dict) else {}
    force_normal_weight = bool(
        (isinstance(def_font.get("weight"), str) and def_font["weight"].lower() != "normal")
        or (isinstance(defaults.get("fontWeight"), str) and defaults["fontWeight"].lower() != "normal")
    )

    if existing_entry is not None and _wt_profile_entry_matches(
        existing_entry,
        desired_profile,
        clear_bg_image=clear_bg_image,
        force_normal_weight=force_normal_weight,
    ):
        return False

    updated = dict(existing_entry) if existing_entry is not None else {}
    for legacy in _WT_LEGACY_KEYS_TO_DROP:
        updated.pop(legacy, None)
    updated["guid"] = desired_profile["guid"]
    updated["name"] = desired_profile["name"]
    updated["hidden"] = False
    updated.setdefault("source", "aniterm")
    updated["commandline"] = desired_profile["commandline"]
    font_obj = dict(desired_profile["font"])
    if force_normal_weight:
        font_obj["weight"] = "normal"
    updated["font"] = font_obj
    updated["background"] = desired_profile["background"]
    updated["opacity"] = desired_profile["opacity"]
    updated["useAcrylic"] = desired_profile["useAcrylic"]
    updated["padding"] = desired_profile["padding"]
    updated["scrollbarState"] = desired_profile["scrollbarState"]
    if clear_bg_image:
        updated["backgroundImage"] = None

    if plist is None:
        profiles["list"] = [updated]
    elif existing_idx is None:
        plist.append(updated)
    else:
        plist[existing_idx] = updated

    payload = json.dumps(data, indent=4) + "\n"
    # Verify round-trip parse before touching disk.
    json.loads(payload)

    backup_path = settings_path.with_name(f"{settings_path.name}.aniterm.bak")
    if not backup_path.exists():
        try:
            backup_path.write_bytes(raw_bytes)
        except OSError:
            pass

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=settings_path.parent,
            prefix=".settings.aniterm.",
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
        os.replace(tmp_path, settings_path)
        tmp_path = None
        return True
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        return False


def _ensure_wt_cinema_profile(env=None, *, vq1024: bool = False, font_size: int | None = None) -> tuple[bool, Path | None]:
    """Ensure the `aniterm` Windows Terminal Cinema profile enforces solid-black Cascadia Mono.

    Maintains `Fragments/aniterm/profile.json` and, whenever a WT `settings.json` has `profiles.defaults`
    (or an existing entry for our GUID) that would override the fragment, safely upserts explicit
    Cinema overrides on `{ANITERM_WT_GUID}` in `profiles.list` so WT never clobbers Cascadia Mono
    with `profiles.defaults`.

    Preserves any existing `Aniterm VQ1024` font fallback installed by `aniterm setup --vq1024 --apply`.
    Returns `(wrote_or_updated, fragment_path)`.
    """
    from aniterm.glyphs import _find_all_wt_settings_paths
    from aniterm.setup_wt import ANITERM_WT_GUID, build_wt_fragment, detect_wt_fragment_path, install_wt_fragment

    e = os.environ if env is None else env
    target = detect_wt_fragment_path()
    if target is None:
        return False, None

    settings_paths = [sp for sp in _find_all_wt_settings_paths(e) if sp.is_file()]

    keep_vq = bool(vq1024)
    existing = None
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            if isinstance(existing, dict):
                profs = existing.get("profiles")
                if isinstance(profs, list) and profs and isinstance(profs[0], dict):
                    face = str((profs[0].get("font") or {}).get("face") or "")
                    if "vq1024" in face.lower():
                        keep_vq = True
        except Exception:
            existing = None
    if not keep_vq:
        for sp in settings_paths:
            if _wt_settings_has_vq1024(sp, ANITERM_WT_GUID):
                keep_vq = True
                break

    fs = _cinema_font_size(e) if font_size is None else int(font_size)
    distro = None if sys.platform == "win32" else (e.get("WSL_DISTRO_NAME") or "Ubuntu")
    desired = build_wt_fragment(vq1024=keep_vq, distro=distro, font_size=fs)
    desired_prof = desired["profiles"][0]
    desired_prof["padding"] = CINEMA_WT_PADDING

    frag_changed = existing != desired
    if frag_changed:
        install_wt_fragment(target, desired)

    settings_changed = False
    for settings_path in settings_paths:
        if _sync_wt_settings_cinema_profile(settings_path, desired_prof):
            settings_changed = True
        elif frag_changed:
            # Trigger WT hot-reload of Fragments/ without modifying a single byte of settings.json.
            try:
                os.utime(settings_path, None)
            except OSError:
                pass
    return (frag_changed or settings_changed), target


def _find_macos_or_path_bin(name: str, app_rel: str | None = None) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if sys.platform == "darwin" and app_rel:
        for root in (Path("/Applications"), Path.home() / "Applications"):
            cand = root / app_rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def detect_cinema_launchers(env=None) -> list[tuple[str, dict]]:
    """Detect all available GUI cinema terminal launchers in priority order."""
    e = os.environ if env is None else env
    if _is_ssh(e) or not _has_gui_display(e):
        return []

    found: list[tuple[str, dict]] = []

    # 1. Windows Terminal (native Win32 or WSL2)
    if sys.platform == "win32" or e.get("WT_SESSION") or e.get("WSL_INTEROP") or e.get("WSL_DISTRO_NAME"):
        wt_exe = shutil.which("wt.exe") or shutil.which("wt")
        if wt_exe:
            is_wsl = sys.platform != "win32"
            has_wsl = bool(shutil.which("wsl.exe")) if is_wsl else True
            if has_wsl:
                found.append((
                    "wt",
                    {
                        "bin": wt_exe,
                        "is_wsl": is_wsl,
                        # Pass bare "wsl.exe" to Win32 wt.exe (never Linux /mnt/c/.../wsl.exe!).
                        "wsl_exe": "wsl.exe",
                        "distro": e.get("WSL_DISTRO_NAME") or "Ubuntu",
                    },
                ))

    # 2. Prefer currently active terminal first on macOS/Linux, then any installed cinema terminal.
    term_prog = (e.get("TERM_PROGRAM") or "").lower()
    term = (e.get("TERM") or "").lower()
    active_order: list[str] = []
    if e.get("KITTY_WINDOW_ID") or "kitty" in term:
        active_order.append("kitty")
    if e.get("GHOSTTY_RESOURCES_DIR") or term_prog == "ghostty" or "ghostty" in term:
        active_order.append("ghostty")
    if e.get("WEZTERM_EXECUTABLE") or term_prog == "wezterm":
        active_order.append("wezterm")
    if e.get("ALACRITTY_SOCKET") or e.get("ALACRITTY_WINDOW_ID") or "alacritty" in term:
        active_order.append("alacritty")
    for fallback in ("ghostty", "kitty", "wezterm", "alacritty"):
        if fallback not in active_order:
            active_order.append(fallback)

    lookup = {
        "kitty": ("kitty", "kitty.app/Contents/MacOS/kitty"),
        "ghostty": ("ghostty", "Ghostty.app/Contents/MacOS/ghostty"),
        "wezterm": ("wezterm", "WezTerm.app/Contents/MacOS/wezterm"),
        "alacritty": ("alacritty", "Alacritty.app/Contents/MacOS/alacritty"),
    }
    for kind in active_order:
        bin_name, app_rel = lookup[kind]
        exe = (
            e.get("WEZTERM_EXECUTABLE")
            if kind == "wezterm" and e.get("WEZTERM_EXECUTABLE") and Path(e["WEZTERM_EXECUTABLE"]).is_file()
            else _find_macos_or_path_bin(bin_name, app_rel)
        )
        if exe:
            meta: dict = {"bin": exe}
            if kind == "ghostty" and sys.platform == "darwin":
                meta["is_macos"] = True
            found.append((kind, meta))
    return found


def detect_cinema_launcher(env=None) -> tuple[str, dict] | None:
    """Return the highest-priority available GUI cinema terminal launcher, or `None`."""
    launchers = detect_cinema_launchers(env=env)
    return launchers[0] if launchers else None


def _uses_macos_open(kind: str, meta: dict) -> bool:
    """Return True when launching Ghostty on macOS (must go through `open -na` instead of direct Mach-O exec)."""
    if kind != "ghostty":
        return False
    if "is_macos" in meta:
        return bool(meta["is_macos"])
    return sys.platform == "darwin"


def _macos_ghostty_app_target(bin_path: str) -> str:
    """Extract `/.../Ghostty.app` bundle path from a macOS executable path, else `'Ghostty'`."""
    if bin_path:
        p = Path(bin_path)
        for cand in (p, *p.parents):
            if cand.name.lower().endswith(".app"):
                return str(cand)
    return "Ghostty"


def _build_launcher_cmd(
    kind: str,
    meta: dict,
    payload_path: Path,
    *,
    font_family: str | None = None,
    cwd: str | None = None,
    font_size: int = CINEMA_FONT_SIZE,
    tiling_wm: bool = False,
) -> list[str]:
    """Build the argv list to launch `python -m aniterm.cinema --exec-payload <payload>` in cinema mode."""
    inner = [sys.executable, "-m", "aniterm.cinema", "--exec-payload", str(payload_path)]
    if kind == "wt":
        from aniterm.setup_wt import ANITERM_WT_GUID

        cmd = [
            meta["bin"],
            "-w", "new",
            "-M",
            "-p", ANITERM_WT_GUID,
            "--title", "aniterm",
            "--",
        ]
        if meta.get("is_wsl"):
            wsl_cmd = [meta.get("wsl_exe") or "wsl.exe", "-d", meta["distro"]]
            if cwd:
                wsl_cmd += ["--cd", cwd]
            cmd += [*wsl_cmd, "--", *inner]
        else:
            cmd += inner
        return cmd

    fs = int(font_size)
    init_cols, init_rows = _cinema_target_grid(fs)
    fam = _local_u16_font_family() if font_family is None else font_family
    if kind == "kitty":
        cmd = [
            meta["bin"],
            "-o", f"font_size={fs}",
            "-o", "window_padding_width=0",
            "-o", "background=#000000",
            "-o", "remember_window_size=no",
            "-o", f"initial_window_width={init_cols}c",
            "-o", f"initial_window_height={init_rows}c",
            "--start-as=fullscreen" if tiling_wm else "--start-as=maximized",
        ]
        if fam:
            cmd += ["-o", f"font_family={fam}"]
        return [*cmd, "--", *inner]

    if kind == "ghostty":
        uses_open = _uses_macos_open(kind, meta)
        g_args = [
            f"--font-size={fs}",
            "--window-padding-x=0",
            "--window-padding-y=0",
            "--background=#000000",
            f"--window-width={init_cols}",
            f"--window-height={init_rows}",
            "--fullscreen=true" if tiling_wm else "--maximize=true",
        ]
        if uses_open:
            g_args.append("--quit-after-last-window-closed=true")
        else:
            # Linux Ghostty: prevent D-Bus delegation dropping --font-size/-e when gtk-single-instance=true.
            g_args.append("--gtk-single-instance=false")
        if fam:
            g_args += [f"--font-family={fam}"]
        g_args += ["-e", *inner]
        if uses_open:
            return ["open", "-na", _macos_ghostty_app_target(str(meta.get("bin") or "")), "--args", *g_args]
        return [meta["bin"], *g_args]

    if kind == "wezterm":
        # Upstream WezTerm requires top-level `--config` BEFORE `start` subcommand.
        cmd = [
            meta["bin"],
            "--config", f"font_size={fs}",
            "--config", f"initial_cols={init_cols}",
            "--config", f"initial_rows={init_rows}",
            "--config", "window_padding={left=0,right=0,top=0,bottom=0}",
            "--config", 'colors={background="#000000"}',
        ]
        if fam:
            escaped_fam = fam.replace("\\", "\\\\").replace('"', '\\"')
            cmd += ["--config", f'font=wezterm.font("{escaped_fam}")']
        return [*cmd, "start", "--always-new-process", "--", *inner]

    if kind == "alacritty":
        cmd = [
            meta["bin"],
            "-o", f"font.size={fs}",
            "-o", "window.padding.x=0",
            "-o", "window.padding.y=0",
            "-o", 'window.startup_mode="Fullscreen"' if tiling_wm else 'window.startup_mode="Maximized"',
            "-o", 'colors.primary.background="#000000"',
        ]
        if fam:
            escaped_fam = fam.replace("\\", "\\\\").replace('"', '\\"')
            cmd += ["-o", f'font.normal.family="{escaped_fam}"']
        return [*cmd, "-e", *inner]

    raise ValueError(f"Unsupported cinema launcher kind: {kind!r}")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)

    # On Linux/WSL, treat zombie (`Z`/`X`) or foreign-UID PID reuse as dead.
    proc_dir = Path(f"/proc/{int(pid)}")
    if proc_dir.is_dir():
        try:
            if hasattr(os, "getuid") and proc_dir.stat().st_uid != os.getuid():
                return False
            stat_txt = (proc_dir / "stat").read_text(encoding="ascii", errors="replace")
            rparen = stat_txt.rfind(")")
            if rparen >= 0:
                state = stat_txt[rparen + 2 : rparen + 3]
                if state in ("Z", "X", "x"):
                    return False
        except OSError:
            return False

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Foreign-owner PID means our child died and its PID was recycled by another user.
        return False


def _write_secure_json(path: Path, obj: dict) -> None:
    data = (json.dumps(obj) + "\n").encode("utf-8")
    if sys.platform == "win32":
        path.write_bytes(data)
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _collect_forwarded_env(env) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in env.items():
        if k in _FORWARD_ENV_SKIP:
            continue
        if k in _FORWARD_ENV_EXACT or any(k.startswith(p) for p in _FORWARD_ENV_PREFIXES):
            out[str(k)] = str(v)
    return out


def _try_launch_one(kind: str, meta: dict, argv, env, *, startup_timeout_s: float) -> int | None:
    font_size = _cinema_font_size(env)
    detached_launcher = (kind == "wt") or _uses_macos_open(kind, meta)

    if kind == "wt":
        wrote, frag_path = _ensure_wt_cinema_profile(
            env=env,
            vq1024=_argv_requests_vq1024(argv),
            font_size=font_size,
        )
        if frag_path is None:
            return None
        if wrote:
            # Give Windows Terminal's settings watcher a moment to ingest the updated fragment/settings.
            time.sleep(0.45)

    u16_fam = _local_u16_font_family()
    tmp_dir = Path(tempfile.mkdtemp(prefix="aniterm_cinema_"))
    nonce = secrets.token_hex(6)
    payload_path = tmp_dir / f"launch_{nonce}.json"
    started_path = tmp_dir / f"started_{nonce}.pid"
    done_path = tmp_dir / f"done_{nonce}.rc"

    child_env = _collect_forwarded_env(env)
    child_env["ANITERM_IN_CINEMA"] = "1"
    # On WT we do NOT force ANITERM_GLYPHS="full" blindly — glyphs.py checks WT_PROFILE_ID == ANITERM_WT_GUID
    # and _exec_payload_main verifies the spawned window actually loaded our Cinema fragment.
    # On Kitty/Ghostty/WezTerm/Alacritty, force `full` only when a verified U16 font family is passed.
    if kind != "wt" and u16_fam:
        child_env["ANITERM_GLYPHS"] = "full"

    tiling_wm = _is_tiling_wm(env)
    caller_cwd = os.getcwd()
    payload = {
        "argv": [str(t) for t in argv],
        "cwd": caller_cwd,
        "started_file": str(started_path),
        "done_file": str(done_path),
        "env": child_env,
        "launcher": kind,
        "expect_u16": bool(kind == "wt" or u16_fam),
        "tiling_wm": bool(tiling_wm),
    }
    _write_secure_json(payload_path, payload)
    cmd = _build_launcher_cmd(
        kind,
        meta,
        payload_path,
        font_family=u16_fam,
        cwd=caller_cwd,
        font_size=font_size,
        tiling_wm=tiling_wm,
    )

    if kind == "wt":
        font_label = CINEMA_FONT_FACE
    elif u16_fam:
        font_label = u16_fam
    elif kind in ("ghostty", "kitty"):
        font_label = "built-in octants"
    elif kind == "wezterm":
        font_label = "sextants"
    elif kind == "alacritty":
        font_label = "blocks"
    else:
        font_label = "default font"
    win_mode = "fullscreen" if (tiling_wm and kind in ("kitty", "ghostty", "alacritty")) else "maximized"
    print(
        f"[aniterm] Opening Cinema Window ({kind}: {font_label} {font_size}pt, {win_mode}) ...",
        file=sys.stderr,
        flush=True,
    )
    popen_cwd = "/mnt/c" if (kind == "wt" and meta.get("is_wsl") and Path("/mnt/c").is_dir()) else None
    popen_env = None
    if kind != "wt":
        # Scrub parent terminal identity vars so e.g. Kitty/Ghostty spawned from VS Code / Terminal.app
        # does not inherit TERM_PROGRAM=vscode or Apple_Terminal.
        popen_env = {k: v for k, v in env.items() if k not in _SCRUB_PARENT_TERM_ENV}

    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=popen_cwd,
            env=popen_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(sys.platform != "win32"),
        )
    except OSError:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return None

    t_deadline = time.monotonic() + float(startup_timeout_s)
    child_pid = 0
    try:
        # 1. Wait for the cinema child to confirm startup.
        while time.monotonic() < t_deadline:
            if started_path.is_file():
                try:
                    raw_pid = started_path.read_text(encoding="utf-8").strip()
                    if raw_pid:
                        child_pid = int(raw_pid)
                        break
                except (OSError, ValueError):
                    pass
            if done_path.is_file():
                break
            if not detached_launcher and proc.poll() not in (None, 0):
                break
            time.sleep(0.05)

        if child_pid == 0 and not done_path.is_file():
            if proc.poll() is None and not detached_launcher:
                try:
                    proc.terminate()
                except OSError:
                    pass
            return None

        # 2. Wait for playback to finish (or window closed via X button / Ctrl+C in parent).
        while True:
            if done_path.is_file():
                try:
                    rc_txt = done_path.read_text(encoding="utf-8").strip()
                    if rc_txt:
                        return int(rc_txt)
                except (OSError, ValueError):
                    pass
            if child_pid > 0 and not _pid_alive(child_pid):
                # Re-check done_path once in case child wrote it immediately before exiting.
                if done_path.is_file():
                    try:
                        rc_txt = done_path.read_text(encoding="utf-8").strip()
                        if rc_txt:
                            return int(rc_txt)
                    except (OSError, ValueError):
                        pass
                if not detached_launcher and proc.poll() not in (None, 0):
                    return int(proc.returncode)
                return 0
            time.sleep(0.12)
    except KeyboardInterrupt:
        return 130
    finally:
        if proc is not None:
            try:
                proc.wait(timeout=0.2)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def launch_in_cinema_window(argv, env=None, *, startup_timeout_s: float = 6.0) -> int | None:
    """Spawn `argv` inside a maximized 6pt Cinema Window (trying ranked launchers) and wait for completion.

    Returns the child integer exit code if launched, or `None` if no launcher is available
    or all detected launchers failed to start.
    """
    e = os.environ if env is None else env
    for kind, meta in detect_cinema_launchers(env=e):
        rc = _try_launch_one(kind, meta, argv, e, startup_timeout_s=startup_timeout_s)
        if rc is not None:
            return rc
    return None


def enforce_cinema_quality(argv, *, color_mode="auto", env=None) -> int | None:
    """Guarantee Cinema Quality (`>=160x45`, full glyphs) for every interactive playback command.

    Returns:
      - `None`: caller should proceed directly with in-place playback (already cinema-ready,
        already inside Cinema Window, SSH, or non-interactive/test harness).
      - `int`: handled (either launched & completed in Cinema Window, or refused low-res GUI tab).
    """
    e = os.environ if env is None else env
    if not should_manage_cinema(argv, env=e):
        return None

    ready, cols, rows, tier = is_cinema_ready(env=e)
    if ready:
        return None

    rc = launch_in_cinema_window(argv, env=e)
    if rc is not None:
        return rc

    # Hard quality gate: no supported cinema terminal launcher could be spawned on this local GUI
    # terminal, AND the current terminal is below cinema resolution/glyph quality. Refuse blurry mode!
    from aniterm.ui import format_error, safe_print

    is_apple_terminal = (e.get("TERM_PROGRAM") or "").strip().lower() == "apple_terminal"
    if is_apple_terminal:
        detail = "macOS Terminal.app lacks 24-bit truecolor and mosaic glyphs"
        hint = (
            "Install Ghostty (brew install --cask ghostty), Kitty, or WezTerm "
            "for automatic Cinema Mode."
        )
    else:
        reasons = []
        if cols < CINEMA_MIN_COLS or rows < CINEMA_MIN_ROWS:
            reasons.append(f"grid is {cols}x{rows} (minimum cinema grid is {CINEMA_MIN_COLS}x{CINEMA_MIN_ROWS})")
        if tier != "full":
            env_override = (e.get("ANITERM_GLYPHS") or "").strip().lower()
            if env_override and env_override != "full":
                reasons.append(f"ANITERM_GLYPHS={env_override!r} overrides full 739-glyph mode (unset ANITERM_GLYPHS)")
            else:
                reasons.append(f"glyph tier is '{tier}' (needs Unicode 16.0 font such as Cascadia Mono >= 2404)")
        detail = "; ".join(reasons) or "terminal below cinema quality"
        hint = (
            "Zoom out (Cmd/Ctrl + -) to at least 160x45 with Cascadia Mono, "
            "or install Windows Terminal / Ghostty / Kitty / WezTerm for automatic 288x81 cinema mode."
        )
    safe_print(
        format_error(f"Refusing low-quality playback: {detail}.", hint, color_mode=color_mode),
        file=sys.stderr,
    )
    return 1


def _wait_for_maximized_size(timeout_s: float = 0.85) -> None:
    """Wait briefly for a newly spawned maximized terminal window to report its settled size."""
    deadline = time.monotonic() + float(timeout_s)
    last = shutil.get_terminal_size((80, 24))
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        cur = shutil.get_terminal_size((80, 24))
        if cur != last:
            last = cur
            stable_since = time.monotonic()
        elif cur.columns >= CINEMA_MIN_COLS and cur.lines >= CINEMA_MIN_ROWS:
            if time.monotonic() - stable_since >= 0.10:
                return
        time.sleep(0.03)


def _verify_spawned_cinema_window(launcher: str, expect_u16: bool, *, tiling_wm: bool = False) -> str | None:
    """Verify inside the spawned Cinema Window that WT/terminal actually gave us cinema resolution & font.

    Returns an actionable error message string on mismatch, or `None` when ready.
    """
    from aniterm.glyphs import detect_glyph_tier

    sz = shutil.get_terminal_size((80, 24))
    cols, rows = int(sz.columns), int(sz.lines)
    tier, _ = detect_glyph_tier()

    if launcher == "wt":
        from aniterm.setup_wt import ANITERM_WT_GUID

        prof_id = (os.environ.get("WT_PROFILE_ID") or "").strip().lower()
        if prof_id and prof_id != ANITERM_WT_GUID.lower():
            return (
                f"Windows Terminal opened your default profile ({cols}x{rows}, tier={tier}) instead of the "
                f"`aniterm` Cinema profile ({ANITERM_WT_GUID}).\n"
                "  Restart Windows Terminal once so it loads the new fragment (or remove that GUID from WT's state.json if previously deleted)."
            )
    if cols < CINEMA_MIN_COLS or rows < CINEMA_MIN_ROWS:
        if (tiling_wm or _is_tiling_wm()) and cols >= 80 and rows >= 24:
            sys.stderr.write(
                f"[aniterm] Tiling WM settled Cinema Window at {cols}x{rows} "
                f"(< {CINEMA_MIN_COLS}x{CINEMA_MIN_ROWS}); fullscreen this window for sharper playback.\n"
            )
        else:
            return (
                f"Cinema Window settled at {cols}x{rows} (below minimum {CINEMA_MIN_COLS}x{CINEMA_MIN_ROWS}).\n"
                "  Maximize this window, zoom out (Cmd/Ctrl+-), or set ANITERM_CINEMA_FONT_SIZE=6 for crisp playback."
            )
    if expect_u16 and tier != "full":
        return (
            f"Cinema Window is using glyph tier '{tier}' instead of full 739-glyph Unicode 16 mode.\n"
            "  Install Cascadia Mono >= 2404.23 or restart Windows Terminal to load the `aniterm` profile."
        )
    return None


def _exec_payload_main(payload_path_str: str) -> int:
    payload_path = Path(payload_path_str)
    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
    except OSError:
        # Parent already timed out / cancelled and removed tmp_dir; exit silently without split-brain playback.
        return 1
    finally:
        payload_path.unlink(missing_ok=True)

    started_file = payload.get("started_file")
    done_file = payload.get("done_file")
    if started_file:
        try:
            _atomic_write_text(Path(started_file), f"{os.getpid()}\n")
        except OSError:
            # Parent already cleaned up tmp_dir; abort instead of running split-brain playback.
            return 1

    rc = 1
    try:
        # Clear any inherited COLUMNS/LINES/ANITERM_GLYPHS so size & glyph tier reflect the real new Cinema Window.
        os.environ.pop("COLUMNS", None)
        os.environ.pop("LINES", None)
        os.environ.pop("ANITERM_GLYPHS", None)
        if payload.get("launcher") == "wt" and os.environ.get("WT_SESSION"):
            os.environ.pop("TERM_PROGRAM", None)
        for k, v in (payload.get("env") or {}).items():
            os.environ[str(k)] = str(v)
        os.environ["ANITERM_IN_CINEMA"] = "1"
        cwd = payload.get("cwd")
        if cwd and Path(cwd).is_dir():
            os.chdir(cwd)
        if _is_interactive_tty():
            _wait_for_maximized_size()
            argv_list = list(payload.get("argv") or [])
            if argv_list and argv_list[0] in ("play", "demo"):
                mismatch = _verify_spawned_cinema_window(
                    str(payload.get("launcher") or ""),
                    bool(payload.get("expect_u16", False)),
                    tiling_wm=bool(payload.get("tiling_wm", False)),
                )
                if mismatch:
                    sys.stderr.write(f"[aniterm] {mismatch}\n")
                    rc = 1
                    return rc

        from aniterm.cli import main as cli_main

        rc = int(cli_main(payload.get("argv") or []) or 0)
        return rc
    except KeyboardInterrupt:
        rc = 130
        return rc
    except SystemExit as exc:
        if isinstance(exc.code, str) and exc.code.strip():
            sys.stderr.write(f"[aniterm] {exc.code.strip()}\n")
            sys.stderr.flush()
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        return rc
    except Exception as exc:
        sys.stderr.write(f"[aniterm] Cinema launch error: {exc}\n")
        rc = 1
        return rc
    finally:
        # Publish exit code atomically BEFORE any interactive close prompt so Ctrl+C cannot mask failures.
        if done_file:
            try:
                _atomic_write_text(Path(done_file), f"{rc}\n")
            except OSError:
                pass
        if rc not in (0, 130) and _is_interactive_tty():
            try:
                sys.stderr.write("\nPress Enter to close...")
                sys.stderr.flush()
                sys.stdin.readline()
            except BaseException:
                pass


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "--exec-payload":
        return _exec_payload_main(args[1])
    sys.stderr.write("usage: python -m aniterm.cinema --exec-payload <payload.json>\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
