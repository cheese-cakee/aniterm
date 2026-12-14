"""Windows Terminal JSON Fragment installer & terminal font setup helper (`aniterm setup`).

Follows Microsoft Windows Terminal JSON Fragment Extension rules strictly:
  - Top-level `"profiles": [...]` JSON array (NOT `{"list": [...]}`)
  - String `"cellWidth": "0.6"` / `"cellHeight": "1.2"` (CSSLengthPercentage schema)
  - Pinned brace-wrapped deterministic UUIDv5
  - Atomic temp-file write + os.replace; never leaves an empty Fragments/aniterm/ directory
  - Never mutates the user's live settings.json
"""

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

# Deterministic brace-wrapped UUIDv5 for the aniterm Windows Terminal fragment profile.
ANITERM_WT_GUID = "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/cheese-cakee/aniterm#wt-profile")) + "}"


def _resolve_setup_font_size(font_size) -> int:
    if font_size is not None:
        return int(font_size)
    from aniterm.cinema import _cinema_font_size

    return _cinema_font_size()


def build_wt_fragment(vq1024=False, distro=None, font_size=6):
    """Build a schema-valid Windows Terminal JSON Fragment dictionary for pitch-black Cinema Mode."""
    import sys

    fs = _resolve_setup_font_size(font_size)
    face = "Cascadia Mono, Aniterm VQ1024" if vq1024 else "Cascadia Mono"
    if distro is None:
        if sys.platform == "win32":
            cmdline = "pwsh.exe" if shutil.which("pwsh.exe") else "powershell.exe"
        else:
            cmdline = f"wsl.exe -d {os.environ.get('WSL_DISTRO_NAME') or 'Ubuntu'}"
    else:
        cmdline = f"wsl.exe -d {distro}"
    return {
        "profiles": [
            {
                "guid": ANITERM_WT_GUID,
                "name": "aniterm",
                "commandline": cmdline,
                "font": {
                    "face": face,
                    "size": fs,
                    "cellWidth": "0.6",
                    "cellHeight": "1.2",
                    "builtinGlyphs": True,
                },
                "background": "#000000",
                "opacity": 100,
                "useAcrylic": False,
                "padding": "8, 2, 8, 2",
                "scrollbarState": "hidden",
            }
        ]
    }


def detect_wt_fragment_path():
    """Return the path for Windows Terminal's per-user Fragments/aniterm/profile.json (native Win32 or WSL2)."""
    import sys

    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if not local_app:
            return None
        return Path(local_app) / "Microsoft" / "Windows Terminal" / "Fragments" / "aniterm" / "profile.json"
    if not (os.environ.get("WSL_INTEROP") or os.environ.get("WT_SESSION")):
        return None
    wslpath = shutil.which("wslpath")
    cmd_exe = shutil.which("cmd.exe")
    if not wslpath or not cmd_exe:
        return None
    try:
        # Run from /mnt/c to avoid cmd.exe UNC working-directory warnings on Linux paths.
        cwd = "/mnt/c" if Path("/mnt/c").is_dir() else None
        raw = subprocess.check_output(
            [cmd_exe, "/c", "echo", "%LOCALAPPDATA%"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace").strip("\r\n ")
        if not raw or "%" in raw:
            return None
        unix_local = subprocess.check_output(
            [wslpath, "-u", raw],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace").strip("\r\n ")
        return Path(unix_local) / "Microsoft" / "Windows Terminal" / "Fragments" / "aniterm" / "profile.json"
    except Exception:
        return None


def install_wt_fragment(target_path, fragment_dict):
    """Atomically write the Windows Terminal fragment without leaving an empty directory on error."""
    target = Path(target_path)
    parent_existed = target.parent.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        payload = json.dumps(fragment_dict, indent=2) + "\n"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=target.parent, prefix=".profile.") as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        if not parent_existed:
            try:
                target.parent.rmdir()
            except OSError:
                pass
        raise


def terminal_config_snippets(vq1024=False, font_size=6):
    """Return safe copy-pasteable config snippets for major macOS/Linux terminals (never mutating user configs)."""
    font_size = _resolve_setup_font_size(font_size)
    if vq1024:
        return {
            "Ghostty (~/.config/ghostty/config)": (
                "font-family = Cascadia Mono\n"
                "font-family = Aniterm VQ1024\n"
                f"font-size = {font_size}\n"
                "window-padding-x = 0\n"
                "window-padding-y = 0"
            ),
            "Kitty (~/.config/kitty/kitty.conf)": (
                "font_family Cascadia Mono\n"
                "symbol_map U+E000-U+E3FF Aniterm VQ1024\n"
                f"font_size {font_size}\n"
                "window_padding_width 0"
            ),
            "WezTerm (~/.wezterm.lua)": (
                'config.font = wezterm.font_with_fallback({ "Cascadia Mono", "Aniterm VQ1024" })\n'
                f"config.font_size = {font_size}\n"
                "config.custom_block_glyphs = true\n"
                "config.window_padding = { left = 0, right = 0, top = 0, bottom = 0 }"
            ),
            "Alacritty (~/.config/alacritty/alacritty.toml)": (
                f'[font]\n# Install Aniterm VQ1024 (AnitermVQ1024.ttf) so fontconfig falls back for U+E000..U+E3FF\nnormal = {{ family = "Cascadia Mono" }}\nsize = {font_size}\n'
                "[window.padding]\nx = 0\ny = 0"
            ),
        }
    return {
        "Ghostty (~/.config/ghostty/config)": (
            "font-family = Cascadia Mono\n"
            f"font-size = {font_size}\n"
            "window-padding-x = 0\n"
            "window-padding-y = 0"
        ),
        "Kitty (~/.config/kitty/kitty.conf)": (
            "font_family Cascadia Mono\n"
            f"font_size {font_size}\n"
            "window_padding_width 0"
        ),
        "WezTerm (~/.wezterm.lua)": (
            'config.font = wezterm.font("Cascadia Mono")\n'
            f"config.font_size = {font_size}\n"
            "config.custom_block_glyphs = true\n"
            "config.window_padding = { left = 0, right = 0, top = 0, bottom = 0 }"
        ),
        "Alacritty (~/.config/alacritty/alacritty.toml)": (
            f'[font]\nnormal = {{ family = "Cascadia Mono" }}\nsize = {font_size}\n'
            "[window.padding]\nx = 0\ny = 0"
        ),
    }


def _print_snippets(snippets, st, out):
    from aniterm.ui import safe_print

    for label, snippet in snippets.items():
        if " (" in label and label.endswith(")"):
            name, path_part = label.split(" (", 1)
            safe_print(f"\n  {st.bold(name)}  {st.dim('(' + path_part)}", file=out)
        else:
            safe_print(f"\n  {st.bold(label)}", file=out)
        for line in snippet.splitlines():
            safe_print(f"    {line}", file=out)


def run_setup(apply=False, vq1024=False, distro=None, font_size=6, stream=None, color_mode="auto"):
    """Print terminal setup instructions, and optionally write the Windows Terminal JSON Fragment."""
    import sys
    from aniterm.ui import Style, kv_row, safe_print, section_header, use_color

    font_size = _resolve_setup_font_size(font_size)

    out = stream if stream is not None else sys.stdout
    st = Style(use_color(color_mode, out), stream=out)
    frag = build_wt_fragment(vq1024=vq1024, distro=distro, font_size=font_size)
    prof = frag["profiles"][0]
    target = detect_wt_fragment_path()

    sub = f"{prof['font']['face']} {font_size}pt · 0.6×1.2 · #000000" if st.unicode else f"{prof['font']['face']} {font_size}pt"
    safe_print(section_header("Cinema Mode Terminal Setup", sub, style=st), file=out)

    if apply:
        if target is None:
            safe_print(
                f"  {st.warn()} Windows Terminal %LOCALAPPDATA% not detected (not in Windows/WSL2).",
                file=out,
            )
            safe_print(
                f"  {st.dim('Copy the snippet for your terminal below (aniterm never mutates non-WT configs).')}",
                file=out,
            )
            _print_snippets(terminal_config_snippets(vq1024=vq1024, font_size=font_size), st, out)
            return 1
        written = install_wt_fragment(target, frag)
        try:
            from aniterm.glyphs import _find_all_wt_settings_paths

            for sp in _find_all_wt_settings_paths(os.environ):
                try:
                    os.utime(sp, None)
                except OSError:
                    pass
        except Exception:
            pass
        safe_print(f"  {st.ok()} {st.bold('Installed Windows Terminal profile fragment')}", file=out)
        safe_print(kv_row("Path", str(written), width=9, style=st), file=out)
        safe_print(kv_row("Profile", f"{prof['name']}  {st.dim(ANITERM_WT_GUID)}", width=9, style=st), file=out)
        safe_print(kv_row("Font", f"{prof['font']['face']} ({font_size}pt)", width=9, style=st), file=out)
        safe_print(kv_row("Command", prof["commandline"], width=9, style=st), file=out)
        print(file=out)
        safe_print(
            st.dim("  Windows Terminal hot-reloads fragments automatically (if previously deleted, remove its GUID from state.json)."),
            file=out,
        )
        safe_print(
            f"  {st.arrow()} Run {st.bold('aniterm demo')} anywhere to auto-launch in Cinema Mode.",
            file=out,
        )
        if vq1024:
            safe_print(
                f"  {st.arrow()} Download custom font: {st.bold('aniterm weights download vq1024-font')}",
                file=out,
            )
        return 0

    if target is not None:
        status_s = st.green("installed") if target.is_file() else st.dim("not installed")
        safe_print(kv_row("Target", str(target), width=9, style=st), file=out)
        safe_print(kv_row("Status", status_s, width=9, style=st), file=out)
        safe_print(kv_row("Profile", f"{prof['name']}  {st.dim(ANITERM_WT_GUID)}", width=9, style=st), file=out)
        safe_print(kv_row("Font", f"{prof['font']['face']} ({font_size}pt)", width=9, style=st), file=out)
        safe_print(kv_row("Command", prof["commandline"], width=9, style=st), file=out)
        print(file=out)
        safe_print(section_header("Fragment Preview", style=st), file=out)
        for line in json.dumps(frag, indent=2).splitlines():
            safe_print(f"  {st.dim(line)}", file=out)
        print(file=out)
        flag = " --vq1024" if vq1024 else ""
        safe_print(
            f"  {st.arrow()} Run {st.bold(f'aniterm setup --apply{flag}')} to install safely (never touches settings.json).",
            file=out,
        )
    else:
        safe_print(
            f"  {st.dim('Install Cascadia Mono >= 2404.23 to unlock all 739 glyphs:')}",
            file=out,
        )
        safe_print(
            f"  {st.dim('brew install --cask font-cascadia-mono   # or github.com/microsoft/cascadia-code/releases')}",
            file=out,
        )
        _print_snippets(terminal_config_snippets(vq1024=vq1024, font_size=font_size), st, out)
    if vq1024:
        safe_print(
            f"\n  {st.arrow()} Download custom font: {st.bold('aniterm weights download vq1024-font')}",
            file=out,
        )
    return 0
