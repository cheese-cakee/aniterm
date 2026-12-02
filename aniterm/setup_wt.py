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


def build_wt_fragment(vq1024=False, distro="Ubuntu", font_size=6):
    """Build a schema-valid Windows Terminal JSON Fragment dictionary."""
    face = "Cascadia Mono, Aniterm VQ1024" if vq1024 else "Cascadia Mono"
    return {
        "profiles": [
            {
                "guid": ANITERM_WT_GUID,
                "name": "aniterm",
                "commandline": f"wsl.exe -d {distro}",
                "font": {
                    "face": face,
                    "size": int(font_size),
                    "cellWidth": "0.6",
                    "cellHeight": "1.2",
                    "builtinGlyphs": True,
                },
                "padding": "0",
                "scrollbarState": "hidden",
            }
        ]
    }


def detect_wt_fragment_path():
    """Return the WSL-accessible Path for Windows Terminal's per-user Fragments/aniterm/profile.json, or None."""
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


def run_setup(apply=False, vq1024=False, distro="Ubuntu", font_size=6, stream=None):
    """Print terminal setup instructions, and optionally write the Windows Terminal JSON Fragment."""
    import sys
    from aniterm.ui import Style, use_color

    out = stream if stream is not None else sys.stdout
    st = Style(use_color("auto", out))
    frag = build_wt_fragment(vq1024=vq1024, distro=distro, font_size=font_size)
    target = detect_wt_fragment_path()

    print(st.bold("Windows Terminal Profile Fragment (Cascadia Mono 6 pt, 0.6 × 1.2)"), file=out)
    print(json.dumps(frag, indent=2), file=out)
    print(file=out)

    if apply:
        if target is None:
            print(
                f"{st.warn()} Could not auto-detect Windows Terminal %LOCALAPPDATA% (not in WSL2 with interop).\n"
                "  Save the JSON above to: %LOCALAPPDATA%\\Microsoft\\Windows Terminal\\Fragments\\aniterm\\profile.json",
                file=out,
            )
            return 1
        written = install_wt_fragment(target, frag)
        print(f"{st.ok()} Installed Windows Terminal fragment: {written}", file=out)
        print(
            st.dim(
                "  Restart Windows Terminal to see the 'aniterm' profile (if previously deleted, remove its GUID from state.json)."
            ),
            file=out,
        )
        print(
            f"  Launch with: {st.cyan('wt.exe -w new -M -p aniterm wsl.exe -d ' + distro + ' -- bash -lc \"aniterm demo\"')}",
            file=out,
        )
        return 0

    if target is not None:
        print(f"Detected Windows Terminal fragment path: {st.cyan(str(target))}", file=out)
        flag = " --vq1024" if vq1024 else ""
        print(f"Run {st.bold(f'aniterm setup --apply{flag}')} to install this profile safely (never touches settings.json).", file=out)
    else:
        print(
            "Save the JSON above to %LOCALAPPDATA%\\Microsoft\\Windows Terminal\\Fragments\\aniterm\\profile.json (Windows),\n"
            "or set your Linux/macOS terminal font to Cascadia Mono at 6 pt (Ghostty, Kitty, WezTerm, Alacritty).",
            file=out,
        )
    if vq1024:
        print(f"\nAlso download & install the custom font: {st.cyan('aniterm weights download vq1024-font')}", file=out)
    return 0
