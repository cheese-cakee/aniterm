"""Environment self-diagnostics and visual Unicode-16 / truecolor swatch card (`aniterm doctor`).

Zero network I/O, zero PyTorch, zero NumPy; checks Python, unified native C/CUDA libraries
(`_core`, `_audio`, `_infer_cuda`), GPU/Accelerate/SIMD engine, `ffmpeg`/`ffprobe`/`ffplay`,
`yt-dlp`, terminal capabilities & glyph tier, local weight cache, and cached update status.
"""

import importlib.util
import json
import locale
import os
import platform
import shutil
import sys
from pathlib import Path

from aniterm.glyphs import detect_glyph_tier
from aniterm.ui import Style, format_wordmark, rule, safe_print, section_header, use_color
from aniterm.weights import cache_summary

PKG_DIR = Path(__file__).resolve().parent
MIN_ROWS = 12


def _has_module(name):
    """Check module availability via find_spec without importing or executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _default_shlib_ext():
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _check_shlib(stem):
    for ext in (".so", ".dylib", ".dll"):
        p = PKG_DIR / f"{stem}{ext}"
        if p.is_file():
            return True, p.name
    return False, f"{stem}{_default_shlib_ext()}"


def _probe_field(probe, key, default=None):
    if probe is None:
        return default
    val = probe.get(key, default) if isinstance(probe, dict) else getattr(probe, key, default)
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="replace").rstrip("\x00")
    return val


def _fmt_cuda_ver(ver):
    if not ver:
        return ""
    if isinstance(ver, str):
        return ver
    try:
        iv = int(ver)
    except (TypeError, ValueError):
        return str(ver)
    if iv >= 1000:
        return f"{iv // 1000}.{(iv % 1000) // 10}"
    return str(iv)


def _probe_native_runtime():
    """Inspect unified native libraries (_core, _audio, _infer_cuda) and CUDA probe with zero torch/numpy."""
    core_ok, core_name = _check_shlib("_core")
    audio_ok, audio_name = _check_shlib("_audio")
    cuda_lib_ok, cuda_lib_name = _check_shlib("_infer_cuda")
    probe = None
    core_err = ""
    cuda_err = ""

    try:
        from aniterm import _native

        if callable(getattr(_native, "native_lib_path", None)):
            p_core = _native.native_lib_path("_core")
            p_audio = _native.native_lib_path("_audio")
            p_cuda = _native.native_lib_path("_infer_cuda")
            core_ok, core_name = p_core.is_file(), p_core.name
            audio_ok, audio_name = p_audio.is_file(), p_audio.name
            cuda_lib_ok, cuda_lib_name = p_cuda.is_file(), p_cuda.name

        load_core = getattr(_native, "load_core_lib", None) or getattr(_native, "load_core", None)
        if callable(load_core):
            if core_ok:
                try:
                    lib = load_core()
                    core_ok = lib is not None and hasattr(lib, "aniterm_cpu_create")
                    if not core_ok:
                        core_err = "loaded library lacks native CPU inference symbols (aniterm_cpu_create)"
                except OSError as exc:
                    core_ok = False
                    core_err = str(exc)
        elif callable(getattr(_native, "core_available", None)):
            core_ok = bool(_native.core_available())

        load_audio = getattr(_native, "load_audio_lib", None)
        if callable(load_audio) and audio_ok:
            try:
                audio_ok = load_audio() is not None
            except OSError:
                audio_ok = False
        elif callable(getattr(_native, "audio_available", None)):
            try:
                audio_ok = audio_ok or bool(_native.audio_available())
            except Exception:
                pass

        probe_cuda = getattr(_native, "probe_cuda", None)
        if callable(probe_cuda):
            try:
                probe = probe_cuda()
                if bool(_probe_field(probe, "available", 0)):
                    cuda_lib_ok = True
            except Exception as exc:
                cuda_err = str(exc)
    except ImportError:
        pass

    return {
        "core_ok": core_ok,
        "core_name": core_name,
        "core_err": core_err,
        "audio_ok": audio_ok,
        "audio_name": audio_name,
        "cuda_lib_ok": cuda_lib_ok,
        "cuda_lib_name": cuda_lib_name,
        "cuda_err": cuda_err,
        "probe": probe,
    }


def collect_checks(version=None):
    """Run all local environment checks and return structured findings + exit code (0 ok, 1 warn, 2 blocker)."""
    if version is None:
        from aniterm._constants import __version__
        cur_ver = __version__
    else:
        cur_ver = version

    checks = []

    def add(key, status, summary, detail="", fix=""):
        checks.append({"check": key, "status": status, "summary": summary, "detail": detail, "fix": fix})

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 12):
        add("python", "ok", f"Python {py_ver}")
    else:
        add("python", "warn", f"Python {py_ver} (< 3.12)", fix="Upgrade to Python 3.12+ for full compatibility")

    # 2. Unified native C/CUDA extensions (_core, _audio, _infer_cuda) via aniterm._native
    native = _probe_native_runtime()
    core_ok = native["core_ok"]
    core_name = native["core_name"]
    audio_c_ok = native["audio_ok"]
    audio_c_name = native["audio_name"]
    cuda_lib_ok = native["cuda_lib_ok"]
    cuda_lib_name = native["cuda_lib_name"]
    probe = native["probe"]

    if core_ok:
        loaded = [core_name]
        if audio_c_ok:
            loaded.append(audio_c_name)
        if cuda_lib_ok:
            loaded.append(cuda_lib_name)
        add("c_libs", "ok", f"Native C libraries ready ({', '.join(loaded)})")
    else:
        detail = native["core_err"]
        summary = (
            f"Failed to load native core library ({core_name}): {detail}"
            if detail
            else f"Missing native core library: {core_name}"
        )
        add(
            "c_libs",
            "fail",
            summary,
            detail=detail,
            fix="Reinstall prebuilt wheel (`pip install --force-reinstall aniterm-cli`) or build with: make cpu",
        )

    # 3. Native GPU / Accelerate / SIMD inference engine (zero PyTorch — preserves `"cuda"` key)
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)
    probe_avail = bool(_probe_field(probe, "available", 0))
    if probe_avail:
        dev_name = _probe_field(probe, "name", "NVIDIA GPU") or "NVIDIA GPU"
        major = int(_probe_field(probe, "major", 0) or 0)
        minor = int(_probe_field(probe, "minor", 0) or 0)
        has_tc = bool(_probe_field(probe, "has_tc", 0))
        vram_bytes = int(_probe_field(probe, "total_vram", 0) or 0)
        drv_str = _fmt_cuda_ver(_probe_field(probe, "driver_ver", 0))

        mode = "Tensor Core WMMA" if has_tc else "SIMT FP32"
        sm = f"sm_{major}{minor}" if (major or minor) else ""
        vram = f"{vram_bytes / (1024**3):.1f} GiB" if vram_bytes > 0 else ""
        drv = f"driver {drv_str}" if drv_str else ""
        meta = ", ".join(part for part in (sm, mode, vram, drv) if part)
        add("cuda", "ok", f"Native CUDA ready: {dev_name} ({meta}, zero PyTorch)")
        if cuda_lib_ok:
            add("cuda_libs", "ok", f"Native CUDA inference library loaded ({cuda_lib_name})")
    elif sys.platform == "darwin":
        is_arm64 = platform.machine() == "arm64"
        add(
            "cuda",
            "ok" if core_ok else "warn",
            (
                "Apple Silicon native Accelerate AMX + NEON engine (zero PyTorch)"
                if is_arm64
                else "macOS native Accelerate BLAS engine (zero PyTorch)"
            ),
            fix="" if core_ok else "Build with: make cpu",
        )
    else:
        drv_ver_i = int(_probe_field(probe, "driver_ver", 0) or 0)
        rt_ver_i = int(_probe_field(probe, "runtime_ver", 0) or 0)
        drv_too_old = cuda_lib_ok and drv_ver_i > 0 and rt_ver_i > 0 and drv_ver_i < rt_ver_i
        add(
            "cuda",
            "ok" if core_ok else "fail",
            (
                "Native C CPU SIMD engine active (zero PyTorch; install NVIDIA driver for CUDA)"
                if core_ok
                else f"No active inference engine ({core_name} unavailable and no CUDA GPU detected)"
            ),
            detail=native["cuda_err"],
            fix="" if core_ok else "Reinstall prebuilt wheel or build with: make cpu",
        )
        if drv_too_old:
            add(
                "cuda_libs",
                "warn",
                (
                    f"NVIDIA driver (CUDA {_fmt_cuda_ver(drv_ver_i)}) is older than bundled "
                    f"CUDA {_fmt_cuda_ver(rt_ver_i)} kernels (using CPU SIMD engine)"
                ),
                fix=f"Update NVIDIA driver to support CUDA {_fmt_cuda_ver(rt_ver_i)}+ (R525+) for GPU acceleration",
            )
        elif cuda_lib_ok:
            add("cuda_libs", "ok", f"Native CUDA library present ({cuda_lib_name}; no active NVIDIA GPU)")
        elif shutil.which("nvidia-smi") and sys.platform.startswith("linux"):
            add(
                "cuda_libs",
                "warn",
                f"NVIDIA driver detected, but {cuda_lib_name} is not built (using CPU SIMD engine)",
                fix="PATH=/usr/local/cuda/bin:$PATH make cuda",
            )
            if nvcc is None:
                add(
                    "nvcc",
                    "warn",
                    "nvcc not found on PATH (needed only to build CUDA kernels from source)",
                    fix="Install CUDA Toolkit or prebuilt wheel",
                )

    if _has_module("torch"):
        add("train_extras", "ok", "PyTorch detected (optional [train] extras available)")

    # 4. Media binaries & optional URL streaming tools
    from aniterm.sources import _find_ytdlp_cmd

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    ffplay = shutil.which("ffplay")
    ytdlp_cmd = _find_ytdlp_cmd()
    ytdlp = " ".join(ytdlp_cmd) if ytdlp_cmd else None
    js_rt = shutil.which("deno") or shutil.which("node") or shutil.which("bun")
    if ffmpeg and ffprobe:
        add("ffmpeg", "ok", f"ffmpeg & ffprobe found ({ffmpeg})")
    else:
        missing = [b for b, p in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)) if not p]
        ffmpeg_fix = (
            "winget install Gyan.FFmpeg"
            if sys.platform == "win32"
            else "sudo apt install ffmpeg   # or: brew install ffmpeg / winget install Gyan.FFmpeg"
        )
        add(
            "ffmpeg",
            "fail",
            f"Missing media binary: {', '.join(missing)}",
            fix=ffmpeg_fix,
        )
    if audio_c_ok:
        add("audio", "ok", f"Native C audio engine built ({audio_c_name}) — closed-loop volume/mute/sync ready")
    elif ffplay:
        add("ffplay", "ok", f"ffplay found ({ffplay}) — audio ready")
    else:
        ffplay_fix = (
            "winget install Gyan.FFmpeg (includes ffplay) or reinstall aniterm-cli wheel"
            if sys.platform == "win32"
            else "Install ffmpeg with ffplay (apt/brew/winget install Gyan.FFmpeg) or build C audio"
        )
        add("ffplay", "warn", f"Neither {audio_c_name} nor ffplay found (video works; audio will auto-mute)", fix=ffplay_fix)
    if ytdlp:
        if js_rt:
            add("yt_dlp", "ok", f"yt-dlp + JS runtime ready ({Path(js_rt).name}) — YouTube/URL playback supported")
        else:
            add(
                "yt_dlp",
                "warn",
                f"yt-dlp found ({ytdlp}) without deno/node (YouTube may require a JS runtime)",
                fix="Install deno (https://deno.land) or Node 20+ for reliable YouTube playback",
            )
    else:
        add("yt_dlp", "ok", "yt-dlp not installed (optional — install `yt-dlp` to play YouTube/web URLs directly)")

    # 5. Terminal capabilities & glyph tier
    colorterm = os.environ.get("COLORTERM", "")
    term = os.environ.get("TERM", "")
    term_prog = os.environ.get("TERM_PROGRAM", "")
    wt = bool(os.environ.get("WT_SESSION"))
    ghostty = bool(os.environ.get("GHOSTTY_RESOURCES_DIR")) or term_prog.lower() == "ghostty"
    kitty = bool(os.environ.get("KITTY_WINDOW_ID")) or "kitty" in term.lower()
    wezterm = bool(os.environ.get("WEZTERM_EXECUTABLE")) or term_prog.lower() == "wezterm"
    vte = os.environ.get("VTE_VERSION", "")
    mux = os.environ.get("TMUX") or os.environ.get("STY") or os.environ.get("ZELLIJ")

    known_tc = wt or ghostty or kitty or wezterm or term_prog.lower() in ("iterm.app", "vscode")
    if colorterm.lower() in ("truecolor", "24bit") or known_tc:
        label = (
            "Windows Terminal" if wt else
            "Ghostty" if ghostty else
            "Kitty" if kitty else
            "WezTerm" if wezterm else
            term_prog or term
        )
        add("truecolor", "ok", f"24-bit truecolor detected ({label}, COLORTERM={colorterm or 'native'})")
    else:
        add(
            "truecolor",
            "warn",
            f"COLORTERM={colorterm!r} (TERM={term!r}) — truecolor not advertised",
            fix="Use Windows Terminal, Ghostty, Kitty, WezTerm, Alacritty, or export COLORTERM=truecolor",
        )

    tier, tier_reason = detect_glyph_tier()
    from aniterm.cinema import (
        _has_gui_display,
        _is_interactive_tty,
        _is_ssh,
        _local_u16_font_family,
        detect_cinema_launcher,
        is_cinema_ready,
    )

    cinema_launcher = detect_cinema_launcher()
    cols, rows = shutil.get_terminal_size((80, 24))
    cinema_ready, _, _, _ = is_cinema_ready(size=(cols, rows))
    local_gui_tty = _is_interactive_tty() and _has_gui_display(os.environ) and not _is_ssh(os.environ)

    if tier == "full" or (tier == "octants" and (cinema_ready or cinema_launcher is not None or not local_gui_tty)):
        add("glyphs", "ok", f"Auto glyph tier: {tier} ({tier_reason})")
    elif cinema_launcher is not None:
        launcher = cinema_launcher[0]
        u16_fam = _local_u16_font_family()
        if launcher == "wt" or u16_fam is not None:
            add(
                "glyphs",
                "ok",
                f"Current tab tier: {tier} — Cinema Window ({launcher}) auto-upgrades to full 739 glyphs on play/demo",
            )
        elif launcher in ("ghostty", "kitty"):
            add(
                "glyphs",
                "ok",
                f"Current tab tier: {tier} — Cinema Window ({launcher}) auto-upgrades to octants (306 glyphs); install Cascadia Mono for full 739",
            )
        elif launcher == "wezterm":
            add(
                "glyphs",
                "ok",
                f"Current tab tier: {tier} — Cinema Window (wezterm) renders sextants (no Unicode-16 font found); install Cascadia Mono for full 739",
                fix="Install Cascadia Mono >= 2404.23 for full 739 glyphs",
            )
        else:
            add(
                "glyphs",
                "ok",
                f"Current tab tier: {tier} — Cinema Window ({launcher}) renders blocks (no Unicode-16 font found); install Cascadia Mono for full 739",
                fix="Install Cascadia Mono >= 2404.23 for full 739 glyphs",
            )
    else:
        add(
            "glyphs",
            "warn",
            f"Auto glyph tier: {tier} ({tier_reason})",
            fix="Install Cascadia Mono >= 2404.23 or use Windows Terminal / Ghostty / Kitty / WezTerm for Cinema Mode",
        )

    if vte:
        add("vte", "warn", f"VTE terminal detected (VTE_VERSION={vte}) — lacks ?2026 sync output (minor tearing possible)")

    enc = locale.getpreferredencoding(False)
    io_override = (os.environ.get("PYTHONIOENCODING") or "").strip()
    io_enc = io_override.split(":", 1)[0].strip()
    if io_enc and "utf" not in io_enc.lower():
        io_fix = "Remove-Item Env:PYTHONIOENCODING" if sys.platform == "win32" else "unset PYTHONIOENCODING"
        add("utf8", "warn", f"Non-UTF-8 PYTHONIOENCODING ({io_override})", fix=io_fix)
    elif sys.platform == "win32":
        stdout_enc = getattr(sys.stdout, "encoding", None) or ""
        legacy_stdio = bool(os.environ.get("PYTHONLEGACYWINDOWSSTDIO"))
        if "utf" in enc.lower() and (not legacy_stdio or "utf" in stdout_enc.lower()):
            add("utf8", "ok", f"UTF-8 locale ({enc})")
        elif "utf" in stdout_enc.lower():
            add("utf8", "ok", "UTF-8 (Win32 console)")
        else:
            try:
                stdout_is_tty = bool(sys.stdout.isatty())
            except Exception:
                stdout_is_tty = False
            if not stdout_is_tty and not legacy_stdio:
                add("utf8", "ok", f"UTF-8 (Win32 console; piped output {stdout_enc or enc})")
            else:
                win_fix = (
                    "Remove-Item Env:PYTHONLEGACYWINDOWSSTDIO; $env:PYTHONUTF8=1"
                    if legacy_stdio
                    else "$env:PYTHONUTF8=1"
                )
                add("utf8", "warn", f"Non-UTF-8 Windows console ({stdout_enc or enc})", fix=win_fix)
    elif "utf" in enc.lower():
        add("utf8", "ok", f"UTF-8 locale ({enc})")
    else:
        add("utf8", "warn", f"Non-UTF-8 locale ({enc})", fix="export LANG=C.UTF-8")

    if cinema_ready:
        add("grid", "ok", f"Cinema grid ready ({cols}x{rows}, {tier})")
    elif cinema_launcher is not None:
        kind = cinema_launcher[0]
        add(
            "grid",
            "ok",
            f"Terminal size {cols}x{rows} — auto-launches maximized 6pt Cinema Window ({kind}) on play/demo",
        )
    elif local_gui_tty and (cols < 160 or rows < 45):
        add(
            "grid",
            "warn",
            f"Terminal size {cols}x{rows} is below 160x45 Cinema Mode (no auto-launcher detected)",
            fix="Zoom out (Cmd/Ctrl+-) to >=160x45 with Cascadia Mono, or install Windows Terminal / Ghostty / Kitty / WezTerm",
        )
    elif rows >= MIN_ROWS:
        tip = " — zoom to 6 pt (~288x81) for sharpest anime line art" if cols < 200 else " (high-density grid!)"
        add("grid", "ok", f"Terminal size {cols}x{rows}{tip}")
    else:
        add("grid", "fail", f"Terminal too small ({cols}x{rows}; need >= {MIN_ROWS} rows)", fix="Maximize or zoom out your terminal")

    if mux:
        add("mux", "warn", "Running inside tmux/zellij/screen (ensure RGB passthrough; direct terminal gives sharpest sync)", fix="set -as terminal-features ',*:RGB'")

    # 6. Local weight cache (zero network I/O)
    csum = cache_summary(verify_sha=True)
    cached = [a for a in csum["assets"] if a["cached"]]
    bad = [a for a in cached if a["sha256_valid"] is False]
    if bad:
        names = ", ".join(a["name"] for a in bad)
        add("weights", "warn", f"Corrupted cached asset(s): {names}", fix=f"aniterm weights clean && aniterm weights download {bad[0]['name']}")
    elif cached:
        names = ", ".join(a["name"] for a in cached)
        add("weights", "ok", f"Verified cached assets in {csum['cache_dir']}: {names}")
    else:
        add("weights", "ok", f"Weight cache ready ({csum['cache_dir']} — v3.2 will auto-download on first play)")

    # 7. Cached update status (zero network I/O)
    from aniterm.update import read_update_cache

    upd = read_update_cache(current_version=cur_ver)
    if upd and upd.get("update_available"):
        add(
            "update",
            "ok",
            f"Update available: aniterm {cur_ver} -> {upd['latest_version']} (cached)",
            fix="aniterm update",
        )
    elif upd and upd.get("latest_version"):
        add("update", "ok", f"aniterm {cur_ver} is up to date (latest {upd['latest_version']})")
    else:
        add("update", "ok", f"aniterm {cur_ver} (run `aniterm update --check` to check PyPI)")

    statuses = {c["status"] for c in checks}
    rc = 2 if "fail" in statuses else (1 if "warn" in statuses else 0)
    return checks, rc


_DOCTOR_SECTIONS = (
    ("Runtime & Acceleration", ("python", "c_libs", "cuda", "cuda_libs", "nvcc", "train_extras")),
    ("Media & Streaming", ("ffmpeg", "audio", "ffplay", "yt_dlp")),
    ("Terminal & Display", ("truecolor", "glyphs", "vte", "utf8", "grid", "mux")),
    ("Assets & Updates", ("weights", "update")),
)

_CHECK_LABELS = {
    "python": "Python",
    "c_libs": "Native C",
    "cuda": "Engine",
    "cuda_libs": "CUDA lib",
    "nvcc": "nvcc",
    "train_extras": "PyTorch",
    "ffmpeg": "ffmpeg",
    "audio": "Audio",
    "ffplay": "ffplay",
    "yt_dlp": "yt-dlp",
    "truecolor": "Color",
    "glyphs": "Glyphs",
    "vte": "VTE",
    "utf8": "Locale",
    "grid": "Grid",
    "mux": "Mux",
    "weights": "Weights",
    "update": "Version",
}


def render_font_swatch(color_mode="auto", stream=None):
    """7-line visual swatch card so users immediately spot broken truecolor or missing Unicode-16 glyphs."""
    target = stream if stream is not None else sys.stdout
    color_on = use_color(color_mode, target)
    st = Style(color_on, stream=target)
    pipe = st.dim("│" if st.unicode else "|")

    if color_on:
        ramp_cells = []
        n = 36
        for i in range(n):
            t = i / (n - 1)
            if t < 0.5:
                u = t * 2.0
                r, g, b = int(255 + (244 - 255) * u), int(122 + (63 - 122) * u), int(69 + (94 - 69) * u)
            else:
                u = (t - 0.5) * 2.0
                r, g, b = int(244 + (56 - 244) * u), int(63 + (189 - 63) * u), int(94 + (248 - 94) * u)
            ramp_cells.append(f"\x1b[48;2;{r};{g};{b}m ")
        ramp = "".join(ramp_cells) + "\x1b[0m"
    else:
        ramp = "[color disabled]" + (" " * 20)

    rows = [
        ("24-bit RGB", ramp, "smooth gradient?"),
        ("Blocks", "▀ ▄ █ ▌ ▐ ▘ ▝ ▖ ▗ ▞ ▛ ▜ ▙ ▟         ", "BMP blocks (16, universal)"),
        ("Sextants", "🬀 🬁 🬂 🬋 🬎 🬓 🬞 🬭 🬷 🬻                 ", "Unicode 13 sextants (76, U+1FB00)"),
        ("Octants", "𜴀 𜴅 𜴐 𜴥 𜵀 𜵕 𜶀 𜶪 𜷀 𜷥                 ", "Unicode 16 octants (306, Ghostty/Kitty)"),
        ("Wedges", "🬼 🬽 🬿 🭀 🭋 🭛 🭜 🭥 🭦 🭮                 ", "diagonal line art"),
        ("U16-Extra", "𜰡 𜸚 ⬒ ⬔ ⬕ ⬖ 𜸀 𜸅 𜸐 𜸥                 ", "Full Cinema Set (739, Cascadia Mono 2404+)"),
        ("VQ-1024α", "\ue001 \ue010 \ue040 \ue100 \ue200 \ue300                         ", "optional (needs AnitermVQ1024.ttf)"),
    ]
    sub = "no □ / ? diamonds = ready" if st.unicode else "no missing glyphs = ready"
    lines = [section_header("Visual Font & Color Self-Test", sub, style=st)]
    for label, sample, desc in rows:
        lines.append(f"  {st.dim(f'{label:<10}')} {pipe} {sample} {pipe} {st.dim(desc)}")
    return "\n".join(lines)


def run_doctor(version=None, as_json=False, show_swatch=True, color_mode="auto", stream=None):
    """Execute doctor checks, print report, and return exit code (0 ok, 1 warn, 2 fail)."""
    if version is None:
        from aniterm._constants import __version__
        version = __version__
    out = stream if stream is not None else sys.stdout
    checks, rc = collect_checks(version=version)
    if as_json:
        print(json.dumps({"version": version, "exit_code": rc, "checks": checks}, indent=2), file=out)
        return rc

    st = Style(use_color(color_mode, out), stream=out)
    if out.isatty():
        safe_print(format_wordmark(version, color_mode=color_mode, stream=out), file=out)
        print(file=out)
    else:
        safe_print(f"aniterm doctor (v{version})", file=out)
        print(file=out)

    by_key = {}
    for c in checks:
        by_key.setdefault(c["check"], []).append(c)

    emitted_keys = set()
    first_section = True

    def _print_group(title, items):
        nonlocal first_section
        if not items:
            return
        if not first_section:
            print(file=out)
        first_section = False
        safe_print(section_header(title, style=st), file=out)
        for c in items:
            if c["check"] == "update" and c["fix"]:
                icon = st.up() if st.enabled else "[UP]  "
            elif c["status"] == "ok":
                icon = st.ok() if st.enabled else "[OK]  "
            elif c["status"] == "warn":
                icon = st.warn() if st.enabled else "[WARN]"
            else:
                icon = st.fail() if st.enabled else "[FAIL]"
            label = _CHECK_LABELS.get(c["check"], c["check"])
            label_s = st.dim(f"{label:<9}")
            safe_print(f"  {icon}  {label_s}  {c['summary']}", file=out)
            if c["fix"]:
                pad_fix = " " * (15 if st.enabled else 20)
                safe_print(f"{pad_fix}{st.arrow()} {c['fix']}", file=out)

    for sec_title, keys in _DOCTOR_SECTIONS:
        sec_items = []
        for k in keys:
            if k in by_key:
                sec_items.extend(by_key[k])
                emitted_keys.add(k)
        _print_group(sec_title, sec_items)

    leftovers = [c for c in checks if c["check"] not in emitted_keys]
    _print_group("Other", leftovers)

    if show_swatch:
        print(file=out)
        safe_print(render_font_swatch(color_mode=color_mode, stream=out), file=out)
        safe_print(
            st.dim("  Tip: aniterm auto-launches a maximized 6pt Cascadia Mono Cinema Window on Windows Terminal / Ghostty / Kitty / WezTerm."),
            file=out,
        )

    n_warn = sum(1 for c in checks if c["status"] == "warn")
    n_fail = sum(1 for c in checks if c["status"] == "fail")
    print(file=out)
    safe_print(rule(60, style=st), file=out)
    if rc == 0:
        safe_print(f"{st.ok()} {st.bold('All systems ready!')}  {st.dim('Try:')} {st.bold('aniterm demo')}", file=out)
    elif rc == 1:
        w_lbl = f"{n_warn} warning{'s' if n_warn != 1 else ''}"
        safe_print(f"{st.warn()} {st.bold(f'Ready with {w_lbl}.')}  {st.dim('Try:')} {st.bold('aniterm demo')}", file=out)
    else:
        f_lbl = f"{n_fail} failing check{'s' if n_fail != 1 else ''}"
        safe_print(f"{st.fail()} {st.bold(f'{f_lbl} above — fix before running playback.')}", file=out)
    return rc
