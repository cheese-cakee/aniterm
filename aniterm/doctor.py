"""Environment self-diagnostics and visual Unicode-16 / truecolor swatch card (`aniterm doctor`).

Zero network I/O; checks Python, PyTorch + CUDA/MPS/ROCm, compiled C/CUDA extensions,
`ffmpeg`/`ffprobe`/`ffplay`, `yt-dlp`, terminal capabilities & glyph tier, and local weight cache status.
"""

import json
import locale
import os
import shutil
import sys
from pathlib import Path

from aniterm.glyphs import detect_glyph_tier
from aniterm.ui import Style, format_wordmark, use_color
from aniterm.weights import cache_summary

PKG_DIR = Path(__file__).resolve().parent
MIN_ROWS = 12


def _check_shlib(stem):
    for ext in (".so", ".dylib", ".dll"):
        p = PKG_DIR / f"{stem}{ext}"
        if p.is_file():
            return True, p.name
    return False, f"{stem}.so"


def collect_checks():
    """Run all local environment checks and return structured findings + exit code (0 ok, 1 warn, 2 blocker)."""
    checks = []

    def add(key, status, summary, detail="", fix=""):
        checks.append({"check": key, "status": status, "summary": summary, "detail": detail, "fix": fix})

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info >= (3, 12):
        add("python", "ok", f"Python {py_ver}")
    else:
        add("python", "warn", f"Python {py_ver} (< 3.12)", fix="Upgrade to Python 3.12+ for full compatibility")

    # 2. Native C extensions (Python fallbacks exist, so missing C libs are a warning on non-Linux or build hint)
    cpu_ok = []
    cpu_missing = []
    for stem in ("_ansi", "_player"):
        exists, name = _check_shlib(stem)
        (cpu_ok if exists else cpu_missing).append(name)
    audio_c_ok, audio_c_name = _check_shlib("_audio")
    if not cpu_missing:
        extra = f", {audio_c_name}" if audio_c_ok else ""
        add("c_libs", "ok", f"C extensions built ({', '.join(cpu_ok)}{extra})")
    else:
        add(
            "c_libs",
            "warn" if sys.platform == "win32" else "fail",
            f"Missing C extension(s): {', '.join(cpu_missing)}",
            fix="Build with: make cpu   (or: make all)",
        )

    cuda_ok = []
    cuda_missing = []
    for stem in ("_glyph_kernels", "_features_tc"):
        exists, name = _check_shlib(stem)
        (cuda_ok if exists else cuda_missing).append(name)
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)

    # 3. PyTorch + CUDA / ROCm / Apple Silicon MPS
    try:
        import torch

        is_rocm = bool(getattr(torch.version, "hip", None))
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if torch.cuda.is_available() and is_rocm:
            dev_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            add("cuda", "ok", f"AMD ROCm ready: {dev_name} ({vram_gb:.1f} GiB, PyTorch {torch.__version__})")
        elif torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            add("cuda", "ok", f"CUDA ready: {dev_name} (sm_{cap[0]}{cap[1]}, {vram_gb:.1f} GiB, PyTorch {torch.__version__})")
            if "gtx 16" in dev_name.lower() or cap < (7, 5):
                add(
                    "cuda_libs",
                    "warn",
                    f"{dev_name} lacks Turing+ Tensor Cores — will use optimized PyTorch CUDA fallback",
                )
            elif not cuda_missing:
                add("cuda_libs", "ok", f"CUDA kernels built ({', '.join(cuda_ok)})")
            else:
                add(
                    "cuda_libs",
                    "warn",
                    f"Missing CUDA kernel(s): {', '.join(cuda_missing)} (will fall back to PyTorch CUDA path)",
                    fix=f"PATH=/usr/local/cuda/bin:$PATH CUDA_ARCH=sm_{cap[0]}{cap[1]} make cuda",
                )
        elif has_mps:
            add("cuda", "ok", f"Apple Silicon MPS ready (PyTorch {torch.__version__} — optimized GEMM GPU path)")
        else:
            add(
                "cuda",
                "warn",
                f"No GPU accelerator (PyTorch {torch.__version__}; CPU fallback works at small grids)",
                fix="Install CUDA/MPS PyTorch for real-time 24+ fps playback",
            )
            if not cuda_missing:
                add("cuda_libs", "ok", f"CUDA kernels present ({', '.join(cuda_ok)})")
    except Exception as exc:
        add("cuda", "fail", f"PyTorch import failed: {exc}", fix="pip install -e .")

    if nvcc is None and cuda_missing and sys.platform.startswith("linux"):
        add("nvcc", "warn", "nvcc not found on PATH (needed only to build CUDA kernels from source)", fix="Install CUDA Toolkit or prebuilt wheel")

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
        add(
            "ffmpeg",
            "fail",
            f"Missing media binary: {', '.join(missing)}",
            fix="sudo apt install ffmpeg   # or: brew install ffmpeg",
        )
    if audio_c_ok:
        add("audio", "ok", f"Native C audio engine built ({audio_c_name}) — closed-loop volume/mute/sync ready")
    elif ffplay:
        add("ffplay", "ok", f"ffplay found ({ffplay}) — audio ready")
    else:
        add("ffplay", "warn", "Neither _audio.so nor ffplay found (video works; audio will auto-mute)", fix="Install ffmpeg with ffplay or build C audio")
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
    if tier in ("full", "octants"):
        add("glyphs", "ok", f"Auto glyph tier: {tier} ({tier_reason})")
    else:
        add(
            "glyphs",
            "warn",
            f"Auto glyph tier: {tier} ({tier_reason})",
            fix="Run `aniterm setup` for Cascadia Mono (unlocks all 739 glyphs) or pass `--glyphs full`",
        )

    if vte:
        add("vte", "warn", f"VTE terminal detected (VTE_VERSION={vte}) — lacks ?2026 sync output (minor tearing possible)")

    enc = locale.getpreferredencoding(False)
    if "utf" in enc.lower():
        add("utf8", "ok", f"UTF-8 locale ({enc})")
    else:
        add("utf8", "warn", f"Non-UTF-8 locale ({enc})", fix="export LANG=C.UTF-8")

    cols, rows = shutil.get_terminal_size((80, 24))
    if rows >= MIN_ROWS:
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

    statuses = {c["status"] for c in checks}
    rc = 2 if "fail" in statuses else (1 if "warn" in statuses else 0)
    return checks, rc


def render_font_swatch(color_mode="auto", stream=None):
    """7-line visual swatch card so users immediately spot broken truecolor or missing Unicode-16 glyphs."""
    target = stream if stream is not None else sys.stdout
    color_on = use_color(color_mode, target)
    st = Style(color_on)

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
        ramp = "[color disabled]"

    lines = [
        st.bold("Visual Font & Color Self-Test") + "  " + st.dim("(no □ / ? diamonds = ready!)"),
        f"  24-bit RGB │ {ramp} │ smooth gradient?",
        "  Blocks     │ ▀ ▄ █ ▌ ▐ ▘ ▝ ▖ ▗ ▞ ▛ ▜ ▙ ▟        │ --glyphs blocks (16, universal)",
        "  Sextants   │ 🬀 🬁 🬂 🬋 🬎 🬓 🬞 🬭 🬷 🬻              │ --glyphs sextants (76, U+1FB00)",
        "  Octants    │ 𜴀 𜴅 𜴐 𜴥 𜵀 𜵕 𜶀 𜶪 𜷀 𜷥              │ --glyphs octants (306, Ghostty/Kitty)",
        "  Wedges     │ 🬼 🬽 🬿 🭀 🭋 🭛 🭜 🭥 🭦 🭮              │ diagonal line art",
        "  U16-Extra  │ 𜰡 𜸚 ⬒ ⬔ ⬕ ⬖ 𜸀 𜸅 𜸐 𜸥              │ --glyphs full (739, Cascadia Mono 2404+)",
        "  VQ-1024α   │ \ue001 \ue010 \ue040 \ue100 \ue200 \ue300                  │ optional (needs AnitermVQ1024.ttf)",
    ]
    return "\n".join(lines)


def run_doctor(version="0.4.1", as_json=False, show_swatch=True, color_mode="auto", stream=None):
    """Execute doctor checks, print report, and return exit code (0 ok, 1 warn, 2 fail)."""
    out = stream if stream is not None else sys.stdout
    checks, rc = collect_checks()
    if as_json:
        print(json.dumps({"version": version, "exit_code": rc, "checks": checks}, indent=2), file=out)
        return rc

    from aniterm.ui import safe_print

    st = Style(use_color(color_mode, out))
    if out.isatty():
        safe_print(format_wordmark(version, color_mode=color_mode, stream=out), file=out)
        print(file=out)

    safe_print(st.bold("Environment Checks"), file=out)
    for c in checks:
        icon = st.ok() if c["status"] == "ok" else (st.warn() if c["status"] == "warn" else st.fail())
        safe_print(f"  {icon} {c['summary']}", file=out)
        if c["fix"]:
            arrow = st.cyan("→") if st.enabled else "->"
            safe_print(f"      {arrow} {c['fix']}", file=out)

    if show_swatch:
        print(file=out)
        safe_print(render_font_swatch(color_mode=color_mode, stream=out), file=out)
        safe_print(
            st.dim("  Tip: seeing □ on Octants/U16-Extra? aniterm auto-picks a zero-tofu tier, or run `aniterm setup`."),
            file=out,
        )

    print(file=out)
    if rc == 0:
        safe_print(f"{st.ok()} {st.bold('All systems ready!')} Try: {st.cyan('aniterm demo')}", file=out)
    elif rc == 1:
        safe_print(f"{st.warn()} {st.bold('Ready with warnings above.')} Try: {st.cyan('aniterm demo')}", file=out)
    else:
        safe_print(f"{st.fail()} {st.bold('Fix the failing check(s) above before running playback.')}", file=out)
    return rc
