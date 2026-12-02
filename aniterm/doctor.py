"""Environment self-diagnostics and visual Unicode-16 / truecolor swatch card (`aniterm doctor`).

Zero network I/O; checks Python, PyTorch + CUDA, compiled C/CUDA `.so` extensions,
`ffmpeg`/`ffprobe`/`ffplay`, terminal capabilities (`COLORTERM`, UTF-8, grid size),
and local weight cache status.
"""

import json
import locale
import os
import shutil
import sys
from pathlib import Path

from aniterm.ui import Style, format_wordmark, use_color
from aniterm.weights import cache_summary

PKG_DIR = Path(__file__).resolve().parent
MIN_ROWS = 12


def _check_so(name):
    p = PKG_DIR / name
    return p.is_file(), str(p)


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

    # 2. Native C & CUDA extensions
    cpu_ok = []
    cpu_missing = []
    for lib in ("_ansi.so", "_player.so"):
        exists, _ = _check_so(lib)
        (cpu_ok if exists else cpu_missing).append(lib)
    if not cpu_missing:
        add("c_libs", "ok", f"C extensions built ({', '.join(cpu_ok)})")
    else:
        add(
            "c_libs",
            "fail",
            f"Missing C extension(s): {', '.join(cpu_missing)}",
            fix="Build with: make cpu   (or: make all)",
        )

    cuda_ok = []
    cuda_missing = []
    for lib in ("_glyph_kernels.so", "_features_tc.so"):
        exists, _ = _check_so(lib)
        (cuda_ok if exists else cuda_missing).append(lib)
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)

    # 3. PyTorch + CUDA
    try:
        import torch

        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            add("cuda", "ok", f"CUDA ready: {dev_name} (sm_{cap[0]}{cap[1]}, {vram_gb:.1f} GiB, PyTorch {torch.__version__})")
            if not cuda_missing:
                add("cuda_libs", "ok", f"CUDA kernels built ({', '.join(cuda_ok)})")
            else:
                add(
                    "cuda_libs",
                    "warn",
                    f"Missing CUDA kernel(s): {', '.join(cuda_missing)} (will fall back to slower PyTorch path)",
                    fix=f"PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST={cap[0]}.{cap[1]} make cuda",
                )
        else:
            add(
                "cuda",
                "warn",
                f"CUDA unavailable (PyTorch {torch.__version__}; CPU fallback works but is slower)",
                fix="Install CUDA-enabled PyTorch if you have an NVIDIA GPU",
            )
            if not cuda_missing:
                add("cuda_libs", "ok", f"CUDA kernels present ({', '.join(cuda_ok)})")
    except Exception as exc:
        add("cuda", "fail", f"PyTorch import failed: {exc}", fix="pip install -e .")

    if nvcc is None and cuda_missing:
        add("nvcc", "warn", "nvcc not found on PATH (needed only to build CUDA kernels)", fix="Install CUDA Toolkit or run 'make cpu'")

    # 4. Media binaries
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    ffplay = shutil.which("ffplay")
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
    if ffplay:
        add("ffplay", "ok", f"ffplay found ({ffplay}) — --audio ready")
    else:
        add("ffplay", "warn", "ffplay not found (video works, --audio will be unavailable)", fix="Install ffmpeg with ffplay")

    # 5. Terminal capabilities
    colorterm = os.environ.get("COLORTERM", "")
    term = os.environ.get("TERM", "")
    wt = bool(os.environ.get("WT_SESSION"))
    mux = os.environ.get("TMUX") or os.environ.get("STY")
    if colorterm.lower() in ("truecolor", "24bit") or wt:
        extra = " (Windows Terminal)" if wt else ""
        add("truecolor", "ok", f"24-bit truecolor detected (COLORTERM={colorterm or 'WT_SESSION'}, TERM={term}){extra}")
    else:
        add(
            "truecolor",
            "warn",
            f"COLORTERM={colorterm!r} (TERM={term!r}) — truecolor not advertised",
            fix="Use Windows Terminal, Ghostty, Kitty, WezTerm, Alacritty, or export COLORTERM=truecolor",
        )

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
        add("mux", "warn", "Running inside tmux/screen (ensure truecolor passthrough is enabled)", fix="set -as terminal-features ',*:RGB'")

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
    """6-line visual swatch card so users immediately spot broken truecolor or missing Unicode-16 glyphs."""
    target = stream if stream is not None else sys.stdout
    color_on = use_color(color_mode, target)
    st = Style(color_on)

    # 24-bit smooth sunset-to-cyan gradient bar (36 cells)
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
        "  Blocks     │ ▀ ▄ █ ▌ ▐ ▁ ▂ ▃ ▅ ▆ ▇ ░ ▒ ▓        │ half & eighth blocks",
        "  Sextants   │ 🬀 🬁 🬂 🬋 🬎 🬓 🬞 🬭 🬷 🬻              │ U+1FB00..1FB3B",
        "  Octants    │ 𜴀 𜴅 𜴐 𜴥 𜵀 𜵕 𜶀 𜶪 𜷀 𜷥              │ Unicode 16 (Cascadia Mono)",
        "  Wedges     │ 🬼 🬽 🬿 🭀 🭋 🭛 🭜 🭥 🭦 🭮              │ diagonal line art",
        "  VQ-1024α   │ \ue001 \ue010 \ue040 \ue100 \ue200 \ue300                  │ optional (needs AnitermVQ1024.ttf)",
    ]
    return "\n".join(lines)


def run_doctor(version="0.3.2", as_json=False, show_swatch=True, color_mode="auto", stream=None):
    """Execute doctor checks, print report, and return exit code (0 ok, 1 warn, 2 fail)."""
    out = stream if stream is not None else sys.stdout
    checks, rc = collect_checks()
    if as_json:
        print(json.dumps({"version": version, "exit_code": rc, "checks": checks}, indent=2), file=out)
        return rc

    st = Style(use_color(color_mode, out))
    if out.isatty():
        print(format_wordmark(version, color_mode=color_mode, stream=out), file=out)
        print(file=out)

    print(st.bold("Environment Checks"), file=out)
    for c in checks:
        icon = st.ok() if c["status"] == "ok" else (st.warn() if c["status"] == "warn" else st.fail())
        print(f"  {icon} {c['summary']}", file=out)
        if c["fix"]:
            arrow = st.cyan("→") if st.enabled else "->"
            print(f"      {arrow} {c['fix']}", file=out)

    if show_swatch:
        print(file=out)
        print(render_font_swatch(color_mode=color_mode, stream=out), file=out)
        print(
            st.dim("  Tip: seeing □ or ? diamonds on Octants/Wedges? Run `aniterm setup` for Cascadia Mono."),
            file=out,
        )

    print(file=out)
    if rc == 0:
        print(f"{st.ok()} {st.bold('All systems ready!')} Try: {st.cyan('aniterm demo')}", file=out)
    elif rc == 1:
        print(f"{st.warn()} {st.bold('Ready with warnings above.')} Try: {st.cyan('aniterm demo')}", file=out)
    else:
        print(f"{st.fail()} {st.bold('Fix the failing check(s) above before running playback.')}", file=out)
    return rc
