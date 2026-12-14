"""Zero-dependency terminal styling, NO_COLOR/FORCE_COLOR handling, and interactive wordmark for aniterm."""

import os
import shutil
import sys

# Clean 5-row solid-block wordmark (57 columns, strictly wcwidth == 1 — safely fits inside 80-col terminals; zero half-block seams).
WORDMARK_LINES = (
    "  ███╗  ███╗   ██╗██╗████████╗███████╗██████╗ ███╗   ███╗",
    " ██╔██╗ ████╗  ██║██║╚══██╔══╝██╔════╝██╔══██╗████╗ ████║",
    "███████╗██╔██╗ ██║██║   ██║   █████╗  ██████╔╝██╔████╔██║",
    "██╔══██║██║╚██╗██║██║   ██║   ██╔══╝  ██╔══██╗██║╚██╔╝██║",
    "██║  ██║██║ ╚████║██║   ██║   ███████╗██║  ██║██║ ╚═╝ ██║",
)

# Deep wine/burgundy maroon (#B01C33 — WCAG AA 3.06:1 on #000, 6.86:1 on #FFF).
WORDMARK_MAROON_RGB = (176, 28, 51)

_TRUECOLOR_TERM_PROGRAMS = frozenset(
    ("ghostty", "wezterm", "iterm.app", "vscode", "alacritty", "hyper", "rio", "warpterminal")
)


def supports_truecolor(env=None) -> bool:
    """Return True when the terminal environment supports 24-bit RGB SGR sequences."""
    e = os.environ if env is None else env
    if e.get("COLORTERM", "").strip().lower() in ("truecolor", "24bit"):
        return True
    term_program = e.get("TERM_PROGRAM", "").strip()
    if term_program.lower() == "apple_terminal":
        return False
    term = e.get("TERM", "").lower()
    if "direct" in term or "kitty" in term:
        return True
    if (
        e.get("WT_SESSION")
        or e.get("GHOSTTY_RESOURCES_DIR")
        or e.get("KITTY_WINDOW_ID")
        or e.get("WEZTERM_EXECUTABLE")
    ):
        return True
    return term_program.lower() in _TRUECOLOR_TERM_PROGRAMS


def supports_256color(env=None) -> bool:
    """Return True when the terminal environment supports xterm 256-color SGR sequences."""
    e = os.environ if env is None else env
    if "256color" in e.get("TERM", "").lower():
        return True
    return e.get("TERM_PROGRAM", "").strip().lower() == "apple_terminal"


def _maroon_prefix(env=None) -> str:
    """Return the best maroon ANSI foreground SGR prefix supported by the terminal."""
    if supports_truecolor(env):
        r, g, b = WORDMARK_MAROON_RGB
        return f"\x1b[38;2;{r};{g};{b}m"
    if supports_256color(env):
        return "\x1b[38;5;124m"
    # Plain ANSI 31 (never 1;31 — bold brightens to pink/bright red on many terminals).
    return "\x1b[31m"


def use_color(mode="auto", stream=None):
    """Decide whether to emit ANSI colors: --color=always|never > NO_COLOR > FORCE_COLOR > TERM=dumb > isatty()."""
    if mode == "always":
        return True
    if mode == "never":
        return False
    # no-color.org: any non-empty value disables color; empty NO_COLOR="" is ignored.
    if os.environ.get("NO_COLOR", "") != "":
        return False
    if os.environ.get("FORCE_COLOR", "") != "":
        return True
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    try:
        return bool(target.isatty())
    except Exception:
        return False


class Style:
    """Tiny ANSI 16 semantic styler (adapts automatically to dark & light terminal themes)."""

    def __init__(self, enabled=True):
        self.enabled = bool(enabled)

    def _wrap(self, code, text):
        if not self.enabled:
            return str(text)
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text):
        return self._wrap("1", text)

    def dim(self, text):
        return self._wrap("90", text)

    def cyan(self, text):
        return self._wrap("36", text)

    def green(self, text):
        return self._wrap("32", text)

    def yellow(self, text):
        return self._wrap("33", text)

    def red(self, text):
        return self._wrap("31", text)

    def magenta(self, text):
        return self._wrap("35", text)

    def ok(self, text="✓"):
        return self.green(text) if self.enabled else "[OK]"

    def warn(self, text="!"):
        return self.yellow(text) if self.enabled else "[WARN]"

    def fail(self, text="✗"):
        return self.red(text) if self.enabled else "[FAIL]"


def safe_print(text="", file=None, **kwargs):
    """Print text without crashing under LC_ALL=C / Windows cp1252 narrow encodings."""
    out = sys.stdout if file is None else file
    try:
        print(text, file=out, **kwargs)
    except UnicodeEncodeError:
        enc = getattr(out, "encoding", None) or "ascii"
        safe = str(text).encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, file=out, **kwargs)


def format_wordmark(version, color_mode="auto", stream=None):
    """Render the aniterm wordmark for interactive TTY views (degrades cleanly on <80 cols or non-color)."""
    target = stream if stream is not None else sys.stdout
    st = Style(use_color(color_mode, target))
    if not st.enabled:
        return f"aniterm v{version} - pure UTF-8 neural terminal video renderer"
    prefix = _maroon_prefix()
    cols = shutil.get_terminal_size((80, 24)).columns
    if cols < 66:
        brand = f"{prefix}\x1b[1maniterm\x1b[0m" if prefix != "\x1b[31m" else "\x1b[31maniterm\x1b[0m"
        return f"{brand} {st.dim(f'v{version} - pure UTF-8 neural terminal video renderer')}"

    # Uniform deep maroon across all 5 rows (24-bit RGB -> 256-color -> ANSI 31 fallback).
    lines = [f"{prefix}{line}\x1b[0m" for line in WORDMARK_LINES]
    lines.append(f"  {st.bold(f'v{version}')}  {st.dim('·')}  {st.dim('pure UTF-8 neural terminal video renderer (CUDA + RL)')}")
    return "\n".join(lines)


def format_error(what, fix=None, color_mode="auto", stream=None):
    """Format an actionable clig.dev-style error: what failed + concrete copy-paste fix."""
    target = stream if stream is not None else sys.stderr
    st = Style(use_color(color_mode, target))
    prefix = st.fail("✗") if st.enabled else "error:"
    lines = [f"{prefix} {st.bold(what)}"]
    if fix:
        arrow = st.cyan("→") if st.enabled else "->"
        lines.append(f"  {arrow} {fix}")
    return "\n".join(lines)
