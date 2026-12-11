"""Zero-dependency terminal styling, NO_COLOR/FORCE_COLOR handling, and interactive wordmark for aniterm."""

import os
import shutil
import sys

# Clean 5-row solid-block wordmark (52 columns — safely fits inside 80-col terminals; zero half-block seams).
WORDMARK_LINES = (
    "  ███╗  ███╗   ██╗██╗████████╗███████╗██████╗ ███╗   ███╗",
    " ██╔██╗ ████╗  ██║██║╚══██╔══╝██╔════╝██╔══██╗████╗ ████║",
    "███████╗██╔██╗ ██║██║   ██║   █████╗  ██████╔╝██╔████╔██║",
    "██╔══██║██║╚██╗██║██║   ██║   ██╔══╝  ██╔══██╗██║╚██╔╝██║",
    "██║  ██║██║ ╚████║██║   ██║   ███████╗██║  ██║██║ ╚═╝ ██║",
)
# Wait: solid full-block + clean box-shadow (width = 57 cols, strictly wcwidth == 1).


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
    cols = shutil.get_terminal_size((80, 24)).columns
    if cols < 66:
        return f"{st.bold('aniterm')} {st.dim(f'v{version}')} - pure UTF-8 neural terminal video renderer"

    # ANSI 16 semantic gradient across rows (magenta -> red/coral -> cyan) so it reads nicely on dark & light themes.
    row_codes = ("35", "31", "33", "36", "34")
    lines = [f"\x1b[1;{code}m{line}\x1b[0m" for code, line in zip(row_codes, WORDMARK_LINES)]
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
