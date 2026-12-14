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


def supports_unicode(stream=None, env=None) -> bool:
    """Return True when the target stream/locale can safely render UTF-8 symbols and box drawing."""
    target = stream if stream is not None else sys.stdout
    enc = (getattr(target, "encoding", None) or "").lower()
    if enc:
        return "utf" in enc
    e = os.environ if env is None else env
    lang = (e.get("LC_ALL") or e.get("LC_CTYPE") or e.get("LANG") or "").strip().lower()
    if lang in ("c", "posix"):
        return False
    return True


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
    """Zero-dependency semantic terminal styler with 4-tier maroon brand accent + NO_COLOR safety."""

    def __init__(self, enabled=True, *, stream=None, env=None):
        self.enabled = bool(enabled)
        self._env = env
        self.unicode = supports_unicode(stream=stream, env=env)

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

    def accent(self, text):
        """Style text with aniterm's 4-tier maroon brand accent (#B01C33 -> 256:124 -> ANSI 31 -> plain)."""
        if not self.enabled:
            return str(text)
        prefix = _maroon_prefix(self._env)
        return f"{prefix}{text}\x1b[0m"

    def accent_bold(self, text):
        """Bold maroon brand accent (avoids 1;31 bright-pink shift on 16-color terminals)."""
        if not self.enabled:
            return str(text)
        prefix = _maroon_prefix(self._env)
        if prefix == "\x1b[31m":
            return f"\x1b[31m{text}\x1b[0m"
        return f"{prefix}\x1b[1m{text}\x1b[0m"

    def ok(self, text="✓"):
        if not self.enabled:
            return "[OK]"
        sym = text if self.unicode else "OK"
        return self.green(sym)

    def warn(self, text="!"):
        return self.yellow(text) if self.enabled else "[WARN]"

    def fail(self, text="✗"):
        if not self.enabled:
            return "[FAIL]"
        sym = text if self.unicode else "X"
        return self.red(sym)

    def dot(self, text="·"):
        sym = text if self.unicode else "-"
        return self.dim(sym) if self.enabled else sym

    def up(self, text="↑"):
        if not self.enabled:
            return "^"
        sym = text if self.unicode else "^"
        return self.accent(sym)

    def arrow(self):
        if not self.enabled:
            return "->"
        return self.accent("→") if self.unicode else self.accent("->")

    def sep(self):
        return self.dim("·" if self.unicode else "-")

    def bar(self):
        if not self.enabled:
            return ""
        return self.accent("▎" if self.unicode else "|")


def _resolve_style(color_mode="auto", stream=None, style=None, env=None):
    if style is not None:
        return style
    target = stream if stream is not None else sys.stdout
    return Style(use_color(color_mode, target), stream=target, env=env)


def accent(text, *, color_mode="auto", stream=None, style=None, env=None):
    """Apply aniterm's maroon brand accent (#B01C33 / 256 / 16 / plain) to text."""
    return _resolve_style(color_mode, stream, style, env).accent(text)


def bold(text, *, color_mode="auto", stream=None, style=None, env=None):
    """Apply bold SGR styling to text (respecting NO_COLOR and color_mode)."""
    return _resolve_style(color_mode, stream, style, env).bold(text)


def dim(text, *, color_mode="auto", stream=None, style=None, env=None):
    """Apply subtle dim SGR styling to text (respecting NO_COLOR and color_mode)."""
    return _resolve_style(color_mode, stream, style, env).dim(text)


def rule(width=56, *, color_mode="auto", stream=None, style=None, env=None):
    """Render a subtle horizontal divider rule (Unicode '─' with ASCII '-' fallback)."""
    st = _resolve_style(color_mode, stream, style, env)
    ch = "─" if st.unicode else "-"
    return st.dim(ch * max(1, int(width)))


SECTION_JP: dict[str, str] = {
    "Usage": "使い方",
    "Commands": "コマンド",
    "Examples": "例",
    "Options": "オプション",
    "Hub shortcuts": "ショートカット",
    "Watch History": "視聴履歴",
    "Runtime & Acceleration": "ランタイム",
    "Media & Streaming": "メディア",
    "Terminal & Display": "ターミナル",
    "Assets & Updates": "アセット",
    "Other": "その他",
    "Visual Font & Color Self-Test": "表示テスト",
    "Cinema Mode Terminal Setup": "シネマ設定",
    "Fragment Preview": "プレビュー",
    "Weights & Assets": "モデル",
}


def section_header(title, subtitle="", *, jp=None, color_mode="auto", stream=None, style=None, env=None):
    """Render a cohesive maroon-accented section header with optional Japanese translation and dim subtitle."""
    st = _resolve_style(color_mode, stream, style, env)
    jp_text = SECTION_JP.get(title, "") if jp is None else str(jp)
    jp_part = f"  {st.accent(jp_text)}" if (jp_text and st.unicode) else ""
    sub = f"  {st.dim(subtitle)}" if subtitle else ""
    if not st.enabled:
        return f"{title}{jp_part}{sub}"
    return f"{st.bar()} {st.bold(title)}{jp_part}{sub}"


def kv_row(key, value, *, width=10, indent=2, color_mode="auto", stream=None, style=None, env=None):
    """Render an aligned key-value metadata row with dim label and padded columns."""
    st = _resolve_style(color_mode, stream, style, env)
    pad = " " * max(0, int(indent))
    label = f"{str(key):<{int(width)}}"
    return f"{pad}{st.dim(label)}  {value}"


def format_bytes(n):
    """Format a byte count into human-readable B / KiB / MiB / GiB."""
    n = int(n)
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MiB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def format_duration(seconds):
    """Format seconds into crisp m:ss or h:mm:ss timestamps."""
    secs = max(0, int(round(float(seconds))))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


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
    st = Style(use_color(color_mode, target), stream=target)
    if not st.enabled:
        return f"aniterm v{version} - pure UTF-8 neural terminal video renderer"
    prefix = _maroon_prefix()
    cols = shutil.get_terminal_size((80, 24)).columns
    if cols < 66:
        brand = f"{prefix}\x1b[1maniterm\x1b[0m" if prefix != "\x1b[31m" else "\x1b[31maniterm\x1b[0m"
        return f"{brand} {st.dim(f'v{version} - pure UTF-8 neural terminal video renderer')}"

    # Uniform deep maroon across all 5 rows (24-bit RGB -> 256-color -> ANSI 31 fallback).
    lines = [f"{prefix}{line}\x1b[0m" for line in WORDMARK_LINES]
    lines.append(f"  {st.bold(f'v{version}')}  {st.sep()}  {st.dim('pure UTF-8 neural terminal video renderer (CUDA + RL)')}")
    return "\n".join(lines)


def format_error(what, fix=None, color_mode="auto", stream=None):
    """Format an actionable clig.dev-style error: what failed + concrete copy-paste fix."""
    target = stream if stream is not None else sys.stderr
    st = Style(use_color(color_mode, target), stream=target)
    prefix = st.fail("✗") if st.enabled else "error:"
    lines = [f"{prefix} {st.bold(what)}"]
    if fix:
        lines.append(f"  {st.arrow()} {fix}")
    return "\n".join(lines)
