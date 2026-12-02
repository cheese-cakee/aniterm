"""Interactive mpv-style terminal playback controls and tear-free HUD formatting.

Strictly TTY-gated (`sys.stdin.isatty()`) using `tty.setcbreak` + `select` + raw `os.read`
so piped stdin, CI, and pytest never touch termios.
"""

import os
import select
import sys

try:
    import termios
    import tty
except ImportError:  # pragma: no cover (non-POSIX)
    termios = None
    tty = None


def parse_key_bytes(data):
    """Parse raw terminal key bytes into a list of semantic playback action names."""
    if not data:
        return []
    actions = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i : i + 1]
        if b == b"\x1b":
            # CSI sequences: \x1b[...
            if i + 2 < n and data[i + 1 : i + 2] == b"[":
                # Shift+Arrow: \x1b[1;2C (right), \x1b[1;2D (left)
                if data[i : i + 6] == b"\x1b[1;2C":
                    actions.append("seek_fwd_1")
                    i += 6
                    continue
                if data[i : i + 6] == b"\x1b[1;2D":
                    actions.append("seek_back_1")
                    i += 6
                    continue
                code = data[i + 2 : i + 3]
                if code == b"C":
                    actions.append("seek_fwd_5")
                    i += 3
                    continue
                if code == b"D":
                    actions.append("seek_back_5")
                    i += 3
                    continue
                if code == b"A":
                    actions.append("seek_fwd_60")
                    i += 3
                    continue
                if code == b"B":
                    actions.append("seek_back_60")
                    i += 3
                    continue
                # Skip unknown CSI sequence up to final byte (0x40..0x7E)
                j = i + 2
                while j < n and not (0x40 <= data[j] <= 0x7E):
                    j += 1
                i = min(n, j + 1)
                continue
            # Bare Escape
            actions.append("quit")
            i += 1
            continue

        if b in (b" ", b"p", b"P"):
            actions.append("pause")
        elif b == b".":
            actions.append("step")
        elif b in (b"q", b"Q", b"\x03"):
            actions.append("quit")
        elif b in (b"m", b"M"):
            actions.append("mute")
        elif b in (b"+", b"=", b"]"):
            actions.append("av_plus")
        elif b in (b"-", b"_", b"["):
            actions.append("av_minus")
        elif b == b"k":
            actions.append("keep_plus")
        elif b == b"K":
            actions.append("keep_minus")
        elif b in (b"i", b"I", b"o", b"O"):
            actions.append("hud")
        elif b == b"?":
            actions.append("help")
        i += 1
    return actions


class KeyReader:
    """TTY-safe non-blocking raw-cbreak key reader with clean termios restoration & SIGTSTP support."""

    def __init__(self, stream=None):
        self._stream = stream if stream is not None else sys.stdin
        self._fd = None
        self._saved = None
        self.active = False

    def __enter__(self):
        if termios is None or tty is None:
            return self
        try:
            if not self._stream.isatty():
                return self
            fd = self._stream.fileno()
            self._saved = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            self._fd = fd
            self.active = True
        except Exception:
            self._saved = None
            self._fd = None
            self.active = False
        return self

    def suspend(self):
        """Restore terminal attributes before SIGTSTP (Ctrl-Z) or exit."""
        if self._fd is not None and self._saved is not None and termios is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            except Exception:
                pass
        self.active = False

    def resume(self):
        """Re-apply cbreak mode after SIGCONT."""
        if self._fd is not None and self._saved is not None and tty is not None:
            try:
                tty.setcbreak(self._fd)
                self.active = True
            except Exception:
                self.active = False

    def __exit__(self, exc_type, exc, tb):
        self.suspend()
        return False

    def poll(self, timeout=0.0):
        """Return list of parsed action strings ready on stdin without blocking beyond timeout."""
        if not self.active or self._fd is None:
            return []
        try:
            r, _, _ = select.select([self._fd], [], [], max(0.0, float(timeout)))
        except (OSError, ValueError):
            return []
        if not r:
            return []
        try:
            data = os.read(self._fd, 64)
        except OSError:
            return []
        if not data:
            return []
        # If a lone ESC arrived, wait 15 ms once to disambiguate bare Esc from CSI arrow sequences.
        if data == b"\x1b":
            try:
                r2, _, _ = select.select([self._fd], [], [], 0.015)
                if r2:
                    data += os.read(self._fd, 63)
            except OSError:
                pass
        return parse_key_bytes(data)


def _fmt_time(sec):
    s = max(0, int(sec))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def format_hud_bytes(
    term_rows,
    term_cols,
    *,
    grid_rows,
    grid_cols,
    media_pos_s=0.0,
    paused=False,
    muted=False,
    audio_enabled=False,
    keep_bias=0.0,
    av_offset_ms=0.0,
    fps_val=0.0,
    render_ms_med=0.0,
    kb_med=0.0,
    show_hud=False,
    show_help=False,
):
    """Build synchronized bottom-row HUD / help overlay bytes (empty bytes if hidden)."""
    if not (show_hud or show_help or paused):
        return b""
    row = max(1, int(term_rows))
    width = max(1, int(term_cols))

    if show_help:
        text = (
            " [Space] Pause  [.] Step  [<-/->] Seek 5s (Shift:1s)  [m] Mute  "
            "[k/K] Steady  [+/-] A/V ms  [i] HUD  [?] Close  [q] Quit "
        )
    else:
        state = "PAUSED" if paused else "PLAY"
        audio_s = "MUTE" if (not audio_enabled or muted) else "AUDIO"
        text = (
            f" aniterm | {state} {_fmt_time(media_pos_s)} | {grid_cols}x{grid_rows} | "
            f"{fps_val:4.1f} fps ({render_ms_med:.1f}ms) | {kb_med:.0f}KB/f | "
            f"keep={keep_bias:+.1f} | av={av_offset_ms:+.0f}ms | {audio_s} | [?] keys "
        )

    clipped = text[:width].ljust(width)
    # Paint inside the terminal's bottom row using reverse-video SGR and reset cleanly.
    return f"\x1b[{row};1H\x1b[0;7m{clipped}\x1b[0m".encode("utf-8", errors="replace")
