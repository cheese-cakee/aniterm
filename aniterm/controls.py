"""Interactive mpv-style terminal playback controls, SGR mouse support, OSD toasts, and tear-free HUD formatting.

Strictly TTY-gated (with `/dev/tty` fallback when stdin carries piped video, plus Win32 `msvcrt` fallback)
so piped stdin, CI, and pytest never touch termios unexpectedly.
"""

import os
import re
import select
import sys

try:
    import termios
    import tty
except ImportError:  # pragma: no cover (non-POSIX)
    termios = None
    tty = None

try:
    import msvcrt  # pragma: no cover (Windows only)
except ImportError:
    msvcrt = None

_SGR_MOUSE_RE = re.compile(rb"^\x1b\[<(\d+);(\d+);(\d+)([Mm])")


def parse_key_bytes(data):
    """Parse raw terminal key bytes into a list of semantic playback action names / tuples."""
    if not data:
        return []
    actions = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i : i + 1]
        if b == b"\x1b":
            # Lone ESC -> quit (only when truly bare, never when prefixing SS3/Alt/CSI sequences).
            if i + 1 == n:
                actions.append("quit")
                i += 1
                continue
            nxt = data[i + 1 : i + 2]
            # CSI sequences: \x1b[...
            if nxt == b"[":
                # SGR mouse event: \x1b[<btn;col;rowM or m
                if i + 2 < n and data[i + 2 : i + 3] == b"<":
                    m = _SGR_MOUSE_RE.match(data[i:])
                    if m:
                        btn, col, row = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        pressed = m.group(4) == b"M"
                        if pressed:
                            if btn == 0:
                                actions.append(("mouse_click", col, row))
                            elif btn == 64:
                                actions.append("seek_fwd_5")
                            elif btn == 65:
                                actions.append("seek_back_5")
                        i += m.end()
                        continue
                # Shift+Arrow: \x1b[1;2C (right), \x1b[1;2D (left)
                if data[i : i + 6] == b"\x1b[1;2C":
                    actions.append("seek_fwd_1")
                    i += 6
                    continue
                if data[i : i + 6] == b"\x1b[1;2D":
                    actions.append("seek_back_1")
                    i += 6
                    continue
                if i + 2 < n:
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
                # Consume unknown/incomplete CSI up to final byte (0x40..0x7E) without quitting.
                j = i + 2
                while j < n and not (0x40 <= data[j] <= 0x7E):
                    j += 1
                i = min(n, j + 1)
                continue
            # SS3 sequences: \x1bO<ch> (application-mode arrows, F1-F4, Home/End)
            if nxt == b"O":
                if i + 2 < n:
                    code = data[i + 2 : i + 3]
                    if code == b"C":
                        actions.append("seek_fwd_5")
                    elif code == b"D":
                        actions.append("seek_back_5")
                    elif code == b"A":
                        actions.append("seek_fwd_60")
                    elif code == b"B":
                        actions.append("seek_back_60")
                    # F1-F4 (P/Q/R/S), Home/End (H/F), etc.: safely ignore instead of quitting.
                    i += 3
                else:
                    i = n
                continue
            # Alt+key (\x1b<c>) — consume safely without quitting.
            i += 2
            continue

        if b in (b" ", b"p", b"P"):
            actions.append("pause")
        elif b == b".":
            actions.append("step")
        elif b in (b"q", b"Q", b"\x03"):
            actions.append("quit")
        elif b in (b"m", b"M"):
            actions.append("mute")
        elif b == b"9":
            actions.append("vol_down")
        elif b == b"0":
            actions.append("vol_up")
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
        elif b in (b"v", b"V"):
            actions.append("sub_toggle")
        elif b in (b"j", b"J"):
            actions.append("sub_cycle")
        elif b == b"#":
            actions.append("audio_cycle")
        elif b == b">":
            actions.append("next_track")
        elif b == b"<":
            actions.append("prev_track")
        elif b in (b"l", b"L"):
            actions.append("loop_toggle")
        elif b == b"A":
            actions.append("ab_toggle")
        elif b == b"S":
            actions.append("screenshot")
        i += 1
    return actions


class KeyReader:
    """TTY-safe non-blocking raw-cbreak key reader with `/dev/tty` fallback, Windows support & SIGTSTP hygiene."""

    def __init__(self, stream=None, allow_dev_tty=False, mouse=False):
        self._stream = stream if stream is not None else sys.stdin
        self._allow_dev_tty = bool(allow_dev_tty)
        self._mouse = bool(mouse)
        self._fd = None
        self._owned_fd = False
        self._saved = None
        self._win_mode = False
        self.active = False

    def __enter__(self):
        if sys.platform == "win32" and msvcrt is not None:  # pragma: no cover (Windows)
            try:
                if self._stream.isatty():
                    self._win_mode = True
                    self.active = True
            except Exception:
                pass
            return self
        if termios is None or tty is None:
            return self
        try:
            fd = None
            if self._stream.isatty():
                fd = self._stream.fileno()
            elif self._allow_dev_tty:
                try:
                    fd = os.open("/dev/tty", os.O_RDONLY)
                    self._owned_fd = True
                except OSError:
                    fd = None
            if fd is None:
                return self
            self._saved = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            self._fd = fd
            self.active = True
        except Exception:
            if self._owned_fd and self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
            self._saved = None
            self._fd = None
            self._owned_fd = False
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
        if self._win_mode:
            self.active = True
            return
        if self._fd is not None and self._saved is not None and tty is not None:
            try:
                tty.setcbreak(self._fd)
                self.active = True
            except Exception:
                self.active = False

    def __exit__(self, exc_type, exc, tb):
        self.suspend()
        if self._owned_fd and self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
            self._owned_fd = False
        return False

    def poll(self, timeout=0.0):
        """Return list of parsed action strings ready on stdin without blocking beyond timeout."""
        if not self.active:
            return []
        if self._win_mode and msvcrt is not None:  # pragma: no cover (Windows)
            import time as _time

            deadline = _time.perf_counter() + max(0.0, float(timeout))
            buf = bytearray()
            while True:
                while msvcrt.kbhit():
                    ch = msvcrt.getch()
                    if ch in (b"\x00", b"\xe0") and msvcrt.kbhit():
                        ext = msvcrt.getch()
                        arrow = {b"M": b"\x1b[C", b"K": b"\x1b[D", b"H": b"\x1b[A", b"P": b"\x1b[B"}.get(ext)
                        if arrow:
                            buf.extend(arrow)
                    else:
                        buf.extend(ch)
                if buf or _time.perf_counter() >= deadline:
                    break
                _time.sleep(0.005)
            return parse_key_bytes(bytes(buf))
        if self._fd is None:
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
        # If an incomplete escape prefix arrived, wait 15 ms once to coalesce split CSI/SS3 sequences.
        if data.endswith((b"\x1b", b"\x1b[", b"\x1bO")):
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


def format_help_modal_bytes(term_rows, term_cols):
    """Render a clean centered keybind reference modal overlay inside the current terminal."""
    lines = [
        " aniterm controls ",
        " [Space] Pause / resume (p)         [.]  Step +1 frame ",
        " [<-/->] Seek +/-5s (Shift:1s)      [Up/Down] Seek +/-60s ",
        " [m] Mute     [9 / 0] Volume +/-5%  [#]  Next audio track ",
        " [v] Subtitles on/off               [j]  Next subtitle track ",
        " [k / K] Steady bias +/-0.5         [+/-] A/V sync +/-25ms ",
        " [< / >] Prev / next playlist       [l]  Loop on/off ",
        " [A] A/B split compare              [S]  Save frame snapshot ",
        " [i] Toggle HUD   [?] Close help    [q / Esc] Quit ",
    ]
    box_w = min(max(20, term_cols - 2), max(len(line) for line in lines) + 2)
    box_h = min(max(3, term_rows - 2), len(lines) + 2)
    top_r = max(1, (term_rows - box_h) // 2 + 1)
    left_c = max(1, (term_cols - box_w) // 2 + 1)
    inner_w = box_w - 2
    out = []
    # Top border
    title = lines[0][:inner_w]
    bar_l = max(0, (inner_w - len(title)) // 2)
    bar_r = max(0, inner_w - len(title) - bar_l)
    top_str = "┌" + ("─" * bar_l) + title + ("─" * bar_r) + "┐"
    out.append(f"\x1b[{top_r};{left_c}H\x1b[0;38;2;240;246;252;48;2;13;17;23m{top_str}")
    body_lines = lines[1 : box_h - 1]
    for idx, line in enumerate(body_lines, start=1):
        padded = line[:inner_w].ljust(inner_w)
        out.append(f"\x1b[{top_r + idx};{left_c}H\x1b[0;38;2;201;209;217;48;2;13;17;23m│{padded}│")
    bot_str = "└" + ("─" * inner_w) + "┘"
    out.append(f"\x1b[{top_r + len(body_lines) + 1};{left_c}H\x1b[0;38;2;240;246;252;48;2;13;17;23m{bot_str}\x1b[0m")
    return "".join(out).encode("utf-8", errors="replace"), list(range(top_r - 1, top_r + len(body_lines) + 1))


def format_hud_bytes(
    term_rows,
    term_cols,
    *,
    grid_rows,
    grid_cols,
    media_pos_s=0.0,
    duration_s=None,
    paused=False,
    muted=False,
    audio_enabled=False,
    volume=100,
    keep_bias=0.0,
    av_offset_ms=0.0,
    fps_val=0.0,
    render_ms_med=0.0,
    kb_med=0.0,
    show_hud=False,
    show_help=False,
    toast="",
    title="",
    sub_label="",
    ab_mode=False,
):
    """Build synchronized bottom-row HUD / scrub bar / toast / help overlay bytes (empty if hidden)."""
    if show_help:
        modal, _ = format_help_modal_bytes(term_rows, term_cols)
        return modal
    if not (show_hud or paused or toast):
        return b""
    row = max(1, int(term_rows))
    width = max(1, int(term_cols))

    if toast and not (show_hud or paused):
        msg = f" {toast} "
        if duration_s and duration_s > 0:
            frac = max(0.0, min(1.0, media_pos_s / duration_s))
            time_s = f" {_fmt_time(media_pos_s)} / {_fmt_time(duration_s)} "
            bar_w = max(8, min(32, width - len(msg) - len(time_s) - 4))
            filled = int(round(frac * bar_w))
            bar = "[" + ("█" * filled) + ("░" * (bar_w - filled)) + "]"
            text = f"{msg}{bar}{time_s}"
        else:
            text = msg
        clipped = text[:width].ljust(width)
        return f"\x1b[{row};1H\x1b[0;38;2;240;246;252;48;2;22;27;34m{clipped}\x1b[0m".encode("utf-8", errors="replace")

    state = "PAUSED" if paused else "PLAY"
    if not audio_enabled or muted:
        audio_s = "MUTE"
    else:
        audio_s = f"VOL {int(volume)}%"
    time_part = (
        f"{_fmt_time(media_pos_s)}/{_fmt_time(duration_s)}"
        if (duration_s and duration_s > 0)
        else _fmt_time(media_pos_s)
    )
    bar_part = ""
    if duration_s and duration_s > 0 and width >= 72:
        frac = max(0.0, min(1.0, media_pos_s / duration_s))
        bar_w = 14
        filled = int(round(frac * bar_w))
        bar_part = f" [{'█' * filled}{'░' * (bar_w - filled)}]"
    extras = []
    if ab_mode:
        extras.append("A/B")
    if sub_label:
        extras.append(f"SUB:{sub_label}")
    if toast:
        extras.append(toast)
    extra_s = (" | " + " | ".join(extras)) if extras else ""
    prefix = f" {title[:22]} |" if title else " aniterm |"
    text = (
        f"{prefix} {state} {time_part}{bar_part} | {grid_cols}x{grid_rows} | "
        f"{fps_val:4.1f} fps ({render_ms_med:.1f}ms) | {kb_med:.0f}KB/f | "
        f"keep={keep_bias:+.1f} | av={av_offset_ms:+.0f}ms | {audio_s}{extra_s} | [?] keys "
    )

    clipped = text[:width].ljust(width)
    return f"\x1b[{row};1H\x1b[0;7m{clipped}\x1b[0m".encode("utf-8", errors="replace")
