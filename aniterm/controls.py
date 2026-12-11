"""Interactive mpv-style terminal playback controls, SGR mouse support, OSD toasts, and tear-free HUD formatting.

Strictly TTY-gated (with `/dev/tty` fallback when stdin carries piped video, plus Win32 `msvcrt` fallback)
so piped stdin, CI, and pytest never touch termios unexpectedly.
"""

import functools
import os
import re
import select
import sys
import time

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

_SGR_MOUSE_RE = re.compile(rb"\x1b\[<(\d+);(\d+);(\d+)([Mm])")
_PASTE_START = b"\x1b[200~"
_PASTE_END = b"\x1b[201~"

_SINGLE_KEY_MAP = {
    ord(" "): "pause",
    ord("p"): "pause",
    ord("P"): "pause",
    ord("."): "step",
    ord("q"): "quit",
    ord("Q"): "quit",
    0x03: "quit",
    ord("m"): "mute",
    ord("M"): "mute",
    ord("9"): "vol_down",
    ord("0"): "vol_up",
    ord("+"): "av_plus",
    ord("="): "av_plus",
    ord("]"): "av_plus",
    ord("-"): "av_minus",
    ord("_"): "av_minus",
    ord("["): "av_minus",
    ord("k"): "keep_plus",
    ord("K"): "keep_minus",
    ord("i"): "hud",
    ord("I"): "hud",
    ord("o"): "hud",
    ord("O"): "hud",
    ord("?"): "help",
    ord("v"): "sub_toggle",
    ord("V"): "sub_toggle",
    ord("j"): "sub_cycle",
    ord("J"): "sub_cycle",
    ord("#"): "audio_cycle",
    ord(">"): "next_track",
    ord("<"): "prev_track",
    ord("l"): "loop_toggle",
    ord("L"): "loop_toggle",
    ord("A"): "ab_toggle",
    ord("S"): "screenshot",
}

_CSI_ARROW_MAP = {
    ord("C"): "seek_fwd_5",
    ord("D"): "seek_back_5",
    ord("A"): "seek_fwd_60",
    ord("B"): "seek_back_60",
}


def _parse_stream_bytes(data, *, hold_incomplete=False, in_paste=False):
    """Parse raw terminal bytes; returns `(actions, remaining_bytes, in_paste)` when `hold_incomplete=True`."""
    if not data:
        return [], b"", in_paste
    actions = []
    i = 0
    n = len(data)
    while i < n:
        if in_paste:
            # Ctrl-C always breaks out of a stuck/unterminated paste block.
            end_pos = data.find(_PASTE_END, i)
            ctrl_c = data.find(b"\x03", i)
            if ctrl_c != -1 and (end_pos == -1 or ctrl_c < end_pos):
                actions.append("quit")
                in_paste = False
                i = ctrl_c + 1
                continue
            if end_pos != -1:
                in_paste = False
                i = end_pos + len(_PASTE_END)
                continue
            if hold_incomplete:
                # Keep tail up to len(_PASTE_END)-1 bytes in case _PASTE_END is split across reads.
                keep = data[max(i, n - (len(_PASTE_END) - 1)) :]
                return actions, bytes(keep), True
            return actions, b"", False

        ch = data[i]
        if ch == 0x1B:
            if i + 1 == n:
                if hold_incomplete:
                    return actions, bytes(data[i:]), False
                actions.append("quit")
                i += 1
                continue
            nxt = data[i + 1]
            if nxt == 0x5B:  # '[' CSI sequence
                # Bracketed paste start: \x1b[200~
                if data[i : i + 6] == _PASTE_START:
                    in_paste = True
                    i += 6
                    continue
                if hold_incomplete and n - i < 6 and _PASTE_START.startswith(data[i:]):
                    return actions, bytes(data[i:]), False
                # Find CSI final byte (0x40..0x7E)
                j = i + 2
                while j < n and not (0x40 <= data[j] <= 0x7E):
                    j += 1
                if j >= n:
                    # Incomplete CSI sequence (e.g. split SGR mouse event)
                    if hold_incomplete and (n - i) < 48:
                        return actions, bytes(data[i:]), False
                    i = n
                    continue
                seq_end = j + 1
                if i + 2 < n and data[i + 2] == 0x3C:  # '<' SGR mouse
                    m = _SGR_MOUSE_RE.match(data, i, seq_end)
                    if m:
                        btn, col, row = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        if m.group(4) == b"M":
                            if btn == 0:
                                actions.append(("mouse_click", col, row))
                            elif btn == 64:
                                actions.append("seek_fwd_5")
                            elif btn == 65:
                                actions.append("seek_back_5")
                        i = seq_end
                        continue
                seq_len = seq_end - i
                if seq_len == 6 and data[i + 2 : i + 5] == b"1;2":
                    if data[i + 5] == ord("C"):
                        actions.append("seek_fwd_1")
                    elif data[i + 5] == ord("D"):
                        actions.append("seek_back_1")
                elif seq_len == 3:
                    act = _CSI_ARROW_MAP.get(data[i + 2])
                    if act:
                        actions.append(act)
                i = seq_end
                continue
            if nxt == 0x4F:  # 'O' SS3 sequence
                if i + 2 < n:
                    act = _CSI_ARROW_MAP.get(data[i + 2])
                    if act:
                        actions.append(act)
                    i += 3
                elif hold_incomplete:
                    return actions, bytes(data[i:]), False
                else:
                    i = n
                continue
            # Alt+key (\x1b<c>) — consume safely without quitting.
            i += 2
            continue

        act = _SINGLE_KEY_MAP.get(ch)
        if act is not None:
            actions.append(act)
        i += 1
    return actions, b"", in_paste


def parse_key_bytes(data):
    """Parse raw terminal key bytes into a list of semantic playback action names / tuples."""
    if not data:
        return []
    actions, _, _ = _parse_stream_bytes(bytes(data), hold_incomplete=False, in_paste=False)
    return actions


class KeyReader:
    """TTY-safe non-blocking raw-cbreak key reader with `/dev/tty` fallback, Windows support & SIGTSTP hygiene."""

    def __init__(self, stream=None, allow_dev_tty=False, mouse=False):
        self._stream = stream if stream is not None else sys.stdin
        self._allow_dev_tty = bool(allow_dev_tty)
        self._fd = None
        self._owned_fd = False
        self._saved = None
        self._win_mode = False
        self._poller = None
        self._buf = bytearray()
        self._pending_ts = 0.0
        self._in_paste = False
        self._paste_ts = 0.0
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
            if hasattr(select, "poll"):
                try:
                    p = select.poll()
                    p.register(fd, select.POLLIN)
                    self._poller = p
                except Exception:
                    self._poller = None
            self.active = True
        except Exception:
            if self._owned_fd and self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
            self._saved = None
            self._fd = None
            self._poller = None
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
        self._poller = None
        self._buf.clear()
        self._in_paste = False
        if self._owned_fd and self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
            self._owned_fd = False
        return False

    def _fd_ready(self, timeout_s):
        """Check whether self._fd has data without ever setting O_NONBLOCK on shared PTY stdin."""
        t = max(0.0, float(timeout_s))
        if self._poller is not None:
            try:
                ev = self._poller.poll(int(t * 1000.0))
                if not ev:
                    return False
                mask = ev[0][1]
                # macOS /dev/tty can return POLLNVAL under poll(2): fall back to select.select cleanly.
                if mask & (select.POLLNVAL | select.POLLERR):
                    self._poller = None
                elif mask & select.POLLHUP and not (mask & select.POLLIN):
                    return False
                else:
                    return bool(mask & select.POLLIN)
            except (OSError, ValueError):
                self._poller = None
        try:
            r, _, _ = select.select([self._fd], [], [], t)
            return bool(r)
        except (OSError, ValueError):
            return False

    def poll(self, timeout=0.0):
        """Return list of parsed action strings ready on stdin without blocking beyond timeout."""
        if not self.active:
            return []
        if self._win_mode and msvcrt is not None:  # pragma: no cover (Windows)
            deadline = time.perf_counter() + max(0.0, float(timeout))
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
                if buf or time.perf_counter() >= deadline:
                    break
                time.sleep(0.005)
            return parse_key_bytes(bytes(buf))
        if self._fd is None:
            return []

        now = time.perf_counter()
        # Expire stale paste state (2 s max) so a broken paste never traps controls.
        if self._in_paste and (now - self._paste_ts) > 2.0:
            self._in_paste = False
            self._buf.clear()

        wait_s = max(0.0, float(timeout))
        if self._buf and wait_s == 0.0:
            # Give split ESC/CSI sequences up to 15 ms before flushing bare ESC as quit.
            pass
        if self._fd_ready(wait_s):
            # Drain up to 4096 bytes using non-blocking poll(0) checks (never O_NONBLOCK on stdin!).
            read_total = 0
            while read_total < 4096:
                try:
                    chunk = os.read(self._fd, min(1024, 4096 - read_total))
                except OSError:
                    break
                if not chunk:
                    break
                self._buf.extend(chunk)
                read_total += len(chunk)
                if not self._fd_ready(0.0):
                    break
            now = time.perf_counter()
            if self._buf:
                self._pending_ts = now

        if not self._buf:
            return []

        was_paste = self._in_paste
        actions, rem, in_paste = _parse_stream_bytes(bytes(self._buf), hold_incomplete=True, in_paste=self._in_paste)
        self._buf[:] = rem
        self._in_paste = in_paste
        if in_paste and not was_paste:
            self._paste_ts = now

        # If a bare ESC or incomplete prefix arrived and no more bytes follow within 15 ms, flush it.
        if self._buf and not self._in_paste:
            if (now - self._pending_ts) >= 0.015 or (not self._fd_ready(0.015)):
                more_actions, _, _ = _parse_stream_bytes(bytes(self._buf), hold_incomplete=False, in_paste=False)
                self._buf.clear()
                actions.extend(more_actions)
            else:
                try:
                    chunk = os.read(self._fd, 1024)
                    if chunk:
                        self._buf.extend(chunk)
                        self._pending_ts = time.perf_counter()
                        more_actions, rem2, in_paste2 = _parse_stream_bytes(
                            bytes(self._buf), hold_incomplete=True, in_paste=self._in_paste
                        )
                        self._buf[:] = rem2
                        self._in_paste = in_paste2
                        actions.extend(more_actions)
                except OSError:
                    pass
        return actions


def _fmt_time(sec):
    s = max(0, int(sec))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _clip_pad_cols(text, width):
    """Clip and right-pad text to exact `width` display columns (CJK/wide-char safe; ASCII fast path)."""
    width = max(1, int(width))
    if text.isascii():
        return text[:width].ljust(width)
    from aniterm.subtitles import _disp_width

    out = []
    used = 0
    for ch in text:
        cw = _disp_width(ch)
        if used + cw > width:
            break
        out.append(ch)
        used += cw
    if used < width:
        out.append(" " * (width - used))
    return "".join(out)


@functools.lru_cache(maxsize=8)
def format_help_modal_bytes(term_rows, term_cols):
    """Render a clean centered keybind reference modal overlay inside the current terminal (cached)."""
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
    max_avail_w = max(4, int(term_cols) - 2)
    box_w = min(max_avail_w, max(len(line) for line in lines) + 2)
    box_h = min(max(3, int(term_rows) - 2), len(lines) + 2)
    top_r = max(1, (int(term_rows) - box_h) // 2 + 1)
    left_c = max(1, (int(term_cols) - box_w) // 2 + 1)
    inner_w = max(2, box_w - 2)
    out = []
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
    return "".join(out).encode("utf-8", errors="replace"), tuple(range(top_r - 1, top_r + len(body_lines) + 1))


_HUD_CACHE_KEY = None
_HUD_CACHE_VAL = b""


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
    """Build synchronized bottom-row HUD / scrub bar / toast / help overlay bytes (quantized memoization)."""
    if show_help:
        modal, _ = format_help_modal_bytes(term_rows, term_cols)
        return modal
    if not (show_hud or paused or toast):
        return b""

    global _HUD_CACHE_KEY, _HUD_CACHE_VAL
    from aniterm.subtitles import sanitize_terminal_text

    toast = sanitize_terminal_text(toast, allow_newlines=False)
    title = sanitize_terminal_text(title, allow_newlines=False)
    sub_label = sanitize_terminal_text(sub_label, allow_newlines=False)
    row = max(1, int(term_rows))
    width = max(1, int(term_cols))
    pos_sec = max(0, int(media_pos_s))
    dur_sec = max(0, int(duration_s)) if (duration_s and duration_s > 0) else 0

    if toast and not (show_hud or paused):
        key = ("toast", row, width, pos_sec, dur_sec, toast)
        if key == _HUD_CACHE_KEY:
            return _HUD_CACHE_VAL
        msg = f" {toast} "
        if dur_sec > 0:
            frac = max(0.0, min(1.0, media_pos_s / duration_s))
            time_s = f" {_fmt_time(media_pos_s)} / {_fmt_time(duration_s)} "
            bar_w = max(8, min(32, width - len(msg) - len(time_s) - 4))
            filled = int(round(frac * bar_w))
            bar = "[" + ("█" * filled) + ("░" * (bar_w - filled)) + "]"
            text = f"{msg}{bar}{time_s}"
        else:
            text = msg
        clipped = _clip_pad_cols(text, width)
        val = f"\x1b[{row};1H\x1b[0;38;2;240;246;252;48;2;22;27;34m{clipped}\x1b[0m".encode("utf-8", errors="replace")
        _HUD_CACHE_KEY, _HUD_CACHE_VAL = key, val
        return val

    key = (
        "hud", row, width, grid_rows, grid_cols, pos_sec, dur_sec,
        bool(paused), bool(muted), bool(audio_enabled), int(volume),
        round(keep_bias, 1), round(av_offset_ms), round(fps_val, 1),
        round(render_ms_med, 1), round(kb_med), toast, title[:22], sub_label, bool(ab_mode),
    )
    if key == _HUD_CACHE_KEY:
        return _HUD_CACHE_VAL

    state = "PAUSED" if paused else "PLAY"
    if not audio_enabled or muted:
        audio_s = "MUTE"
    else:
        audio_s = f"VOL {int(volume)}%"
    time_part = f"{_fmt_time(media_pos_s)}/{_fmt_time(duration_s)}" if dur_sec > 0 else _fmt_time(media_pos_s)
    bar_part = ""
    if dur_sec > 0 and width >= 72:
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

    clipped = _clip_pad_cols(text, width)
    val = f"\x1b[{row};1H\x1b[0;7m{clipped}\x1b[0m".encode("utf-8", errors="replace")
    _HUD_CACHE_KEY, _HUD_CACHE_VAL = key, val
    return val
