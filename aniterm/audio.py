"""Closed-loop audio playback engine: native C `miniaudio` (`csrc/audio.c`) with safe `ffplay` fallback.

Benefits of the C `miniaudio` path:
  - Zero extra binaries beyond `ffmpeg`
  - Instant lock-free volume (`9`/`0`), mute (`m`), and pause (`Space`) without closing PulseAudio/WSLg
  - Exact hardware `frames_played / 48000.0` clock for closed-loop A/V sync
  - Seamless Sub/Dub audio track selection (`0:a:<idx>`) & HTTP header forwarding
"""

import ctypes
import functools
import os
from pathlib import Path
import shutil
import subprocess
import time

from aniterm.sources import build_ffmpeg_header_args, ffmpeg_input_spec, is_url


def _find_audio_lib():
    here = Path(__file__).parent
    for ext in (".so", ".dylib", ".dll"):
        p = here / f"_audio{ext}"
        if p.is_file():
            return p
    return here / "_audio.so"


AUDIO_LIBRARY = _find_audio_lib()


@functools.cache
def c_audio():
    lib = ctypes.CDLL(str(AUDIO_LIBRARY))
    lib.aniterm_audio_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.aniterm_audio_create.restype = ctypes.c_void_p
    lib.aniterm_audio_set_paused.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.aniterm_audio_set_paused.restype = None
    lib.aniterm_audio_set_muted.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.aniterm_audio_set_muted.restype = None
    lib.aniterm_audio_set_volume.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.aniterm_audio_set_volume.restype = None
    lib.aniterm_audio_played_seconds.argtypes = [ctypes.c_void_p]
    lib.aniterm_audio_played_seconds.restype = ctypes.c_double
    lib.aniterm_audio_is_eof.argtypes = [ctypes.c_void_p]
    lib.aniterm_audio_is_eof.restype = ctypes.c_int
    lib.aniterm_audio_close.argtypes = [ctypes.c_void_p]
    lib.aniterm_audio_close.restype = None
    return lib


def c_audio_available():
    try:
        c_audio()
        return True
    except OSError:
        return False


def _is_wsl():
    return bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP") or Path("/mnt/wslg").is_dir())


def can_play_audio_auto():
    """Return True if local audio playback makes sense by default (not headless SSH, backend exists)."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return c_audio_available() or bool(shutil.which("ffplay"))


class AudioPlayer:
    """Unified audio controller backed by `csrc/audio.c` (miniaudio) with transparent `ffplay` fallback."""

    def __init__(self, source_url, *, headers=None, input_args=None, volume=100, muted=False, track_index=0):
        self.source_url = str(source_url)
        self.headers = dict(headers or {})
        self.input_args = list(input_args or [])
        self.volume = max(0, min(150, int(volume)))
        self.muted = bool(muted)
        self.paused = False
        self.track_index = int(track_index)
        self.backend = "none"
        self.last_backend = "none"
        self._proc = None
        self._handle = None
        self._start_pos_s = 0.0
        self._start_wall = 0.0
        self._use_c = c_audio_available()

    @property
    def active(self):
        return self._handle is not None or (self._proc is not None and self._proc.poll() is None)

    def start(self, start_s=0.0, duration_s=None):
        """Start (or restart) playback at `start_s` seconds on the selected audio track."""
        self.stop()
        self._start_pos_s = max(0.0, float(start_s))
        self.paused = False

        if self._use_c:
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1"]
            if self.input_args:
                cmd += self.input_args
            elif self.headers:
                cmd += build_ffmpeg_header_args(self.headers, is_network=is_url(self.source_url), url=self.source_url)
            if self._start_pos_s > 0.0:
                cmd += ["-ss", f"{self._start_pos_s:.3f}"]
            if duration_s is not None:
                cmd += ["-t", f"{max(0.0, float(duration_s)):.3f}"]
            cmd += [
                "-i", ffmpeg_input_spec(self.source_url),
                "-vn", "-sn", "-dn",
                "-map", f"0:a:{self.track_index}?",
                "-f", "f32le", "-acodec", "pcm_f32le",
                "-ar", "48000", "-ac", "2", "-",
            ]
            proc = None
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                period_ms = 65 if _is_wsl() else 25
                handle = c_audio().aniterm_audio_create(
                    proc.stdout.fileno(), period_ms, self.volume, int(self.muted)
                )
                if handle:
                    self._proc = proc
                    self._handle = handle
                    self._start_wall = time.perf_counter()
                    self.backend = "miniaudio"
                    self.last_backend = "miniaudio"
                    return True
            except Exception:
                pass
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.kill()
                except OSError:
                    pass
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            # Only fall back to ffplay on this start(); do not permanently disable miniaudio on transient errors.

        ffplay = shutil.which("ffplay")
        if not ffplay or self.muted:
            self.backend = "none"
            return False

        cmd = [ffplay, "-v", "error", "-nodisp", "-autoexit", "-vn", "-sync", "audio"]
        if self.input_args:
            cmd += self.input_args
        elif self.headers:
            cmd += build_ffmpeg_header_args(self.headers, is_network=is_url(self.source_url), url=self.source_url)
        if self._start_pos_s > 0.0:
            cmd += ["-ss", f"{self._start_pos_s:.3f}"]
        if duration_s is not None:
            cmd += ["-t", f"{max(0.0, float(duration_s)):.3f}"]
        if self.track_index > 0:
            cmd += ["-ast", f"a:{self.track_index}"]
        cmd += ["-volume", str(min(100, self.volume))]
        cmd.append(ffmpeg_input_spec(self.source_url))
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            self._start_wall = time.perf_counter()
            self.backend = "ffplay"
            self.last_backend = "ffplay"
            return True
        except OSError:
            self._proc = None
            self.backend = "none"
            return False

    def set_paused(self, paused):
        """Pause/resume audio. Lock-free on C miniaudio; clean kill on ffplay."""
        self.paused = bool(paused)
        if self._handle is not None:
            c_audio().aniterm_audio_set_paused(self._handle, int(self.paused))
        elif self.paused and self._proc is not None:
            self.stop()

    def set_muted(self, muted):
        """Toggle mute. Lock-free on C miniaudio; returns True if caller must respawn ffplay."""
        self.muted = bool(muted)
        if self._handle is not None:
            c_audio().aniterm_audio_set_muted(self._handle, int(self.muted))
            return False
        if self.muted:
            self.stop()
            return False
        return True  # ffplay needs restart to unmute

    def set_volume(self, volume_pct):
        """Adjust volume (0..150%). Lock-free on C miniaudio."""
        self.volume = max(0, min(150, int(volume_pct)))
        if self._handle is not None:
            c_audio().aniterm_audio_set_volume(self._handle, self.volume)

    def clock_seconds(self):
        """Return closed-loop hardware playback position (seconds since start_s), or None if drained/unavailable."""
        if self._handle is not None:
            if c_audio().aniterm_audio_is_eof(self._handle):
                return None
            played = float(c_audio().aniterm_audio_played_seconds(self._handle))
            if played > 0.0:
                return self._start_pos_s + played
        return None

    def stop(self):
        """Stop audio device and reap ffmpeg/ffplay cleanly (zero zombies)."""
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
            except OSError:
                pass
        if self._handle is not None:
            try:
                c_audio().aniterm_audio_close(self._handle)
            finally:
                self._handle = None
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        self.backend = "none"
