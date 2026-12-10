"""Read and write raw RGB frames through ffmpeg."""

import os
import subprocess

import numpy as np


def _ffmpeg_local_input(path):
    """Prefix local filesystem paths with `file:` so names containing `:` (e.g. `Re:Zero.mp4`) or leading `-` work."""
    s = os.fspath(path)
    if s in ("-", "pipe:0") or "://" in s or s.startswith("file:"):
        return s
    return f"file:{s}"


def read_frames(path, start, duration, width, height):
    """Yield (height, width, 3) uint8 frames from path[start : start + duration] seconds."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(start), "-t", str(duration), "-i", _ffmpeg_local_input(path),
           "-vf", f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_bytes = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while chunk := proc.stdout.read(frame_bytes):
            if len(chunk) < frame_bytes:
                break
            yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed reading {path}")


class VideoWriter:
    """Lossless-ish H.264 writer; 4:4:4 chroma keeps single-pixel glyph edges intact."""

    def __init__(self, path, width, height, fps):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               _ffmpeg_local_input(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._closed = False

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.wait():
            raise RuntimeError("ffmpeg failed writing video")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._closed:
            self._closed = True
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except OSError:
                pass
            if exc_type is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                self.proc.wait()
            else:
                if self.proc.wait():
                    raise RuntimeError("ffmpeg failed writing video")
        return False
