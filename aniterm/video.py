"""Read and write raw RGB frames through ffmpeg."""

import subprocess

import numpy as np


def read_frames(path, start, duration, width, height):
    """Yield (height, width, 3) uint8 frames from path[start : start + duration] seconds."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", str(path),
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
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("ffmpeg failed writing video")
