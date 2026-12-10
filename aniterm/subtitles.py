"""Crisp native UTF-8 terminal subtitle overlay & stream track discovery.

Renders subtitles directly at native terminal font resolution inside the same `?2026h..l` flush as the
video diff (never blurred through the 6x12 glyph cells!), with row-only `DiffWriter.invalidate_rows`
cleanup so disappearing captions never trigger a full-screen flash.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from aniterm.sources import build_ffmpeg_header_args, ffmpeg_input_spec, is_url

try:
    import pysubs2
except ImportError:  # pragma: no cover
    pysubs2 = None

try:
    from wcwidth import wcswidth
except ImportError:  # pragma: no cover
    def wcswidth(s):
        return len(s)

BITMAP_SUB_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "pgssub"}
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


@dataclass
class StreamTrack:
    stream_type: str  # "audio" or "subtitle"
    rel_index: int    # 0-based index within its type (for 0:a:N / 0:s:N)
    codec: str
    language: str = ""
    title: str = ""
    is_bitmap: bool = False

    @property
    def label(self):
        parts = [p for p in (self.language, self.title) if p]
        return " ".join(parts) if parts else f"#{self.rel_index + 1} ({self.codec})"


@dataclass
class SubtitleCue:
    start_s: float
    end_s: float
    text: str
    italic: bool = False
    top: bool = False


def probe_media_info(path_or_url, headers=None, input_args=None):
    """Single ffprobe call returning video metadata, total duration, audio tracks, and subtitle tracks."""
    cmd = ["ffprobe", "-v", "error"]
    if input_args:
        cmd += list(input_args)
    elif headers:
        cmd += build_ffmpeg_header_args(headers, is_network=is_url(path_or_url))
    cmd += [
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,avg_frame_rate,r_frame_rate,width,height,sample_aspect_ratio:stream_tags=language,title",
        "-of", "json",
        ffmpeg_input_spec(path_or_url),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    dur_raw = fmt.get("duration")
    duration_s = None
    if dur_raw is not None:
        try:
            d = float(dur_raw)
            if d > 0 and d < 1e9:
                duration_s = d
        except ValueError:
            pass

    video_stream = None
    audio_tracks = []
    sub_tracks = []
    a_idx = 0
    s_idx = 0
    for st in streams:
        ctype = st.get("codec_type")
        tags = st.get("tags") or {}
        lang = (tags.get("language") or tags.get("LANGUAGE") or "").strip()
        title = (tags.get("title") or tags.get("TITLE") or "").strip()
        codec = (st.get("codec_name") or "").strip().lower()
        if (ctype == "video" or (ctype is None and "width" in st)) and video_stream is None:
            video_stream = st
        elif ctype == "audio":
            audio_tracks.append(StreamTrack("audio", a_idx, codec, lang, title, False))
            a_idx += 1
        elif ctype == "subtitle":
            sub_tracks.append(StreamTrack("subtitle", s_idx, codec, lang, title, codec in BITMAP_SUB_CODECS))
            s_idx += 1

    if video_stream is None:
        raise ValueError(f"{path_or_url}: no video stream")

    sar_num, sar_den = 1, 1
    sar = video_stream.get("sample_aspect_ratio")
    if sar and ":" in sar:
        sn, _, sd = sar.partition(":")
        if sn.isdigit() and sd.isdigit() and int(sn) > 0 and int(sd) > 0:
            sar_num, sar_den = int(sn), int(sd)
    w = int(video_stream.get("width") or 0)
    h = int(video_stream.get("height") or 0)
    if w <= 0 or h <= 0:
        raise ValueError(f"{path_or_url}: invalid video dimensions {w}x{h}")
    aspect = (w * sar_num) / (h * sar_den)

    fps = None
    for rate in (video_stream.get("avg_frame_rate"), video_stream.get("r_frame_rate")):
        if not rate or rate == "N/A":
            continue
        num_s, _, den_s = str(rate).partition("/")
        den_s = den_s or "1"
        if num_s.isdigit() and den_s.isdigit():
            num, den = int(num_s), int(den_s)
            if num > 0 and den > 0:
                val = num / den
                # Guard against VFR timebase rates (e.g. 1000/1) exploding ffmpeg frame duplication.
                if val <= 120.0:
                    fps = val
                    break
    if fps is None:
        fps = 24.0

    return {
        "fps": fps,
        "aspect": aspect,
        "duration": duration_s,
        "width": w,
        "height": h,
        "audio_tracks": audio_tracks,
        "subtitle_tracks": sub_tracks,
    }


def _parse_srt_fallback(text):
    """Zero-dependency SRT/WebVTT fallback parser when `pysubs2` is unavailable."""
    cues = []
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    for blk in blocks:
        lines = blk.splitlines()
        for i, ln in enumerate(lines):
            m = _SRT_TIME_RE.search(ln)
            if m:
                h1, m1, s1, ms1, h2, m2, s2, ms2 = [int(g) for g in m.groups()]
                start = h1 * 3600 + m1 * 60 + s1 + ms1 / (1000.0 if len(m.group(4)) == 3 else 10.0 ** len(m.group(4)))
                end = h2 * 3600 + m2 * 60 + s2 + ms2 / (1000.0 if len(m.group(8)) == 3 else 10.0 ** len(m.group(8)))
                body = "\n".join(lines[i + 1 :]).strip()
                italic = "<i>" in body.lower()
                clean = re.sub(r"<[^>]+>", "", body).strip()
                if clean:
                    cues.append(SubtitleCue(start, end, clean, italic=italic, top=False))
                break
    return sorted(cues, key=lambda c: c.start_s)


def parse_subtitle_text(raw_text, fmt_hint=None):
    """Parse ASS/SSA/SRT/WebVTT subtitle text into clean `SubtitleCue` items (filtering vector drawings)."""
    if not raw_text or not raw_text.strip():
        return []
    if pysubs2 is None:
        return _parse_srt_fallback(raw_text)
    try:
        subs = pysubs2.SSAFile.from_string(raw_text, format_=fmt_hint)
    except Exception:
        return _parse_srt_fallback(raw_text)

    cues = []
    for ev in subs.events:
        if getattr(ev, "is_comment", False):
            continue
        if hasattr(ev, "is_drawing") and ev.is_drawing:
            continue
        raw = ev.text or ""
        if r"\p1" in raw or r"\p2" in raw or r"\p3" in raw or r"\p4" in raw:
            continue
        italic = (r"\i1" in raw) or bool(getattr(subs.styles.get(ev.style), "italic", False))
        top = any(tag in raw for tag in (r"\an7", r"\an8", r"\an9"))
        # Convert ASS line breaks (\N, \n) and hard space (\h), then strip override tags {...}
        txt = raw.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
        txt = _ASS_TAG_RE.sub("", txt)
        txt = re.sub(r"<[^>]+>", "", txt).strip()
        if not txt:
            continue
        cues.append(SubtitleCue(ev.start / 1000.0, ev.end / 1000.0, txt, italic=italic, top=top))
    cues.sort(key=lambda c: c.start_s)
    return cues


def load_external_subtitles(path_or_url, headers=None):
    """Load an external `.srt`/`.ass`/`.vtt` file (local or HTTP URL) into `list[SubtitleCue]`."""
    s = str(path_or_url)
    if is_url(s):
        import urllib.request

        req = urllib.request.Request(s, headers=headers or {"User-Agent": "aniterm"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return parse_subtitle_text(raw)
    p = Path(s)
    raw = p.read_text(encoding="utf-8", errors="replace")
    return parse_subtitle_text(raw)


def extract_embedded_subtitles(path_or_url, track_index=0, headers=None, input_args=None):
    """Extract embedded text subtitle stream `0:s:<track_index>` via ffmpeg as ASS into memory."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if input_args:
        cmd += list(input_args)
    elif headers:
        cmd += build_ffmpeg_header_args(headers, is_network=is_url(path_or_url))
    cmd += [
        "-i", ffmpeg_input_spec(path_or_url),
        "-vn", "-an",
        "-map", f"0:s:{int(track_index)}",
        "-f", "ass", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        return []
    return parse_subtitle_text(res.stdout, fmt_hint="ass")


def _split_long_token(token, max_cols):
    """Split a single unbroken token (e.g. space-free CJK subtitle) so it never wraps past `max_cols`."""
    parts = []
    cur = []
    cur_w = 0
    for ch in token:
        cw = max(1, wcswidth(ch))
        if cur and cur_w + cw > max_cols:
            parts.append("".join(cur))
            cur = [ch]
            cur_w = cw
        else:
            cur.append(ch)
            cur_w += cw
    if cur:
        parts.append("".join(cur))
    return parts or [""]


def _wrap_line(text, max_cols):
    """Wrap a single subtitle line to `max_cols` display columns respecting CJK/emoji wcwidth."""
    max_cols = max(8, int(max_cols))
    words = text.split(" ")
    lines = []
    cur = ""
    cur_w = 0
    for w in words:
        ww = max(len(w), wcswidth(w))
        if ww > max_cols:
            if cur:
                lines.append(cur)
                cur, cur_w = "", 0
            chunks = _split_long_token(w, max_cols)
            lines.extend(chunks[:-1])
            cur = chunks[-1]
            cur_w = max(len(cur), wcswidth(cur))
            continue
        if not cur:
            cur, cur_w = w, ww
        elif cur_w + 1 + ww <= max_cols:
            cur += " " + w
            cur_w += 1 + ww
        else:
            lines.append(cur)
            cur, cur_w = w, ww
    if cur:
        lines.append(cur)
    return lines or [""]


def active_cues(cues, pos_s):
    """Return all cues active at `pos_s` seconds."""
    if not cues:
        return []
    return [c for c in cues if c.start_s <= pos_s <= c.end_s]


def format_subtitle_overlay(cues, pos_s, term_rows, term_cols, *, grid_top=0, grid_rows=None, reserve_bottom=1):
    """Format active subtitles as crisp native UTF-8 ANSI overlay bytes + affected 0-based grid rows.

    Returns `(overlay_bytes, covered_grid_rows)` so the caller can invalidate ONLY those rows in
    `DiffWriter.prev` when captions change or disappear (zero full-screen flash).
    """
    hits = active_cues(cues, pos_s)
    if not hits:
        return b"", set()

    max_w = max(12, term_cols - 6)
    bottom_lines = []
    top_lines = []
    for c in hits:
        for raw_ln in c.text.splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            for wrapped in _wrap_line(raw_ln, max_w):
                (top_lines if c.top else bottom_lines).append((wrapped, c.italic))

    # Cap to 3 bottom lines and 2 top lines so dialogue stays readable without covering the scene.
    bottom_lines = bottom_lines[-3:]
    top_lines = top_lines[:2]

    g_rows = term_rows if grid_rows is None else grid_rows
    out = []
    covered_grid_rows = set()

    def _emit_at(term_row_1based, text, italic):
        if term_row_1based < 1 or term_row_1based > term_rows:
            return
        padded = f" {text} "
        disp_w = max(len(padded), wcswidth(padded))
        col_1based = max(1, (term_cols - disp_w) // 2 + 1)
        style = "\x1b[0;3;38;2;248;250;252;48;2;12;14;20m" if italic else "\x1b[0;38;2;248;250;252;48;2;12;14;20m"
        out.append(f"\x1b[{term_row_1based};{col_1based}H{style}{padded}\x1b[0m")
        gr = (term_row_1based - 1) - grid_top
        if 0 <= gr < g_rows:
            covered_grid_rows.add(gr)

    if bottom_lines:
        anchor = min(term_rows - reserve_bottom, grid_top + g_rows)
        start_r = max(1, anchor - len(bottom_lines) + 1)
        for idx, (ln, ital) in enumerate(bottom_lines):
            _emit_at(start_r + idx, ln, ital)

    if top_lines:
        start_r = max(1, grid_top + 2)
        for idx, (ln, ital) in enumerate(top_lines):
            _emit_at(start_r + idx, ln, ital)

    return "".join(out).encode("utf-8", errors="replace"), covered_grid_rows
