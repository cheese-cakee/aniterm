"""Crisp native UTF-8 terminal subtitle overlay & stream track discovery.

Renders subtitles directly at native terminal font resolution inside the same `?2026h..l` flush as the
video diff (never blurred through the 6x12 glyph cells!), with row-only `DiffWriter.invalidate_rows`
cleanup, lazy `pysubs2`/`wcwidth` imports, O(log N + k) prefix-max-end cue lookup, and 6-key layout caching.
"""

from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess

from aniterm.sources import build_ffmpeg_header_args, ffmpeg_input_spec, is_url, normalize_local_path

BITMAP_SUB_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "pgssub"}
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ANSI_ESC_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])")
_CTRL_ALL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CTRL_KEEP_NL_RE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def sanitize_terminal_text(text, *, allow_newlines=False):
    """Strip ANSI escape sequences and C0/C1 control characters so untrusted media text cannot hijack the TTY."""
    if not text:
        return ""
    s = _ANSI_ESC_RE.sub("", str(text))
    s = s.replace("\r\n", "\n").replace("\r", "\n" if allow_newlines else " ").replace("\t", " ")
    return (_CTRL_KEEP_NL_RE if allow_newlines else _CTRL_ALL_RE).sub("", s)

_WCSWIDTH_FN = None


def _disp_width(s):
    """Display column width with zero-overhead ASCII fast path and lazy `wcwidth` import."""
    if not s:
        return 0
    if s.isascii():
        return len(s)
    global _WCSWIDTH_FN
    if _WCSWIDTH_FN is None:
        try:
            from wcwidth import wcswidth as _w

            _WCSWIDTH_FN = _w
        except ImportError:  # pragma: no cover
            _WCSWIDTH_FN = len
    w = _WCSWIDTH_FN(s)
    return w if w >= 0 else len(s)


@dataclass(slots=True)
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


@dataclass(slots=True)
class SubtitleCue:
    start_s: float
    end_s: float
    text: str
    italic: bool = False
    top: bool = False


class SubtitleIndex:
    """Fast O(log N + k) interval lookup + 6-key layout-cached overlay builder for sorted SubtitleCues.

    Preserves long overlapping anime signs/karaoke via `prefix_max_end` so backward scans terminate early
    without ever dropping an active sign when shorter dialogue cues finish.
    """

    def __init__(self, cues):
        self.cues = sorted(cues, key=lambda c: c.start_s) if cues else []
        self._starts = [c.start_s for c in self.cues]
        self._prefix_max_end = []
        mx = -1.0
        for c in self.cues:
            if c.end_s > mx:
                mx = c.end_s
            self._prefix_max_end.append(mx)
        self._cache_key = None
        self._cache_val = (b"", frozenset())

    def __len__(self):
        return len(self.cues)

    def __bool__(self):
        return bool(self.cues)

    def active_indices(self, pos_s):
        """Return tuple of indices of all cues active at `pos_s` seconds (in chronological order)."""
        if not self.cues:
            return ()
        hi = bisect_right(self._starts, pos_s) - 1
        if hi < 0 or self._prefix_max_end[hi] < pos_s:
            return ()
        hits = []
        i = hi
        while i >= 0 and self._prefix_max_end[i] >= pos_s:
            if self.cues[i].end_s >= pos_s:
                hits.append(i)
            i -= 1
        hits.reverse()
        return tuple(hits)

    def format_overlay(self, pos_s, term_rows, term_cols, *, grid_top=0, grid_rows=None, reserve_bottom=1):
        """Return cached `(overlay_bytes, frozenset_grid_rows)` with zero per-frame allocs on steady cues."""
        hit_ids = self.active_indices(pos_s)
        if not hit_ids:
            return b"", frozenset()
        key = (hit_ids, term_rows, term_cols, grid_top, grid_rows, reserve_bottom)
        if key == self._cache_key:
            return self._cache_val
        hits = [self.cues[i] for i in hit_ids]
        val = _format_hits_overlay(
            hits, term_rows, term_cols, grid_top=grid_top, grid_rows=grid_rows, reserve_bottom=reserve_bottom
        )
        self._cache_key = key
        self._cache_val = val
        return val


def _extract_rotation(video_stream):
    """Return display rotation degrees (0, 90, 180, 270) from stream tags or side_data_list."""
    tags = video_stream.get("tags") or {}
    for k in ("rotate", "ROTATE"):
        if k in tags:
            try:
                return int(round(float(tags[k]))) % 360
            except (TypeError, ValueError):
                pass
    for sd in video_stream.get("side_data_list") or ():
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def probe_media_info(path_or_url, headers=None, input_args=None):
    """Single ffprobe call returning video metadata (incl. portrait rotation), duration, audio & sub tracks."""
    cmd = ["ffprobe", "-v", "error"]
    if input_args:
        cmd += list(input_args)
    elif headers:
        cmd += build_ffmpeg_header_args(headers, is_network=is_url(path_or_url), url=path_or_url)
    cmd += [
        "-show_entries",
        (
            "format=duration:"
            "stream=index,codec_type,codec_name,avg_frame_rate,r_frame_rate,width,height,sample_aspect_ratio:"
            "stream_tags=language,title,rotate:"
            "stream_side_data=rotation"
        ),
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
    rot = _extract_rotation(video_stream)
    if rot in (90, 270):
        w, h = h, w
        sar_num, sar_den = sar_den, sar_num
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
                clean = sanitize_terminal_text(_HTML_TAG_RE.sub("", body), allow_newlines=True).strip()
                if clean:
                    cues.append(SubtitleCue(start, end, clean, italic=italic, top=False))
                break
    return sorted(cues, key=lambda c: c.start_s)


def parse_subtitle_text(raw_text, fmt_hint=None):
    """Parse ASS/SSA/SRT/WebVTT subtitle text into clean `SubtitleCue` items (lazy-loading pysubs2)."""
    if not raw_text or not raw_text.strip():
        return []
    try:
        import pysubs2
    except ImportError:  # pragma: no cover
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
        style_obj = subs.styles.get(ev.style)
        italic = (r"\i1" in raw) or bool(getattr(style_obj, "italic", False))
        style_align = int(getattr(style_obj, "alignment", 2) or 2)
        top = any(tag in raw for tag in (r"\an7", r"\an8", r"\an9")) or (
            style_align in (7, 8, 9) and not any(tag in raw for tag in (r"\an1", r"\an2", r"\an3", r"\an4", r"\an5", r"\an6"))
        )
        txt = raw.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
        txt = _ASS_TAG_RE.sub("", txt)
        txt = sanitize_terminal_text(_HTML_TAG_RE.sub("", txt), allow_newlines=True).strip()
        if not txt:
            continue
        cues.append(SubtitleCue(ev.start / 1000.0, ev.end / 1000.0, txt, italic=italic, top=top))
    cues.sort(key=lambda c: c.start_s)
    return cues


def load_external_subtitles(path_or_url, headers=None):
    """Load an external `.srt`/`.ass`/`.vtt` file (local or HTTP URL) into `list[SubtitleCue]`."""
    s = normalize_local_path(path_or_url)
    if is_url(s):
        import urllib.request

        req = urllib.request.Request(s, headers=headers or {"User-Agent": "aniterm"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return parse_subtitle_text(raw)
    raw = Path(s).expanduser().read_text(encoding="utf-8", errors="replace")
    return parse_subtitle_text(raw)


def _embedded_sub_cmd(path_or_url, track_index=0, headers=None, input_args=None):
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if input_args:
        cmd += list(input_args)
    elif headers:
        cmd += build_ffmpeg_header_args(headers, is_network=is_url(path_or_url), url=path_or_url)
    cmd += [
        "-i", ffmpeg_input_spec(path_or_url),
        "-vn", "-an", "-dn",
        "-map", f"0:s:{int(track_index)}",
        "-f", "ass", "pipe:1",
    ]
    return cmd


def extract_embedded_subtitles(
    path_or_url,
    track_index=0,
    headers=None,
    input_args=None,
    proc_holder=None,
    cancel_event=None,
    proc_lock=None,
):
    """Extract embedded text subtitle stream `0:s:<track_index>` via tracked ffmpeg Popen (killable on quit/cycle)."""
    if cancel_event is not None and cancel_event.is_set():
        return []
    cmd = _embedded_sub_cmd(path_or_url, track_index=track_index, headers=headers, input_args=input_args)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if proc_holder is not None:
        if proc_lock is not None:
            with proc_lock:
                if cancel_event is not None and cancel_event.is_set():
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                    return []
                proc_holder["proc"] = proc
        else:
            proc_holder["proc"] = proc
    try:
        out, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return []
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass
        return []
    finally:
        if proc_holder is not None:
            if proc_lock is not None:
                with proc_lock:
                    if proc_holder.get("proc") is proc:
                        proc_holder["proc"] = None
            elif proc_holder.get("proc") is proc:
                proc_holder["proc"] = None
    if (cancel_event is not None and cancel_event.is_set()) or proc.returncode != 0:
        return []
    return parse_subtitle_text(out, fmt_hint="ass")


def _split_long_token(token, max_cols):
    """Split a single unbroken token (e.g. space-free CJK subtitle) keeping combining marks attached."""
    parts = []
    cur = []
    cur_w = 0
    for ch in token:
        cw = _disp_width(ch)
        if cur and cw > 0 and cur_w + cw > max_cols:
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
        ww = _disp_width(w)
        if ww > max_cols:
            if cur:
                lines.append(cur)
                cur, cur_w = "", 0
            chunks = _split_long_token(w, max_cols)
            lines.extend(chunks[:-1])
            cur = chunks[-1]
            cur_w = _disp_width(cur)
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
    """Return all cues active at `pos_s` seconds (supports SubtitleIndex or plain list)."""
    if not cues:
        return []
    if isinstance(cues, SubtitleIndex):
        return [cues.cues[i] for i in cues.active_indices(pos_s)]
    return [c for c in cues if c.start_s <= pos_s <= c.end_s]


def _format_hits_overlay(hits, term_rows, term_cols, *, grid_top=0, grid_rows=None, reserve_bottom=1):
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
        safe_txt = sanitize_terminal_text(text, allow_newlines=False)
        padded = f" {safe_txt} "
        disp_w = _disp_width(padded)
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

    return "".join(out).encode("utf-8", errors="replace"), frozenset(covered_grid_rows)


def format_subtitle_overlay(cues, pos_s, term_rows, term_cols, *, grid_top=0, grid_rows=None, reserve_bottom=1):
    """Format active subtitles as crisp native UTF-8 ANSI overlay bytes + affected 0-based grid rows."""
    if isinstance(cues, SubtitleIndex):
        return cues.format_overlay(
            pos_s, term_rows, term_cols, grid_top=grid_top, grid_rows=grid_rows, reserve_bottom=reserve_bottom
        )
    hits = active_cues(cues, pos_s)
    if not hits:
        return b"", frozenset()
    return _format_hits_overlay(
        hits, term_rows, term_cols, grid_top=grid_top, grid_rows=grid_rows, reserve_bottom=reserve_bottom
    )
