"""Glyph table: every character aniterm may draw, as binary and fractional-alpha 12x6 pixel masks.

The 76 hand-defined glyphs come first, so their indices never change, then the octants (all 256 2x4 sub-cell
patterns), diagonal wedges, hourglasses, 1/8th blocks/lines, shades/checkerboards, and thin diagonals that
tools/extract_mosaic_masks.py rasterised from Cascadia Mono into mosaic_masks.npz.
"""

from array import array
import ast
import functools
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zipfile

from aniterm._constants import GLYPH_TIER_NAMES
from aniterm import base_glyphs as _base_glyphs
from aniterm.base_glyphs import (  # noqa: F401
    BASE_CHARS,
    BASE_MASK_BYTES,
    CELL_H,
    CELL_W,
    _MaskView,
    sextant_char,
)

MOSAIC_MASKS_FILE = Path(__file__).with_name("mosaic_masks.npz")

_NONZERO_TO_ONE = bytes([0] + [1] * 255)
_NATIVE_LITTLE = sys.byteorder == "little"


def _parse_npy(raw: bytes) -> tuple[str, tuple[int, ...], bytes]:
    """Minimal stdlib-only NumPy .npy v1/v2/v3 parser returning (descr, shape, payload_bytes)."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("invalid .npy magic header")
    major, _minor = raw[6], raw[7]
    if major == 1:
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_start = 10
    elif major in (2, 3):
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_start = 12
    else:
        raise ValueError(f"unsupported .npy version {major}.{_minor}")
    encoding = "utf-8" if major >= 3 else "latin1"
    header = ast.literal_eval(raw[header_start:header_start + header_len].decode(encoding).strip())
    if header.get("fortran_order", False):
        raise ValueError("Fortran-order .npy arrays are not supported")
    return str(header["descr"]), tuple(int(d) for d in header["shape"]), raw[header_start + header_len:]


def _decode_int_array(descr: str, shape: tuple[int, ...], payload: bytes) -> list[int]:
    count = 1
    for dim in shape:
        count *= dim
    endian = "<" if descr[0] in ("<", "|", "=") else ">"
    code_map = {"i4": "i", "u4": "I", "i8": "q", "u8": "Q", "i2": "h", "u2": "H", "i1": "b", "u1": "B"}
    fmt_char = code_map.get(descr[1:])
    if fmt_char is None:
        raise ValueError(f"unsupported codepoints dtype {descr!r}")
    return list(struct.unpack_from(f"{endian}{count}{fmt_char}", payload, 0))


def _decode_f32_native_bytes(descr: str, payload: bytes) -> bytes:
    if descr in ("<f4", "=f4") and _NATIVE_LITTLE:
        return payload
    if descr in (">f4", "=f4") and not _NATIVE_LITTLE:
        return payload
    if descr in ("<f4", ">f4"):
        vals = array("f")
        vals.frombytes(payload)
        vals.byteswap()
        return vals.tobytes()
    if descr in ("<f8", ">f8", "=f8"):
        endian = "<" if descr[0] in ("<", "=") else ">"
        n = len(payload) // 8
        return array("f", struct.unpack_from(f"{endian}{n}d", payload, 0)).tobytes()
    raise ValueError(f"unsupported alpha_masks dtype {descr!r}")


def mosaic_glyphs():
    """Mosaic characters, binary masks (bytes of 0/1), and fractional coverage masks (float32 bytes in [0, 1])."""
    if not MOSAIC_MASKS_FILE.exists():
        raise FileNotFoundError(f"{MOSAIC_MASKS_FILE} is missing; regenerate it with tools/extract_mosaic_masks.py")
    with zipfile.ZipFile(MOSAIC_MASKS_FILE, "r") as zf:
        names = set(zf.namelist())
        cp_descr, cp_shape, cp_raw = _parse_npy(zf.read("codepoints.npy"))
        codepoints = _decode_int_array(cp_descr, cp_shape, cp_raw)
        chars = [chr(c) for c in codepoints]

        m_descr, m_shape, m_raw = _parse_npy(zf.read("masks.npy"))
        if m_descr not in ("|b1", "|u1", "|i1"):
            raise ValueError(f"unsupported masks dtype {m_descr!r}")
        expected_pix = len(chars) * CELL_H * CELL_W
        if m_shape != (len(chars), CELL_H, CELL_W) or len(m_raw) < expected_pix:
            raise ValueError(f"unexpected masks shape {m_shape}")
        masks_bytes = m_raw[:expected_pix].translate(_NONZERO_TO_ONE)

        if "alpha_masks.npy" in names:
            a_descr, a_shape, a_raw = _parse_npy(zf.read("alpha_masks.npy"))
            if a_shape != (len(chars), CELL_H, CELL_W):
                raise ValueError(f"unexpected alpha_masks shape {a_shape}")
            alpha_bytes = _decode_f32_native_bytes(a_descr, a_raw)
        else:
            alpha_bytes = array("f", (1.0 if b else 0.0 for b in masks_bytes)).tobytes()

    return chars, masks_bytes, alpha_bytes


_MOSAIC_CHARS, _MOSAIC_MASK_BYTES, _MOSAIC_ALPHA_F32_BYTES = mosaic_glyphs()
CHARS = BASE_CHARS + _MOSAIC_CHARS
_BASE_MASK_FLAT = b"".join(BASE_MASK_BYTES)
_BASE_ALPHA_F32_BYTES = array("f", (1.0 if b else 0.0 for b in _BASE_MASK_FLAT)).tobytes()
MASK_BITS_BYTES = _BASE_MASK_FLAT + _MOSAIC_MASK_BYTES
ALPHA_MASKS_F32_BYTES = _BASE_ALPHA_F32_BYTES + _MOSAIC_ALPHA_F32_BYTES

INDEX = {char: i for i, char in enumerate(CHARS)}
HALF_BLOCK = INDEX["▀"]
SPACE = INDEX[" "]

# Exact verified zero-retrain glyph subsets of CHARS (739):
#   blocks   (16):  pure BMP blocks/quadrants (' ', ▌, ▐, █, ▘..▟) — indices [0, 21, 42, 63, 64..75] (zero U13/U16!)
#   sextants (76):  16 BMP + 60 Unicode 13 sextants (0..75) — VS Code, older WT, WezTerm stable, Nerd Fonts
#   octants  (306): 76 + 230 Unicode 16 octants U+1CD00..1CDE5 (0..305) — Ghostty, Kitty, WezTerm nightly built-ins
#   full     (739): all stock Cascadia Mono >= 2404.23 glyphs (0..738)
BMP_BLOCK_INDICES = (0, 21, 42, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75)
GLYPH_TIERS = {
    "blocks": BMP_BLOCK_INDICES,
    "sextants": tuple(range(76)),
    "octants": tuple(range(min(306, len(CHARS)))),
    "full": tuple(range(len(CHARS))),
}

_MASKS_NP = None
_ALPHA_MASKS_NP = None


def __getattr__(name):
    global _MASKS_NP, _ALPHA_MASKS_NP
    if name == "BASE_MASKS":
        return getattr(_base_glyphs, "BASE_MASKS")
    if name == "MASKS":
        try:
            import numpy as np
        except ImportError:
            return _MaskView(MASK_BITS_BYTES, (len(CHARS), CELL_H, CELL_W), "bool")
        if _MASKS_NP is None:
            _MASKS_NP = np.frombuffer(MASK_BITS_BYTES, dtype=np.bool_).reshape(
                len(CHARS), CELL_H, CELL_W
            ).copy()
        return _MASKS_NP
    if name == "ALPHA_MASKS":
        try:
            import numpy as np
        except ImportError:
            return _MaskView(ALPHA_MASKS_F32_BYTES, (len(CHARS), CELL_H, CELL_W), "float32")
        if _ALPHA_MASKS_NP is None:
            _ALPHA_MASKS_NP = np.frombuffer(ALPHA_MASKS_F32_BYTES, dtype=np.float32).reshape(
                len(CHARS), CELL_H, CELL_W
            ).copy()
        return _ALPHA_MASKS_NP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sfnt_has_codepoints(path: Path, codepoints=(0x1CD00, 0x1CE1A)) -> bool:
    """Fast pure-Python SFNT cmap format-12 check for non-BMP Unicode 16 coverage (no external deps)."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12:
                return False
            if head[:4] == b"ttcf":
                n_fonts = struct.unpack(">I", head[8:12])[0]
                if n_fonts == 0 or n_fonts > 64:
                    return False
                offsets = struct.unpack(f">{n_fonts}I", f.read(4 * n_fonts))
            else:
                offsets = (0,)
            for font_off in offsets:
                f.seek(font_off)
                sfnt = f.read(12)
                if len(sfnt) < 12:
                    continue
                n_tables = struct.unpack(">H", sfnt[4:6])[0]
                if n_tables > 128:
                    continue
                cmap_off = None
                for _ in range(n_tables):
                    rec = f.read(16)
                    if len(rec) < 16:
                        break
                    if rec[:4] == b"cmap":
                        cmap_off = struct.unpack(">I", rec[8:12])[0]
                        break
                if cmap_off is None:
                    continue
                f.seek(cmap_off)
                chdr = f.read(4)
                if len(chdr) < 4:
                    continue
                n_sub = struct.unpack(">H", chdr[2:4])[0]
                if n_sub > 64:
                    continue
                sub_offs = []
                for _ in range(n_sub):
                    srec = f.read(8)
                    if len(srec) < 8:
                        break
                    sub_offs.append(cmap_off + struct.unpack(">I", srec[4:8])[0])
                for soff in sub_offs:
                    f.seek(soff)
                    fmt_hdr = f.read(16)
                    if len(fmt_hdr) < 16:
                        continue
                    fmt = struct.unpack(">H", fmt_hdr[:2])[0]
                    if fmt != 12:
                        continue
                    n_groups = struct.unpack(">I", fmt_hdr[12:16])[0]
                    if n_groups > 200_000:
                        continue
                    data = f.read(n_groups * 12)
                    found = set()
                    for g in range(0, len(data) - 11, 12):
                        start_cp, end_cp = struct.unpack_from(">II", data, g)
                        for cp in codepoints:
                            if start_cp <= cp <= end_cp:
                                found.add(cp)
                        if len(found) == len(codepoints):
                            return True
    except OSError:
        return False
    return False


def _sfnt_family_name(path: Path) -> str | None:
    """Pure-Python SFNT `name` table reader returning Typographic Family (ID 16) or Family (ID 1)."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12:
                return None
            if head[:4] == b"ttcf":
                n_fonts = struct.unpack(">I", head[8:12])[0]
                if n_fonts == 0 or n_fonts > 64:
                    return None
                offsets = struct.unpack(f">{n_fonts}I", f.read(4 * n_fonts))
            else:
                offsets = (0,)
            for font_off in offsets:
                f.seek(font_off)
                sfnt = f.read(12)
                if len(sfnt) < 12:
                    continue
                n_tables = struct.unpack(">H", sfnt[4:6])[0]
                if n_tables > 128:
                    continue
                name_off = None
                name_len = 0
                for _ in range(n_tables):
                    rec = f.read(16)
                    if len(rec) < 16:
                        break
                    if rec[:4] == b"name":
                        name_off, name_len = struct.unpack(">II", rec[8:16])
                        break
                if name_off is None or name_len < 6 or name_len > 2_000_000:
                    continue
                f.seek(name_off)
                table = f.read(name_len)
                if len(table) < 6:
                    continue
                _fmt, count, str_off = struct.unpack_from(">HHH", table, 0)
                if count > 4096 or str_off >= len(table):
                    continue
                best: tuple[int, str] | None = None
                for i in range(count):
                    rec_off = 6 + i * 12
                    if rec_off + 12 > len(table):
                        break
                    plat, enc, lang, nid, length, soff = struct.unpack_from(">HHHHHH", table, rec_off)
                    if nid not in (16, 1) or length == 0:
                        continue
                    s_start = str_off + soff
                    s_end = s_start + length
                    if s_end > len(table):
                        continue
                    raw = table[s_start:s_end]
                    if plat == 3 and enc in (1, 10):
                        val = raw.decode("utf-16-be", errors="ignore")
                        prio = (0 if nid == 16 else 10) + (0 if lang == 0x0409 else 2)
                    elif plat == 0:
                        val = raw.decode("utf-16-be", errors="ignore")
                        prio = (1 if nid == 16 else 11)
                    elif plat == 1 and enc == 0:
                        val = raw.decode("latin-1", errors="ignore")
                        prio = (3 if nid == 16 else 13) + (0 if lang == 0 else 1)
                    else:
                        continue
                    val = "".join(ch for ch in val if ch >= " ").strip()
                    if val and (best is None or prio < best[0]):
                        best = (prio, val)
                if best is not None:
                    return best[1]
    except (OSError, struct.error):
        return None
    return None


def _sfnt_family_from_filename(name: str) -> str:
    low = name.lower()
    if "caskaydia" in low:
        return "CaskaydiaMono Nerd Font" if "mono" in low else "CaskaydiaCove Nerd Font"
    if "cascadia" in low:
        return "Cascadia Code" if "code" in low else "Cascadia Mono"
    if "iosevka" in low:
        return "Iosevka"
    if "juliamono" in low:
        return "JuliaMono"
    if "unifont" in low:
        return "Unifont"
    return Path(name).stem


def _rank_u16_font_family(families: list[str]) -> str | None:
    if not families:
        return None
    for fam in families:
        low = fam.lower()
        if "cascadia" in low and "mono" in low:
            return fam
    for fam in families:
        low = fam.lower()
        if "caskaydia" in low and "mono" in low:
            return fam
    for fam in families:
        low = fam.lower()
        if "cascadia" in low or "caskaydia" in low:
            return fam
    for fam in families:
        low = fam.lower()
        if "iosevka" in low or "juliamono" in low:
            return fam
    return families[0]


def _iter_font_files(folder: Path, max_depth: int = 3):
    """Yield font files under `folder` up to `max_depth` levels (fast on `/usr/share/fonts`)."""
    try:
        if not folder.is_dir():
            return
    except OSError:
        return
    stack: list[tuple[Path, int]] = [(folder, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            entries = list(cur.iterdir())
        except OSError:
            continue
        for p in entries:
            try:
                if p.is_dir():
                    if depth < max_depth and not p.is_symlink():
                        stack.append((p, depth + 1))
                elif p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                    yield p
            except OSError:
                continue


@functools.cache
def _detect_u16_font_family() -> str | None:
    """Fast local font check returning an installed Unicode-16 monospace family (preferring Cascadia Mono)."""
    fc = shutil.which("fc-list")
    if fc:
        try:
            out = subprocess.check_output(
                [fc, "-f", "%{family}\t%{spacing}\n", ":charset=1cd00,1ce1a,2b12"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).decode("utf-8", errors="replace").strip()
            if out:
                families: list[str] = []
                for ln in out.splitlines():
                    if not ln.strip():
                        continue
                    if "\t" in ln:
                        fam_raw, spacing_raw = ln.split("\t", 1)
                    else:
                        fam_raw, spacing_raw = ln, ""
                    fam = fam_raw.split(",", 1)[0].strip()
                    spacing = spacing_raw.strip()
                    if not fam:
                        continue
                    # Accept Fontconfig monospace/dual/charcell (90/100/110) or known U16 mono families;
                    # skip proportional symbol fonts (e.g. Noto Sans Symbols 2, Symbola) with spacing=""/"0".
                    if spacing in ("90", "100", "110") or any(k in fam.lower() for k in _U16_FONT_KEYWORDS):
                        if fam not in families:
                            families.append(fam)
                ranked = _rank_u16_font_family(families)
                if ranked:
                    return ranked
        except Exception:
            pass
    scan_dirs: list[Path] = []
    if sys.platform == "darwin":
        scan_dirs = [Path.home() / "Library" / "Fonts", Path("/Library/Fonts")]
    elif sys.platform == "win32":
        windir = os.environ.get("WINDIR") or r"C:\Windows"
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            scan_dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
        scan_dirs.append(Path(windir) / "Fonts")
    elif sys.platform.startswith("linux"):
        scan_dirs = [
            Path.home() / ".local" / "share" / "fonts",
            Path.home() / ".fonts",
            Path("/usr/local/share/fonts"),
            Path("/usr/share/fonts"),
        ]

    matched_families: list[str] = []
    scan_keywords = ("cascadia", "caskaydia", "iosevka", "juliamono")
    for folder in scan_dirs:
        for p in _iter_font_files(folder):
            n = p.name.lower()
            if any(k in n for k in scan_keywords):
                if _sfnt_has_codepoints(p):
                    fam = _sfnt_family_name(p) or _sfnt_family_from_filename(p.name)
                    if fam not in matched_families:
                        matched_families.append(fam)
                    if "cascadia" in fam.lower() and "mono" in fam.lower():
                        return fam
    return _rank_u16_font_family(matched_families)


def _has_full_u16_font() -> bool:
    """Fast local font check for Cascadia Mono >=2404 / CaskaydiaMono / Iosevka >=29 / JuliaMono U16 coverage."""
    return _detect_u16_font_family() is not None


_U16_FONT_KEYWORDS = ("cascadia", "caskaydia", "iosevka", "juliamono", "unifont")
_JSONC_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_JSONC_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _parse_jsonc(raw: str):
    """Parse Windows Terminal JSONC (`//` comments and trailing commas) with stdlib json."""
    try:
        return json.loads(raw)
    except ValueError:
        pass
    # Strip comments only outside quoted strings so URLs or paths stay intact.
    out = []
    i, n = 0, len(raw)
    in_str = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            nl = raw.find("\n", i + 2)
            i = n if nl < 0 else nl
        elif ch == "/" and i + 1 < n and raw[i + 1] == "*":
            end = raw.find("*/", i + 2)
            i = n if end < 0 else end + 2
        else:
            out.append(ch)
            i += 1
    cleaned = _JSONC_TRAILING_COMMA_RE.sub(r"\1", "".join(out))
    return json.loads(cleaned)


def _find_all_wt_settings_paths(env) -> list[Path]:
    """Locate all Windows Terminal settings.json files quickly (<2 ms, no subprocesses) on Win32 or WSL2."""
    candidates: list[Path] = []
    local_app = env.get("LOCALAPPDATA")
    if local_app:
        try:
            la = Path(local_app)
            pkgs = la / "Packages"
            if pkgs.is_dir():
                for p in pkgs.glob("Microsoft.WindowsTerminal*/LocalState/settings.json"):
                    candidates.append(p)
            unpackaged = la / "Microsoft" / "Windows Terminal" / "settings.json"
            if unpackaged.is_file():
                candidates.append(unpackaged)
        except OSError:
            pass
    elif env.get("WSL_INTEROP") or env.get("WSL_DISTRO_NAME"):
        users_root = Path("/mnt/c/Users")
        try:
            user_dirs = list(users_root.iterdir()) if users_root.is_dir() else []
        except OSError:
            user_dirs = []
        for user_dir in user_dirs:
            try:
                if not user_dir.is_dir() or user_dir.name in ("Public", "Default", "Default User", "All Users"):
                    continue
                la = user_dir / "AppData" / "Local"
                pkgs = la / "Packages"
                if pkgs.is_dir():
                    for p in pkgs.glob("Microsoft.WindowsTerminal*/LocalState/settings.json"):
                        candidates.append(p)
                unpackaged = la / "Microsoft" / "Windows Terminal" / "settings.json"
                if unpackaged.is_file():
                    candidates.append(unpackaged)
            except OSError:
                continue
    return candidates


def _find_wt_settings_path(env) -> Path | None:
    """Locate the most recently modified Windows Terminal settings.json on Win32 or WSL2."""
    candidates = _find_all_wt_settings_paths(env)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    try:
        return max(candidates, key=lambda p: p.stat().st_mtime)
    except OSError:
        return candidates[0]


def _wt_font_from_settings(settings_path: Path, profile_guid: str | None = None) -> tuple[str, bool] | None:
    """Read (font_face, builtin_glyphs) for the active Windows Terminal profile from settings.json."""
    try:
        data = _parse_jsonc(settings_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        return None

    def _extract_font(obj) -> tuple[str | None, bool | None]:
        if not isinstance(obj, dict):
            return None, None
        font = obj.get("font")
        face = None
        builtin = None
        if isinstance(font, dict):
            if isinstance(font.get("face"), str):
                face = font["face"]
            if isinstance(font.get("builtinGlyphs"), bool):
                builtin = font["builtinGlyphs"]
        if face is None and isinstance(obj.get("fontFace"), str):
            face = obj["fontFace"]
        return face, builtin

    def_face, def_builtin = _extract_font(profiles.get("defaults"))
    face = def_face or ""
    builtin = True if def_builtin is None else def_builtin

    target_guid = (profile_guid or "").strip().lower()
    if target_guid and isinstance(profiles.get("list"), list):
        for prof in profiles["list"]:
            if not isinstance(prof, dict):
                continue
            pguid = str(prof.get("guid") or "").strip().lower()
            if pguid == target_guid:
                p_face, p_builtin = _extract_font(prof)
                if p_face is not None:
                    face = p_face
                if p_builtin is not None:
                    builtin = p_builtin
                break
    return face.strip(), builtin


def _detect_wt_glyph_tier(env) -> tuple[str, str]:
    """Choose the highest zero-tofu glyph tier for the active Windows Terminal font.

    Follows Windows Terminal's true layering precedence (`SettingsLoader::FinalizeLayering`):
    `settings.json profiles.list[*]` > `settings.json profiles.defaults` > JSON fragments.
    """
    profile_guid = (env.get("WT_PROFILE_ID") or "").strip().lower()
    is_aniterm_profile = False
    if profile_guid:
        try:
            from aniterm.setup_wt import ANITERM_WT_GUID
            is_aniterm_profile = profile_guid == ANITERM_WT_GUID.lower()
        except Exception:
            pass

    settings_path = _find_wt_settings_path(env)
    if settings_path is None:
        if is_aniterm_profile:
            return "full", "Windows Terminal (aniterm profile / Cascadia Mono)"
        return "full", "Windows Terminal (Cascadia Mono)"

    info = _wt_font_from_settings(settings_path, profile_guid=profile_guid or None)
    if info is None:
        if is_aniterm_profile:
            return "full", "Windows Terminal (aniterm profile / Cascadia Mono)"
        return "full", "Windows Terminal (Cascadia Mono)"

    face, builtin = info
    if not face:
        if is_aniterm_profile:
            return "full", "Windows Terminal (aniterm profile / Cascadia Mono)"
        return "full", "Windows Terminal (default Cascadia Mono)"
    face_l = face.lower()
    if any(kw in face_l for kw in _U16_FONT_KEYWORDS):
        if is_aniterm_profile:
            return "full", f"Windows Terminal (aniterm profile / {face})"
        return "full", f"Windows Terminal ({face})"
    if builtin:
        return (
            "sextants",
            f"Windows Terminal built-in sextants (76 glyphs; font {face!r} lacks Unicode 16.0 — "
            "switch to Cascadia Mono or run `aniterm setup` for 739)",
        )
    return (
        "blocks",
        f"Windows Terminal BMP blocks (16 glyphs; font {face!r} with builtinGlyphs=false)",
    )


def detect_glyph_tier(env=None):
    """Auto-detect the highest zero-tofu glyph tier for the current terminal without TTY escape probes.

    Returns (tier_name, reason).
    """
    e = os.environ if env is None else env
    override = (e.get("ANITERM_GLYPHS") or "").strip().lower()
    if override in GLYPH_TIERS:
        return override, f"ANITERM_GLYPHS={override}"

    term_prog = (e.get("TERM_PROGRAM") or "").lower()
    term = (e.get("TERM") or "").lower()
    is_ssh = bool(e.get("SSH_CONNECTION") or e.get("SSH_TTY") or e.get("SSH_CLIENT"))
    has_u16 = False if is_ssh else _has_full_u16_font()

    # Check VS Code and Apple Terminal BEFORE parent-inherited WT_SESSION / has_u16:
    # launching `code .` from Windows Terminal inherits WT_SESSION, and Terminal.app
    # does not render U16 octants reliably even if Cascadia Mono is installed system-wide.
    if term_prog == "vscode":
        return "sextants", "VS Code terminal built-in sextants (76 glyphs)"
    if term_prog == "apple_terminal":
        return "blocks", "macOS Terminal.app (16 BMP blocks; install Cascadia Mono + Ghostty/iTerm2 for 739)"
    if e.get("WT_SESSION"):
        return _detect_wt_glyph_tier(e)
    if e.get("GHOSTTY_RESOURCES_DIR") or term_prog == "ghostty" or "ghostty" in term:
        if has_u16:
            return "full", "Ghostty + Unicode 16 font"
        return "octants", "Ghostty built-in octants (306 glyphs)"
    if e.get("KITTY_WINDOW_ID") or "kitty" in term:
        if has_u16:
            return "full", "Kitty + Unicode 16 font"
        return "octants", "Kitty built-in octants (306 glyphs)"
    if e.get("WEZTERM_EXECUTABLE") or term_prog == "wezterm":
        if has_u16:
            return "full", "WezTerm + Unicode 16 font"
        return "sextants", "WezTerm safe sextants (76 glyphs; use --glyphs octants on nightly)"
    if has_u16:
        return "full", "Unicode 16 font detected"
    if is_ssh:
        return "blocks", "SSH session (16 BMP blocks; pass --glyphs full|octants|sextants if your local terminal supports them)"
    return "blocks", "universal BMP blocks (16 glyphs; run `aniterm setup` for 739-glyph Cascadia Mono)"


def resolve_glyph_tier(
    n_glyphs: int,
    tier: str = "auto",
    env=None,
) -> tuple[str, str, tuple[int, ...] | None, tuple[str, ...] | None]:
    """Pure zero-dependency glyph tier resolution for both native and PyTorch renderers.

    Returns (resolved_tier, reason, keep_indices_or_None, glyph_chars_or_None).
    For `"custom"` (e.g. VQ-1024 where n_glyphs != 739) and `"full"`, both
    `keep_indices` and `glyph_chars` are `None` for zero-copy stock tables.
    """
    t = (tier or "auto").strip().lower()
    if t not in GLYPH_TIER_NAMES:
        raise ValueError(f"unknown glyph tier {tier!r}; choose from {', '.join(GLYPH_TIER_NAMES)}")

    n_g = int(n_glyphs)
    if n_g != len(CHARS):
        return "custom", f"custom {n_g}-glyph vocabulary", None, None

    if t == "auto":
        resolved, reason = detect_glyph_tier(env=env)
    else:
        resolved, reason = t, f"--glyphs {t}"

    if resolved == "full":
        return "full", reason, None, None
    keep = GLYPH_TIERS[resolved]
    chars = tuple(CHARS[i] for i in keep)
    return resolved, reason, keep, chars


def apply_glyph_tier(net, tier="auto", env=None):
    """Subset a stock v2/v3 network to the requested/detected glyph tier without retraining.

    Custom-font models (e.g. VQ-1024 where n_glyphs > len(CHARS)) are returned unchanged.
    Returns (net_out, resolved_tier, reason).
    """
    n_g = int(getattr(net, "n_glyphs", len(CHARS)))
    resolved, reason, keep, chars = resolve_glyph_tier(n_g, tier=tier, env=env)
    if resolved == "full" or keep is None:
        return net, resolved, reason

    from aniterm.net import subset_net

    return subset_net(net, keep, chars=chars), resolved, reason
