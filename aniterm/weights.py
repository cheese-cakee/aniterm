"""Zero-dependency weight & asset fetcher for aniterm (GitHub Releases + Hugging Face mirror, SHA-256 verified, atomic XDG cache).

Supports:
  - Named presets (`v3.2`, `vq1024`, `vq1024-font`) fetched from GitHub Releases CDN with
    automatic fallback to Hugging Face Hub (`cheese-cakee/aniterm`, rev `v3.2`).
  - Zero eager `torch` import so CLI startup stays <30 ms.
  - Atomic same-filesystem writes via NamedTemporaryFile + os.replace, verified against pinned 64-hex SHA-256.
  - Zero-dependency TTY progress bar on stderr (respects `ANITERM_NO_PROGRESS`, `--quiet`, non-TTY).
  - Offline mode via `offline=True` or `ANITERM_OFFLINE=1`.
  - Safe `.safetensors` serialization (with backward-compatible `.pt` `weights_only=True` fallback).

CLI:
    aniterm weights list
    aniterm weights download v3.2 vq1024 vq1024-font
    aniterm weights clean
"""

import argparse
import ctypes
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
import time
from pathlib import Path

from aniterm._constants import (
    ASSETS,
    DEFAULT_PRESET,
    HF_MIRROR_BASE,
    MODEL_PRESETS,
    RELEASE_BASE,
    RELEASE_TAG,
    REPO_SLUG,
    USER_AGENT,
)


def _truthy_env(key):
    return os.environ.get(key, "").strip().lower() not in ("", "0", "false", "no")


def cache_dir(override=None):
    """Return aniterm cache directory: explicit override > $ANITERM_CACHE_DIR > $XDG_CACHE_HOME/aniterm > ~/.cache/aniterm."""
    raw = override if override is not None else os.environ.get("ANITERM_CACHE_DIR")
    if raw is not None and str(raw).strip():
        from aniterm.sources import normalize_local_path

        norm = normalize_local_path(raw)
        if norm:
            return Path(norm).expanduser()
    if override is not None:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "aniterm"
    return Path.home() / ".cache" / "aniterm"


def sha256_file(path):
    """Compute lowercase 64-hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def asset_url(name, base_url=None):
    """Return the primary direct CDN URL for a named asset."""
    if name not in ASSETS:
        raise KeyError(f"unknown aniterm asset {name!r}; expected one of {sorted(ASSETS)}")
    filename = ASSETS[name][0]
    base = (base_url or os.environ.get("ANITERM_WEIGHTS_BASE_URL") or RELEASE_BASE).rstrip("/")
    return f"{base}/{filename}"


def asset_urls(name, base_url=None, mirror_url=None):
    """Return ordered list of download URLs (primary + HF mirror fallback unless overridden)."""
    if name not in ASSETS:
        raise KeyError(f"unknown aniterm asset {name!r}; expected one of {sorted(ASSETS)}")
    filename = ASSETS[name][0]
    env_base = os.environ.get("ANITERM_WEIGHTS_BASE_URL")
    if base_url or env_base:
        urls = [f"{(base_url or env_base).rstrip('/')}/{filename}"]
        if mirror_url:
            urls.append(f"{mirror_url.rstrip('/')}/{filename}")
        return urls
    mirror = (mirror_url or HF_MIRROR_BASE).rstrip("/")
    return [f"{RELEASE_BASE.rstrip('/')}/{filename}", f"{mirror}/{filename}"]


def _fmt_bytes(n):
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MiB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def _render_progress(label, done, total, elapsed, stream):
    from aniterm.ui import Style, use_color

    st = Style(use_color("auto", stream), stream=stream)
    rate = done / max(elapsed, 1e-3)
    if total and total > 0:
        frac = min(1.0, done / total)
        bar_w = 24
        filled = int(round(frac * bar_w))
        if st.enabled and st.unicode:
            bar = st.accent("━" * filled) + st.dim("─" * (bar_w - filled))
        else:
            bar = "#" * filled + "-" * (bar_w - filled)
        pct = st.bold(f"{frac * 100:5.1f}%")
        meta = st.dim(f"{_fmt_bytes(done)}/{_fmt_bytes(total)} · {_fmt_bytes(rate)}/s")
        msg = f"\r  {st.bold(f'{label:<12}')} {bar} {pct}  {meta}   "
    else:
        meta = st.dim(f"{_fmt_bytes(done)} · {_fmt_bytes(rate)}/s")
        msg = f"\r  {st.bold(f'{label:<12}')} {meta}   "
    stream.write(msg)
    stream.flush()


def fetch_asset(
    name,
    cache_root=None,
    base_url=None,
    mirror_url=None,
    quiet=False,
    retries=2,
    offline=False,
):
    """Download (if missing or corrupt) and return the verified local Path for a named release asset."""
    if name not in ASSETS:
        raise KeyError(f"unknown aniterm asset {name!r}; expected one of {sorted(ASSETS)}")
    filename, expected_sha, _ = ASSETS[name]
    dst_dir = cache_dir(cache_root)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / filename

    if dst.is_file():
        if expected_sha is None or sha256_file(dst) == expected_sha:
            return dst
        if offline or _truthy_env("ANITERM_OFFLINE"):
            raise RuntimeError(
                f"Offline mode enabled and cached {filename} at {dst} failed SHA-256 verification "
                f"(expected {expected_sha}). Re-fetch while online with: aniterm weights download {name}"
            )
        if not quiet:
            print(f"[aniterm] cached {filename} checksum mismatch; re-downloading...", file=sys.stderr)

    if offline or _truthy_env("ANITERM_OFFLINE"):
        hint = f" (sha256={expected_sha})" if expected_sha else ""
        raise RuntimeError(
            f"Offline mode enabled and {filename} is not cached at {dst}{hint}. "
            f"Pre-fetch while online with: aniterm weights download {name}"
        )

    class _RetryableDownloadError(Exception):
        pass

    urls = asset_urls(name, base_url=base_url, mirror_url=mirror_url)
    show_bar = (not quiet) and sys.stderr.isatty() and (not _truthy_env("ANITERM_NO_PROGRESS"))
    last_err = None
    retries = max(1, int(retries))
    import http.client
    import urllib.error
    import urllib.request

    lock_fd = None
    lock_path = dst_dir / f".{filename}.lock"
    try:
        try:
            import fcntl
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            raw_fd = os.open(lock_path, flags, 0o600)
            lock_fd = os.fdopen(raw_fd, "r+b")
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            # Another process may have completed the download while we waited for the lock.
            if dst.is_file() and (expected_sha is None or sha256_file(dst) == expected_sha):
                return dst
        except (ImportError, OSError):
            lock_fd = None

        for url in urls:
            for attempt in range(retries):
                tmp_path = None
                t0 = time.monotonic()
                last_bar = 0.0
                try:
                    if not quiet and not show_bar:
                        print(f"[aniterm] downloading {filename} from {url} ...", file=sys.stderr)
                    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        clen = resp.headers.get("Content-Length")
                        total = int(clen) if clen and clen.isdigit() else 0
                        done = 0
                        with tempfile.NamedTemporaryFile(delete=False, dir=dst_dir, prefix=f".{filename}.") as tmp:
                            tmp_path = Path(tmp.name)
                            h = hashlib.sha256()
                            while True:
                                chunk = resp.read(1 << 18)
                                if not chunk:
                                    break
                                tmp.write(chunk)
                                h.update(chunk)
                                done += len(chunk)
                                if show_bar:
                                    now = time.monotonic()
                                    if now - last_bar >= 0.08 or (total > 0 and done >= total):
                                        _render_progress(name, done, total, now - t0, sys.stderr)
                                        last_bar = now
                    if show_bar:
                        sys.stderr.write("\n")
                        sys.stderr.flush()
                    if total > 0 and done != total:
                        raise _RetryableDownloadError(
                            f"Truncated download for {filename}: got {done}/{total} bytes (url={url})"
                        )
                    digest = h.hexdigest()
                    if expected_sha is not None and digest != expected_sha:
                        raise _RetryableDownloadError(
                            f"SHA-256 mismatch for {filename}: got {digest}, expected {expected_sha} (url={url})"
                        )
                    try:
                        os.chmod(tmp_path, 0o644)
                    except OSError:
                        pass
                    os.replace(tmp_path, dst)
                    tmp_path = None
                    return dst
                except (
                    urllib.error.URLError,
                    http.client.HTTPException,
                    OSError,
                    TimeoutError,
                    _RetryableDownloadError,
                ) as err:
                    last_err = err
                    if show_bar:
                        sys.stderr.write("\n")
                        sys.stderr.flush()
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
                    if attempt + 1 < retries:
                        time.sleep(0.5 * (attempt + 1))
                except BaseException:
                    if show_bar:
                        sys.stderr.write("\n")
                        sys.stderr.flush()
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
                    raise
    finally:
        if lock_fd is not None:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                lock_fd.close()
            except OSError:
                pass

    hint = f" (expected sha256={expected_sha})" if expected_sha else ""
    raise RuntimeError(
        f"Failed to download {filename} (tried {', '.join(urls)}): {last_err}. "
        f"For offline use, place it at {dst}{hint} or pass --net /path/to/checkpoint."
    ) from last_err


def resolve_net_path(spec, cache_root=None, base_url=None, quiet=False, offline=False):
    """Resolve a preset name (e.g. 'v3.2') or local file path to an existing checkpoint Path."""
    if spec is None:
        spec = DEFAULT_PRESET
    s = str(spec)
    if s in MODEL_PRESETS and not Path(s).is_file():
        return fetch_asset(s, cache_root=cache_root, base_url=base_url, quiet=quiet, offline=offline)
    from aniterm.sources import normalize_local_path

    return Path(normalize_local_path(s))


def cache_summary(cache_root=None, verify_sha=False):
    """Return structured status of every known release asset in cache_dir without network I/O."""
    cdir = cache_dir(cache_root)
    rows = []
    total_bytes = 0
    for name, (fname, expected, desc) in ASSETS.items():
        p = cdir / fname
        exists = p.is_file()
        size = p.stat().st_size if exists else 0
        total_bytes += size
        valid = None
        if exists and verify_sha and expected:
            valid = sha256_file(p) == expected
        rows.append({
            "name": name,
            "filename": fname,
            "path": str(p),
            "cached": exists,
            "size_bytes": size,
            "sha256_pinned": expected,
            "sha256_valid": valid,
            "description": desc,
        })
    return {"cache_dir": str(cdir), "total_bytes": total_bytes, "assets": rows}


def clean_cache(cache_root=None):
    """Remove all cached aniterm release assets and return (removed_files, freed_bytes)."""
    cdir = cache_dir(cache_root)
    removed, freed = [], 0
    if not cdir.is_dir():
        return removed, freed
    known = {fname for fname, _, _ in ASSETS.values()}
    tmp_prefixes = tuple(f".{fname}." for fname in known)
    for p in list(cdir.iterdir()):
        if p.is_file() and (p.name in known or p.name.startswith(tmp_prefixes)):
            freed += p.stat().st_size
            p.unlink(missing_ok=True)
            removed.append(p.name)
    return removed, freed


_SAFETENSORS_MAX_HEADER = 1 << 20

_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_TORCH_DTYPE_TO_ST = {
    "torch.bool": "BOOL",
    "torch.uint8": "U8",
    "torch.int8": "I8",
    "torch.float8_e5m2": "F8_E5M2",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.int16": "I16",
    "torch.uint16": "U16",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int32": "I32",
    "torch.uint32": "U32",
    "torch.float32": "F32",
    "torch.int64": "I64",
    "torch.uint64": "U64",
    "torch.float64": "F64",
}

_NUMPY_KIND_SIZE_TO_ST = {
    ("b", 1): "BOOL",
    ("u", 1): "U8",
    ("i", 1): "I8",
    ("i", 2): "I16",
    ("u", 2): "U16",
    ("f", 2): "F16",
    ("i", 4): "I32",
    ("u", 4): "U32",
    ("f", 4): "F32",
    ("i", 8): "I64",
    ("u", 8): "U64",
    ("f", 8): "F64",
}


def _json_no_dup_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key in .safetensors header: {k!r}")
        out[k] = v
    return out


def _json_reject_constant(token):
    raise ValueError(f"Non-RFC-8259 JSON constant in .safetensors header: {token!r}")


def inspect_safetensors_header(path):
    """Strictly validate a .safetensors header (RFC-8259, zero deps) and return (header_dict, metadata_dict, data_base, file_size)."""
    p = Path(path)
    with open(p, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected a regular file for .safetensors: {p}")
        file_size = int(st.st_size)
        if file_size < 8:
            raise ValueError(f"Truncated .safetensors file ({file_size} bytes): {p}")
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"Failed to read .safetensors header length: {p}")
        if head[:4] == b"PK\x03\x04":
            raise ValueError(f"File is a ZIP / legacy .pt archive, not .safetensors: {p}")
        hlen = struct.unpack("<Q", head)[0]
        if hlen == 0 or hlen > _SAFETENSORS_MAX_HEADER or hlen > file_size - 8:
            raise ValueError(f"Invalid .safetensors header length {hlen} (file_size={file_size}): {p}")
        raw_hdr = f.read(hlen)
        if len(raw_hdr) != hlen:
            raise ValueError(f"Truncated .safetensors header ({len(raw_hdr)}/{hlen} bytes): {p}")

    try:
        hdr_text = raw_hdr.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in .safetensors header: {p}") from exc

    try:
        parsed = json.loads(
            hdr_text,
            object_pairs_hook=_json_no_dup_pairs,
            parse_constant=_json_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in .safetensors header: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(".safetensors header must be a JSON object")

    data_base = 8 + hlen
    data_len = file_size - data_base

    metadata = {}
    if "__metadata__" in parsed:
        raw_meta = parsed.pop("__metadata__")
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise ValueError(".safetensors __metadata__ must be an object mapping strings to strings")
        metadata = raw_meta

    header = {}
    spans = []
    for name, entry in parsed.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry in .safetensors header: {name!r}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported or invalid dtype {dtype!r} for tensor {name!r}")
        if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for tensor {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor {name!r}")
        begin, end = offsets
        if begin < 0 or end < begin or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets {offsets!r} for tensor {name!r} (data_len={data_len})")
        elem_bytes = _SAFETENSORS_DTYPE_BYTES[dtype]
        if 0 in shape:
            expected_bytes = 0
        else:
            numel = 1
            for d in shape:
                numel *= d
                if numel * elem_bytes > data_len:
                    raise ValueError(
                        f"Shape product overflow for tensor {name!r}: shape={shape} exceeds data_len={data_len}"
                    )
            expected_bytes = numel * elem_bytes
        if (end - begin) != expected_bytes:
            raise ValueError(
                f"Byte span mismatch for tensor {name!r}: got {end - begin}, expected {expected_bytes} "
                f"(dtype={dtype}, shape={shape})"
            )
        spans.append((begin, end))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}

    if spans:
        spans.sort()
        if spans[0][0] != 0:
            raise ValueError(f".safetensors data spans do not start at 0 (starts at {spans[0][0]})")
        for i in range(1, len(spans)):
            if spans[i][0] != spans[i - 1][1]:
                raise ValueError(
                    f".safetensors data spans are not contiguous between {spans[i - 1]} and {spans[i]}"
                )
        if spans[-1][1] != data_len:
            raise ValueError(f".safetensors trailing bytes after tensors ({spans[-1][1]} != {data_len})")
    elif data_len != 0:
        raise ValueError(f".safetensors has no tensors but {data_len} payload bytes")

    return header, metadata, data_base, file_size


def load_safetensors_raw(path):
    """Zero-dependency raw .safetensors loader returning (dict[name -> (dtype_str, shape_tuple, memoryview)], metadata)."""
    header, metadata, data_base, file_size = inspect_safetensors_header(path)
    data_len = file_size - data_base
    buf = bytearray(data_len)
    if data_len:
        with open(path, "rb") as f:
            f.seek(data_base)
            got = f.readinto(buf)
        if got != data_len:
            raise ValueError(f"Short read on .safetensors payload ({got}/{data_len} bytes): {path}")
    mv = memoryview(buf)
    tensors = {}
    for name, entry in header.items():
        b, e = entry["data_offsets"]
        tensors[name] = (entry["dtype"], tuple(entry["shape"]), mv[b:e])
    return tensors, metadata


def _extract_tensor_payload(name, val):
    """Normalize a torch.Tensor, np.ndarray, or raw (dtype, shape, bytes) tuple into (dtype_str, shape_list, bytes_like)."""
    if isinstance(val, tuple) and len(val) == 3 and isinstance(val[0], str):
        dtype_str, shape_in, raw = val
        if dtype_str not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r}")
        shape = [int(d) for d in shape_in]
        if any(d < 0 for d in shape):
            raise ValueError(f"Negative dimension in shape {shape!r} for {name!r}")
        mv = memoryview(raw).cast("B")
        data = mv if mv.c_contiguous else mv.tobytes()
        numel = 1
        for d in shape:
            numel *= d
        expected = numel * _SAFETENSORS_DTYPE_BYTES[dtype_str]
        if len(data) != expected:
            raise ValueError(f"Byte length mismatch for {name!r}: got {len(data)}, expected {expected}")
        return dtype_str, shape, data

    if hasattr(val, "detach") and hasattr(val, "data_ptr") and hasattr(val, "element_size"):
        t = val.detach().cpu().contiguous()
        dtype_str = _TORCH_DTYPE_TO_ST.get(str(t.dtype))
        if dtype_str is None:
            raise ValueError(f"Unsupported torch dtype {t.dtype} for {name!r}")
        shape = [int(d) for d in t.shape]
        nbytes = int(t.numel()) * int(t.element_size())
        data = ctypes.string_at(int(t.data_ptr()), nbytes) if nbytes else b""
        return dtype_str, shape, data

    if hasattr(val, "dtype") and hasattr(val, "shape") and hasattr(val, "tobytes"):
        dt = val.dtype
        dtype_str = _NUMPY_KIND_SIZE_TO_ST.get((dt.kind, dt.itemsize))
        if dtype_str is None:
            raise ValueError(f"Unsupported numpy dtype {dt} for {name!r}")
        arr = val
        if dt.itemsize > 1 and (dt.byteorder == ">" or (dt.byteorder == "=" and sys.byteorder == "big")):
            arr = arr.astype(dt.newbyteorder("<"), copy=False)
        shape = [int(d) for d in arr.shape]
        return dtype_str, shape, arr.tobytes(order="C")

    raise TypeError(
        f"Unsupported tensor type {type(val).__name__} for {name!r}; "
        f"expected torch.Tensor, np.ndarray, or (dtype_str, shape, bytes)"
    )


def save_safetensors(state_dict, path, metadata=None):
    """Save tensors atomically as .safetensors using pure Python stdlib (supports torch.Tensor, np.ndarray, or raw tuples)."""
    entries = []
    for name, val in state_dict.items():
        dt_str, shape, data = _extract_tensor_payload(str(name), val)
        entries.append((str(name), dt_str, shape, data))
    # Sort descending by dtype byte width (then name) to preserve natural payload alignment.
    entries.sort(key=lambda item: (-_SAFETENSORS_DTYPE_BYTES[item[1]], item[0]))

    meta = {"format": "aniterm"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    header = {"__metadata__": meta}
    offset = 0
    for name, dt_str, shape, data in entries:
        nbytes = len(data)
        header[name] = {"dtype": dt_str, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=out.parent, prefix=f".{out.name}.") as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(struct.pack("<Q", len(hdr_bytes)))
            tmp.write(hdr_bytes)
            for _, _, _, data in entries:
                if data:
                    tmp.write(data)
            tmp.flush()
        os.replace(tmp_path, out)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return out


def load_state_file(path, device="cpu"):
    """Load a checkpoint state_dict as torch.Tensors from .safetensors (stdlib reader) or legacy .pt (weights_only=True)."""
    p = Path(path)
    is_st = p.suffix.lower() == ".safetensors"
    if not is_st and p.suffix.lower() not in (".pt", ".pth"):
        with open(p, "rb") as f:
            head = f.read(9)
        if len(head) == 9 and head[:4] != b"PK\x03\x04":
            hlen = struct.unpack("<Q", head[:8])[0]
            is_st = (0 < hlen <= _SAFETENSORS_MAX_HEADER) and head[8:9] in (b"{", b" ", b"\t", b"\n", b"\r")

    if is_st:
        raw, _meta = load_safetensors_raw(p)
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "load_state_file() returns torch.Tensors and requires PyTorch (`pip install aniterm-cli[train]`); "
                "use load_safetensors_raw() or NativeRenderer for zero-PyTorch inference"
            ) from exc

        st_to_torch = {
            "BOOL": torch.bool,
            "U8": torch.uint8,
            "I8": torch.int8,
            "I16": torch.int16,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I32": torch.int32,
            "F32": torch.float32,
            "I64": torch.int64,
            "F64": torch.float64,
        }
        for st_k, attr in (("U16", "uint16"), ("U32", "uint32"), ("U64", "uint64")):
            if hasattr(torch, attr):
                st_to_torch[st_k] = getattr(torch, attr)

        state = {}
        dev_str = str(device)
        for name, (dt_str, shape, mv) in raw.items():
            tdt = st_to_torch.get(dt_str)
            if tdt is None:
                raise ValueError(f"Unsupported .safetensors dtype {dt_str!r} for torch tensor {name!r}")
            if len(mv) == 0:
                t = torch.empty(shape, dtype=tdt)
            else:
                t = torch.frombuffer(mv, dtype=tdt).reshape(shape).clone()
            if dev_str != "cpu":
                t = t.to(device)
            state[name] = t
        return state

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Legacy .pt checkpoint requires PyTorch (`pip install aniterm-cli[train]`) "
            "or convert once to .safetensors"
        ) from exc

    return torch.load(p, map_location=device, weights_only=True)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    # Support both positional subcommands (`aniterm weights list|download|clean|dir`) and legacy `--list`/`--download` flags.
    if raw and not raw[0].startswith("-"):
        sub, tail = raw[0], raw[1:]
        if sub == "list":
            raw = ["--list", *tail]
        elif sub == "clean":
            raw = ["--clean", *tail]
        elif sub == "dir":
            raw = ["--dir", *tail]
        elif sub == "download":
            if any(t in ("-h", "--help") for t in tail):
                raw = ["--help"]
            else:
                pos_assets = []
                flag_tail = []
                i = 0
                while i < len(tail):
                    tok = tail[i]
                    if tok in ("--cache-dir", "--color"):
                        flag_tail.append(tok)
                        if i + 1 < len(tail):
                            flag_tail.append(tail[i + 1])
                            i += 1
                    elif tok.startswith("-"):
                        flag_tail.append(tok)
                    else:
                        pos_assets.append(tok)
                    i += 1
                raw = ["--download", *(pos_assets or [DEFAULT_PRESET]), *flag_tail]

    p = argparse.ArgumentParser(
        prog="aniterm weights",
        description=(
            "List, download, or clean verified aniterm release weights & fonts.\n\n"
            "Subcommands:\n"
            "  aniterm weights list              List assets and cache status\n"
            "  aniterm weights download [NAME]   Download preset (default: v3.2, or vq1024, vq1024-font)\n"
            "  aniterm weights clean             Remove cached weights & fonts\n"
            "  aniterm weights dir               Print the cache directory path"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--list", action="store_true", help="List available release assets and cache status")
    p.add_argument("--download", nargs="+", metavar="ASSET", help="Download one or more assets by preset name")
    p.add_argument("--clean", action="store_true", help="Remove cached weights & fonts")
    p.add_argument("--dir", action="store_true", help="Print the cache directory path and exit")
    p.add_argument("--offline", action="store_true", help="Fail instead of downloading if not cached")
    p.add_argument("--cache-dir", default=None, help="Override cache directory")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(raw)

    from aniterm.ui import Style, format_error, kv_row, safe_print, section_header, use_color

    st = Style(use_color(args.color, sys.stdout), stream=sys.stdout)
    cdir = cache_dir(args.cache_dir)
    if args.dir:
        print(cdir)
        return 0
    if args.clean:
        removed, freed = clean_cache(cdir)
        if args.json:
            safe_print(json.dumps({"cache_dir": str(cdir), "removed": removed, "freed_bytes": freed}, indent=2))
        elif removed:
            safe_print(f"{st.ok()} Removed {st.bold(str(len(removed)))} file(s) ({_fmt_bytes(freed)}) from {st.dim(str(cdir))}")
        else:
            safe_print(f"  {st.dot()} Cache already clean {st.dim(f'({cdir})')}")
        return 0
    if args.download:
        downloaded = []
        for name in args.download:
            try:
                path = fetch_asset(name, cache_root=cdir, offline=args.offline)
            except (KeyError, RuntimeError, OSError) as exc:
                msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                fix = f"Available presets: {', '.join(sorted(ASSETS))}"
                if args.json:
                    safe_print(json.dumps({"ok": False, "error": msg}, indent=2))
                else:
                    safe_print(format_error(msg, fix=fix, color_mode=args.color), file=sys.stderr)
                return 1
            digest = sha256_file(path)
            sz = path.stat().st_size if path.is_file() else 0
            downloaded.append({"name": name, "path": str(path), "size_bytes": sz, "sha256": digest})
            if not args.json:
                safe_print(
                    f"{st.ok()} {st.bold(name)}  {st.arrow()}  {path}  "
                    f"{st.dim(f'({_fmt_bytes(sz)} · sha256 {digest[:12]})')}"
                )
        if args.json and not args.list:
            safe_print(json.dumps({"ok": True, "cache_dir": str(cdir), "downloaded": downloaded}, indent=2))
            return 0
    if args.list or not args.download:
        info = cache_summary(cdir)
        if args.json:
            safe_print(
                json.dumps(
                    {
                        "release": RELEASE_TAG,
                        "release_base": RELEASE_BASE,
                        "mirror": HF_MIRROR_BASE,
                        **info,
                    },
                    indent=2,
                )
            )
            return 0

        total_sz = _fmt_bytes(info["total_bytes"])
        safe_print(section_header("Weights & Assets", f"release {RELEASE_TAG}", style=st))
        safe_print(kv_row("Cache", f"{cdir}  {st.dim(f'({total_sz})')}", width=8, style=st))
        safe_print(kv_row("Sources", f"GitHub Releases  {st.sep()}  Hugging Face mirror", width=8, style=st))
        print()

        name_w = max(11, max(len(r["name"]) for r in info["assets"]))
        fname_w = max(24, max(len(r["filename"]) for r in info["assets"]))
        dash = "—" if st.unicode else "-"
        for row in info["assets"]:
            if row["cached"]:
                icon = st.ok() if st.enabled else "[OK]"
                badge = st.green("cached".ljust(7))
                sz = _fmt_bytes(row["size_bytes"])
            else:
                icon = st.dot() if st.enabled else "[--]"
                badge = st.dim("remote".ljust(7))
                sz = dash
            sha_s = row["sha256_pinned"][:12] if row["sha256_pinned"] else "unpinned"
            safe_print(
                f"  {icon}  {st.bold(row['name'].ljust(name_w))}  {badge}  "
                f"{sz:>9}   {row['filename'].ljust(fname_w)}  {st.dim(f'sha {sha_s}')}"
            )
            desc_pad = "     " if st.enabled else "        "
            safe_print(f"{desc_pad}{st.dim(row['description'])}")

        print()
        safe_print(
            f"  {st.dim('Download:')} {st.bold('aniterm weights download <name>')}  {st.sep()}  "
            f"{st.dim('Clean:')} aniterm weights clean"
        )
    return 0


if __name__ == "__main__":
    main()
