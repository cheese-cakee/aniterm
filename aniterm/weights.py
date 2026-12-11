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
import hashlib
import os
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
    if override is not None:
        return Path(override).expanduser()
    env = os.environ.get("ANITERM_CACHE_DIR")
    if env:
        return Path(env).expanduser()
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
    rate = done / max(elapsed, 1e-3)
    if total and total > 0:
        frac = min(1.0, done / total)
        bar_w = 22
        filled = int(round(frac * bar_w))
        bar = "#" * filled + "-" * (bar_w - filled)
        msg = f"\r  {label:<12} [{bar}] {frac * 100:5.1f}%  {_fmt_bytes(done)}/{_fmt_bytes(total)}  {_fmt_bytes(rate)}/s   "
    else:
        msg = f"\r  {label:<12} {_fmt_bytes(done)}  {_fmt_bytes(rate)}/s   "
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
    lock_key = hashlib.sha256(str(dst.resolve()).encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"aniterm-{lock_key}.lock"
    try:
        try:
            import fcntl
            lock_fd = open(lock_path, "a+b")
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
    return Path(s)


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


def save_safetensors(state_dict, path, metadata=None):
    """Save a PyTorch state_dict atomically as .safetensors (cloning contiguous tensors to avoid shared-memory errors)."""
    from safetensors.torch import save_file

    clean = {k: v.detach().cpu().clone().contiguous() for k, v in state_dict.items()}
    meta = {"format": "aniterm"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=out.parent, prefix=f".{out.name}.") as tmp:
            tmp_path = Path(tmp.name)
        save_file(clean, str(tmp_path), metadata=meta)
        os.replace(tmp_path, out)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return out


def load_state_file(path, device="cpu"):
    """Load a checkpoint state_dict from .safetensors (zero-pickle) or legacy .pt (weights_only=True)."""
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        # Always load to CPU first (avoids WSL2/Windows direct-CUDA mmap & torch.device quirks).
        state = load_file(str(p), device="cpu")
        if str(device) != "cpu":
            state = {k: v.to(device) for k, v in state.items()}
        return state
    import torch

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
                pos_assets = [t for t in tail if not t.startswith("-")]
                flag_tail = [t for t in tail if t.startswith("-")]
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
    args = p.parse_args(raw)

    cdir = cache_dir(args.cache_dir)
    if args.dir:
        print(cdir)
        return 0
    if args.clean:
        removed, freed = clean_cache(cdir)
        if removed:
            print(f"Removed {len(removed)} file(s) ({_fmt_bytes(freed)}) from {cdir}")
        else:
            print(f"Cache already clean ({cdir})")
        return 0
    if args.download:
        for name in args.download:
            try:
                path = fetch_asset(name, cache_root=cdir, offline=args.offline)
            except (KeyError, RuntimeError, OSError) as exc:
                msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
                print(f"error: {msg}", file=sys.stderr)
                return 1
            print(f"{name}: {path} (sha256={sha256_file(path)[:16]}...)")
    if args.list or not args.download:
        info = cache_summary(cdir)
        print(f"Release: {RELEASE_TAG} ({RELEASE_BASE})")
        print(f"Mirror:  {HF_MIRROR_BASE}")
        print(f"Cache:   {cdir} ({_fmt_bytes(info['total_bytes'])})")
        for row in info["assets"]:
            tag = "[cached]" if row["cached"] else "[remote]"
            sha_s = row["sha256_pinned"][:12] if row["sha256_pinned"] else "unpinned"
            sz = _fmt_bytes(row["size_bytes"]) if row["cached"] else "-"
            print(f"  {row['name']:<12} {tag:<9} {row['filename']:<28} {sz:>9}  sha={sha_s}  {row['description']}")
    return 0


if __name__ == "__main__":
    main()
