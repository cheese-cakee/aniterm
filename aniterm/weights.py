"""Zero-dependency weight & asset fetcher for aniterm GitHub Releases (SHA-256 verified, atomic XDG cache).

Supports:
  - Named presets (`v3.2`, `vq1024`, `vq1024-font`) fetched directly from
    GitHub Releases CDN (`releases/download/<tag>/<file>`, avoiding api.github.com rate limits).
  - Atomic same-filesystem writes via NamedTemporaryFile + os.replace, verified against pinned 64-hex SHA-256.
  - Safe `.safetensors` serialization (with full backward-compatible `.pt` `weights_only=True` fallback).

CLI:
    python -m aniterm.weights --list
    python -m aniterm.weights --download v3.2 vq1024 vq1024-font
"""

import argparse
import hashlib
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch

RELEASE_TAG = "v3.2"
REPO_SLUG = "cheese-cakee/aniterm"
RELEASE_BASE = f"https://github.com/{REPO_SLUG}/releases/download/{RELEASE_TAG}"
USER_AGENT = f"aniterm/{RELEASE_TAG.lstrip('v')}"

# Pinned release manifest: name -> (filename, sha256_hex_or_None, description)
ASSETS = {
    "v3.2": (
        "aniterm_v32.safetensors",
        "708ca378470e83442f0477cf4f84522e1d3210410500c69f46c9efca6e87544f",
        "GlyphNet v3.2 flagship (stock 739 Cascadia Mono, nonlinear reranker + Stage-2 RL)",
    ),
    "vq1024": (
        "aniterm_vq1024.safetensors",
        "de6caadd98dccecc550fb7ced655c4a8655ee8bfab6534d06933e20fdc26460c",
        "GlyphNet v3 VQ-1024a custom-font upgrade (requires AnitermVQ1024.ttf)",
    ),
    "vq1024-font": (
        "AnitermVQ1024.ttf",
        "14903e637cbe9b55e81542e075628daa2c024d8bb2aed03e8d91c87d767021c6",
        "Custom monospace TrueType PUA font (U+E000..U+E3FF) for --net vq1024",
    ),
}

DEFAULT_PRESET = "v3.2"
MODEL_PRESETS = ("v3.2", "vq1024")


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
    """Return the direct GitHub Releases CDN URL for a named asset."""
    if name not in ASSETS:
        raise KeyError(f"unknown aniterm asset {name!r}; expected one of {sorted(ASSETS)}")
    filename = ASSETS[name][0]
    base = (base_url or RELEASE_BASE).rstrip("/")
    return f"{base}/{filename}"


def fetch_asset(name, cache_root=None, base_url=None, quiet=False, retries=3):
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
        if not quiet:
            print(f"[aniterm] cached {filename} checksum mismatch; re-downloading...", file=sys.stderr)

    url = asset_url(name, base_url=base_url)
    if not quiet:
        print(f"[aniterm] downloading {filename} from {url} ...", file=sys.stderr)

    last_err = None
    for attempt in range(retries):
        tmp_path = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                with tempfile.NamedTemporaryFile(delete=False, dir=dst_dir, prefix=f".{filename}.") as tmp:
                    tmp_path = Path(tmp.name)
                    h = hashlib.sha256()
                    while True:
                        chunk = resp.read(1 << 18)
                        if not chunk:
                            break
                        tmp.write(chunk)
                        h.update(chunk)
            digest = h.hexdigest()
            if expected_sha is not None and digest != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {filename}: got {digest}, expected {expected_sha} (url={url})"
                )
            os.replace(tmp_path, dst)
            tmp_path = None
            return dst
        except (urllib.error.URLError, OSError, TimeoutError) as err:
            last_err = err
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    hint = f" (expected sha256={expected_sha})" if expected_sha else ""
    raise RuntimeError(
        f"Failed to download {filename} from {url}: {last_err}. "
        f"For offline use, place it at {dst}{hint} or pass --net /path/to/checkpoint."
    ) from last_err


def resolve_net_path(spec, cache_root=None, base_url=None, quiet=False):
    """Resolve a preset name (e.g. 'v32-sharp') or local file path to an existing checkpoint Path."""
    if spec is None:
        spec = DEFAULT_PRESET
    s = str(spec)
    if s in MODEL_PRESETS and not Path(s).exists():
        return fetch_asset(s, cache_root=cache_root, base_url=base_url, quiet=quiet)
    return Path(s)


def save_safetensors(state_dict, path, metadata=None):
    """Save a PyTorch state_dict cleanly as .safetensors (cloning contiguous tensors to avoid shared-memory errors)."""
    from safetensors.torch import save_file

    clean = {k: v.detach().cpu().clone().contiguous() for k, v in state_dict.items()}
    meta = {"format": "aniterm"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(clean, str(out), metadata=meta)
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
    return torch.load(p, map_location=device, weights_only=True)


def main():
    p = argparse.ArgumentParser(description="List or download verified aniterm release weights & fonts")
    p.add_argument("--list", action="store_true", help="List available release assets and cache status")
    p.add_argument("--download", nargs="+", metavar="ASSET", help="Download one or more assets by preset name")
    p.add_argument("--cache-dir", default=None, help="Override cache directory")
    args = p.parse_args()

    cdir = cache_dir(args.cache_dir)
    if args.download:
        for name in args.download:
            path = fetch_asset(name, cache_root=cdir)
            print(f"{name}: {path} (sha256={sha256_file(path)[:16]}...)")
    if args.list or not args.download:
        print(f"Release: {RELEASE_TAG} ({RELEASE_BASE})")
        print(f"Cache:   {cdir}")
        for name, (fname, sha, desc) in ASSETS.items():
            cached = (cdir / fname).is_file()
            tag = "[cached]" if cached else "[remote]"
            sha_s = sha[:12] if sha else "unpinned"
            print(f"  {name:<14} {tag:<9} {fname:<40} sha={sha_s}  {desc}")


if __name__ == "__main__":
    main()
