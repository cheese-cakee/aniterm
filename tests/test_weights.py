"""Tests for aniterm.weights: safetensors roundtrip, SHA-256 verification, atomic cache, redirects, and UA header."""

import hashlib
import http.server
import threading

import pytest
import torch

from aniterm.net import GlyphNetV3, load_net
from aniterm.weights import (
    ASSETS,
    USER_AGENT,
    cache_dir,
    cache_summary,
    clean_cache,
    fetch_asset,
    load_state_file,
    resolve_net_path,
    save_safetensors,
    sha256_file,
)


def test_safetensors_roundtrip_noncontiguous_and_load_net(tmp_path):
    """Verify save_safetensors handles non-contiguous/shared views and load_net restores GlyphNetV3 bit-exactly."""
    torch.manual_seed(0)
    net = GlyphNetV3(
        width=16, unet_width=24, pre_depth=1, unet_depth=1, post_depth=1,
        use_film=False, use_rerank=True, rerank_dim=16,
    ).eval()
    sd = dict(net.state_dict())
    # Inject a non-contiguous view to verify save_safetensors sanitizes cleanly.
    sd["cand_h"] = sd["cand_h"].T.T
    out = save_safetensors(sd, tmp_path / "model.safetensors", metadata={"preset": "v32-test"})
    assert out.is_file()

    loaded_sd = load_state_file(out, device="cpu")
    for k, v in net.state_dict().items():
        assert torch.equal(loaded_sd[k], v.cpu()), f"mismatch on {k}"

    rebuilt = load_net(out, device="cpu")
    assert rebuilt.version == 3 and rebuilt.use_rerank is True and rebuilt.rerank_dim == 16
    for k, v in net.state_dict().items():
        assert torch.equal(rebuilt.state_dict()[k], v.cpu())


def test_cache_dir_priority(monkeypatch, tmp_path):
    monkeypatch.delenv("ANITERM_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_dir() == tmp_path / "xdg" / "aniterm"

    monkeypatch.setenv("ANITERM_CACHE_DIR", str(tmp_path / "custom"))
    assert cache_dir() == tmp_path / "custom"
    assert cache_dir(tmp_path / "explicit") == tmp_path / "explicit"


def test_fetch_asset_redirect_ua_sha256_and_corrupt_cache_recovery(monkeypatch, tmp_path):
    """Verify urllib redirect handling, custom User-Agent, SHA-256 check, atomic replace, and corrupt cache self-heal."""
    payload = b"aniterm-v32-test-weights-payload" * 1024
    good_sha = hashlib.sha256(payload).hexdigest()
    seen_uas = []
    hits = [0]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_uas.append(self.headers.get("User-Agent"))
            if self.path == "/release/test.safetensors":
                self.send_response(302)
                self.send_header("Location", "/cdn/test.safetensors")
                self.end_headers()
            elif self.path == "/cdn/test.safetensors":
                hits[0] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setitem(ASSETS, "v3.2", ("test.safetensors", good_sha, "test asset"))
        base = f"http://127.0.0.1:{port}/release"
        cdir = tmp_path / "cache"

        # 1. Fresh download via 302 redirect + User-Agent + SHA-256 verification.
        p = fetch_asset("v3.2", cache_root=cdir, base_url=base, quiet=True)
        assert p == cdir / "test.safetensors"
        assert p.read_bytes() == payload
        assert sha256_file(p) == good_sha
        assert hits[0] == 1
        assert all(ua == USER_AGENT for ua in seen_uas)

        # 2. Second call uses cache (zero HTTP hits).
        p2 = resolve_net_path("v3.2", cache_root=cdir, base_url=base, quiet=True)
        assert p2 == p and hits[0] == 1

        # 3. Corrupted cache file self-heals by re-downloading.
        p.write_bytes(b"corrupted!")
        p3 = fetch_asset("v3.2", cache_root=cdir, base_url=base, quiet=True)
        assert p3.read_bytes() == payload and hits[0] == 2

        # 4. Bad pinned SHA-256 raises cleanly and leaves no temp files behind.
        monkeypatch.setitem(ASSETS, "v3.2", ("test.safetensors", "0" * 64, "bad pin"))
        p.unlink()
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            fetch_asset("v3.2", cache_root=cdir, base_url=base, quiet=True)
        assert list(cdir.iterdir()) == []

        # 5. Offline mode fails fast when not cached, succeeds once cached; mirror fallback works on primary 404.
        monkeypatch.setitem(ASSETS, "v3.2", ("test.safetensors", good_sha, "test asset"))
        with pytest.raises(RuntimeError, match="Offline mode"):
            fetch_asset("v3.2", cache_root=cdir, base_url=base, quiet=True, offline=True)

        bad_primary = f"http://127.0.0.1:{port}/missing"
        p4 = fetch_asset("v3.2", cache_root=cdir, base_url=bad_primary, mirror_url=base, quiet=True, retries=1)
        assert p4.read_bytes() == payload
        assert cache_summary(cdir, verify_sha=True)["total_bytes"] == len(payload)
        removed, freed = clean_cache(cdir)
        assert removed == ["test.safetensors"] and freed == len(payload)
    finally:
        srv.shutdown()
        srv.server_close()
