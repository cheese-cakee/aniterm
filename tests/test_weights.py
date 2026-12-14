"""Tests for aniterm.weights: safetensors roundtrip, SHA-256 verification, atomic cache, redirects, and UA header."""

import ctypes
import hashlib
import http.server
import json
import shutil
import struct
import subprocess
import threading
from pathlib import Path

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
    inspect_safetensors_header,
    load_safetensors_raw,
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


_C_ST_HARNESS = r"""
#include <stdint.h>
#include <string.h>
#include "safetensors_v3.h"

int test_st_open(const char *path, int *out_n_tensors) {
    aniterm_st_file_t sf;
    int rc = aniterm_st_open(path, &sf);
    if (out_n_tensors) *out_n_tensors = (rc == 0) ? sf.n_tensors : -1;
    if (rc == 0) aniterm_st_close(&sf);
    return rc;
}

int test_st_tensor_meta(const char *path, const char *name,
                        int *out_dtype, int *out_ndim,
                        uint64_t *out_begin, uint64_t *out_end) {
    aniterm_st_file_t sf;
    int rc = aniterm_st_open(path, &sf);
    if (rc != 0) return rc;
    const aniterm_st_tensor_t *t = aniterm_st_find(&sf, name);
    if (!t) { aniterm_st_close(&sf); return -100; }
    if (out_dtype) *out_dtype = t->dtype;
    if (out_ndim)  *out_ndim  = t->ndim;
    if (out_begin) *out_begin = t->off_begin;
    if (out_end)   *out_end   = t->off_end;
    aniterm_st_close(&sf);
    return 0;
}

int test_st_read_scalar_f32(const char *path, const char *name, float *out_val) {
    aniterm_st_file_t sf;
    int rc = aniterm_st_open(path, &sf);
    if (rc != 0) return rc;
    const aniterm_st_tensor_t *t = aniterm_st_find(&sf, name);
    rc = aniterm_st_read_f32(&sf, t, out_val, 1);
    aniterm_st_close(&sf);
    return rc;
}
"""


@pytest.fixture(scope="module")
def c_safetensors_lib(tmp_path_factory):
    """Compile a tiny C11 shim directly against csrc/safetensors_v3.h (skipped if no C compiler)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    root = Path(__file__).resolve().parent.parent
    csrc_dir = root / "csrc"
    if not (csrc_dir / "safetensors_v3.h").is_file():
        return None
    build_dir = tmp_path_factory.mktemp("st_v3_harness")
    src = build_dir / "st_harness.c"
    so = build_dir / "libst_harness.so"
    src.write_text(_C_ST_HARNESS, encoding="utf-8")
    subprocess.run(
        [cc, "-std=c11", "-O2", "-shared", "-fPIC", f"-I{csrc_dir}", str(src), "-o", str(so), "-lm"],
        check=True,
        capture_output=True,
        text=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.test_st_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.test_st_open.restype = ctypes.c_int
    lib.test_st_tensor_meta.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.test_st_tensor_meta.restype = ctypes.c_int
    lib.test_st_read_scalar_f32.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
    lib.test_st_read_scalar_f32.restype = ctypes.c_int
    return lib


def _write_raw_safetensors(path: Path, header_bytes: bytes, payload: bytes) -> Path:
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)
    return path


def test_safetensors_i64_and_0d_scalar_roundtrip(tmp_path, c_safetensors_lib):
    """V8 spec vector: I64 tensors and 0-D shape=[] scalars roundtrip cleanly in Python and C."""
    sd = {
        "scalar_i64": torch.tensor(0x0102030405060708, dtype=torch.int64),
        "scalar_f32": torch.tensor(3.25, dtype=torch.float32),
        "vec_i64": torch.tensor([-7, 0, 1234567890123], dtype=torch.int64),
    }
    p = save_safetensors(sd, tmp_path / "scalars.safetensors", metadata={"kind": "v8-scalars"})

    header, meta, _base, _fsz = inspect_safetensors_header(p)
    assert meta["kind"] == "v8-scalars"
    assert header["scalar_i64"]["dtype"] == "I64" and header["scalar_i64"]["shape"] == []
    assert header["scalar_f32"]["dtype"] == "F32" and header["scalar_f32"]["shape"] == []
    assert header["vec_i64"]["dtype"] == "I64" and header["vec_i64"]["shape"] == [3]

    raw, _ = load_safetensors_raw(p)
    assert raw["scalar_i64"][0] == "I64" and raw["scalar_i64"][1] == ()
    assert struct.unpack("<q", raw["scalar_i64"][2])[0] == 0x0102030405060708
    assert raw["scalar_f32"][0] == "F32" and raw["scalar_f32"][1] == ()
    assert struct.unpack("<f", raw["scalar_f32"][2])[0] == pytest.approx(3.25)

    loaded = load_state_file(p, device="cpu")
    for k, expected in sd.items():
        assert loaded[k].dtype == expected.dtype
        assert tuple(loaded[k].shape) == tuple(expected.shape)
        assert torch.equal(loaded[k], expected)

    if c_safetensors_lib is not None:
        dt = ctypes.c_int()
        ndim = ctypes.c_int()
        b0 = ctypes.c_uint64()
        b1 = ctypes.c_uint64()
        rc = c_safetensors_lib.test_st_tensor_meta(
            str(p).encode(), b"scalar_i64",
            ctypes.byref(dt), ctypes.byref(ndim), ctypes.byref(b0), ctypes.byref(b1),
        )
        assert rc == 0 and dt.value == 4 and ndim.value == 0 and (b1.value - b0.value) == 8

        fval = ctypes.c_float()
        rc_f = c_safetensors_lib.test_st_read_scalar_f32(str(p).encode(), b"scalar_f32", ctypes.byref(fval))
        assert rc_f == 0 and fval.value == pytest.approx(3.25)


def test_safetensors_out_of_order_keys_and_escaped_metadata(tmp_path, c_safetensors_lib):
    """V8 spec vectors: out-of-order JSON tensor keys and RFC-8259 escaped __metadata__ ('bs': '\\\\}') accepted."""
    # Deliberately list tensor offsets out of order: z_second [8, 16] before a_first [0, 8], plus 0-len tensor.
    # Wire JSON contains valid RFC-8259 escapes: "bs":"\\\\}", "bs1":"\\}", "q":"\"}" (traps naive brace counters).
    raw_hdr = (
        r'{"__metadata__":{"bs":"\\\\}","bs1":"\\}","q":"\"}"},'
        r'"z_second":{"dtype":"I64","shape":[],"data_offsets":[8,16]},'
        r'"empty_f32":{"dtype":"F32","shape":[0],"data_offsets":[8,8]},'
        r'"a_first":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
    ).encode("utf-8")
    payload = struct.pack("<2fq", 1.5, -2.25, -9876543210123)
    p = _write_raw_safetensors(tmp_path / "ooo_meta.safetensors", raw_hdr, payload)

    header, meta, _base, _fsz = inspect_safetensors_header(p)
    assert meta["bs"] == "\\\\}"
    assert meta["bs1"] == "\\}"
    assert meta["q"] == '"}'
    assert set(header.keys()) == {"z_second", "empty_f32", "a_first"}

    loaded = load_state_file(p, device="cpu")
    assert torch.equal(loaded["z_second"], torch.tensor(-9876543210123, dtype=torch.int64))
    assert torch.allclose(loaded["a_first"], torch.tensor([1.5, -2.25], dtype=torch.float32))
    assert loaded["empty_f32"].shape == (0,)

    if c_safetensors_lib is not None:
        nt = ctypes.c_int()
        rc = c_safetensors_lib.test_st_open(str(p).encode(), ctypes.byref(nt))
        assert rc == 0 and nt.value == 3

    # Also test escaped metadata containing literal '\\\\}' (two backslashes + closing brace) via json.dumps.
    hdr2 = json.dumps(
        {
            "__metadata__": {"bs": "\\\\}", "nested_brace": "a\\}b\\\\}c"},
            "b_hi": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
            "a_lo": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    p2 = _write_raw_safetensors(tmp_path / "ooo_meta2.safetensors", hdr2, struct.pack("<2f", 7.0, 9.0))
    _h2, m2, _, _ = inspect_safetensors_header(p2)
    assert m2["bs"] == "\\\\}"
    if c_safetensors_lib is not None:
        nt2 = ctypes.c_int()
        assert c_safetensors_lib.test_st_open(str(p2).encode(), ctypes.byref(nt2)) == 0 and nt2.value == 2


def test_safetensors_security_rejections(tmp_path, c_safetensors_lib):
    """V8 security vectors: file_size < 8, duplicate JSON keys, internal offset gap, and ZIP PK\\x03\\x04 rejected."""
    cases = []

    # 1. file_size < 8 (0, 3, 7 bytes)
    for sz in (0, 3, 7):
        p = tmp_path / f"short_{sz}.safetensors"
        p.write_bytes(b"\x01" * sz)
        cases.append((f"short_{sz}", p))

    # 2. Duplicate top-level tensor JSON key
    dup_hdr = (
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}'
    )
    cases.append(("dup_tensor_key", _write_raw_safetensors(tmp_path / "dup_key.safetensors", dup_hdr, b"\x00" * 8)))

    # 3. Duplicate __metadata__ key
    dup_meta_hdr = (
        b'{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"},'
        b'"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    )
    cases.append(("dup_metadata", _write_raw_safetensors(tmp_path / "dup_meta.safetensors", dup_meta_hdr, b"\x00" * 4)))

    # 4. Internal offset gap: [0, 4] then [8, 12] (missing [4, 8])
    gap_hdr = (
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
        b'"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}'
    )
    cases.append(("offset_gap", _write_raw_safetensors(tmp_path / "gap.safetensors", gap_hdr, b"\x00" * 12)))

    # 5. Non-zero starting offset [4, 8]
    nz_hdr = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}'
    cases.append(("nonzero_start", _write_raw_safetensors(tmp_path / "nz.safetensors", nz_hdr, b"\x00" * 8)))

    # 6. Overlapping spans [0, 8] and [4, 12]
    ov_hdr = (
        b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
        b'"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}'
    )
    cases.append(("overlap", _write_raw_safetensors(tmp_path / "overlap.safetensors", ov_hdr, b"\x00" * 12)))

    # 7. ZIP / legacy .pt magic (PK\x03\x04)
    p_zip = tmp_path / "legacy_zip.safetensors"
    p_zip.write_bytes(b"PK\x03\x04" + b"\x14\x00\x00\x00" + b"\x00" * 64)
    cases.append(("zip_magic", p_zip))

    # 8. Oversized header_len > file_size - 8
    p_big = tmp_path / "big_hlen.safetensors"
    p_big.write_bytes(struct.pack("<Q", 4096) + b"{}")
    cases.append(("big_hlen", p_big))

    for label, path in cases:
        with pytest.raises(ValueError):
            inspect_safetensors_header(path)
        with pytest.raises(ValueError):
            load_safetensors_raw(path)
        if c_safetensors_lib is not None:
            nt = ctypes.c_int()
            rc = c_safetensors_lib.test_st_open(str(path).encode(), ctypes.byref(nt))
            assert rc == -4, f"C aniterm_st_open failed to reject {label}: rc={rc}"


def test_weights_cli_list_clean_dir_and_json(tmp_path, monkeypatch, capsys):
    """Verify `aniterm weights` CLI formatting, --json contracts, dir output, and clean error handling."""
    from aniterm.weights import main as weights_main

    cdir = tmp_path / "wcache"
    cdir.mkdir()
    monkeypatch.setenv("NO_COLOR", "1")

    assert weights_main(["dir", "--cache-dir", str(cdir)]) == 0
    assert capsys.readouterr().out.strip() == str(cdir)

    assert weights_main(["list", "--cache-dir", str(cdir)]) == 0
    out_list = capsys.readouterr().out
    assert "Weights & Assets" in out_list and "v3.2" in out_list and "\x1b[" not in out_list

    assert weights_main(["list", "--json", "--cache-dir", str(cdir)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cache_dir"] == str(cdir)
    assert any(a["name"] == "v3.2" for a in data["assets"])

    assert weights_main(["clean", "--json", "--cache-dir", str(cdir)]) == 0
    cleaned = json.loads(capsys.readouterr().out)
    assert cleaned["removed"] == [] and cleaned["freed_bytes"] == 0

    rc_bad = weights_main(["download", "no_such_preset", "--cache-dir", str(cdir)])
    err_bad = capsys.readouterr().err
    assert rc_bad == 1 and "no_such_preset" in err_bad and "Traceback" not in err_bad
