"""Hermetic unit and integration tests for `aniterm.update` (PEP 440, HTTP safety, cache, detection, CLI)."""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from aniterm.config import load_config
from aniterm import update as upd


# ---------------------------------------------------------------------------
# Helpers: hermetic loopback HTTP server & fake dist metadata
# ---------------------------------------------------------------------------


class _FakeDist:
    def __init__(self, *, direct_url: dict | None = None, installer: str = ""):
        self._files: dict[str, str] = {}
        if direct_url is not None:
            self._files["direct_url.json"] = json.dumps(direct_url)
        if installer:
            self._files["INSTALLER"] = installer

    def read_text(self, name: str) -> str | None:
        return self._files.get(name)


def _start_server(handler_cls):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port, th


def _stop_server(srv, th):
    srv.shutdown()
    srv.server_close()
    th.join(timeout=2.0)


def _wait_background_idle(timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        lock = upd._REFRESH_STATE.get("lock")
        if lock is None:
            return
        with lock:
            if not upd._REFRESH_STATE["active"]:
                return
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# 1. PEP 440 parsing, comparison, prerelease detection & target validation
# ---------------------------------------------------------------------------


def test_pep440_parse_and_ordering():
    assert upd.parse_version("0.6.10") > upd.parse_version("0.6.2")
    assert upd.parse_version("0.6") == upd.parse_version("0.6.0") == upd.parse_version("0.6.0.0")
    assert upd.parse_version("0.7.0rc1") < upd.parse_version("0.7.0")
    assert upd.parse_version("v0.6.1") == upd.parse_version("0.6.1")
    assert upd.parse_version("V0.6.1") == upd.parse_version("0.6.1")
    assert upd.parse_version("1!0.1.0") > upd.parse_version("99.0.0")
    assert upd.parse_version("1.0+abc.1") > upd.parse_version("1.0")
    assert upd.parse_version("1.0+1") > upd.parse_version("1.0+a")

    ordered = [
        "1.0.dev0",
        "1.0a1.dev0",
        "1.0a1",
        "1.0a1.post0.dev0",
        "1.0a1.post0",
        "1.0b1",
        "1.0rc1",
        "1.0",
        "1.0.post0.dev0",
        "1.0.post0",
        "1.0.post1",
    ]
    parsed = [upd.parse_version(v) for v in ordered]
    assert all(p is not None for p in parsed)
    for lo, hi in zip(parsed, parsed[1:]):
        assert lo < hi


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "not-a-version",
        "vv0.6.1",
        "0.6.1\n",
        "0.6.1\r\n",
        "\x1b[31m0.6.1\x1b[0m",
        "0.6.1\u00e9",
        "0.6..1",
        "1." + "0" * 140,
        None,
        123,
    ],
)
def test_parse_version_rejects_invalid(bad):
    assert upd.parse_version(bad) is None
    assert upd.is_prerelease(bad) is False


def test_is_prerelease_and_is_newer():
    for pre in ("0.7.0a1", "0.7.0alpha2", "0.7.0b1", "0.7.0beta2", "0.7.0rc1", "0.7.0.dev0", "0.7.0a1.post0"):
        assert upd.is_prerelease(pre) is True
    for stable in ("0.7.0", "v0.7.0", "0.7.0.post1", "0.7.0+local"):
        assert upd.is_prerelease(stable) is False

    assert upd.is_newer("0.6.10", "0.6.2") is True
    assert upd.is_newer("0.6.2", "0.6.10") is False
    assert upd.is_newer("0.6.0", "0.6") is False
    assert upd.is_newer("0.7.0rc1", "0.6.9") is False
    assert upd.is_newer("0.7.0rc1", "0.6.9", include_prerelease=True) is True
    assert upd.is_newer("0.7.0", "0.7.0rc1") is True
    assert upd.is_newer("invalid", "0.6.0") is False
    assert upd.is_newer("0.7.0", "invalid") is False


@pytest.mark.parametrize(
    "good",
    [
        "0.6.1",
        "0.6.10",
        "0.7.0rc1",
        "1.0.0.post1",
        "1.0.0.dev0",
        "1.0.0+local.1",
    ],
)
def test_validate_target_version_accepts_valid(good):
    assert upd.validate_target_version(good) == good


@pytest.mark.parametrize(
    "bad",
    [
        "--index-url=https://evil.example/simple",
        "-e",
        "-r",
        "foo@https://evil.example/pkg.whl",
        "aniterm@https://evil.example/pkg.whl",
        "0.6.1 @ https://evil.example/pkg.whl",
        "\x1b[31m0.6.1\x1b[0m",
        "0.6.1\x1b]0;pwn\x07",
        "0.6.1\n--extra-index-url=https://evil.example",
        "v0.6.1",
        "../0.6.1",
        "0.6.1/wheel",
        "0.6.1;id",
        "0.6.1\u200b",
        "",
        "0.6..1",
        None,
    ],
)
def test_validate_target_version_rejects_injections(bad):
    assert upd.validate_target_version(bad) is None


# ---------------------------------------------------------------------------
# 2. Hermetic local HTTP server tests (PyPI, GitHub, 1 MiB cap, redirects, HTTPS)
# ---------------------------------------------------------------------------


def test_fetch_pypi_picks_highest_non_yanked_and_respects_pre():
    seen_headers: list[dict[str, str | None]] = []
    pypi_payload = {
        "info": {
            "version": "0.6.11",
            "release_url": "https://pypi.org/project/aniterm/0.6.10/",
        },
        "releases": {
            "0.6.2": [{"filename": "aniterm-0.6.2.whl", "yanked": False}],
            "0.6.10": [
                {"filename": "aniterm-0.6.10.tar.gz", "yanked": True},
                {"filename": "aniterm-0.6.10.whl", "yanked": False},
            ],
            "0.6.11": [
                {"filename": "aniterm-0.6.11.whl", "yanked": True},
                {"filename": "aniterm-0.6.11.tar.gz", "yanked": True},
            ],
            "0.7.0rc1": [{"filename": "aniterm-0.7.0rc1.whl", "yanked": False}],
            "0.7.0rc2": [{"filename": "aniterm-0.7.0rc2.whl", "yanked": True}],
            "0.8.0": [],  # empty file list must be ignored
        },
    }
    body = json.dumps(pypi_payload).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_headers.append(
                {
                    "ua": self.headers.get("User-Agent"),
                    "accept": self.headers.get("Accept"),
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        env = {"ANITERM_UPDATE_URL": f"http://127.0.0.1:{port}/pypi/aniterm/json"}
        res_stable = upd.fetch_latest_version(env=env, include_prerelease=False)
        assert res_stable["ok"] is True
        assert res_stable["source"] == "pypi"
        assert res_stable["latest_version"] == "0.6.10"
        assert res_stable["release_url"] == "https://pypi.org/project/aniterm/0.6.10/"

        res_pre = upd.fetch_latest_version(env=env, include_prerelease=True)
        assert res_pre["ok"] is True
        assert res_pre["latest_version"] == "0.7.0rc1"

        assert seen_headers[0]["ua"] == upd.UPDATE_USER_AGENT
        assert seen_headers[0]["accept"] == "application/json"
    finally:
        _stop_server(srv, th)


def test_fetch_pypi_all_yanked_info_version_rejected():
    payload = {
        "info": {"version": "0.6.11", "yanked": False},
        "releases": {
            "0.6.11": [{"filename": "aniterm-0.6.11.whl", "yanked": True}],
        },
    }
    assert upd._parse_pypi_payload(payload, include_prerelease=False) is None


def test_fetch_github_rejects_two_part_weight_tag_and_accepts_three_part():
    routes = {
        "/weight-tag": {
            "tag_name": "v3.2",
            "draft": False,
            "prerelease": False,
            "html_url": "https://github.com/example/aniterm/releases/tag/v3.2",
        },
        "/draft": {
            "tag_name": "v0.7.9",
            "draft": True,
            "prerelease": False,
            "html_url": "https://github.com/example/aniterm/releases/tag/v0.7.9",
        },
        "/prerelease": {
            "tag_name": "v0.8.0rc1",
            "draft": False,
            "prerelease": True,
            "html_url": "https://github.com/example/aniterm/releases/tag/v0.8.0rc1",
        },
        "/release": {
            "tag_name": "v0.7.5",
            "draft": False,
            "prerelease": False,
            "html_url": "https://github.com/example/aniterm/releases/tag/v0.7.5",
        },
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        base = f"http://127.0.0.1:{port}"
        res_weight = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/weight-tag"})
        assert res_weight["ok"] is False
        assert res_weight["latest_version"] is None

        res_draft = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/draft"})
        assert res_draft["ok"] is False

        res_pre_off = upd.fetch_latest_version(
            env={"ANITERM_UPDATE_URL": f"{base}/prerelease"}, include_prerelease=False
        )
        assert res_pre_off["ok"] is False

        res_pre_on = upd.fetch_latest_version(
            env={"ANITERM_UPDATE_URL": f"{base}/prerelease"}, include_prerelease=True
        )
        assert res_pre_on["ok"] is True
        assert res_pre_on["latest_version"] == "0.8.0rc1"

        res_ok = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/release"})
        assert res_ok["ok"] is True
        assert res_ok["source"] == "github"
        assert res_ok["latest_version"] == "0.7.5"
        assert res_ok["release_url"] == "https://github.com/example/aniterm/releases/tag/v0.7.5"
    finally:
        _stop_server(srv, th)


def test_fetch_production_fallback_pypi_to_github(monkeypatch):
    calls: list[str] = []

    def fake_fetch(url, *, timeout, allow_local_http=False, **kwargs):
        calls.append(url)
        assert allow_local_http is False
        if url == upd.PYPI_JSON_URL:
            raise OSError("simulated PyPI outage")
        if url == upd.GITHUB_LATEST_RELEASE_API:
            return {
                "tag_name": "v0.7.5",
                "draft": False,
                "prerelease": False,
                "html_url": "https://github.com/example/aniterm/releases/tag/v0.7.5",
            }
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(upd, "_fetch_json", fake_fetch)
    res = upd.fetch_latest_version(env={})
    assert calls == [upd.PYPI_JSON_URL, upd.GITHUB_LATEST_RELEASE_API]
    assert res["ok"] is True
    assert res["source"] == "github"
    assert res["latest_version"] == "0.7.5"


def test_fetch_rejects_oversized_response_both_declared_and_streamed():
    over_cap = upd.MAX_RESPONSE_BYTES + 4096

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self):
            if self.path == "/declared-big":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(over_cap))
                self.end_headers()
                try:
                    self.wfile.write(b"{}")
                except OSError:
                    pass
            elif self.path == "/streamed-big":
                # No Content-Length header: client must enforce byte cap while reading chunks.
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                chunk = b" " * 65536
                sent = 0
                try:
                    self.wfile.write(b'{"info":{"version":"0.9.0"},"pad":"')
                    while sent < over_cap:
                        self.wfile.write(chunk)
                        sent += len(chunk)
                    self.wfile.write(b'"}')
                except OSError:
                    pass
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        base = f"http://127.0.0.1:{port}"
        res_decl = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/declared-big"})
        assert res_decl["ok"] is False
        assert "exceeds" in (res_decl["error"] or "").lower()

        res_stream = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/streamed-big"})
        assert res_stream["ok"] is False
        assert "exceeded" in (res_stream["error"] or "").lower()
    finally:
        _stop_server(srv, th)


def test_fetch_redirect_cap_and_non_https_rejection():
    ok_body = json.dumps(
        {
            "tag_name": "v0.7.5",
            "draft": False,
            "prerelease": False,
            "html_url": "https://github.com/example/aniterm/releases/tag/v0.7.5",
        }
    ).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/chain/"):
                rem = int(self.path.rsplit("/", 1)[1])
                if rem > 0:
                    self.send_response(302)
                    self.send_header("Location", f"/chain/{rem - 1}")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ok_body)))
                self.end_headers()
                self.wfile.write(ok_body)
            elif self.path == "/redir-http-remote":
                self.send_response(302)
                self.send_header("Location", "http://example.com/malicious.json")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        base = f"http://127.0.0.1:{port}"
        # <= 5 redirects succeed.
        res_ok = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/chain/3"})
        assert res_ok["ok"] is True
        assert res_ok["latest_version"] == "0.7.5"

        # > 5 redirects fail.
        res_too_many = upd.fetch_latest_version(env={"ANITERM_UPDATE_URL": f"{base}/chain/6"})
        assert res_too_many["ok"] is False

        # Redirect from localhost HTTP to non-localhost HTTP is rejected before connecting.
        res_downgrade = upd.fetch_latest_version(
            env={"ANITERM_UPDATE_URL": f"{base}/redir-http-remote"}
        )
        assert res_downgrade["ok"] is False
        assert "non-https" in (res_downgrade["error"] or "").lower()
    finally:
        _stop_server(srv, th)

    # Non-HTTPS URLs for non-localhost hosts (and non-HTTP schemes) are rejected immediately.
    for bad_url in (
        "http://pypi.org/pypi/aniterm/json",
        "http://example.com/update.json",
        "file:///etc/passwd",
        "ftp://example.com/update.json",
        "https://example.com/bad\r\nheader",
    ):
        res = upd.fetch_latest_version(url=bad_url)
        assert res["ok"] is False
        assert res["latest_version"] is None

    # Even loopback HTTP is rejected when allow_local_http=False.
    with pytest.raises(ValueError, match="non-HTTPS"):
        upd._validate_fetch_url("http://127.0.0.1:8080/test", allow_local_http=False)


# ---------------------------------------------------------------------------
# 3. Atomic symlink-safe cache, TTL, clock-skew, error backoff & live clear
# ---------------------------------------------------------------------------


def test_cache_roundtrip_permissions_and_stale_tmp_sweep(tmp_path):
    now = 1_750_000_000.0
    # Seed an old stale tmp file and a fresh tmp file.
    old_tmp = tmp_path / ".update_check.deadbeef.tmp"
    fresh_tmp = tmp_path / ".update_check.cafebabe.tmp"
    old_tmp.write_text("stale", encoding="utf-8")
    fresh_tmp.write_text("fresh", encoding="utf-8")
    os.utime(old_tmp, (time.time() - 600, time.time() - 600))

    rec = {
        "schema_version": upd.CACHE_SCHEMA_VERSION,
        "checked_at": now,
        "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
        "latest_version": "0.8.0",
        "source": "pypi",
        "release_url": "https://pypi.org/project/aniterm/0.8.0/",
        "last_error": None,
    }
    assert upd.write_update_cache(rec, cache_root=tmp_path) is True
    target = upd.update_cache_path(tmp_path)
    assert target.is_file()
    if os.name == "posix":
        mode = target.stat().st_mode & 0o777
        assert mode == 0o600
    assert not old_tmp.exists()
    assert fresh_tmp.exists()

    loaded = upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now + 60)
    assert loaded is not None
    assert loaded["stale"] is False
    assert loaded["latest_version"] == "0.8.0"
    assert loaded["update_available"] is True

    # Live version recomputation clears update_available immediately after external upgrade.
    upgraded = upd.read_update_cache(cache_root=tmp_path, current_version="0.8.0", now=now + 60)
    assert upgraded is not None
    assert upgraded["update_available"] is False
    assert (
        upd.get_update_notice(
            cache_root=tmp_path,
            current_version="0.8.0",
            start_refresh=False,
            env={},
            stdin_tty=True,
            stdout_tty=True,
            stderr_tty=True,
        )
        is None
    )


def test_cache_symlink_corrupt_oversized_and_clock_skew(tmp_path):
    now = 1_750_000_000.0
    target = upd.update_cache_path(tmp_path)

    # Symlink refusal (O_NOFOLLOW on POSIX).
    real_file = tmp_path / "real_cache.json"
    real_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "checked_at": now,
                "latest_version": "0.9.0",
            }
        ),
        encoding="utf-8",
    )
    os.symlink(real_file, target)
    assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now) is None
    target.unlink()

    # Corrupt JSON.
    target.write_text("{not valid json", encoding="utf-8")
    assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now) is None

    # Wrong schema version.
    target.write_text(json.dumps({"schema_version": 99, "checked_at": now, "latest_version": "0.9.0"}), encoding="utf-8")
    assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now) is None

    # Invalid latest_version in cache.
    target.write_text(
        json.dumps({"schema_version": 1, "checked_at": now, "latest_version": "\x1b[31m0.9.0"}),
        encoding="utf-8",
    )
    assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now) is None

    # Oversized cache file rejected on both write and read.
    assert upd.write_update_cache({"pad": "x" * (upd.CACHE_MAX_BYTES + 10)}, cache_root=tmp_path) is False
    target.write_bytes(b" " * (upd.CACHE_MAX_BYTES + 1))
    assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now) is None

    # Clock-skew future timestamp (> now + 300s) is marked stale.
    assert upd.write_update_cache(
        {
            "schema_version": 1,
            "checked_at": now + upd.CACHE_CLOCK_SKEW_SECONDS + 10,
            "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
            "latest_version": "0.9.0",
        },
        cache_root=tmp_path,
    )
    skewed = upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0", now=now)
    assert skewed is not None
    assert skewed["stale"] is True

    # Within clock-skew tolerance (<= 300s) is NOT stale.
    within = upd.read_update_cache(
        cache_root=tmp_path,
        current_version="0.6.0",
        now=now + 20,
    )
    assert within is not None
    assert within["stale"] is False


def test_cache_24h_ttl_hit_zero_http_and_1h_error_backoff_preserves_latest(tmp_path):
    hits = [0]

    class FailingHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits[0] += 1
            self.send_response(503)
            self.end_headers()

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(FailingHandler)
    try:
        env = {"ANITERM_UPDATE_URL": f"http://127.0.0.1:{port}/pypi"}
        # 1) Fresh 24h TTL cache -> 0 HTTP calls, immediate notice.
        assert upd.write_update_cache(
            {
                "schema_version": 1,
                "checked_at": time.time(),
                "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
                "latest_version": "0.9.0",
                "source": "pypi",
                "release_url": "https://pypi.org/project/aniterm/0.9.0/",
                "last_error": None,
            },
            cache_root=tmp_path,
        )
        notice = upd.get_update_notice(
            cache_root=tmp_path,
            current_version="0.6.0",
            start_refresh=True,
            env=env,
            cfg={},
            stdin_tty=True,
            stdout_tty=True,
            stderr_tty=True,
        )
        _wait_background_idle()
        assert notice is not None
        assert notice["latest_version"] == "0.9.0"
        assert hits[0] == 0

        # 2) Expired cache + failing server -> 1 HTTP call, 1h error backoff, prior latest_version preserved.
        assert upd.write_update_cache(
            {
                "schema_version": 1,
                "checked_at": time.time() - (upd.UPDATE_CHECK_TTL_SECONDS + 120),
                "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
                "latest_version": "0.8.5",
                "source": "pypi",
                "release_url": "https://pypi.org/project/aniterm/0.8.5/",
                "last_error": None,
            },
            cache_root=tmp_path,
        )
        notice2 = upd.get_update_notice(
            cache_root=tmp_path,
            current_version="0.6.0",
            start_refresh=True,
            env=env,
            cfg={},
            stdin_tty=True,
            stdout_tty=True,
            stderr_tty=True,
        )
        assert notice2 is not None and notice2["latest_version"] == "0.8.5"
        _wait_background_idle()
        assert hits[0] == 1

        after = upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0")
        assert after is not None
        assert after["ttl_seconds"] == float(upd.ERROR_BACKOFF_SECONDS)
        assert after["latest_version"] == "0.8.5"
        assert after["last_error"] is not None
        assert after["stale"] is False

        # Subsequent call within 1h backoff makes 0 additional HTTP calls.
        upd.get_update_notice(
            cache_root=tmp_path,
            current_version="0.6.0",
            start_refresh=True,
            env=env,
            cfg={},
            stdin_tty=True,
            stdout_tty=True,
            stderr_tty=True,
        )
        _wait_background_idle()
        assert hits[0] == 1
    finally:
        _stop_server(srv, th)


# ---------------------------------------------------------------------------
# 4. should_skip_passive_check full opt-out matrix
# ---------------------------------------------------------------------------


def test_should_skip_passive_check_full_matrix(tmp_path):
    base_tty = dict(stdin_tty=True, stdout_tty=True, stderr_tty=True)

    # Clean interactive environment does NOT skip.
    assert upd.should_skip_passive_check(env={}, cfg={}, **base_tty) == (False, "")

    # Explicit falsey env values do NOT skip.
    for falsey in ("", "0", "false", "FALSE", "no", "No"):
        assert upd.should_skip_passive_check(
            env={"ANITERM_OFFLINE": falsey, "CI": falsey, "NO_UPDATE_NOTIFIER": falsey},
            cfg={"check_updates": True},
            **base_tty,
        ) == (False, "")

    # Opt-out environment variables.
    for key in (
        "ANITERM_OFFLINE",
        "ANITERM_NO_UPDATE_CHECK",
        "NO_UPDATE_NOTIFIER",
        "CI",
        "GITHUB_ACTIONS",
        "GITLAB_CI",
        "BUILDKITE",
        "TF_BUILD",
    ):
        skip, reason = upd.should_skip_passive_check(env={key: "1"}, cfg={}, **base_tty)
        assert skip is True
        assert reason == key

    # Non-TTY skips whenever any stdio stream is not a TTY.
    assert upd.should_skip_passive_check(env={}, stdin_tty=False, stdout_tty=True, stderr_tty=True) == (True, "non-tty")
    assert upd.should_skip_passive_check(env={}, stdin_tty=True, stdout_tty=False, stderr_tty=True) == (True, "non-tty")
    assert upd.should_skip_passive_check(env={}, stdin_tty=True, stdout_tty=True, stderr_tty=False) == (True, "non-tty")

    # config.toml: check_updates = false disables passive check.
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("check_updates = false\n", encoding="utf-8")
    loaded_cfg = load_config(cfg_file)
    assert loaded_cfg["check_updates"] is False
    assert upd.should_skip_passive_check(env={}, cfg=loaded_cfg, **base_tty) == (
        True,
        "config:check_updates=false",
    )

    cfg_file.write_text("check_updates = true\n", encoding="utf-8")
    assert upd.should_skip_passive_check(env={}, cfg=load_config(cfg_file), **base_tty) == (False, "")


# ---------------------------------------------------------------------------
# 5. All 7 detect_install_method branches + Win32 locked-exe + perform_upgrade
# ---------------------------------------------------------------------------


def test_detect_install_method_all_7_branches_and_windows_safety(tmp_path):
    plain_pkg = tmp_path / "site" / "aniterm" / "update.py"
    plain_pkg.parent.mkdir(parents=True)
    plain_pkg.write_text("", encoding="utf-8")
    base_prefix = tmp_path / "sys_python"
    base_prefix.mkdir()
    exe = tmp_path / "bin" / "python"
    no_user_site = tmp_path / "unused_user_site"
    empty_dist = _FakeDist()

    # Branch 1a: Editable install via direct_url.json (and VCS install).
    ed_dist = _FakeDist(direct_url={"url": "file:///repo", "dir_info": {"editable": True}})
    info_ed = upd.detect_install_method(
        prefix=tmp_path / "venv1",
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=ed_dist,
        pkg_file=plain_pkg,
        user_site=no_user_site,
    )
    assert info_ed["method"] == "editable"
    assert info_ed["can_upgrade"] is False
    assert info_ed["command"] is None
    assert "git pull" in info_ed["display_command"]

    vcs_dist = _FakeDist(direct_url={"url": "https://github.com/x/y.git", "vcs_info": {"vcs": "git"}})
    info_vcs = upd.detect_install_method(
        prefix=tmp_path / "venv1",
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=vcs_dist,
        pkg_file=plain_pkg,
        user_site=no_user_site,
    )
    assert info_vcs["method"] == "editable" and info_vcs["can_upgrade"] is False

    # Branch 1b: Local .git checkout ancestor.
    repo_dir = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    (repo_dir / "pyproject.toml").write_text("[project]\nname='aniterm'\n", encoding="utf-8")
    repo_pkg = repo_dir / "aniterm" / "update.py"
    repo_pkg.parent.mkdir(parents=True)
    repo_pkg.write_text("", encoding="utf-8")
    info_git = upd.detect_install_method(
        prefix=tmp_path / "venv_git",
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=repo_pkg,
        user_site=no_user_site,
    )
    assert info_git["method"] == "editable" and info_git["can_upgrade"] is False

    # Branch 2: `uv tool` (uv-receipt.toml).
    uv_prefix = tmp_path / "uv_tools" / "aniterm"
    uv_prefix.mkdir(parents=True)
    (uv_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "aniterm" }]\n', encoding="utf-8"
    )
    info_uv_tool = upd.detect_install_method(
        prefix=uv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_uv_tool["method"] == "uv-tool"
    assert info_uv_tool["can_upgrade"] is True
    assert info_uv_tool["command"] == ["/usr/bin/uv", "tool", "upgrade", "aniterm"]

    info_uv_target = upd.detect_install_method(
        target="0.7.0rc1",
        include_prerelease=True,
        prefix=uv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_uv_target["command"] == [
        "/usr/bin/uv",
        "tool",
        "install",
        "--upgrade",
        "--prerelease=allow",
        "aniterm==0.7.0rc1",
    ]

    # Branch 3: `pipx` (pipx_metadata.json).
    pipx_prefix = tmp_path / "pipx_venvs" / "aniterm"
    pipx_prefix.mkdir(parents=True)
    (pipx_prefix / "pipx_metadata.json").write_text("{}", encoding="utf-8")
    info_pipx = upd.detect_install_method(
        prefix=pipx_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
        user_site=no_user_site,
    )
    assert info_pipx["method"] == "pipx"
    assert info_pipx["can_upgrade"] is True
    assert info_pipx["command"] == ["/usr/bin/pipx", "upgrade", "aniterm"]

    info_pipx_target = upd.detect_install_method(
        target="0.7.2",
        prefix=pipx_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
        user_site=no_user_site,
    )
    assert info_pipx_target["command"] == ["/usr/bin/pipx", "install", "--force", "aniterm==0.7.2"]

    # Branch 4: `uvx` ephemeral cache.
    uvx_prefix = tmp_path / "cache" / "uv" / "archive-v0" / "abc123"
    uvx_prefix.mkdir(parents=True)
    info_uvx = upd.detect_install_method(
        prefix=uvx_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        user_site=no_user_site,
    )
    assert info_uvx["method"] == "ephemeral"
    assert info_uvx["can_upgrade"] is False
    assert "uvx --refresh" in info_uvx["display_command"]

    # Branch 5: Virtualenv (`uv pip` vs `pip`).
    pkg = upd.PACKAGE_NAME
    venv_prefix = tmp_path / "myvenv"
    venv_prefix.mkdir()
    info_uv_pip = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=_FakeDist(installer="uv"),
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        has_pip=True,
        user_site=no_user_site,
    )
    assert info_uv_pip["method"] == "uv-pip"
    assert info_uv_pip["can_upgrade"] is True
    assert info_uv_pip["command"] == ["/usr/bin/uv", "pip", "install", "--python", str(exe), "--upgrade", pkg]

    info_pip_venv = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=_FakeDist(installer="pip"),
        pkg_file=plain_pkg,
        which=lambda _name: None,
        has_pip=True,
        user_site=no_user_site,
    )
    assert info_pip_venv["method"] == "pip-venv"
    assert info_pip_venv["can_upgrade"] is True
    assert info_pip_venv["command"] == [str(exe), "-m", "pip", "install", "--upgrade", pkg]

    # Branch 6: `--user` + PEP 668 EXTERNALLY-MANAGED.
    user_site = tmp_path / "user_site"
    user_pkg = user_site / "aniterm" / "update.py"
    user_pkg.parent.mkdir(parents=True)
    user_pkg.write_text("", encoding="utf-8")

    sys_unmanaged = tmp_path / "sys_unmanaged"
    sys_unmanaged.mkdir()
    info_user_ok = upd.detect_install_method(
        prefix=sys_unmanaged,
        base_prefix=sys_unmanaged,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=user_pkg,
        has_pip=True,
        user_site=user_site,
    )
    assert info_user_ok["method"] == "pip-user"
    assert info_user_ok["can_upgrade"] is True
    assert "--user" in info_user_ok["command"]

    sys_pep668 = tmp_path / "sys_pep668"
    sys_pep668.mkdir()
    (sys_pep668 / "EXTERNALLY-MANAGED").write_text("[externally-managed]\n", encoding="utf-8")
    info_user_pep668 = upd.detect_install_method(
        prefix=sys_pep668,
        base_prefix=sys_pep668,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=user_pkg,
        has_pip=True,
        user_site=user_site,
    )
    assert info_user_pep668["method"] == "pip-user"
    assert info_user_pep668["can_upgrade"] is False
    assert info_user_pep668["externally_managed"] is True

    # Branch 7: System / PEP 668 / Homebrew.
    info_sys_pep668 = upd.detect_install_method(
        prefix=sys_pep668,
        base_prefix=sys_pep668,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        has_pip=True,
        user_site=no_user_site,
    )
    assert info_sys_pep668["method"] == "system"
    assert info_sys_pep668["can_upgrade"] is False
    assert info_sys_pep668["externally_managed"] is True

    brew_prefix = tmp_path / "opt" / "homebrew" / "Cellar" / "python"
    brew_prefix.mkdir(parents=True)
    info_brew = upd.detect_install_method(
        prefix=brew_prefix,
        base_prefix=brew_prefix,
        executable=exe,
        platform="darwin",
        dist=empty_dist,
        pkg_file=plain_pkg,
        has_pip=True,
        user_site=no_user_site,
    )
    assert info_brew["method"] == "system" and info_brew["can_upgrade"] is False

    # Win32 locked-.exe safe guidance (uv-tool, pipx, and aniterm.exe in venv).
    info_win_uv = upd.detect_install_method(
        prefix=uv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        argv0=r"C:\Users\u\.local\bin\aniterm.exe",
        platform="win32",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: r"C:\Users\u\.local\bin\uv.exe" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_win_uv["method"] == "uv-tool"
    assert info_win_uv["windows_locked"] is True
    assert info_win_uv["can_upgrade"] is False
    assert info_win_uv["command"] is None
    assert "uv tool upgrade aniterm" in info_win_uv["display_command"]

    info_win_venv_exe = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        argv0=r"C:\venv\Scripts\aniterm.exe",
        platform="win32",
        dist=empty_dist,
        pkg_file=plain_pkg,
        has_pip=True,
        user_site=no_user_site,
    )
    assert info_win_venv_exe["method"] == "pip-venv"
    assert info_win_venv_exe["windows_locked"] is True
    assert info_win_venv_exe["can_upgrade"] is False
    assert info_win_venv_exe["command"] is None

    win_res = upd.perform_upgrade(info_win_uv, current_version="0.6.0", cache_root=tmp_path)
    assert win_res["ok"] is True
    assert win_res["status"] == "manual_required"
    assert win_res["windows_locked"] is True


def test_perform_upgrade_verification_and_failure_modes(tmp_path):
    install_info = {
        "method": "pip-venv",
        "can_upgrade": True,
        "command": [sys.executable, "-m", "pip", "install", "--upgrade", "aniterm"],
        "display_command": "python -m pip install --upgrade aniterm",
        "package_name": "aniterm",
        "executable": sys.executable,
        "windows_locked": False,
    }
    ran: list[list[str]] = []

    def ok_runner(cmd, check=False):
        ran.append(list(cmd))
        return SimpleNamespace(returncode=0)

    # Dry run does not execute command.
    dry = upd.perform_upgrade(install_info, current_version="0.6.0", expected_version="0.7.0", dry_run=True)
    assert dry["ok"] is True and dry["status"] == "dry_run" and ran == []

    # Verified upgrade succeeds and updates cache.
    res = upd.perform_upgrade(
        install_info,
        current_version="0.6.0",
        expected_version="0.7.0",
        cache_root=tmp_path,
        runner=ok_runner,
        verify_fn=lambda: "0.7.0",
    )
    assert res["ok"] is True and res["status"] == "updated" and res["new_version"] == "0.7.0"
    assert len(ran) == 1
    cached = upd.read_update_cache(cache_root=tmp_path, current_version="0.7.0")
    assert cached is not None and cached["latest_version"] == "0.7.0" and cached["update_available"] is False

    # Stale no-op (version unchanged without --force) reports failure rather than fake "Updated!".
    unchanged = upd.perform_upgrade(
        install_info,
        current_version="0.6.0",
        expected_version="0.7.0",
        cache_root=tmp_path,
        runner=ok_runner,
        verify_fn=lambda: "0.6.0",
    )
    assert unchanged["ok"] is False and unchanged["status"] == "unchanged"

    # Non-zero subprocess exit code reports failed.
    failed = upd.perform_upgrade(
        install_info,
        current_version="0.6.0",
        cache_root=tmp_path,
        runner=lambda cmd, check=False: SimpleNamespace(returncode=2),
        verify_fn=lambda: "0.7.0",
    )
    assert failed["ok"] is False and failed["status"] == "failed" and failed["returncode"] == 2


# ---------------------------------------------------------------------------
# 6. CLI `aniterm.update.main` (--check, --dry-run, --json, invalid target, --offline, LC_ALL=C)
# ---------------------------------------------------------------------------


def test_cli_main_check_dry_run_json_invalid_target_and_offline(monkeypatch, tmp_path, capsys):
    hits = [0]
    pypi_body = json.dumps(
        {
            "info": {"version": "9.9.9"},
            "releases": {"9.9.9": [{"filename": "aniterm-9.9.9.whl", "yanked": False}]},
        }
    ).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits[0] += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(pypi_body)))
            self.end_headers()
            self.wfile.write(pypi_body)

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        monkeypatch.setenv("ANITERM_UPDATE_URL", f"http://127.0.0.1:{port}/pypi")
        monkeypatch.delenv("ANITERM_OFFLINE", raising=False)
        cdir = str(tmp_path / "cache")

        # 1) --check --json
        rc = upd.main(["--check", "--json", "--cache-dir", cdir])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True
        assert out["status"] == "update_available"
        assert out["latest_version"] == "9.9.9"
        assert out["update_available"] is True
        assert hits[0] == 1

        # 2) --check text output
        rc = upd.main(["--check", "--color=never", "--cache-dir", cdir])
        assert rc == 0
        txt = capsys.readouterr().out
        assert "9.9.9" in txt and "aniterm update" in txt

        # 3) --dry-run --json (never runs subprocess)
        rc = upd.main(["--dry-run", "--json", "--cache-dir", cdir])
        assert rc == 0
        dry_out = json.loads(capsys.readouterr().out)
        assert dry_out["ok"] is True and dry_out["status"] == "dry_run"

        # 4) Invalid targets rejected with rc != 0 (no extra HTTP requests)
        hits_before_invalid = hits[0]
        for bad in ("--index-url=https://evil.example/simple", "foo@https://evil.example/a.whl", "\x1b[31m0.9.0\x1b[0m"):
            # Note: use `--` before leading-dash target to pass it as positional arg to argparse
            argv = ["--json", "--", bad] if bad.startswith("-") else [bad, "--json"]
            rc_bad = upd.main(argv)
            assert rc_bad == 2
            bad_out = json.loads(capsys.readouterr().out)
            assert bad_out["ok"] is False and bad_out["status"] == "invalid_target"
        assert hits[0] == hits_before_invalid

        # 5) --offline fails fast for upgrade and makes 0 HTTP requests
        hits_before_offline = hits[0]
        rc_off = upd.main(["--offline", "--json", "--cache-dir", str(tmp_path / "empty_cache")])
        assert rc_off == 1
        off_out = json.loads(capsys.readouterr().out)
        assert off_out["ok"] is False and off_out["status"] == "offline"
        assert hits[0] == hits_before_offline

        # --offline --check with empty cache returns rc 0 and 0 HTTP requests
        rc_off_chk = upd.main(["--offline", "--check", "--color=never", "--cache-dir", str(tmp_path / "empty_cache")])
        assert rc_off_chk == 0
        assert "Offline mode" in capsys.readouterr().out
        assert hits[0] == hits_before_offline
    finally:
        _stop_server(srv, th)


def test_cli_main_lc_all_c_ascii_safety(tmp_path):
    """Verify `aniterm update` never crashes with UnicodeEncodeError under `LC_ALL=C` / ASCII stdout."""
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["LANG"] = "C"
    env["PYTHONIOENCODING"] = "ascii"
    env["ANITERM_OFFLINE"] = "1"
    env.pop("ANITERM_UPDATE_URL", None)

    cdir = tmp_path / "cache"
    upd.write_update_cache(
        {
            "schema_version": 1,
            "checked_at": time.time(),
            "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
            "latest_version": "9.9.9",
            "source": "pypi",
        },
        cache_root=cdir,
    )

    for args in (
        ["--check", "--offline", "--color=always", "--cache-dir", str(cdir)],
        ["--dry-run", "--offline", "--color=always", "--cache-dir", str(cdir)],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "aniterm.update", *args],
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="strict",
            env=env,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr!r}"
        assert "UnicodeEncodeError" not in proc.stderr


# ---------------------------------------------------------------------------
# 7. Wave 3 security & reliability regression tests (V3/V4/V5/V9/V10)
# ---------------------------------------------------------------------------


def test_v4_1_redirect_zero_body_drain_status_codes_and_shared_deadline():
    import urllib.error
    import urllib.request

    ok_body = json.dumps(
        {
            "info": {"version": "0.9.1"},
            "releases": {"0.9.1": [{"filename": "aniterm-0.9.1.whl", "yanked": False}]},
        }
    ).encode("utf-8")

    # 1) Direct unit check: http_error_302 closes fp without ever calling fp.read().
    opener = upd._build_safe_opener(allow_local_http=True, deadline=time.monotonic() + 5.0)
    redir_handler = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))

    class _TrapFP:
        def __init__(self):
            self.closed = False

        def read(self, *_args, **_kwargs):
            raise AssertionError("redirect handler must NEVER call fp.read()")

        def close(self):
            self.closed = True

    called_open: list[tuple[str, str, float]] = []

    class _FakeParent:
        def open(self, req, timeout=None):
            called_open.append((req.full_url, req.get_method(), float(timeout)))
            return "OPENED"

    redir_handler.parent = _FakeParent()
    trap_fp = _TrapFP()
    req0 = urllib.request.Request("http://127.0.0.1:9999/start", method="GET")
    req0._aniterm_redirects = 0
    out = redir_handler.http_error_302(req0, trap_fp, 302, "Found", {"Location": "/next"})
    assert out == "OPENED"
    assert trap_fp.closed is True
    assert len(called_open) == 1
    assert called_open[0][0] == "http://127.0.0.1:9999/next"
    assert called_open[0][1] == "GET"
    assert 0.05 <= called_open[0][2] <= 5.0

    # Expired deadline raises TimeoutError before following redirect.
    expired_opener = upd._build_safe_opener(allow_local_http=True, deadline=time.monotonic() - 0.1)
    expired_handler = next(h for h in expired_opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    expired_handler.parent = _FakeParent()
    trap_fp2 = _TrapFP()
    with pytest.raises(TimeoutError):
        expired_handler.http_error_302(req0, trap_fp2, 302, "Found", {"Location": "/next"})
    assert trap_fp2.closed is True

    # Missing Location raises HTTPError and still closes fp without reading.
    trap_fp3 = _TrapFP()
    with pytest.raises(urllib.error.HTTPError):
        redir_handler.http_error_302(req0, trap_fp3, 302, "Found", {})
    assert trap_fp3.closed is True

    # 2) Live loopback server: huge 302 body (not drained), 301/303/307/308, and shared deadline.
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self):
            if self.path == "/huge-302":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.send_header("Content-Length", str(500 * 1024 * 1024))
                self.end_headers()
                # Do NOT write 500 MiB — if client tried to drain fp.read(), it would hang/fail.
                return
            if self.path in ("/r301", "/r303", "/r307", "/r308"):
                code = int(self.path[2:])
                self.send_response(code)
                self.send_header("Location", "/ok")
                self.end_headers()
                return
            if self.path.startswith("/slow/"):
                rem = int(self.path.rsplit("/", 1)[1])
                time.sleep(0.22)
                if rem > 0:
                    self.send_response(302)
                    self.send_header("Location", f"/slow/{rem - 1}")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ok_body)))
                self.end_headers()
                self.wfile.write(ok_body)
                return
            if self.path == "/ok":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ok_body)))
                self.end_headers()
                self.wfile.write(ok_body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(Handler)
    try:
        base = f"http://127.0.0.1:{port}"
        t0 = time.monotonic()
        res_huge = upd.fetch_latest_version(url=f"{base}/huge-302", timeout=2.0)
        assert res_huge["ok"] is True and res_huge["latest_version"] == "0.9.1"
        assert (time.monotonic() - t0) < 1.5

        for path in ("/r301", "/r303", "/r307", "/r308"):
            r = upd.fetch_latest_version(url=f"{base}{path}", timeout=2.0)
            assert r["ok"] is True and r["latest_version"] == "0.9.1", (path, r)

        # 3 hops * 0.22s = 0.66s > 0.35s shared deadline -> must time out rather than reset timeout per hop.
        t1 = time.monotonic()
        res_slow = upd.fetch_latest_version(url=f"{base}/slow/3", timeout=0.35)
        elapsed = time.monotonic() - t1
        assert res_slow["ok"] is False
        assert elapsed < 0.85
    finally:
        _stop_server(srv, th)


def test_v4_2_slow_trickle_obeys_wall_clock_deadline_via_read1(monkeypatch):
    class TrickleHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "100")
            self.end_headers()
            for _ in range(100):
                try:
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.06)
                except OSError:
                    break

        def log_message(self, *_):
            pass

    srv, port, th = _start_server(TrickleHandler)
    try:
        t0 = time.monotonic()
        res = upd.fetch_latest_version(url=f"http://127.0.0.1:{port}/trickle", timeout=0.3)
        elapsed = time.monotonic() - t0
        assert res["ok"] is False
        assert "timed out" in (res["error"] or "").lower()
        assert elapsed < 1.2
    finally:
        _stop_server(srv, th)

    # Mock response without read1 falls back to read().
    class _MockResp:
        def __init__(self):
            self.url = "https://example.com/pypi.json"
            self.headers = {}
            self._chunks = [b'{"info":{"version":"1.2.3"}}', b""]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self, _n):
            return self._chunks.pop(0)

    class _MockOpener:
        def open(self, _req, timeout=None):
            return _MockResp()

    monkeypatch.setattr(upd, "_build_safe_opener", lambda **kw: _MockOpener())
    data = upd._fetch_json("https://example.com/pypi.json", timeout=2.0)
    assert data == {"info": {"version": "1.2.3"}}


def test_v4_3_https_override_never_allows_loopback_http_downgrade(monkeypatch):
    import urllib.error
    import urllib.request

    # 1) fetch_latest_version only sets allow_local_http=True for explicit http:// loopback overrides.
    seen_flags: list[tuple[str, bool]] = []

    def fake_fetch(url, *, timeout, allow_local_http=False, **kwargs):
        seen_flags.append((url, allow_local_http))
        return {"info": {"version": "1.0.0"}, "releases": {"1.0.0": [{"yanked": False}]}}

    monkeypatch.setattr(upd, "_fetch_json", fake_fetch)
    upd.fetch_latest_version(url="https://127.0.0.1:8443/pypi")
    upd.fetch_latest_version(url="https://example.com/pypi")
    upd.fetch_latest_version(url="http://127.0.0.1:8080/pypi")
    upd.fetch_latest_version(url="http://localhost:8080/pypi")
    assert seen_flags == [
        ("https://127.0.0.1:8443/pypi", False),
        ("https://example.com/pypi", False),
        ("http://127.0.0.1:8080/pypi", True),
        ("http://localhost:8080/pypi", True),
    ]

    # 2) _SafeRedirectHandler unconditionally rejects https -> http even when allow_local_http=True.
    opener = upd._build_safe_opener(allow_local_http=True, deadline=time.monotonic() + 5.0)
    redir_handler = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    for orig_url in ("https://example.com/api", "https://127.0.0.1:8443/api"):
        req = urllib.request.Request(orig_url, method="GET")
        req._aniterm_redirects = 0
        with pytest.raises(urllib.error.URLError, match="downgrade"):
            redir_handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8080/pwn")
        with pytest.raises(urllib.error.URLError, match="downgrade"):
            redir_handler.http_error_302(req, None, 302, "Found", {"Location": "http://localhost:8080/pwn"})


def test_v4_5_posix_fifo_nonblocking_and_write_no_double_close(tmp_path, monkeypatch):
    # 1) POSIX FIFO at cache path must return None immediately (O_NONBLOCK), never deadlock.
    if os.name == "posix" and hasattr(os, "mkfifo"):
        fifo_path = upd.update_cache_path(tmp_path)
        os.mkfifo(fifo_path)
        t0 = time.monotonic()
        assert upd.read_update_cache(cache_root=tmp_path, current_version="0.6.0") is None
        assert (time.monotonic() - t0) < 0.5
        fifo_path.unlink()

    # 2) write_update_cache must NOT double-close fd if write/flush raises after os.fdopen owns it.
    real_fdopen = os.fdopen
    real_close = os.close
    closed_fds: list[int] = []
    owned_fd: list[int] = []

    class _FailingFile:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._inner.close()
            return False

        def write(self, _data):
            raise OSError("simulated disk full")

        def flush(self):
            pass

    def fake_fdopen(fd, *args, **kwargs):
        owned_fd.append(fd)
        return _FailingFile(real_fdopen(fd, *args, **kwargs))

    def spy_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(os, "fdopen", fake_fdopen)
    monkeypatch.setattr(os, "close", spy_close)

    ok = upd.write_update_cache({"checked_at": time.time(), "latest_version": "0.9.0"}, cache_root=tmp_path)
    assert ok is False
    assert len(owned_fd) == 1
    assert owned_fd[0] not in closed_fds
    # Temp file cleaned up as well.
    assert not list(tmp_path.glob(".update_check.*.tmp"))


def test_v4_8_sanitize_error_text_and_remote_ansi_reason_phrase(monkeypatch, tmp_path, capsys):
    import socket

    # 1) Direct unit tests on _sanitize_error_text.
    dirty = "\x1b]0;PWNED\x07\x1b[31mRed\x1b[0m\x1b]52;c;YWJj\x1b\\ \x9b32mC1\x9d0;bad\x9c\r\n\t\x00\x7fok"
    clean = upd._sanitize_error_text(dirty)
    assert "PWNED" not in clean
    assert "YWJj" not in clean
    assert "bad" not in clean
    assert "\x1b" not in clean
    assert "\x07" not in clean
    assert "\x9b" not in clean
    assert "\x9d" not in clean
    assert "\x7f" not in clean
    assert "\r" not in clean and "\n" not in clean
    assert "Red" in clean and "C1" in clean and "ok" in clean
    assert len(upd._sanitize_error_text("a" * 500, max_len=240)) == 240

    # 2) Raw loopback server sending ANSI/OSC escape payload in HTTP status reason phrase.
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    port = srv_sock.getsockname()[1]
    srv_sock.listen(4)

    def _serve_once():
        for _ in range(2):
            try:
                srv_sock.settimeout(3.0)
                conn, _ = srv_sock.accept()
            except OSError:
                break
            with conn:
                conn.recv(4096)
                raw_resp = (
                    b"HTTP/1.1 503 \x1b]0;TITLE_INJECT\x07\x1b[31mOverloaded\x1b[0m\r\n"
                    b"Content-Length: 0\r\n"
                    b"Connection: close\r\n\r\n"
                )
                conn.sendall(raw_resp)

    th = threading.Thread(target=_serve_once, daemon=True)
    th.start()
    try:
        res = upd.fetch_latest_version(url=f"http://127.0.0.1:{port}/evil", timeout=2.0)
        assert res["ok"] is False
        err = res["error"] or ""
        assert "\x1b" not in err and "\x07" not in err and "TITLE_INJECT" not in err
        assert "503" in err and "Overloaded" in err
    finally:
        srv_sock.close()
        th.join(timeout=2.0)

    # 3) main() also sanitizes fetch_err even if fetch_latest_version returns raw escape codes.
    monkeypatch.delenv("ANITERM_OFFLINE", raising=False)
    monkeypatch.setattr(
        upd,
        "fetch_latest_version",
        lambda **_kw: {"ok": False, "error": "\x1b]0;HIJACK\x07\x1b[31mServer down\x1b[0m"},
    )
    rc = upd.main(["--check", "--color=never", "--cache-dir", str(tmp_path)])
    assert rc == 1
    captured = capsys.readouterr().err
    assert "\x1b" not in captured and "\x07" not in captured and "HIJACK" not in captured
    assert "Server down" in captured


def test_v5_2_5_pipx_prerelease_flag_and_post_pin_wedge_uv_and_pipx(tmp_path):
    plain_pkg = tmp_path / "site" / "aniterm" / "update.py"
    plain_pkg.parent.mkdir(parents=True)
    plain_pkg.write_text("", encoding="utf-8")
    base_prefix = tmp_path / "sys_python"
    base_prefix.mkdir()
    exe = tmp_path / "bin" / "python"
    no_user_site = tmp_path / "no_user_site"
    empty_dist = _FakeDist()

    # 1) pipx --pip-args=--pre syntax in both upgrade and install --force paths.
    pipx_unpinned = tmp_path / "pipx_unpinned" / "aniterm-cli"
    pipx_unpinned.mkdir(parents=True)
    (pipx_unpinned / "pipx_metadata.json").write_text(
        json.dumps({"main_package": {"package": "aniterm-cli", "package_or_url": "aniterm-cli"}}),
        encoding="utf-8",
    )
    info_pipx_pre = upd.detect_install_method(
        include_prerelease=True,
        prefix=pipx_unpinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
        user_site=no_user_site,
    )
    assert info_pipx_pre["command"] == ["/usr/bin/pipx", "upgrade", "--pip-args=--pre", "aniterm-cli"]

    info_pipx_target_pre = upd.detect_install_method(
        target="0.7.0rc1",
        include_prerelease=True,
        prefix=pipx_unpinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
        user_site=no_user_site,
    )
    assert info_pipx_target_pre["command"] == [
        "/usr/bin/pipx",
        "install",
        "--force",
        "--pip-args=--pre",
        "aniterm-cli==0.7.0rc1",
    ]

    # 2) Post-pin wedge on pipx: package_or_url has version constraint -> install --force unpinned.
    for pinned_spec in ("aniterm-cli==0.6.1", "aniterm-cli<=0.6.1", "aniterm-cli<0.7", "aniterm-cli!=0.6.2", "aniterm-cli~=0.6.0", "aniterm-cli>=0.6.0"):
        (pipx_unpinned / "pipx_metadata.json").write_text(
            json.dumps({"main_package": {"package": "aniterm-cli", "package_or_url": pinned_spec}}),
            encoding="utf-8",
        )
        info_pipx_pinned = upd.detect_install_method(
            target=None,
            include_prerelease=False,
            prefix=pipx_unpinned,
            base_prefix=base_prefix,
            executable=exe,
            platform="linux",
            dist=empty_dist,
            pkg_file=plain_pkg,
            which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
            user_site=no_user_site,
        )
        assert info_pipx_pinned["command"] == ["/usr/bin/pipx", "install", "--force", "aniterm-cli"], pinned_spec

    info_pipx_pinned_pre = upd.detect_install_method(
        target=None,
        include_prerelease=True,
        prefix=pipx_unpinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/pipx" if name == "pipx" else None,
        user_site=no_user_site,
    )
    assert info_pipx_pinned_pre["command"] == [
        "/usr/bin/pipx",
        "install",
        "--force",
        "--pip-args=--pre",
        "aniterm-cli",
    ]

    # 3) Post-pin wedge on uv-tool: receipt has specifier -> uv tool install --upgrade <tool>.
    uv_pinned = tmp_path / "uv_pinned" / "aniterm-cli"
    uv_pinned.mkdir(parents=True)
    (uv_pinned / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "aniterm-cli", specifier = "==0.6.1" }]\n',
        encoding="utf-8",
    )
    info_uv_pinned = upd.detect_install_method(
        target=None,
        include_prerelease=False,
        prefix=uv_pinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_uv_pinned["command"] == ["/usr/bin/uv", "tool", "install", "--upgrade", "aniterm-cli"]

    info_uv_pinned_pre = upd.detect_install_method(
        target=None,
        include_prerelease=True,
        prefix=uv_pinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_uv_pinned_pre["command"] == [
        "/usr/bin/uv",
        "tool",
        "install",
        "--upgrade",
        "--prerelease=allow",
        "aniterm-cli",
    ]

    # String-style requirement with specifier in uv-receipt.toml also clears pin.
    (uv_pinned / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = ["aniterm-cli==0.6.1"]\n',
        encoding="utf-8",
    )
    info_uv_str_pinned = upd.detect_install_method(
        target=None,
        prefix=uv_pinned,
        base_prefix=base_prefix,
        executable=exe,
        platform="linux",
        dist=empty_dist,
        pkg_file=plain_pkg,
        which=lambda name: "/usr/bin/uv" if name == "uv" else None,
        user_site=no_user_site,
    )
    assert info_uv_str_pinned["command"] == ["/usr/bin/uv", "tool", "install", "--upgrade", "aniterm-cli"]


def test_v5_3_windows_stripped_exe_detection_and_python_m_allowed(tmp_path, monkeypatch):
    # Stripped console script wrapper names must be recognized as locked on win32.
    for argv0 in (
        r"C:\venv\Scripts\aniterm.exe",
        r"C:\venv\Scripts\aniterm",
        r"C:\venv\Scripts\aniterm-cli",
        r"C:\venv\Scripts\aniterm-mpv",
        r"C:\venv\Scripts\aniterm-weights",
        r"C:\venv\Scripts\aniterm-script.py",
        r"C:\venv\Scripts\aniterm-script.pyw",
    ):
        assert upd._is_windows_exe_invocation(argv0) is True, argv0

    # Sibling `.exe` probe when argv0 is a stripped custom wrapper.
    custom_shim = tmp_path / "my-wrapper"
    (tmp_path / "my-wrapper.exe").write_bytes(b"MZ")
    assert upd._is_windows_exe_invocation(str(custom_shim)) is True

    # `python -m aniterm update` (__main__.py or -m in orig_argv) MUST remain allowed!
    assert upd._is_windows_exe_invocation(r"C:\venv\Lib\site-packages\aniterm\__main__.py") is False
    monkeypatch.setattr(sys, "argv", [r"C:\venv\Lib\site-packages\aniterm\__main__.py", "update"])
    monkeypatch.setattr(sys, "orig_argv", [r"C:\venv\Scripts\python.exe", "-m", "aniterm", "update"])
    assert upd._is_windows_exe_invocation(None) is False

    # orig_argv carrying aniterm.exe when argv0 is None -> locked.
    monkeypatch.setattr(sys, "argv", ["wrapper.py"])
    monkeypatch.setattr(sys, "orig_argv", [r"C:\Users\u\.local\bin\aniterm.exe", "update"])
    assert upd._is_windows_exe_invocation(None) is True

    # End-to-end detect_install_method on win32: stripped `aniterm` locks, `__main__.py` allows.
    plain_pkg = tmp_path / "site" / "aniterm" / "update.py"
    plain_pkg.parent.mkdir(parents=True)
    plain_pkg.write_text("", encoding="utf-8")
    base_prefix = tmp_path / "sys_python"
    base_prefix.mkdir()
    venv_prefix = tmp_path / "myvenv"
    venv_prefix.mkdir()
    exe = tmp_path / "myvenv" / "Scripts" / "python.exe"
    no_user_site = tmp_path / "no_user_site"

    locked = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        argv0=r"C:\venv\Scripts\aniterm",
        platform="win32",
        dist=_FakeDist(installer="pip"),
        pkg_file=plain_pkg,
        has_pip=True,
        user_site=no_user_site,
    )
    assert locked["windows_locked"] is True and locked["can_upgrade"] is False

    allowed = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=exe,
        argv0=r"C:\venv\Lib\site-packages\aniterm\__main__.py",
        platform="win32",
        dist=_FakeDist(installer="pip"),
        pkg_file=plain_pkg,
        has_pip=True,
        user_site=no_user_site,
    )
    assert allowed["windows_locked"] is False and allowed["can_upgrade"] is True


def test_v5_4_git_checkout_ancestor_ignores_site_packages_depth_and_other_repos(tmp_path):
    # 1) Windows-style `<repo>/.venv/Lib/site-packages/aniterm/update.py` must NOT be detected as editable.
    repo = tmp_path / "aniterm_repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "aniterm-cli"\n', encoding="utf-8")

    venv_prefix = repo / ".venv"
    venv_pkg = venv_prefix / "Lib" / "site-packages" / "aniterm" / "update.py"
    venv_pkg.parent.mkdir(parents=True)
    venv_pkg.write_text("", encoding="utf-8")
    assert upd._has_git_checkout_ancestor(venv_pkg) is False

    dist_pkg = repo / "env" / "lib" / "python3.12" / "dist-packages" / "aniterm" / "update.py"
    dist_pkg.parent.mkdir(parents=True)
    dist_pkg.write_text("", encoding="utf-8")
    assert upd._has_git_checkout_ancestor(dist_pkg) is False

    base_prefix = tmp_path / "sys_py"
    base_prefix.mkdir()
    info_venv = upd.detect_install_method(
        prefix=venv_prefix,
        base_prefix=base_prefix,
        executable=venv_prefix / "Scripts" / "python.exe",
        platform="linux",
        dist=_FakeDist(installer="pip"),
        pkg_file=venv_pkg,
        has_pip=True,
        user_site=tmp_path / "no_user_site",
    )
    assert info_venv["method"] == "pip-venv" and info_venv["can_upgrade"] is True

    # 2) Nested >2 levels deep inside repo is not editable.
    deep_pkg = repo / "a" / "b" / "aniterm" / "update.py"
    deep_pkg.parent.mkdir(parents=True)
    deep_pkg.write_text("", encoding="utf-8")
    assert upd._has_git_checkout_ancestor(deep_pkg) is False

    # 3) Unrelated git repo whose pyproject.toml does not name aniterm is not editable.
    other = tmp_path / "other_repo"
    (other / ".git").mkdir(parents=True)
    (other / "pyproject.toml").write_text('[project]\nname = "unrelated-pkg"\n', encoding="utf-8")
    other_pkg = other / "aniterm" / "update.py"
    other_pkg.parent.mkdir(parents=True)
    other_pkg.write_text("", encoding="utf-8")
    assert upd._has_git_checkout_ancestor(other_pkg) is False

    # 4) Actual aniterm checkout (`repo/aniterm/update.py`) IS editable.
    real_pkg = repo / "aniterm" / "update.py"
    real_pkg.parent.mkdir(parents=True)
    real_pkg.write_text("", encoding="utf-8")
    assert upd._has_git_checkout_ancestor(real_pkg) is True


def test_v5_p2_macos_pipx_caches_ephemeral(tmp_path):
    mac_pipx = tmp_path / "Users" / "alice" / "Library" / "Caches" / "pipx" / "deadbeef"
    mac_pipx.mkdir(parents=True)
    assert upd._is_ephemeral_cache_prefix(mac_pipx) is True

    plain_pkg = tmp_path / "site" / "aniterm" / "update.py"
    plain_pkg.parent.mkdir(parents=True)
    plain_pkg.write_text("", encoding="utf-8")
    base_prefix = tmp_path / "sys_py"
    base_prefix.mkdir()
    info = upd.detect_install_method(
        prefix=mac_pipx,
        base_prefix=base_prefix,
        executable=mac_pipx / "bin" / "python",
        platform="darwin",
        dist=_FakeDist(),
        pkg_file=plain_pkg,
        user_site=tmp_path / "no_user_site",
    )
    assert info["method"] == "ephemeral" and info["can_upgrade"] is False


def test_v3_3_cache_dir_override_normalizes_windows_and_stays_lazy(tmp_path, monkeypatch):
    # 1) Plain POSIX cache override must NOT eagerly import `aniterm.sources`.
    code = (
        "import sys; import aniterm.update as u; "
        "p = u._resolve_cache_dir('/tmp/plain_cache'); "
        "assert str(p) == '/tmp/plain_cache'; "
        "assert 'aniterm.sources' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # 2) Quoted / file:// / backslash / drive-letter overrides invoke normalize_local_path lazily.
    target_dir = tmp_path / "norm_cache"
    assert upd._resolve_cache_dir(f"'{target_dir}'") == target_dir
    assert upd._resolve_cache_dir(f'"{target_dir}"') == target_dir
    assert upd._resolve_cache_dir(f"file://{target_dir}") == target_dir
    assert upd._resolve_cache_dir(None, env={"ANITERM_CACHE_DIR": f'"{target_dir}"'}) == target_dir

    # Windows drive path normalization via normalize_local_path (mocked to be OS-independent).
    import aniterm.sources as sources

    called_with: list[str] = []

    def fake_norm(raw):
        called_with.append(str(raw))
        return str(target_dir)

    monkeypatch.setattr(sources, "normalize_local_path", fake_norm)
    assert upd._resolve_cache_dir(r"C:\Users\lenovo\aniterm_cache") == target_dir
    assert upd._resolve_cache_dir(None, env={"ANITERM_CACHE_DIR": r"C:\Users\lenovo\env_cache"}) == target_dir
    assert called_with == [r"C:\Users\lenovo\aniterm_cache", r"C:\Users\lenovo\env_cache"]


def test_v5_1_get_update_notice_lazily_loads_config_when_cfg_none(tmp_path, monkeypatch):
    # Populate fresh update cache claiming a newer version is available.
    assert upd.write_update_cache(
        {
            "schema_version": 1,
            "checked_at": time.time(),
            "ttl_seconds": upd.UPDATE_CHECK_TTL_SECONDS,
            "latest_version": "9.9.9",
            "source": "pypi",
            "release_url": "https://pypi.org/project/aniterm/9.9.9/",
            "last_error": None,
        },
        cache_root=tmp_path,
    )
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("check_updates = false\n", encoding="utf-8")
    monkeypatch.setenv("ANITERM_CONFIG", str(cfg_file))

    # cfg=None lazily loads config.toml and honors check_updates = false!
    assert (
        upd.get_update_notice(
            cache_root=tmp_path,
            current_version="0.6.0",
            start_refresh=False,
            env={},
            cfg=None,
            stdin_tty=True,
            stdout_tty=True,
            stderr_tty=True,
        )
        is None
    )

    # Explicit cfg={} does NOT load disk config.toml (preserves test/caller isolation).
    notice = upd.get_update_notice(
        cache_root=tmp_path,
        current_version="0.6.0",
        start_refresh=False,
        env={},
        cfg={},
        stdin_tty=True,
        stdout_tty=True,
        stderr_tty=True,
    )
    assert notice is not None and notice["latest_version"] == "9.9.9"
