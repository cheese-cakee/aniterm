"""Tests for Always-Cinema-Quality enforcement (`aniterm/cinema.py`) and 1080p/clean-CLI defaults."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from aniterm import cinema
from aniterm.setup_wt import ANITERM_WT_GUID, build_wt_fragment


def test_is_cinema_ready_thresholds(monkeypatch):
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("full", "test"))
    assert cinema.is_cinema_ready(size=(288, 81))[0] is True
    assert cinema.is_cinema_ready(size=(160, 45))[0] is True
    assert cinema.is_cinema_ready(size=(159, 45))[0] is False
    assert cinema.is_cinema_ready(size=(160, 44))[0] is False
    assert cinema.is_cinema_ready(size=(110, 30))[0] is False

    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("sextants", "test"))
    assert cinema.is_cinema_ready(size=(288, 81))[0] is False

    # Already-maximized Ghostty/Kitty with built-in octants and no local U16 font does not spawn duplicates.
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("octants", "Ghostty"))
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: None)
    assert cinema.is_cinema_ready(env={"GHOSTTY_RESOURCES_DIR": "/x"}, size=(288, 81))[0] is True
    assert cinema.is_cinema_ready(env={"GHOSTTY_RESOURCES_DIR": "/x"}, size=(110, 30))[0] is False


def test_should_manage_cinema_guards(monkeypatch):
    monkeypatch.setattr(cinema, "_is_interactive_tty", lambda: True)
    gui_env = {"WT_SESSION": "sess-1", "DISPLAY": ":0"}

    assert cinema.should_manage_cinema(["demo"], env=gui_env) is True
    assert cinema.should_manage_cinema(["play", "ep01.mkv"], env=gui_env) is True
    # Interactive --stats / --json MUST still enforce cinema quality!
    assert cinema.should_manage_cinema(["play", "a.mp4", "--stats", "out.json"], env=gui_env) is True
    assert cinema.should_manage_cinema(["play", "a.mp4", "--json"], env=gui_env) is True
    # Loop-proof inside already-launched cinema window
    assert cinema.should_manage_cinema(["demo"], env={**gui_env, "ANITERM_IN_CINEMA": "1"}) is False
    # Test harness bypass
    assert cinema.should_manage_cinema(["demo"], env={**gui_env, "ANITERM_NO_RELAUNCH": "1"}) is False
    # Remote SSH never tries to spawn local GUI window
    assert cinema.should_manage_cinema(["demo"], env={**gui_env, "SSH_CONNECTION": "1 2 3 4"}) is False
    # Help / stdin skip relaunch
    assert cinema.should_manage_cinema(["play", "--help"], env=gui_env) is False
    assert cinema.should_manage_cinema(["play", "-"], env=gui_env) is False

    # Non-TTY pipe skips relaunch
    monkeypatch.setattr(cinema, "_is_interactive_tty", lambda: False)
    assert cinema.should_manage_cinema(["demo"], env=gui_env) is False


def test_build_wt_fragment_cinema_visual_fields_and_win32_shell(monkeypatch):
    frag = build_wt_fragment(vq1024=False, distro="Ubuntu", font_size=6)
    prof = frag["profiles"][0]
    assert prof["guid"] == ANITERM_WT_GUID
    assert prof["commandline"] == "wsl.exe -d Ubuntu"
    assert prof["background"] == "#000000"
    assert prof["opacity"] == 100
    assert prof["useAcrylic"] is False
    assert prof["padding"] == cinema.CINEMA_WT_PADDING
    assert prof["scrollbarState"] == "hidden"
    assert prof["font"]["face"] == "Cascadia Mono"
    assert prof["font"]["size"] == 6
    assert prof["font"]["cellWidth"] == "0.6"
    assert prof["font"]["cellHeight"] == "1.2"
    assert prof["font"]["builtinGlyphs"] is True

    # Native Win32 (distro=None) MUST pick powershell.exe/pwsh.exe, never wsl.exe
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("shutil.which", lambda name: None)
    frag_win = build_wt_fragment(vq1024=False, distro=None, font_size=6)
    assert frag_win["profiles"][0]["commandline"] == "powershell.exe"


def test_build_launcher_cmds_across_terminals(tmp_path):
    payload = tmp_path / "launch_test.json"

    # WSL2 wt.exe MUST pass bare "wsl.exe" (never Linux /mnt/c/.../wsl.exe) and --cd
    wt_wsl = cinema._build_launcher_cmd(
        "wt",
        {"bin": "/mnt/c/wt.exe", "is_wsl": True, "wsl_exe": "wsl.exe", "distro": "Ubuntu"},
        payload,
        cwd="/home/user/anime",
    )
    assert wt_wsl[:6] == ["/mnt/c/wt.exe", "-w", "new", "-M", "-p", ANITERM_WT_GUID]
    assert wt_wsl[9] == "wsl.exe"
    assert "--cd" in wt_wsl and "/home/user/anime" in wt_wsl
    assert "--exec-payload" in wt_wsl
    assert not any(";" in tok for tok in wt_wsl)

    wt_win = cinema._build_launcher_cmd("wt", {"bin": "wt.exe", "is_wsl": False}, payload)
    assert wt_win[:6] == ["wt.exe", "-w", "new", "-M", "-p", ANITERM_WT_GUID]
    assert "--exec-payload" in wt_win and str(payload) in wt_win

    # WezTerm MUST place all --config BEFORE `start` AND set initial_cols=288 / initial_rows=81
    wez = cinema._build_launcher_cmd("wezterm", {"bin": "/usr/bin/wezterm"}, payload, font_family="Iosevka")
    start_idx = wez.index("start")
    for idx, tok in enumerate(wez):
        if tok == "--config":
            assert idx < start_idx, f"--config at {idx} must precede 'start' at {start_idx}: {wez}"
    assert "initial_cols=288" in wez and "initial_rows=81" in wez
    assert any("Iosevka" in tok for tok in wez)

    for kind in ("kitty", "ghostty", "alacritty"):
        cmd = cinema._build_launcher_cmd(kind, {"bin": f"/usr/bin/{kind}"}, payload, font_family="Cascadia Mono")
        joined = " ".join(cmd)
        assert "6" in joined
        assert "Cascadia Mono" in joined
        assert "--exec-payload" in cmd
        assert str(payload) in cmd


def test_enforce_cinema_quality_refuses_low_res_when_no_launcher(monkeypatch, capsys):
    monkeypatch.setattr(cinema, "should_manage_cinema", lambda argv, env=None: True)
    monkeypatch.setattr(cinema, "is_cinema_ready", lambda env=None, size=None: (False, 100, 28, "sextants"))
    monkeypatch.setattr(cinema, "launch_in_cinema_window", lambda argv, env=None: None)

    rc = cinema.enforce_cinema_quality(["demo"], color_mode="never", env={"ANITERM_GLYPHS": "sextants"})
    assert rc == 1
    err = capsys.readouterr().err
    assert "Refusing low-quality playback" in err
    assert "100x28" in err
    assert "ANITERM_GLYPHS" in err


def test_enforce_cinema_quality_passes_when_already_cinema_ready(monkeypatch):
    monkeypatch.setattr(cinema, "should_manage_cinema", lambda argv, env=None: True)
    monkeypatch.setattr(cinema, "is_cinema_ready", lambda env=None, size=None: (True, 288, 81, "full"))
    called = []
    monkeypatch.setattr(cinema, "launch_in_cinema_window", lambda argv, env=None: called.append(argv) or 0)

    assert cinema.enforce_cinema_quality(["demo"]) is None
    assert called == []


def test_enforce_cinema_quality_delegates_to_launcher(monkeypatch):
    monkeypatch.setattr(cinema, "should_manage_cinema", lambda argv, env=None: True)
    monkeypatch.setattr(cinema, "is_cinema_ready", lambda env=None, size=None: (False, 110, 30, "sextants"))
    seen = []
    monkeypatch.setattr(cinema, "launch_in_cinema_window", lambda argv, env=None: seen.append(argv) or 0)

    rc = cinema.enforce_cinema_quality(["play", "ep 01 [SubsPlease];test.mkv"])
    assert rc == 0
    assert seen == [["play", "ep 01 [SubsPlease];test.mkv"]]


def test_exec_payload_roundtrip_env_forwarding_and_cleanup(tmp_path):
    """End-to-end subprocess check of `python -m aniterm.cinema --exec-payload` handshake."""
    started = tmp_path / "started.pid"
    done = tmp_path / "done.rc"
    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps({
            "argv": ["--version"],
            "cwd": str(tmp_path),
            "started_file": str(started),
            "done_file": str(done),
            "env": {"ANITERM_IN_CINEMA": "1", "ANITERM_CACHE_DIR": str(tmp_path / "cache")},
        }),
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, "-m", "aniterm.cinema", "--exec-payload", str(payload)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, res.stderr
    assert "aniterm " in res.stdout
    assert not payload.exists()
    assert started.is_file() and int(started.read_text().strip()) > 0
    assert done.is_file() and done.read_text().strip() == "0"


def test_verify_spawned_cinema_window_catches_wt_profile_fallback(monkeypatch):
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((110, 30)))
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("sextants", "SF Mono"))
    monkeypatch.setenv("WT_PROFILE_ID", "{11111111-1111-1111-1111-111111111111}")

    msg = cinema._verify_spawned_cinema_window("wt", expect_u16=True)
    assert msg is not None and ANITERM_WT_GUID in msg and "state.json" in msg

    # Even when cols/rows/tier look acceptable (e.g. 190x48 default PowerShell profile),
    # a mismatched WT_PROFILE_ID MUST still be caught so WT never silently plays in PowerShell.
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((190, 48)))
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("full", "Cascadia Mono"))
    monkeypatch.setenv("WT_PROFILE_ID", "{61c54bbd-c2c6-5271-96e7-009a87ff44bf}")
    msg_ps = cinema._verify_spawned_cinema_window("wt", expect_u16=True)
    assert msg_ps is not None and ANITERM_WT_GUID in msg_ps

    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((288, 81)))
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("full", "Cascadia Mono"))
    monkeypatch.setenv("WT_PROFILE_ID", ANITERM_WT_GUID)
    assert cinema._verify_spawned_cinema_window("wt", expect_u16=True) is None


def test_ensure_wt_cinema_profile_preserves_vq1024_and_touches_all_settings(monkeypatch, tmp_path):
    frag_path = tmp_path / "Fragments" / "aniterm" / "profile.json"
    s1 = tmp_path / "Stable" / "settings.json"
    s2 = tmp_path / "Preview" / "settings.json"
    for sp in (s1, s2):
        sp.parent.mkdir(parents=True)
        sp.write_bytes(b'{"profiles": {}}\n')
        os.utime(sp, (1_700_000_000, 1_700_000_000))

    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: frag_path)
    monkeypatch.setattr("aniterm.glyphs._find_all_wt_settings_paths", lambda env: [s1, s2])
    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: True)

    # Pre-install a --vq1024 fragment, then run _ensure_wt_cinema_profile(vq1024=False)
    vq_frag = build_wt_fragment(vq1024=True, distro="Ubuntu", font_size=6)
    frag_path.parent.mkdir(parents=True)
    frag_path.write_text(json.dumps(vq_frag), encoding="utf-8")

    wrote, p = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote is False and p == frag_path
    assert "Aniterm VQ1024" in json.loads(frag_path.read_text())["profiles"][0]["font"]["face"]

    # Fresh install touches BOTH Stable and Preview settings.json without modifying bytes
    frag_path.unlink()
    wrote2, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote2 is True
    assert s1.stat().st_mtime > 1_700_000_000 and s2.stat().st_mtime > 1_700_000_000
    assert s1.read_bytes() == b'{"profiles": {}}\n'


def test_cli_ignores_low_quality_config_overrides_and_cleans_completions():
    from aniterm.cli import _build_play_parser, completion_script

    low_cfg = {"glyphs": "blocks", "preset": "smooth", "tolerance": 25, "perceptual": False, "max_height": 480}
    p = _build_play_parser(low_cfg)
    help_txt = p.format_help()
    for hidden in ("--glyphs", "--preset", "--tolerance", "--compile", "--max-height"):
        assert hidden not in help_txt
    args = p.parse_args(["ep01.mkv"])
    assert args.glyphs == "auto"
    assert args.max_height == 1080
    # Legacy flags still parse if passed explicitly by scripts/tests
    args_compat = p.parse_args(["ep01.mkv", "--glyphs", "blocks", "--preset", "smooth"])
    assert args_compat.glyphs == "blocks" and args_compat.preset == "smooth"

    for sh in ("bash", "zsh", "fish"):
        comp = completion_script(sh)
        assert "--preset" not in comp and "--glyphs" not in comp and "--tolerance" not in comp


def test_launch_in_cinema_window_forwards_env_and_scrubs_parent_term(monkeypatch):
    """Verify launch_in_cinema_window runs full handshake with mocked Popen and scrubs TERM_PROGRAM."""
    captured = {}

    class FakeProc:
        returncode = 0

        def __init__(self, cmd, cwd=None, env=None, **_kw):
            captured["cmd"] = cmd
            captured["env"] = env
            payload_idx = cmd.index("--exec-payload") + 1
            payload = json.loads(Path(cmd[payload_idx]).read_text(encoding="utf-8"))
            captured["payload"] = payload
            cinema._atomic_write_text(Path(payload["started_file"]), f"{os.getpid()}\n")
            cinema._atomic_write_text(Path(payload["done_file"]), "0\n")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cinema, "detect_cinema_launchers", lambda env=None: [("kitty", {"bin": "/usr/bin/kitty"})])
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: "Cascadia Mono")
    monkeypatch.setattr(subprocess, "Popen", FakeProc)

    rc = cinema.launch_in_cinema_window(
        ["play", "ep 01 [SubsPlease];test.mkv"],
        env={
            "PATH": "/custom/bin:/usr/bin",
            "ANITERM_CACHE_DIR": "/tmp/custom_cache",
            "TERM_PROGRAM": "vscode",
            "ANITERM_GLYPHS": "blocks",
            "COLUMNS": "80",
        },
    )
    assert rc == 0
    assert captured["payload"]["env"]["ANITERM_CACHE_DIR"] == "/tmp/custom_cache"
    assert captured["payload"]["env"]["PATH"] == "/custom/bin:/usr/bin"
    assert captured["payload"]["env"]["ANITERM_GLYPHS"] == "full"
    assert "TERM_PROGRAM" not in captured["env"]
    assert "ANITERM_GLYPHS" not in captured["env"]
    assert "COLUMNS" not in captured["env"]


def test_ensure_wt_cinema_profile_overrides_profiles_defaults_safely(monkeypatch, tmp_path):
    """When WT `profiles.defaults` sets font/size/opacity/acrylic/padding, upsert explicit `profiles.list` overrides."""
    from aniterm.glyphs import detect_glyph_tier

    frag_path = tmp_path / "Fragments" / "aniterm" / "profile.json"
    settings_path = (
        tmp_path
        / "Packages"
        / "Microsoft.WindowsTerminal_8wekyb3d8bbwe"
        / "LocalState"
        / "settings.json"
    )
    settings_path.parent.mkdir(parents=True)
    orig_settings = {
        "defaultProfile": "{61c54bbd-c2c6-5271-96e7-009a87ff44bf}",
        "profiles": {
            "defaults": {
                "colorScheme": "Catppuccin Mocha",
                "font": {
                    "builtinGlyphs": True,
                    "cellHeight": "1.2",
                    "face": "SF Mono, JetBrainsMono Nerd Font Mono",
                    "size": 10,
                    "weight": "bold",
                },
                "opacity": 50,
                "padding": "8",
                "useAcrylic": True,
                "backgroundImage": "C:\\wall.png",
            },
            "list": [
                {
                    "guid": "{61c54bbd-c2c6-5271-96e7-009a87ff44bf}",
                    "name": "Windows PowerShell",
                    "commandline": "powershell.exe",
                },
                {
                    "guid": ANITERM_WT_GUID,
                    "hidden": False,
                    "name": "aniterm",
                    "source": "aniterm",
                },
            ],
        },
        "schemes": [{"name": "Catppuccin Mocha", "background": "#1E1E2E"}],
    }
    orig_bytes = (json.dumps(orig_settings, indent=4) + "\n").encode("utf-8")
    settings_path.write_bytes(orig_bytes)

    # Pre-install an already matching fragment to prove settings.json STILL gets synced!
    frag_path.parent.mkdir(parents=True)
    frag_path.write_text(json.dumps(build_wt_fragment(vq1024=False, distro="Ubuntu", font_size=6)), encoding="utf-8")

    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: frag_path)
    monkeypatch.setattr("aniterm.glyphs._find_all_wt_settings_paths", lambda env: [settings_path])
    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: True)

    # Before sync: WT defaults clobber the fragment stub -> sextants (zero tofu)
    wt_env = {"WT_SESSION": "sess-1", "WT_PROFILE_ID": ANITERM_WT_GUID, "LOCALAPPDATA": str(tmp_path)}
    tier_before, _ = detect_glyph_tier(wt_env)
    assert tier_before == "sextants"

    wrote, p = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote is True and p == frag_path

    # One-time backup preserves exact pre-edit bytes
    bak = settings_path.with_name("settings.json.aniterm.bak")
    assert bak.is_file() and bak.read_bytes() == orig_bytes

    # Other settings and profiles are untouched; ONLY our GUID entry gained explicit Cinema overrides
    updated = json.loads(settings_path.read_text(encoding="utf-8"))
    assert updated["defaultProfile"] == orig_settings["defaultProfile"]
    assert updated["profiles"]["defaults"] == orig_settings["profiles"]["defaults"]
    assert updated["schemes"] == orig_settings["schemes"]
    assert updated["profiles"]["list"][0] == orig_settings["profiles"]["list"][0]

    prof = updated["profiles"]["list"][1]
    assert prof["guid"] == ANITERM_WT_GUID
    assert prof["source"] == "aniterm"
    assert prof["hidden"] is False
    assert prof["commandline"] == "wsl.exe -d Ubuntu"
    assert prof["font"]["face"] == "Cascadia Mono"
    assert prof["font"]["size"] == 6
    assert prof["font"]["cellWidth"] == "0.6"
    assert prof["font"]["cellHeight"] == "1.2"
    assert prof["font"]["builtinGlyphs"] is True
    assert prof["font"]["weight"] == "normal"
    assert prof["background"] == "#000000"
    assert prof["opacity"] == 100
    assert prof["useAcrylic"] is False
    assert prof["padding"] == cinema.CINEMA_WT_PADDING
    assert prof["scrollbarState"] == "hidden"
    assert prof["backgroundImage"] is None

    # After sync: detect_glyph_tier sees explicit Cascadia Mono in profiles.list -> full (739)
    tier_after, _ = detect_glyph_tier(wt_env)
    assert tier_after == "full"

    # Second call is a strict no-op (idempotent)
    wrote_again, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote_again is False
    assert bak.read_bytes() == orig_bytes


def test_sync_wt_settings_handles_jsonc_legacy_keys_and_malformed_safely(monkeypatch, tmp_path):
    """JSONC settings upsert our GUID cleanly, strip legacy flat keys, and never corrupt invalid JSON."""
    frag_path = tmp_path / "Fragments" / "aniterm" / "profile.json"
    s_jsonc = tmp_path / "jsonc" / "settings.json"
    s_bad = tmp_path / "bad" / "settings.json"
    s_jsonc.parent.mkdir(parents=True)
    s_bad.parent.mkdir(parents=True)

    s_jsonc.write_text(
        """{
            // User JSONC comment
            "profiles": {
                "defaults": {
                    "fontFace": "Consolas",
                    "fontSize": 12,
                },
                "list": [
                    {
                        "guid": "%s",
                        "name": "aniterm",
                        "fontFace": "Cascadia Mono, Aniterm VQ1024",
                        "fontSize": 11,
                        "acrylicOpacity": 0.5,
                        "hidden": true,
                    },
                ],
            },
        }""" % ANITERM_WT_GUID,
        encoding="utf-8",
    )
    bad_raw = b"{ this is not valid json at all !!!"
    s_bad.write_bytes(bad_raw)

    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: frag_path)
    monkeypatch.setattr("aniterm.glyphs._find_all_wt_settings_paths", lambda env: [s_jsonc, s_bad])
    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: True)

    wrote, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote is True

    # Malformed file untouched (0 bytes changed, no backup created)
    assert s_bad.read_bytes() == bad_raw
    assert not s_bad.with_name("settings.json.aniterm.bak").exists()

    # JSONC file synced cleanly, preserving VQ1024 fallback and removing legacy flat keys
    synced = json.loads(s_jsonc.read_text(encoding="utf-8"))
    prof = synced["profiles"]["list"][0]
    assert prof["hidden"] is False
    assert prof["font"]["face"] == "Cascadia Mono, Aniterm VQ1024"
    assert prof["font"]["size"] == 6
    for legacy in ("fontFace", "fontSize", "fontWeight", "acrylicOpacity"):
        assert legacy not in prof


def test_ensure_wt_cinema_profile_upgrades_zero_padding_and_beats_default_padding(monkeypatch, tmp_path):
    """`padding: '8, 2, 8, 2'` upgrades legacy `padding: '0'` entries and beats `profiles.defaults.padding: '8'`."""
    frag_path = tmp_path / "Fragments" / "aniterm" / "profile.json"
    s_legacy = tmp_path / "legacy" / "settings.json"
    s_defaults = tmp_path / "defaults" / "settings.json"
    s_legacy.parent.mkdir(parents=True)
    s_defaults.parent.mkdir(parents=True)

    # Case 1: Empty profiles.defaults, but existing v0.6.2 ANITERM_WT_GUID entry has `"padding": "0"`
    s_legacy.write_text(
        json.dumps({
            "profiles": {
                "defaults": {},
                "list": [
                    {
                        "guid": ANITERM_WT_GUID,
                        "name": "aniterm",
                        "source": "aniterm",
                        "hidden": False,
                        "commandline": "wsl.exe -d Ubuntu",
                        "font": {
                            "face": "Cascadia Mono",
                            "size": 6,
                            "cellWidth": "0.6",
                            "cellHeight": "1.2",
                            "builtinGlyphs": True,
                        },
                        "background": "#000000",
                        "opacity": 100,
                        "useAcrylic": False,
                        "padding": "0",
                        "scrollbarState": "hidden",
                    }
                ],
            }
        }),
        encoding="utf-8",
    )

    # Case 2: profiles.defaults sets `"padding": "8"`, bare fragment stub in profiles.list
    s_defaults.write_text(
        json.dumps({
            "profiles": {
                "defaults": {"padding": "8"},
                "list": [{"guid": ANITERM_WT_GUID, "name": "aniterm", "source": "aniterm", "hidden": False}],
            }
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: frag_path)
    monkeypatch.setattr("aniterm.glyphs._find_all_wt_settings_paths", lambda env: [s_legacy, s_defaults])

    wrote, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote is True

    frag = json.loads(frag_path.read_text(encoding="utf-8"))
    assert frag["profiles"][0]["padding"] == "8, 2, 8, 2"

    legacy_after = json.loads(s_legacy.read_text(encoding="utf-8"))
    assert legacy_after["profiles"]["list"][0]["padding"] == "8, 2, 8, 2"

    defaults_after = json.loads(s_defaults.read_text(encoding="utf-8"))
    assert defaults_after["profiles"]["defaults"]["padding"] == "8"
    assert defaults_after["profiles"]["list"][0]["padding"] == "8, 2, 8, 2"

    # Second run is strictly idempotent
    wrote2, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"}, vq1024=False)
    assert wrote2 is False


def test_macos_ghostty_uses_open_na_and_detached_wait_mode(monkeypatch, tmp_path):
    """On macOS, Ghostty launches via `open -na <app> --args ...` and waits detached after `open` exits 0."""
    payload = tmp_path / "launch_ghostty.json"

    # 1. Bundle path extraction from /Applications/Ghostty.app/Contents/MacOS/ghostty
    cmd_bundle = cinema._build_launcher_cmd(
        "ghostty",
        {"bin": "/Applications/Ghostty.app/Contents/MacOS/ghostty", "is_macos": True},
        payload,
        font_family="Cascadia Mono",
        font_size=9,
    )
    assert cmd_bundle[:4] == ["open", "-na", "/Applications/Ghostty.app", "--args"]
    assert "--font-size=9" in cmd_bundle
    assert "--window-width=192" in cmd_bundle and "--window-height=54" in cmd_bundle
    assert "--quit-after-last-window-closed=true" in cmd_bundle
    assert "--font-family=Cascadia Mono" in cmd_bundle
    assert "-e" in cmd_bundle and "--exec-payload" in cmd_bundle

    # 2. Non-.app path (e.g. Homebrew shim) falls back to app name "Ghostty"
    cmd_shim = cinema._build_launcher_cmd(
        "ghostty",
        {"bin": "/opt/homebrew/bin/ghostty", "is_macos": True},
        payload,
        font_family=None,
        font_size=9,
    )
    assert cmd_shim[:4] == ["open", "-na", "Ghostty", "--args"]

    # 3. Direct sys.platform == "darwin" detection when meta omits is_macos
    monkeypatch.setattr(sys, "platform", "darwin")
    cmd_darwin = cinema._build_launcher_cmd(
        "ghostty",
        {"bin": "/Users/alice/Applications/Ghostty.app/Contents/MacOS/ghostty"},
        payload,
        font_family="",
        font_size=9,
    )
    assert cmd_darwin[:4] == ["open", "-na", "/Users/alice/Applications/Ghostty.app", "--args"]

    # 4. Linux keeps direct [meta["bin"], ...] execution
    monkeypatch.setattr(sys, "platform", "linux")
    cmd_linux = cinema._build_launcher_cmd(
        "ghostty",
        {"bin": "/usr/bin/ghostty", "is_macos": False},
        payload,
        font_family="Cascadia Mono",
        font_size=6,
    )
    assert cmd_linux[0] == "/usr/bin/ghostty"
    assert "open" not in cmd_linux[:2]
    assert "--window-width=288" in cmd_linux and "--window-height=81" in cmd_linux
    assert "--quit-after-last-window-closed=true" not in cmd_linux

    # 5. Detached wait mode: `open -na` exits 0 immediately BEFORE Ghostty writes started/done files
    import threading

    state = {"terminated": False, "cmd": None}

    class DetachedOpenProc:
        returncode = 0

        def __init__(self, cmd, **_kw):
            state["cmd"] = cmd
            payload_idx = cmd.index("--exec-payload") + 1
            payload_obj = json.loads(Path(cmd[payload_idx]).read_text(encoding="utf-8"))

            def _async_child():
                cinema._atomic_write_text(Path(payload_obj["started_file"]), f"{os.getpid()}\n")
                cinema._atomic_write_text(Path(payload_obj["done_file"]), "0\n")

            threading.Timer(0.08, _async_child).start()

        def poll(self):
            return 0

        def terminate(self):
            state["terminated"] = True

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        cinema,
        "detect_cinema_launchers",
        lambda env=None: [("ghostty", {"bin": "/Applications/Ghostty.app/Contents/MacOS/ghostty", "is_macos": True})],
    )
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: None)
    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: False)
    monkeypatch.setattr(subprocess, "Popen", DetachedOpenProc)

    rc = cinema.launch_in_cinema_window(["demo"], env={"TERM_PROGRAM": "Apple_Terminal"}, startup_timeout_s=2.0)
    assert rc == 0
    assert state["terminated"] is False
    assert state["cmd"][:4] == ["open", "-na", "/Applications/Ghostty.app", "--args"]
    assert "--font-size=9" in state["cmd"]
    assert "--window-width=192" in state["cmd"] and "--window-height=54" in state["cmd"]
    assert "--quit-after-last-window-closed=true" in state["cmd"]


def test_cinema_font_size_gpu_vs_cpu_and_env_override(monkeypatch, tmp_path, capsys):
    """CUDA uses 6pt, macOS 72-DPI CPU uses 9pt, Win/Linux 96-DPI CPU uses 7pt, and env clamps 4..16."""
    from aniterm.setup_wt import terminal_config_snippets

    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: True)
    assert cinema._cinema_font_size({}) == 6

    monkeypatch.setattr(cinema, "_has_native_cuda", lambda: False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert cinema._cinema_font_size({}) == 9
    assert cinema._cinema_font_size({"ANITERM_CINEMA_FONT_SIZE": "not-an-int"}) == 9

    monkeypatch.setattr(sys, "platform", "win32")
    assert cinema._cinema_font_size({}) == 7

    monkeypatch.setattr(sys, "platform", "linux")
    assert cinema._cinema_font_size({}) == 7
    assert cinema._cinema_font_size({"ANITERM_CINEMA_FONT_SIZE": "8"}) == 8
    assert cinema._cinema_font_size({"ANITERM_CINEMA_FONT_SIZE": "2"}) == 4
    assert cinema._cinema_font_size({"ANITERM_CINEMA_FONT_SIZE": "99"}) == 16
    assert cinema._cinema_font_size({"ANITERM_CINEMA_FONT_SIZE": "not-an-int"}) == 7

    # CPU >6pt sets 192x54 initial grid on Kitty, WezTerm, & Ghostty (vs 288x81 at 6pt)
    payload = tmp_path / "p.json"
    kitty_cpu = cinema._build_launcher_cmd("kitty", {"bin": "/usr/bin/kitty"}, payload, font_family="Cascadia Mono", font_size=7)
    assert "font_size=7" in kitty_cpu
    assert "initial_window_width=192c" in kitty_cpu and "initial_window_height=54c" in kitty_cpu

    wez_cpu = cinema._build_launcher_cmd("wezterm", {"bin": "/usr/bin/wezterm"}, payload, font_family="Cascadia Mono", font_size=7)
    assert "font_size=7" in wez_cpu
    assert "initial_cols=192" in wez_cpu and "initial_rows=54" in wez_cpu

    ghost_cpu = cinema._build_launcher_cmd("ghostty", {"bin": "/usr/bin/ghostty", "is_macos": False}, payload, font_family="Cascadia Mono", font_size=7)
    assert "--font-size=7" in ghost_cpu and "--window-width=192" in ghost_cpu and "--window-height=54" in ghost_cpu

    alac_cpu = cinema._build_launcher_cmd("alacritty", {"bin": "/usr/bin/alacritty"}, payload, font_family="Cascadia Mono", font_size=7)
    assert "font.size=7" in alac_cpu

    # setup_wt preserves default font_size=6 while supporting font_size=None auto-resolve (7pt on Linux CPU)
    assert build_wt_fragment()["profiles"][0]["font"]["size"] == 6
    assert build_wt_fragment(font_size=None)["profiles"][0]["font"]["size"] == 7
    assert "font-size = 7" in terminal_config_snippets(font_size=None)["Ghostty (~/.config/ghostty/config)"]

    # _ensure_wt_cinema_profile uses 7pt on non-darwin CPU-only host
    frag_path = tmp_path / "Fragments" / "aniterm" / "profile.json"
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"profiles": {"defaults": {"font": {"size": 12}}, "list": []}}), encoding="utf-8")
    monkeypatch.setattr("aniterm.setup_wt.detect_wt_fragment_path", lambda: frag_path)
    monkeypatch.setattr("aniterm.glyphs._find_all_wt_settings_paths", lambda env: [settings_path])

    wrote, _ = cinema._ensure_wt_cinema_profile({"WSL_DISTRO_NAME": "Ubuntu"})
    assert wrote is True
    assert json.loads(frag_path.read_text(encoding="utf-8"))["profiles"][0]["font"]["size"] == 7
    assert json.loads(settings_path.read_text(encoding="utf-8"))["profiles"]["list"][0]["font"]["size"] == 7

    # _verify_spawned_cinema_window below-min error mentions ANITERM_CINEMA_FONT_SIZE=6 override
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((140, 42)))
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("full", "Cascadia Mono"))
    monkeypatch.setenv("WT_PROFILE_ID", ANITERM_WT_GUID)
    err_small = cinema._verify_spawned_cinema_window("wt", expect_u16=True)
    assert err_small is not None and "ANITERM_CINEMA_FONT_SIZE=6" in err_small

    # Opening status line prints dynamic 7pt (Linux CPU) + accurate per-terminal tier label
    class InstantProc:
        returncode = 0

        def __init__(self, cmd, **_kw):
            payload_idx = cmd.index("--exec-payload") + 1
            p = json.loads(Path(cmd[payload_idx]).read_text(encoding="utf-8"))
            cinema._atomic_write_text(Path(p["started_file"]), f"{os.getpid()}\n")
            cinema._atomic_write_text(Path(p["done_file"]), "0\n")

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", InstantProc)
    for kind, expected_label in (("wezterm", "sextants"), ("alacritty", "blocks"), ("kitty", "built-in octants")):
        monkeypatch.setattr(cinema, "detect_cinema_launchers", lambda env=None, k=kind: [(k, {"bin": f"/usr/bin/{k}"})])
        assert cinema.launch_in_cinema_window(["demo"], env={}) == 0
        err = capsys.readouterr().err
        assert f"({kind}: {expected_label} 7pt, maximized)" in err


def test_apple_terminal_hint_and_wezterm_alacritty_no_relaunch_loop(monkeypatch, capsys):
    """Apple Terminal gets an accurate install hint, and WezTerm/Alacritty at >=160x45 avoid duplicate spawns."""
    # 1. macOS Terminal.app error message never tells user to zoom out with Cascadia Mono
    monkeypatch.setattr(cinema, "should_manage_cinema", lambda argv, env=None: True)
    monkeypatch.setattr(cinema, "is_cinema_ready", lambda env=None, size=None: (False, 120, 36, "blocks"))
    monkeypatch.setattr(cinema, "launch_in_cinema_window", lambda argv, env=None: None)

    rc = cinema.enforce_cinema_quality(["demo"], color_mode="never", env={"TERM_PROGRAM": "Apple_Terminal"})
    assert rc == 1
    err = capsys.readouterr().err
    assert "macOS Terminal.app lacks 24-bit truecolor and mosaic glyphs" in err
    assert "brew install --cask ghostty" in err
    assert "Zoom out" not in err and "Cascadia Mono" not in err

    # 2. WezTerm / Alacritty already >=160x45 without a local U16 font & no higher-tier launcher -> ready
    monkeypatch.undo()
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: None)

    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("sextants", "WezTerm"))
    monkeypatch.setattr(cinema, "detect_cinema_launchers", lambda env=None: [("wezterm", {"bin": "/usr/bin/wezterm"})])
    assert cinema.is_cinema_ready(env={"TERM_PROGRAM": "WezTerm"}, size=(192, 54))[0] is True
    assert cinema.is_cinema_ready(env={"TERM_PROGRAM": "WezTerm"}, size=(110, 30))[0] is False

    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("blocks", "Alacritty"))
    monkeypatch.setattr(cinema, "detect_cinema_launchers", lambda env=None: [("alacritty", {"bin": "/usr/bin/alacritty"})])
    assert cinema.is_cinema_ready(env={"ALACRITTY_WINDOW_ID": "1"}, size=(192, 54))[0] is True
    assert cinema.is_cinema_ready(env={"ALACRITTY_WINDOW_ID": "1"}, size=(110, 30))[0] is False

    # With a local U16 font installed, WezTerm still relaunches to unlock full 739 glyphs
    monkeypatch.setattr(cinema, "_local_u16_font_family", lambda: "Cascadia Mono")
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("sextants", "WezTerm"))
    assert cinema.is_cinema_ready(env={"TERM_PROGRAM": "WezTerm"}, size=(192, 54))[0] is False


def test_exec_payload_prints_string_system_exit(tmp_path, monkeypatch, capsys):
    """Cinema child wrapper must print string SystemExit messages (e.g. ffmpeg decode_error) instead of hiding them."""
    import json

    payload_path = tmp_path / "launch.json"
    done_path = tmp_path / "done.rc"
    payload_path.write_text(
        json.dumps({"argv": ["play", "demo.mp4"], "done_file": str(done_path), "env": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cinema, "_is_interactive_tty", lambda: False)

    def _boom(_argv):
        raise SystemExit("ffmpeg exited with 1: Unrecognized option 'vsync'")

    monkeypatch.setattr("aniterm.cli.main", _boom)
    rc = cinema._exec_payload_main(str(payload_path))
    err = capsys.readouterr().err
    assert rc == 1
    assert "Unrecognized option 'vsync'" in err
    assert done_path.read_text(encoding="utf-8").strip() == "1"


def test_tiling_wm_fullscreen_linux_ghostty_single_instance_and_env_scrub(monkeypatch, tmp_path, capsys):
    """Linux tiling WMs use fullscreen + non-fatal settled size warning; Linux Ghostty disables gtk-single-instance."""
    payload = tmp_path / "launch.json"

    # 1. Tiling WM detection across sockets & XDG desktop tokens (no false positives)
    monkeypatch.setattr(sys, "platform", "linux")
    assert cinema._is_tiling_wm({"HYPRLAND_INSTANCE_SIGNATURE": "abc"}) is True
    assert cinema._is_tiling_wm({"SWAYSOCK": "/run/user/1000/sway.sock"}) is True
    assert cinema._is_tiling_wm({"I3SOCK": "/tmp/i3.sock"}) is True
    assert cinema._is_tiling_wm({"NIRI_SOCKET": "/run/user/1000/niri.sock"}) is True
    assert cinema._is_tiling_wm({"XDG_CURRENT_DESKTOP": "Hyprland"}) is True
    assert cinema._is_tiling_wm({"XDG_CURRENT_DESKTOP": "wlroots:river"}) is True
    assert cinema._is_tiling_wm({"XDG_CURRENT_DESKTOP": "ubuntu:GNOME"}) is False
    assert cinema._is_tiling_wm({"XDG_CURRENT_DESKTOP": "multi3"}) is False

    # 2. Launcher commands: Linux Ghostty adds --gtk-single-instance=false; tiling WMs request fullscreen
    gh_linux = cinema._build_launcher_cmd(
        "ghostty", {"bin": "/usr/bin/ghostty", "is_macos": False}, payload, tiling_wm=False
    )
    assert "--gtk-single-instance=false" in gh_linux
    assert "--maximize=true" in gh_linux

    gh_tiling = cinema._build_launcher_cmd(
        "ghostty", {"bin": "/usr/bin/ghostty", "is_macos": False}, payload, tiling_wm=True
    )
    assert "--gtk-single-instance=false" in gh_tiling
    assert "--fullscreen=true" in gh_tiling and "--maximize=true" not in gh_tiling

    gh_macos = cinema._build_launcher_cmd(
        "ghostty", {"bin": "/Applications/Ghostty.app/Contents/MacOS/ghostty", "is_macos": True}, payload, tiling_wm=False
    )
    assert "--gtk-single-instance=false" not in gh_macos
    assert "--quit-after-last-window-closed=true" in gh_macos

    kitty_tiling = cinema._build_launcher_cmd("kitty", {"bin": "/usr/bin/kitty"}, payload, tiling_wm=True)
    assert "--start-as=fullscreen" in kitty_tiling

    ala_tiling = cinema._build_launcher_cmd("alacritty", {"bin": "/usr/bin/alacritty"}, payload, tiling_wm=True)
    assert 'window.startup_mode="Fullscreen"' in ala_tiling

    # 3. _verify_spawned_cinema_window warns (does not abort) on tiling WM >=80x24, still rejects non-tiling or tiny
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((120, 36)))
    monkeypatch.setattr("aniterm.glyphs.detect_glyph_tier", lambda env=None: ("full", "Cascadia Mono"))
    assert cinema._verify_spawned_cinema_window("ghostty", expect_u16=True, tiling_wm=True) is None
    assert "Tiling WM settled Cinema Window at 120x36" in capsys.readouterr().err

    # Non-tiling WM at 120x36 still refuses
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("SWAYSOCK", raising=False)
    monkeypatch.delenv("I3SOCK", raising=False)
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    monkeypatch.delenv("XDG_CURRENT_DESKTOP", raising=False)
    monkeypatch.delenv("DESKTOP_SESSION", raising=False)
    monkeypatch.delenv("XDG_SESSION_DESKTOP", raising=False)
    msg_non_tiling = cinema._verify_spawned_cinema_window("ghostty", expect_u16=True, tiling_wm=False)
    assert msg_non_tiling is not None and "below minimum" in msg_non_tiling

    # Tiny <80x24 pane still refuses even on a tiling WM
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=(80, 24): os.terminal_size((60, 20)))
    msg_tiny = cinema._verify_spawned_cinema_window("ghostty", expect_u16=True, tiling_wm=True)
    assert msg_tiny is not None and "below minimum" in msg_tiny

    # 4. Parent terminal identity scrub list covers Linux multiplexers & terminals
    for var in ("KITTY_WINDOW_ID", "GHOSTTY_RESOURCES_DIR", "WEZTERM_EXECUTABLE", "ALACRITTY_SOCKET", "VTE_VERSION", "ZELLIJ"):
        assert var in cinema._SCRUB_PARENT_TERM_ENV

