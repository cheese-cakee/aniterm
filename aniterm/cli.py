"""Torch-free, <35 ms unified CLI entrypoint for aniterm.

Supports both one-command playback and domain subcommands:
    aniterm video.mp4 --perceptual --audio     # implicit `play`
    aniterm play video.mp4 -a -s 10 -d 30
    aniterm demo [--duration 8]                # zero-file instant procedural anime demo
    aniterm doctor [--json]                    # environment + visual Unicode-16 swatch self-test
    aniterm setup [--apply] [--vq1024]         # safe Windows Terminal JSON Fragment installer
    aniterm weights [list|download|clean|dir]  # verified safetensors & font cache manager
    aniterm bench [--net v3.2]                 # interleaved GPU & ANSI latency benchmark
    aniterm completions <bash|zsh|fish|powershell>
"""

import argparse
import difflib
import os
import sys
from pathlib import Path

from aniterm.ui import Style, format_error, format_wordmark, use_color
from aniterm.weights import ASSETS, DEFAULT_PRESET, MODEL_PRESETS

SUBCOMMANDS = ("play", "demo", "doctor", "setup", "weights", "bench", "completions")
TOP_FLAGS = {"-h", "--help", "-V", "--version"}


def get_version():
    import importlib.metadata

    try:
        return importlib.metadata.version("aniterm")
    except importlib.metadata.PackageNotFoundError:
        return "0.3.2"


def _apply_color_mode(color_mode):
    if color_mode == "never":
        os.environ["NO_COLOR"] = "1"
    elif color_mode == "always":
        os.environ.pop("NO_COLOR", None)
        os.environ["FORCE_COLOR"] = "1"


def normalize_argv(argv):
    """Pre-parse default dispatch: keep `aniterm video.mp4` working without hijacking `-h`/`-V`/subcommands."""
    args = list(argv)
    if not args:
        return args
    first = args[0]
    if first in TOP_FLAGS or first in SUBCOMMANDS:
        return args
    # Handle `aniterm -- -weird.mp4` cleanly without misreading `-weird.mp4` as a flag.
    if first == "--":
        return ["play", *args]
    # Any other positional or play-flag invocation routes to `play`.
    return ["play", *args]


def completion_script(shell):
    """Return zero-lag static shell completion script for bash, zsh, fish, or powershell."""
    subs = " ".join(SUBCOMMANDS)
    presets = " ".join(MODEL_PRESETS)
    assets = " ".join(ASSETS.keys())
    if shell == "bash":
        return f"""# aniterm bash completion (eval "$(aniterm completions bash)")
_aniterm_complete() {{
    local cur prev
    COMPREPLY=()
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    prev="${{COMP_WORDS[COMP_CWORD-1]}}"
    if [[ $COMP_CWORD -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "{subs} --help --version" -- "$cur") $(compgen -f -- "$cur") )
        return 0
    fi
    case "$prev" in
        --net) COMPREPLY=( $(compgen -W "{presets}" -- "$cur") $(compgen -f -- "$cur") ); return 0 ;;
        download) COMPREPLY=( $(compgen -W "{assets}" -- "$cur") ); return 0 ;;
        completions) COMPREPLY=( $(compgen -W "bash zsh fish powershell" -- "$cur") ); return 0 ;;
    esac
    COMPREPLY=( $(compgen -W "--net --audio --perceptual --tolerance --keep-bias --start --duration --compile --offline --help" -- "$cur") $(compgen -f -- "$cur") )
}}
complete -F _aniterm_complete aniterm
"""
    if shell == "zsh":
        return f"""#compdef aniterm
# eval "$(aniterm completions zsh)"
_aniterm() {{
    local -a subcmds
    subcmds=(
        'play:Play a video live in the terminal'
        'demo:Run the 5-second zero-file procedural anime demo'
        'doctor:Check GPU, CUDA, ffmpeg, truecolor, and Unicode-16 font support'
        'setup:Install or print a Windows Terminal Cascadia Mono profile fragment'
        'weights:List, download, or clean verified safetensors weights & fonts'
        'bench:Benchmark GPU inference & C ANSI encoding latency'
        'completions:Generate static shell tab-completion scripts'
    )
    if (( CURRENT == 2 )); then
        _describe 'command' subcmds
        _files
    else
        _arguments '--net[model preset or path]:preset:({presets})' '--audio[play soundtrack]' '--perceptual[perceptual tolerance]' '--keep-bias[steady dial]:bias:' '--offline[no network]' '--help[show help]' '*:file:_files'
    fi
}}
compdef _aniterm aniterm
"""
    if shell == "fish":
        return f"""# aniterm completions fish | source
complete -c aniterm -n "__fish_use_subcommand" -a "{subs}"
complete -c aniterm -l net -a "{presets}" -d "Checkpoint preset or path"
complete -c aniterm -s a -l audio -d "Play soundtrack via ffplay"
complete -c aniterm -l perceptual -d "Perceptual colour tolerance"
complete -c aniterm -l offline -d "Fail if weights are not cached locally"
complete -c aniterm -n "__fish_seen_subcommand_from weights" -a "list download clean dir"
complete -c aniterm -n "__fish_seen_subcommand_from completions" -a "bash zsh fish powershell"
"""
    if shell == "powershell":
        return f"""# aniterm completions powershell | Out-String | Invoke-Expression
Register-ArgumentCompleter -Native -CommandName aniterm -ScriptBlock {{
    param($wordToComplete, $commandAst, $cursorPosition)
    @({", ".join(f"'{s}'" for s in SUBCOMMANDS)}) | Where-Object {{ $_ -like "$wordToComplete*" }} |
        ForEach-Object {{ [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }}
}}
"""
    raise ValueError(f"unsupported shell: {shell!r}")


def _print_root_help(version, color_mode="auto", interactive_welcome=False):
    st = Style(use_color(color_mode, sys.stdout))
    if interactive_welcome:
        print(format_wordmark(version, color_mode=color_mode, stream=sys.stdout))
        print()
    print(f"{st.bold('Usage:')}")
    print(f"  {st.cyan('aniterm')} <video> [options]        Play a video live in your terminal")
    print(f"  {st.cyan('aniterm')} <command> [options]      Run a subcommand")
    print()
    print(f"{st.bold('Commands:')}")
    cmds = [
        ("play", "Play any video file with live mpv-style controls"),
        ("demo", "Zero-file 5-second procedural anime demo (no mp4/ffmpeg needed)"),
        ("doctor", "Check GPU/CUDA, .so libs, ffmpeg, truecolor, and Unicode-16 font"),
        ("setup", "Print or install a safe Windows Terminal Cascadia Mono profile"),
        ("weights", "List, download, or clean verified safetensors weights & fonts"),
        ("bench", "Run interleaved GPU + C ANSI latency benchmarks"),
        ("completions", "Print static tab-completion script (bash/zsh/fish/powershell)"),
    ]
    for name, desc in cmds:
        print(f"  {st.cyan(f'{name:<13}')} {desc}")
    print()
    print(f"{st.bold('Quick examples:')}")
    print(f"  {st.dim('$')} aniterm demo                              {st.dim('# try it in 5 seconds')}")
    print(f"  {st.dim('$')} aniterm doctor                            {st.dim('# verify GPU & Cascadia Mono')}")
    print(f"  {st.dim('$')} aniterm video.mp4 --perceptual --audio    {st.dim('# live playback')}")
    print(f"  {st.dim('$')} aniterm play --help                       {st.dim('# all playback flags & keys')}")
    print()
    print(f"{st.bold('Global options:')}")
    print("  -h, --help      Show this help message and exit")
    print("  -V, --version   Show aniterm version and exit")


def _build_play_parser():
    p = argparse.ArgumentParser(
        prog="aniterm play",
        description=(
            "Play a video live in the terminal (pure UTF-8 + 24-bit ANSI truecolor).\n\n"
            "Live playback keys:\n"
            "  Space / p       Pause or resume            .         Step +1 frame (paused)\n"
            "  Left / Right    Seek -/+5s (Shift: -/+1s)  Up / Down Seek +/-60s\n"
            "  m               Mute / unmute audio        + / -     A/V sync offset +/-25ms\n"
            "  k / K           Keep-bias steady dial      i         Toggle live stats HUD\n"
            "  ?               Toggle keybind legend      q / Esc   Quit cleanly"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("video", type=Path, help="Video file path")
    p.add_argument(
        "--net",
        type=str,
        default=DEFAULT_PRESET,
        help=f"Checkpoint path (.safetensors/.pt) or preset {MODEL_PRESETS} (default: {DEFAULT_PRESET})",
    )
    p.add_argument("-s", "--start", type=float, default=0.0, help="Start offset in seconds")
    p.add_argument("-d", "--duration", type=float, default=None, help="Stop after N seconds of playback")
    p.add_argument("-a", "--audio", action="store_true", help="Play soundtrack via ffplay")
    p.add_argument("--stats", type=Path, default=None, help="Save end-of-run JSON report to FILE")
    p.add_argument("--tolerance", type=int, default=2, help="Colour reuse threshold (0-255, default: 2)")
    p.add_argument("--perceptual", action="store_true", help="Use integer redmean perceptual colour tolerance")
    p.add_argument("--av-offset", type=float, default=0.0, help="Audio/video offset in ms")
    p.add_argument("--sync-shown", action="store_true", help="Feed tolerance-snapped prev_shown back into renderer")
    p.add_argument("--compile", action="store_true", help="torch.compile GraphRenderer backbone for max FPS")
    p.add_argument("--keep-bias", type=float, default=0.0, help="Additive temporal keep bonus (sharp <-> steady dial)")
    p.add_argument("--lam", type=float, default=0.0, help="FiLM rate-distortion lambda for FiLM checkpoints")
    p.add_argument("--hud", action="store_true", help="Start playback with live stats HUD visible (toggle with 'i')")
    p.add_argument("--offline", action="store_true", help="Fail instead of downloading missing release weights")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress end-of-run JSON stats and download chatter")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="CLI diagnostic colour mode")
    p.add_argument("--debug", action="store_true", help="Show full Python tracebacks on errors")
    return p


def _cmd_play(rest):
    parser = _build_play_parser()
    args = parser.parse_args(rest)
    _apply_color_mode(args.color)

    if not args.video.exists():
        # Helpful typo check when implicit `play` caught a misspelled subcommand (e.g. `aniterm doctro`).
        guess = difflib.get_close_matches(str(args.video), SUBCOMMANDS, n=1, cutoff=0.6)
        if guess:
            print(
                format_error(
                    f"Unknown command or missing file: {args.video}",
                    f"Did you mean `aniterm {guess[0]}`? (Or pass `./{args.video}` for a local file.)",
                    color_mode=args.color,
                ),
                file=sys.stderr,
            )
            return 2
        print(
            format_error(
                f"Video file not found: {args.video}",
                "Check the path, or run `aniterm demo` to test playback without a video file.",
                color_mode=args.color,
            ),
            file=sys.stderr,
        )
        return 1

    # Lazy-import heavy PyTorch/CUDA player module ONLY once arguments and video path are validated.
    import shutil
    import subprocess
    from aniterm import play as play_mod

    try:
        fps, aspect = play_mod.probe(args.video)
    except FileNotFoundError:
        print(
            format_error(
                "ffprobe not found on PATH",
                "Install ffmpeg (`sudo apt install ffmpeg`) and re-run `aniterm doctor`.",
                color_mode=args.color,
            ),
            file=sys.stderr,
        )
        return 1
    except subprocess.CalledProcessError as err:
        msg = (err.stderr or "").strip() or str(err)
        print(format_error(f"Cannot read {args.video}: {msg}", "Check that the file is a valid video.", color_mode=args.color), file=sys.stderr)
        return 1

    size = shutil.get_terminal_size()
    rows, cols, top, left = play_mod.fit_grid(size.columns, size.lines, aspect)
    if rows < play_mod.MIN_ROWS:
        print(
            format_error(
                f"Terminal is {size.columns}x{size.lines} (need at least {play_mod.MIN_ROWS} rows)",
                "Maximize your terminal or zoom out (Ctrl+-) and try again.",
                color_mode=args.color,
            ),
            file=sys.stderr,
        )
        return 1

    try:
        play_mod.play(args, rows, cols, top, left, fps, aspect=aspect)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        if args.debug:
            raise
        print(format_error(str(exc), "Run `aniterm doctor` to diagnose environment issues (or pass --debug).", color_mode=args.color), file=sys.stderr)
        return 1


def _cmd_demo(rest):
    p = argparse.ArgumentParser(prog="aniterm demo", description="Run a 5-second zero-file procedural anime demo")
    p.add_argument("--net", default=DEFAULT_PRESET, help=f"Model preset or path (default: {DEFAULT_PRESET})")
    p.add_argument("-d", "--duration", type=float, default=8.0, help="Demo duration in seconds (default: 8.0)")
    p.add_argument("--fps", type=float, default=24.0, help="Target FPS (default: 24.0)")
    p.add_argument("--tolerance", type=int, default=2, help="ANSI colour reuse threshold (default: 2)")
    p.add_argument("--no-perceptual", action="store_true", help="Disable perceptual colour tolerance")
    p.add_argument("--keep-bias", type=float, default=0.0, help="Temporal keep bias dial")
    p.add_argument("--offline", action="store_true", help="Fail if weights are not cached locally")
    args = p.parse_args(rest)
    from aniterm.demo import run_demo

    return run_demo(
        net_spec=args.net,
        duration=args.duration,
        fps=args.fps,
        tolerance=args.tolerance,
        perceptual=not args.no_perceptual,
        keep_bias=args.keep_bias,
        offline=args.offline,
    )


def _cmd_doctor(rest, version):
    p = argparse.ArgumentParser(prog="aniterm doctor", description="Diagnose GPU, CUDA, ffmpeg, truecolor, and font support")
    p.add_argument("--json", action="store_true", help="Output machine-readable JSON report")
    p.add_argument("--no-swatch", action="store_true", help="Skip the visual RGB & Unicode-16 font swatch card")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)
    from aniterm.doctor import run_doctor

    return run_doctor(version=version, as_json=args.json, show_swatch=not args.no_swatch, color_mode=args.color)


def _cmd_setup(rest):
    p = argparse.ArgumentParser(prog="aniterm setup", description="Print or install a safe Windows Terminal Cascadia Mono profile fragment")
    p.add_argument("--apply", action="store_true", help="Write the fragment into Windows Terminal's Fragments/aniterm/ directory")
    p.add_argument("--vq1024", action="store_true", help="Configure font fallback for AnitermVQ1024.ttf (`Cascadia Mono, Aniterm VQ1024`)")
    p.add_argument("--distro", default="Ubuntu", help="WSL distro name for commandline (default: Ubuntu)")
    p.add_argument("--size", type=int, default=6, help="Terminal font size in pt (default: 6)")
    args = p.parse_args(rest)
    from aniterm.setup_wt import run_setup

    return run_setup(apply=args.apply, vq1024=args.vq1024, distro=args.distro, font_size=args.size)


def _cmd_weights(rest):
    p = argparse.ArgumentParser(prog="aniterm weights", description="Manage verified aniterm safetensors weights & custom fonts")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("list", help="List presets and local cache status")
    dl = sub.add_parser("download", help="Download one or more release assets")
    dl.add_argument("assets", nargs="+", choices=tuple(ASSETS.keys()), help="Asset preset name(s)")
    dl.add_argument("--offline", action="store_true", help="Fail instead of downloading")
    sub.add_parser("clean", help="Delete cached weights & fonts")
    sub.add_parser("dir", help="Print cache directory path")
    p.add_argument("--cache-dir", default=None, help="Override cache directory")
    args = p.parse_args(rest)

    from aniterm import weights as wmod

    action = args.action or "list"
    if action == "dir":
        wmod.main(["--dir"] + (["--cache-dir", args.cache_dir] if args.cache_dir else []))
    elif action == "clean":
        wmod.main(["--clean"] + (["--cache-dir", args.cache_dir] if args.cache_dir else []))
    elif action == "download":
        wargs = ["--download", *args.assets]
        if args.offline:
            wargs.append("--offline")
        if args.cache_dir:
            wargs += ["--cache-dir", args.cache_dir]
        wmod.main(wargs)
    else:
        wmod.main(["--list"] + (["--cache-dir", args.cache_dir] if args.cache_dir else []))
    return 0


def _cmd_bench(rest):
    from aniterm import bench as bmod

    old_argv = sys.argv
    try:
        sys.argv = ["aniterm bench", *rest]
        bmod.main()
        return 0
    finally:
        sys.argv = old_argv


def _cmd_completions(rest):
    p = argparse.ArgumentParser(prog="aniterm completions", description="Generate static shell completion script")
    p.add_argument("shell", choices=("bash", "zsh", "fish", "powershell"))
    args = p.parse_args(rest)
    sys.stdout.write(completion_script(args.shell))
    return 0


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    version = get_version()

    # Bare interactive invocation shows wordmark + quick commands; `--help`/`-h` stays clean & banner-free (clig.dev).
    if not raw:
        _print_root_help(version, interactive_welcome=sys.stdout.isatty())
        return 0
    if raw[0] in ("-h", "--help"):
        _print_root_help(version, interactive_welcome=False)
        return 0
    if raw[0] in ("-V", "--version"):
        print(f"aniterm {version}")
        return 0

    norm = normalize_argv(raw)
    cmd, rest = norm[0], norm[1:]
    if cmd == "play":
        rc = _cmd_play(rest)
    elif cmd == "demo":
        rc = _cmd_demo(rest)
    elif cmd == "doctor":
        rc = _cmd_doctor(rest, version)
    elif cmd == "setup":
        rc = _cmd_setup(rest)
    elif cmd == "weights":
        rc = _cmd_weights(rest)
    elif cmd == "bench":
        rc = _cmd_bench(rest)
    elif cmd == "completions":
        rc = _cmd_completions(rest)
    else:
        print(format_error(f"Unknown command: {cmd}", "Run `aniterm --help` for usage."), file=sys.stderr)
        rc = 2
    if argv is None:
        raise SystemExit(rc)
    return rc


if __name__ == "__main__":
    main()
