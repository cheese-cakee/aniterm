"""Torch-free, <35 ms unified CLI entrypoint for aniterm (plus `aniterm-mpv` drop-in alias for ani-cli).

Supports one-command playback across files, folders, playlists, YouTube/web URLs, HLS streams, stdin,
and domain subcommands:
    aniterm video.mp4                          # implicit `play` (audio & perceptual ON by default)
    aniterm https://youtube.com/watch?v=...    # YouTube/web URL via cached yt-dlp
    aniterm ./episodes/ --loop                 # folder/playlist playback (< / > prev/next)
    aniterm -c                                 # resume last watched video
    aniterm demo                               # interactive instant demo (no local files needed)
    aniterm export clip.mp4 -s 10 -d 8 -o out.mp4 --split
    aniterm doctor [--json]                    # GPU/CUDA/MPS/ROCm, fonts, glyph tier, ffmpeg check
    aniterm setup [--apply] [--vq1024]         # safe WT fragment + Ghostty/Kitty/WezTerm/Alacritty snippets
    aniterm weights [list|download|clean|dir]  # verified safetensors & font cache manager
    aniterm bench [--net v3.2]                 # interleaved GPU & ANSI latency benchmark
    aniterm update [--check] [--dry-run]       # check for and install the latest release
    aniterm completions <bash|zsh|fish|powershell>
"""

import os
import sys

from aniterm._constants import (
    ASSETS,
    DEFAULT_PRESET,
    GLYPH_TIER_NAMES,
    MODEL_PRESETS,
    PRESETS,
    __version__ as _PKG_VERSION,
)

SUBCOMMANDS = ("play", "demo", "export", "history", "doctor", "setup", "weights", "bench", "update", "completions")
SUBCOMMAND_ALIASES = {"upgrade": "update"}
TOP_FLAGS = {"-h", "--help", "-V", "--version"}


def get_version():
    return _PKG_VERSION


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
    if first == "version" and len(args) == 1:
        return ["--version"]
    if first == "resume" and not os.path.isfile("resume"):
        return ["play", "-c", *args[1:]]
    if first in SUBCOMMAND_ALIASES:
        return [SUBCOMMAND_ALIASES[first], *args[1:]]
    if first == "--":
        return ["play", *args]
    return ["play", *args]


def completion_script(shell):
    """Return zero-lag static shell completion script for bash, zsh, fish, or powershell."""
    subs = " ".join(SUBCOMMANDS)
    presets = " ".join(MODEL_PRESETS)
    assets = " ".join(ASSETS.keys())
    play_flags = (
        "--net --audio --no-audio --keep-bias --start --duration --volume "
        "--sub-file --audio-file --no-subs --sub-burn --continue --loop --shuffle "
        "--hud --mouse --stats --json --cookies-from-browser --live --direct "
        "--offline --quiet --help"
    )
    update_flags = "--check --yes --dry-run --force --pre --offline --json --help"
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
    if [[ "${{COMP_WORDS[1]}}" == "update" || "${{COMP_WORDS[1]}}" == "upgrade" ]]; then
        COMPREPLY=( $(compgen -W "{update_flags}" -- "$cur") )
        return 0
    fi
    case "$prev" in
        --net) COMPREPLY=( $(compgen -W "{presets}" -- "$cur") $(compgen -f -- "$cur") ); return 0 ;;
        download) COMPREPLY=( $(compgen -W "{assets}" -- "$cur") ); return 0 ;;
        completions) COMPREPLY=( $(compgen -W "bash zsh fish powershell" -- "$cur") ); return 0 ;;
    esac
    COMPREPLY=( $(compgen -W "{play_flags}" -- "$cur") $(compgen -f -- "$cur") )
}}
complete -F _aniterm_complete aniterm
"""
    if shell == "zsh":
        return f"""#compdef aniterm
# eval "$(aniterm completions zsh)"
_aniterm() {{
    local -a subcmds
    subcmds=(
        'play:Play local videos, folders, URLs, or streams in Cinema Mode'
        'demo:Stream the JJK S2 OP (SPECIALZ) demo in Cinema Mode'
        'export:Export a clip to shareable MP4, GIF, asciinema .cast, or PNG'
        'history:List recently watched videos and resume timestamps'
        'doctor:Check GPU/CUDA/Accelerate, ffmpeg, truecolor, and Cinema Mode'
        'setup:Install WT Cinema fragment or print terminal font snippets'
        'weights:List, download, or clean verified safetensors weights & fonts'
        'bench:Benchmark GPU inference & C ANSI encoding latency'
        'update:Check for and install the latest aniterm release'
        'completions:Generate static shell tab-completion scripts'
    )
    if (( CURRENT == 2 )); then
        _describe 'command' subcmds
        _files
    else
        case "$words[2]" in
            update|upgrade)
                _arguments '--check[only check for updates]' '-y[skip confirmation]' '--yes[skip confirmation]' '--dry-run[show planned upgrade command]' '--force[upgrade even if up to date]' '--pre[include pre-releases]' '--offline[use local cache only]' '--json[emit JSON output]' '--help[show help]'
                ;;
            *)
                _arguments '--net[model preset or path]:preset:({presets})' '--no-audio[mute audio]' '--continue[resume last video]' '--hud[show HUD]' '--stats[save JSON report]:file:_files' '--offline[no network]' '--help[show help]' '*:file:_files'
                ;;
        esac
    fi
}}
compdef _aniterm aniterm
"""
    if shell == "fish":
        return f"""# aniterm completions fish | source
complete -c aniterm -n "__fish_use_subcommand" -a "{subs}"
complete -c aniterm -l net -a "{presets}" -d "Checkpoint preset or path"
complete -c aniterm -s c -l continue -d "Resume last watched video"
complete -c aniterm -l no-audio -d "Disable audio playback"
complete -c aniterm -l hud -d "Start with live HUD visible"
complete -c aniterm -l offline -d "Fail if weights are not cached locally"
complete -c aniterm -n "__fish_seen_subcommand_from weights" -a "list download clean dir"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l check -d "Only check for updates"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -s y -l yes -d "Skip confirmation prompt"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l dry-run -d "Show planned upgrade command"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l force -d "Upgrade even if up to date"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l pre -d "Include pre-releases"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l offline -d "Use local cache only"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l json -d "Emit JSON output"
complete -c aniterm -n "__fish_seen_subcommand_from update upgrade" -l help -d "Show help"
complete -c aniterm -n "__fish_seen_subcommand_from completions" -a "bash zsh fish powershell"
"""
    if shell == "powershell":
        update_ps = ", ".join(f"'{f}'" for f in update_flags.split())
        return f"""# aniterm completions powershell | Out-String | Invoke-Expression
Register-ArgumentCompleter -Native -CommandName aniterm -ScriptBlock {{
    param($wordToComplete, $commandAst, $cursorPosition)
    $elements = $commandAst.CommandElements
    if ($elements.Count -ge 2 -and $elements[1].Extent.Text -in @('update', 'upgrade')) {{
        @({update_ps}) | Where-Object {{ $_ -like "$wordToComplete*" }} |
            ForEach-Object {{ [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }}
        return
    }}
    @({", ".join(f"'{s}'" for s in SUBCOMMANDS)}) | Where-Object {{ $_ -like "$wordToComplete*" }} |
        ForEach-Object {{ [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_) }}
}}
"""
    raise ValueError(f"unsupported shell: {shell!r}")


def _print_root_help(version, color_mode="auto", interactive_welcome=False):
    from aniterm.ui import Style, format_wordmark, safe_print, section_header, use_color

    st = Style(use_color(color_mode, sys.stdout), stream=sys.stdout)
    if interactive_welcome:
        safe_print(format_wordmark(version, color_mode=color_mode, stream=sys.stdout))
        print()
    else:
        if st.enabled:
            safe_print(
                f"{st.accent_bold('aniterm')} {st.dim(f'v{version}')}  {st.sep()}  "
                f"{st.dim('pure UTF-8 neural terminal video renderer')}"
            )
        else:
            safe_print(f"aniterm v{version} - pure UTF-8 neural terminal video renderer")
        print()

    safe_print(section_header("Usage", style=st))
    safe_print(f"  {st.bold('aniterm')} <file|dir|url|-> [opts]   {st.dim('Play video, folder, YouTube URL, or stdin')}")
    safe_print(f"  {st.bold('aniterm')} <command> [options]       {st.dim('Run a subcommand')}")
    print()

    safe_print(section_header("Commands", style=st))
    cmds = [
        ("play", "Play files, folders, playlists, YouTube URLs, or stdin with live controls"),
        ("demo", "Stream the JJK S2 OP ('SPECIALZ') demo via YouTube (cached after 1st run)"),
        ("export", "Export shareable MP4, GIF, asciinema .cast, or PNG clips (--split)"),
        ("history", "Show watch-later history (resume with `aniterm -c`)"),
        ("doctor", "Check GPU (CUDA/MPS/ROCm), C libs, ffmpeg, yt-dlp & Unicode-16 font"),
        ("setup", "Install Windows Terminal fragment or print terminal font snippets"),
        ("weights", "List, download, or clean verified safetensors weights & fonts"),
        ("bench", "Run interleaved GPU + C ANSI latency benchmarks"),
        ("update", "Check for and install the latest aniterm release (alias: upgrade)"),
        ("completions", "Print static tab-completion script (bash/zsh/fish/powershell)"),
    ]
    for name, desc in cmds:
        safe_print(f"  {st.bold(f'{name:<13}')} {desc}")
    print()

    safe_print(section_header("Examples", style=st))
    examples = [
        ("aniterm demo", "play JJK S2 OP (SPECIALZ)"),
        ("aniterm video.mp4", "audio + perceptual ON"),
        ("aniterm https://youtube.com/watch?v=...", "any URL via yt-dlp"),
        ("aniterm export clip.mp4 -d 8 -o out.mp4", "shareable clip"),
        ("ANI_CLI_PLAYER=aniterm-mpv ANI_CLI_NO_DETACH=1 ani-cli", ""),
    ]
    for cmd_txt, note in examples:
        if note:
            safe_print(f"  {st.dim('$')} {cmd_txt:<42} {st.dim('# ' + note)}")
        else:
            safe_print(f"  {st.dim('$')} {cmd_txt}")
    print()

    safe_print(section_header("Options", style=st))
    safe_print(f"  {st.bold('-h, --help'.ljust(15))} Show this help message and exit")
    safe_print(f"  {st.bold('-V, --version'.ljust(15))} Show aniterm version and exit")


def _hub_parse_line(line):
    """Split an interactive hub command line cleanly (handles quoted paths, drag-and-drop & Windows backslashes)."""
    import re
    import shlex

    if not line:
        return []

    # 1. Strip leaked bracketed-paste escapes and BOM / invisible bidi marks.
    s = str(line).replace("\x1b[200~", "").replace("\x1b[201~", "")
    s = re.sub(r"[\ufeff\u202a-\u202c\u200e\u200f]", "", s)

    # 2. Detect Windows path shapes (`C:\...`, `\\wsl...`, `\\?\...`, `\\server\share...`).
    win_shape_re = re.compile(
        r'(?:^|[\s="\'])(?:[A-Za-z]:\\|\\\\(?:wsl(?:\.localhost|\$)|\?|[^\\\s"\']+\\[^\\\s"\']+))',
        re.IGNORECASE,
    )

    # 3. Normalize CRLF / CR line endings and take the first non-empty stripped line,
    #    preserving a trailing POSIX escaped space (`\ `) on non-Windows platforms.
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    chosen = ""
    for raw_ln in s.split("\n"):
        ln = raw_ln.lstrip()
        if not ln:
            continue
        if os.name == "nt":
            ln = ln.rstrip()
        else:
            end = len(ln)
            while end > 0 and ln[end - 1].isspace():
                if ln[end - 1] == " ":
                    bs = 0
                    idx = end - 2
                    while idx >= 0 and ln[idx] == "\\":
                        bs += 1
                        idx -= 1
                    if bs % 2 == 1:
                        break
                end -= 1
            ln = ln[:end]
        if ln:
            chosen = ln
            break
    s = chosen
    if not s:
        return []

    # 4. Strip leading PowerShell `& ` ONLY when followed immediately by '...' or "...".
    m_ps = re.match(r'^&[ \t]+((?:\'(?:[^\']|\'\')*\'|"[^"]*"))(?=$|[ \t])', s)
    if m_ps:
        s = s[m_ps.start(1) :]

    use_win_mode = (os.name == "nt") or bool(m_ps) or bool(win_shape_re.search(s))

    if not use_win_mode:
        # Preserve unquoted POSIX paths containing spaces when they match an existing local file/dir
        # (either the whole line or the prefix before the first CLI flag, e.g. `/dir/My Vid.mp4 --no-audio`).
        cand_s = s
        if cand_s.startswith(("aniterm ", "aniterm\t")):
            cand_s = cand_s[len("aniterm") :].lstrip(" \t")
        if cand_s and cand_s[0] not in ("'", '"') and (" " in cand_s or "\t" in cand_s):
            if os.path.exists(os.path.expanduser(cand_s)):
                return [cand_s]
            for m_flag in re.finditer(r"[ \t]+(?=--?[A-Za-z])", cand_s):
                prefix = cand_s[: m_flag.start()]
                if (" " in prefix or "\t" in prefix) and os.path.exists(os.path.expanduser(prefix)):
                    tail_s = cand_s[m_flag.end() :]
                    try:
                        tail_toks = shlex.split(tail_s, posix=True)
                    except ValueError:
                        tail_toks = tail_s.split()
                    return [prefix, *tail_toks]
        try:
            tokens = shlex.split(s, posix=True)
        except ValueError:
            tokens = [s.strip("\"'")]
        if tokens and tokens[0] == "aniterm":
            tokens = tokens[1:]
        return tokens

    # Windows-safe tokenizer (strictly shell-free: never evaluates $VAR or $(...);
    # backslashes are literal inside quotes and Windows-shaped tokens so `"C:\Downloads\" --loop`
    # never escapes the closing quote, while on POSIX (`os.name != "nt"`) non-Windows unquoted
    # tokens still honor POSIX backslash escapes like `\ `).
    win_start_re = re.compile(r"^(?:[A-Za-z]:\\|\\\\)")
    win_flag_val_re = re.compile(r"^(?:--[^=\s]+|-[A-Za-z])=(?:[A-Za-z]:\\|\\\\)")
    flag_stop_re = re.compile(r"^(?:--.*|-[A-Za-z](?:=.*)?)$")
    url_stop_re = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")
    posix_stop_prefixes = ("/", "~/", "./", "../")
    posix_escapable = frozenset(" \t'\"\\()[]{}&;|<>?*$#!~")

    items = []  # list of (token_text, was_quoted, sep_before)
    n = len(s)
    i = 0
    in_win_path = False
    while i < n:
        sep_start = i
        while i < n and s[i] in (" ", "\t"):
            i += 1
        sep = s[sep_start:i]
        if i >= n:
            break

        ch = s[i]
        if ch in ("'", '"'):
            in_win_path = False
            quote = ch
            i += 1
            buf = []
            while i < n:
                if s[i] == quote:
                    if quote == "'" and i + 1 < n and s[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(s[i])
                i += 1
            items.append(("".join(buf), True, sep))
            continue

        chunk_end = i
        while chunk_end < n and s[chunk_end] not in (" ", "\t"):
            chunk_end += 1
        raw_chunk = s[i:chunk_end]

        if win_start_re.match(raw_chunk):
            tok_is_win = True
            in_win_path = True
        elif (
            flag_stop_re.match(raw_chunk)
            or url_stop_re.match(raw_chunk)
            or raw_chunk.startswith(posix_stop_prefixes)
        ):
            in_win_path = False
            tok_is_win = bool(win_flag_val_re.match(raw_chunk))
        elif in_win_path:
            tok_is_win = True
        else:
            tok_is_win = False

        was_quoted = False
        buf = []
        while i < n and s[i] not in (" ", "\t"):
            if s[i] == "=" and buf and buf[0] == "-" and i + 1 < n and s[i + 1] in ("'", '"'):
                buf.append("=")
                quote = s[i + 1]
                i += 2
                was_quoted = True
                while i < n:
                    if s[i] == quote:
                        if quote == "'" and i + 1 < n and s[i + 1] == "'":
                            buf.append("'")
                            i += 2
                            continue
                        i += 1
                        break
                    buf.append(s[i])
                    i += 1
                break
            if (
                os.name != "nt"
                and not tok_is_win
                and s[i] == "\\"
                and i + 1 < n
                and s[i + 1] in posix_escapable
            ):
                buf.append(s[i + 1])
                i += 2
                continue
            buf.append(s[i])
            i += 1
        items.append(("".join(buf), was_quoted, sep))

    # Coalesce unquoted Windows paths containing spaces (e.g. `C:\Users\My Folder\ep 01.mp4 --no-audio`),
    # stopping before flags (`--flag`, `-a`), quoted tokens, new Windows paths, URLs, or POSIX paths.
    tokens = []
    idx = 0
    while idx < len(items):
        tok, quoted, _sep = items[idx]
        if not quoted and win_start_re.match(tok):
            merged = tok
            idx += 1
            while idx < len(items):
                nxt, nxt_quoted, nxt_sep = items[idx]
                if (
                    nxt_quoted
                    or win_start_re.match(nxt)
                    or flag_stop_re.match(nxt)
                    or url_stop_re.match(nxt)
                    or nxt.startswith(posix_stop_prefixes)
                ):
                    break
                merged += (nxt_sep or " ") + nxt
                idx += 1
            tokens.append(merged)
        else:
            tokens.append(tok)
            idx += 1

    if tokens and tokens[0] == "aniterm" and not m_ps:
        tokens = tokens[1:]
    return tokens


def _installed_disk_version():
    """Read the installed `aniterm-cli` version fresh from disk after an in-hub upgrade."""
    import importlib
    import importlib.metadata

    importlib.invalidate_caches()
    for pkg_name in ("aniterm-cli", "aniterm"):
        try:
            ver = importlib.metadata.version(pkg_name)
            if ver:
                return ver
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _interactive_launcher(version, color_mode="auto"):
    """Persistent interactive aniterm hub when a user runs bare `aniterm` in a TTY.

    Type any shortcut (`c`, `d`, `1..5`), paste a file/folder/YouTube URL, or run any subcommand
    (`demo`, `doctor`, `export ...`, `history`, `setup`, `weights`, `cd ...`) without re-typing `aniterm`.
    Returns to the hub after playback finishes until `q` / `exit` / Ctrl-D.
    """
    from pathlib import Path
    from aniterm.config import _is_placeholder_title, get_resume_entry, load_config
    from aniterm.sources import VIDEO_EXTENSIONS
    from aniterm.ui import (
        Style,
        format_bytes,
        format_duration,
        format_error,
        format_wordmark,
        safe_print,
        section_header,
        use_color,
    )

    st = Style(use_color(color_mode, sys.stdout), stream=sys.stdout)
    vid_exts = VIDEO_EXTENSIONS
    hub_upgraded = False
    hub_commands = (
        *SUBCOMMANDS,
        *SUBCOMMAND_ALIASES,
        "resume",
        "version",
        "cd",
        "ls",
        "clear",
        "cls",
        "help",
        "quit",
        "exit",
    )

    # Enable arrow-key history & tab-completion of subcommands/paths when readline is available.
    try:
        import glob
        import readline

        def _completer(text, state):
            cands = []
            buf = readline.get_line_buffer().lstrip()
            if " " not in buf:
                cands.extend(s for s in hub_commands if s.startswith(text))
            expanded = os.path.expanduser(text) if text else ""
            for match in sorted(glob.glob(glob.escape(expanded) + "*")):
                if os.path.isdir(match):
                    match += os.sep
                if any(ch.isspace() for ch in match):
                    match = f'"{match}"'
                cands.append(match)
            return cands[state] if state < len(cands) else None

        readline.set_completer_delims(" \t\n;")
        readline.set_completer(_completer)
        if "libedit" in (getattr(readline, "__doc__", "") or ""):
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
    except Exception:
        pass

    def _scan_dir(directory=None):
        root = Path.cwd() if directory is None else Path(directory)
        try:
            return sorted(
                p for p in root.iterdir()
                if p.is_file() and p.suffix.lower() in vid_exts
            )
        except OSError:
            return []

    def _safe_size(path):
        try:
            return format_bytes(path.stat().st_size)
        except OSError:
            return ""

    def _print_hub_shortcuts():
        safe_print(f"\n{section_header('Hub shortcuts', style=st)}")
        rows = [
            ("c / resume", "Resume last watched video", "d", "Play demo"),
            ("1..5 / f", "Play video from folder", "ls / cd", "Browse folders"),
            ("version", "Show aniterm version", "update", "Check/install updates"),
            ("clear", "Redraw hub", "q / exit", "Leave aniterm"),
        ]
        for k1, d1, k2, d2 in rows:
            safe_print(f"  {st.bold(f'{k1:<10}')} {d1:<27} {st.bold(f'{k2:<10}')} {d2}")
        safe_print(f"  {st.bold('<path|url>')} Play any local file, folder, or YouTube URL directly")

    def _print_hub(show_banner=True):
        if show_banner:
            safe_print(format_wordmark(version, color_mode=color_mode, stream=sys.stdout))
            print()
        upd = None
        if not hub_upgraded:
            try:
                from aniterm.update import get_update_notice

                upd = get_update_notice(current_version=version, start_refresh=show_banner, cfg=load_config())
            except Exception:
                upd = None
        if upd and upd.get("latest_version") and upd.get("update_available", True):
            arrow = "→" if (st.enabled and st.unicode) else "->"
            safe_print(
                f"  {st.up()} Update available: v{version} {arrow} v{upd['latest_version']}  "
                f"{st.dim('(type `update` to upgrade)')}"
            )
        last = get_resume_entry()
        local_vids = _scan_dir()
        if last:
            pos_s = int(last.get("pos_s", 0))
            dur_s = last.get("duration_s")
            ts = f"{format_duration(pos_s)}/{format_duration(dur_s)}" if dur_s else format_duration(pos_s)
            safe_print(
                f"  {st.accent('[c]')} Resume: {st.bold(last.get('title', last['source']))}  {st.dim(f'({ts})')}"
            )
        safe_print(
            f"  {st.accent('[d]')} Stream demo  {st.dim('JJK S2 OP (SPECIALZ) — zero local files needed')}"
        )
        shown = local_vids[:5]
        for idx, vp in enumerate(shown, start=1):
            sz = _safe_size(vp)
            sz_part = f"  {st.dim(sz)}" if sz else ""
            safe_print(f"  {st.accent(f'[{idx}]')} {vp.name}{sz_part}")
        if len(local_vids) > len(shown):
            more = len(local_vids) - len(shown)
            safe_print(
                f"  {st.dot()} {st.dim(f'+{more} more in {Path.cwd().name}/ (`ls` to list, `cd <dir>` to switch)')}"
            )
        safe_print(
            f"\n  {st.dim('Paste a video path or YouTube URL, or run a command (`doctor`, `bench`, `history`, `weights`, `version`, `?`, `q`).')}"
        )
        return last, local_vids

    last, local_vids = _print_hub(show_banner=True)

    while True:
        try:
            raw_line = input("\naniterm> ")
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            continue

        tokens = _hub_parse_line(raw_line)
        if not tokens:
            continue

        head = tokens[0].lower()
        if len(tokens) == 1 and head in ("q", "quit", "exit"):
            return 0
        if len(tokens) == 1 and (head in ("version", "--version") or tokens[0] == "-V"):
            if st.enabled:
                safe_print(f"  {st.accent_bold('aniterm')} {st.bold(f'v{version}')}")
            else:
                safe_print(f"aniterm v{version}")
            continue
        if head in ("?", "h", "help"):
            if len(tokens) == 2 and tokens[1].lower() in (*SUBCOMMANDS, *SUBCOMMAND_ALIASES):
                sub = tokens[1].lower()
                try:
                    main([sub, "--help"])
                except SystemExit:
                    pass
                continue
            _print_root_help(version, color_mode=color_mode, interactive_welcome=False)
            _print_hub_shortcuts()
            continue
        if len(tokens) == 1 and head in ("clear", "cls"):
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()
            last, local_vids = _print_hub(show_banner=True)
            continue
        if head == "ls":
            target_dir = Path.cwd()
            if len(tokens) > 1:
                from aniterm.sources import normalize_local_path

                raw_ls = normalize_local_path(tokens[1])
                if len(tokens) > 2 and not Path(raw_ls).expanduser().exists():
                    raw_ls = normalize_local_path(" ".join(tokens[1:]))
                cand_dir = Path(raw_ls).expanduser()
                if not cand_dir.is_dir():
                    safe_print(
                        format_error(
                            f"ls: not a directory: {cand_dir}",
                            "Pass an existing folder path or run `ls` for the current directory.",
                            color_mode=color_mode,
                        ),
                        file=sys.stderr,
                    )
                    continue
                target_dir = cand_dir.resolve()
            listed_vids = _scan_dir(target_dir)
            if target_dir == Path.cwd():
                local_vids = listed_vids
            try:
                dirs = sorted(p for p in target_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
            except OSError:
                dirs = []
            parts = []
            if listed_vids:
                parts.append(f"{len(listed_vids)} video{'s' if len(listed_vids) != 1 else ''}")
            if dirs:
                parts.append(f"{len(dirs)} folder{'s' if len(dirs) != 1 else ''}")
            sep_str = " · " if st.unicode else " - "
            safe_print(section_header(str(target_dir), sep_str.join(parts) if parts else "empty", style=st))
            if dirs:
                shown_dirs = dirs[:12]
                dir_line = "  ".join(st.cyan(d.name + "/") for d in shown_dirs)
                extra = f"  {st.dim(f'+{len(dirs) - len(shown_dirs)} more')}" if len(dirs) > len(shown_dirs) else ""
                safe_print(f"  {dir_line}{extra}")
            if listed_vids:
                shown_vids = listed_vids[:20]
                name_w = min(56, max(len(vp.name) for vp in shown_vids))
                badge_w = max(3, len(f"[{len(shown_vids)}]"))
                for idx, vp in enumerate(shown_vids, start=1):
                    raw_badge = f"[{idx}]"
                    badge = (
                        st.accent(f"{raw_badge:<{badge_w}}")
                        if target_dir == Path.cwd()
                        else f"{st.dot()}{' ' * (badge_w - 1)}"
                    )
                    sz = _safe_size(vp)
                    pad_name = vp.name if len(vp.name) > name_w else f"{vp.name:<{name_w}}"
                    safe_print(f"  {badge} {pad_name}  {st.dim(f'{sz:>9}')}")
                if len(listed_vids) > len(shown_vids):
                    safe_print(f"  {st.dot()} {st.dim(f'+{len(listed_vids) - len(shown_vids)} more videos')}")
            else:
                safe_print(f"  {st.dot()} {st.dim('No video files in this folder (`cd <dir>` to switch, or `d` for demo)')}")
            continue
        if head == "cd":
            if len(tokens) > 1:
                from aniterm.sources import normalize_local_path

                raw_dir = normalize_local_path(tokens[1])
                if len(tokens) > 2 and not Path(raw_dir).expanduser().exists():
                    raw_dir = normalize_local_path(" ".join(tokens[1:]))
                target = Path(raw_dir).expanduser()
            else:
                target = Path.home()
            try:
                os.chdir(target)
                last, local_vids = _print_hub(show_banner=False)
            except OSError as exc:
                safe_print(
                    format_error(f"cd: {exc}", "Check the folder path and try again.", color_mode=color_mode),
                    file=sys.stderr,
                )
            continue

        # Normalize case for known subcommands/aliases and handle single-token quick picks (c, resume, d, f, 1..N).
        run_argv = tokens
        if head in SUBCOMMANDS or head in SUBCOMMAND_ALIASES:
            run_argv = [head, *tokens[1:]]
        elif (
            (head == "c" and (len(tokens) == 1 or (tokens[1].startswith("-") and not Path(tokens[0]).exists())))
            or (head == "resume" and not (len(tokens) == 1 and Path(tokens[0]).is_file()))
        ):
            has_explicit_target = any(not t.startswith("-") for t in tokens[1:])
            if not has_explicit_target:
                last = get_resume_entry()
                if not last:
                    safe_print(f"  {st.dot()} No watch history to resume yet — play a video or type {st.bold('d')} for the demo.")
                    continue
            run_argv = ["play", "-c", *tokens[1:]]
        elif head == "d" and (len(tokens) == 1 or (tokens[1].startswith("-") and not Path(tokens[0]).exists())):
            run_argv = ["demo", *tokens[1:]]
        elif len(tokens) == 1:
            if head == "f":
                if not local_vids:
                    safe_print(
                        f"  {st.dot()} No video files in this folder (`cd <dir>` to switch, or type {st.bold('d')} for the demo)."
                    )
                    continue
                run_argv = ["play", str(local_vids[0])]
            elif head.isdigit() and not Path(tokens[0]).exists():
                pick = int(head)
                if 1 <= pick <= len(local_vids):
                    run_argv = ["play", str(local_vids[pick - 1])]
                else:
                    safe_print(f"  {st.warn()} No item [{pick}] in current folder (found {len(local_vids)} video(s)).")
                    continue

        if any(t in ("-h", "--help") for t in run_argv):
            is_playback = False
        else:
            is_playback = (
                run_argv[0] in ("play", "demo", "-c", "--continue")
                or (
                    run_argv[0] not in SUBCOMMANDS
                    and run_argv[0] not in SUBCOMMAND_ALIASES
                    and any(t not in TOP_FLAGS for t in run_argv)
                )
            )
        is_update_cmd = (
            run_argv[0] in ("update", "upgrade")
            and not any(t in ("--check", "--dry-run", "--json", "-h", "--help") for t in run_argv[1:])
        )
        pre_disk_ver = _installed_disk_version() if is_update_cmd else None
        cmd_rc = None
        try:
            cmd_rc = main(run_argv)
        except SystemExit as exc:
            # Subcommands like `--help` or bad flags call sys.exit(); keep the interactive hub alive!
            if isinstance(exc.code, int):
                cmd_rc = exc.code
            elif isinstance(exc.code, str) and exc.code.strip():
                safe_print(
                    format_error(exc.code.strip(), "Type `?` for help or `doctor` to diagnose.", color_mode=color_mode),
                    file=sys.stderr,
                )
        except KeyboardInterrupt:
            print()
        except Exception as exc:
            safe_print(
                format_error(str(exc), "Type `?` for help or `doctor` to diagnose.", color_mode=color_mode),
                file=sys.stderr,
            )

        if is_update_cmd and cmd_rc == 0:
            disk_ver = _installed_disk_version()
            upgraded_on_disk = bool(
                disk_ver
                and (disk_ver != pre_disk_ver if pre_disk_ver else disk_ver != version)
            )
            if upgraded_on_disk:
                if os.name != "nt" and sys.platform != "win32":
                    safe_print(f"  {st.ok()} [aniterm] Reloading {st.bold(f'v{disk_ver}')} ...", flush=True)
                    sibling = Path(sys.executable).parent / "aniterm"
                    try:
                        if sibling.is_file() and os.access(sibling, os.X_OK):
                            os.execv(str(sibling), [str(sibling)])
                        else:
                            os.execv(sys.executable, [sys.executable, "-m", "aniterm.cli"])
                    except OSError:
                        hub_upgraded = True
                        safe_print(
                            f"  {st.ok()} Upgraded to {st.bold(f'v{disk_ver}')} — restart `aniterm` to load the new version."
                        )
                else:
                    hub_upgraded = True
                    safe_print(
                        f"  {st.ok()} Upgraded to {st.bold(f'v{disk_ver}')} — restart `aniterm` to load the new version."
                    )

        if is_playback:
            print()
            last, local_vids = _print_hub(show_banner=False)
        else:
            last = get_resume_entry()
            local_vids = _scan_dir()


def _build_play_parser(cfg=None):
    import argparse

    if cfg is None:
        from aniterm.config import load_config
        cfg = load_config()
    p = argparse.ArgumentParser(
        prog="aniterm play",
        description=(
            "Play videos, folders, playlists, YouTube/web URLs, or stdin in pure UTF-8 text.\n\n"
            "Live playback keys:\n"
            "  Space / p       Pause or resume            .         Step +1 frame (paused)\n"
            "  Left / Right    Seek -/+5s (Shift: -/+1s)  Up / Down Seek +/-60s\n"
            "  m               Mute / unmute audio        9 / 0     Volume -/+5%\n"
            "  #               Cycle audio track          v / j     Toggle / cycle subtitles\n"
            "  k / K           Keep-bias steady dial      + / -     A/V sync offset +/-25ms\n"
            "  < / >           Prev / next playlist item  l         Toggle loop\n"
            "  A               Split-screen A/B compare   S         Save frame snapshot\n"
            "  i               Toggle live stats HUD      ?         Keybind help modal\n"
            "  q / Esc         Quit cleanly"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("videos", nargs="*", type=str, help="Video file(s), folder(s), .m3u playlist, URL, webcam, or `-` (stdin)")
    p.add_argument(
        "--net", type=str, default=cfg.get("net", DEFAULT_PRESET),
        help=f"Checkpoint path (.safetensors/.pt) or preset {MODEL_PRESETS} (default: {DEFAULT_PRESET})",
    )
    p.add_argument(
        "--preset", choices=tuple(PRESETS.keys()), default=None,
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--glyphs", choices=GLYPH_TIER_NAMES, default="auto",
        help=argparse.SUPPRESS,
    )
    p.add_argument("-c", "--continue", dest="resume", action="store_true", help="Resume last watched video from saved timestamp")
    p.add_argument("-s", "--start", type=float, default=None, help="Start offset in seconds")
    p.add_argument("-d", "--duration", type=float, default=None, help="Stop after N seconds of playback")
    p.add_argument("-a", "--audio", action=argparse.BooleanOptionalAction, default=cfg.get("audio", True),
                   help="Play soundtrack (default: ON; use --no-audio to mute)")
    p.add_argument("--volume", type=int, default=int(cfg.get("volume", 100)), help="Initial audio volume 0-150%% (default: 100)")
    p.add_argument("--tolerance", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--perceptual", action=argparse.BooleanOptionalAction, default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--av-offset", type=float, default=float(cfg.get("av_offset", 0.0)), help="Audio/video offset in ms")
    p.add_argument("--sync-shown", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--compile", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--keep-bias", type=float, default=None, help="Additive temporal keep bonus (0-10)")
    p.add_argument("--lam", type=float, default=float(cfg.get("lam", 0.0)), help="FiLM rate-distortion lambda")
    p.add_argument("--hud", action=argparse.BooleanOptionalAction, default=bool(cfg.get("hud", False)), help="Start with live stats HUD visible (--no-hud to override config)")
    p.add_argument("--mouse", action=argparse.BooleanOptionalAction, default=bool(cfg.get("mouse", False)), help="Enable SGR mouse click-to-scrub & wheel seek (--no-mouse to override config)")
    p.add_argument("--loop", action="store_true", help="Loop video / playlist continuously")
    p.add_argument("--shuffle", action="store_true", help="Shuffle playlist order")
    p.add_argument("--sub-file", type=str, default=None, help="External subtitle file or URL (.srt/.ass/.vtt)")
    p.add_argument("--audio-file", type=str, default=None, help="External audio stream file or URL")
    p.add_argument("--no-subs", action="store_true", help="Disable subtitle display")
    p.add_argument("--sub-burn", action="store_true", help="Burn bitmap Blu-ray/DVD subtitles into video frames")
    p.add_argument("--header", action="append", default=[], help="Repeatable HTTP header (`Key: Value`)")
    p.add_argument("--referrer", type=str, default=None, help="HTTP Referer header (ani-cli / mpv compatible)")
    p.add_argument("--user-agent", type=str, default=None, help="HTTP User-Agent header")
    p.add_argument("--title", type=str, default=None, help="Override HUD display title")
    p.add_argument("--cookies-from-browser", type=str, default=cfg.get("cookies_from_browser", None),
                   help="Browser name for yt-dlp cookies (e.g. chrome, firefox)")
    p.add_argument("--max-height", type=int, default=max(1080, int(cfg.get("max_height", 1080))), help=argparse.SUPPRESS)
    p.add_argument("--direct", action="store_true", help="Pass URL directly to ffmpeg without yt-dlp")
    p.add_argument("--live", action="store_true", help="Live stream mode (low-latency frame drop, no seek)")
    p.add_argument("--fps", type=float, default=None, help="Override FPS for stdin / live streams")
    p.add_argument("--aspect", type=float, default=None, help="Override aspect ratio for stdin / live streams")
    p.add_argument("--stats", type=str, default=None, help="Save end-of-run JSON report to FILE")
    p.add_argument("--json", dest="json_stats", action="store_true", help="Print full end-of-run JSON metrics to stderr")
    p.add_argument("--offline", action="store_true", help="Fail instead of downloading missing release weights")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress end-of-run summary and download chatter")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto", help="CLI diagnostic colour mode")
    p.add_argument("--debug", action="store_true", help="Show full Python tracebacks on errors")
    return p


def _cmd_play(rest):
    import difflib
    from pathlib import Path
    import random
    import threading
    from aniterm.config import _is_placeholder_title, get_resume_entry, load_config
    from aniterm.ui import format_error

    cfg = load_config()
    parser = _build_play_parser(cfg)
    args = parser.parse_args(rest)
    _apply_color_mode(args.color)

    # Always-Cinema-Quality defaults: ignore quality-downgrading config.toml presets/tolerances
    # while still honoring explicit CLI flags passed by scripts/tests.
    explicit_preset = args.preset is not None
    active_preset = args.preset or "balanced"
    p_vals = PRESETS.get(active_preset, PRESETS["balanced"])
    if args.tolerance is None:
        args.tolerance = p_vals["tolerance"]
    if args.perceptual is None:
        args.perceptual = p_vals["perceptual"]
    if args.keep_bias is None:
        args.keep_bias = p_vals["keep_bias"] if explicit_preset else cfg.get("keep_bias", p_vals["keep_bias"])

    raw_inputs = list(args.videos)
    if args.resume and not raw_inputs:
        entry = get_resume_entry()
        if not entry:
            print(format_error("No watch history to resume.", "Play a video first: `aniterm video.mp4`", color_mode=args.color), file=sys.stderr)
            return 1
        raw_inputs = [entry["source"]]
        if args.start is None:
            args.start = float(entry.get("pos_s", 0.0))
        if not args.title and not _is_placeholder_title(entry.get("title")):
            args.title = str(entry["title"])

    if not raw_inputs:
        print(format_error("Missing video input.", "Pass a file, folder, URL, `-`, or run `aniterm demo`.", color_mode=args.color), file=sys.stderr)
        return 2

    # Normalize local paths (Windows drive/UNC, file:// URIs, PowerShell paste) before typo/exists checks.
    from aniterm.sources import (
        expand_inputs,
        is_capture,
        is_url,
        normalize_local_path,
        parse_header_list,
        resolve_source,
    )

    raw_inputs = [normalize_local_path(x) for x in raw_inputs]
    if args.sub_file:
        args.sub_file = normalize_local_path(args.sub_file) or None
    if args.audio_file:
        args.audio_file = normalize_local_path(args.audio_file) or None
    if args.stats:
        args.stats = Path(normalize_local_path(args.stats))

    # Validate ALL inputs BEFORE opening Cinema Mode so typos (`delete aniterm`) or bad paths fail immediately.
    for idx_tok, tok in enumerate(raw_inputs):
        if (
            tok not in ("-", "pipe:0")
            and not is_url(tok)
            and not is_capture(tok)
            and not Path(tok).expanduser().exists()
            and not any(c in tok for c in "*?[")
        ):
            if idx_tok == 0:
                guess = difflib.get_close_matches(
                    tok, (*SUBCOMMANDS, *SUBCOMMAND_ALIASES, "resume", "version"), n=1, cutoff=0.6
                )
                if guess:
                    print(
                        format_error(
                            f"Unknown command or missing file: {tok}",
                            f"Did you mean `aniterm {guess[0]}`? (Or pass `./{tok}` for a local file.)",
                            color_mode=args.color,
                        ),
                        file=sys.stderr,
                    )
                    return 2
            print(
                format_error(
                    f"Video file not found: {tok}",
                    "Check the path, pass a URL, or run `aniterm demo` without any local files.",
                    color_mode=args.color,
                ),
                file=sys.stderr,
            )
            return 1

    try:
        playlist = expand_inputs(raw_inputs)
    except FileNotFoundError as exc:
        print(format_error(str(exc), "Check the path or run `aniterm demo`.", color_mode=args.color), file=sys.stderr)
        return 1
    if not playlist:
        print(
            format_error(
                "No playable video inputs found.",
                "Check the playlist/path, pass a URL, or run `aniterm demo`.",
                color_mode=args.color,
            ),
            file=sys.stderr,
        )
        return 1
    if args.shuffle and len(playlist) > 1:
        random.shuffle(playlist)

    # Always enforce full 288x81 / Cascadia Mono 6pt Cinema Quality on interactive playback.
    from aniterm.cinema import enforce_cinema_quality

    cinema_rc = enforce_cinema_quality(["play", *rest], color_mode=args.color)
    if cinema_rc is not None:
        return cinema_rc

    headers = parse_header_list(args.header, referrer=args.referrer, user_agent=args.user_agent)

    # Overlap source resolution + ffprobe for item 0 with importing PyTorch/CUDA player (~120 ms+ saved).
    import shutil
    import subprocess
    from aniterm.subtitles import StreamTrack, probe_media_info

    def _prepare_item(spec):
        src = resolve_source(
            spec,
            headers=headers,
            title=args.title,
            audio_url=args.audio_file,
            sub_url=args.sub_file,
            direct=args.direct,
            live=args.live,
            max_height=args.max_height,
            cookies_from_browser=args.cookies_from_browser,
            fps_override=args.fps,
            aspect_override=args.aspect,
            quiet=args.quiet,
        )
        if is_url(spec) and not getattr(src, "original_url", None):
            try:
                src.original_url = spec
            except AttributeError:
                pass
        info = {}
        src_dur = getattr(src, "duration", None)
        if src.is_stdin or src.is_live:
            fps = src.fps_override or 24.0
            aspect = src.aspect_override or (16.0 / 9.0)
        elif is_url(src.video_url) and src.fps_override and src.aspect_override and src_dur is not None:
            fps = float(src.fps_override)
            aspect = float(src.aspect_override)
            info = {
                "fps": fps,
                "aspect": aspect,
                "duration": float(src_dur),
                "audio_tracks": [] if src.audio_url else [StreamTrack("audio", 0, "auto")],
                "subtitle_tracks": [],
            }
        else:
            info = probe_media_info(src.video_url, headers=src.headers, input_args=src.input_args)
            fps, aspect = info["fps"], info["aspect"]
        return src, info, fps, aspect

    prefetched = {}

    def _prefetch_first():
        try:
            prefetched["ok"] = _prepare_item(playlist[0])
        except Exception as exc:
            prefetched["err"] = exc

    t_pre = threading.Thread(target=_prefetch_first, name="aniterm-probe", daemon=True)
    t_pre.start()
    from aniterm import play as play_mod
    t_pre.join()

    idx = 0
    while 0 <= idx < len(playlist):
        spec = playlist[idx]
        try:
            if idx == 0 and prefetched:
                if "err" in prefetched:
                    err = prefetched.pop("err")
                    raise err
                src, info, fps, aspect = prefetched.pop("ok")
            else:
                src, info, fps, aspect = _prepare_item(spec)
        except FileNotFoundError as exc:
            if getattr(exc, "filename", None) in ("ffprobe", "ffmpeg") or shutil.which("ffprobe") is None:
                print(
                    format_error(
                        "ffprobe not found on PATH",
                        "Install ffmpeg (`sudo apt install ffmpeg`, `brew install ffmpeg`, or `winget install Gyan.FFmpeg`) and re-run `aniterm doctor`.",
                        color_mode=args.color,
                    ),
                    file=sys.stderr,
                )
            else:
                print(
                    format_error(
                        str(exc) or f"File not found: {spec}",
                        "Check that the video path exists and is readable.",
                        color_mode=args.color,
                    ),
                    file=sys.stderr,
                )
            return 1
        except (subprocess.CalledProcessError, ValueError) as err:
            msg = (getattr(err, "stderr", "") or "").strip() or str(err)
            print(format_error(f"Cannot read {spec}: {msg}", "Check that the source is a valid video.", color_mode=args.color), file=sys.stderr)
            return 1
        except Exception as exc:
            if args.debug:
                raise
            print(format_error(str(exc), "Check URL/path or run `aniterm doctor`.", color_mode=args.color), file=sys.stderr)
            return 1

        # Optional per-file / per-URL resume when `-c` is combined with an explicit input
        start_s = args.start
        if args.resume:
            canonical_src = getattr(src, "original_url", None) or spec
            ent = get_resume_entry(canonical_src) or get_resume_entry(src.video_url)
            if start_s is None:
                start_s = float(ent["pos_s"]) if ent else 0.0
            if ent and not _is_placeholder_title(ent.get("title")) and not args.title:
                src.title = str(ent["title"])
        elif start_s is None:
            start_s = 0.0

        size = shutil.get_terminal_size((120, 36))
        rows, cols, top, left = play_mod.fit_grid(size.columns, size.lines, aspect)
        if rows < play_mod.MIN_ROWS or cols < 1:
            print(
                format_error(
                    f"Terminal is too small ({size.columns}x{size.lines}; need >= {play_mod.MIN_ROWS} rows)",
                    "Maximize your terminal or decrease font size (6 pt gives crisp ~288x81 anime line art).",
                    color_mode=args.color,
                ),
                file=sys.stderr,
            )
            return 1
        if top + rows >= 1000 or left + cols >= 1000:
            rows = min(rows, 999 - top)
            cols = min(cols, 999 - left)

        playlist_loop = bool(args.loop)
        args.video = Path(src.video_url) if not is_url(src.video_url) else src.video_url
        args.start = start_s
        # On multi-file playlists, let the outer loop handle playlist wrap instead of looping item 0 forever.
        args.loop = playlist_loop and (len(playlist) == 1)
        try:
            report = play_mod.play(args, rows, cols, top, left, fps, aspect=aspect, source=src, media_info=info)
        except Exception as err:
            if args.debug:
                raise
            print(format_error(f"Playback failed: {err}", "Run `aniterm doctor` to diagnose GPU, ffmpeg, and fonts.", color_mode=args.color), file=sys.stderr)
            return 1
        args.loop = playlist_loop

        nav = report.get("nav")
        args.start = None  # reset explicit start for subsequent playlist items
        if report.get("user_quit") and nav is None:
            break
        if nav == "next":
            idx = (idx + 1) % len(playlist) if playlist_loop else (idx + 1)
        elif nav == "prev":
            idx = max(0, idx - 1)
        else:
            if idx + 1 < len(playlist):
                idx += 1
            elif playlist_loop and len(playlist) > 1:
                idx = 0
            else:
                break
    return 0


def _cmd_demo(rest):
    import argparse

    p = argparse.ArgumentParser(prog="aniterm demo", description='Stream the official JJK S2 OP ("SPECIALZ") in full Cinema Mode (cached after first run).')
    p.add_argument("--net", type=str, default=DEFAULT_PRESET, help=f"Model preset or path (default: {DEFAULT_PRESET})")
    p.add_argument("--glyphs", choices=GLYPH_TIER_NAMES, default="auto", help=argparse.SUPPRESS)
    p.add_argument("-d", "--duration", type=float, default=None, help="Limit demo duration in seconds (default: full OP)")
    p.add_argument("--fps", type=float, default=24.0, help=argparse.SUPPRESS)
    p.add_argument("--tolerance", type=int, default=2, help=argparse.SUPPRESS)
    p.add_argument("--perceptual", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    p.add_argument("--keep-bias", type=float, default=0.0, help="Temporal steadiness bonus")
    p.add_argument("--cookies-from-browser", type=str, default=None, help="Pass browser cookies to yt-dlp if YouTube rate-limits (e.g. chrome, firefox)")
    p.add_argument("--synthetic", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--offline", action="store_true", help="Fail instead of downloading missing release weights")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)

    from aniterm.cinema import enforce_cinema_quality

    cinema_rc = enforce_cinema_quality(["demo", *rest], color_mode=args.color)
    if cinema_rc is not None:
        return cinema_rc

    from aniterm.demo import run_demo
    from aniterm.ui import format_error, safe_print

    try:
        return run_demo(
            net_spec=args.net, duration=args.duration, fps=args.fps, tolerance=args.tolerance,
            perceptual=args.perceptual, keep_bias=args.keep_bias, offline=args.offline,
            glyph_tier=args.glyphs, synthetic=args.synthetic,
            cookies_from_browser=args.cookies_from_browser,
        )
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        safe_print(
            format_error(
                f"Demo failed: {exc}",
                "Run `aniterm demo --synthetic` for offline mode, or `aniterm doctor` to diagnose.",
                color_mode=args.color,
            ),
            file=sys.stderr,
        )
        return 1


def _cmd_export(rest):
    import argparse
    from pathlib import Path
    from aniterm.ui import Style, format_bytes, format_error, kv_row, safe_print, use_color

    p = argparse.ArgumentParser(prog="aniterm export", description="Export crisp shareable MP4, GIF, asciinema .cast, or PNG clips.")
    p.add_argument("source", type=str, help="Local video file or URL")
    p.add_argument("-o", "--output", type=str, required=True, help="Output path (.mp4, .webm, .gif, .cast, .png, .ans, or .sh preview)")
    p.add_argument("-s", "--start", type=float, default=0.0, help="Start offset in seconds")
    p.add_argument("-d", "--duration", type=float, default=8.0, help="Clip duration in seconds (default: 8)")
    p.add_argument("--cols", type=int, default=None, help="Terminal grid columns (default: 240 for MP4/PNG/.cast, 120 for GIF/.sh)")
    p.add_argument("--rows", type=int, default=None, help="Terminal grid rows (auto from aspect if omitted)")
    p.add_argument("--net", type=str, default=DEFAULT_PRESET, help=f"Model preset or path (default: {DEFAULT_PRESET})")
    p.add_argument("--glyphs", choices=GLYPH_TIER_NAMES, default=None, help=argparse.SUPPRESS)
    p.add_argument("--keep-bias", type=float, default=0.0, help="Temporal steadiness bonus")
    p.add_argument("--split", action="store_true", help="Side-by-side Source | aniterm comparison")
    p.add_argument("--no-audio", action="store_true", help="Omit audio track from MP4/WebM export")
    p.add_argument("--preview-stream", action="store_true", help="Generate zero-install self-playing bash/ANSI preview script")
    p.add_argument("--offline", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)

    from aniterm.sources import normalize_local_path

    args.source = normalize_local_path(args.source)
    args.output = Path(normalize_local_path(args.output))

    from aniterm.export import build_zero_install_preview_script, export_clip

    st = Style(use_color(args.color, sys.stdout), stream=sys.stdout)
    sep = f" {st.sep()} "
    split_supported_exts = (".png", ".mp4", ".webm", ".gif")
    try:
        out_ext = args.output.suffix.lower()
        split_effective = bool(args.split and not args.preview_stream and out_ext in split_supported_exts)
        if args.split and not split_effective:
            st_err = Style(use_color(args.color, sys.stderr), stream=sys.stderr)
            safe_print(
                f"{st_err.warn()} `--split` is only supported for {', '.join(split_supported_exts)}; exporting single view.",
                file=sys.stderr,
            )
        if args.preview_stream or out_ext == ".sh":
            preview_tier = "octants" if args.glyphs in (None, "auto") else args.glyphs
            cols_sh = 120 if args.cols is None else args.cols
            res = build_zero_install_preview_script(
                args.source, args.output, start=args.start, duration=args.duration,
                cols=cols_sh, rows=args.rows, net_spec=args.net,
                glyph_tier=preview_tier, offline=args.offline,
            )
            sz_s = format_bytes(res["size_bytes"])
            n_f = int(res["frames"])
            safe_print(f"{st.ok()} {st.bold('Exported preview')}  {res['output']}")
            safe_print(kv_row("Details", sep.join([f"{n_f} frame{'s' if n_f != 1 else ''}", preview_tier, sz_s]), width=8, style=st))
        else:
            clip_tier = "full" if args.glyphs is None else args.glyphs
            cols_clip = (120 if out_ext == ".gif" else 240) if args.cols is None else args.cols
            res = export_clip(
                args.source, args.output, start=args.start, duration=args.duration,
                cols=cols_clip, rows=args.rows, net_spec=args.net,
                glyph_tier=clip_tier, keep_bias=args.keep_bias,
                split=split_effective, include_audio=not args.no_audio, offline=args.offline,
                quiet=args.quiet,
            )
            n_f = int(res["frames"])
            meta_parts = [f"{n_f} frame{'s' if n_f != 1 else ''}", res["grid"], res["glyph_tier"]]
            if res.get("size_bytes"):
                meta_parts.append(format_bytes(res["size_bytes"]))
            if split_effective:
                meta_parts.append("split A/B")
            safe_print(f"{st.ok()} {st.bold('Exported')}  {res['output']}")
            safe_print(kv_row("Details", sep.join(meta_parts), width=8, style=st))
        return 0
    except Exception as exc:
        safe_print(
            format_error(f"Export failed: {exc}", "Verify ffmpeg is installed and the input is valid.", color_mode=args.color),
            file=sys.stderr,
        )
        return 1


def _cmd_history(rest):
    import argparse
    import json
    from aniterm.config import history_path, load_history
    from aniterm.ui import Style, format_duration, safe_print, section_header, use_color

    p = argparse.ArgumentParser(prog="aniterm history", description="Show watch-later history.")
    p.add_argument("--clear", action="store_true", help="Clear saved watch history")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON watch history")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)

    st = Style(use_color(args.color, sys.stdout), stream=sys.stdout)
    if args.clear:
        history_path().unlink(missing_ok=True)
        if args.json:
            safe_print(json.dumps({"cleared": True, "entries": []}, indent=2))
        else:
            safe_print(f"{st.ok()} Cleared watch history.")
        return 0

    entries = load_history()
    if args.json:
        safe_print(json.dumps({"count": len(entries), "entries": entries}, indent=2))
        return 0

    if not entries:
        safe_print(section_header("Watch History", "empty", style=st))
        safe_print(f"  {st.dot()} No watch history yet.")
        safe_print(f"  {st.dim('Play a video and quit mid-way to save your spot (`aniterm -c` resumes).')}")
        return 0

    shown = entries[:15]
    sub = f"{len(entries)} saved" if len(entries) <= 15 else f"showing 15 of {len(entries)}"
    safe_print(section_header("Watch History", sub, style=st))
    for i, e in enumerate(shown, start=1):
        title = str(e.get("title") or e["source"])
        pos_s = float(e.get("pos_s", 0.0) or 0.0)
        dur_s = float(e.get("duration_s") or 0.0)
        if dur_s > 0:
            pct = min(100, max(0, int(round(100.0 * pos_s / dur_s))))
            ts = f"{format_duration(pos_s)} / {format_duration(dur_s)} ({pct}%)"
        else:
            ts = format_duration(pos_s)
        idx_s = st.accent(f"{i:2d}.")
        safe_print(f"  {idx_s} {st.bold(title)}  {st.dim(ts)}")
        src_s = str(e.get("source", ""))
        if src_s and src_s != title:
            safe_print(f"      {st.dim(src_s)}")
    print()
    safe_print(f"  {st.dim('Resume latest:')} {st.bold('aniterm -c')}  {st.sep()}  {st.dim('Clear:')} aniterm history --clear")
    return 0


def _cmd_doctor(rest):
    import argparse

    p = argparse.ArgumentParser(prog="aniterm doctor", description="Verify GPU, C/CUDA libs, ffmpeg, truecolor, and Unicode-16 font.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON diagnostics (CI / bug reports)")
    p.add_argument("--no-swatch", action="store_true", help="Skip visual truecolor & Unicode-16 swatch card")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)

    from aniterm.doctor import run_doctor

    return run_doctor(version=get_version(), as_json=args.json, show_swatch=not args.no_swatch, color_mode=args.color)


def _cmd_setup(rest):
    import argparse

    p = argparse.ArgumentParser(prog="aniterm setup", description="Print or install a safe Windows Terminal Cascadia Mono profile fragment.")
    p.add_argument("--apply", action="store_true", help="Atomically install WT JSON Fragment into %%LOCALAPPDATA%% (never touches settings.json)")
    p.add_argument("--vq1024", action="store_true", help="Configure font fallback for optional AnitermVQ1024.ttf")
    default_distro = None if sys.platform == "win32" else os.environ.get("WSL_DISTRO_NAME", "Ubuntu")
    p.add_argument("--distro", type=str, default=default_distro, help="WSL distro name for WT commandline (WSL only)")
    p.add_argument("--font-size", type=int, default=6, help="Terminal font size in pt (default: 6 -> ~288x81)")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args(rest)
    _apply_color_mode(args.color)

    from aniterm.setup_wt import run_setup

    return run_setup(
        apply=args.apply,
        vq1024=args.vq1024,
        distro=args.distro,
        font_size=args.font_size,
        color_mode=args.color,
    )


def _cmd_weights(rest):
    from aniterm.weights import main as weights_main

    return int(weights_main(rest) or 0)


def _cmd_bench(rest):
    from aniterm.bench import main as bench_main
    from aniterm.ui import format_error

    try:
        bench_main(rest)
    except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
        print(format_error(str(exc), "Run `aniterm bench --help` or `aniterm doctor` for diagnostics."), file=sys.stderr)
        return 1
    return 0


def _cmd_update(rest):
    from aniterm.update import main as update_main

    return int(update_main(rest) or 0)


def _cmd_completions(rest):
    import argparse

    p = argparse.ArgumentParser(prog="aniterm completions", description="Generate static shell completion script.")
    p.add_argument("shell", choices=("bash", "zsh", "fish", "powershell"), help="Target shell")
    args = p.parse_args(rest)
    sys.stdout.write(completion_script(args.shell))
    return 0


def main(argv=None):
    if sys.platform == "darwin":
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    raw = sys.argv[1:] if argv is None else list(argv)
    norm = normalize_argv(raw)
    version = get_version()

    if not norm:
        if sys.stdin.isatty() and sys.stdout.isatty():
            return _interactive_launcher(version)
        _print_root_help(version, interactive_welcome=False)
        return 0

    head, rest = norm[0], norm[1:]
    if head in ("-h", "--help"):
        _print_root_help(version, interactive_welcome=False)
        return 0
    if head in ("-V", "--version"):
        print(f"aniterm {version}")
        return 0

    handlers = {
        "play": _cmd_play,
        "demo": _cmd_demo,
        "export": _cmd_export,
        "history": _cmd_history,
        "doctor": _cmd_doctor,
        "setup": _cmd_setup,
        "weights": _cmd_weights,
        "bench": _cmd_bench,
        "update": _cmd_update,
        "upgrade": _cmd_update,
        "completions": _cmd_completions,
    }
    fn = handlers.get(head)
    if fn is None:
        _print_root_help(version, interactive_welcome=False)
        return 2
    return fn(rest)


def main_mpv(argv=None):
    """Drop-in `mpv`-named entry point (`aniterm-mpv`) for `ANI_CLI_PLAYER=aniterm-mpv ANI_CLI_NO_DETACH=1 ani-cli`."""
    from aniterm.sources import translate_mpv_args

    raw = sys.argv[1:] if argv is None else list(argv)
    if any(t in ("-V", "--version") for t in raw):
        print(f"aniterm {get_version()}")
        return 0
    translated = translate_mpv_args(raw)
    if any(t in ("-h", "--help") for t in translated) or "--direct" in translated:
        return main(["play", *translated])
    return main(["play", "--direct", *translated])


if __name__ == "__main__":
    raise SystemExit(main())
