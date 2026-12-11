#!/usr/bin/env sh
# One-command installer for aniterm (Linux / WSL2 / macOS).
# Zero PyTorch, zero NumPy (~4.5 MB total install in ~2 seconds).
# Skips ffmpeg and uv if already present on your system.
set -eu

PKG="${ANITERM_PKG:-aniterm-cli}"

info() { printf '\033[1;36m[aniterm]\033[0m %s\n' "$1"; }
ok()   { printf '\033[1;32m[ok]\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$1"; }

case "$(uname -s 2>/dev/null || echo unknown)" in
    MINGW*|MSYS*|CYGWIN*)
        warn "Git Bash / MSYS detected. Install natively on Windows PowerShell (or inside WSL2):"
        printf '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"\n'
        printf '  uv tool install %s\n' "$PKG"
        exit 1
        ;;
esac

# Preserve caller's original PATH so we know whether to remind them to reload their shell
ORIG_PATH="$PATH"
for p in /opt/homebrew/bin /usr/local/bin "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    case ":$PATH:" in
        *":$p:"*) ;;
        *) [ -d "$p" ] && PATH="$p:$PATH" ;;
    esac
done
export PATH

fetch_stdout() {
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$1"
    else
        warn "Neither curl nor wget found. Please install curl and re-run."
        exit 1
    fi
}

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
        if sudo -n true 2>/dev/null || (: </dev/tty) 2>/dev/null; then
            SUDO="sudo"
        fi
    fi
fi

# 1. ffmpeg / ffprobe — skip completely if already installed
FFMPEG_OK=0
if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
    ok "ffmpeg & ffprobe already installed (skipping)"
    FFMPEG_OK=1
else
    info "ffmpeg not found — installing via system package manager..."
    if command -v brew >/dev/null 2>&1; then
        HOMEBREW_NO_AUTO_UPDATE=1 brew install ffmpeg || warn "brew install ffmpeg failed; install manually"
    elif command -v apt-get >/dev/null 2>&1 && { [ -n "$SUDO" ] || [ "$(id -u)" -eq 0 ]; }; then
        ($SUDO apt-get update -qq && $SUDO apt-get install -y --no-install-recommends ffmpeg) || warn "apt ffmpeg failed; install manually"
    elif command -v dnf >/dev/null 2>&1 && { [ -n "$SUDO" ] || [ "$(id -u)" -eq 0 ]; }; then
        ($SUDO dnf install -y ffmpeg || $SUDO dnf install -y ffmpeg-free) || warn "dnf ffmpeg failed; install manually"
    elif command -v pacman >/dev/null 2>&1 && { [ -n "$SUDO" ] || [ "$(id -u)" -eq 0 ]; }; then
        $SUDO pacman -S --needed --noconfirm ffmpeg || warn "pacman ffmpeg failed; install manually"
    else
        warn "Could not auto-install ffmpeg (no supported package manager or non-interactive sudo). Install ffmpeg/ffprobe manually."
    fi
    if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
        ok "ffmpeg & ffprobe installed"
        FFMPEG_OK=1
    fi
fi

# 2. Ensure uv is installed (skip if already present)
if command -v uv >/dev/null 2>&1; then
    ok "uv already installed (skipping)"
else
    info "Installing uv..."
    fetch_stdout https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
fi

# 3. Install aniterm-cli (~4.5 MB, zero PyTorch/NumPy)
info "Installing $PKG (~4.5 MB, zero PyTorch/NumPy)..."
uv tool install --upgrade "$PKG"
uv tool update-shell >/dev/null 2>&1 || true

if [ "$FFMPEG_OK" -eq 1 ]; then
    ok "aniterm is ready!"
else
    warn "aniterm installed, but ffmpeg/ffprobe is missing — install ffmpeg before running \`aniterm demo\` or playing video."
fi

ANITERM_BIN="$(command -v aniterm 2>/dev/null || true)"
if [ -z "$ANITERM_BIN" ]; then
    warn "Restart your shell (or run: export PATH=\"\$HOME/.local/bin:\$PATH\") so \`aniterm\` is on PATH."
else
    ANITERM_DIR="$(dirname "$ANITERM_BIN")"
    case ":$ORIG_PATH:" in
        *":$ANITERM_DIR:"*) ;;
        *) warn "Restart your shell (or run: export PATH=\"$ANITERM_DIR:\$PATH\") so \`aniterm\` is on PATH." ;;
    esac
fi

printf '\n  Next steps:\n'
if [ "$FFMPEG_OK" -eq 0 ]; then
    printf '    # Install ffmpeg/ffprobe first (required for video decoding)\n'
fi
printf '    aniterm            # open interactive hub\n'
printf '    aniterm doctor     # check native C/CUDA/Accelerate engine, fonts & audio\n'
printf '    aniterm demo       # play JJK S2 OP ("SPECIALZ") in your terminal\n'
if grep -qi microsoft /proc/version 2>/dev/null; then
    printf '    aniterm setup --apply   # optional: crisp Windows Terminal profile\n'
fi
printf '\n'
