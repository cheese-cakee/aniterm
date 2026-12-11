#!/usr/bin/env sh
# One-command smart installer for aniterm (Linux / WSL2 / macOS).
# Skips anything already present on your system (ffmpeg, uv, existing PyTorch env).
set -eu

PKG="${ANITERM_PKG:-aniterm-cli}"

info() { printf '\033[1;36m[aniterm]\033[0m %s\n' "$1"; }
ok()   { printf '\033[1;32m[ok]\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$1"; }

case "$(uname -s 2>/dev/null || echo unknown)" in
    MINGW*|MSYS*|CYGWIN*)
        warn "Git Bash / MSYS detected. Install on Windows via WSL2 (recommended) or PowerShell:"
        printf '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"\n'
        printf '  uv tool install --torch-backend=auto %s\n' "$PKG"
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
if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
    ok "ffmpeg & ffprobe already installed (skipping)"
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
fi

# 2. Reuse active venv/conda Python if PyTorch is ALREADY installed there (avoids re-downloading ~2 GB)
ACTIVE_PY=""
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    ACTIVE_PY="$VIRTUAL_ENV/bin/python"
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
    ACTIVE_PY="$CONDA_PREFIX/bin/python"
fi

if [ -n "$ACTIVE_PY" ] && "$ACTIVE_PY" -c "import sys, torch; assert sys.version_info >= (3, 12)" >/dev/null 2>&1; then
    ok "Reusing PyTorch already installed in active environment ($ACTIVE_PY)"
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$ACTIVE_PY" --upgrade-package "$PKG" "$PKG"
    else
        "$ACTIVE_PY" -m pip install --upgrade --upgrade-strategy only-if-needed "$PKG"
    fi
else
    # 3. Ensure uv is installed (skip if already present; uv hardlinks cached wheels globally)
    if command -v uv >/dev/null 2>&1; then
        ok "uv already installed (skipping)"
    else
        info "Installing uv..."
        fetch_stdout https://astral.sh/uv/install.sh | sh
        PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        export PATH
    fi

    info "Installing $PKG (auto-selecting CUDA / MPS / CPU PyTorch; reusing uv cache)..."
    UV_TORCH_BACKEND=auto uv tool install --upgrade "$PKG"
    uv tool update-shell >/dev/null 2>&1 || true
fi

ok "aniterm is ready!"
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
printf '    aniterm doctor     # check GPU, CUDA kernels, font tier & audio\n'
printf '    aniterm demo       # play JJK S2 OP ("SPECIALZ") in your terminal\n'
if grep -qi microsoft /proc/version 2>/dev/null; then
    printf '    aniterm setup --apply   # optional: crisp Windows Terminal profile\n'
fi
printf '\n'
