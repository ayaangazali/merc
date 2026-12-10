#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="mlx-community/Qwen4-35B-A3B-4bit-text"
PY_VERSION="3.12"

step() { printf '\n==> %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die() { printf '\nerror: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<USAGE
merc installer

  curl -fsSL https://raw.githubusercontent.com/ayaangazali/merc/main/install.sh | bash
  curl -fsSL https://raw.githubusercontent.com/ayaangazali/merc/main/install.sh | bash -s -- --no-model

options:
  --no-model    install the software only; skip the ~31 GB model download and the chat
  -h, --help    show this help

environment:
  MERC_HOME    install location (default: ~/.merc)
  MERC_SOURCE  package to install (default: the merc-mlx git repository)

uninstall:
  rm -rf ~/.merc ~/.local/bin/merc
USAGE
}

main() {
    local no_model=0
    for arg in "$@"; do
        case "$arg" in
            --no-model) no_model=1 ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die "unknown option: $arg" ;;
        esac
    done

    local home="${MERC_HOME:-$HOME/.merc}"
    local source="${MERC_SOURCE:-merc-mlx @ git+https://github.com/ayaangazali/merc.git#subdirectory=pkg}"
    local venv="$home/venv"
    local bin="$HOME/.local/bin"
    local hf="${HF_HOME:-$home/hf}"

    step "Checking this Mac"
    [ "$(uname -s)" = Darwin ] || die "merc runs on macOS only (this is $(uname -s))."
    [ "$(/usr/sbin/sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || die "merc needs a Mac with Apple Silicon (M1 or later). Intel Macs are not supported."
    [ "$(uname -m)" = arm64 ] || die "this Terminal runs under Rosetta (x86_64). Open Terminal without 'Open using Rosetta' and run the command again."
    local macos major
    macos="$(sw_vers -productVersion)"
    major="${macos%%.*}"
    [ "$major" -ge 14 ] || die "merc needs macOS 14 (Sonoma) or later; this Mac runs macOS $macos. Update macOS in System Settings > General > Software Update."
    info "Apple Silicon, macOS $macos"

    local mem_gb=$(( $(/usr/sbin/sysctl -n hw.memsize) / 1073741824 )) lite=""
    info "${mem_gb} GB unified memory"
    if [ "$mem_gb" -lt 16 ]; then
        [ "$no_model" = 1 ] || die "merc needs a Mac with 16 GB of memory or more; this Mac has ${mem_gb} GB. Use --no-model to install the software only."
    elif [ "$mem_gb" -lt 24 ]; then
        lite="--mac-gb 16"
    elif [ "$mem_gb" -lt 32 ]; then
        lite="--mac-gb 24"
    fi
    [ -z "$lite" ] || info "Merc Lite: chats run with $lite (part of the model is read from a 17 GB file on the SSD)"

    step "Checking the Xcode Command Line Tools"
    if ! xcode-select -p >/dev/null 2>&1; then
        xcode-select --install >/dev/null 2>&1 || true
        die "the Xcode Command Line Tools are missing (needed for git and the C block reader). A system dialog should have opened; if not, run: xcode-select --install. Re-run this installer when it finishes."
    fi
    [ "$(git --version >/dev/null 2>&1; echo $?)" != 69 ] || die "the Xcode license has not been accepted, so git and the C compiler refuse to run. Run: sudo xcodebuild -license accept   then run this installer again."
    info "found at $(xcode-select -p)"

    step "Checking free disk space"
    mkdir -p "$home" "$bin"
    local free_gb need_gb=3
    free_gb=$(( $(df -k "$home" | awk 'NR==2 {print $4}') / 1048576 ))
    if [ "$no_model" = 0 ] && [ ! -d "$hf/hub/models--${MODEL_ID//\//--}" ]; then
        need_gb=$(( ${lite:+17} + 35 ))
    fi
    info "${free_gb} GB free on the disk holding $home"
    info "the 4-bit model is about 31 GB; the K/V cache file needs about 20 KB per token of context"
    info "on the internal SSD while chatting (about 2 GB per 100k tokens, 21.3 GB at 1M tokens)"
    [ "$free_gb" -ge "$need_gb" ] || die "need at least ${need_gb} GB free here, plus room for the K/V cache; only ${free_gb} GB is free. Free up space and run the command again."

    step "Installing uv"
    local uv
    if uv="$(command -v uv)"; then
        info "using $uv"
    elif [ -x "$home/uv/uv" ]; then
        uv="$home/uv/uv"
        info "using $uv"
    else
        curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$home/uv" sh
        uv="$home/uv/uv"
        [ -x "$uv" ] || die "uv install failed; see https://docs.astral.sh/uv/getting-started/installation/"
    fi

    step "Creating the Python environment in $venv"
    export UV_PYTHON_INSTALL_DIR="$home/python"
    if [ -x "$venv/bin/python" ]; then
        info "already there"
    else
        "$uv" venv --quiet --python "$PY_VERSION" "$venv"
    fi

    step "Installing merc-mlx and its pinned MLX versions"
    info "$source"
    "$uv" pip install --quiet --python "$venv/bin/python" --reinstall-package merc-mlx "$source"
    [ -x "$venv/bin/merc" ] || die "the merc command was not installed into $venv/bin"

    step "Putting the merc command in $bin"
    cat > "$bin/merc" <<LAUNCHER
#!/bin/sh
export HF_HOME="\${HF_HOME:-$hf}"
exec "$venv/bin/merc" "\$@"
LAUNCHER
    chmod +x "$bin/merc"
    case ":$PATH:" in
        *":$bin:"*) info "$bin is on PATH" ;;
        *)
            local profile="$HOME/.zshrc"
            case "${SHELL:-}" in */bash) profile="$HOME/.bash_profile" ;; esac
            local line="export PATH=\"\$HOME/.local/bin:\$PATH\""
            if ! grep -qsF "$line" "$profile"; then
                printf '\n%s\n' "$line" >> "$profile"
                info "added $bin to PATH in $profile"
            fi
            info "$bin is on PATH in new Terminal windows"
            ;;
    esac

    if [ "$no_model" = 1 ]; then
        step "Done (software only, --no-model)"
        info "check the setup:  merc doctor"
        info "start chatting:   merc chat $lite    (downloads the ~31 GB model on first run)"
        return
    fi

    step "Downloading $MODEL_ID (about 31 GB, resumes if interrupted)"
    HF_HOME="$hf" "$venv/bin/python" -c 'from huggingface_hub import snapshot_download; from merc_mlx.generate import MODEL, REVISION; print("    " + snapshot_download(MODEL, revision=REVISION))'

    step "Installed"
    info "chat:     merc chat $lite [document.txt]"
    info "check:    merc doctor | merc bench | merc verify document.txt"
    info "remove:   rm -rf $home $bin/merc"

    if [ -t 1 ] && { : </dev/tty; } 2>/dev/null; then
        step "Starting a chat (Ctrl-D to quit)"
        exec "$bin/merc" chat $lite </dev/tty
    fi
}

main "$@"
