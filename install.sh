#!/usr/bin/env bash
# ==============================================================================
# Mozenz Unified Cross-Platform Installer Entrypoint
# ==============================================================================
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]:-}"
if [ -z "$SCRIPT_PATH" ] || [ ! -e "$SCRIPT_PATH" ]; then
  echo "[!] Error: Please run install.sh from a local checkout or extracted release directory (piped execution is not supported)." >&2
  exit 1
fi
if command -v readlink >/dev/null 2>&1; then
  RESOLVED_PATH="$(readlink -f "$SCRIPT_PATH" 2>/dev/null || echo "$SCRIPT_PATH")"
else
  RESOLVED_PATH="$SCRIPT_PATH"
fi
SCRIPT_DIR="$(cd "$(dirname "$RESOLVED_PATH")" && pwd)"

OS_NAME="$(uname -s 2>/dev/null || echo "Unknown")"

echo "=== Mozenz (Zenzai + GRU Neural Language Model) Installer ==="
echo "Detected Operating System: $OS_NAME"

case "$OS_NAME" in
  Linux*)
    echo "Routing to Linux (Fcitx5) installer..."
    if [ -f "$SCRIPT_DIR/scripts/install_linux.sh" ]; then
      exec bash "$SCRIPT_DIR/scripts/install_linux.sh" "$@"
    elif [ -f "$SCRIPT_DIR/install_linux.sh" ]; then
      exec bash "$SCRIPT_DIR/install_linux.sh" "$@"
    else
      echo "[!] Linux installer script not found." >&2
      exit 1
    fi
    ;;
  Darwin*)
    echo "Routing to macOS installer..."
    if [ -f "$SCRIPT_DIR/scripts/install_macos.sh" ]; then
      exec bash "$SCRIPT_DIR/scripts/install_macos.sh" "$@"
    elif [ -f "$SCRIPT_DIR/install_macos.sh" ]; then
      exec bash "$SCRIPT_DIR/install_macos.sh" "$@"
    else
      echo "[!] macOS installer script not found." >&2
      exit 1
    fi
    ;;
  CYGWIN*|MINGW*|MSYS*)
    echo "Detected Windows environment."
    PS_SCRIPT=""
    if [ -f "$SCRIPT_DIR/scripts/install_windows.ps1" ]; then
      PS_SCRIPT="$SCRIPT_DIR/scripts/install_windows.ps1"
    elif [ -f "$SCRIPT_DIR/install.ps1" ]; then
      PS_SCRIPT="$SCRIPT_DIR/install.ps1"
    fi

    PS_BIN=""
    if command -v powershell.exe >/dev/null 2>&1; then
      PS_BIN="powershell.exe"
    elif command -v pwsh.exe >/dev/null 2>&1; then
      PS_BIN="pwsh.exe"
    fi

    if [ -n "$PS_SCRIPT" ] && [ -n "$PS_BIN" ]; then
      echo "Routing to Windows (PowerShell) installer: $PS_SCRIPT"
      if command -v cygpath >/dev/null 2>&1; then
        PS_SCRIPT="$(cygpath -w "$PS_SCRIPT")"
        ARGS=()
        for arg in "$@"; do
          if [ -e "$arg" ]; then
            ARGS+=("$(cygpath -w "$arg")")
          else
            ARGS+=("$arg")
          fi
        done
        exec "$PS_BIN" -NoProfile -ExecutionPolicy Bypass -File "$PS_SCRIPT" ${ARGS[@]+"${ARGS[@]}"}
      else
        exec "$PS_BIN" -NoProfile -ExecutionPolicy Bypass -File "$PS_SCRIPT" "$@"
      fi
    else
      echo "Please run the PowerShell installer in an Administrator PowerShell console:"
      if [ -f "$SCRIPT_DIR/install.ps1" ]; then
        echo "    Set-ExecutionPolicy Bypass -Scope Process -Force; .\\install.ps1 $*"
      else
        echo "    Set-ExecutionPolicy Bypass -Scope Process -Force; .\\scripts\\install_windows.ps1 $*"
      fi
      exit 1
    fi
    ;;
  *)
    echo "[!] Unsupported or unrecognized OS: $OS_NAME" >&2
    echo "    Available scripts in scripts/:" >&2
    echo "    - scripts/install_linux.sh" >&2
    echo "    - scripts/install_macos.sh" >&2
    echo "    - scripts/install_windows.ps1" >&2
    exit 1
    ;;
esac
