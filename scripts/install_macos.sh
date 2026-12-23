#!/usr/bin/env bash
# ==============================================================================
# Mozenz Installer for macOS
# ==============================================================================
# Installs Mozenz from a prebuilt release package (zip, pkg, or directory).
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." 2>/dev/null && pwd || echo "$SCRIPT_DIR")"

echo "=== Mozenz Installer for macOS ==="

if [ $# -ge 1 ] && { [ "$1" = "-h" ] || [ "$1" = "--help" ]; }; then
  echo "Usage: $0 [ <path-to-Mozenz-macOS.zip-or-pkg-or-dir> ]"
  echo "       (When run inside extracted Mozenz package, arguments can be omitted)"
  exit 0
fi

# Check OS
if [[ "$(uname)" != "Darwin" ]]; then
  echo "[Error] This script must be run on macOS." >&2
  exit 1
fi

PACKAGE_ARG=""
if [ $# -ge 1 ]; then
  PACKAGE_ARG="$1"
else
  # Auto-detection when run without arguments inside an extracted standalone package
  FOUND_LOCAL_PKG="$(find "$SCRIPT_DIR" -maxdepth 2 -name "*.pkg" -print -quit 2>/dev/null || true)"
  FOUND_LOCAL_APP="$(find "$SCRIPT_DIR" -maxdepth 2 -name "*.app" -type d -print -quit 2>/dev/null || true)"
  FOUND_LOCAL_ZIP="$(find "$SCRIPT_DIR" -maxdepth 2 -name "Mozenz-macOS-*.zip" -print -quit 2>/dev/null || true)"

  if [ -n "$FOUND_LOCAL_PKG" ]; then
    PACKAGE_ARG="$FOUND_LOCAL_PKG"
    echo "[+] Auto-detected package at: $FOUND_LOCAL_PKG"
  elif [ -n "$FOUND_LOCAL_APP" ]; then
    PACKAGE_ARG="$FOUND_LOCAL_APP"
    echo "[+] Auto-detected app bundle at: $FOUND_LOCAL_APP"
  elif [ -n "$FOUND_LOCAL_ZIP" ]; then
    PACKAGE_ARG="$FOUND_LOCAL_ZIP"
    echo "[+] Auto-detected package archive at: $FOUND_LOCAL_ZIP"
  else
    # Check current directory (.pkg, .app, or .zip)
    FOUND_CURR_PKG="$(find . -maxdepth 2 -name "*.pkg" -print -quit 2>/dev/null || true)"
    FOUND_CURR_APP="$(find . -maxdepth 2 -name "*.app" -type d -print -quit 2>/dev/null || true)"
    FOUND_CURR_ZIP="$(find . -maxdepth 2 -name "Mozenz-macOS-*.zip" -print -quit 2>/dev/null || true)"
    if [ -n "$FOUND_CURR_PKG" ]; then
      PACKAGE_ARG="$FOUND_CURR_PKG"
    elif [ -n "$FOUND_CURR_APP" ]; then
      PACKAGE_ARG="$FOUND_CURR_APP"
    elif [ -n "$FOUND_CURR_ZIP" ]; then
      PACKAGE_ARG="$FOUND_CURR_ZIP"
    else
      echo "[!] Error: No Mozenz package or installer found." >&2
      echo "    Please run this script inside an extracted Mozenz-macOS package," >&2
      echo "    or specify the path to Mozenz-macOS-arm64.zip / Mozenz.pkg:" >&2
      echo "        $0 /path/to/Mozenz-macOS-arm64.zip" >&2
      exit 1
    fi
  fi
fi

TEMP_PATHS=()
cleanup() {
  local p
  for p in ${TEMP_PATHS[@]+"${TEMP_PATHS[@]}"}; do
    if [ -n "$p" ] && [ -e "$p" ]; then
      rm -rf "$p"
    fi
  done
}
trap cleanup EXIT

SOURCE_PKG=""
SOURCE_APP=""
PACKAGE_MODELS_DIR=""

if [ -f "$PACKAGE_ARG" ]; then
  ABS_FILE="$(cd "$(dirname "$PACKAGE_ARG")" && pwd)/$(basename "$PACKAGE_ARG")"
  if [[ "$ABS_FILE" == *.zip ]]; then
    TEMP_EXTRACT_DIR="$(mktemp -d)"
    TEMP_PATHS+=("$TEMP_EXTRACT_DIR")
    echo "[+] Extracting package archive: $ABS_FILE"
    unzip -q "$ABS_FILE" -d "$TEMP_EXTRACT_DIR"
    SOURCE_PKG="$(find "$TEMP_EXTRACT_DIR" -name "*.pkg" -print -quit 2>/dev/null || true)"
    SOURCE_APP="$(find "$TEMP_EXTRACT_DIR" -name "*.app" -type d -print -quit 2>/dev/null || true)"
    PACKAGE_MODELS_DIR="$(find "$TEMP_EXTRACT_DIR" -type d -name "models" -print -quit 2>/dev/null || true)"
  elif [[ "$ABS_FILE" == *.pkg ]]; then
    SOURCE_PKG="$ABS_FILE"
    DIR_OF_PKG="$(dirname "$ABS_FILE")"
    if [ -d "$DIR_OF_PKG/models" ]; then
      PACKAGE_MODELS_DIR="$DIR_OF_PKG/models"
    fi
  else
    echo "[!] Unexpected file argument: $ABS_FILE (expected .zip or .pkg)" >&2
    exit 1
  fi
elif [ -d "$PACKAGE_ARG" ]; then
  ABS_DIR="$(cd "$PACKAGE_ARG" && pwd)"
  if [[ "$ABS_DIR" == *.pkg ]]; then
    SOURCE_PKG="$ABS_DIR"
    DIR_OF_PKG="$(dirname "$ABS_DIR")"
    if [ -d "$DIR_OF_PKG/models" ]; then
      PACKAGE_MODELS_DIR="$DIR_OF_PKG/models"
    fi
  elif [[ "$ABS_DIR" == *.app ]]; then
    SOURCE_APP="$ABS_DIR"
  else
    SOURCE_PKG="$(find "$ABS_DIR" -maxdepth 2 -name "*.pkg" -print -quit 2>/dev/null || true)"
    SOURCE_APP="$(find "$ABS_DIR" -maxdepth 2 -name "*.app" -type d -print -quit 2>/dev/null || true)"
    PACKAGE_MODELS_DIR="$(find "$ABS_DIR" -type d -name "models" -print -quit 2>/dev/null || true)"
  fi
else
  echo "[!] Specified package path does not exist: $PACKAGE_ARG" >&2
  exit 1
fi

if [ -z "$SOURCE_PKG" ] && [ -z "$SOURCE_APP" ]; then
  echo "[!] Error: Neither .pkg nor .app was found in: $PACKAGE_ARG" >&2
  exit 1
fi

[ -n "$SOURCE_PKG" ] && echo "[+] Found installer package: $SOURCE_PKG"
[ -n "$SOURCE_APP" ] && echo "[+] Found application bundle: $SOURCE_APP"

echo "=== Installing Mozenz ==="

resolve_target_user() {
  local user="${SUDO_USER:-$(/usr/bin/stat -f%Su /dev/console 2>/dev/null || id -un)}"
  echo "$user"
}

resolve_user_home() {
  local user="$1"
  if [ -z "$user" ] || [ "$user" = "root" ]; then
    echo "$HOME"
    return
  fi
  local home_dir=""
  home_dir="$(dscl . -read "/Users/$user" NFSHomeDirectory 2>/dev/null | awk '{print $2}' || true)"
  if [ -n "$home_dir" ] && [ -d "$home_dir" ]; then
    echo "$home_dir"
  else
    echo "$HOME"
  fi
}

TARGET_USER="$(resolve_target_user)"
TARGET_HOME="$(resolve_user_home "$TARGET_USER")"

# 1. Clean up stale duplicate base models inside Mozenz user directories
# Note: Mozenz.app / Mozenz.pkg are independent from MoGRU and Mozc.
for user_dir in \
  "$TARGET_HOME/Library/Application Support/Mozenz" \
  "$TARGET_HOME/.config/mozenz"; do
  if [ -d "$user_dir" ]; then
    rm -f "$user_dir/grumodel.bin" "$user_dir/chardata.bin" "$user_dir/grumodel_new.bin" "$user_dir/chardata_new.bin"
  fi
done

# 2. Install binary package or application bundle
# Note: Mozenz.pkg already bundles the base models inside
# /Library/Input Methods/Mozenz.app/Contents/Resources/models/, and
# GruConfigManager initializes ~/Library/Application Support/Mozenz/mozenz_config.ini
# automatically on first launch.
run_as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  else
    sudo "$@"
  fi
}

TARGET_APP_DIR="/Library/Input Methods"
TARGET_APP_PATH="$TARGET_APP_DIR/Mozenz.app"
CONVERTER_PLIST="/Library/LaunchAgents/org.mozenz.inputmethod.Japanese.Converter.plist"
RENDERER_PLIST="/Library/LaunchAgents/org.mozenz.inputmethod.Japanese.Renderer.plist"

write_launch_agent_plist() {
  local suffix="$1"
  local mach_service="$2"
  local dest="$3"
  local src_plist="$REPO_ROOT/src/mac/installer/LaunchAgents/org.mozenz.inputmethod.Japanese.${suffix}.plist"
  if [ -f "$src_plist" ]; then
    run_as_root cp -f "$src_plist" "$dest"
  else
    local tmp_plist
    tmp_plist="$(mktemp)"
    TEMP_PATHS+=("$tmp_plist")
    cat > "$tmp_plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Program</key>
	<string>/Library/Input Methods/Mozenz.app/Contents/Resources/Mozenz${suffix}.app/Contents/MacOS/Mozenz${suffix}</string>
	<key>Label</key>
	<string>org.mozenz.inputmethod.Japanese.${suffix}</string>
	<key>MachServices</key>
	<dict>
		<key>${mach_service}</key>
		<true/>
	</dict>
	<key>KeepAlive</key>
	<false/>
</dict>
</plist>
EOF
    run_as_root cp -f "$tmp_plist" "$dest"
    rm -f "$tmp_plist"
  fi
  run_as_root chown root:wheel "$dest"
  run_as_root chmod 644 "$dest"
}

bootstrap_launch_agent() {
  local target_uid="$1"
  local label="$2"
  local plist="$3"
  if [ ! -f "$plist" ]; then
    return 0
  fi
  local run_launchctl=()
  if [ "$(id -u)" -eq "$target_uid" ]; then
    run_launchctl=(launchctl)
  else
    run_launchctl=(run_as_root launchctl)
  fi

  "${run_launchctl[@]}" bootout "gui/${target_uid}/${label}" >/dev/null 2>&1 || true
  local attempt
  for attempt in 1 2 3 4 5; do
    if "${run_launchctl[@]}" bootstrap "gui/${target_uid}" "$plist" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
  done
  "${run_launchctl[@]}" kickstart -k "gui/${target_uid}/${label}" >/dev/null 2>&1 || true
}

activate_mozenz_for_gui_user() {
  if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
    return 0
  fi
  local target_uid
  target_uid="$(id -u "$TARGET_USER")"

  bootstrap_launch_agent "$target_uid" "org.mozenz.inputmethod.Japanese.Converter" "$CONVERTER_PLIST"
  bootstrap_launch_agent "$target_uid" "org.mozenz.inputmethod.Japanese.Renderer" "$RENDERER_PLIST"

  if [ -x "$TARGET_APP_PATH/Contents/MacOS/Mozenz" ]; then
    if [ "$(id -u)" -eq 0 ]; then
      sudo -u "$TARGET_USER" "$TARGET_APP_PATH/Contents/MacOS/Mozenz" --register_input_source >/dev/null 2>&1 || true
    else
      "$TARGET_APP_PATH/Contents/MacOS/Mozenz" --register_input_source >/dev/null 2>&1 || true
    fi
  fi
}

copy_models_matching() {
  local src_dir="$1"
  local dst_dir="$2"
  local overwrite="$3"
  local f base
  for f in "$src_dir"/*.bin "$src_dir"/*.gguf "$src_dir"/ZENZAI_LICENSE.txt "$src_dir"/google-10000-english.txt; do
    [ -f "$f" ] || continue
    base="$(basename "$f")"
    if [ "$overwrite" = "true" ] || [ ! -f "$dst_dir/$base" ]; then
      run_as_root cp -f "$f" "$dst_dir/$base"
    fi
  done
}

killall MozenzConverter 2>/dev/null || true
killall MozenzRenderer 2>/dev/null || true
killall Mozenz 2>/dev/null || true

if [ -n "$SOURCE_PKG" ] && [ -e "$SOURCE_PKG" ]; then
  echo "[+] Installing package: $SOURCE_PKG"
  xattr -dr com.apple.quarantine "$SOURCE_PKG" >/dev/null 2>&1 || true
  USED_GUI_INSTALLER=0
  if [ "$(id -u)" -eq 0 ] || command -v sudo >/dev/null 2>&1; then
    echo "Running installer (requires administrator password)..."
    if ! run_as_root installer -pkg "$SOURCE_PKG" -target /; then
      echo "[!] installer failed, opening installer window..."
      USED_GUI_INSTALLER=1
      open -W "$SOURCE_PKG"
    fi
  else
    USED_GUI_INSTALLER=1
    open -W "$SOURCE_PKG"
  fi
  if [ "$USED_GUI_INSTALLER" -eq 1 ] && [ ! -d "$TARGET_APP_PATH" ]; then
    echo "[!] Installation was cancelled or $TARGET_APP_PATH was not installed." >&2
    exit 1
  fi
  run_as_root xattr -dr com.apple.quarantine "$TARGET_APP_PATH" /Applications/Mozenz >/dev/null 2>&1 || true
  activate_mozenz_for_gui_user
elif [ -n "$SOURCE_APP" ] && [ -d "$SOURCE_APP" ]; then
  echo "[+] Installing application bundle to $TARGET_APP_DIR/ (requires administrator password)..."
  run_as_root mkdir -p "$TARGET_APP_DIR" /Library/LaunchAgents
  killall MozenzConverter 2>/dev/null || true
  killall MozenzRenderer 2>/dev/null || true
  killall Mozenz 2>/dev/null || true
  run_as_root rm -rf "$TARGET_APP_PATH"
  run_as_root ditto "$SOURCE_APP" "$TARGET_APP_PATH"
  MODELS_TARGET="$TARGET_APP_PATH/Contents/Resources/models"
  run_as_root mkdir -p "$MODELS_TARGET"
  if [ -n "$PACKAGE_MODELS_DIR" ] && [ -d "$PACKAGE_MODELS_DIR" ]; then
    copy_models_matching "$PACKAGE_MODELS_DIR" "$MODELS_TARGET" "true"
  fi
  if [ -d "$REPO_ROOT/models" ]; then
    copy_models_matching "$REPO_ROOT/models" "$MODELS_TARGET" "false"
  fi
  if [ -f "$REPO_ROOT/src/data/english/google-10000-english.txt" ]; then
    run_as_root cp -f "$REPO_ROOT/src/data/english/google-10000-english.txt" "$MODELS_TARGET/"
  fi
  run_as_root chown -R root:wheel "$TARGET_APP_PATH"
  # Re-sign bundle after injecting resource files so Apple Silicon AMFI/IMK accepts it.
  run_as_root codesign --force --deep --sign - "$TARGET_APP_PATH"
  write_launch_agent_plist "Converter" "org.mozenz.inputmethod.Japanese.Converter.session" "$CONVERTER_PLIST"
  write_launch_agent_plist "Renderer" "org.mozenz.inputmethod.Japanese.Renderer.renderer" "$RENDERER_PLIST"
  run_as_root xattr -dr com.apple.quarantine "$TARGET_APP_PATH" >/dev/null 2>&1 || true
  activate_mozenz_for_gui_user
  echo "[+] Mozenz.app installed to $TARGET_APP_DIR/"
fi

echo "=== Installation Complete! ==="
echo "Please follow these steps to enable Mozenz:"
echo "1. Open 'System Settings' -> 'Keyboard' -> 'Text Input' -> 'Input Sources'."
echo "2. If 'Japanese (Mozenz)' is not already added, click '+' and add 'Japanese (Mozenz)'."
echo "3. Log out and log back in if Mozenz does not appear or fails to convert immediately."
