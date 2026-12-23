#!/usr/bin/env bash
# ==============================================================================
# Mozenz (fcitx5-mozenz) Installer for Linux
# ==============================================================================
# Installs Mozenz from a prebuilt release package (zip or directory).
# ==============================================================================
set -euo pipefail

if [ "$(id -u)" -eq 0 ]; then
  echo "[!] Error: Do not run this installer as root (sudo)." >&2
  echo "    Mozenz installs into your user directory (~/.local and ~/.config)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." 2>/dev/null && pwd || echo "$SCRIPT_DIR")"

XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"

echo "=== Mozenz (Fcitx5) Installer for Linux ==="

PACKAGE_ARG=""
if [ $# -ge 1 ]; then
  if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    echo "Usage: $0 [ <path-to-Mozenz-linux.zip-or-extracted-dir> ]"
    echo "       (When run inside extracted Mozenz package, arguments can be omitted)"
    exit 0
  fi
  PACKAGE_ARG="$1"
else
  # Auto-detection when run without arguments inside extracted package or alongside zip
  if [ -f "$SCRIPT_DIR/fcitx5-mozenz.so" ]; then
    PACKAGE_ARG="$SCRIPT_DIR"
    echo "[+] Auto-detected extracted package at: $SCRIPT_DIR"
  elif [ -f "./fcitx5-mozenz.so" ]; then
    PACKAGE_ARG="."
    echo "[+] Auto-detected extracted package in current directory."
  elif [ -f "$SCRIPT_DIR/Mozenz-linux.zip" ]; then
    PACKAGE_ARG="$SCRIPT_DIR/Mozenz-linux.zip"
  elif [ -f "./Mozenz-linux.zip" ]; then
    PACKAGE_ARG="./Mozenz-linux.zip"
  elif [ -f "$REPO_ROOT/Mozenz-linux.zip" ]; then
    PACKAGE_ARG="$REPO_ROOT/Mozenz-linux.zip"
  else
    echo "[!] Error: No Mozenz package found." >&2
    echo "    Please run this script inside an extracted Mozenz-linux package," >&2
    echo "    or specify the path to Mozenz-linux.zip / package directory:" >&2
    echo "        $0 /path/to/Mozenz-linux.zip" >&2
    exit 1
  fi
fi

TEMP_EXTRACT_DIR=""
cleanup() {
  if [ -n "$TEMP_EXTRACT_DIR" ] && [ -d "$TEMP_EXTRACT_DIR" ]; then
    rm -rf "$TEMP_EXTRACT_DIR"
  fi
}
trap cleanup EXIT

PACKAGE_DIR=""
if [ -f "$PACKAGE_ARG" ]; then
  ABS_FILE="$(cd "$(dirname "$PACKAGE_ARG")" && pwd)/$(basename "$PACKAGE_ARG")"
  if [[ "$ABS_FILE" == *.zip ]]; then
    TEMP_EXTRACT_DIR="$(mktemp -d)"
    echo "[+] Extracting package archive: $ABS_FILE"
    if command -v unzip >/dev/null 2>&1; then
      unzip -q "$ABS_FILE" -d "$TEMP_EXTRACT_DIR"
    elif command -v python3 >/dev/null 2>&1; then
      python3 -m zipfile -e "$ABS_FILE" "$TEMP_EXTRACT_DIR"
    else
      echo "[!] Error: Neither 'unzip' nor 'python3' was found to extract: $ABS_FILE" >&2
      exit 1
    fi
    # Find root of package (may be inside a subfolder like Mozenz-linux)
    if [ -f "$TEMP_EXTRACT_DIR/fcitx5-mozenz.so" ]; then
      PACKAGE_DIR="$TEMP_EXTRACT_DIR"
    else
      FOUND_SO="$(find "$TEMP_EXTRACT_DIR" -maxdepth 2 -name "fcitx5-mozenz.so" -type f -print -quit 2>/dev/null || true)"
      if [ -n "$FOUND_SO" ]; then
        PACKAGE_DIR="$(dirname "$FOUND_SO")"
      else
        PACKAGE_DIR="$TEMP_EXTRACT_DIR"
      fi
    fi
  else
    echo "[!] Unexpected file argument: $ABS_FILE (expected .zip or directory)" >&2
    exit 1
  fi
elif [ -d "$PACKAGE_ARG" ]; then
  PACKAGE_DIR="$(cd "$PACKAGE_ARG" && pwd)"
else
  echo "[!] Specified package path does not exist: $PACKAGE_ARG" >&2
  exit 1
fi

# Locate core components
SOURCE_SO=""
if [ -f "$PACKAGE_DIR/fcitx5-mozenz.so" ]; then
  SOURCE_SO="$PACKAGE_DIR/fcitx5-mozenz.so"
else
  SOURCE_SO="$(find "$PACKAGE_DIR" -name "fcitx5-mozenz.so" -type f -print -quit 2>/dev/null || true)"
fi

if [ -z "$SOURCE_SO" ] || [ ! -f "$SOURCE_SO" ]; then
  echo "[!] Error: fcitx5-mozenz.so was not found in package: $PACKAGE_DIR" >&2
  exit 1
fi

SOURCE_TOOL=""
if [ -f "$PACKAGE_DIR/mozenz_tool" ]; then
  SOURCE_TOOL="$PACKAGE_DIR/mozenz_tool"
else
  SOURCE_TOOL="$(find "$PACKAGE_DIR" -name "mozenz_tool" -type f -print -quit 2>/dev/null || true)"
  if [ -z "$SOURCE_TOOL" ]; then
    SOURCE_TOOL="$(find "$PACKAGE_DIR" -name "mozc_tool" -type f -print -quit 2>/dev/null || true)"
  fi
fi

if [ -d "$PACKAGE_DIR/icons" ]; then
  ICONS_DIR="$PACKAGE_DIR/icons"
else
  ICONS_DIR="$(find "$PACKAGE_DIR" -type d -name "icons" -print -quit 2>/dev/null || true)"
fi
MODELS_DIR="$(find "$PACKAGE_DIR" -type d -name "models" -print -quit 2>/dev/null || true)"
if [ -z "$MODELS_DIR" ] && [ -d "$REPO_ROOT/models" ]; then
  MODELS_DIR="$REPO_ROOT/models"
fi

GNOME_EXT_DIR=""
for candidate_ext in \
    "$PACKAGE_DIR/gnome_extension" \
    "$SCRIPT_DIR/gnome_extension" \
    "$REPO_ROOT/src/unix/gnome_extension"; do
  if [ -f "$candidate_ext/metadata.json" ] && [ -f "$candidate_ext/extension.js" ]; then
    GNOME_EXT_DIR="$candidate_ext"
    break
  fi
done

echo "[+] Using binary: $SOURCE_SO"
[ -n "$SOURCE_TOOL" ] && echo "[+] Using GUI tool: $SOURCE_TOOL"
[ -n "$MODELS_DIR" ] && echo "[+] Using models directory: $MODELS_DIR"
[ -n "$GNOME_EXT_DIR" ] && echo "[+] Using GNOME extension: $GNOME_EXT_DIR"

# Check Fcitx5 runtime
if ! command -v fcitx5 >/dev/null 2>&1; then
  echo "[*] Notice: fcitx5 command not found in PATH."
  echo "    Ensure Fcitx5 is installed on your system (e.g. sudo apt install fcitx5)."
fi

# 1. Create installation directories
echo "=== Installing Mozenz to ~/.local ==="
mkdir -p "$HOME/.local/lib/fcitx5"
mkdir -p "$HOME/.local/lib64/fcitx5"
mkdir -p "$HOME/.local/lib/mozenz"
mkdir -p "$XDG_DATA_HOME/fcitx5/addon"
mkdir -p "$XDG_DATA_HOME/fcitx5/inputmethod"
mkdir -p "$XDG_DATA_HOME/icons/hicolor/128x128/apps"
mkdir -p "$XDG_DATA_HOME/icons/hicolor/48x48/apps"
mkdir -p "$XDG_DATA_HOME/icons/hicolor/32x32/apps"
mkdir -p "$XDG_DATA_HOME/icons/mozenz"
mkdir -p "$XDG_DATA_HOME/metainfo"
mkdir -p "$XDG_DATA_HOME/applications"
mkdir -p "$XDG_CONFIG_HOME/mozenz"

# 2. Install shared library (leaves any existing fcitx5-mogru.so / fcitx5-mozc.so untouched)
rm -f "$HOME/.local/lib/fcitx5/fcitx5-mozenz.so"
rm -f "$HOME/.local/lib64/fcitx5/fcitx5-mozenz.so"
cp -f "$SOURCE_SO" "$HOME/.local/lib/fcitx5/fcitx5-mozenz.so"
cp -f "$SOURCE_SO" "$HOME/.local/lib64/fcitx5/fcitx5-mozenz.so"
chmod 755 "$HOME/.local/lib/fcitx5/fcitx5-mozenz.so" "$HOME/.local/lib64/fcitx5/fcitx5-mozenz.so"
echo "[+] Installed fcitx5-mozenz.so"

# 3. Install GUI configuration tool
if [ -n "$SOURCE_TOOL" ] && [ -f "$SOURCE_TOOL" ]; then
  rm -f "$HOME/.local/lib/mozenz/mozenz_tool" "$HOME/.local/lib/mozenz/mozc_tool"
  cp -f "$SOURCE_TOOL" "$HOME/.local/lib/mozenz/mozenz_tool"
  chmod 755 "$HOME/.local/lib/mozenz/mozenz_tool"
  echo "[+] Installed GUI tool: $HOME/.local/lib/mozenz/mozenz_tool"
fi

# 4. Install Mozenz-exclusive icons (preserves any existing user Mozc/MoGRU icons)
echo "=== Installing Mozenz Icons ==="

if [ -n "$ICONS_DIR" ] && [ -d "$ICONS_DIR" ]; then
  if [ -d "$ICONS_DIR/hicolor" ]; then
    cp -rf "$ICONS_DIR/hicolor/"* "$XDG_DATA_HOME/icons/hicolor/" 2>/dev/null || true
  fi
  if [ -d "$ICONS_DIR/mozenz" ]; then
    cp -rf "$ICONS_DIR/mozenz/"* "$XDG_DATA_HOME/icons/mozenz/" 2>/dev/null || true
  fi
fi

if [ -d "$REPO_ROOT/src/data/images" ]; then
  # Deploy exclusive Mozenz icon assets
  [ -f "$REPO_ROOT/src/data/images/product_icon_32bpp-128.png" ] && {
    cp -f "$REPO_ROOT/src/data/images/product_icon_32bpp-128.png" "$XDG_DATA_HOME/icons/hicolor/128x128/apps/fcitx_mozenz.png"
    cp -f "$REPO_ROOT/src/data/images/product_icon_32bpp-128.png" "$XDG_DATA_HOME/icons/hicolor/128x128/apps/mozenz.png"
    cp -f "$REPO_ROOT/src/data/images/product_icon_32bpp-128.png" "$XDG_DATA_HOME/icons/mozenz/product_icon_32bpp-128.png"
  }
  [ -f "$REPO_ROOT/src/data/images/unix/ime_product_icon_opensource-32.png" ] && {
    cp -f "$REPO_ROOT/src/data/images/unix/ime_product_icon_opensource-32.png" "$XDG_DATA_HOME/icons/hicolor/32x32/apps/fcitx_mozenz.png"
    cp -f "$REPO_ROOT/src/data/images/unix/ime_product_icon_opensource-32.png" "$XDG_DATA_HOME/icons/hicolor/32x32/apps/mozenz.png"
    cp -f "$REPO_ROOT/src/data/images/unix/ime_product_icon_opensource-32.png" "$XDG_DATA_HOME/icons/hicolor/32x32/apps/org.fcitx.Fcitx5.Addon.Mozenz.png"
    cp -f "$REPO_ROOT/src/data/images/unix/ime_product_icon_opensource-32.png" "$XDG_DATA_HOME/icons/mozenz/ime_product_icon_opensource-32.png"
  }
  for mode in direct hiragana katakana_full katakana_half alpha_full alpha_half; do
    if [ -f "$REPO_ROOT/src/data/images/unix/48x48/${mode}.png" ]; then
      cp -f "$REPO_ROOT/src/data/images/unix/48x48/${mode}.png" "$XDG_DATA_HOME/icons/hicolor/48x48/apps/fcitx_mozenz_${mode}.png"
    fi
  done
  [ -f "$REPO_ROOT/src/data/images/unix/ui-tool.png" ] && \
    cp -f "$REPO_ROOT/src/data/images/unix/ui-tool.png" "$XDG_DATA_HOME/icons/hicolor/48x48/apps/fcitx_mozenz_tool.png"
  [ -f "$REPO_ROOT/src/data/images/unix/ui-properties.png" ] && \
    cp -f "$REPO_ROOT/src/data/images/unix/ui-properties.png" "$XDG_DATA_HOME/icons/hicolor/48x48/apps/fcitx_mozenz_properties.png"
  [ -f "$REPO_ROOT/src/data/images/unix/ui-dictionary.png" ] && \
    cp -f "$REPO_ROOT/src/data/images/unix/ui-dictionary.png" "$XDG_DATA_HOME/icons/hicolor/48x48/apps/fcitx_mozenz_dictionary.png"
  cp -f "$REPO_ROOT/src/data/images/unix/ui-"*.png "$XDG_DATA_HOME/icons/mozenz/" 2>/dev/null || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$XDG_DATA_HOME/icons/hicolor" 2>/dev/null || true
fi

# 5. Deploy AppStream metadata & Desktop Entries
cat << 'EOF' > "$XDG_DATA_HOME/metainfo/org.fcitx.Fcitx5.Addon.Mozenz.metainfo.xml"
<?xml version="1.0" encoding="utf-8"?>
<component type="addon">
  <id>org.fcitx.Fcitx5.Addon.Mozenz</id>
  <extends>org.fcitx.Fcitx5</extends>
  <metadata_license>CC0-1.0</metadata_license>
  <project_license>BSD-3-Clause</project_license>
  <name>Mozenz for Fcitx 5</name>
  <summary>Neural Language Model (Zenzai + GRU) Integrated Mozc Japanese Input Method</summary>
  <url type="homepage">https://github.com/lambda-haru/Mozenz</url>
  <project_group>Fcitx</project_group>
</component>
EOF

if [ -x "$HOME/.local/lib/mozenz/mozenz_tool" ]; then
  cat << EOF > "$XDG_DATA_HOME/applications/mozenz-tool.desktop"
[Desktop Entry]
Name=Mozenz Settings
Name[ja]=Mozenz 設定
Comment=Mozenz Configuration Dialog
Comment[ja]=Mozenz (Zenzai + GRU ニューラル言語モデル日本語入力) の設定ツール
Exec="$HOME/.local/lib/mozenz/mozenz_tool" --mode=config_dialog
Icon=fcitx_mozenz
Terminal=false
Type=Application
Categories=Settings;Utility;
EOF

  cat << EOF > "$XDG_DATA_HOME/applications/mozenz-dict.desktop"
[Desktop Entry]
Name=Mozenz Dictionary Tool
Name[ja]=Mozenz 辞書ツール
Comment=Mozenz Dictionary Management Tool
Comment[ja]=Mozenz ユーザー辞書の管理
Exec="$HOME/.local/lib/mozenz/mozenz_tool" --mode=dictionary_tool
Icon=fcitx_mozenz
Terminal=false
Type=Application
Categories=Settings;Utility;
EOF
else
  echo "[*] Note: mozenz_tool was not bundled/built; skipping GUI desktop entries."
  echo "    Configure Mozenz via $XDG_CONFIG_HOME/mozenz/mozenz_config.ini or inline commands."
fi

# 6. Deploy Addon and Input Method definitions (independent from MoGRU / Mozc)
cat << 'EOF' > "$XDG_DATA_HOME/fcitx5/addon/mozenz.conf"
[Addon]
Name=Mozenz
Category=InputMethod
Library=fcitx5-mozenz
Type=SharedLibrary
OnDemand=True
Configurable=True

[Addon/OptionalDependencies]
0=clipboard
1=dbus
EOF

cat << 'EOF' > "$XDG_DATA_HOME/fcitx5/inputmethod/mozenz.conf"
[InputMethod]
Name=Mozenz
Icon=fcitx_mozenz
Label=あ(Z)
LangCode=ja
Addon=mozenz
Configurable=True
EOF

# 6.5. Deploy GNOME Shell Extension (Wayland active app tracker; independent UUID)
GNOME_EXT_UUID="mozenz-app-tracker@lambda-haru.github.io"
if command -v gnome-shell >/dev/null 2>&1 && [ -n "$GNOME_EXT_DIR" ]; then
  echo "=== Installing GNOME Shell Extension ==="
  GNOME_EXT_TARGET="$XDG_DATA_HOME/gnome-shell/extensions/$GNOME_EXT_UUID"
  mkdir -p "$GNOME_EXT_TARGET"
  cp -f "$GNOME_EXT_DIR/metadata.json" "$GNOME_EXT_TARGET/"
  cp -f "$GNOME_EXT_DIR/extension.js" "$GNOME_EXT_TARGET/"
  chmod 644 "$GNOME_EXT_TARGET/metadata.json" "$GNOME_EXT_TARGET/extension.js"
  for opt_js in app_resolver.js preedit_overlay_helper.js; do
    if [ -f "$GNOME_EXT_DIR/$opt_js" ]; then
      cp -f "$GNOME_EXT_DIR/$opt_js" "$GNOME_EXT_TARGET/"
      chmod 644 "$GNOME_EXT_TARGET/$opt_js"
    fi
  done
  echo "[+] Installed GNOME Shell extension to: $GNOME_EXT_TARGET"

  if [[ "${XDG_CURRENT_DESKTOP:-}" == *GNOME* ]] || pgrep -u "$(id -u)" -x gnome-shell >/dev/null 2>&1; then
    if command -v gnome-extensions >/dev/null 2>&1; then
      if gnome-extensions enable "$GNOME_EXT_UUID" >/dev/null 2>&1; then
        echo "[+] Enabled GNOME Shell extension: $GNOME_EXT_UUID"
      else
        echo "[*] Note: GNOME Shell does not yet recognize $GNOME_EXT_UUID in the running session."
        echo "    Please log out and log back in, then run:"
        echo "        gnome-extensions enable $GNOME_EXT_UUID"
      fi
    else
      echo "[*] Note: 'gnome-extensions' command not found. Enable $GNOME_EXT_UUID in GNOME Extensions app after re-login."
    fi
  else
    echo "[*] GNOME session is not currently active. When using GNOME, enable the extension with:"
    echo "    gnome-extensions enable $GNOME_EXT_UUID"
  fi
fi

# 7. Prepare Mozenz model & configuration directories (completely independent from MoGRU / Mozc)
TARGET_MODELS_DIR="$XDG_DATA_HOME/mozenz/models"
TARGET_CONFIG_DIR="$XDG_CONFIG_HOME/mozenz"
mkdir -p "$TARGET_MODELS_DIR"
mkdir -p "$TARGET_CONFIG_DIR"

# 8. Install models from models/ directory
# Base model files are installed to $XDG_DATA_HOME/mozenz/models (read-only data dir),
# while user configuration (mozenz_config.ini), GRU learned model (grumodel_user*.bin),
# and Zenzai personal N-gram (zenzai_user_ngram*.bin) reside in $XDG_CONFIG_HOME/mozenz.

# Collect unique candidate models directories (highest priority first)
CANDIDATE_MODEL_DIRS=()
[ -n "$MODELS_DIR" ] && [ -d "$MODELS_DIR" ] && CANDIDATE_MODEL_DIRS+=("$MODELS_DIR")
[ -d "$SCRIPT_DIR/models" ] && CANDIDATE_MODEL_DIRS+=("$SCRIPT_DIR/models")
[ -d "$REPO_ROOT/models" ] && CANDIDATE_MODEL_DIRS+=("$REPO_ROOT/models")
[ -d "./models" ] && CANDIDATE_MODEL_DIRS+=("./models")

UNIQUE_MODEL_DIRS=()
for d in "${CANDIDATE_MODEL_DIRS[@]}"; do
  if [ -d "$d" ]; then
    abs_d="$(cd "$d" 2>/dev/null && pwd || echo "$d")"
    already=0
    for u in ${UNIQUE_MODEL_DIRS[@]+"${UNIQUE_MODEL_DIRS[@]}"}; do
      if [ "$u" = "$abs_d" ]; then
        already=1
        break
      fi
    done
    if [ "$already" -eq 0 ]; then
      UNIQUE_MODEL_DIRS+=("$abs_d")
    fi
  fi
done

echo "=== Installing Mozenz Models ==="
COPIED_MODELS=0
COPIED_MODEL_NAMES=()
has_copied_model() {
  local needle="$1"
  local existing
  for existing in ${COPIED_MODEL_NAMES[@]+"${COPIED_MODEL_NAMES[@]}"}; do
    if [ "$existing" = "$needle" ]; then
      return 0
    fi
  done
  return 1
}

is_installable_model_file() {
  local fname="$1"
  case "$fname" in
    *.bin|*.gguf|ZENZAI_LICENSE.txt|google-10000-english.txt)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

for d in ${UNIQUE_MODEL_DIRS[@]+"${UNIQUE_MODEL_DIRS[@]}"}; do
  for file in "$d"/*; do
    if [ -f "$file" ]; then
      filename="$(basename "$file")"
      if is_installable_model_file "$filename" && ! has_copied_model "$filename"; then
        echo "[+] Copying model file: $filename (from $d) -> $TARGET_MODELS_DIR/"
        cp -f "$file" "$TARGET_MODELS_DIR/"
        COPIED_MODEL_NAMES+=("$filename")
        COPIED_MODELS=$((COPIED_MODELS + 1))
      fi
    fi
  done
done

# Ensure English fallback word list is installed when building/installing from source checkout.
if ! has_copied_model "google-10000-english.txt" && [ -f "$REPO_ROOT/src/data/english/google-10000-english.txt" ]; then
  echo "[+] Copying English fallback word list -> $TARGET_MODELS_DIR/"
  cp -f "$REPO_ROOT/src/data/english/google-10000-english.txt" "$TARGET_MODELS_DIR/"
  COPIED_MODEL_NAMES+=("google-10000-english.txt")
  COPIED_MODELS=$((COPIED_MODELS + 1))
fi

if [ "$COPIED_MODELS" -eq 0 ]; then
  echo "[!] Warning: No model files found in: ${UNIQUE_MODEL_DIRS[*]:-(none)}"
else
  # Clean up duplicate base models inside $TARGET_CONFIG_DIR
  rm -f "$TARGET_CONFIG_DIR/grumodel.bin" "$TARGET_CONFIG_DIR/chardata.bin" \
        "$TARGET_CONFIG_DIR/grumodel_new.bin" "$TARGET_CONFIG_DIR/chardata_new.bin"
fi

if ! ls "$TARGET_MODELS_DIR"/zenz-*.gguf >/dev/null 2>&1; then
  echo "[*] Note: No Zenzai GGUF model found in $TARGET_MODELS_DIR."
  echo "    Mozenz will run in GRU fallback mode until a Zenzai GGUF model is installed."
  if [ -f "$REPO_ROOT/scripts/download_zenzai_models.py" ]; then
    echo "    Run: python3 $REPO_ROOT/scripts/download_zenzai_models.py --dest \"$TARGET_MODELS_DIR\""
  fi
fi

# Deploy or upgrade mozenz_config.ini
TARGET_INI="$TARGET_CONFIG_DIR/mozenz_config.ini"
CONFIG_SRC=""
for d in ${UNIQUE_MODEL_DIRS[@]+"${UNIQUE_MODEL_DIRS[@]}"}; do
  if [ -f "$d/mozenz_config.ini" ]; then
    CONFIG_SRC="$d/mozenz_config.ini"
    break
  fi
done

if [ -n "$CONFIG_SRC" ]; then
  if [ ! -f "$TARGET_INI" ]; then
    echo "[+] Initializing $TARGET_INI from default template ..."
    cp -f "$CONFIG_SRC" "$TARGET_INI"
  elif grep -Eq '^[[:space:]]*katakana_penalty[[:space:]]*=' "$TARGET_INI" || \
       ! grep -Eq '^[[:space:]]*enable_live_conversion[[:space:]]*=' "$TARGET_INI"; then
    BACKUP_INI="$TARGET_INI.bak"
    if [ -e "$BACKUP_INI" ]; then
      BACKUP_INI="${TARGET_INI}.bak.$(date +%Y%m%d_%H%M%S)"
    fi
    echo "[+] Upgrading $TARGET_INI to unified Mozenz config format (backup saved to $BACKUP_INI) ..."
    cp -f "$TARGET_INI" "$BACKUP_INI"
    cp -f "$CONFIG_SRC" "$TARGET_INI"
  else
    echo "[*] Preserving existing configuration: $TARGET_INI"
  fi
fi

# 9. Configure Fcitx5 addon search paths (multiarch + persistent across sessions) and restart
mkdir -p "$XDG_CONFIG_HOME/fcitx5/conf"
mkdir -p "$XDG_CONFIG_HOME/environment.d"

build_fcitx_addon_dirs() {
  local raw_dirs=()
  raw_dirs+=("$HOME/.local/lib/fcitx5" "$HOME/.local/lib64/fcitx5")
  if [ -n "${FCITX_ADDON_DIRS:-}" ]; then
    local IFS=':'
    local existing_part
    for existing_part in $FCITX_ADDON_DIRS; do
      [ -n "$existing_part" ] && raw_dirs+=("$existing_part")
    done
  fi
  local sys_dir
  for sys_dir in /usr/lib64/fcitx5 /usr/lib/*-linux-gnu/fcitx5 /usr/lib/fcitx5; do
    if [ -d "$sys_dir" ]; then
      raw_dirs+=("$sys_dir")
    fi
  done

  local deduped=()
  local candidate seen already
  for candidate in "${raw_dirs[@]}"; do
    already=0
    for seen in ${deduped[@]+"${deduped[@]}"}; do
      if [ "$seen" = "$candidate" ]; then
        already=1
        break
      fi
    done
    if [ "$already" -eq 0 ]; then
      deduped+=("$candidate")
    fi
  done

  local IFS=':'
  echo "${deduped[*]}"
}

RESOLVED_ADDON_DIRS="$(build_fcitx_addon_dirs)"
cat << EOF > "$XDG_CONFIG_HOME/environment.d/90-mozenz-fcitx5.conf"
# Added by Mozenz installer so user-local fcitx5-mozenz.so persists across logins.
FCITX_ADDON_DIRS=$RESOLVED_ADDON_DIRS
EOF
echo "[+] Persisted FCITX_ADDON_DIRS to: $XDG_CONFIG_HOME/environment.d/90-mozenz-fcitx5.conf"

echo "=== Restarting Fcitx5 ==="
if command -v fcitx5 >/dev/null 2>&1; then
  FCITX_ADDON_DIRS="$RESOLVED_ADDON_DIRS" fcitx5 -r -d >/dev/null 2>&1 </dev/null || true
  echo "[+] Fcitx5 restarted successfully."
else
  echo "[!] fcitx5 command not found in PATH. Please restart Fcitx5 manually."
fi

echo "=== Installation Complete! ==="
echo "You can now add 'Mozenz' in Fcitx5 Configuration (fcitx5-configtool)."
echo "Mozenz settings can be customized via 'Configuration Tool' (mozenz_tool) or $TARGET_INI."
