#!/bin/sh
CONSOLE_USER=`/usr/bin/stat -f%Su /dev/console`
TARGET_VOLUME="${3:-/}"

if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ] && [ "$TARGET_VOLUME" = "/" ]; then
  CONSOLE_UID=`/usr/bin/id -u "$CONSOLE_USER"`
  /bin/launchctl bootout "gui/$CONSOLE_UID/org.mozenz.inputmethod.Japanese.Converter" > /dev/null 2>&1 || true
  /bin/launchctl bootout "gui/$CONSOLE_UID/org.mozenz.inputmethod.Japanese.Renderer" > /dev/null 2>&1 || true
fi

if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ]; then
  /usr/bin/sudo -u "$CONSOLE_USER" /usr/bin/killall MozenzConverter > /dev/null 2>&1 || true
  /usr/bin/sudo -u "$CONSOLE_USER" /usr/bin/killall MozenzRenderer > /dev/null 2>&1 || true
  /usr/bin/sudo -u "$CONSOLE_USER" /usr/bin/killall Mozenz > /dev/null 2>&1 || true
fi

if [ "$TARGET_VOLUME" = "/" ]; then
  /usr/bin/xattr -dr com.apple.quarantine "/Library/Input Methods/Mozenz.app" > /dev/null 2>&1 || true
  /usr/bin/xattr -dr com.apple.quarantine "/Applications/Mozenz" > /dev/null 2>&1 || true
fi

if [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ] && [ "$TARGET_VOLUME" = "/" ]; then
  CONSOLE_UID=`/usr/bin/id -u "$CONSOLE_USER"`
  /bin/launchctl bootstrap "gui/$CONSOLE_UID" "/Library/LaunchAgents/org.mozenz.inputmethod.Japanese.Converter.plist" > /dev/null 2>&1 || true
  /bin/launchctl bootstrap "gui/$CONSOLE_UID" "/Library/LaunchAgents/org.mozenz.inputmethod.Japanese.Renderer.plist" > /dev/null 2>&1 || true
  if [ "$COMMAND_LINE_INSTALL" != "1" ]; then
    /usr/bin/sudo -u "$CONSOLE_USER" "/Library/Input Methods/Mozenz.app/Contents/MacOS/Mozenz" --register_input_source > /dev/null 2>&1 || true
  fi
fi

/usr/bin/true
