// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

import Clutter from 'gi://Clutter';
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import Mtk from 'gi://Mtk';
import Pango from 'gi://Pango';
import Shell from 'gi://Shell';
import St from 'gi://St';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';

import {
  createEmptyAppInfo,
  isSameAppInfo,
  resolveFocusedWindowInfo,
} from './app_resolver.js';
import {
  buildPreeditPangoMarkup,
  computeOverlayPosition,
  normalizeOverlayPayload,
  resolveIsDarkTheme,
  resolveOverlayPalette,
} from './preedit_overlay_helper.js';

const DBUS_NAME = 'io.github.lambda_haru.Mozenz.AppTracker';
const DBUS_PATH = '/io/github/lambda_haru/Mozenz/AppTracker';
const DBUS_INTERFACE = 'io.github.lambda_haru.Mozenz.AppTracker';

const DBUS_INTERFACE_XML = `
<node>
  <interface name="${DBUS_INTERFACE}">
    <method name="GetFocusedApp">
      <arg name="appName" type="s" direction="out"/>
    </method>
    <method name="GetFocusedAppInfo">
      <arg name="info" type="a{sv}" direction="out"/>
    </method>
    <method name="SetPreeditOverlay">
      <arg name="segments" type="a(su)" direction="in"/>
      <arg name="meta" type="a{sv}" direction="in"/>
    </method>
    <method name="ClearPreeditOverlay"/>
    <signal name="FocusedAppChanged">
      <arg name="appName" type="s"/>
      <arg name="info" type="a{sv}"/>
    </signal>
    <signal name="WindowClosed">
      <arg name="windowId" type="t"/>
    </signal>
  </interface>
</node>
`;

/**
 * Walks the `transient_for` parent chain to locate the root owner window.
 *
 * @param {Meta.Window|null} window
 * @returns {Meta.Window|null}
 */
function resolveRootWindow(window) {
  let cur = window;
  const seen = new Set();
  for (let depth = 0; depth < 32 && cur; depth++) {
    if (seen.has(cur)) {
      break;
    }
    seen.add(cur);
    let parent = null;
    try {
      parent =
        typeof cur.get_transient_for === 'function'
          ? cur.get_transient_for()
          : null;
    } catch (_e) {
      break;
    }
    if (!parent) {
      break;
    }
    cur = parent;
  }
  return cur;
}

function isTrackableLifecycleWindow(win) {
  if (!win) {
    return false;
  }
  try {
    if (typeof win.is_override_redirect === 'function' && win.is_override_redirect()) {
      return false;
    }
    if (typeof win.get_window_type === 'function') {
      const wtype = win.get_window_type();
      if (
        wtype === Meta.WindowType.DESKTOP ||
        wtype === Meta.WindowType.DOCK ||
        wtype === Meta.WindowType.SPLASHSCREEN ||
        wtype === Meta.WindowType.DROPDOWN_MENU ||
        wtype === Meta.WindowType.POPUP_MENU ||
        wtype === Meta.WindowType.TOOLTIP ||
        wtype === Meta.WindowType.NOTIFICATION ||
        wtype === Meta.WindowType.COMBO ||
        wtype === Meta.WindowType.DND
      ) {
        return false;
      }
    }
  } catch (_e) {
    return false;
  }
  return true;
}

/**
 * Converts a plain app-info record into a `a{sv}` dictionary of `GLib.Variant`s.
 * Window titles are intentionally omitted for privacy.
 *
 * @param {object} info
 * @returns {Record<string, GLib.Variant>}
 */
function buildVariantDict(info) {
  return {
    app_name: GLib.Variant.new_string(info.app_name ?? ''),
    process_name: GLib.Variant.new_string(info.process_name ?? ''),
    wm_class: GLib.Variant.new_string(info.wm_class ?? ''),
    wm_class_instance: GLib.Variant.new_string(info.wm_class_instance ?? ''),
    app_id: GLib.Variant.new_string(info.app_id ?? ''),
    gtk_application_id: GLib.Variant.new_string(info.gtk_application_id ?? ''),
    sandboxed_app_id: GLib.Variant.new_string(info.sandboxed_app_id ?? ''),
    pid: GLib.Variant.new_int32(info.pid ?? 0),
    window_id: GLib.Variant.new_uint64(info.window_id ?? 0),
    is_wayland: GLib.Variant.new_boolean(Boolean(info.is_wayland)),
  };
}

export default class MozenzAppTrackerExtension extends Extension {
  enable() {
    this._textDecoder = new TextDecoder('utf-8');
    this._tracker = Shell.WindowTracker.get_default();
    this._trackedWindow = null;
    this._windowSignalIds = [];
    this._lifecycleSignals = new Map();
    this._currentInfo = createEmptyAppInfo();

    this._procReader = {
      readExeTarget: (pid) => this._readExeTarget(pid),
      readComm: (pid) => this._readComm(pid),
    };
    this._lastOverlayPayload = null;
    this._initThemeMonitoring();
    this._createPreeditOverlay();

    this._dbusImpl = Gio.DBusExportedObject.wrapJSObject(
      DBUS_INTERFACE_XML,
      this
    );
    let dbusExported = false;
    try {
      this._dbusImpl.export(Gio.DBus.session, DBUS_PATH);
      dbusExported = true;
    } catch (e) {
      console.error(`[Mozenz] Failed to export D-Bus object at ${DBUS_PATH}: ${e}`);
      try {
        this._dbusImpl.run_dispose?.();
      } catch (_disposeErr) {
        // Ignore dispose failure.
      }
      this._dbusImpl = null;
    }

    this._ownNameId = 0;
    if (dbusExported) {
      const ownFlags =
        Gio.BusNameOwnerFlags.ALLOW_REPLACEMENT |
        Gio.BusNameOwnerFlags.REPLACE;
      this._ownNameId = Gio.DBus.session.own_name(
        DBUS_NAME,
        ownFlags,
        () => {
          if (!this._dbusImpl) {
            return;
          }
          this._refreshFocusedApp(false);
        },
        () => {
          // Do not clear _ownNameId here; GLib still requires unown_name()
          // in disable() to release the bus watcher and avoid leaking `this`.
        }
      );
    }

    this._focusWindowSignalId = global.display.connect(
      'notify::focus-window',
      () => this._onFocusChanged()
    );
    this._focusAppSignalId = this._tracker.connect(
      'notify::focus-app',
      () => this._onFocusAppChanged()
    );
    this._windowCreatedSignalId = global.display.connect(
      'window-created',
      (_display, win) => this._trackWindowLifecycle(win)
    );
    this._overviewShowingSignalId = Main.overview?.connect?.('showing', () => {
      this.ClearPreeditOverlay();
      this._refreshFocusedApp(true);
    }) ?? 0;
    this._overviewHiddenSignalId = Main.overview?.connect?.('hidden', () => {
      this._refreshFocusedApp(true);
    }) ?? 0;

    const existingWindows =
      typeof global.display.list_all_windows === 'function'
        ? global.display.list_all_windows()
        : global.get_window_actors().map((actor) => actor.meta_window);
    for (const win of existingWindows) {
      this._trackWindowLifecycle(win);
    }

    this._rebindWindowSignals(global.display.focus_window ?? null);
    this._refreshFocusedApp(false);
  }

  disable() {
    this._lastOverlayPayload = null;
    try {
      this._destroyPreeditOverlay();
    } catch (_e) {
      // Ignore overlay teardown failure.
    }
    try {
      this._destroyThemeMonitoring();
    } catch (_e) {
      // Ignore theme monitoring teardown failure.
    }
    this._disconnectWindowSignals();

    if (this._overviewShowingSignalId && Main.overview) {
      try {
        Main.overview.disconnect(this._overviewShowingSignalId);
      } catch (_e) {}
      this._overviewShowingSignalId = 0;
    }
    if (this._overviewHiddenSignalId && Main.overview) {
      try {
        Main.overview.disconnect(this._overviewHiddenSignalId);
      } catch (_e) {}
      this._overviewHiddenSignalId = 0;
    }

    if (this._windowCreatedSignalId) {
      try {
        global.display.disconnect(this._windowCreatedSignalId);
      } catch (_e) {}
      this._windowCreatedSignalId = 0;
    }
    if (this._lifecycleSignals) {
      for (const [win, sigId] of this._lifecycleSignals.entries()) {
        try {
          win.disconnect(sigId);
        } catch (_e) {
          // Window may already be finalized.
        }
      }
      this._lifecycleSignals.clear();
      this._lifecycleSignals = null;
    }

    if (this._focusWindowSignalId) {
      try {
        global.display.disconnect(this._focusWindowSignalId);
      } catch (_e) {}
      this._focusWindowSignalId = 0;
    }
    if (this._focusAppSignalId && this._tracker) {
      try {
        this._tracker.disconnect(this._focusAppSignalId);
      } catch (_e) {}
      this._focusAppSignalId = 0;
    }

    if (this._ownNameId) {
      try {
        Gio.DBus.session.unown_name(this._ownNameId);
      } catch (_e) {}
      this._ownNameId = 0;
    }

    if (this._dbusImpl) {
      try {
        this._dbusImpl.unexport();
      } catch (e) {
        console.error(`[Mozenz] Failed to unexport D-Bus object: ${e}`);
      }
      this._dbusImpl.run_dispose?.();
      this._dbusImpl = null;
    }

    this._tracker = null;
    this._procReader = null;
    this._textDecoder = null;
    this._currentInfo = null;
  }

  /**
   * D-Bus method: returns the resolved primary focused application name.
   * Refreshes synchronously from current window state to guarantee freshness.
   *
   * @returns {string}
   */
  GetFocusedApp() {
    try {
      this._refreshFocusedApp(false);
      return this._currentInfo?.app_name ?? '';
    } catch (e) {
      console.error(`[Mozenz] GetFocusedApp failed: ${e}`);
      return '';
    }
  }

  /**
   * D-Bus method: returns structured metadata about the focused application.
   *
   * @returns {Record<string, GLib.Variant>}
   */
  GetFocusedAppInfo() {
    try {
      this._refreshFocusedApp(false);
      return buildVariantDict(this._currentInfo ?? createEmptyAppInfo());
    } catch (e) {
      console.error(`[Mozenz] GetFocusedAppInfo failed: ${e}`);
      return buildVariantDict(createEmptyAppInfo());
    }
  }

  /**
   * D-Bus method: updates and shows the floating preedit highlight overlay near
   * the current text cursor when one or more segments are highlighted.
   *
   * @param {Array<[string, number]>} segments
   * @param {Record<string, *>} meta
   */
  SetPreeditOverlay(segments, meta) {
    try {
      const payload = normalizeOverlayPayload(segments, meta);
      if (!payload.visible) {
        this.ClearPreeditOverlay();
        return;
      }
      this._lastOverlayPayload = payload;
      this._renderPreeditOverlay(payload);
    } catch (e) {
      console.error(`[Mozenz] SetPreeditOverlay failed: ${e}`);
    }
  }

  /**
   * D-Bus method: hides the floating preedit highlight overlay.
   */
  ClearPreeditOverlay() {
    this._lastOverlayPayload = null;
    this._lastOverlayPos = null;
    this._lastOverlayCursorKey = null;
    if (this._overlayBox) {
      this._overlayBox.visible = false;
    }
  }

  _initThemeMonitoring() {
    this._stThemeSettings = null;
    this._stThemeSignalId = 0;
    this._interfaceSettings = null;
    this._interfaceColorSignalId = 0;
    this._interfaceGtkThemeSignalId = 0;

    try {
      this._stThemeSettings = St.Settings.get();
      if (this._stThemeSettings && 'color_scheme' in this._stThemeSettings) {
        this._stThemeSignalId = this._stThemeSettings.connect(
          'notify::color-scheme',
          () => this._onSystemThemeChanged()
        );
      }
    } catch (_e) {
      this._stThemeSettings = null;
    }

    try {
      this._interfaceSettings = new Gio.Settings({
        schema_id: 'org.gnome.desktop.interface',
      });
      this._interfaceColorSignalId = this._interfaceSettings.connect(
        'changed::color-scheme',
        () => this._onSystemThemeChanged()
      );
      this._interfaceGtkThemeSignalId = this._interfaceSettings.connect(
        'changed::gtk-theme',
        () => this._onSystemThemeChanged()
      );
    } catch (_e) {
      this._interfaceSettings = null;
    }
    this._isDarkTheme = this._computeIsDarkTheme();
  }

  _destroyThemeMonitoring() {
    if (this._stThemeSettings && this._stThemeSignalId) {
      try {
        this._stThemeSettings.disconnect(this._stThemeSignalId);
      } catch (_e) {
        // Settings object may already be finalized.
      }
    }
    this._stThemeSignalId = 0;
    this._stThemeSettings = null;

    if (this._interfaceSettings) {
      for (const sigId of [
        this._interfaceColorSignalId,
        this._interfaceGtkThemeSignalId,
      ]) {
        if (sigId) {
          try {
            this._interfaceSettings.disconnect(sigId);
          } catch (_e) {
            // Ignore teardown errors.
          }
        }
      }
    }
    this._interfaceColorSignalId = 0;
    this._interfaceGtkThemeSignalId = 0;
    this._interfaceSettings = null;
  }

  _onSystemThemeChanged() {
    this._isDarkTheme = this._computeIsDarkTheme();
    this._appliedStyleKey = '';
    if (this._overlayBox?.visible && this._lastOverlayPayload?.visible) {
      this._renderPreeditOverlay(this._lastOverlayPayload);
    }
  }

  _computeIsDarkTheme() {
    let colorScheme = '';
    if (this._stThemeSettings && 'color_scheme' in this._stThemeSettings) {
      const val = this._stThemeSettings.color_scheme;
      if (St.SystemColorScheme?.PREFER_DARK !== undefined &&
          val === St.SystemColorScheme.PREFER_DARK) {
        colorScheme = 'prefer-dark';
      } else if (St.SystemColorScheme?.PREFER_LIGHT !== undefined &&
          val === St.SystemColorScheme.PREFER_LIGHT) {
        colorScheme = 'prefer-light';
      }
    }
    let gtkTheme = '';
    if (this._interfaceSettings) {
      try {
        if (!colorScheme) {
          colorScheme = this._interfaceSettings.get_string('color-scheme') ?? '';
        }
        gtkTheme = this._interfaceSettings.get_string('gtk-theme') ?? '';
      } catch (_e) {
        // Fall back gracefully if keys are unavailable.
      }
    }
    return resolveIsDarkTheme({colorScheme, gtkTheme});
  }

  _createPreeditOverlay() {
    this._destroyPreeditOverlay();
    this._appliedStyleKey = '';
    this._lastHintText = null;
    this._lastDiffStructureKey = null;
    this._diffWidgets = [];
    this._diffItemSeps = [];
    this._lastDiffThemeTag = '';
    this._lastPreeditMarkup = null;
    this._lastOverlayPos = null;
    this._lastOverlayCursorKey = null;
    const isDark = this._isDarkTheme ?? this._computeIsDarkTheme();
    const palette = resolveOverlayPalette({
      isDark,
      isLiveAlert: false,
    });
    const boxProps = {
      reactive: false,
      can_focus: false,
      visible: false,
      style:
        `background-color: ${palette.boxBg}; ` +
        `border: ${palette.boxBorder}; ` +
        'border-radius: 8px; padding: 6px 10px; max-width: 560px;',
    };
    if (
      'orientation' in St.BoxLayout.prototype &&
      Clutter.Orientation?.VERTICAL !== undefined
    ) {
      boxProps.orientation = Clutter.Orientation.VERTICAL;
    } else {
      boxProps.vertical = true;
    }

    this._overlayBox = new St.BoxLayout(boxProps);
    this._overlayDestroySignalId = this._overlayBox.connect('destroy', () => {
      this._overlayDestroySignalId = 0;
      this._overlayBox = null;
      this._overlayHintLabel = null;
      this._overlayCompareBox = null;
      this._overlayPreeditLabel = null;
      this._appliedStyleKey = '';
      this._lastHintText = null;
      this._lastDiffStructureKey = null;
      this._diffWidgets = [];
      this._diffItemSeps = [];
      this._lastDiffThemeTag = '';
      this._lastPreeditMarkup = null;
      this._lastOverlayPos = null;
      this._lastOverlayCursorKey = null;
    });
    this._overlayHintLabel = new St.Label({
      visible: false,
      style:
        `color: ${palette.hintColor}; font-size: 9.5pt; font-weight: bold; margin-bottom: 3px;`,
    });
    const compareProps = {
      visible: false,
      style: 'margin-bottom: 4px;',
    };
    if (
      'orientation' in St.BoxLayout.prototype &&
      Clutter.Orientation?.VERTICAL !== undefined
    ) {
      compareProps.orientation = Clutter.Orientation.VERTICAL;
    } else {
      compareProps.vertical = true;
    }
    this._overlayCompareBox = new St.BoxLayout(compareProps);
    this._diffWidgets = [];
    this._diffItemSeps = [];
    this._lastDiffThemeTag = '';
    this._lastDiffStructureKey = null;
    this._lastOverlayPos = null;
    this._lastOverlayCursorKey = null;
    this._overlayPreeditLabel = new St.Label({
      style: `color: ${palette.preeditColor}; font-size: 12pt;`,
    });
    this._overlayPreeditLabel.clutter_text.ellipsize = Pango.EllipsizeMode.NONE;
    this._overlayPreeditLabel.clutter_text.line_wrap = true;
    this._overlayPreeditLabel.clutter_text.line_wrap_mode =
      Pango.WrapMode.WORD_CHAR;

    this._overlayBox.add_child(this._overlayHintLabel);
    this._overlayBox.add_child(this._overlayCompareBox);
    this._overlayBox.add_child(this._overlayPreeditLabel);
    Main.uiGroup.add_child(this._overlayBox);
  }

  _destroyPreeditOverlay() {
    const box = this._overlayBox;
    this._overlayBox = null;
    this._overlayHintLabel = null;
    this._overlayCompareBox = null;
    this._overlayPreeditLabel = null;
    this._appliedStyleKey = '';
    this._lastHintText = null;
    this._lastDiffStructureKey = null;
    this._diffWidgets = [];
    this._lastPreeditMarkup = null;
    this._lastOverlayPos = null;
    this._lastOverlayCursorKey = null;
    if (!box) {
      return;
    }
    if (this._overlayDestroySignalId) {
      try {
        box.disconnect(this._overlayDestroySignalId);
      } catch (_e) {}
      this._overlayDestroySignalId = 0;
    }
    try {
      box.visible = false;
      const parent = box.get_parent?.();
      if (parent) {
        parent.remove_child(box);
      }
      box.destroy();
    } catch (_e) {
      // Actor may already have been destroyed during shell shutdown.
    }
  }

  _resolveCursorStageRect(payload) {
    const focusWindow = global.display.focus_window ?? null;

    if (payload.useShellCursor && Main.inputMethod?._cursorRect) {
      const shellCursor = Main.inputMethod._cursorRect;
      if (
        shellCursor.x !== 0 ||
        shellCursor.y !== 0 ||
        shellCursor.width > 0 ||
        shellCursor.height > 0
      ) {
        let rect = new Mtk.Rectangle({
          x: Math.round(shellCursor.x),
          y: Math.round(shellCursor.y),
          width: Math.max(0, Math.round(shellCursor.width)),
          height: Math.max(0, Math.round(shellCursor.height)),
        });
        if (
          !global.stage.key_focus &&
          focusWindow &&
          typeof focusWindow.protocol_to_stage_rect === 'function'
        ) {
          rect = focusWindow.protocol_to_stage_rect(rect);
        }
        // Guard against stale Main.inputMethod._cursorRect from a prior window.
        let cursorPlausible = true;
        if (focusWindow && typeof focusWindow.get_frame_rect === 'function') {
          const frame = focusWindow.get_frame_rect();
          const margin = 200;
          if (
            rect.x < frame.x - margin ||
            rect.x > frame.x + frame.width + margin ||
            rect.y < frame.y - margin ||
            rect.y > frame.y + frame.height + margin
          ) {
            cursorPlausible = false;
          }
        }
        if (cursorPlausible) {
          return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
        }
      }
    }

    if (
      payload.cursorX !== 0 ||
      payload.cursorY !== 0 ||
      payload.cursorW > 0 ||
      payload.cursorH > 0
    ) {
      if (payload.cursorRelative) {
        if (!focusWindow) {
          return null;
        }
        const actor = focusWindow.get_compositor_private?.();
        if (!actor) {
          if (typeof focusWindow.get_frame_rect === 'function') {
            const frame = focusWindow.get_frame_rect();
            return {
              x: frame.x + Math.round(frame.width * 0.2),
              y: frame.y + Math.round(frame.height * 0.15),
              width: 1,
              height: 20,
            };
          }
          return null;
        }
        const resourceScale =
          typeof actor.get_resource_scale === 'function'
            ? actor.get_resource_scale()
            : 0;
        const shellScale =
          resourceScale > 0
            ? resourceScale
            : St.ThemeContext.get_for_stage(global.stage).scale_factor || 1.0;
        const factor = shellScale / (payload.cursorScale || 1.0);
        let rect = new Mtk.Rectangle({
          x: Math.round(payload.cursorX * factor),
          y: Math.round(payload.cursorY * factor),
          width: Math.max(0, Math.round(payload.cursorW * factor)),
          height: Math.max(0, Math.round(payload.cursorH * factor)),
        });
        if (typeof focusWindow.protocol_to_stage_rect === 'function') {
          rect = focusWindow.protocol_to_stage_rect(rect);
        }
        rect.x += actor.x;
        rect.y += actor.y;
        return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
      }

      let rect = new Mtk.Rectangle({
        x: Math.round(payload.cursorX),
        y: Math.round(payload.cursorY),
        width: Math.max(0, Math.round(payload.cursorW)),
        height: Math.max(0, Math.round(payload.cursorH)),
      });
      if (
        focusWindow &&
        typeof focusWindow.protocol_to_stage_rect === 'function'
      ) {
        rect = focusWindow.protocol_to_stage_rect(rect);
      }
      return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
    }

    if (focusWindow && typeof focusWindow.get_frame_rect === 'function') {
      const frame = focusWindow.get_frame_rect();
      return {
        x: frame.x + Math.round(frame.width * 0.2),
        y: frame.y + Math.round(frame.height * 0.15),
        width: 1,
        height: 20,
      };
    }

    return null;
  }

  _updateComparePills(alertDiffs, palette, isDark) {
    if (!this._overlayCompareBox) {
      return false;
    }
    const validDiffs = Array.isArray(alertDiffs)
      ? alertDiffs.filter(
          (d) =>
            d &&
            (String(d.zenzai ?? '').length > 0 ||
              String(d.gru ?? '').length > 0)
        )
      : [];
    if (validDiffs.length === 0) {
      this._overlayCompareBox.visible = false;
      return false;
    }

    const structureKey = JSON.stringify(
      validDiffs.map((d) => [
        d.leftLabel || 'Zenz',
        d.zenzai || '(省略)',
        d.rightLabel || 'GRU',
        d.gru || '(省略)',
      ])
    );
    const themeTag = isDark ? '1' : '0';
    let layoutChanged = false;

    if (this._lastDiffStructureKey !== structureKey) {
      this._overlayCompareBox.destroy_all_children();
      this._diffWidgets = [];
      this._diffItemSeps = [];
      this._lastDiffThemeTag = themeTag;
      this._lastDiffStructureKey = structureKey;
      layoutChanged = true;

      const makeHBox = (extraStyle = '') => {
        const props = extraStyle ? {style: extraStyle} : {};
        if (
          'orientation' in St.BoxLayout.prototype &&
          Clutter.Orientation?.HORIZONTAL !== undefined
        ) {
          props.orientation = Clutter.Orientation.HORIZONTAL;
        } else {
          props.vertical = false;
        }
        return new St.BoxLayout(props);
      };

      let curRow = null;
      let curRowChars = 0;
      const MAX_ROW_CHARS = 28;
      for (let i = 0; i < validDiffs.length; i++) {
        const d = validDiffs[i];
        const leftLabel = d.leftLabel || 'Zenz';
        const leftVal = d.zenzai || '(省略)';
        const rightLabel = d.rightLabel || 'GRU';
        const rightVal = d.gru || '(省略)';
        const estChars =
          leftLabel.length +
          leftVal.length +
          rightLabel.length +
          rightVal.length +
          6;
        if (!curRow || (curRowChars > 0 && curRowChars + estChars > MAX_ROW_CHARS)) {
          curRow = makeHBox(curRow ? 'margin-top: 3px;' : '');
          this._overlayCompareBox.add_child(curRow);
          curRowChars = 0;
        } else {
          const itemSep = new St.Label({
            text: '/',
            style: `color: ${palette.sepColor}; font-size: 10.5pt; margin: 0 7px;`,
          });
          curRow.add_child(itemSep);
          this._diffItemSeps.push(itemSep);
        }
        curRowChars += estChars;

        const leftBox = makeHBox();
        const leftBadge = new St.Label({text: leftLabel});
        const leftValLabel = new St.Label({text: leftVal});
        leftBox.add_child(leftBadge);
        leftBox.add_child(leftValLabel);

        const sepLabel = new St.Label({
          text: '|',
          style: `color: ${palette.sepColor}; font-size: 10.5pt; margin: 0 6px;`,
        });

        const rightBox = makeHBox();
        const rightBadge = new St.Label({text: rightLabel});
        const rightValLabel = new St.Label({text: rightVal});
        rightBox.add_child(rightBadge);
        rightBox.add_child(rightValLabel);

        curRow.add_child(leftBox);
        curRow.add_child(sepLabel);
        curRow.add_child(rightBox);

        this._diffWidgets.push({
          leftBox,
          leftBadge,
          leftValLabel,
          rightBox,
          rightBadge,
          rightValLabel,
          sepLabel,
          hasLeftText: Boolean(d.zenzai),
          hasRightText: Boolean(d.gru),
          appliedState: '',
        });
      }
    }

    const applySideStyle = (
      box,
      badge,
      valLabel,
      pillBg,
      pillFg,
      isActive,
      isMuted,
      hasText
    ) => {
      const boxBg = isActive ? palette.highlightBg : 'transparent';
      const badgeBg = isActive ? 'transparent' : pillBg;
      const badgeFg = isActive ? palette.highlightFg : pillFg;
      const valFg = isActive
        ? palette.highlightFg
        : isMuted || !hasText
          ? palette.mutedColor
          : palette.valueColor;
      box.style =
        `background-color: ${boxBg}; border-radius: 4px; padding: 1px 5px;`;
      badge.style =
        `background-color: ${badgeBg}; color: ${badgeFg}; ` +
        'font-size: 9.5pt; font-weight: bold; border-radius: 3px; padding: 0 4px;';
      valLabel.style =
        `color: ${valFg}; font-size: 10.5pt; font-weight: bold; margin-left: 4px;`;
    };

    for (let i = 0; i < validDiffs.length && i < this._diffWidgets.length; i++) {
      const d = validDiffs[i];
      const w = this._diffWidgets[i];
      const activeSide =
        d.activeSide === 1 || d.activeSide === 2 ? d.activeSide : 0;
      const stateKey = `${themeTag}:${activeSide}`;
      if (w.appliedState === stateKey) {
        continue;
      }
      applySideStyle(
        w.leftBox,
        w.leftBadge,
        w.leftValLabel,
        palette.leftPillBg,
        palette.leftPillFg,
        activeSide === 1,
        activeSide === 2,
        w.hasLeftText
      );
      applySideStyle(
        w.rightBox,
        w.rightBadge,
        w.rightValLabel,
        palette.rightPillBg,
        palette.rightPillFg,
        activeSide === 2,
        activeSide === 1,
        w.hasRightText
      );
      w.sepLabel.style =
        `color: ${palette.sepColor}; font-size: 10.5pt; margin: 0 6px;`;
      w.appliedState = stateKey;
    }

    if (this._lastDiffThemeTag !== themeTag) {
      for (const itemSep of this._diffItemSeps) {
        itemSep.style = `color: ${palette.sepColor}; font-size: 10.5pt; margin: 0 7px;`;
      }
      this._lastDiffThemeTag = themeTag;
    }

    this._overlayCompareBox.visible = true;
    return layoutChanged;
  }

  _renderPreeditOverlay(payload) {
    if (!this._overlayBox || !this._overlayPreeditLabel) {
      return;
    }

    const isDark = this._isDarkTheme ?? this._computeIsDarkTheme();
    const palette = resolveOverlayPalette({
      isDark,
      isLiveAlert: payload.isLiveAlert,
    });
    const styleKey = `${isDark ? '1' : '0'}:${payload.isLiveAlert ? '1' : '0'}`;
    let layoutChanged = false;
    if (this._appliedStyleKey !== styleKey) {
      this._overlayBox.style =
        `background-color: ${palette.boxBg}; ` +
        `border: ${palette.boxBorder}; ` +
        'border-radius: 8px; padding: 6px 10px; max-width: 560px;';
      if (this._overlayHintLabel) {
        this._overlayHintLabel.style =
          `color: ${palette.hintColor}; font-size: 9.5pt; font-weight: bold; margin-bottom: 3px;`;
      }
      if (this._overlayCompareBox) {
        this._overlayCompareBox.style = 'margin-bottom: 4px;';
      }
      this._overlayPreeditLabel.style =
        `color: ${palette.preeditColor}; font-size: 12pt;`;
      this._appliedStyleKey = styleKey;
      layoutChanged = true;
    }

    if (this._overlayHintLabel) {
      const nextHint = payload.isLiveAlert && payload.hintText ? payload.hintText : '';
      if (nextHint) {
        if (this._lastHintText !== nextHint) {
          this._overlayHintLabel.set_text(nextHint);
          this._lastHintText = nextHint;
          layoutChanged = true;
        }
        if (!this._overlayHintLabel.visible) {
          this._overlayHintLabel.visible = true;
          layoutChanged = true;
        }
      } else if (this._overlayHintLabel.visible) {
        this._overlayHintLabel.visible = false;
        layoutChanged = true;
      }
    }

    if (this._overlayCompareBox) {
      const wasCompareVisible = this._overlayCompareBox.visible;
      if (payload.isLiveAlert) {
        if (this._updateComparePills(payload.alertDiffs, palette, isDark)) {
          layoutChanged = true;
        }
      } else {
        this._overlayCompareBox.visible = false;
      }
      if (wasCompareVisible !== this._overlayCompareBox.visible) {
        layoutChanged = true;
      }
    }

    const markup = buildPreeditPangoMarkup(payload.segments, {
      isLiveAlert: payload.isLiveAlert,
      isDark,
      palette,
    });
    if (this._lastPreeditMarkup !== markup) {
      this._overlayPreeditLabel.clutter_text.set_markup(markup);
      this._lastPreeditMarkup = markup;
      layoutChanged = true;
    }

    const wasVisible = this._overlayBox.visible;
    this._overlayBox.visible = true;
    const cursorKey = [
      payload.useShellCursor ? '1' : '0',
      payload.cursorRelative ? '1' : '0',
      payload.cursorX,
      payload.cursorY,
      payload.cursorW,
      payload.cursorH,
      payload.cursorScale,
      payload.hasCandidateWindow ? '1' : '0',
    ].join(':');
    if (
      !wasVisible ||
      layoutChanged ||
      this._lastOverlayCursorKey !== cursorKey ||
      !this._lastOverlayPos
    ) {
      const [, natWidth] = this._overlayBox.get_preferred_width(-1);
      const [, natHeight] = this._overlayBox.get_preferred_height(natWidth);

      const cursorRect = this._resolveCursorStageRect(payload);
      let monitorRect = Main.layoutManager.primaryMonitor ?? {
        x: 0,
        y: 0,
        width: 1920,
        height: 1080,
      };
      if (cursorRect) {
        const mtkCursor = new Mtk.Rectangle({
          x: Math.round(cursorRect.x),
          y: Math.round(cursorRect.y),
          width: Math.max(1, Math.round(cursorRect.width)),
          height: Math.max(1, Math.round(cursorRect.height)),
        });
        const monIdx = global.display.get_monitor_index_for_rect(mtkCursor);
        if (monIdx >= 0 && monIdx < Main.layoutManager.monitors.length) {
          monitorRect = Main.layoutManager.monitors[monIdx];
        }
      }

      const pos = computeOverlayPosition(
        cursorRect,
        {width: natWidth, height: natHeight},
        monitorRect,
        {preferAbove: payload.hasCandidateWindow}
      );
      if (
        !this._lastOverlayPos ||
        this._lastOverlayPos.x !== pos.x ||
        this._lastOverlayPos.y !== pos.y
      ) {
        this._overlayBox.set_position(pos.x, pos.y);
        this._lastOverlayPos = {x: pos.x, y: pos.y};
      }
      this._lastOverlayCursorKey = cursorKey;
    }

    if (!wasVisible) {
      const parent = this._overlayBox.get_parent();
      if (parent) {
        const {keyboardBox} = Main.layoutManager;
        if (keyboardBox && keyboardBox.get_parent() === parent) {
          parent.set_child_above_sibling(this._overlayBox, keyboardBox);
        } else {
          parent.set_child_above_sibling(this._overlayBox, null);
        }
      }
    }
  }

  _readExeTarget(pid) {
    try {
      return GLib.file_read_link(`/proc/${pid}/exe`);
    } catch (_e) {
      return null;
    }
  }

  _readComm(pid) {
    try {
      const [ok, bytes] = GLib.file_get_contents(`/proc/${pid}/comm`);
      if (!ok || !bytes || !this._textDecoder) {
        return null;
      }
      return this._textDecoder.decode(bytes);
    } catch (_e) {
      return null;
    }
  }

  _trackWindowLifecycle(win) {
    if (
      !win ||
      !this._lifecycleSignals ||
      this._lifecycleSignals.has(win) ||
      !isTrackableLifecycleWindow(win)
    ) {
      return;
    }
    const winId = typeof win.get_id === 'function' ? win.get_id() : 0;
    const sigId = win.connect('unmanaged', () => {
      this._lifecycleSignals?.delete(win);
      try {
        win.disconnect(sigId);
      } catch (_e) {}
      if (win === this._trackedWindow) {
        this._disconnectWindowSignals();
      }
      if (winId > 0 && this._dbusImpl) {
        try {
          this._dbusImpl.emit_signal(
            'WindowClosed',
            new GLib.Variant('(t)', [winId])
          );
        } catch (e) {
          console.error(`[Mozenz] Failed to emit WindowClosed: ${e}`);
        }
      }
    });
    this._lifecycleSignals.set(win, sigId);
  }

  _extractWindowMetadata(window, rootWindowId) {
    let appId = '';
    const shellApp = this._tracker ? this._tracker.get_window_app(window) : null;
    if (shellApp && !(shellApp.is_window_backed && shellApp.is_window_backed())) {
      appId = shellApp.get_id?.() ?? '';
    }
    const isWayland =
      typeof window.get_client_type === 'function'
        ? window.get_client_type() === Meta.WindowClientType.WAYLAND
        : true;

    return {
      pid: typeof window.get_pid === 'function' ? window.get_pid() : 0,
      window_id: rootWindowId,
      wm_class: typeof window.get_wm_class === 'function' ? (window.get_wm_class() ?? '') : '',
      wm_class_instance:
        typeof window.get_wm_class_instance === 'function'
          ? (window.get_wm_class_instance() ?? '')
          : '',
      gtk_application_id:
        typeof window.get_gtk_application_id === 'function'
          ? (window.get_gtk_application_id() ?? '')
          : '',
      sandboxed_app_id:
        typeof window.get_sandboxed_app_id === 'function'
          ? (window.get_sandboxed_app_id() ?? '')
          : '',
      app_id: appId,
      is_wayland: isWayland,
    };
  }

  _resolveFocusWindowInfo(window) {
    if (!window) {
      return createEmptyAppInfo();
    }
    const rootWin = resolveRootWindow(window);
    const rootWindowId =
      rootWin && typeof rootWin.get_id === 'function' ? rootWin.get_id() : 0;
    const snapshot = this._extractWindowMetadata(window, rootWindowId);
    const resolved = resolveFocusedWindowInfo(snapshot, this._procReader);
    if (rootWin && rootWin !== window && !resolved.app_name) {
      const rootSnapshot = this._extractWindowMetadata(rootWin, rootWindowId);
      return resolveFocusedWindowInfo(rootSnapshot, this._procReader);
    }
    return resolved;
  }

  _disconnectWindowSignals() {
    const win = this._trackedWindow;
    const ids = this._windowSignalIds;
    this._windowSignalIds = [];
    this._trackedWindow = null;
    if (win && ids.length > 0) {
      for (const id of ids) {
        try {
          win.disconnect(id);
        } catch (_e) {
          // Window may already be finalized/disposed.
        }
      }
    }
  }

  _rebindWindowSignals(window) {
    if (window === this._trackedWindow) {
      return;
    }
    this._disconnectWindowSignals();
    if (!window) {
      return;
    }
    this._trackedWindow = window;
    try {
      this._windowSignalIds.push(
        window.connect('notify::wm-class', () => this._refreshFocusedApp(true))
      );
      this._windowSignalIds.push(
        window.connect('notify::gtk-application-id', () =>
          this._refreshFocusedApp(true)
        )
      );
    } catch (_e) {
      this._disconnectWindowSignals();
    }
  }

  _onFocusChanged() {
    const focusWindow = global.display.focus_window ?? null;
    if (focusWindow !== this._trackedWindow) {
      this.ClearPreeditOverlay();
    }
    this._rebindWindowSignals(focusWindow);
    this._refreshFocusedApp(true);
  }

  _onFocusAppChanged() {
    const focusWindow = global.display.focus_window ?? null;
    if (focusWindow !== this._trackedWindow) {
      this.ClearPreeditOverlay();
      this._rebindWindowSignals(focusWindow);
    }
    this._refreshFocusedApp(true);
  }

  _refreshFocusedApp(emitSignal) {
    const focusWindow = Main.overview?.visible
      ? null
      : (global.display.focus_window ?? null);
    const nextInfo = this._resolveFocusWindowInfo(focusWindow);

    if (isSameAppInfo(this._currentInfo, nextInfo)) {
      return;
    }

    this._currentInfo = nextInfo;

    if (emitSignal && this._dbusImpl) {
      try {
        this._dbusImpl.emit_signal(
          'FocusedAppChanged',
          new GLib.Variant('(sa{sv})', [
            nextInfo.app_name,
            buildVariantDict(nextInfo),
          ])
        );
      } catch (e) {
        console.error(`[Mozenz] Failed to emit FocusedAppChanged signal: ${e}`);
      }
    }
  }
}
