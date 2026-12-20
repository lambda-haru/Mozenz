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
  buildAlertDiffPangoMarkup,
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
    const parent =
      typeof cur.get_transient_for === 'function'
        ? cur.get_transient_for()
        : null;
    if (!parent) {
      break;
    }
    cur = parent;
  }
  return cur;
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
    try {
      this._dbusImpl.export(Gio.DBus.session, DBUS_PATH);
    } catch (e) {
      console.error(`[Mozenz] Failed to export D-Bus object at ${DBUS_PATH}: ${e}`);
    }

    const ownFlags =
      Gio.BusNameOwnerFlags.ALLOW_REPLACEMENT |
      Gio.BusNameOwnerFlags.REPLACE;
    this._ownNameId = Gio.DBus.session.own_name(
      DBUS_NAME,
      ownFlags,
      () => {
        this._refreshFocusedApp(false);
      },
      () => {
        this._ownNameId = 0;
      }
    );

    this._focusWindowSignalId = global.display.connect(
      'notify::focus-window',
      () => this._onFocusChanged()
    );
    this._focusAppSignalId = this._tracker.connect(
      'notify::focus-app',
      () => this._onFocusChanged()
    );
    this._windowCreatedSignalId = global.display.connect(
      'window-created',
      (_display, win) => this._trackWindowLifecycle(win)
    );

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
    this._destroyPreeditOverlay();
    this._destroyThemeMonitoring();
    this._disconnectWindowSignals();

    if (this._windowCreatedSignalId) {
      global.display.disconnect(this._windowCreatedSignalId);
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
      global.display.disconnect(this._focusWindowSignalId);
      this._focusWindowSignalId = 0;
    }
    if (this._focusAppSignalId && this._tracker) {
      this._tracker.disconnect(this._focusAppSignalId);
      this._focusAppSignalId = 0;
    }

    if (this._ownNameId) {
      Gio.DBus.session.unown_name(this._ownNameId);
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
    this._refreshFocusedApp(false);
    return this._currentInfo?.app_name ?? '';
  }

  /**
   * D-Bus method: returns structured metadata about the focused application.
   *
   * @returns {Record<string, GLib.Variant>}
   */
  GetFocusedAppInfo() {
    this._refreshFocusedApp(false);
    return buildVariantDict(this._currentInfo ?? createEmptyAppInfo());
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
      if (this._stThemeSettings) {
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
    if (this._overlayBox?.visible && this._lastOverlayPayload?.visible) {
      this._renderPreeditOverlay(this._lastOverlayPayload);
    }
  }

  _isDarkThemeActive() {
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
    const palette = resolveOverlayPalette({
      isDark: this._isDarkThemeActive(),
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
    if (Clutter.Orientation?.VERTICAL !== undefined) {
      boxProps.orientation = Clutter.Orientation.VERTICAL;
    } else {
      boxProps.vertical = true;
    }

    this._overlayBox = new St.BoxLayout(boxProps);
    this._overlayHintLabel = new St.Label({
      visible: false,
      style:
        `color: ${palette.hintColor}; font-size: 9.5pt; font-weight: bold; margin-bottom: 3px;`,
    });
    this._overlayCompareLabel = new St.Label({
      visible: false,
      style: `color: ${palette.compareColor}; font-size: 10.5pt; margin-bottom: 4px;`,
    });
    this._overlayCompareLabel.clutter_text.ellipsize = Pango.EllipsizeMode.NONE;
    this._overlayCompareLabel.clutter_text.line_wrap = true;
    this._overlayCompareLabel.clutter_text.line_wrap_mode =
      Pango.WrapMode.WORD_CHAR;
    this._overlayPreeditLabel = new St.Label({
      style: `color: ${palette.preeditColor}; font-size: 12pt;`,
    });
    this._overlayPreeditLabel.clutter_text.ellipsize = Pango.EllipsizeMode.NONE;
    this._overlayPreeditLabel.clutter_text.line_wrap = true;
    this._overlayPreeditLabel.clutter_text.line_wrap_mode =
      Pango.WrapMode.WORD_CHAR;

    this._overlayBox.add_child(this._overlayHintLabel);
    this._overlayBox.add_child(this._overlayCompareLabel);
    this._overlayBox.add_child(this._overlayPreeditLabel);
    Main.layoutManager.addTopChrome(this._overlayBox);
  }

  _destroyPreeditOverlay() {
    if (!this._overlayBox) {
      return;
    }
    this._overlayBox.visible = false;
    try {
      Main.layoutManager.removeChrome(this._overlayBox);
    } catch (_e) {
      // Chrome may already have been detached on teardown.
    }
    this._overlayBox.destroy();
    this._overlayBox = null;
    this._overlayHintLabel = null;
    this._overlayCompareLabel = null;
    this._overlayPreeditLabel = null;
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
          width: Math.round(shellCursor.width),
          height: Math.round(shellCursor.height),
        });
        if (
          !global.stage.key_focus &&
          focusWindow &&
          typeof focusWindow.protocol_to_stage_rect === 'function'
        ) {
          rect = focusWindow.protocol_to_stage_rect(rect);
        }
        return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
      }
    }

    if (
      payload.cursorX !== 0 ||
      payload.cursorY !== 0 ||
      payload.cursorW > 0 ||
      payload.cursorH > 0
    ) {
      if (payload.cursorRelative && focusWindow) {
        const shellScale =
          St.ThemeContext.get_for_stage(global.stage).scale_factor || 1.0;
        const factor = shellScale / (payload.cursorScale || 1.0);
        let rect = new Mtk.Rectangle({
          x: Math.round(payload.cursorX * factor),
          y: Math.round(payload.cursorY * factor),
          width: Math.round(payload.cursorW * factor),
          height: Math.round(payload.cursorH * factor),
        });
        if (typeof focusWindow.protocol_to_stage_rect === 'function') {
          rect = focusWindow.protocol_to_stage_rect(rect);
        }
        const actor = focusWindow.get_compositor_private?.();
        if (actor) {
          rect.x += actor.x;
          rect.y += actor.y;
        }
        return {x: rect.x, y: rect.y, width: rect.width, height: rect.height};
      }

      let rect = new Mtk.Rectangle({
        x: Math.round(payload.cursorX),
        y: Math.round(payload.cursorY),
        width: Math.round(payload.cursorW),
        height: Math.round(payload.cursorH),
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

  _renderPreeditOverlay(payload) {
    if (!this._overlayBox || !this._overlayPreeditLabel) {
      return;
    }

    const isDark = this._isDarkThemeActive();
    const palette = resolveOverlayPalette({
      isDark,
      isLiveAlert: payload.isLiveAlert,
    });
    this._overlayBox.style =
      `background-color: ${palette.boxBg}; ` +
      `border: ${palette.boxBorder}; ` +
      'border-radius: 8px; padding: 6px 10px; max-width: 560px;';

    if (this._overlayHintLabel) {
      this._overlayHintLabel.style =
        `color: ${palette.hintColor}; font-size: 9.5pt; font-weight: bold; margin-bottom: 3px;`;
      if (payload.isLiveAlert && payload.hintText) {
        this._overlayHintLabel.set_text(payload.hintText);
        this._overlayHintLabel.visible = true;
      } else {
        this._overlayHintLabel.visible = false;
      }
    }

    if (this._overlayCompareLabel) {
      this._overlayCompareLabel.style =
        `color: ${palette.compareColor}; font-size: 10.5pt; margin-bottom: 4px;`;
      const diffMarkup = payload.isLiveAlert
        ? buildAlertDiffPangoMarkup(payload.alertDiffs, {isDark})
        : '';
      if (diffMarkup) {
        this._overlayCompareLabel.clutter_text.set_markup(diffMarkup);
        this._overlayCompareLabel.visible = true;
      } else {
        this._overlayCompareLabel.visible = false;
      }
    }

    this._overlayPreeditLabel.style = `color: ${palette.preeditColor}; font-size: 12pt;`;
    const markup = buildPreeditPangoMarkup(payload.segments, {
      isLiveAlert: payload.isLiveAlert,
      isDark,
    });
    this._overlayPreeditLabel.clutter_text.set_markup(markup);

    this._overlayBox.visible = true;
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
    this._overlayBox.set_position(pos.x, pos.y);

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
    if (!win || !this._lifecycleSignals || this._lifecycleSignals.has(win)) {
      return;
    }
    const winId = typeof win.get_id === 'function' ? win.get_id() : 0;
    const sigId = win.connect('unmanaged', () => {
      this._lifecycleSignals?.delete(win);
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

  _captureWindowSnapshot(window) {
    if (!window) {
      return null;
    }
    const rootWin = resolveRootWindow(window);
    const rootWindowId =
      rootWin && typeof rootWin.get_id === 'function' ? rootWin.get_id() : 0;
    const snapshot = this._extractWindowMetadata(window, rootWindowId);
    if (rootWin && rootWin !== window) {
      const resolved = resolveFocusedWindowInfo(snapshot, this._procReader);
      if (!resolved.app_name) {
        return this._extractWindowMetadata(rootWin, rootWindowId);
      }
    }
    return snapshot;
  }

  _disconnectWindowSignals() {
    if (this._trackedWindow && this._windowSignalIds.length > 0) {
      for (const id of this._windowSignalIds) {
        this._trackedWindow.disconnect(id);
      }
    }
    this._windowSignalIds = [];
    this._trackedWindow = null;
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
    this._windowSignalIds.push(
      window.connect('notify::wm-class', () => this._refreshFocusedApp(true)),
      window.connect('notify::gtk-application-id', () =>
        this._refreshFocusedApp(true)
      )
    );
  }

  _onFocusChanged() {
    this.ClearPreeditOverlay();
    const focusWindow = global.display.focus_window ?? null;
    this._rebindWindowSignals(focusWindow);
    this._refreshFocusedApp(true);
  }

  _refreshFocusedApp(emitSignal) {
    const focusWindow = global.display.focus_window ?? null;
    const snapshot = this._captureWindowSnapshot(focusWindow);
    const nextInfo = resolveFocusedWindowInfo(snapshot, this._procReader);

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
