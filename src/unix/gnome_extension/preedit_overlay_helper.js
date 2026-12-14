// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

export const PREEDIT_FLAG_UNDERLINE = 1 << 0;
export const PREEDIT_FLAG_HIGHLIGHT = 1 << 1;

/**
 * Unwraps a GLib.Variant (if present) or returns primitive values unchanged.
 *
 * @param {*} value
 * @returns {*}
 */
export function unwrapVariant(value) {
  if (
    value !== null &&
    typeof value === 'object' &&
    typeof value.recursiveUnpack === 'function'
  ) {
    return value.recursiveUnpack();
  }
  if (
    value !== null &&
    typeof value === 'object' &&
    typeof value.deepUnpack === 'function'
  ) {
    return value.deepUnpack();
  }
  return value;
}

/**
 * Escapes special characters for Pango markup.
 *
 * @param {string} text
 * @returns {string}
 */
export function escapeMarkupText(text) {
  return String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&apos;');
}

/**
 * Normalizes D-Bus SetPreeditOverlay arguments into a plain JS structure.
 *
 * @param {Array<[string, number]>} rawSegments
 * @param {Record<string, *>} rawMeta
 * @returns {object}
 */
export function normalizeOverlayPayload(rawSegments, rawMeta) {
  const segments = [];
  let hasHighlight = false;
  if (Array.isArray(rawSegments)) {
    for (const entry of rawSegments) {
      if (!Array.isArray(entry) || entry.length < 2) {
        continue;
      }
      const text = String(entry[0] ?? '');
      if (text.length === 0) {
        continue;
      }
      const flags = Number(entry[1] ?? 0) >>> 0;
      if ((flags & PREEDIT_FLAG_HIGHLIGHT) !== 0) {
        hasHighlight = true;
      }
      segments.push({text, flags});
    }
  }

  const meta = {};
  if (rawMeta && typeof rawMeta === 'object') {
    for (const [k, v] of Object.entries(rawMeta)) {
      meta[k] = unwrapVariant(v);
    }
  }

  const hasCandidateWindow = Boolean(meta.has_candidate_window);
  const isLiveAlert =
    meta.is_live_alert !== undefined
      ? Boolean(meta.is_live_alert)
      : hasHighlight && !hasCandidateWindow;

  const alertDiffs = [];
  if (Array.isArray(meta.alert_diffs)) {
    if (meta.alert_diffs.length > 0 && Array.isArray(meta.alert_diffs[0])) {
      for (const entry of meta.alert_diffs) {
        if (!Array.isArray(entry) || entry.length < 3) {
          continue;
        }
        const zenzai = String(entry[1] ?? '');
        const gru = String(entry[2] ?? '');
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: String(entry[0] ?? ''),
          zenzai,
          gru,
        });
      }
    } else if (
      meta.alert_diffs.length > 0 &&
      typeof meta.alert_diffs[0] === 'object' &&
      meta.alert_diffs[0] !== null
    ) {
      for (const entry of meta.alert_diffs) {
        const zenzai = String(entry.zenzai_value ?? entry.zenzai ?? '');
        const gru = String(entry.gru_value ?? entry.gru ?? '');
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: String(entry.reading ?? ''),
          zenzai,
          gru,
        });
      }
    } else {
      for (let i = 0; i + 2 < meta.alert_diffs.length; i += 3) {
        const zenzai = String(meta.alert_diffs[i + 1] ?? '');
        const gru = String(meta.alert_diffs[i + 2] ?? '');
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: String(meta.alert_diffs[i] ?? ''),
          zenzai,
          gru,
        });
      }
    }
  }

  return {
    visible: segments.length > 0 && hasHighlight,
    segments,
    alertDiffs,
    hasHighlight,
    hasCandidateWindow,
    isLiveAlert,
    hintText: typeof meta.hint_text === 'string' ? meta.hint_text : '',
    cursorBytes: Number.isFinite(Number(meta.cursor_bytes))
      ? Number(meta.cursor_bytes)
      : -1,
    cursorX: Number(meta.cursor_x ?? 0) || 0,
    cursorY: Number(meta.cursor_y ?? 0) || 0,
    cursorW: Number(meta.cursor_w ?? 0) || 0,
    cursorH: Number(meta.cursor_h ?? 0) || 0,
    cursorRelative: Boolean(meta.cursor_relative),
    cursorScale:
      Number(meta.cursor_scale) > 0 ? Number(meta.cursor_scale) : 1.0,
    useShellCursor: Boolean(meta.use_shell_cursor),
  };
}

/**
 * Builds Pango markup highlighting flagged/focused segments inside the preedit.
 *
 * @param {Array<{text: string, flags: number}>} segments
 * @param {{isLiveAlert?: boolean}} [options]
 * @returns {string}
 */
export function buildPreeditPangoMarkup(segments, options = {}) {
  if (!Array.isArray(segments) || segments.length === 0) {
    return '';
  }
  const isLiveAlert = Boolean(options.isLiveAlert);
  const hlBg = isLiveAlert ? '#F59E0B' : '#3B82F6';
  const hlFg = isLiveAlert ? '#111827' : '#FFFFFF';

  const parts = [];
  for (const seg of segments) {
    const escaped = escapeMarkupText(seg.text);
    if (!escaped) {
      continue;
    }
    const flags = Number(seg.flags ?? 0) >>> 0;
    if ((flags & PREEDIT_FLAG_HIGHLIGHT) !== 0) {
      parts.push(
        `<span background="${hlBg}" foreground="${hlFg}" weight="bold">${escaped}</span>`
      );
    } else if ((flags & PREEDIT_FLAG_UNDERLINE) !== 0) {
      parts.push(`<span underline="single">${escaped}</span>`);
    } else {
      parts.push(`<span foreground="#9CA3AF">${escaped}</span>`);
    }
  }
  return parts.join('');
}

/**
 * Builds Pango markup displaying Zenzai and GRU candidates side by side.
 *
 * @param {Array<{reading?: string, zenzai?: string, gru?: string}>} alertDiffs
 * @returns {string}
 */
export function buildAlertDiffPangoMarkup(alertDiffs) {
  if (!Array.isArray(alertDiffs) || alertDiffs.length === 0) {
    return '';
  }
  const formatVal = (val) =>
    val && val.length > 0
      ? `<span foreground="#F9FAFB" weight="bold">${escapeMarkupText(val)}</span>`
      : '<span foreground="#9CA3AF">(省略)</span>';

  const items = [];
  for (const diff of alertDiffs) {
    if (!diff) {
      continue;
    }
    const zenzai = String(diff.zenzai ?? '');
    const gru = String(diff.gru ?? '');
    if (!zenzai && !gru) {
      continue;
    }
    items.push(
      `<span background="#1E3A5F" foreground="#7DD3FC" weight="bold"> Zenz </span> ${formatVal(zenzai)}  ` +
        `<span foreground="#6B7280">|</span>  ` +
        `<span background="#451A03" foreground="#FCD34D" weight="bold"> GRU </span> ${formatVal(gru)}`
    );
  }
  return items.join('  <span foreground="#6B7280">/</span>  ');
}

/**
 * Computes clamped stage coordinates for the preedit overlay near a cursor rect.
 *
 * @param {{x: number, y: number, width: number, height: number}|null} cursorRect
 * @param {{width: number, height: number}} overlaySize
 * @param {{x: number, y: number, width: number, height: number}} monitorRect
 * @param {{preferAbove?: boolean, gap?: number, edgePadding?: number}} [options]
 * @returns {{x: number, y: number, placedAbove: boolean}}
 */
export function computeOverlayPosition(
  cursorRect,
  overlaySize,
  monitorRect,
  options = {}
) {
  const gap = Number(options.gap ?? 6);
  const edgePadding = Number(options.edgePadding ?? 4);
  const preferAbove = Boolean(options.preferAbove);

  const monX = Number(monitorRect?.x ?? 0);
  const monY = Number(monitorRect?.y ?? 0);
  const monW = Math.max(1, Number(monitorRect?.width ?? 1920));
  const monH = Math.max(1, Number(monitorRect?.height ?? 1080));

  const ovW = Math.max(1, Number(overlaySize?.width ?? 120));
  const ovH = Math.max(1, Number(overlaySize?.height ?? 32));

  let curX = Number(cursorRect?.x ?? 0);
  let curY = Number(cursorRect?.y ?? 0);
  const curW = Math.max(0, Number(cursorRect?.width ?? 0));
  let curH = Math.max(0, Number(cursorRect?.height ?? 0));

  const hasValidCursor =
    cursorRect !== null &&
    cursorRect !== undefined &&
    (curX !== 0 || curY !== 0 || curW > 0 || curH > 0);
  if (!hasValidCursor) {
    curX = monX + Math.round((monW - ovW) / 2);
    curY = monY + Math.round(monH * 0.2);
    curH = 20;
  } else if (curH === 0) {
    curH = 20;
    curY -= curH;
  }

  let x = Math.round(curX);
  const maxX = monX + monW - ovW - edgePadding;
  const minX = monX + edgePadding;
  if (x > maxX) {
    x = maxX;
  }
  if (x < minX) {
    x = minX;
  }

  const aboveY = Math.round(curY - ovH - gap);
  const belowY = Math.round(curY + curH + gap);
  const fitsAbove = aboveY >= monY + edgePadding;
  const fitsBelow = belowY + ovH <= monY + monH - edgePadding;

  let y;
  let placedAbove;
  if (preferAbove) {
    if (fitsAbove || !fitsBelow) {
      y = aboveY;
      placedAbove = true;
    } else {
      y = belowY;
      placedAbove = false;
    }
  } else {
    if (fitsBelow || !fitsAbove) {
      y = belowY;
      placedAbove = false;
    } else {
      y = aboveY;
      placedAbove = true;
    }
  }

  const minY = monY + edgePadding;
  const maxY = monY + monH - ovH - edgePadding;
  if (y > maxY) {
    y = maxY;
  }
  if (y < minY) {
    y = minY;
  }

  return {x, y, placedAbove};
}
