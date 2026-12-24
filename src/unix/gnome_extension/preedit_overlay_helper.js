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

const MARKUP_ESCAPE_RE = /[&<>"'\x00-\x08\x0B\x0C\x0E-\x1F]/g;
const MARKUP_ESCAPE_MAP = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&apos;',
};
const CONTROL_CHAR_RE = /[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g;
const MAX_OVERLAY_SEGMENTS = 128;
const MAX_OVERLAY_TOTAL_CHARS = 2048;
const MAX_HINT_TEXT_CHARS = 256;
const MAX_ALERT_DIFFS = 16;
const MAX_DIFF_FIELD_CHARS = 256;
const MAX_COORD = 100000;

function toFiniteNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function toFiniteClampedInt(value, fallback, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) {
    return fallback;
  }
  const rounded = Math.trunc(n);
  if (rounded < min) {
    return min;
  }
  if (rounded > max) {
    return max;
  }
  return rounded;
}

function toFiniteScale(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) {
    return 1.0;
  }
  return Math.min(16.0, Math.max(0.1, n));
}

function sanitizeFieldText(value, maxChars) {
  const cleaned = String(value ?? '').replace(CONTROL_CHAR_RE, '');
  return cleaned.length > maxChars ? cleaned.slice(0, maxChars) : cleaned;
}

/**
 * Escapes special characters for Pango markup and strips XML 1.0 illegal
 * control characters in a single pass.
 *
 * @param {string} text
 * @returns {string}
 */
export function escapeMarkupText(text) {
  return String(text ?? '').replace(
    MARKUP_ESCAPE_RE,
    (ch) => MARKUP_ESCAPE_MAP[ch] ?? ''
  );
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
  let totalChars = 0;
  if (Array.isArray(rawSegments)) {
    for (const entry of rawSegments) {
      if (
        segments.length >= MAX_OVERLAY_SEGMENTS ||
        totalChars >= MAX_OVERLAY_TOTAL_CHARS
      ) {
        break;
      }
      if (!Array.isArray(entry) || entry.length < 2) {
        continue;
      }
      const remaining = MAX_OVERLAY_TOTAL_CHARS - totalChars;
      const text = sanitizeFieldText(entry[0], remaining);
      if (text.length === 0) {
        continue;
      }
      const flags = Number(entry[1] ?? 0) >>> 0;
      if ((flags & PREEDIT_FLAG_HIGHLIGHT) !== 0) {
        hasHighlight = true;
      }
      totalChars += text.length;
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

  const diffLabels = Array.isArray(meta.alert_diff_labels)
    ? meta.alert_diff_labels
    : [];
  const diffActiveSides = Array.isArray(meta.alert_diff_active_sides)
    ? meta.alert_diff_active_sides
    : [];
  const normalizeActiveSide = (raw) => {
    const n = Number(raw ?? 0);
    return n === 1 || n === 2 ? n : 0;
  };

  const alertDiffs = [];
  if (Array.isArray(meta.alert_diffs)) {
    if (meta.alert_diffs.length > 0 && Array.isArray(meta.alert_diffs[0])) {
      for (
        let d = 0;
        d < meta.alert_diffs.length && alertDiffs.length < MAX_ALERT_DIFFS;
        d++
      ) {
        const entry = meta.alert_diffs[d];
        if (!Array.isArray(entry) || entry.length < 3) {
          continue;
        }
        const zenzai = sanitizeFieldText(entry[1], MAX_DIFF_FIELD_CHARS);
        const gru = sanitizeFieldText(entry[2], MAX_DIFF_FIELD_CHARS);
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: sanitizeFieldText(entry[0], MAX_DIFF_FIELD_CHARS),
          zenzai,
          gru,
          leftLabel: sanitizeFieldText(
            entry[3] ?? diffLabels[d * 2],
            MAX_DIFF_FIELD_CHARS
          ),
          rightLabel: sanitizeFieldText(
            entry[4] ?? diffLabels[d * 2 + 1],
            MAX_DIFF_FIELD_CHARS
          ),
          activeSide: normalizeActiveSide(entry[5] ?? diffActiveSides[d]),
        });
      }
    } else if (
      meta.alert_diffs.length > 0 &&
      typeof meta.alert_diffs[0] === 'object' &&
      meta.alert_diffs[0] !== null
    ) {
      for (
        let d = 0;
        d < meta.alert_diffs.length && alertDiffs.length < MAX_ALERT_DIFFS;
        d++
      ) {
        const entry = meta.alert_diffs[d];
        if (!entry || typeof entry !== 'object') {
          continue;
        }
        const zenzai = sanitizeFieldText(
          entry.zenzai_value ?? entry.zenzai,
          MAX_DIFF_FIELD_CHARS
        );
        const gru = sanitizeFieldText(
          entry.gru_value ?? entry.gru,
          MAX_DIFF_FIELD_CHARS
        );
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: sanitizeFieldText(entry.reading, MAX_DIFF_FIELD_CHARS),
          zenzai,
          gru,
          leftLabel: sanitizeFieldText(
            entry.left_label ?? entry.leftLabel ?? diffLabels[d * 2],
            MAX_DIFF_FIELD_CHARS
          ),
          rightLabel: sanitizeFieldText(
            entry.right_label ?? entry.rightLabel ?? diffLabels[d * 2 + 1],
            MAX_DIFF_FIELD_CHARS
          ),
          activeSide: normalizeActiveSide(
            entry.active_side ?? entry.activeSide ?? diffActiveSides[d]
          ),
        });
      }
    } else {
      for (
        let i = 0;
        i + 2 < meta.alert_diffs.length && alertDiffs.length < MAX_ALERT_DIFFS;
        i += 3
      ) {
        const d = Math.floor(i / 3);
        const zenzai = sanitizeFieldText(
          meta.alert_diffs[i + 1],
          MAX_DIFF_FIELD_CHARS
        );
        const gru = sanitizeFieldText(
          meta.alert_diffs[i + 2],
          MAX_DIFF_FIELD_CHARS
        );
        if (!zenzai && !gru) {
          continue;
        }
        alertDiffs.push({
          reading: sanitizeFieldText(
            meta.alert_diffs[i],
            MAX_DIFF_FIELD_CHARS
          ),
          zenzai,
          gru,
          leftLabel: sanitizeFieldText(
            diffLabels[d * 2],
            MAX_DIFF_FIELD_CHARS
          ),
          rightLabel: sanitizeFieldText(
            diffLabels[d * 2 + 1],
            MAX_DIFF_FIELD_CHARS
          ),
          activeSide: normalizeActiveSide(diffActiveSides[d]),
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
    hintText:
      typeof meta.hint_text === 'string'
        ? sanitizeFieldText(meta.hint_text, MAX_HINT_TEXT_CHARS)
        : '',
    cursorBytes: toFiniteClampedInt(meta.cursor_bytes, -1, -1, MAX_COORD),
    cursorX: toFiniteClampedInt(meta.cursor_x ?? 0, 0, -MAX_COORD, MAX_COORD),
    cursorY: toFiniteClampedInt(meta.cursor_y ?? 0, 0, -MAX_COORD, MAX_COORD),
    cursorW: toFiniteClampedInt(meta.cursor_w ?? 0, 0, 0, MAX_COORD),
    cursorH: toFiniteClampedInt(meta.cursor_h ?? 0, 0, 0, MAX_COORD),
    cursorRelative: Boolean(meta.cursor_relative),
    cursorScale: toFiniteScale(meta.cursor_scale),
    useShellCursor: Boolean(meta.use_shell_cursor),
  };
}

/**
 * Determines whether the desktop environment is using a dark color theme.
 *
 * @param {{colorScheme?: *, gtkTheme?: string}} [info]
 * @returns {boolean}
 */
export function resolveIsDarkTheme({colorScheme, gtkTheme} = {}) {
  const cs = String(colorScheme ?? '').trim().toLowerCase();
  if (cs === 'prefer-dark' || cs === '1') {
    return true;
  }
  if (cs === 'prefer-light' || cs === '2') {
    return false;
  }
  const gtk = String(gtkTheme ?? '').trim().toLowerCase();
  if (
    gtk.includes('-dark') ||
    gtk.endsWith(':dark') ||
    gtk === 'highcontrastinverse'
  ) {
    return true;
  }
  return false;
}

/**
 * Returns light/dark overlay color tokens matching system appearance.
 *
 * @param {{isDark?: boolean, isLiveAlert?: boolean}} [options]
 * @returns {object}
 */
export function resolveOverlayPalette(options = {}) {
  const isDark = options.isDark ?? true;
  const isLiveAlert = Boolean(options.isLiveAlert);
  if (isDark) {
    return {
      isDark: true,
      boxBg: isLiveAlert ? 'rgba(24, 24, 27, 0.95)' : 'rgba(24, 24, 27, 0.92)',
      boxBorder: isLiveAlert
        ? '2px solid rgba(245, 158, 11, 0.95)'
        : '1px solid rgba(96, 165, 250, 0.78)',
      hintColor: '#FCD34D',
      compareColor: '#E5E7EB',
      preeditColor: '#F9FAFB',
      mutedColor: '#9CA3AF',
      sepColor: '#6B7280',
      highlightBg: isLiveAlert ? '#F59E0B' : '#3B82F6',
      highlightFg: isLiveAlert ? '#111827' : '#FFFFFF',
      leftPillBg: '#1E3A5F',
      leftPillFg: '#7DD3FC',
      rightPillBg: '#451A03',
      rightPillFg: '#FCD34D',
      valueColor: '#F9FAFB',
    };
  }
  return {
    isDark: false,
    boxBg: 'rgba(255, 255, 255, 0.97)',
    boxBorder: isLiveAlert
      ? '2px solid rgba(217, 119, 6, 0.92)'
      : '1px solid rgba(37, 99, 235, 0.85)',
    hintColor: '#B45309',
    compareColor: '#1F2937',
    preeditColor: '#111827',
    mutedColor: '#6B7280',
    sepColor: '#9CA3AF',
    highlightBg: isLiveAlert ? '#FCD34D' : '#2563EB',
    highlightFg: isLiveAlert ? '#111827' : '#FFFFFF',
    leftPillBg: '#DBEAFE',
    leftPillFg: '#1D4ED8',
    rightPillBg: '#FEF3C7',
    rightPillFg: '#92400E',
    valueColor: '#111827',
  };
}

/**
 * Builds Pango markup highlighting flagged/focused segments inside the preedit.
 *
 * @param {Array<{text: string, flags: number}>} segments
 * @param {{isLiveAlert?: boolean, isDark?: boolean}} [options]
 * @returns {string}
 */
export function buildPreeditPangoMarkup(segments, options = {}) {
  if (!Array.isArray(segments) || segments.length === 0) {
    return '';
  }
  const palette =
    options.palette ??
    resolveOverlayPalette({
      isDark: options.isDark ?? true,
      isLiveAlert: Boolean(options.isLiveAlert),
    });

  const parts = [];
  for (const seg of segments) {
    const escaped = escapeMarkupText(seg.text);
    if (!escaped) {
      continue;
    }
    const flags = Number(seg.flags ?? 0) >>> 0;
    if ((flags & PREEDIT_FLAG_HIGHLIGHT) !== 0) {
      parts.push(
        `<span background="${palette.highlightBg}" foreground="${palette.highlightFg}" weight="bold">${escaped}</span>`
      );
    } else if ((flags & PREEDIT_FLAG_UNDERLINE) !== 0) {
      parts.push(`<span underline="single">${escaped}</span>`);
    } else {
      parts.push(`<span foreground="${palette.mutedColor}">${escaped}</span>`);
    }
  }
  return parts.join('');
}

/**
 * Builds Pango markup displaying comparison candidates side by side.
 *
 * @param {Array<{reading?: string, zenzai?: string, gru?: string, leftLabel?: string, rightLabel?: string, activeSide?: number}>} alertDiffs
 * @param {{isDark?: boolean}} [options]
 * @returns {string}
 */
export function buildAlertDiffPangoMarkup(alertDiffs, options = {}) {
  if (!Array.isArray(alertDiffs) || alertDiffs.length === 0) {
    return '';
  }
  const palette =
    options.palette ??
    resolveOverlayPalette({
      isDark: options.isDark ?? true,
      isLiveAlert: true,
    });
  const formatVal = (val, muted = false) =>
    val && val.length > 0
      ? `<span foreground="${muted ? palette.mutedColor : palette.valueColor}" weight="${muted ? 'normal' : 'bold'}">${escapeMarkupText(val)}</span>`
      : `<span foreground="${palette.mutedColor}">(省略)</span>`;
  const formatRawVal = (val) =>
    val && val.length > 0 ? escapeMarkupText(val) : '(省略)';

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
    const leftLabel = escapeMarkupText(diff.leftLabel || 'Zenz');
    const rightLabel = escapeMarkupText(diff.rightLabel || 'GRU');
    const activeSide =
      diff.activeSide === 1 || diff.activeSide === 2 ? diff.activeSide : 0;
    const leftMarkup =
      activeSide === 1
        ? `<span background="${palette.highlightBg}" foreground="${palette.highlightFg}" weight="bold"> ${leftLabel} ${formatRawVal(zenzai)} </span>`
        : `<span background="${palette.leftPillBg}" foreground="${palette.leftPillFg}" weight="bold"> ${leftLabel} </span> ${formatVal(zenzai, activeSide === 2)}`;
    const rightMarkup =
      activeSide === 2
        ? `<span background="${palette.highlightBg}" foreground="${palette.highlightFg}" weight="bold"> ${rightLabel} ${formatRawVal(gru)} </span>`
        : `<span background="${palette.rightPillBg}" foreground="${palette.rightPillFg}" weight="bold"> ${rightLabel} </span> ${formatVal(gru, activeSide === 1)}`;
    items.push(
      `${leftMarkup}  <span foreground="${palette.sepColor}">|</span>  ${rightMarkup}`
    );
  }
  return items.join(`  <span foreground="${palette.sepColor}">/</span>  `);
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
  const gap = Math.max(0, toFiniteNumber(options.gap ?? 6, 6));
  const edgePadding = Math.max(0, toFiniteNumber(options.edgePadding ?? 4, 4));
  const preferAbove = Boolean(options.preferAbove);

  const monX = toFiniteNumber(monitorRect?.x ?? 0, 0);
  const monY = toFiniteNumber(monitorRect?.y ?? 0, 0);
  const monW = Math.max(1, toFiniteNumber(monitorRect?.width ?? 1920, 1920));
  const monH = Math.max(1, toFiniteNumber(monitorRect?.height ?? 1080, 1080));

  const ovW = Math.max(1, toFiniteNumber(overlaySize?.width ?? 120, 120));
  const ovH = Math.max(1, toFiniteNumber(overlaySize?.height ?? 32, 32));

  let curX = toFiniteNumber(cursorRect?.x ?? 0, 0);
  let curY = toFiniteNumber(cursorRect?.y ?? 0, 0);
  const curW = Math.max(0, toFiniteNumber(cursorRect?.width ?? 0, 0));
  let curH = Math.max(0, toFiniteNumber(cursorRect?.height ?? 0, 0));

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
