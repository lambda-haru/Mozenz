// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

import {
  PREEDIT_FLAG_HIGHLIGHT,
  PREEDIT_FLAG_UNDERLINE,
  buildAlertDiffPangoMarkup,
  buildPreeditPangoMarkup,
  computeOverlayPosition,
  escapeMarkupText,
  normalizeOverlayPayload,
  resolveIsDarkTheme,
  resolveOverlayPalette,
  unwrapVariant,
} from './preedit_overlay_helper.js';

function assertEqual(actual, expected, label) {
  if (actual !== expected) {
    throw new Error(
      `Assertion failed [${label}]: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`
    );
  }
}

function assertTrue(cond, label) {
  if (!cond) {
    throw new Error(`Assertion failed [${label}]: expected truthy`);
  }
}

function assertFalse(cond, label) {
  if (cond) {
    throw new Error(`Assertion failed [${label}]: expected falsy`);
  }
}

function testEscapeAndMarkup() {
  assertEqual(
    escapeMarkupText('<test & "quote">'),
    '&lt;test &amp; &quot;quote&quot;&gt;',
    'escape XML entities'
  );

  const liveMarkup = buildPreeditPangoMarkup(
    [
      {text: '今日は', flags: PREEDIT_FLAG_UNDERLINE},
      {text: '橋を', flags: PREEDIT_FLAG_HIGHLIGHT},
      {text: '／', flags: 0},
      {text: '渡る', flags: PREEDIT_FLAG_UNDERLINE},
    ],
    {isLiveAlert: true}
  );
  assertTrue(
    liveMarkup.includes('<span underline="single">今日は</span>'),
    'underline span'
  );
  assertTrue(
    liveMarkup.includes(
      '<span background="#F59E0B" foreground="#111827" weight="bold">橋を</span>'
    ),
    'amber highlight span in live alert'
  );
  assertTrue(
    liveMarkup.includes('<span foreground="#9CA3AF">／</span>'),
    'separator muted span'
  );

  const spaceMarkup = buildPreeditPangoMarkup(
    [{text: '箸を', flags: PREEDIT_FLAG_HIGHLIGHT}],
    {isLiveAlert: false}
  );
  assertTrue(
    spaceMarkup.includes(
      '<span background="#3B82F6" foreground="#FFFFFF" weight="bold">箸を</span>'
    ),
    'blue highlight span in space conversion'
  );

  const diffMarkup = buildAlertDiffPangoMarkup([
    {reading: 'せいど', zenzai: '精度&<1>', gru: '制度'},
    {reading: 'こうばい', zenzai: '購買', gru: '勾配'},
  ]);
  assertTrue(diffMarkup.includes('Zenz'), 'Zenz label included');
  assertTrue(diffMarkup.includes('GRU'), 'GRU label included');
  assertTrue(diffMarkup.includes('精度&amp;&lt;1&gt;'), 'escaped zenzai value');
  assertTrue(diffMarkup.includes('勾配'), 'second gru value');

  const lightTypoMarkup = buildAlertDiffPangoMarkup(
    [
      {
        reading: 'てんき',
        zenzai: '天気',
        gru: 'tんき',
        leftLabel: '補正',
        rightLabel: '原文',
      },
    ],
    {isDark: false}
  );
  assertTrue(lightTypoMarkup.includes(' 補正 '), 'custom leftLabel rendered');
  assertTrue(lightTypoMarkup.includes(' 原文 '), 'custom rightLabel rendered');
  assertTrue(lightTypoMarkup.includes('#DBEAFE'), 'light left pill bg');
  assertTrue(lightTypoMarkup.includes('#FEF3C7'), 'light right pill bg');
  assertTrue(lightTypoMarkup.includes('#111827'), 'light value text color');

  const lightPreedit = buildPreeditPangoMarkup(
    [{text: '天気', flags: PREEDIT_FLAG_HIGHLIGHT}],
    {isLiveAlert: true, isDark: false}
  );
  assertTrue(
    lightPreedit.includes(
      '<span background="#FCD34D" foreground="#111827" weight="bold">天気</span>'
    ),
    'light amber highlight span'
  );

  const activeLeftMarkup = buildAlertDiffPangoMarkup(
    [
      {
        reading: 'はしを',
        zenzai: '端を',
        gru: '橋を',
        leftLabel: 'Zenz',
        rightLabel: 'GRU',
        activeSide: 1,
      },
    ],
    {isDark: true}
  );
  assertTrue(
    activeLeftMarkup.includes(
      '<span background="#F59E0B" foreground="#111827" weight="bold"> Zenz 端を </span>'
    ),
    'active left side highlighted'
  );
  assertTrue(
    activeLeftMarkup.includes(
      '<span foreground="#9CA3AF" weight="normal">橋を</span>'
    ),
    'inactive right value muted'
  );

  const activeRightMarkup = buildAlertDiffPangoMarkup(
    [
      {
        reading: 'はしを',
        zenzai: '端を',
        gru: '橋を',
        leftLabel: 'Zenz',
        rightLabel: 'GRU',
        activeSide: 2,
      },
    ],
    {isDark: false}
  );
  assertTrue(
    activeRightMarkup.includes(
      '<span background="#FCD34D" foreground="#111827" weight="bold"> GRU 橋を </span>'
    ),
    'active right side highlighted'
  );
  assertEqual(
    resolveOverlayPalette({isDark: false, isLiveAlert: true}).boxBg,
    'rgba(255, 255, 255, 0.97)',
    'light overlay background'
  );
  assertTrue(resolveIsDarkTheme({colorScheme: 'prefer-dark'}), 'prefer-dark');
  assertFalse(resolveIsDarkTheme({colorScheme: 'prefer-light'}), 'prefer-light');
  assertTrue(
    resolveIsDarkTheme({colorScheme: 'default', gtkTheme: 'Yaru-dark'}),
    'default + dark gtk theme'
  );
  assertFalse(
    resolveIsDarkTheme({colorScheme: 'default', gtkTheme: 'Yaru'}),
    'default + light gtk theme'
  );
}

function testNormalizePayload() {
  const fakeVariant = (val) => ({recursiveUnpack: () => val});
  assertEqual(unwrapVariant(fakeVariant('abc')), 'abc', 'unwrapVariant');

  const noHighlight = normalizeOverlayPayload(
    [['今日は', PREEDIT_FLAG_UNDERLINE]],
    {has_candidate_window: fakeVariant(false)}
  );
  assertFalse(noHighlight.visible, 'hidden when no highlight segment');

  const liveAlert = normalizeOverlayPayload(
    [
      ['今日は', PREEDIT_FLAG_UNDERLINE],
      ['橋を', PREEDIT_FLAG_HIGHLIGHT],
    ],
    {
      has_candidate_window: fakeVariant(false),
      is_live_alert: fakeVariant(true),
      hint_text: fakeVariant('⚠ 確認'),
      alert_diffs: fakeVariant(['はしを', '箸を', '橋を']),
      cursor_x: fakeVariant(100),
      cursor_y: fakeVariant(200),
      cursor_w: fakeVariant(2),
      cursor_h: fakeVariant(24),
      use_shell_cursor: fakeVariant(true),
    }
  );
  assertTrue(liveAlert.visible, 'visible when highlight exists');
  assertTrue(liveAlert.isLiveAlert, 'isLiveAlert preserved');
  assertEqual(liveAlert.hintText, '⚠ 確認', 'hintText unpacked');
  assertEqual(liveAlert.alertDiffs.length, 1, 'alertDiffs length');
  assertEqual(liveAlert.alertDiffs[0].zenzai, '箸を', 'alertDiffs zenzai');
  assertEqual(liveAlert.alertDiffs[0].gru, '橋を', 'alertDiffs gru');
  assertEqual(liveAlert.cursorX, 100, 'cursorX unpacked');
  assertEqual(liveAlert.cursorH, 24, 'cursorH unpacked');
  assertTrue(liveAlert.useShellCursor, 'useShellCursor unpacked');

  const typoAlert = normalizeOverlayPayload(
    [['天気', PREEDIT_FLAG_HIGHLIGHT]],
    {
      is_live_alert: fakeVariant(true),
      alert_diffs: fakeVariant(['てんき', '天気', 'tんき']),
      alert_diff_labels: fakeVariant(['補正', '原文']),
    }
  );
  assertEqual(typoAlert.alertDiffs.length, 1, 'typo alertDiffs length');
  assertEqual(typoAlert.alertDiffs[0].leftLabel, '補正', 'leftLabel unpacked');
  assertEqual(typoAlert.alertDiffs[0].rightLabel, '原文', 'rightLabel unpacked');
  assertEqual(typoAlert.alertDiffs[0].activeSide, 0, 'default activeSide is 0');

  const activeAlert = normalizeOverlayPayload(
    [['端を', PREEDIT_FLAG_HIGHLIGHT]],
    {
      is_live_alert: fakeVariant(true),
      alert_diffs: fakeVariant(['はしを', '端を', '橋を']),
      alert_diff_labels: fakeVariant(['Zenz', 'GRU']),
      alert_diff_active_sides: fakeVariant([1]),
    }
  );
  assertEqual(activeAlert.alertDiffs[0].activeSide, 1, 'activeSide unpacked');
}

function testComputeOverlayPosition() {
  const monitor = {x: 0, y: 0, width: 1920, height: 1080};
  const overlay = {width: 240, height: 48};

  // Live alert opens below cursor when space permits.
  const belowPos = computeOverlayPosition(
    {x: 300, y: 400, width: 2, height: 22},
    overlay,
    monitor,
    {preferAbove: false}
  );
  assertEqual(belowPos.x, 300, 'below x');
  assertEqual(belowPos.y, 428, 'below y');
  assertFalse(belowPos.placedAbove, 'placed below');

  // Space conversion opens above cursor to avoid kimpanel below cursor.
  const abovePos = computeOverlayPosition(
    {x: 300, y: 400, width: 2, height: 22},
    overlay,
    monitor,
    {preferAbove: true}
  );
  assertEqual(abovePos.y, 346, 'above y');
  assertTrue(abovePos.placedAbove, 'placed above');

  // Near bottom flips above even when preferAbove is false.
  const flippedAbove = computeOverlayPosition(
    {x: 1850, y: 1050, width: 2, height: 22},
    overlay,
    monitor,
    {preferAbove: false}
  );
  assertTrue(flippedAbove.placedAbove, 'flipped above near bottom');
  assertEqual(flippedAbove.x, 1920 - 240 - 4, 'clamped right edge');

  // Missing cursor does not land at (0,0).
  const fallbackPos = computeOverlayPosition(
    {x: 0, y: 0, width: 0, height: 0},
    overlay,
    monitor,
    {preferAbove: false}
  );
  assertTrue(fallbackPos.x > 0 && fallbackPos.y > 0, 'fallback centered on monitor');

  // NaN inputs never propagate NaN coordinates.
  const nanPos = computeOverlayPosition(
    {x: NaN, y: Infinity, width: -5, height: NaN},
    {width: NaN, height: NaN},
    {x: NaN, y: 0, width: NaN, height: 1080},
    {gap: NaN, edgePadding: NaN}
  );
  assertTrue(Number.isFinite(nanPos.x) && Number.isFinite(nanPos.y), 'finite pos on NaN');
}

function testInputSanitizationAndBounds() {
  // XML 1.0 illegal control chars stripped cleanly.
  assertEqual(
    escapeMarkupText('a\x00b\x07c<d>&"e\''),
    'abc&lt;d&gt;&amp;&quot;e&apos;',
    'control chars stripped and XML escaped'
  );

  // Non-finite cursor values & null object entry in alert_diffs do not crash.
  const normalized = normalizeOverlayPayload(
    [['あ\x00い', PREEDIT_FLAG_HIGHLIGHT]],
    {
      cursor_x: Infinity,
      cursor_y: -Infinity,
      cursor_w: -10,
      cursor_h: NaN,
      cursor_scale: Infinity,
      alert_diffs: [{zenzai_value: '橋', gru_value: '端'}, null],
    }
  );
  assertEqual(normalized.segments[0].text, 'あい', 'control char stripped in segment');
  assertEqual(normalized.cursorX, 0, 'Infinity cursorX sanitized');
  assertEqual(normalized.cursorY, 0, 'neg Infinity cursorY sanitized');
  assertEqual(normalized.cursorW, 0, 'negative cursorW clamped');
  assertEqual(normalized.cursorScale, 1.0, 'Infinity cursorScale sanitized');
  assertEqual(normalized.alertDiffs.length, 1, 'null diff entry skipped safely');

  // HighContrastInverse recognized as dark theme.
  assertTrue(
    resolveIsDarkTheme({gtkTheme: 'HighContrastInverse'}),
    'HighContrastInverse is dark'
  );
}

function main() {
  testEscapeAndMarkup();
  testNormalizePayload();
  testComputeOverlayPosition();
  testInputSanitizationAndBounds();
  print('ALL preedit_overlay_helper tests PASSED');
}

main();
