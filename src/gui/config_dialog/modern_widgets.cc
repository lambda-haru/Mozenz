// Copyright 2026, Haruhiro Obora.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Haruhiro Obora nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "gui/config_dialog/modern_widgets.h"

#include <QColor>
#include <QFont>
#include <QHBoxLayout>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QRectF>
#include <QSizePolicy>
#include <QStyle>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>

namespace mozc {
namespace gui {
namespace {

bool IsDarkPalette(const QPalette& palette) {
  return palette.color(QPalette::Window).lightness() < 128;
}

QString RgbaCss(const QColor& c, int alpha) {
  return QString("rgba(%1, %2, %3, %4)")
      .arg(c.red())
      .arg(c.green())
      .arg(c.blue())
      .arg(alpha);
}

qreal SafePointSizeF(const QFont& f, qreal fallback = 10.0) {
  return f.pointSizeF() > 0.0 ? f.pointSizeF() : fallback;
}

}  // namespace

ToggleSwitch::ToggleSwitch(QWidget* parent) : QAbstractButton(parent) {
  setCheckable(true);
  setAttribute(Qt::WA_Hover, true);
  setCursor(Qt::PointingHandCursor);
  setFocusPolicy(Qt::StrongFocus);
  setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);

  anim_timer_ = new QTimer(this);
  anim_timer_->setInterval(16);
  QObject::connect(anim_timer_, &QTimer::timeout, this,
                   &ToggleSwitch::OnAnimTick);
  // Drive animations from toggled() rather than checkStateSet(): Qt skips
  // checkStateSet() while QAbstractButtonPrivate::blockRefresh is set during
  // real mouse-release clicks. SetCheckedImmediate() blocks signals so it snaps
  // without animating.
  QObject::connect(this, &QAbstractButton::toggled, this,
                   &ToggleSwitch::AnimateTo);
}

QSize ToggleSwitch::sizeHint() const { return QSize(42, 24); }

void ToggleSwitch::setHandlePosition(qreal pos) {
  handle_pos_ = pos;
  update();
}

void ToggleSwitch::SetCheckedImmediate(bool checked) {
  if (anim_timer_ != nullptr && anim_timer_->isActive()) {
    anim_timer_->stop();
  }
  const bool was_blocked = signalsBlocked();
  blockSignals(true);
  setChecked(checked);
  blockSignals(was_blocked);
  handle_pos_ = checked ? 1.0 : 0.0;
  start_pos_ = handle_pos_;
  target_pos_ = handle_pos_;
  update();
}

void ToggleSwitch::checkStateSet() {
  QAbstractButton::checkStateSet();
  if (signalsBlocked()) {
    if (anim_timer_ != nullptr && anim_timer_->isActive()) {
      anim_timer_->stop();
    }
    handle_pos_ = isChecked() ? 1.0 : 0.0;
    start_pos_ = handle_pos_;
    target_pos_ = handle_pos_;
    update();
  }
}

void ToggleSwitch::nextCheckState() {
  QAbstractButton::nextCheckState();
}

void ToggleSwitch::AnimateTo(bool checked) {
  start_pos_ = handle_pos_;
  target_pos_ = checked ? 1.0 : 0.0;
  if (anim_timer_ == nullptr) {
    handle_pos_ = target_pos_;
    update();
    return;
  }
  anim_clock_.start();
  anim_timer_->start();
}

void ToggleSwitch::OnAnimTick() {
  constexpr qreal kDurationMs = 130.0;
  const qreal t = std::min<qreal>(
      1.0, static_cast<qreal>(anim_clock_.elapsed()) / kDurationMs);
  const qreal eased = (t < 0.5) ? (4.0 * t * t * t)
                                : (1.0 - std::pow(-2.0 * t + 2.0, 3.0) / 2.0);
  handle_pos_ = start_pos_ + (target_pos_ - start_pos_) * eased;
  if (t >= 1.0) {
    handle_pos_ = target_pos_;
    anim_timer_->stop();
  }
  update();
}

void ToggleSwitch::paintEvent(QPaintEvent* /*event*/) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing, true);

  const QPalette& pal = palette();
  const bool dark = IsDarkPalette(pal);
  const bool enabled = isEnabled();
  const bool checked = isChecked();

  const QRectF bounds(1.5, 1.5, width() - 3.0, height() - 3.0);
  const qreal radius = bounds.height() / 2.0;

  QColor accent = pal.color(QPalette::Highlight);
  if (!accent.isValid() || accent.saturation() < 20) {
    accent = QColor(0x25, 0x63, 0xeb);
  }

  QColor track_off = dark ? QColor(82, 82, 88) : QColor(198, 202, 210);
  if (underMouse() && enabled) {
    track_off = dark ? QColor(98, 98, 106) : QColor(178, 184, 194);
  }

  QColor track_color = checked ? accent : track_off;
  if (!enabled) {
    track_color.setAlpha(110);
  }

  p.setPen(Qt::NoPen);
  p.setBrush(track_color);
  p.drawRoundedRect(bounds, radius, radius);

  if (hasFocus()) {
    QColor focus_ring = accent;
    focus_ring.setAlpha(160);
    p.setPen(QPen(focus_ring, 1.5));
    p.setBrush(Qt::NoBrush);
    p.drawRoundedRect(bounds.adjusted(-1.0, -1.0, 1.0, 1.0), radius + 1.0,
                      radius + 1.0);
  }

  const qreal margin = 3.0;
  const qreal knob_d = bounds.height() - margin * 2.0;
  const qreal x_min = bounds.left() + margin;
  const qreal x_max = bounds.right() - margin - knob_d;
  const qreal knob_x = x_min + (x_max - x_min) * std::clamp(handle_pos_, 0.0, 1.0);
  const QRectF knob_rect(knob_x, bounds.top() + margin, knob_d, knob_d);

  QColor knob_color = enabled ? QColor(255, 255, 255) : QColor(235, 235, 238);
  if (!enabled) {
    knob_color.setAlpha(200);
  }
  p.setPen(QPen(QColor(0, 0, 0, dark ? 55 : 28), 0.75));
  p.setBrush(knob_color);
  p.drawEllipse(knob_rect);
}

SettingCard::SettingCard(QWidget* parent) : QFrame(parent) {
  setObjectName(QStringLiteral("SettingCard"));
  setFrameShape(QFrame::NoFrame);
  layout_ = new QVBoxLayout(this);
  layout_->setContentsMargins(0, 0, 0, 0);
  layout_->setSpacing(0);
}

void SettingCard::AppendDividerIfNeeded() {
  if (row_count_ > 0) {
    auto* divider = new QFrame(this);
    divider->setObjectName(QStringLiteral("SettingDivider"));
    divider->setFixedHeight(1);
    divider->setFrameShape(QFrame::NoFrame);
    auto* wrap = new QWidget(this);
    auto* wrap_layout = new QHBoxLayout(wrap);
    wrap_layout->setContentsMargins(16, 0, 16, 0);
    wrap_layout->setSpacing(0);
    wrap_layout->addWidget(divider);
    layout_->addWidget(wrap);
  }
  ++row_count_;
}

QWidget* SettingCard::AddToggleRow(const QString& title,
                                   const QString& subtitle,
                                   ToggleSwitch** out_toggle,
                                   QLabel** out_badge) {
  auto* toggle = new ToggleSwitch(this);
  if (out_toggle != nullptr) {
    *out_toggle = toggle;
  }
  return AddControlRow(title, subtitle, toggle, out_badge);
}

QWidget* SettingCard::AddControlRow(const QString& title,
                                    const QString& subtitle, QWidget* control,
                                    QLabel** out_badge) {
  AppendDividerIfNeeded();

  auto* row = new QWidget(this);
  row->setObjectName(QStringLiteral("SettingRow"));
  auto* row_layout = new QHBoxLayout(row);
  row_layout->setContentsMargins(16, 10, 16, 10);
  row_layout->setSpacing(14);

  auto* text_col = new QVBoxLayout();
  text_col->setContentsMargins(0, 0, 0, 0);
  text_col->setSpacing(3);

  if (out_badge != nullptr) {
    auto* title_row = new QHBoxLayout();
    title_row->setContentsMargins(0, 0, 0, 0);
    title_row->setSpacing(8);

    auto* title_label = new QLabel(title, row);
    title_label->setObjectName(QStringLiteral("SettingTitle"));
    QFont tf = title_label->font();
    tf.setWeight(QFont::DemiBold);
    title_label->setFont(tf);
    title_row->addWidget(title_label);

    QLabel* badge = CreateBadgeLabel(QString(), "neutral", row);
    *out_badge = badge;
    title_row->addWidget(badge);
    title_row->addStretch(1);
    text_col->addLayout(title_row);
  } else {
    auto* title_label = new QLabel(title, row);
    title_label->setObjectName(QStringLiteral("SettingTitle"));
    title_label->setWordWrap(true);
    QFont tf = title_label->font();
    tf.setWeight(QFont::DemiBold);
    title_label->setFont(tf);
    text_col->addWidget(title_label);
  }

  if (!subtitle.isEmpty()) {
    auto* sub_label = new QLabel(subtitle, row);
    sub_label->setObjectName(QStringLiteral("SettingSubtitle"));
    sub_label->setWordWrap(true);
    QFont sf = sub_label->font();
    sf.setPointSizeF(std::max(8.5, SafePointSizeF(sf) - 1.0));
    sub_label->setFont(sf);
    text_col->addWidget(sub_label);
  }

  row_layout->addLayout(text_col, 1);

  if (control != nullptr) {
    control->setParent(row);
    row_layout->addWidget(control, 0, Qt::AlignVCenter);
  }

  layout_->addWidget(row);
  return row;
}

void SettingCard::AddWidgetBlock(QWidget* widget, int top_margin,
                                 int bottom_margin) {
  AppendDividerIfNeeded();
  auto* wrap = new QWidget(this);
  auto* wrap_layout = new QVBoxLayout(wrap);
  wrap_layout->setContentsMargins(16, top_margin, 16, bottom_margin);
  wrap_layout->setSpacing(0);
  if (widget != nullptr) {
    widget->setParent(wrap);
    wrap_layout->addWidget(widget);
  }
  layout_->addWidget(wrap);
}

QLabel* CreateSectionTitleLabel(const QString& text, QWidget* parent) {
  auto* label = new QLabel(text, parent);
  label->setObjectName(QStringLiteral("SectionTitle"));
  QFont f = label->font();
  f.setPointSizeF(std::max(9.0, SafePointSizeF(f) - 0.5));
  f.setWeight(QFont::Bold);
  label->setFont(f);
  return label;
}

QLabel* CreateBadgeLabel(const QString& text, const char* tone,
                         QWidget* parent) {
  auto* badge = new QLabel(text, parent);
  badge->setObjectName(QStringLiteral("StatusBadge"));
  badge->setProperty("badgeTone", QString::fromLatin1(tone));
  QFont f = badge->font();
  f.setPointSizeF(std::max(8.0, SafePointSizeF(f) - 1.5));
  f.setWeight(QFont::DemiBold);
  badge->setFont(f);
  badge->setVisible(!text.isEmpty());
  return badge;
}

void SetBadgeTone(QLabel* badge, const char* tone) {
  if (badge == nullptr) return;
  const QString new_tone = QString::fromLatin1(tone);
  if (badge->property("badgeTone").toString() == new_tone) return;
  badge->setProperty("badgeTone", new_tone);
  badge->style()->unpolish(badge);
  badge->style()->polish(badge);
  badge->update();
}

QString BuildSettingsDialogStyleSheet(const QPalette& palette) {
  const bool dark = IsDarkPalette(palette);
  QColor accent = palette.color(QPalette::Highlight);
  if (!accent.isValid() || accent.saturation() < 20) {
    accent = QColor(0x25, 0x63, 0xeb);
  }
  const QColor accent_text =
      (accent.lightness() > 155) ? QColor(18, 22, 28) : QColor(255, 255, 255);

  const QString window_bg = dark ? QStringLiteral("#1b1c1f")
                                 : QStringLiteral("#f3f4f7");
  const QString sidebar_bg = dark ? QStringLiteral("#232429")
                                  : QStringLiteral("#e9ebf0");
  const QString sidebar_border = dark ? QStringLiteral("#33353c")
                                      : QStringLiteral("#d6d9e0");
  const QString card_bg = dark ? QStringLiteral("#27292f")
                               : QStringLiteral("#ffffff");
  const QString card_border = dark ? QStringLiteral("#383a42")
                                   : QStringLiteral("#dfe2e8");
  const QString divider_bg = dark ? QStringLiteral("#34363e")
                                  : QStringLiteral("#eceef3");
  const QString text_primary = dark ? QStringLiteral("#f1f3f5")
                                    : QStringLiteral("#1b1f24");
  const QString text_muted = dark ? QStringLiteral("#a3a8b3")
                                  : QStringLiteral("#5c6470");
  const QString input_bg = dark ? QStringLiteral("#1e2025")
                                : QStringLiteral("#fafbfc");
  const QString input_border = dark ? QStringLiteral("#42454f")
                                    : QStringLiteral("#cfd5de");
  const QString btn_bg = dark ? QStringLiteral("#32353d")
                              : QStringLiteral("#ffffff");
  const QString btn_hover = dark ? QStringLiteral("#3b3e48")
                                 : QStringLiteral("#f0f2f6");
  const QString nav_hover = dark ? QStringLiteral("rgba(255, 255, 255, 18)")
                                 : QStringLiteral("rgba(0, 0, 0, 14)");
  const QString info_box_bg = dark ? QStringLiteral("#202228")
                                   : QStringLiteral("#f6f8fb");

  const QString accent_hex = accent.name();
  const QString accent_soft = RgbaCss(accent, dark ? 52 : 34);
  const QString accent_border = RgbaCss(accent, dark ? 140 : 110);

  QString qss = QStringLiteral(R"(
QDialog#MainSettingsDialog {
  background-color: @WINDOW_BG@;
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QWidget#SidebarPane {
  background-color: @SIDEBAR_BG@;
  border-right: 1px solid @SIDEBAR_BORDER@;
}
QDialog#MainSettingsDialog QLabel#SidebarBrandTitle {
  color: @TEXT_PRIMARY@;
  font-weight: 700;
}
QDialog#MainSettingsDialog QLabel#SidebarBrandSubtitle {
  color: @TEXT_MUTED@;
}
QDialog#MainSettingsDialog QListWidget#SidebarNav {
  background-color: transparent;
  border: none;
  outline: none;
}
QDialog#MainSettingsDialog QListWidget#SidebarNav::item {
  border-radius: 8px;
  padding: 9px 12px;
  margin: 2px 0px;
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QListWidget#SidebarNav::item:hover {
  background-color: @NAV_HOVER@;
}
QDialog#MainSettingsDialog QListWidget#SidebarNav::item:selected {
  background-color: @ACCENT_HEX@;
  color: @ACCENT_TEXT@;
  font-weight: 600;
}
QDialog#MainSettingsDialog QWidget#FooterBar {
  background-color: @WINDOW_BG@;
  border-top: 1px solid @SIDEBAR_BORDER@;
}
QDialog#MainSettingsDialog QScrollArea#PageScrollArea,
QDialog#MainSettingsDialog QWidget#PageScrollContents {
  background-color: @WINDOW_BG@;
  border: none;
}
QDialog#MainSettingsDialog QLabel#PageTitle {
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QLabel#PageSubtitle,
QDialog#MainSettingsDialog QLabel#SettingSubtitle,
QDialog#MainSettingsDialog QLabel#SectionTitle,
QDialog#MainSettingsDialog QLabel#MutedInfoLabel {
  color: @TEXT_MUTED@;
}
QDialog#MainSettingsDialog QLabel#SettingTitle {
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QFrame#SettingCard {
  background-color: @CARD_BG@;
  border: 1px solid @CARD_BORDER@;
  border-radius: 10px;
}
QDialog#MainSettingsDialog QFrame#SettingDivider {
  background-color: @DIVIDER_BG@;
}
QDialog#MainSettingsDialog QFrame#TierSummaryBox {
  background-color: @INFO_BOX_BG@;
  border: 1px solid @CARD_BORDER@;
  border-radius: 8px;
}
QDialog#MainSettingsDialog QLabel#StatusBadge {
  padding: 2px 8px;
  border-radius: 9px;
}
QDialog#MainSettingsDialog QLabel#StatusBadge[badgeTone="neutral"] {
  background-color: @ACCENT_SOFT@;
  border: 1px solid @ACCENT_BORDER@;
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QLabel#StatusBadge[badgeTone="warning"] {
  background-color: rgba(245, 158, 11, 36);
  border: 1px solid rgba(245, 158, 11, 120);
  color: @WARNING_TEXT@;
}
QDialog#MainSettingsDialog QLabel#StatusBadge[badgeTone="success"] {
  background-color: rgba(34, 197, 94, 34);
  border: 1px solid rgba(34, 197, 94, 115);
  color: @SUCCESS_TEXT@;
}
QDialog#MainSettingsDialog QPushButton {
  background-color: @BTN_BG@;
  border: 1px solid @INPUT_BORDER@;
  border-radius: 7px;
  padding: 6px 12px;
  color: @TEXT_PRIMARY@;
}
QDialog#MainSettingsDialog QPushButton:hover:enabled {
  background-color: @BTN_HOVER@;
}
QDialog#MainSettingsDialog QPushButton:disabled {
  color: @TEXT_MUTED@;
  border-color: @DIVIDER_BG@;
}
QDialog#MainSettingsDialog QPushButton#PrimaryButton {
  background-color: @ACCENT_HEX@;
  border: 1px solid @ACCENT_HEX@;
  color: @ACCENT_TEXT@;
  font-weight: 600;
}
QDialog#MainSettingsDialog QPushButton#DangerButton {
  color: @DANGER_TEXT@;
}
QDialog#MainSettingsDialog QComboBox,
QDialog#MainSettingsDialog QSpinBox,
QDialog#MainSettingsDialog QLineEdit,
QDialog#MainSettingsDialog QPlainTextEdit,
QDialog#MainSettingsDialog QTableWidget {
  background-color: @INPUT_BG@;
  border: 1px solid @INPUT_BORDER@;
  border-radius: 6px;
  padding: 4px 8px;
  color: @TEXT_PRIMARY@;
  selection-background-color: @ACCENT_HEX@;
  selection-color: @ACCENT_TEXT@;
}
QDialog#MainSettingsDialog QComboBox:disabled,
QDialog#MainSettingsDialog QSpinBox:disabled,
QDialog#MainSettingsDialog QLineEdit:disabled,
QDialog#MainSettingsDialog QPlainTextEdit:disabled,
QDialog#MainSettingsDialog QTableWidget:disabled {
  color: @TEXT_MUTED@;
}
QDialog#MainSettingsDialog QHeaderView::section {
  background-color: @SIDEBAR_BG@;
  color: @TEXT_PRIMARY@;
  border: none;
  border-bottom: 1px solid @CARD_BORDER@;
  padding: 5px 8px;
  font-weight: 600;
}
QDialog#MainSettingsDialog QSlider::groove:horizontal {
  height: 6px;
  background: @INPUT_BORDER@;
  border-radius: 3px;
}
QDialog#MainSettingsDialog QSlider::sub-page:horizontal {
  background: @ACCENT_HEX@;
  border-radius: 3px;
}
QDialog#MainSettingsDialog QSlider::handle:horizontal {
  background: #ffffff;
  border: 2px solid @ACCENT_HEX@;
  width: 16px;
  height: 16px;
  margin: -6px 0;
  border-radius: 9px;
}
QDialog#MainSettingsDialog QPushButton#TierTickButton {
  background-color: transparent;
  border: none;
  padding: 2px 4px;
  color: @TEXT_MUTED@;
}
QDialog#MainSettingsDialog QPushButton#TierTickButton[activeTier="true"] {
  color: @ACCENT_HEX@;
  font-weight: 700;
}
)");

  qss.replace(QStringLiteral("@WINDOW_BG@"), window_bg);
  qss.replace(QStringLiteral("@SIDEBAR_BG@"), sidebar_bg);
  qss.replace(QStringLiteral("@SIDEBAR_BORDER@"), sidebar_border);
  qss.replace(QStringLiteral("@CARD_BG@"), card_bg);
  qss.replace(QStringLiteral("@CARD_BORDER@"), card_border);
  qss.replace(QStringLiteral("@DIVIDER_BG@"), divider_bg);
  qss.replace(QStringLiteral("@TEXT_PRIMARY@"), text_primary);
  qss.replace(QStringLiteral("@TEXT_MUTED@"), text_muted);
  qss.replace(QStringLiteral("@INPUT_BG@"), input_bg);
  qss.replace(QStringLiteral("@INPUT_BORDER@"), input_border);
  qss.replace(QStringLiteral("@BTN_BG@"), btn_bg);
  qss.replace(QStringLiteral("@BTN_HOVER@"), btn_hover);
  qss.replace(QStringLiteral("@NAV_HOVER@"), nav_hover);
  qss.replace(QStringLiteral("@INFO_BOX_BG@"), info_box_bg);
  qss.replace(QStringLiteral("@ACCENT_HEX@"), accent_hex);
  qss.replace(QStringLiteral("@ACCENT_TEXT@"), accent_text.name());
  qss.replace(QStringLiteral("@ACCENT_SOFT@"), accent_soft);
  qss.replace(QStringLiteral("@ACCENT_BORDER@"), accent_border);
  qss.replace(
      QStringLiteral("@WARNING_TEXT@"),
      dark ? QStringLiteral("#fbbf24") : QStringLiteral("#b45309"));
  qss.replace(
      QStringLiteral("@SUCCESS_TEXT@"),
      dark ? QStringLiteral("#4ade80") : QStringLiteral("#15803d"));
  qss.replace(
      QStringLiteral("@DANGER_TEXT@"),
      dark ? QStringLiteral("#f87171") : QStringLiteral("#dc2626"));
  return qss;
}

}  // namespace gui
}  // namespace mozc
