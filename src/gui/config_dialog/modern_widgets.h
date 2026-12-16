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

#ifndef MOZC_GUI_CONFIG_DIALOG_MODERN_WIDGETS_H_
#define MOZC_GUI_CONFIG_DIALOG_MODERN_WIDGETS_H_

#include <QAbstractButton>
#include <QElapsedTimer>
#include <QFrame>
#include <QLabel>
#include <QPalette>
#include <QString>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

namespace mozc {
namespace gui {

// Pill-shaped animated toggle switch painted with QPainter using the active
// QPalette (adapting automatically to OS Light/Dark themes and accent colors).
class ToggleSwitch : public QAbstractButton {
  Q_OBJECT

 public:
  explicit ToggleSwitch(QWidget* parent = nullptr);

  QSize sizeHint() const override;
  qreal handlePosition() const { return handle_pos_; }
  void setHandlePosition(qreal pos);

  // Updates checked state immediately without triggering animation.
  void SetCheckedImmediate(bool checked);

 protected:
  void paintEvent(QPaintEvent* event) override;
  void checkStateSet() override;
  void nextCheckState() override;

 private:
  void AnimateTo(bool checked);
  void OnAnimTick();

  qreal handle_pos_ = 0.0;
  qreal start_pos_ = 0.0;
  qreal target_pos_ = 0.0;
  QTimer* anim_timer_ = nullptr;
  QElapsedTimer anim_clock_;
};

// Rounded card container holding one or more stacked setting rows separated by
// hairline dividers.
class SettingCard : public QFrame {
  Q_OBJECT

 public:
  explicit SettingCard(QWidget* parent = nullptr);

  // Appends a row with title, optional subtitle, optional status badge, and a
  // right-aligned ToggleSwitch.
  QWidget* AddToggleRow(const QString& title, const QString& subtitle,
                        ToggleSwitch** out_toggle,
                        QLabel** out_badge = nullptr);

  // Appends a row with title, optional subtitle, optional status badge, and an
  // arbitrary right-aligned control widget (e.g., QComboBox, QPushButton).
  QWidget* AddControlRow(const QString& title, const QString& subtitle,
                         QWidget* control, QLabel** out_badge = nullptr);

  // Appends an arbitrary full-width widget block inside the card.
  void AddWidgetBlock(QWidget* widget, int top_margin = 12,
                      int bottom_margin = 12);

 private:
  void AppendDividerIfNeeded();

  QVBoxLayout* layout_ = nullptr;
  int row_count_ = 0;
};

// Creates a section title label placed above a SettingCard.
QLabel* CreateSectionTitleLabel(const QString& text, QWidget* parent = nullptr);

// Creates a compact pill badge label (hidden by default).
// `tone` can be "neutral", "warning", or "success".
QLabel* CreateBadgeLabel(const QString& text, const char* tone = "neutral",
                         QWidget* parent = nullptr);

// Updates the visual tone ("neutral", "warning", "success") of a badge label.
void SetBadgeTone(QLabel* badge, const char* tone);

// Builds an OS-adaptive stylesheet scoped to `QDialog#MainSettingsDialog` from
// the current application/system palette.
QString BuildSettingsDialogStyleSheet(const QPalette& palette);

}  // namespace gui
}  // namespace mozc

#endif  // MOZC_GUI_CONFIG_DIALOG_MODERN_WIDGETS_H_
