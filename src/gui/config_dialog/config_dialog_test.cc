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

#include "gui/config_dialog/config_dialog.h"

#include <QApplication>
#include <QColor>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QListWidget>
#include <QPalette>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTableWidget>
#include <memory>
#include <string>

#include "base/file_util.h"
#include "config/config_handler.h"
#include "config/gru_config.h"
#include "gui/base/util.h"
#include "gui/config_dialog/advanced_config_dialog.h"
#include "gui/config_dialog/modern_widgets.h"
#include "gui/config_dialog/settings_model.h"
#include "protocol/config.pb.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"

namespace mozc {
namespace gui {
namespace {

class ConfigDialogUiTest : public testing::TestWithTempUserProfile {
 protected:
  void SetUp() override { qputenv("QT_QPA_PLATFORM", "offscreen"); }
};

TEST_F(ConfigDialogUiTest, MainAndAdvancedDialogsConstructAndSwitchPages) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  ConfigDialog dialog(nullptr);
  dialog.show();
  QApplication::processEvents();

  auto* nav = dialog.findChild<QListWidget*>("SidebarNav");
  auto* stack = dialog.findChild<QStackedWidget*>();
  ASSERT_NE(nav, nullptr);
  ASSERT_NE(stack, nullptr);
  EXPECT_EQ(nav->count(), 4);
  EXPECT_EQ(stack->count(), 4);

  for (int i = 0; i < 4; ++i) {
    nav->setCurrentRow(i);
    QApplication::processEvents();
    EXPECT_EQ(stack->currentIndex(), i);
  }

  // Also test dark palette rendering.
  QPalette dark_pal;
  dark_pal.setColor(QPalette::Window, QColor(28, 28, 30));
  dark_pal.setColor(QPalette::WindowText, QColor(241, 243, 245));
  dark_pal.setColor(QPalette::Base, QColor(36, 38, 44));
  dark_pal.setColor(QPalette::Text, QColor(241, 243, 245));
  dark_pal.setColor(QPalette::Button, QColor(50, 53, 61));
  dark_pal.setColor(QPalette::ButtonText, QColor(241, 243, 245));
  dark_pal.setColor(QPalette::Highlight, QColor(59, 130, 246));
  dark_pal.setColor(QPalette::HighlightedText, QColor(255, 255, 255));
  app->setPalette(dark_pal);
  QApplication::processEvents();

  // Move the 5-stage slider across all 5 tiers and apply to disk.
  auto* slider = dialog.findChild<QSlider*>();
  auto* button_box = dialog.findChild<QDialogButtonBox*>();
  ASSERT_NE(slider, nullptr);
  ASSERT_NE(button_box, nullptr);
  QPushButton* apply_btn = button_box->button(QDialogButtonBox::Apply);
  ASSERT_NE(apply_btn, nullptr);
  EXPECT_FALSE(apply_btn->isEnabled());

  slider->setValue(5);
  QApplication::processEvents();
  EXPECT_TRUE(apply_btn->isEnabled());

  apply_btn->click();
  QApplication::processEvents();
  EXPECT_FALSE(apply_btn->isEnabled());

  // Verify persisted mozenz_config.ini reflects Tier 5.
  const std::string ini_path =
      config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
  ASSERT_FALSE(ini_path.empty());
  const GruPenaltyConfig persisted = config::GruConfigManager::LoadConfig(ini_path);
  EXPECT_EQ(persisted.neural_engine_mode, "zenzai");
  EXPECT_EQ(persisted.live_conversion_length_threshold, 28);
  EXPECT_EQ(persisted.zenzai_max_rerank_candidates, 8);

  // Verify dark & light stylesheets render cleanly without unresolved tokens.
  const QString dark_qss = BuildSettingsDialogStyleSheet(dark_pal);
  EXPECT_FALSE(dark_qss.contains(QChar('@')));

  QPalette light_pal;
  light_pal.setColor(QPalette::Window, QColor(245, 246, 248));
  light_pal.setColor(QPalette::Highlight, QColor(37, 99, 235));
  const QString light_qss = BuildSettingsDialogStyleSheet(light_pal);
  EXPECT_FALSE(light_qss.contains(QChar('@')));

  // Construct AdvancedConfigDialog on top of shared state and verify tabs.
  ConfigDialogState state;
  LoadGruConfigIntoState(persisted, &state);
  AdvancedConfigDialog adv(&state, nullptr, &dialog);
  adv.show();
  QApplication::processEvents();
  auto* tab_widget = adv.findChild<QTabWidget*>("configDialogTabWidget");
  ASSERT_NE(tab_widget, nullptr);
  EXPECT_GE(tab_widget->count(), 8);

  auto* threshold_spin =
      adv.findChild<QSpinBox*>("liveConversionLengthThresholdSpinBox");
  ASSERT_NE(threshold_spin, nullptr);
  EXPECT_EQ(threshold_spin->value(), 28);
  threshold_spin->setValue(35);
  auto* adv_box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
  ASSERT_NE(adv_box, nullptr);
  QPushButton* adv_ok = adv_box->button(QDialogButtonBox::Ok);
  ASSERT_NE(adv_ok, nullptr);
  adv_ok->click();
  QApplication::processEvents();
  EXPECT_EQ(state.root_gru_config.live_conversion_length_threshold, 35);
}

}  // namespace
}  // namespace gui
}  // namespace mozc
