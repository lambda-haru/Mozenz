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
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QLineEdit>
#include <QListWidget>
#include <QMouseEvent>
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
#include "gui/config_dialog/config_dialog_common.h"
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

TEST_F(ConfigDialogUiTest,
       TypoCorrectionUiControlsRoundtripBetweenSimpleAndAdvanced) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  ConfigDialog dialog(nullptr);
  dialog.show();
  QApplication::processEvents();

  auto* typo_toggle = dialog.findChild<ToggleSwitch*>("TypoCorrectionToggle");
  auto* live_typo_toggle =
      dialog.findChild<ToggleSwitch*>("LiveTypoCorrectionToggle");
  auto* ctx_typo_toggle =
      dialog.findChild<ToggleSwitch*>("TypoContextDetectionToggle");
  auto* button_box = dialog.findChild<QDialogButtonBox*>();
  ASSERT_NE(typo_toggle, nullptr);
  ASSERT_NE(live_typo_toggle, nullptr);
  ASSERT_NE(ctx_typo_toggle, nullptr);
  ASSERT_NE(button_box, nullptr);
  QPushButton* apply_btn = button_box->button(QDialogButtonBox::Apply);
  ASSERT_NE(apply_btn, nullptr);

  EXPECT_TRUE(typo_toggle->isChecked());
  EXPECT_TRUE(live_typo_toggle->isChecked());
  EXPECT_FALSE(ctx_typo_toggle->isChecked());
  EXPECT_TRUE(live_typo_toggle->isEnabled());
  EXPECT_TRUE(ctx_typo_toggle->isEnabled());

  // Turning on contextual hiragana detection in Simple Settings enables Apply
  // and persists to mozenz_config.ini.
  ctx_typo_toggle->setChecked(true);
  QApplication::processEvents();
  EXPECT_TRUE(apply_btn->isEnabled());
  apply_btn->click();
  QApplication::processEvents();
  EXPECT_FALSE(apply_btn->isEnabled());

  const std::string ini_path =
      config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
  ASSERT_FALSE(ini_path.empty());
  GruPenaltyConfig persisted = config::GruConfigManager::LoadConfig(ini_path);
  EXPECT_TRUE(persisted.enable_typo_correction);
  EXPECT_TRUE(persisted.enable_live_typo_correction);
  EXPECT_TRUE(persisted.enable_typo_context_detection);

  // Toggling main typo switch off disables dependent sub-toggles.
  typo_toggle->setChecked(false);
  QApplication::processEvents();
  EXPECT_FALSE(live_typo_toggle->isEnabled());
  EXPECT_FALSE(ctx_typo_toggle->isEnabled());
  typo_toggle->setChecked(true);
  QApplication::processEvents();
  EXPECT_TRUE(live_typo_toggle->isEnabled());
  EXPECT_TRUE(ctx_typo_toggle->isEnabled());

  // Open Advanced Settings from persisted state and verify all typo widgets.
  ConfigDialogState state;
  LoadGruConfigIntoState(persisted, &state);
  AdvancedConfigDialog adv(&state, nullptr, &dialog);
  adv.show();
  QApplication::processEvents();

  auto* adv_typo = adv.findChild<QCheckBox*>("enableTypoCorrectionCheckBox");
  auto* adv_live = adv.findChild<QCheckBox*>("enableLiveTypoCorrectionCheckBox");
  auto* adv_ctx =
      adv.findChild<QCheckBox*>("enableTypoContextDetectionCheckBox");
  auto* adv_viterbi = adv.findChild<QSpinBox*>("typoTriggerViterbiCostSpinBox");
  auto* adv_margin =
      adv.findChild<QDoubleSpinBox*>("typoAutoFixMarginSpinBox");
  auto* adv_layout =
      adv.findChild<QComboBox*>("typoKeyboardLayoutComboBox");
  auto* adv_rows =
      adv.findChild<QLineEdit*>("typoCustomKeyboardRowsLineEdit");
  auto* adv_vowels =
      adv.findChild<QLineEdit*>("typoCustomVowelKeysLineEdit");
  auto* adv_yoon = adv.findChild<QLineEdit*>("typoCustomYoonKeysLineEdit");
  ASSERT_NE(adv_typo, nullptr);
  ASSERT_NE(adv_live, nullptr);
  ASSERT_NE(adv_ctx, nullptr);
  ASSERT_NE(adv_viterbi, nullptr);
  ASSERT_NE(adv_margin, nullptr);
  ASSERT_NE(adv_layout, nullptr);
  ASSERT_NE(adv_rows, nullptr);
  ASSERT_NE(adv_vowels, nullptr);
  ASSERT_NE(adv_yoon, nullptr);

  EXPECT_TRUE(adv_typo->isChecked());
  EXPECT_TRUE(adv_live->isChecked());
  EXPECT_TRUE(adv_ctx->isChecked());
  EXPECT_EQ(adv_layout->currentData().toString(), QLatin1String("qwerty"));
  EXPECT_FALSE(adv_rows->isEnabled());
  EXPECT_TRUE(adv_vowels->isEnabled());
  EXPECT_TRUE(adv_yoon->isEnabled());

  const int custom_idx = adv_layout->findData(QLatin1String("custom"));
  ASSERT_GE(custom_idx, 0);
  adv_layout->setCurrentIndex(custom_idx);
  QApplication::processEvents();
  EXPECT_TRUE(adv_rows->isEnabled());

  adv_rows->setText(QString::fromUtf8("qlu,.fwryp|eiao-ktnsh|zxcv;gdmjb"));
  adv_vowels->setText(QString::fromUtf8("eiaou"));
  adv_yoon->setText(QString::fromUtf8("y"));

  adv_ctx->setChecked(false);
  adv_viterbi->setValue(11500);
  adv_margin->setValue(2600.0);
  auto* adv_box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
  ASSERT_NE(adv_box, nullptr);
  QPushButton* adv_ok = adv_box->button(QDialogButtonBox::Ok);
  ASSERT_NE(adv_ok, nullptr);
  adv_ok->click();
  QApplication::processEvents();

  const GruPenaltyConfig finalized = FinalizeRootGruConfig(state);
  EXPECT_FALSE(finalized.enable_typo_context_detection);
  EXPECT_EQ(finalized.typo_trigger_viterbi_cost, 11500);
  EXPECT_DOUBLE_EQ(finalized.typo_auto_fix_margin, 2600.0);
  EXPECT_EQ(finalized.typo_keyboard_layout, "custom");
  EXPECT_EQ(finalized.typo_custom_keyboard_rows,
            "qlu,.fwryp|eiao-ktnsh|zxcv;gdmjb");
  EXPECT_EQ(finalized.typo_custom_vowel_keys, "eiaou");
  EXPECT_EQ(finalized.typo_custom_yoon_keys, "y");
}

TEST_F(ConfigDialogUiTest, AdvancedEnglishFallbackScoringControlsRoundTrip) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  GruPenaltyConfig base;
  base.enable_english_fallback = true;
  base.enable_english_fallback_scoring = true;
  base.english_fallback_promote_margin = 2.5;
  base.english_fallback_suggest_margin = 0.5;
  base.english_fallback_live_promote_margin = 4.5;
  base.english_fallback_low_cost_min_word_length = 4;
  base.english_fallback_user_word_bonus = 3.0;
  ConfigDialogState state;
  LoadGruConfigIntoState(base, &state);
  AdvancedConfigDialog adv(&state, nullptr, nullptr);
  adv.show();
  QApplication::processEvents();
  auto* scoring_cb =
      adv.findChild<QCheckBox*>("enableEnglishFallbackScoringCheckBox");
  auto* zenz_lp_sb = adv.findChild<QDoubleSpinBox*>(
      "englishFallbackContextTriggerZenzaiLpSpinBox");
  auto* gru_lp_sb = adv.findChild<QDoubleSpinBox*>(
      "englishFallbackContextTriggerGruLpSpinBox");
  auto* promote_sb =
      adv.findChild<QDoubleSpinBox*>("englishFallbackPromoteMarginSpinBox");
  auto* suggest_sb =
      adv.findChild<QDoubleSpinBox*>("englishFallbackSuggestMarginSpinBox");
  auto* live_promote_sb =
      adv.findChild<QDoubleSpinBox*>("englishFallbackLivePromoteMarginSpinBox");
  auto* low_cost_len_sb =
      adv.findChild<QSpinBox*>("englishFallbackLowCostMinWordLengthSpinBox");
  auto* user_bonus_sb =
      adv.findChild<QDoubleSpinBox*>("englishFallbackUserWordBonusSpinBox");

  ASSERT_NE(scoring_cb, nullptr);
  ASSERT_NE(zenz_lp_sb, nullptr);
  ASSERT_NE(gru_lp_sb, nullptr);
  ASSERT_NE(promote_sb, nullptr);
  ASSERT_NE(suggest_sb, nullptr);
  ASSERT_NE(live_promote_sb, nullptr);
  ASSERT_NE(low_cost_len_sb, nullptr);
  ASSERT_NE(user_bonus_sb, nullptr);

  EXPECT_TRUE(scoring_cb->isChecked());
  zenz_lp_sb->setValue(-1.10);
  gru_lp_sb->setValue(-4.75);
  promote_sb->setValue(3.00);
  suggest_sb->setValue(0.75);
  live_promote_sb->setValue(5.25);
  low_cost_len_sb->setValue(5);
  user_bonus_sb->setValue(4.00);

  auto* adv_box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
  ASSERT_NE(adv_box, nullptr);
  QPushButton* adv_ok = adv_box->button(QDialogButtonBox::Ok);
  ASSERT_NE(adv_ok, nullptr);
  adv_ok->click();
  QApplication::processEvents();

  const GruPenaltyConfig finalized = FinalizeRootGruConfig(state);
  EXPECT_TRUE(finalized.enable_english_fallback_scoring);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_context_trigger_zenzai_lp, -1.10);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_context_trigger_gru_lp, -4.75);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_promote_margin, 3.00);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_suggest_margin, 0.75);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_live_promote_margin, 5.25);
  EXPECT_EQ(finalized.english_fallback_low_cost_min_word_length, 5);
  EXPECT_DOUBLE_EQ(finalized.english_fallback_user_word_bonus, 4.00);
}

TEST_F(ConfigDialogUiTest,
       ComputeTierSyncsAllProfilesAndAdvancedApplyTracksDirtyCleanly) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  ConfigDialog dialog(nullptr);
  dialog.show();
  QApplication::processEvents();

  auto* slider = dialog.findChild<QSlider*>();
  auto* button_box = dialog.findChild<QDialogButtonBox*>();
  ASSERT_NE(slider, nullptr);
  ASSERT_NE(button_box, nullptr);
  QPushButton* apply_btn = button_box->button(QDialogButtonBox::Apply);
  ASSERT_NE(apply_btn, nullptr);

  // Move to Tier 1 (Ultra Light / GRU-only) and apply.
  slider->setValue(1);
  QApplication::processEvents();
  apply_btn->click();
  QApplication::processEvents();

  const std::string ini_path =
      config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
  const GruPenaltyConfig persisted =
      config::GruConfigManager::LoadConfig(ini_path);
  EXPECT_EQ(persisted.neural_engine_mode, "gru");
  // Builtin profiles (coding/business/etc.) must also honor Tier 1 rather than
  // keeping stale neural_engine_mode = "auto".
  EXPECT_EQ(
      config::GruConfigManager::GetEffectiveProfileConfig(persisted, "coding")
          .neural_engine_mode,
      "gru");
  EXPECT_EQ(
      config::GruConfigManager::GetEffectiveProfileConfig(persisted, "business")
          .neural_engine_mode,
      "gru");

  // AdvancedConfigDialog OK with zero edits must NOT report unapplied edits,
  // and Apply must keep Apply disabled afterward.
  ConfigDialogState state;
  LoadGruConfigIntoState(persisted, &state);
  {
    AdvancedConfigDialog adv(&state, nullptr, &dialog);
    adv.show();
    QApplication::processEvents();
    auto* adv_box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
    ASSERT_NE(adv_box, nullptr);
    QPushButton* adv_ok = adv_box->button(QDialogButtonBox::Ok);
    QPushButton* adv_apply = adv_box->button(QDialogButtonBox::Apply);
    ASSERT_NE(adv_ok, nullptr);
    ASSERT_NE(adv_apply, nullptr);
    EXPECT_FALSE(adv_apply->isEnabled());
    EXPECT_FALSE(adv.has_unapplied_edits());
    adv_ok->click();
    QApplication::processEvents();
    EXPECT_FALSE(adv.has_unapplied_edits());
  }
  {
    AdvancedConfigDialog adv(&state, nullptr, &dialog);
    adv.show();
    QApplication::processEvents();
    auto* threshold_spin =
        adv.findChild<QSpinBox*>("liveConversionLengthThresholdSpinBox");
    auto* adv_box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
    ASSERT_NE(threshold_spin, nullptr);
    ASSERT_NE(adv_box, nullptr);
    QPushButton* adv_apply = adv_box->button(QDialogButtonBox::Apply);
    ASSERT_NE(adv_apply, nullptr);
    threshold_spin->setValue(30);
    QApplication::processEvents();
    EXPECT_TRUE(adv_apply->isEnabled());
    EXPECT_TRUE(adv.has_unapplied_edits());
    adv_apply->click();
    QApplication::processEvents();
    EXPECT_FALSE(adv_apply->isEnabled());
    EXPECT_FALSE(adv.has_unapplied_edits());
    EXPECT_TRUE(adv.applied_to_disk());
  }
}

TEST_F(ConfigDialogUiTest, ToggleSwitchClickAndSetCheckedAnimateHandlePosition) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  ToggleSwitch toggle;
  toggle.SetCheckedImmediate(false);
  toggle.show();
  QApplication::processEvents();
  EXPECT_FALSE(toggle.isChecked());
  EXPECT_DOUBLE_EQ(toggle.handlePosition(), 0.0);

  auto wait_ms = [](int ms) {
    QElapsedTimer timer;
    timer.start();
    while (timer.elapsed() < ms) {
      QApplication::processEvents(QEventLoop::AllEvents, 20);
    }
  };

  // User click must animate handlePosition to 1.0, not just flip color.
  toggle.click();
  EXPECT_TRUE(toggle.isChecked());
  wait_ms(220);
  EXPECT_DOUBLE_EQ(toggle.handlePosition(), 1.0);

  // Clicking again must animate handlePosition back to 0.0.
  toggle.click();
  EXPECT_FALSE(toggle.isChecked());
  wait_ms(220);
  EXPECT_DOUBLE_EQ(toggle.handlePosition(), 0.0);

  // Programmatic setChecked must also animate handlePosition.
  toggle.setChecked(true);
  EXPECT_TRUE(toggle.isChecked());
  wait_ms(220);
  EXPECT_DOUBLE_EQ(toggle.handlePosition(), 1.0);

  // SetCheckedImmediate snaps without waiting for animation.
  toggle.SetCheckedImmediate(false);
  EXPECT_FALSE(toggle.isChecked());
  EXPECT_DOUBLE_EQ(toggle.handlePosition(), 0.0);

  // Also test mouse click on a ToggleSwitch inside ConfigDialog.
  ConfigDialog dialog(nullptr);
  dialog.show();
  auto* nav = dialog.findChild<QListWidget*>("SidebarNav");
  ASSERT_NE(nav, nullptr);
  nav->setCurrentRow(1);  // AI & Live Conversion page.
  QApplication::processEvents();

  auto* typo_toggle = dialog.findChild<ToggleSwitch*>("TypoCorrectionToggle");
  ASSERT_NE(typo_toggle, nullptr);
  const bool initial = typo_toggle->isChecked();
  const qreal initial_pos = typo_toggle->handlePosition();
  EXPECT_DOUBLE_EQ(initial_pos, initial ? 1.0 : 0.0);

  const QPointF center(typo_toggle->width() / 2.0,
                       typo_toggle->height() / 2.0);
  QMouseEvent press(QEvent::MouseButtonPress, center,
                    typo_toggle->mapToGlobal(center), Qt::LeftButton,
                    Qt::LeftButton, Qt::NoModifier);
  QMouseEvent release(QEvent::MouseButtonRelease, center,
                      typo_toggle->mapToGlobal(center), Qt::LeftButton,
                      Qt::NoButton, Qt::NoModifier);
  QApplication::sendEvent(typo_toggle, &press);
  QApplication::sendEvent(typo_toggle, &release);
  EXPECT_EQ(typo_toggle->isChecked(), !initial);
  wait_ms(220);
  EXPECT_DOUBLE_EQ(typo_toggle->handlePosition(), initial ? 0.0 : 1.0);
}

TEST_F(ConfigDialogUiTest,
       ClearProfilePersonalizationFilesRemovesTargetProfileData) {
  GruPenaltyConfig root_cfg;
  const std::string coding_model =
      config::GruConfigManager::ResolveProfileUserModelFilePath(
          "coding", root_cfg.gru_user_model_path);
  const std::string coding_ngram =
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
          "coding", root_cfg.zenzai_user_ngram_path);
  const std::string coding_alpha =
      config::GruConfigManager::ResolveProfileAlphaStateFilePath("coding");
  const std::string coding_seg =
      config::GruConfigManager::ResolveProfileHistoryFileName(
          "user://segment.db", "coding");
  const std::string coding_bnd =
      config::GruConfigManager::ResolveProfileHistoryFileName(
          "user://boundary.db", "coding");
  const std::string coding_hist =
      config::GruConfigManager::ResolveProfileHistoryFileName(
          "user://.history.db", "coding");

  const std::string default_seg =
      config::GruConfigManager::ResolveProfileHistoryFileName(
          "user://segment.db", "default");
  const std::string default_model =
      config::GruConfigManager::ResolveProfileUserModelFilePath(
          "default", root_cfg.gru_user_model_path);

  ASSERT_TRUE(FileUtil::SetContents(coding_model, "m").ok());
  ASSERT_TRUE(FileUtil::SetContents(coding_ngram, "n").ok());
  ASSERT_TRUE(FileUtil::SetContents(coding_alpha, "{}").ok());
  ASSERT_TRUE(FileUtil::SetContents(coding_seg, "s").ok());
  ASSERT_TRUE(FileUtil::SetContents(coding_bnd, "b").ok());
  ASSERT_TRUE(FileUtil::SetContents(coding_hist, "h").ok());
  ASSERT_TRUE(FileUtil::SetContents(default_seg, "keep_seg").ok());
  ASSERT_TRUE(FileUtil::SetContents(default_model, "keep_model").ok());

  ClearProfilePersonalizationFiles("coding", root_cfg);

  EXPECT_FALSE(FileUtil::FileExists(coding_model).ok());
  EXPECT_FALSE(FileUtil::FileExists(coding_ngram).ok());
  EXPECT_FALSE(FileUtil::FileExists(coding_alpha).ok());
#ifdef __linux__
  EXPECT_FALSE(FileUtil::FileExists(coding_seg).ok());
  EXPECT_FALSE(FileUtil::FileExists(coding_bnd).ok());
  EXPECT_FALSE(FileUtil::FileExists(coding_hist).ok());
#endif
  EXPECT_TRUE(FileUtil::FileExists(default_seg).ok());
  EXPECT_TRUE(FileUtil::FileExists(default_model).ok());
}

TEST_F(ConfigDialogUiTest, UserHistoryBonusSpinBoxRoundTripsProfileConfig) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  ConfigDialogState state;
  GruPenaltyConfig root_cfg;
  LoadGruConfigIntoState(root_cfg, &state);
  state.current_profile = "coding";
  MutableActiveProfile(&state)->user_history_bonus = 650.0;

  AdvancedConfigDialog adv(&state, nullptr);
  auto* spin = adv.findChild<QDoubleSpinBox*>("gruUserHistoryBonusSpinBox");
  ASSERT_NE(spin, nullptr);
  EXPECT_DOUBLE_EQ(spin->value(), 650.0);
  EXPECT_DOUBLE_EQ(spin->minimum(), 0.0);
  EXPECT_DOUBLE_EQ(spin->maximum(), 5000.0);
  EXPECT_DOUBLE_EQ(spin->singleStep(), 50.0);

  spin->setValue(950.0);
  auto* box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
  ASSERT_NE(box, nullptr);
  auto* apply = box->button(QDialogButtonBox::Apply);
  ASSERT_NE(apply, nullptr);
  EXPECT_TRUE(apply->isEnabled());
}

TEST_F(ConfigDialogUiTest, ClearingCodingZenzaiTopicEnablesApplyAndPersists) {
  int argc = 1;
  char arg0[] = "config_dialog_test";
  char* argv[] = {arg0, nullptr};
  auto app = GuiUtil::InitQt(argc, argv);

  const std::string ini_path =
      config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
  ConfigDialogState state;
  GruPenaltyConfig root_cfg;
  root_cfg.current_profile = "coding";
  ASSERT_TRUE(config::GruConfigManager::SaveConfig(root_cfg, ini_path));
  LoadGruConfigIntoState(root_cfg, &state);

  AdvancedConfigDialog adv(&state, nullptr);
  auto* topic_edit = adv.findChild<QLineEdit*>("zenzaiTopicLineEdit");
  ASSERT_NE(topic_edit, nullptr);
  EXPECT_EQ(topic_edit->text(), QString::fromUtf8("プログラミング・技術"));

  auto* box = adv.findChild<QDialogButtonBox*>("configDialogButtonBox");
  ASSERT_NE(box, nullptr);
  auto* apply = box->button(QDialogButtonBox::Apply);
  ASSERT_NE(apply, nullptr);
  EXPECT_FALSE(apply->isEnabled());

  topic_edit->setText(QString());
  EXPECT_TRUE(apply->isEnabled());

  apply->click();
  QApplication::processEvents();

  config::GruConfigManager::InvalidateConfigCache();
  const GruPenaltyConfig reloaded =
      config::GruConfigManager::LoadConfig(ini_path);
  EXPECT_EQ(
      config::GruConfigManager::GetEffectiveProfileConfig(reloaded, "coding")
          .zenzai_topic,
      "");
}

}  // namespace
}  // namespace gui
}  // namespace mozc
