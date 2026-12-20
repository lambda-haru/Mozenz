// Copyright 2010-2021, Google Inc.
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
//     * Neither the name of Google Inc. nor the names of its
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

// Qt component of configure dialog for Mozenz.

#ifndef MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_H_
#define MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_H_

#include <QAbstractButton>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QEvent>
#include <QFrame>
#include <QLabel>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTableWidget>
#include <QTimer>
#include <array>
#include <memory>
#include <string>

#include "client/client_interface.h"
#include "gui/config_dialog/modern_widgets.h"
#include "gui/config_dialog/settings_model.h"

namespace mozc {
namespace gui {

class ConfigDialog : public QDialog {
  Q_OBJECT;

 public:
  ConfigDialog();
  explicit ConfigDialog(std::unique_ptr<client::ClientInterface> client);

 protected:
  void changeEvent(QEvent* event) override;

 protected slots:
  void OnButtonBoxClicked(QAbstractButton* button);
  void OnResetToDefaults();
  void OnOpenAdvancedSettings();
  void OnCheckConfigModified();

 private:
  void BuildUi();
  QWidget* BuildBasicsPage();
  QWidget* BuildAiLivePage();
  QWidget* BuildProfilesPage();
  QWidget* BuildDictionaryLearningPage();
  QWidget* WrapInScrollPage(const QString& title, const QString& subtitle,
                            QWidget* body);

  void ApplyTheme();
  void ReloadFromDisk();
  void PopulateAllUiFromState();
  void PopulateProfileRelatedUi();
  void UpdateComputeTierDisplay(ComputeTier tier);
  void UpdateConditionalControlStates();
  void RefreshModelAvailabilityStatus();
  void RefreshStatsSummary();
  void RebuildAppProfileTable();
  void SyncAppProfileTableToState();
  void OnComputeTierChosen(int tier_value);
  void MarkDirty();
  bool SaveAll();

  std::unique_ptr<client::ClientInterface> client_;
  ConfigDialogState state_;
  ComputeTierModelAvailability model_avail_;
  QTimer* config_watch_timer_ = nullptr;
  bool is_ja_ = false;
  bool is_populating_ui_ = false;
  bool is_applying_theme_ = false;
  bool has_unapplied_edits_ = false;

  // Shell & navigation
  QListWidget* sidebar_nav_ = nullptr;
  QStackedWidget* page_stack_ = nullptr;
  QPushButton* advanced_settings_button_ = nullptr;
  QPushButton* reset_defaults_button_ = nullptr;
  QDialogButtonBox* button_box_ = nullptr;

  // Page 0: Basics & Input
  QComboBox* input_mode_combo_ = nullptr;
  QPushButton* edit_roman_table_button_ = nullptr;
  QComboBox* keymap_combo_ = nullptr;
  QPushButton* edit_keymap_button_ = nullptr;
  QComboBox* punctuation_combo_ = nullptr;
  QComboBox* symbol_combo_ = nullptr;
  QComboBox* space_form_combo_ = nullptr;
  QComboBox* shift_mode_combo_ = nullptr;
  ToggleSwitch* shift_immediate_return_toggle_ = nullptr;

  QLabel* os_section_title_ = nullptr;
  SettingCard* os_card_ = nullptr;
  QComboBox* yen_sign_combo_ = nullptr;
  ToggleSwitch* japanese_layout_toggle_ = nullptr;
  ToggleSwitch* startup_toggle_ = nullptr;
  ToggleSwitch* mode_indicator_toggle_ = nullptr;
  ToggleSwitch* check_default_toggle_ = nullptr;

  // Page 1: AI & Live Conversion
  QLabel* compute_tier_badge_ = nullptr;
  QSlider* compute_tier_slider_ = nullptr;
  std::array<QPushButton*, 5> tier_tick_buttons_{};
  QLabel* compute_tier_summary_label_ = nullptr;
  QLabel* model_status_label_ = nullptr;
  ToggleSwitch* live_conversion_toggle_ = nullptr;
  ToggleSwitch* live_auto_commit_toggle_ = nullptr;
  ToggleSwitch* separator_conversion_toggle_ = nullptr;
  ToggleSwitch* separator_live_toggle_ = nullptr;
  ToggleSwitch* typo_correction_toggle_ = nullptr;
  ToggleSwitch* live_typo_correction_toggle_ = nullptr;
  ToggleSwitch* typo_context_detection_toggle_ = nullptr;
  QLabel* english_fallback_badge_ = nullptr;
  ToggleSwitch* english_fallback_toggle_ = nullptr;
  QPlainTextEdit* user_english_words_edit_ = nullptr;
  QLabel* suggest_badge_ = nullptr;
  ToggleSwitch* suggest_toggle_ = nullptr;
  QSpinBox* suggestions_size_spin_ = nullptr;

  // Page 2: Profiles
  QComboBox* profile_combo_ = nullptr;
  QPushButton* add_profile_button_ = nullptr;
  QPushButton* delete_profile_button_ = nullptr;
  QLabel* profile_desc_label_ = nullptr;
  ToggleSwitch* app_profile_switch_toggle_ = nullptr;
  QTableWidget* app_profile_table_ = nullptr;
  QPushButton* add_app_rule_button_ = nullptr;
  QPushButton* remove_app_rule_button_ = nullptr;

  // Page 3: Dictionary & Learning
  QPushButton* edit_user_dict_button_ = nullptr;
  QPushButton* word_register_button_ = nullptr;
  QLabel* learning_badge_ = nullptr;
  ToggleSwitch* learning_toggle_ = nullptr;
  ToggleSwitch* instant_mode_toggle_ = nullptr;
  ToggleSwitch* incognito_mode_toggle_ = nullptr;
  QPushButton* clear_learning_button_ = nullptr;
  QLabel* stats_live_value_ = nullptr;
  QLabel* stats_space_value_ = nullptr;
  QLabel* stats_overall_value_ = nullptr;
  QLabel* stats_neural_value_ = nullptr;
  QPushButton* refresh_stats_button_ = nullptr;
  QPushButton* reset_stats_button_ = nullptr;
};

}  // namespace gui
}  // namespace mozc

#endif  // MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_H_
