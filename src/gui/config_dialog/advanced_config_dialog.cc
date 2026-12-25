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

#include "gui/config_dialog/advanced_config_dialog.h"

#include <QApplication>
#include <QFileDialog>
#include <QIcon>
#include <QLocale>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QStyle>
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "base/file_util.h"
#include "config/config_handler.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "gui/base/util.h"
#include "gui/config_dialog/config_dialog_common.h"
#include "gui/config_dialog/settings_model.h"
#include "protocol/config.pb.h"

#ifdef _WIN32
#include "base/run_level.h"
#include "gui/base/win_util.h"
#endif  // _WIN32

namespace mozc {
namespace gui {
namespace {

constexpr int kPreeditMethodSize = 2;

constexpr absl::string_view kAdvancedQss = R"(
QFrame[class="setting-group-layout"] {
  padding: 0em 1em;
}
)";

bool IsJaUi() {
  return QLocale::system().language() == QLocale::Japanese ||
         QLocale().language() == QLocale::Japanese;
}

template <typename T>
void ConnectAll(const QList<T*>& objects, const char* signal,
                const QObject* receiver, const char* slot) {
  for (T* obj : objects) {
    QObject::connect(obj, signal, receiver, slot);
  }
}

void SetComboboxForPreeditMethod(const config::Config& config,
                                 QComboBox* combobox) {
  int index = static_cast<int>(config.preedit_method());
#ifdef _WIN32
  if (config.use_keyboard_to_change_preedit_method()) {
    index += kPreeditMethodSize;
  }
#endif  // _WIN32
  combobox->setCurrentIndex(index);
}

void GetComboboxForPreeditMethod(const QComboBox* combobox,
                                 config::Config* config) {
  const int index = combobox->currentIndex();
  if (index >= kPreeditMethodSize) {
    config->set_preedit_method(
        static_cast<config::Config_PreeditMethod>(index - kPreeditMethodSize));
    config->set_use_keyboard_to_change_preedit_method(true);
  } else {
    config->set_preedit_method(
        static_cast<config::Config_PreeditMethod>(index));
    config->set_use_keyboard_to_change_preedit_method(false);
  }
}

}  // namespace

AdvancedConfigDialog::AdvancedConfigDialog(ConfigDialogState* shared_state,
                                           client::ClientInterface* client,
                                           QWidget* parent)
    : QDialog(parent), shared_state_(shared_state), client_(client) {
  setupUi(this);
  setStyleSheet(QString::fromUtf8(kAdvancedQss.data(), kAdvancedQss.size()));

  Qt::WindowFlags flags = windowFlags();
  flags &= ~Qt::WindowContextHelpButtonHint;
  setWindowFlags(flags);
  setWindowModality(Qt::WindowModal);

#ifdef _WIN32
  miscStartupWidget->setVisible(false);
#endif  // _WIN32

#ifdef __APPLE__
  miscDefaultIMEWidget->setVisible(false);
  miscAdministrationWidget->setVisible(false);
#endif  // __APPLE__

#if defined(__linux__)
  miscDefaultIMEWidget->setVisible(false);
  miscAdministrationWidget->setVisible(false);
  miscStartupWidget->setVisible(false);
#endif  // __linux__

#ifdef NDEBUG
  miscLoggingWidget->setVisible(false);
#if defined(__linux__)
  const int misc_tab_index = configDialogTabWidget->indexOf(miscTab);
  if (misc_tab_index >= 0) {
    configDialogTabWidget->removeTab(misc_tab_index);
  }
#endif  // __linux__
#endif  // NDEBUG

  suggestionsSizeSpinBox->setRange(1, 9);

  punctuationsSettingComboBox->addItem(QString::fromUtf8("、。"));
  punctuationsSettingComboBox->addItem(QString::fromUtf8("，．"));
  punctuationsSettingComboBox->addItem(QString::fromUtf8("、．"));
  punctuationsSettingComboBox->addItem(QString::fromUtf8("，。"));

  symbolsSettingComboBox->addItem(QString::fromUtf8("「」・"));
  symbolsSettingComboBox->addItem(QString::fromUtf8("[]／"));
  symbolsSettingComboBox->addItem(QString::fromUtf8("「」／"));
  symbolsSettingComboBox->addItem(QString::fromUtf8("[]・"));

  keymapSettingComboBox->addItem(tr("Custom keymap"));
  keymapSettingComboBox->addItem(tr("ATOK"));
  keymapSettingComboBox->addItem(tr("MS-IME"));
  keymapSettingComboBox->addItem(tr("Kotoeri"));

  inputModeComboBox->addItem(tr("Romaji"));
  inputModeComboBox->addItem(tr("Kana"));
#ifdef _WIN32
  inputModeComboBox->addItem(tr("Romaji (switchable)"));
  inputModeComboBox->addItem(tr("Kana (switchable)"));
#endif  // _WIN32

  spaceCharacterFormComboBox->addItem(tr("Follow input mode"));
  spaceCharacterFormComboBox->addItem(tr("Fullwidth"));
  spaceCharacterFormComboBox->addItem(tr("Halfwidth"));

  selectionShortcutModeComboBox->addItem(tr("No shortcut"));
  selectionShortcutModeComboBox->addItem(tr("1 -- 9"));
  selectionShortcutModeComboBox->addItem(tr("A -- L"));

  historyLearningLevelComboBox->addItem(tr("Yes"));
  historyLearningLevelComboBox->addItem(tr("Yes (don't record new data)"));
  historyLearningLevelComboBox->addItem(tr("No"));

  shiftKeyModeSwitchComboBox->addItem(tr("Off"));
  shiftKeyModeSwitchComboBox->addItem(tr("Alphanumeric"));
  shiftKeyModeSwitchComboBox->addItem(tr("Katakana"));

  numpadCharacterFormComboBox->addItem(tr("Follow input mode"));
  numpadCharacterFormComboBox->addItem(tr("Fullwidth"));
  numpadCharacterFormComboBox->addItem(tr("Halfwidth"));
  numpadCharacterFormComboBox->addItem(tr("Direct input"));

  verboseLevelComboBox->addItem(tr("0"));
  verboseLevelComboBox->addItem(tr("1"));
  verboseLevelComboBox->addItem(tr("2"));

  yenSignComboBox->addItem(tr("Yen Sign ¥"));
  yenSignComboBox->addItem(tr("Backslash \\"));

#ifndef __APPLE__
  yenSignLabel->hide();
  yenSignComboBox->hide();
  useJapaneseLayout->hide();
#endif  // !__APPLE__

#ifndef _WIN32
  useModeIndicator->hide();
#endif  // !_WIN32

  configDialogButtonBox->button(QDialogButtonBox::Ok)->setText(tr("  Ok  "));
  configDialogButtonBox->button(QDialogButtonBox::Cancel)
      ->setText(tr("Cancel"));
  configDialogButtonBox->button(QDialogButtonBox::Apply)->setText(tr("Apply"));

  QObject::connect(configDialogButtonBox, SIGNAL(clicked(QAbstractButton*)),
                   this, SLOT(clicked(QAbstractButton*)));
  QObject::connect(clearUserHistoryButton, SIGNAL(clicked()), this,
                   SLOT(ClearUserHistory()));
  QObject::connect(editUserDictionaryButton, SIGNAL(clicked()), this,
                   SLOT(EditUserDictionary()));
  QObject::connect(editKeymapButton, SIGNAL(clicked()), this,
                   SLOT(EditKeymap()));
  QObject::connect(resetToDefaultsButton, SIGNAL(clicked()), this,
                   SLOT(ResetToDefaults()));
  QObject::connect(editRomanTableButton, SIGNAL(clicked()), this,
                   SLOT(EditRomanTable()));
  QObject::connect(inputModeComboBox, SIGNAL(currentIndexChanged(int)), this,
                   SLOT(SelectInputModeSetting(int)));
  QObject::connect(useAutoConversion, SIGNAL(stateChanged(int)), this,
                   SLOT(SelectAutoConversionSetting(int)));
  QObject::connect(historySuggestCheckBox, SIGNAL(stateChanged(int)), this,
                   SLOT(SelectSuggestionSetting(int)));
  QObject::connect(dictionarySuggestCheckBox, SIGNAL(stateChanged(int)), this,
                   SLOT(SelectSuggestionSetting(int)));
  QObject::connect(realtimeConversionCheckBox, SIGNAL(stateChanged(int)), this,
                   SLOT(SelectSuggestionSetting(int)));
  QObject::connect(launchAdministrationDialogButton, SIGNAL(clicked()), this,
                   SLOT(LaunchAdministrationDialog()));
  QObject::connect(launchAdministrationDialogButtonForUsageStats,
                   SIGNAL(clicked()), this, SLOT(LaunchAdministrationDialog()));
  QObject::connect(browseGruModelPathButton, SIGNAL(clicked()), this,
                   SLOT(BrowseGruModelPath()));
  QObject::connect(browseGruChardataPathButton, SIGNAL(clicked()), this,
                   SLOT(BrowseGruChardataPath()));
  QObject::connect(browseGruUserModelPathButton, SIGNAL(clicked()), this,
                   SLOT(BrowseGruUserModelPath()));
  QObject::connect(resetGruUserModelButton, SIGNAL(clicked()), this,
                   SLOT(ResetGruUserModel()));
  QObject::connect(browseZenzaiModelPathButton, SIGNAL(clicked()), this,
                   SLOT(BrowseZenzaiModelPath()));
  QObject::connect(browseZenzaiUserNgramPathButton, SIGNAL(clicked()), this,
                   SLOT(BrowseZenzaiUserNgramPath()));
  QObject::connect(resetZenzaiNgramButton, SIGNAL(clicked()), this,
                   SLOT(ResetZenzaiUserNgram()));
  QObject::connect(reloadGruConfigButton, SIGNAL(clicked()), this,
                   SLOT(ReloadGruConfigFromDisk()));

  SetupMogruUi();

  usageStatsMessage->installEventFilter(this);
  incognitoModeMessage->installEventFilter(this);

#ifndef _WIN32
  checkDefaultCheckBox->setVisible(false);
  checkDefaultLine->setVisible(false);
  checkDefaultLabel->setVisible(false);
#endif  // !_WIN32

#ifdef _WIN32
  launchAdministrationDialogButton->setEnabled(true);
  if (!mozc::RunLevel::IsElevatedByUAC()) {
    const QIcon& vista_shield_icon =
        QApplication::style()->standardIcon(QStyle::SP_VistaShield);
    launchAdministrationDialogButton->setIcon(vista_shield_icon);
    launchAdministrationDialogButtonForUsageStats->setIcon(vista_shield_icon);
  }
  usageStatsCheckBox->setDisabled(true);
  usageStatsCheckBox->setVisible(false);
  usageStatsMessage->setDisabled(true);
  usageStatsMessage->setVisible(false);
#else
  launchAdministrationDialogButton->setEnabled(false);
  launchAdministrationDialogButton->setVisible(false);
  launchAdministrationDialogButtonForUsageStats->setEnabled(false);
  launchAdministrationDialogButtonForUsageStats->setVisible(false);
  administrationLine->setVisible(false);
  administrationLabel->setVisible(false);
  dictionaryPreloadingAndUACLabel->setVisible(false);
#endif  // _WIN32

#ifdef __linux__
  usageStatsLabel->setEnabled(false);
  usageStatsLabel->setVisible(false);
  usageStatsLine->setEnabled(false);
  usageStatsLine->setVisible(false);
  usageStatsMessage->setEnabled(false);
  usageStatsMessage->setVisible(false);
  usageStatsCheckBox->setEnabled(false);
  usageStatsCheckBox->setVisible(false);
#endif  // __linux__

  GuiUtil::ReplaceWidgetLabels(this);
  const bool is_ja = IsJaUi();
  setWindowTitle(
      is_ja ? QString::fromUtf8("%1 詳細設定").arg(GuiUtil::ProductName())
            : QString::fromUtf8("%1 Advanced Settings")
                  .arg(GuiUtil::ProductName()));

  LoadFromSharedState();

  ConnectAll(findChildren<QCheckBox*>(), SIGNAL(clicked()), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QComboBox*>(), SIGNAL(activated(int)), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QSpinBox*>(), SIGNAL(editingFinished()), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QSpinBox*>(), SIGNAL(valueChanged(int)), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QDoubleSpinBox*>(), SIGNAL(editingFinished()), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QDoubleSpinBox*>(), SIGNAL(valueChanged(double)), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QLineEdit*>(), SIGNAL(textChanged(QString)), this,
             SLOT(EnableApplyButton()));
  ConnectAll(findChildren<QPlainTextEdit*>(), SIGNAL(textChanged()), this,
             SLOT(EnableApplyButton()));

  configDialogButtonBox->button(QDialogButtonBox::Apply)->setEnabled(false);
  has_unapplied_edits_ = false;

  gru_config_watch_timer_ = new QTimer(this);
  QObject::connect(gru_config_watch_timer_, SIGNAL(timeout()), this,
                   SLOT(CheckGruConfigFileModified()));
  gru_config_watch_timer_->start(1000);

#ifdef CHANNEL_DEV
  usageStatsCheckBox->setEnabled(false);
#endif  // CHANNEL_DEV
}

void AdvancedConfigDialog::LoadFromSharedState() {
  const bool was_loading = is_loading_ui_;
  is_loading_ui_ = true;
  if (shared_state_ != nullptr) {
    local_state_ = *shared_state_;
  } else {
    ReloadAllStateFromDisk(client_, &local_state_);
  }
  LoadProtoToUi(local_state_.proto_config);

  if (!local_state_.gru_config_path.empty()) {
    gruConfigFilePathLabel->setText(
        QString::fromUtf8(local_state_.gru_config_path.c_str()));
  }
  PopulateRootWidgetsFromGruConfig(local_state_.root_gru_config);
  PopulateProfileComboBox(local_state_.current_profile);
  PopulateWidgetsFromProfile(ActiveProfile(local_state_));
  RefreshConversionStatsUi();

  SelectAutoConversionSetting(
      static_cast<int>(local_state_.proto_config.use_auto_conversion()));
  SelectInputModeSetting(inputModeComboBox->currentIndex());
  SelectSuggestionSetting(0);

#ifndef _WIN32
  usageStatsCheckBox->setChecked(local_state_.usage_stats_enabled);
#else
  IMEHotKeyDisabledCheckBox->setChecked(local_state_.ime_hotkey_disabled);
#endif  // !_WIN32

#ifdef __APPLE__
  startupCheckBox->setChecked(local_state_.startup_enabled);
#endif  // __APPLE__
  is_loading_ui_ = was_loading;
}

void AdvancedConfigDialog::SaveUiToLocalState() {
  SaveUiToProto(&local_state_.proto_config);

  // Sync global fields onto local_state_.root_gru_config and current profile
  local_state_.root_gru_config.enable_zenzai_rewriter =
      enableZenzaiRewriterCheckBox->isChecked();
  local_state_.root_gru_config.zenzai_prompt_version =
      zenzaiPromptVersionComboBox->currentData().toString().toStdString();
  if (local_state_.root_gru_config.zenzai_prompt_version.empty()) {
    local_state_.root_gru_config.zenzai_prompt_version = "v3";
  }
  local_state_.root_gru_config.zenzai_live_timeout_ms =
      zenzaiLiveTimeoutSpinBox->value();
  local_state_.root_gru_config.zenzai_conversion_timeout_ms =
      zenzaiConversionTimeoutSpinBox->value();
  local_state_.root_gru_config.zenzai_max_left_context_chars =
      zenzaiMaxLeftContextCharsSpinBox->value();
  local_state_.root_gru_config.zenzai_max_right_context_chars =
      zenzaiMaxRightContextCharsSpinBox->value();
  local_state_.root_gru_config.zenzai_threads = zenzaiThreadsSpinBox->value();
  local_state_.root_gru_config.zenzai_gpu_layers =
      zenzaiGpuLayersSpinBox->value();

  local_state_.root_gru_config.enable_gru_rewriter =
      enableGruRewriterCheckBox->isChecked();
  local_state_.root_gru_config.enable_live_conversion =
      enableLiveConversionCheckBox->isChecked();
  local_state_.root_gru_config.show_gru_score = showGruScoreCheckBox->isChecked();
  local_state_.root_gru_config.show_segment_separator_in_conversion =
      showSegmentSeparatorInConversionCheckBox->isChecked();
  local_state_.root_gru_config.show_segment_separator_in_live_conversion =
      showSegmentSeparatorInLiveConversionCheckBox->isChecked();
  local_state_.root_gru_config.enable_live_conversion_prefix_freezing =
      enableLiveConversionPrefixFreezingCheckBox->isChecked();
  local_state_.root_gru_config.enable_live_conversion_auto_commit =
      enableLiveConversionAutoCommitCheckBox->isChecked();
  local_state_.root_gru_config.live_conversion_auto_commit_priority =
      liveConversionAutoCommitPriorityComboBox->currentData()
          .toString()
          .toStdString();
  if (local_state_.root_gru_config.live_conversion_auto_commit_priority !=
      "zenzai") {
    local_state_.root_gru_config.live_conversion_auto_commit_priority = "gru";
  }
  local_state_.root_gru_config.enable_shift_immediate_japanese_return =
      enableShiftImmediateJapaneseReturnCheckBox->isChecked();
  local_state_.root_gru_config.live_conversion_length_threshold =
      liveConversionLengthThresholdSpinBox->value();
  local_state_.root_gru_config.live_conversion_excluded_hiragana_characters =
      liveConversionExcludedHiraganaCharactersSpinBox->value();

  local_state_.root_gru_config.gru_model_path =
      gruModelPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.gru_chardata_path =
      gruChardataPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.gru_user_model_path =
      gruUserModelPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.zenzai_model_path =
      zenzaiModelPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.zenzai_user_ngram_path =
      zenzaiUserNgramPathLineEdit->text().trimmed().toStdString();

  local_state_.root_gru_config.enable_live_conversion_english_fallback =
      enableLiveConversionEnglishFallbackCheckBox->isChecked();
  local_state_.root_gru_config.english_fallback_min_word_length =
      englishFallbackMinWordLengthSpinBox->value();
  local_state_.root_gru_config.online_learning_save_interval =
      gruOnlineLearningSaveIntervalSpinBox->value();
  local_state_.root_gru_config.enable_conversion_history_log =
      enableConversionHistoryLogCheckBox->isChecked();

  const int prof_idx = gruProfileComboBox->currentIndex();
  local_state_.current_profile =
      (prof_idx >= 0)
          ? gruProfileComboBox->itemData(prof_idx).toString().toStdString()
          : "default";
  local_state_.root_gru_config.enable_app_profile_switching =
      enableAppProfileSwitchingCheckBox->isChecked();
  local_state_.root_gru_config.app_profile_map =
      appProfileMapLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.show_profile_in_mode_indicator =
      showProfileInModeIndicatorCheckBox->isChecked();
  local_state_.root_gru_config.enable_window_profile_memory =
      enableWindowProfileMemoryCheckBox->isChecked();

  SaveWidgetsToProfile(MutableActiveProfile(&local_state_));

#ifndef _WIN32
  local_state_.usage_stats_enabled = usageStatsCheckBox->isChecked();
#else
  local_state_.ime_hotkey_disabled = IMEHotKeyDisabledCheckBox->isChecked();
#endif  // !_WIN32

#ifdef __APPLE__
  local_state_.startup_enabled = startupCheckBox->isChecked();
#endif  // __APPLE__
}

void AdvancedConfigDialog::SaveToSharedState() {
  SaveUiToLocalState();
  if (shared_state_ != nullptr) {
    const bool disk_mod = shared_state_->disk_artifacts_modified ||
                          local_state_.disk_artifacts_modified;
    *shared_state_ = local_state_;
    shared_state_->disk_artifacts_modified = disk_mod;
  }
}

bool AdvancedConfigDialog::ValidateBeforeCommit() const {
  if (keymapSettingComboBox->currentIndex() ==
          static_cast<int>(config::Config::CUSTOM) &&
      custom_keymap_table_.empty()) {
    QMessageBox::warning(
        const_cast<AdvancedConfigDialog*>(this), windowTitle(),
        tr("The current custom keymap table is empty. "
           "When custom keymap is selected, you must customize it."));
    return false;
  }
  return true;
}

bool AdvancedConfigDialog::ApplyToDisk() {
  if (!ValidateBeforeCommit()) {
    return false;
  }
  SaveToSharedState();
  ConfigDialogState* target_state =
      (shared_state_ != nullptr) ? shared_state_ : &local_state_;
  if (!PersistConfigDialogState(this, client_, target_state)) {
    return false;
  }
  if (shared_state_ != nullptr) {
    local_state_ = *shared_state_;
  }
  if (!local_state_.gru_config_path.empty()) {
    gruConfigFilePathLabel->setText(
        QString::fromUtf8(local_state_.gru_config_path.c_str()));
  }
  RefreshAutoAlphaStatusUi();
  configDialogButtonBox->button(QDialogButtonBox::Apply)->setEnabled(false);
  has_unapplied_edits_ = false;
  applied_to_disk_ = true;
  return true;
}

void AdvancedConfigDialog::clicked(QAbstractButton* button) {
  switch (configDialogButtonBox->buttonRole(button)) {
    case QDialogButtonBox::AcceptRole:
      if (!ValidateBeforeCommit()) {
        return;
      }
      SaveToSharedState();
      accept();
      break;
    case QDialogButtonBox::ApplyRole:
      ApplyToDisk();
      break;
    case QDialogButtonBox::RejectRole:
      reject();
      break;
    default:
      break;
  }
}

#define SET_COMBOBOX(combobox, enumname, field)                    \
  do {                                                             \
    (combobox)->setCurrentIndex(static_cast<int>(config.field())); \
  } while (0)

#define SET_CHECKBOX(checkbox, field)       \
  do {                                      \
    (checkbox)->setChecked(config.field()); \
  } while (0)

#define GET_COMBOBOX(combobox, enumname, field)                              \
  do {                                                                       \
    config->set_##field(                                                     \
        static_cast<config::Config_##enumname>((combobox)->currentIndex())); \
  } while (0)

#define GET_CHECKBOX(checkbox, field)             \
  do {                                            \
    config->set_##field((checkbox)->isChecked()); \
  } while (0)

void AdvancedConfigDialog::LoadProtoToUi(const config::Config& config) {
  SetComboboxForPreeditMethod(config, inputModeComboBox);
  SET_COMBOBOX(punctuationsSettingComboBox, PunctuationMethod,
               punctuation_method);
  SET_COMBOBOX(symbolsSettingComboBox, SymbolMethod, symbol_method);
  SET_COMBOBOX(spaceCharacterFormComboBox, FundamentalCharacterForm,
               space_character_form);
  SET_COMBOBOX(selectionShortcutModeComboBox, SelectionShortcut,
               selection_shortcut);
  SET_COMBOBOX(numpadCharacterFormComboBox, NumpadCharacterForm,
               numpad_character_form);
  SET_COMBOBOX(keymapSettingComboBox, SessionKeymap, session_keymap);

  custom_keymap_table_ = config.custom_keymap_table();
  custom_roman_table_ = config.custom_roman_table();

  SET_COMBOBOX(historyLearningLevelComboBox, HistoryLearningLevel,
               history_learning_level);
  SET_CHECKBOX(singleKanjiConversionCheckBox, use_single_kanji_conversion);
  SET_CHECKBOX(symbolConversionCheckBox, use_symbol_conversion);
  SET_CHECKBOX(emoticonConversionCheckBox, use_emoticon_conversion);
  SET_CHECKBOX(dateConversionCheckBox, use_date_conversion);
  SET_CHECKBOX(emojiConversionCheckBox, use_emoji_conversion);
  SET_CHECKBOX(numberConversionCheckBox, use_number_conversion);
  SET_CHECKBOX(calculatorCheckBox, use_calculator);
  SET_CHECKBOX(t13nConversionCheckBox, use_t13n_conversion);
  SET_CHECKBOX(zipcodeConversionCheckBox, use_zip_code_conversion);
  SET_CHECKBOX(spellingCorrectionCheckBox, use_spelling_correction);

  localUsageDictionaryCheckBox->setChecked(
      config.information_list_config().use_local_usage_dictionary());

  SET_CHECKBOX(autoSwitchCompositionMode, auto_switch_composition_mode);
  SET_CHECKBOX(useAutoConversion, use_auto_conversion);
  kutenCheckBox->setChecked(config.auto_conversion_key() &
                            config::Config::AUTO_CONVERSION_KUTEN);
  toutenCheckBox->setChecked(config.auto_conversion_key() &
                             config::Config::AUTO_CONVERSION_TOUTEN);
  questionMarkCheckBox->setChecked(
      config.auto_conversion_key() &
      config::Config::AUTO_CONVERSION_QUESTION_MARK);
  exclamationMarkCheckBox->setChecked(
      config.auto_conversion_key() &
      config::Config::AUTO_CONVERSION_EXCLAMATION_MARK);

  SET_COMBOBOX(shiftKeyModeSwitchComboBox, ShiftKeyModeSwitch,
               shift_key_mode_switch);
  SET_CHECKBOX(useJapaneseLayout, use_japanese_layout);
  SET_CHECKBOX(useModeIndicator, use_mode_indicator);

  SET_CHECKBOX(historySuggestCheckBox, use_history_suggest);
  SET_CHECKBOX(dictionarySuggestCheckBox, use_dictionary_suggest);
  SET_CHECKBOX(realtimeConversionCheckBox, use_realtime_conversion);
  suggestionsSizeSpinBox->setValue(
      std::clamp<int>(config.suggestions_size(), 1, 9));

  SET_CHECKBOX(incognitoModeCheckBox, incognito_mode);
  SET_CHECKBOX(presentationModeCheckBox, presentation_mode);

  SET_COMBOBOX(verboseLevelComboBox, int, verbose_level);
  SET_CHECKBOX(checkDefaultCheckBox, check_default);
  SET_COMBOBOX(yenSignComboBox, YenSignCharacter, yen_sign_character);

  characterFormEditor->Load(config);
}

void AdvancedConfigDialog::SaveUiToProto(config::Config* config) const {
  *config = local_state_.proto_config;

  GetComboboxForPreeditMethod(inputModeComboBox, config);
  GET_COMBOBOX(punctuationsSettingComboBox, PunctuationMethod,
               punctuation_method);
  GET_COMBOBOX(symbolsSettingComboBox, SymbolMethod, symbol_method);
  GET_COMBOBOX(spaceCharacterFormComboBox, FundamentalCharacterForm,
               space_character_form);
  GET_COMBOBOX(selectionShortcutModeComboBox, SelectionShortcut,
               selection_shortcut);
  GET_COMBOBOX(numpadCharacterFormComboBox, NumpadCharacterForm,
               numpad_character_form);
  GET_COMBOBOX(keymapSettingComboBox, SessionKeymap, session_keymap);

  config->set_custom_keymap_table(custom_keymap_table_);
  config->clear_custom_roman_table();
  if (!custom_roman_table_.empty()) {
    config->set_custom_roman_table(custom_roman_table_);
  }

  GET_COMBOBOX(historyLearningLevelComboBox, HistoryLearningLevel,
               history_learning_level);
  GET_CHECKBOX(singleKanjiConversionCheckBox, use_single_kanji_conversion);
  GET_CHECKBOX(symbolConversionCheckBox, use_symbol_conversion);
  GET_CHECKBOX(emoticonConversionCheckBox, use_emoticon_conversion);
  GET_CHECKBOX(dateConversionCheckBox, use_date_conversion);
  GET_CHECKBOX(emojiConversionCheckBox, use_emoji_conversion);
  GET_CHECKBOX(numberConversionCheckBox, use_number_conversion);
  GET_CHECKBOX(calculatorCheckBox, use_calculator);
  GET_CHECKBOX(t13nConversionCheckBox, use_t13n_conversion);
  GET_CHECKBOX(zipcodeConversionCheckBox, use_zip_code_conversion);
  GET_CHECKBOX(spellingCorrectionCheckBox, use_spelling_correction);

  config->mutable_information_list_config()->set_use_local_usage_dictionary(
      localUsageDictionaryCheckBox->isChecked());

  GET_CHECKBOX(autoSwitchCompositionMode, auto_switch_composition_mode);
  GET_CHECKBOX(useAutoConversion, use_auto_conversion);
  GET_CHECKBOX(useJapaneseLayout, use_japanese_layout);
  GET_CHECKBOX(useModeIndicator, use_mode_indicator);

  uint32_t auto_conversion_key = 0;
  if (kutenCheckBox->isChecked()) {
    auto_conversion_key |= config::Config::AUTO_CONVERSION_KUTEN;
  }
  if (toutenCheckBox->isChecked()) {
    auto_conversion_key |= config::Config::AUTO_CONVERSION_TOUTEN;
  }
  if (questionMarkCheckBox->isChecked()) {
    auto_conversion_key |= config::Config::AUTO_CONVERSION_QUESTION_MARK;
  }
  if (exclamationMarkCheckBox->isChecked()) {
    auto_conversion_key |= config::Config::AUTO_CONVERSION_EXCLAMATION_MARK;
  }
  config->set_auto_conversion_key(auto_conversion_key);

  GET_COMBOBOX(shiftKeyModeSwitchComboBox, ShiftKeyModeSwitch,
               shift_key_mode_switch);

  GET_CHECKBOX(historySuggestCheckBox, use_history_suggest);
  GET_CHECKBOX(dictionarySuggestCheckBox, use_dictionary_suggest);
  GET_CHECKBOX(realtimeConversionCheckBox, use_realtime_conversion);
  config->set_suggestions_size(
      static_cast<uint32_t>(suggestionsSizeSpinBox->value()));

  GET_CHECKBOX(incognitoModeCheckBox, incognito_mode);
  GET_CHECKBOX(presentationModeCheckBox, presentation_mode);

  config->set_verbose_level(verboseLevelComboBox->currentIndex());
  GET_CHECKBOX(checkDefaultCheckBox, check_default);
  GET_COMBOBOX(yenSignComboBox, YenSignCharacter, yen_sign_character);

  characterFormEditor->Save(config);
}

#undef SET_COMBOBOX
#undef SET_CHECKBOX
#undef GET_COMBOBOX
#undef GET_CHECKBOX

void AdvancedConfigDialog::ClearUserHistory() {
  SaveUiToLocalState();
  if (ClearPersonalizationDataInteractive(this, client_, local_state_)) {
    if (shared_state_ != nullptr) {
      shared_state_->disk_artifacts_modified = true;
    }
    local_state_.disk_artifacts_modified = true;
  }
}

void AdvancedConfigDialog::EditUserDictionary() {
  if (client_ != nullptr) {
    client_->LaunchTool("dictionary_tool", "");
  }
}

void AdvancedConfigDialog::EditKeymap() {
  config::Config temp = local_state_.proto_config;
  temp.set_session_keymap(
      static_cast<config::Config::SessionKeymap>(keymapSettingComboBox->currentIndex()));
  temp.set_custom_keymap_table(custom_keymap_table_);
  if (EditKeymapInteractive(this, &temp)) {
    custom_keymap_table_ = temp.custom_keymap_table();
    keymapSettingComboBox->setCurrentIndex(0);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::EditRomanTable() {
  config::Config temp = local_state_.proto_config;
  temp.set_custom_roman_table(custom_roman_table_);
  if (EditRomanTableInteractive(this, &temp)) {
    custom_roman_table_ = temp.custom_roman_table();
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::SelectInputModeSetting(int index) {
  editRomanTableButton->setEnabled((index == 0) || (index == 2));
}

void AdvancedConfigDialog::SelectAutoConversionSetting(int state) {
  kutenCheckBox->setEnabled(static_cast<bool>(state));
  toutenCheckBox->setEnabled(static_cast<bool>(state));
  questionMarkCheckBox->setEnabled(static_cast<bool>(state));
  exclamationMarkCheckBox->setEnabled(static_cast<bool>(state));
}

void AdvancedConfigDialog::SelectSuggestionSetting(int state) {
  const bool any_suggest = historySuggestCheckBox->isChecked() ||
                           dictionarySuggestCheckBox->isChecked() ||
                           realtimeConversionCheckBox->isChecked();
  presentationModeCheckBox->setEnabled(any_suggest);
}

void AdvancedConfigDialog::ResetToDefaults() {
  const QString message =
      tr("When you reset %1 settings, any changes "
         "you've made will be reverted to the default settings. "
         "Do you want to reset settings? "
         "The following items are not reset with this operation.\n"
         " - Personalization data\n"
         " - Input history\n"
         " - Usage statistics and crash reports\n"
         " - Administrator settings")
          .arg(GuiUtil::ProductName());
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), message,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }

  const bool was_loading = is_loading_ui_;
  is_loading_ui_ = true;
  ResetStateToDefaults(&local_state_, DetectLocalComputeTierModelAvailability());
  LoadProtoToUi(local_state_.proto_config);
  LoadGruConfigToUi(local_state_.root_gru_config);
  SelectAutoConversionSetting(
      static_cast<int>(local_state_.proto_config.use_auto_conversion()));
  SelectInputModeSetting(inputModeComboBox->currentIndex());
  SelectSuggestionSetting(0);
  is_loading_ui_ = was_loading;
  EnableApplyButton();
}

void AdvancedConfigDialog::SetupMogruUi() {
  gruOnlineLearningModeComboBox->clear();
  neuralEngineModeComboBox->clear();
  zenzaiPromptVersionComboBox->clear();
  liveConversionAutoCommitPriorityComboBox->clear();
  typoKeyboardLayoutComboBox->clear();
  const bool is_ja = IsJaUi();
  if (is_ja) {
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("QWERTY (標準)"), QString::fromUtf8("qwerty"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Dvorak"), QString::fromUtf8("dvorak"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Colemak"), QString::fromUtf8("colemak"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("大西配列 (OS・ハード側を大西配列にしている場合)"),
        QString::fromUtf8("onishi"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("カスタム (下の3段配列を手動指定)"),
        QString::fromUtf8("custom"));
    neuralEngineModeComboBox->addItem(
        QString::fromUtf8("自動適応 (auto : LiveはGRU＋文節固定時Zenzai検証 / 通常変換はZenzai)"),
        QString::fromUtf8("auto"));
    neuralEngineModeComboBox->addItem(
        QString::fromUtf8("常に Zenzai (zenzai : Live・通常変換ともZenzai＋文節固定時検証)"),
        QString::fromUtf8("zenzai"));
    neuralEngineModeComboBox->addItem(
        QString::fromUtf8("GRU のみ (gru : 軽量・超低遅延)"),
        QString::fromUtf8("gru"));
    liveConversionAutoCommitPriorityComboBox->addItem(
        QString::fromUtf8("GRU 優先 (gru : 原文を保持し不一致文節をハイライト)"),
        QString::fromUtf8("gru"));
    liveConversionAutoCommitPriorityComboBox->addItem(
        QString::fromUtf8("Zenzai 優先 (zenzai : Zenzai案で置換し変更文節をハイライト)"),
        QString::fromUtf8("zenzai"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v3 (左右文脈・プロファイル対応 / zenz-v3.2推奨)"),
        QString::fromUtf8("v3"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v2.5 (左文脈対応 / zenz-v2.5)"),
        QString::fromUtf8("v2.5"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v2 (左文脈対応 / zenz-v2)"),
        QString::fromUtf8("v2"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v1 (読み仮名のみ / zenz-v1)"),
        QString::fromUtf8("v1"));
    gruOnlineLearningModeComboBox->addItem(
        QString::fromUtf8("出力層のみ更新 (output_only : 高速・推奨)"),
        QString::fromUtf8("output_only"));
    gruOnlineLearningModeComboBox->addItem(
        QString::fromUtf8("BPTT 全層更新 (full : 高表現力)"),
        QString::fromUtf8("full"));

    if (const int idx = configDialogTabWidget->indexOf(mogruTab); idx >= 0) {
      configDialogTabWidget->setTabText(idx, QString::fromUtf8("Mozenz設定"));
    }
    if (const int idx = configDialogTabWidget->indexOf(mogruTuningTab);
        idx >= 0) {
      configDialogTabWidget->setTabText(
          idx, QString::fromUtf8("ビームサーチ・ペナルティ"));
    }
    if (const int idx = configDialogTabWidget->indexOf(mogruModelTab);
        idx >= 0) {
      configDialogTabWidget->setTabText(idx, QString::fromUtf8("モデル・学習"));
    }

    zenzaiGeneralGroupBox->setTitle(
        QString::fromUtf8("Zenzai ニューラル変換・適応ルーター設定"));
    enableZenzaiRewriterCheckBox->setText(QString::fromUtf8(
        "Zenzai ニューラルかな漢字変換（zenz-v3.2 / llama.cpp）を有効にする"));
    neuralEngineModeLabel->setText(QString::fromUtf8(
        "推論エンジン切替 (プロファイル別 / neural_engine_mode):"));
    zenzaiPromptVersionLabel->setText(
        QString::fromUtf8("プロンプト形式 (zenzai_prompt_version):"));
    zenzaiLiveTimeoutLabel->setText(
        QString::fromUtf8("ライブ変換 タイムアウト (zenzaiモード時, ms):"));
    zenzaiConversionTimeoutLabel->setText(QString::fromUtf8(
        "通常変換・固定時Zenzai検証 タイムアウト (ms):"));
    zenzaiMaxLeftContextCharsLabel->setText(
        QString::fromUtf8("左文脈 最大文字数 (chars):"));
    zenzaiMaxRightContextCharsLabel->setText(
        QString::fromUtf8("右文脈 最大文字数 (chars):"));
    zenzaiThreadsLabel->setText(
        QString::fromUtf8("CPU スレッド数 (0 = 自動):"));
    zenzaiGpuLayersLabel->setText(
        QString::fromUtf8("GPU オフロード層数 (-1 = 自動, 0 = CPU):"));
    zenzaiProfileLabel->setText(
        QString::fromUtf8("v3 文脈プロファイル (\\uEE03):"));
    zenzaiTopicLabel->setText(
        QString::fromUtf8("v3 文脈トピック (\\uEE04):"));
    zenzaiStyleLabel->setText(
        QString::fromUtf8("v3 文脈スタイル (\\uEE05):"));
    zenzaiPreferenceLabel->setText(
        QString::fromUtf8("v3 文脈設定・嗜好 (\\uEE06):"));

    gruGeneralGroupBox->setTitle(
        QString::fromUtf8("Mozenz ハイブリッド変換・ライブ変換設定"));
    enableGruRewriterCheckBox->setText(QString::fromUtf8(
        "GRU ニューラルスコアラーを有効にする（前段リランク・Live再分割・個人学習差分 Δ_GRU）"));
    enableLiveConversionCheckBox->setText(QString::fromUtf8(
        "ライブ変換（入力中の自動かな漢字変換）を有効にする"));
    showGruScoreCheckBox->setText(QString::fromUtf8(
        "候補ウィンドウにニューラルスコアとコスト内訳を表示する (GRU / ZENZ)"));
    showSegmentSeparatorInConversionCheckBox->setText(QString::fromUtf8(
        "通常変換時（スペースキー等）に文節区切り「/」を表示する"));
    showSegmentSeparatorInLiveConversionCheckBox->setText(QString::fromUtf8(
        "ライブ変換時にも文節区切り「/」を表示する"));
    enableLiveConversionPrefixFreezingCheckBox->setText(QString::fromUtf8(
        "指定文字数以上で前文節を固定（Zenzai有効時は固定時に検証・ハイライト／自動確定ON時は自動有効）"));
    enableLiveConversionAutoCommitCheckBox->setText(QString::fromUtf8(
        "前文節固定の次の更新タイミングで自動確定する（直前の固定時検証で問題があれば一時停止）"));
    liveConversionAutoCommitPriorityLabel->setText(QString::fromUtf8(
        "前文節固定・自動確定前 Zenzai 検証時の優先方針:"));
    enableShiftImmediateJapaneseReturnCheckBox->setText(QString::fromUtf8(
        "Shift大文字入力後の記号・スペースで即座に日本語入力へ戻す"));
    liveConversionLengthThresholdLabel->setText(
        QString::fromUtf8("固定・自動確定トリガー文字数:"));
    liveConversionExcludedHiraganaCharactersLabel->setText(
        QString::fromUtf8("除外する直近の平仮名文字数:"));
    gruScoreWeightLabel->setText(
        QString::fromUtf8("GRUスコア重み (α / gru_score_weight):"));
    enableAutoAlphaCheckBox->setText(
        QString::fromUtf8("α (gru_score_weight) を自動で調整・学習する"));
    autoAlphaStatusTitleLabel->setText(
        QString::fromUtf8("学習済み基準 α (α_base):"));
    resetAutoAlphaButton->setText(QString::fromUtf8("α 学習値をリセット"));

    gruModelPathsGroupBox->setTitle(QString::fromUtf8(
        "モデルファイル設定（空欄で規定のインストール先を使用）"));
    gruModelPathLabel->setText(
        QString::fromUtf8("GRU ベースモデル (grumodel.bin):"));
    gruChardataPathLabel->setText(
        QString::fromUtf8("GRU 文字辞書データ (chardata.bin):"));
    gruUserModelPathLabel->setText(
        QString::fromUtf8("GRU 個人学習モデル (grumodel_user.bin):"));
    zenzaiModelPathLabel->setText(QString::fromUtf8("Zenzai モデル (*.gguf):"));
    zenzaiUserNgramPathLabel->setText(QString::fromUtf8(
        "Zenzai Personal N-gram (zenzai_user_ngram.bin):"));
    browseGruModelPathButton->setText(QString::fromUtf8("参照..."));
    browseGruChardataPathButton->setText(QString::fromUtf8("参照..."));
    browseGruUserModelPathButton->setText(QString::fromUtf8("参照..."));
    browseZenzaiModelPathButton->setText(QString::fromUtf8("参照..."));
    browseZenzaiUserNgramPathButton->setText(QString::fromUtf8("参照..."));

    zenzaiRerankGroupBox->setTitle(QString::fromUtf8(
        "Zenzai バッチ再ランキング・GRU 個人学習差分 (Δ_GRU)"));
    zenzaiScoreWeightLabel->setText(QString::fromUtf8(
        "Zenzai スコア重み (γ / zenzai_score_weight):"));
    enableZenzaiGruDeltaCheckBox->setText(QString::fromUtf8(
        "Zenzai 再ランキング時に GRU 個人学習差分 (Δ_GRU) を適用する"));
    zenzaiGruDeltaWeightLabel->setText(QString::fromUtf8(
        "GRU 学習差分重み (α_delta / zenzai_gru_delta_weight):"));
    zenzaiMaxRerankCandidatesLabel->setText(QString::fromUtf8(
        "単文節の採点上限候補数 (zenzai_max_rerank_candidates):"));
    zenzaiMaxBeamCandidatesLabel->setText(QString::fromUtf8(
        "複数文節のビームパス上限数 (zenzai_max_beam_candidates):"));

    zenzaiGenFallbackGroupBox->setTitle(
        QString::fromUtf8("Zenzai 未知語・条件付き生成フォールバック"));
    enableZenzaiGenFallbackCheckBox->setText(QString::fromUtf8(
        "辞書候補が不十分な場合に Zenzai 条件付き生成フォールバックを有効にする"));
    enableZenzaiLiveGenFallbackCheckBox->setText(QString::fromUtf8(
        "ライブ変換中にも未知語生成フォールバックを許可する (zenzaiモード時)"));
    zenzaiGenTriggerLogProbLabel->setText(QString::fromUtf8(
        "発動トリガー 平均対数尤度/文字 (zenzai_gen_trigger_log_prob_per_char):"));
    zenzaiGenTriggerViterbiCostLabel->setText(QString::fromUtf8(
        "発動トリガー Mozenz Viterbiコスト閾値 (zenzai_gen_trigger_viterbi_cost):"));
    zenzaiGenPromotionCostPenaltyLabel->setText(QString::fromUtf8(
        "未知語昇格コストオフセット (zenzai_gen_promotion_cost_penalty):"));

    gruResegmentationGroupBox->setTitle(
        QString::fromUtf8("ビームサーチ・文節再分割 (Resegmentation)"));
    enableGruResegmentationCheckBox->setText(QString::fromUtf8(
        "自動文節再分割を有効にする（Live: GRU / 通常変換: Zenzai または GRU）"));
    gruResegmentThresholdLabel->setText(
        QString::fromUtf8("再分割トリガー閾値（コスト改善量）:"));

    gruEnglishFallbackGroupBox->setTitle(QString::fromUtf8(
        "英語自動フォールバック (高コスト未知語の英単語置換)"));
    enableEnglishFallbackCheckBox->setText(QString::fromUtf8(
        "高コストセグメントの英語自動フォールバックを有効にする"));
    enableLiveConversionEnglishFallbackCheckBox->setText(QString::fromUtf8(
        "ライブ変換中にも英語自動フォールバックを有効にする"));
    englishFallbackCostThresholdLabel->setText(QString::fromUtf8(
        "フォールバック発動コスト閾値 (english_fallback_cost_threshold):"));
    englishFallbackMinWordLengthLabel->setText(QString::fromUtf8(
        "対象最小英単語長 (english_fallback_min_word_length):"));
    enableEnglishFallbackScoringCheckBox->setText(QString::fromUtf8(
        "Zenzai / GRU スコアによる誤爆抑制・低コストかな英単語救済を有効にする"));
    englishFallbackContextTriggerZenzaiLpLabel->setText(QString::fromUtf8(
        "低コスト救済 Zenzai文脈トリガー lp/文字 (english_fallback_context_trigger_zenzai_lp):"));
    englishFallbackContextTriggerGruLpLabel->setText(QString::fromUtf8(
        "低コスト救済 GRU文脈トリガー lp/文字 (english_fallback_context_trigger_gru_lp):"));
    englishFallbackPromoteMarginLabel->setText(QString::fromUtf8(
        "通常変換・Zenzai検証 Top-1昇格スコア余裕 (english_fallback_promote_margin):"));
    englishFallbackSuggestMarginLabel->setText(QString::fromUtf8(
        "通常変換 Top-2候補提示スコア余裕 (english_fallback_suggest_margin):"));
    englishFallbackLivePromoteMarginLabel->setText(QString::fromUtf8(
        "ライブ変換毎打鍵(GRU) Top-1昇格スコア余裕 (english_fallback_live_promote_margin):"));
    englishFallbackLowCostMinWordLengthLabel->setText(QString::fromUtf8(
        "低コストかな救済 最小単語長 (english_fallback_low_cost_min_word_length):"));
    englishFallbackUserWordBonusLabel->setText(QString::fromUtf8(
        "ユーザー追加英単語スコアボーナス (english_fallback_user_word_bonus):"));
    userEnglishWordsLabel->setText(QString::fromUtf8(
        "ユーザー追加英単語リスト (1行に1単語、またはカンマ区切り):"));

    gruTypoCorrectionGroupBox->setTitle(QString::fromUtf8(
        "ローマ字タイプミス自動検知・修正 (mozenz_config.ini)"));
    enableTypoCorrectionCheckBox->setText(QString::fromUtf8(
        "打鍵ミス（未変換文字残り・隣接キー誤打鍵等）の自動検知・修正を有効にする"));
    enableLiveTypoCorrectionCheckBox->setText(QString::fromUtf8(
        "ライブ変換中も明確な打鍵ミス（tん・っっ等）を入力中に自動修正する"));
    enableTypoContextDetectionCheckBox->setText(QString::fromUtf8(
        "文脈からひらがな誤打鍵（例: へんきん→変換）も Space 変換時に提案する"));
    typoEnableZenzaiRefinementCheckBox->setText(QString::fromUtf8(
        "修正候補の表記選択に Zenzai 再ランキングを使用する"));
    typoMaxEditDistanceLabel->setText(QString::fromUtf8(
        "許容編集距離上限 (typo_max_edit_distance : Space変換時):"));
    typoEditCostWeightLabel->setText(QString::fromUtf8(
        "打鍵編集ペナルティ重み (typo_edit_cost_weight):"));
    typoTriggerViterbiCostLabel->setText(QString::fromUtf8(
        "発動単語コスト閾値 (typo_trigger_viterbi_cost):"));
    typoContextTriggerLogProbLabel->setText(QString::fromUtf8(
        "文脈異常トリガー 対数尤度/文字 (typo_context_trigger_log_prob_per_char):"));
    typoSuggestMarginLabel->setText(QString::fromUtf8(
        "Space変換 採用必要スコア改善量 (typo_suggest_margin):"));
    typoAutoFixMarginLabel->setText(QString::fromUtf8(
        "ライブ自動修正 必要スコア改善量 (typo_auto_fix_margin):"));
    typoLiveBudgetMsLabel->setText(QString::fromUtf8(
        "ライブ変換時の探索時間上限 ms (typo_live_budget_ms):"));
    typoKeyboardLayoutLabel->setText(QString::fromUtf8(
        "物理キーボード配列 (typo_keyboard_layout):"));
    typoCustomKeyboardRowsLabel->setText(QString::fromUtf8(
        "カスタム物理キー配列 (3段を「|」区切り / typo_custom_keyboard_rows):"));
    typoCustomVowelKeysLabel->setText(QString::fromUtf8(
        "母音キー手動指定 (空欄=ローマ字テーブルから自動検出 / typo_custom_vowel_keys):"));
    typoCustomYoonKeysLabel->setText(QString::fromUtf8(
        "拗音・修飾キー手動指定 (空欄=ローマ字テーブルから自動検出 / typo_custom_yoon_keys):"));
    typoCustomKeyboardRowsLineEdit->setPlaceholderText(
        QString::fromUtf8("qwertyuiop[]|asdfghjkl;'|zxcvbnm,./"));
    typoCustomVowelKeysLineEdit->setPlaceholderText(
        QString::fromUtf8("空欄=自動検出 (例: aiueo / eiaou)"));
    typoCustomYoonKeysLineEdit->setPlaceholderText(
        QString::fromUtf8("空欄=自動検出 (例: y / yh)"));

    gruPenaltyGroupBox->setTitle(
        QString::fromUtf8("文字種ペナルティ設定 (mozenz_config.ini)"));
    gruKatakanaMultiplierLabel->setText(QString::fromUtf8(
        "カタカナ ペナルティ倍率 (katakana_multiplier):"));
    gruHiraganaMultiplierLabel->setText(QString::fromUtf8(
        "ひらがな ペナルティ倍率 (hiragana_multiplier):"));
    gruHiraganaLengthPowerLabel->setText(QString::fromUtf8(
        "ひらがな 連続長指数 (hiragana_length_power):"));
    gruAlphabetMultiplierLabel->setText(QString::fromUtf8(
        "半角英数字 ペナルティ倍率 (alphabet_multiplier):"));
    gruEmojiPenaltyLabel->setText(
        QString::fromUtf8("絵文字・記号 固定ペナルティ (emoji_penalty):"));
    gruUserHistoryBonusLabel->setText(QString::fromUtf8(
        "ユーザー文節履歴ボーナス (user_history_bonus):"));

    gruProfileGroupBox->setTitle(
        QString::fromUtf8("コンテキストプロファイル (文脈切り替え)"));
    gruProfileLabel->setText(
        QString::fromUtf8("アクティブプロファイル (current_profile):"));
    addGruProfileButton->setText(QString::fromUtf8("追加..."));
    deleteGruProfileButton->setText(QString::fromUtf8("削除"));
    enableAppProfileSwitchingCheckBox->setText(QString::fromUtf8(
        "アクティブなアプリケーションに応じたプロファイル自動切り替え"));
    appProfileMapLabel->setText(
        QString::fromUtf8("連動ルール (app:profile,...):"));
    showProfileInModeIndicatorCheckBox->setText(QString::fromUtf8(
        "モード表示に有効なプロファイル名を表示する (show_profile_in_mode_indicator)"));
    enableWindowProfileMemoryCheckBox->setText(QString::fromUtf8(
        "ウィンドウごとに選択したプロファイルを記憶してフォーカス時に自動切り替え (enable_window_profile_memory)"));

    enableInstantModeCheckBox->setText(QString::fromUtf8(
        "インスタント速習モードを有効にする (極小ステップ即時適応)"));
    instantLearningRateLabel->setText(
        QString::fromUtf8("インスタント学習率 (instant_learning_rate):"));
    instantMaxWeightDeltaLabel->setText(
        QString::fromUtf8("最大重み変化量制限 (instant_max_weight_delta):"));

    gruOnlineLearningGroupBox->setTitle(
        QString::fromUtf8("オンライン個人学習 (Online Learning)"));
    enableGruOnlineLearningCheckBox->setText(
        QString::fromUtf8("変換確定時にオンライン個人学習を行う"));
    gruOnlineLearningModeLabel->setText(QString::fromUtf8(
        "オンライン学習モード (online_learning_mode):"));
    gruOnlineLearningRateLabel->setText(
        QString::fromUtf8("学習率 (online_learning_rate):"));
    gruOnlineLearningWeightDecayLabel->setText(QString::fromUtf8(
        "重み減衰・忘却率 (online_learning_weight_decay):"));
    gruOnlineLearningSaveIntervalLabel->setText(
        QString::fromUtf8("学習モデル保存間隔（確定回数）:"));
    resetGruUserModelButton->setText(QString::fromUtf8(
        "個人学習したGRUモデルをリセット (grumodel_user.bin を削除)"));
    enableZenzaiPersonalizationCheckBox->setText(QString::fromUtf8(
        "Zenzai Personal N-gram ロジットバイアス個人学習を有効にする"));
    zenzaiPersonalizationScaleLabel->setText(QString::fromUtf8(
        "Zenzai 個人学習バイアス強度 (zenzai_personalization_scale):"));
    zenzaiPersonalizationLearningRateLabel->setText(QString::fromUtf8(
        "Zenzai 個人学習の学習率 (zenzai_personalization_learning_rate):"));
    zenzaiInstantBoostLabel->setText(QString::fromUtf8(
        "Zenzai インスタント速習ブースト (zenzai_instant_boost):"));
    resetZenzaiNgramButton->setText(QString::fromUtf8(
        "Zenzai Personal N-gram をリセット (zenzai_user_ngram.bin を削除)"));

    gruConfigFileGroupBox->setTitle(
        QString::fromUtf8("設定ファイル同期 (mozenz_config.ini)"));
    reloadGruConfigButton->setText(
        QString::fromUtf8("mozenz_config.ini から再読み込み"));

    gruStatsGroupBox->setTitle(QString::fromUtf8("変換正確率の統計"));
    liveConversionAccuracyTitleLabel->setText(
        QString::fromUtf8("ライブ変換 正確率:"));
    spaceConversionAccuracyTitleLabel->setText(
        QString::fromUtf8("スペースキー変換 正確率 (Top-1):"));
    overallStatsTitleLabel->setText(
        QString::fromUtf8("総確定数 / 総文字数:"));
    neuralRoutingStatsTitleLabel->setText(
        QString::fromUtf8("推論エンジン稼働実績 (Zenzai / GRU):"));
    enableConversionHistoryLogCheckBox->setText(
        QString::fromUtf8("確定ごとの詳細履歴ログ (TSV) を保存する"));
    refreshConversionStatsButton->setText(QString::fromUtf8("最新に更新"));
    resetConversionStatsButton->setText(QString::fromUtf8("統計をリセット"));
  } else {
    neuralEngineModeComboBox->addItem(
        QString::fromUtf8("Adaptive Auto (auto: GRU Live + Freeze-Time Zenzai Review / Zenzai Space)"),
        QString::fromUtf8("auto"));
    neuralEngineModeComboBox->addItem(
        QString::fromUtf8("Always Zenzai (zenzai: Zenzai Live & Space + Freeze-Time Review)"),
        QString::fromUtf8("zenzai"));
    neuralEngineModeComboBox->addItem(QString::fromUtf8("GRU Only (gru)"),
                                      QString::fromUtf8("gru"));
    liveConversionAutoCommitPriorityComboBox->addItem(
        QString::fromUtf8("GRU Priority (gru: keep GRU text & highlight)"),
        QString::fromUtf8("gru"));
    liveConversionAutoCommitPriorityComboBox->addItem(
        QString::fromUtf8("Zenzai Priority (zenzai: replace with Zenzai & highlight)"),
        QString::fromUtf8("zenzai"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v3 (Left/Right Context + Profile, zenz-v3.2)"),
        QString::fromUtf8("v3"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v2.5 (Left Context, zenz-v2.5)"),
        QString::fromUtf8("v2.5"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v2 (Left Context, zenz-v2)"), QString::fromUtf8("v2"));
    zenzaiPromptVersionComboBox->addItem(
        QString::fromUtf8("v1 (Reading Only, zenz-v1)"),
        QString::fromUtf8("v1"));
    gruOnlineLearningModeComboBox->addItem(
        QString::fromUtf8("Output layer only (output_only - fast, recommended)"),
        QString::fromUtf8("output_only"));
    gruOnlineLearningModeComboBox->addItem(
        QString::fromUtf8("Full BPTT (full - higher expressiveness)"),
        QString::fromUtf8("full"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("QWERTY (Standard)"), QString::fromUtf8("qwerty"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Dvorak"), QString::fromUtf8("dvorak"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Colemak"), QString::fromUtf8("colemak"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Onishi (OS/Hardware Layout)"),
        QString::fromUtf8("onishi"));
    typoKeyboardLayoutComboBox->addItem(
        QString::fromUtf8("Custom (3-row manual layout below)"),
        QString::fromUtf8("custom"));
    typoCustomKeyboardRowsLineEdit->setPlaceholderText(
        QString::fromUtf8("qwertyuiop[]|asdfghjkl;'|zxcvbnm,./"));
    typoCustomVowelKeysLineEdit->setPlaceholderText(
        QString::fromUtf8("Empty = auto-detect (e.g. aiueo / eiaou)"));
    typoCustomYoonKeysLineEdit->setPlaceholderText(
        QString::fromUtf8("Empty = auto-detect (e.g. y / yh)"));
  }

  gruModelPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::GetDefaultDataFilePath("grumodel.bin").c_str()));
  gruChardataPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::GetDefaultDataFilePath("chardata.bin").c_str()));
  gruUserModelPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::ResolveUserModelFilePath("").c_str()));
  const std::string default_zenzai =
      config::GruConfigManager::ResolveZenzaiModelFilePath("");
  zenzaiModelPathLineEdit->setPlaceholderText(QString::fromUtf8(
      (!default_zenzai.empty()
           ? default_zenzai
           : config::GruConfigManager::GetDefaultDataFilePath(
                 "zenz-v3.2-small-Q5_K_M.gguf"))
          .c_str()));
  zenzaiUserNgramPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath("default", "")
          .c_str()));

  QObject::connect(enableZenzaiRewriterCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(
      neuralEngineModeComboBox,
      QOverload<int>::of(&QComboBox::currentIndexChanged), this,
      [this](int) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableLiveConversionCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableLiveConversionPrefixFreezingCheckBox,
                   &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableLiveConversionAutoCommitCheckBox, &QCheckBox::toggled,
                   this, [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableZenzaiGruDeltaCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableZenzaiGenFallbackCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableZenzaiPersonalizationCheckBox, &QCheckBox::toggled,
                   [this](bool checked) {
                     zenzaiPersonalizationScaleSpinBox->setEnabled(checked);
                     zenzaiPersonalizationLearningRateSpinBox->setEnabled(
                         checked);
                     zenzaiInstantBoostSpinBox->setEnabled(checked);
                   });
  QObject::connect(gruProfileComboBox,
                   QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                   &AdvancedConfigDialog::OnGruProfileChanged);
  QObject::connect(addGruProfileButton, &QPushButton::clicked, this,
                   &AdvancedConfigDialog::AddGruProfile);
  QObject::connect(deleteGruProfileButton, &QPushButton::clicked, this,
                   &AdvancedConfigDialog::DeleteGruProfile);
  QObject::connect(enableAppProfileSwitchingCheckBox, &QCheckBox::toggled,
                   [this](bool checked) {
                     appProfileMapLineEdit->setEnabled(checked);
                   });
  QObject::connect(enableInstantModeCheckBox, &QCheckBox::toggled,
                   [this](bool checked) {
                     instantLearningRateSpinBox->setEnabled(checked);
                     instantMaxWeightDeltaSpinBox->setEnabled(checked);
                   });
  QObject::connect(enableEnglishFallbackCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableEnglishFallbackScoringCheckBox, &QCheckBox::toggled,
                   this, [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableTypoCorrectionCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableLiveTypoCorrectionCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(enableTypoContextDetectionCheckBox, &QCheckBox::toggled,
                   this, [this](bool) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(
      typoKeyboardLayoutComboBox,
      QOverload<int>::of(&QComboBox::currentIndexChanged), this,
      [this](int) { UpdateZenzaiAndLiveUiStates(); });
  QObject::connect(refreshConversionStatsButton, &QPushButton::clicked, this,
                   &AdvancedConfigDialog::RefreshConversionStatsUi);
  QObject::connect(resetConversionStatsButton, &QPushButton::clicked, this,
                   &AdvancedConfigDialog::ResetConversionStats);
  QObject::connect(resetAutoAlphaButton, &QPushButton::clicked, this,
                   &AdvancedConfigDialog::ResetAutoAlpha);
  QObject::connect(enableAutoAlphaCheckBox, &QCheckBox::toggled, this,
                   [this](bool) { RefreshAutoAlphaStatusUi(); });
  QObject::connect(gruScoreWeightSpinBox,
                   QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                   [this](double) { RefreshAutoAlphaStatusUi(); });
}

void AdvancedConfigDialog::UpdateZenzaiAndLiveUiStates() {
  const bool zenz_enabled = enableZenzaiRewriterCheckBox->isChecked();
  const QString mode = neuralEngineModeComboBox->currentData().toString();
  const bool zenz_active = zenz_enabled && (mode != QLatin1String("gru"));
  const bool live_enabled = enableLiveConversionCheckBox->isChecked();
  const bool zenz_live_active =
      zenz_enabled && live_enabled && (mode == QLatin1String("zenzai"));
  const bool prefix_freezing_on =
      enableLiveConversionPrefixFreezingCheckBox->isChecked();
  const bool auto_commit_on =
      enableLiveConversionAutoCommitCheckBox->isChecked();

  neuralEngineModeComboBox->setEnabled(zenz_enabled);
  zenzaiPromptVersionComboBox->setEnabled(zenz_active);
  zenzaiLiveTimeoutSpinBox->setEnabled(zenz_live_active);
  zenzaiConversionTimeoutSpinBox->setEnabled(zenz_active);
  zenzaiMaxLeftContextCharsSpinBox->setEnabled(zenz_active);
  zenzaiMaxRightContextCharsSpinBox->setEnabled(zenz_active);
  zenzaiThreadsSpinBox->setEnabled(zenz_active);
  zenzaiGpuLayersSpinBox->setEnabled(zenz_active);
  zenzaiProfileLineEdit->setEnabled(zenz_active);
  zenzaiTopicLineEdit->setEnabled(zenz_active);
  zenzaiStyleLineEdit->setEnabled(zenz_active);
  zenzaiPreferenceLineEdit->setEnabled(zenz_active);
  zenzaiScoreWeightSpinBox->setEnabled(zenz_active);
  enableZenzaiGruDeltaCheckBox->setEnabled(zenz_active);
  zenzaiGruDeltaWeightSpinBox->setEnabled(
      zenz_active && enableZenzaiGruDeltaCheckBox->isChecked());
  zenzaiMaxRerankCandidatesSpinBox->setEnabled(zenz_active);
  zenzaiMaxBeamCandidatesSpinBox->setEnabled(zenz_active);

  const bool gen_active =
      zenz_active && enableZenzaiGenFallbackCheckBox->isChecked();
  enableZenzaiGenFallbackCheckBox->setEnabled(zenz_active);
  enableZenzaiLiveGenFallbackCheckBox->setEnabled(
      zenz_live_active && enableZenzaiGenFallbackCheckBox->isChecked());
  zenzaiGenTriggerLogProbSpinBox->setEnabled(gen_active);
  zenzaiGenTriggerViterbiCostSpinBox->setEnabled(gen_active);
  zenzaiGenPromotionCostPenaltySpinBox->setEnabled(gen_active);

  showSegmentSeparatorInLiveConversionCheckBox->setEnabled(live_enabled);
  enableLiveConversionPrefixFreezingCheckBox->setEnabled(live_enabled);
  enableLiveConversionAutoCommitCheckBox->setEnabled(live_enabled);
  liveConversionAutoCommitPriorityComboBox->setEnabled(
      live_enabled && (prefix_freezing_on || auto_commit_on) && zenz_active);
  liveConversionLengthThresholdSpinBox->setEnabled(
      live_enabled && (prefix_freezing_on || auto_commit_on));
  liveConversionExcludedHiraganaCharactersSpinBox->setEnabled(live_enabled);

  const bool en_fallback = enableEnglishFallbackCheckBox->isChecked();
  const bool en_scoring =
      en_fallback && enableEnglishFallbackScoringCheckBox->isChecked();
  enableLiveConversionEnglishFallbackCheckBox->setEnabled(live_enabled &&
                                                          en_fallback);
  englishFallbackCostThresholdSpinBox->setEnabled(en_fallback);
  englishFallbackMinWordLengthSpinBox->setEnabled(en_fallback);
  enableEnglishFallbackScoringCheckBox->setEnabled(en_fallback);
  englishFallbackContextTriggerZenzaiLpSpinBox->setEnabled(en_scoring);
  englishFallbackContextTriggerGruLpSpinBox->setEnabled(en_scoring);
  englishFallbackPromoteMarginSpinBox->setEnabled(en_scoring);
  englishFallbackSuggestMarginSpinBox->setEnabled(en_scoring);
  englishFallbackLivePromoteMarginSpinBox->setEnabled(en_scoring && live_enabled);
  englishFallbackLowCostMinWordLengthSpinBox->setEnabled(en_scoring);
  englishFallbackUserWordBonusSpinBox->setEnabled(en_scoring);
  userEnglishWordsPlainTextEdit->setEnabled(en_fallback);

  const bool typo_on = enableTypoCorrectionCheckBox->isChecked();
  const bool typo_live_on =
      typo_on && live_enabled && enableLiveTypoCorrectionCheckBox->isChecked();
  const bool typo_ctx_on =
      typo_on && enableTypoContextDetectionCheckBox->isChecked();
  enableLiveTypoCorrectionCheckBox->setEnabled(typo_on && live_enabled);
  enableTypoContextDetectionCheckBox->setEnabled(typo_on);
  typoEnableZenzaiRefinementCheckBox->setEnabled(typo_on && zenz_enabled);
  typoMaxEditDistanceSpinBox->setEnabled(typo_on);
  typoEditCostWeightSpinBox->setEnabled(typo_on);
  typoTriggerViterbiCostSpinBox->setEnabled(typo_on);
  typoSuggestMarginSpinBox->setEnabled(typo_on);
  typoContextTriggerLogProbSpinBox->setEnabled(typo_ctx_on);
  typoAutoFixMarginSpinBox->setEnabled(typo_live_on);
  typoLiveBudgetMsSpinBox->setEnabled(typo_live_on);
  const QString typo_layout =
      typoKeyboardLayoutComboBox->currentData().toString();
  typoKeyboardLayoutComboBox->setEnabled(typo_on);
  typoCustomKeyboardRowsLineEdit->setEnabled(
      typo_on && typo_layout == QLatin1String("custom"));
  typoCustomVowelKeysLineEdit->setEnabled(typo_on);
  typoCustomYoonKeysLineEdit->setEnabled(typo_on);
}

void AdvancedConfigDialog::PopulateProfileComboBox(
    const std::string& active_prof) {
  const bool is_ja = IsJaUi();
  gruProfileComboBox->blockSignals(true);
  gruProfileComboBox->clear();
  if (local_state_.working_profiles.find("default") !=
      local_state_.working_profiles.end()) {
    gruProfileComboBox->addItem(
        QString::fromUtf8(FormatProfileDisplayName("default", is_ja).c_str()),
        QStringLiteral("default"));
  }
  for (const auto& kv : local_state_.working_profiles) {
    if (kv.first == "default") continue;
    gruProfileComboBox->addItem(
        QString::fromUtf8(
            FormatProfileDisplayName(kv.first, is_ja).c_str()),
        QString::fromUtf8(kv.first.c_str()));
  }
  int selected_idx =
      gruProfileComboBox->findData(QString::fromUtf8(active_prof.c_str()));
  if (selected_idx < 0) {
    selected_idx = gruProfileComboBox->findData(QStringLiteral("default"));
  }
  gruProfileComboBox->setCurrentIndex(selected_idx >= 0 ? selected_idx : 0);
  gruProfileComboBox->blockSignals(false);
  deleteGruProfileButton->setEnabled(active_prof != "default");
}

void AdvancedConfigDialog::OnGruProfileChanged(int index) {
  if (index < 0) return;
  const std::string new_profile =
      gruProfileComboBox->itemData(index).toString().toStdString();
  deleteGruProfileButton->setEnabled(new_profile != "default");
  if (new_profile == local_state_.current_profile) {
    return;
  }

  SaveWidgetsToProfile(MutableActiveProfile(&local_state_));
  if (local_state_.working_profiles.find(new_profile) ==
      local_state_.working_profiles.end()) {
    local_state_.working_profiles[new_profile] =
        config::GruConfigManager::GetEffectiveProfileConfig(
            local_state_.root_gru_config, new_profile);
  }
  local_state_.current_profile = new_profile;
  PopulateWidgetsFromProfile(local_state_.working_profiles[new_profile]);
  EnableApplyButton();
}

void AdvancedConfigDialog::AddGruProfile() {
  SaveWidgetsToProfile(MutableActiveProfile(&local_state_));
  if (!AddProfileInteractive(this, &local_state_)) {
    return;
  }
  PopulateProfileComboBox(local_state_.current_profile);
  PopulateWidgetsFromProfile(ActiveProfile(local_state_));
  EnableApplyButton();
}

void AdvancedConfigDialog::DeleteGruProfile() {
  const int prof_idx = gruProfileComboBox->currentIndex();
  if (prof_idx < 0) return;
  const std::string target_prof =
      gruProfileComboBox->itemData(prof_idx).toString().toStdString();
  local_state_.root_gru_config.gru_user_model_path =
      gruUserModelPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.zenzai_user_ngram_path =
      zenzaiUserNgramPathLineEdit->text().trimmed().toStdString();
  local_state_.root_gru_config.app_profile_map =
      appProfileMapLineEdit->text().trimmed().toStdString();

  if (!DeleteProfileInteractive(this, target_prof, &local_state_)) {
    return;
  }
  appProfileMapLineEdit->setText(
      QString::fromUtf8(local_state_.root_gru_config.app_profile_map.c_str()));
  PopulateProfileComboBox(local_state_.current_profile);
  PopulateWidgetsFromProfile(ActiveProfile(local_state_));
  EnableApplyButton();
}

void AdvancedConfigDialog::SaveWidgetsToProfile(GruPenaltyConfig* p) const {
  if (p == nullptr) return;
  p->gru_score_weight = gruScoreWeightSpinBox->value();
  p->enable_auto_alpha = enableAutoAlphaCheckBox->isChecked();
  p->enable_resegmentation = enableGruResegmentationCheckBox->isChecked();
  p->resegment_threshold = gruResegmentThresholdSpinBox->value();
  p->katakana_multiplier = gruKatakanaMultiplierSpinBox->value();
  p->hiragana_multiplier = gruHiraganaMultiplierSpinBox->value();
  p->hiragana_length_power = gruHiraganaLengthPowerSpinBox->value();
  p->alphabet_multiplier = gruAlphabetMultiplierSpinBox->value();
  p->emoji_penalty = gruEmojiPenaltySpinBox->value();
  p->user_history_bonus = gruUserHistoryBonusSpinBox->value();
  p->enable_english_fallback = enableEnglishFallbackCheckBox->isChecked();
  p->english_fallback_cost_threshold =
      englishFallbackCostThresholdSpinBox->value();
  p->enable_english_fallback_scoring =
      enableEnglishFallbackScoringCheckBox->isChecked();
  p->english_fallback_context_trigger_zenzai_lp =
      englishFallbackContextTriggerZenzaiLpSpinBox->value();
  p->english_fallback_context_trigger_gru_lp =
      englishFallbackContextTriggerGruLpSpinBox->value();
  p->english_fallback_promote_margin =
      englishFallbackPromoteMarginSpinBox->value();
  p->english_fallback_suggest_margin =
      englishFallbackSuggestMarginSpinBox->value();
  p->english_fallback_live_promote_margin =
      englishFallbackLivePromoteMarginSpinBox->value();
  p->english_fallback_low_cost_min_word_length =
      englishFallbackLowCostMinWordLengthSpinBox->value();
  p->english_fallback_user_word_bonus =
      englishFallbackUserWordBonusSpinBox->value();
  p->enable_online_learning = enableGruOnlineLearningCheckBox->isChecked();
  p->online_learning_mode =
      (gruOnlineLearningModeComboBox->currentIndex() == 1) ? "full"
                                                           : "output_only";
  p->online_learning_rate = gruOnlineLearningRateSpinBox->value();
  p->online_learning_weight_decay = gruOnlineLearningWeightDecaySpinBox->value();
  p->enable_instant_mode = enableInstantModeCheckBox->isChecked();
  p->instant_learning_rate = instantLearningRateSpinBox->value();
  p->instant_max_weight_delta = instantMaxWeightDeltaSpinBox->value();

  p->neural_engine_mode =
      neuralEngineModeComboBox->currentData().toString().toStdString();
  if (p->neural_engine_mode.empty()) {
    p->neural_engine_mode = "auto";
  }
  p->zenzai_profile = zenzaiProfileLineEdit->text().trimmed().toStdString();
  p->zenzai_topic = zenzaiTopicLineEdit->text().trimmed().toStdString();
  p->zenzai_style = zenzaiStyleLineEdit->text().trimmed().toStdString();
  p->zenzai_preference =
      zenzaiPreferenceLineEdit->text().trimmed().toStdString();
  p->zenzai_score_weight = zenzaiScoreWeightSpinBox->value();
  p->enable_zenzai_gru_delta = enableZenzaiGruDeltaCheckBox->isChecked();
  p->zenzai_gru_delta_weight = zenzaiGruDeltaWeightSpinBox->value();
  p->zenzai_max_rerank_candidates = zenzaiMaxRerankCandidatesSpinBox->value();
  p->zenzai_max_beam_candidates = zenzaiMaxBeamCandidatesSpinBox->value();
  p->enable_zenzai_generation_fallback =
      enableZenzaiGenFallbackCheckBox->isChecked();
  p->enable_zenzai_live_generation_fallback =
      enableZenzaiLiveGenFallbackCheckBox->isChecked();
  p->zenzai_gen_trigger_log_prob_per_char =
      zenzaiGenTriggerLogProbSpinBox->value();
  p->zenzai_gen_trigger_viterbi_cost =
      zenzaiGenTriggerViterbiCostSpinBox->value();
  p->zenzai_gen_promotion_cost_penalty =
      zenzaiGenPromotionCostPenaltySpinBox->value();
  p->enable_zenzai_personalization =
      enableZenzaiPersonalizationCheckBox->isChecked();
  p->zenzai_personalization_scale = zenzaiPersonalizationScaleSpinBox->value();
  p->zenzai_personalization_learning_rate =
      zenzaiPersonalizationLearningRateSpinBox->value();
  p->zenzai_instant_boost = zenzaiInstantBoostSpinBox->value();

  p->user_english_words = ParseUserEnglishWords(
      userEnglishWordsPlainTextEdit->toPlainText().toStdString());

  p->enable_typo_correction = enableTypoCorrectionCheckBox->isChecked();
  p->enable_live_typo_correction =
      enableLiveTypoCorrectionCheckBox->isChecked();
  p->enable_typo_context_detection =
      enableTypoContextDetectionCheckBox->isChecked();
  p->typo_enable_zenzai_refinement =
      typoEnableZenzaiRefinementCheckBox->isChecked();
  p->typo_max_edit_distance = typoMaxEditDistanceSpinBox->value();
  p->typo_edit_cost_weight = typoEditCostWeightSpinBox->value();
  p->typo_trigger_viterbi_cost = typoTriggerViterbiCostSpinBox->value();
  p->typo_context_trigger_log_prob_per_char =
      typoContextTriggerLogProbSpinBox->value();
  p->typo_suggest_margin = typoSuggestMarginSpinBox->value();
  p->typo_auto_fix_margin = typoAutoFixMarginSpinBox->value();
  p->typo_live_budget_ms = typoLiveBudgetMsSpinBox->value();
  p->typo_keyboard_layout =
      typoKeyboardLayoutComboBox->currentData().toString().toStdString();
  if (p->typo_keyboard_layout.empty()) {
    p->typo_keyboard_layout = "qwerty";
  }
  p->typo_custom_keyboard_rows =
      typoCustomKeyboardRowsLineEdit->text().trimmed().toStdString();
  p->typo_custom_vowel_keys =
      typoCustomVowelKeysLineEdit->text().trimmed().toStdString();
  p->typo_custom_yoon_keys =
      typoCustomYoonKeysLineEdit->text().trimmed().toStdString();
}

void AdvancedConfigDialog::PopulateWidgetsFromProfile(
    const GruPenaltyConfig& p) {
  gruScoreWeightSpinBox->blockSignals(true);
  enableAutoAlphaCheckBox->blockSignals(true);
  enableGruResegmentationCheckBox->blockSignals(true);
  gruResegmentThresholdSpinBox->blockSignals(true);
  gruKatakanaMultiplierSpinBox->blockSignals(true);
  gruHiraganaMultiplierSpinBox->blockSignals(true);
  gruHiraganaLengthPowerSpinBox->blockSignals(true);
  gruAlphabetMultiplierSpinBox->blockSignals(true);
  gruEmojiPenaltySpinBox->blockSignals(true);
  gruUserHistoryBonusSpinBox->blockSignals(true);
  enableEnglishFallbackCheckBox->blockSignals(true);
  englishFallbackCostThresholdSpinBox->blockSignals(true);
  enableEnglishFallbackScoringCheckBox->blockSignals(true);
  englishFallbackContextTriggerZenzaiLpSpinBox->blockSignals(true);
  englishFallbackContextTriggerGruLpSpinBox->blockSignals(true);
  englishFallbackPromoteMarginSpinBox->blockSignals(true);
  englishFallbackSuggestMarginSpinBox->blockSignals(true);
  englishFallbackLivePromoteMarginSpinBox->blockSignals(true);
  englishFallbackLowCostMinWordLengthSpinBox->blockSignals(true);
  englishFallbackUserWordBonusSpinBox->blockSignals(true);
  userEnglishWordsPlainTextEdit->blockSignals(true);
  enableTypoCorrectionCheckBox->blockSignals(true);
  enableLiveTypoCorrectionCheckBox->blockSignals(true);
  enableTypoContextDetectionCheckBox->blockSignals(true);
  typoEnableZenzaiRefinementCheckBox->blockSignals(true);
  typoMaxEditDistanceSpinBox->blockSignals(true);
  typoEditCostWeightSpinBox->blockSignals(true);
  typoTriggerViterbiCostSpinBox->blockSignals(true);
  typoContextTriggerLogProbSpinBox->blockSignals(true);
  typoSuggestMarginSpinBox->blockSignals(true);
  typoAutoFixMarginSpinBox->blockSignals(true);
  typoLiveBudgetMsSpinBox->blockSignals(true);
  typoKeyboardLayoutComboBox->blockSignals(true);
  typoCustomKeyboardRowsLineEdit->blockSignals(true);
  typoCustomVowelKeysLineEdit->blockSignals(true);
  typoCustomYoonKeysLineEdit->blockSignals(true);
  enableGruOnlineLearningCheckBox->blockSignals(true);
  gruOnlineLearningModeComboBox->blockSignals(true);
  gruOnlineLearningRateSpinBox->blockSignals(true);
  gruOnlineLearningWeightDecaySpinBox->blockSignals(true);
  enableInstantModeCheckBox->blockSignals(true);
  instantLearningRateSpinBox->blockSignals(true);
  instantMaxWeightDeltaSpinBox->blockSignals(true);
  neuralEngineModeComboBox->blockSignals(true);
  zenzaiProfileLineEdit->blockSignals(true);
  zenzaiTopicLineEdit->blockSignals(true);
  zenzaiStyleLineEdit->blockSignals(true);
  zenzaiPreferenceLineEdit->blockSignals(true);
  zenzaiScoreWeightSpinBox->blockSignals(true);
  enableZenzaiGruDeltaCheckBox->blockSignals(true);
  zenzaiGruDeltaWeightSpinBox->blockSignals(true);
  zenzaiMaxRerankCandidatesSpinBox->blockSignals(true);
  zenzaiMaxBeamCandidatesSpinBox->blockSignals(true);
  enableZenzaiGenFallbackCheckBox->blockSignals(true);
  enableZenzaiLiveGenFallbackCheckBox->blockSignals(true);
  zenzaiGenTriggerLogProbSpinBox->blockSignals(true);
  zenzaiGenTriggerViterbiCostSpinBox->blockSignals(true);
  zenzaiGenPromotionCostPenaltySpinBox->blockSignals(true);
  enableZenzaiPersonalizationCheckBox->blockSignals(true);
  zenzaiPersonalizationScaleSpinBox->blockSignals(true);
  zenzaiPersonalizationLearningRateSpinBox->blockSignals(true);
  zenzaiInstantBoostSpinBox->blockSignals(true);

  gruScoreWeightSpinBox->setValue(p.gru_score_weight);
  enableAutoAlphaCheckBox->setChecked(p.enable_auto_alpha);
  enableGruResegmentationCheckBox->setChecked(p.enable_resegmentation);
  gruResegmentThresholdSpinBox->setValue(p.resegment_threshold);
  gruKatakanaMultiplierSpinBox->setValue(p.katakana_multiplier);
  gruHiraganaMultiplierSpinBox->setValue(p.hiragana_multiplier);
  gruHiraganaLengthPowerSpinBox->setValue(p.hiragana_length_power);
  gruAlphabetMultiplierSpinBox->setValue(p.alphabet_multiplier);
  gruEmojiPenaltySpinBox->setValue(p.emoji_penalty);
  gruUserHistoryBonusSpinBox->setValue(p.user_history_bonus);

  enableEnglishFallbackCheckBox->setChecked(p.enable_english_fallback);
  englishFallbackCostThresholdSpinBox->setValue(
      p.english_fallback_cost_threshold);
  enableEnglishFallbackScoringCheckBox->setChecked(
      p.enable_english_fallback_scoring);
  englishFallbackContextTriggerZenzaiLpSpinBox->setValue(
      p.english_fallback_context_trigger_zenzai_lp);
  englishFallbackContextTriggerGruLpSpinBox->setValue(
      p.english_fallback_context_trigger_gru_lp);
  englishFallbackPromoteMarginSpinBox->setValue(
      p.english_fallback_promote_margin);
  englishFallbackSuggestMarginSpinBox->setValue(
      p.english_fallback_suggest_margin);
  englishFallbackLivePromoteMarginSpinBox->setValue(
      p.english_fallback_live_promote_margin);
  englishFallbackLowCostMinWordLengthSpinBox->setValue(
      std::clamp<int>(p.english_fallback_low_cost_min_word_length, 1, 20));
  englishFallbackUserWordBonusSpinBox->setValue(
      p.english_fallback_user_word_bonus);
  userEnglishWordsPlainTextEdit->setPlainText(
      QString::fromUtf8(FormatUserEnglishWords(p.user_english_words).c_str()));

  enableTypoCorrectionCheckBox->setChecked(p.enable_typo_correction);
  enableLiveTypoCorrectionCheckBox->setChecked(p.enable_live_typo_correction);
  enableTypoContextDetectionCheckBox->setChecked(
      p.enable_typo_context_detection);
  typoEnableZenzaiRefinementCheckBox->setChecked(
      p.typo_enable_zenzai_refinement);
  typoMaxEditDistanceSpinBox->setValue(
      std::clamp<int>(p.typo_max_edit_distance, 1, 2));
  typoEditCostWeightSpinBox->setValue(p.typo_edit_cost_weight);
  typoTriggerViterbiCostSpinBox->setValue(p.typo_trigger_viterbi_cost);
  typoContextTriggerLogProbSpinBox->setValue(
      p.typo_context_trigger_log_prob_per_char);
  typoSuggestMarginSpinBox->setValue(p.typo_suggest_margin);
  typoAutoFixMarginSpinBox->setValue(p.typo_auto_fix_margin);
  typoLiveBudgetMsSpinBox->setValue(std::clamp<int>(p.typo_live_budget_ms, 1, 100));
  {
    const QString layout_key =
        QString::fromUtf8(p.typo_keyboard_layout.empty()
                              ? "qwerty"
                              : p.typo_keyboard_layout.c_str())
            .trimmed()
            .toLower();
    const int layout_idx = typoKeyboardLayoutComboBox->findData(layout_key);
    typoKeyboardLayoutComboBox->setCurrentIndex(layout_idx >= 0 ? layout_idx : 0);
  }
  typoCustomKeyboardRowsLineEdit->setText(
      QString::fromUtf8(p.typo_custom_keyboard_rows.c_str()));
  typoCustomVowelKeysLineEdit->setText(
      QString::fromUtf8(p.typo_custom_vowel_keys.c_str()));
  typoCustomYoonKeysLineEdit->setText(
      QString::fromUtf8(p.typo_custom_yoon_keys.c_str()));

  enableGruOnlineLearningCheckBox->setChecked(p.enable_online_learning);
  const int mode_index =
      (p.online_learning_mode == "full" || p.online_learning_mode == "bptt" ||
       p.online_learning_mode == "full_bptt")
          ? 1
          : 0;
  gruOnlineLearningModeComboBox->setCurrentIndex(mode_index);
  gruOnlineLearningRateSpinBox->setValue(p.online_learning_rate);
  gruOnlineLearningWeightDecaySpinBox->setValue(p.online_learning_weight_decay);

  enableInstantModeCheckBox->setChecked(p.enable_instant_mode);
  instantLearningRateSpinBox->setValue(p.instant_learning_rate);
  instantMaxWeightDeltaSpinBox->setValue(p.instant_max_weight_delta);
  instantLearningRateSpinBox->setEnabled(p.enable_instant_mode);
  instantMaxWeightDeltaSpinBox->setEnabled(p.enable_instant_mode);

  const std::string custom_user_model =
      gruUserModelPathLineEdit->text().trimmed().toStdString();
  const std::string prof_to_resolve =
      p.current_profile.empty() ? "default" : p.current_profile;
  gruUserModelPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::ResolveProfileUserModelFilePath(
          prof_to_resolve, custom_user_model)
          .c_str()));

  {
    const std::string mode_str =
        p.neural_engine_mode.empty() ? "auto" : p.neural_engine_mode;
    const int mode_idx =
        neuralEngineModeComboBox->findData(QString::fromUtf8(mode_str.c_str()));
    neuralEngineModeComboBox->setCurrentIndex(mode_idx >= 0 ? mode_idx : 0);
  }
  zenzaiProfileLineEdit->setText(QString::fromUtf8(p.zenzai_profile.c_str()));
  zenzaiTopicLineEdit->setText(QString::fromUtf8(p.zenzai_topic.c_str()));
  zenzaiStyleLineEdit->setText(QString::fromUtf8(p.zenzai_style.c_str()));
  zenzaiPreferenceLineEdit->setText(
      QString::fromUtf8(p.zenzai_preference.c_str()));
  zenzaiScoreWeightSpinBox->setValue(p.zenzai_score_weight);
  enableZenzaiGruDeltaCheckBox->setChecked(p.enable_zenzai_gru_delta);
  zenzaiGruDeltaWeightSpinBox->setValue(p.zenzai_gru_delta_weight);
  zenzaiMaxRerankCandidatesSpinBox->setValue(p.zenzai_max_rerank_candidates);
  zenzaiMaxBeamCandidatesSpinBox->setValue(p.zenzai_max_beam_candidates);
  enableZenzaiGenFallbackCheckBox->setChecked(
      p.enable_zenzai_generation_fallback);
  enableZenzaiLiveGenFallbackCheckBox->setChecked(
      p.enable_zenzai_live_generation_fallback);
  zenzaiGenTriggerLogProbSpinBox->setValue(
      p.zenzai_gen_trigger_log_prob_per_char);
  zenzaiGenTriggerViterbiCostSpinBox->setValue(
      p.zenzai_gen_trigger_viterbi_cost);
  zenzaiGenPromotionCostPenaltySpinBox->setValue(
      p.zenzai_gen_promotion_cost_penalty);
  enableZenzaiPersonalizationCheckBox->setChecked(
      p.enable_zenzai_personalization);
  zenzaiPersonalizationScaleSpinBox->setValue(p.zenzai_personalization_scale);
  zenzaiPersonalizationLearningRateSpinBox->setValue(
      p.zenzai_personalization_learning_rate);
  zenzaiInstantBoostSpinBox->setValue(p.zenzai_instant_boost);
  zenzaiPersonalizationScaleSpinBox->setEnabled(p.enable_zenzai_personalization);
  zenzaiPersonalizationLearningRateSpinBox->setEnabled(
      p.enable_zenzai_personalization);
  zenzaiInstantBoostSpinBox->setEnabled(p.enable_zenzai_personalization);

  const std::string custom_ngram =
      zenzaiUserNgramPathLineEdit->text().trimmed().toStdString();
  zenzaiUserNgramPathLineEdit->setPlaceholderText(QString::fromUtf8(
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
          prof_to_resolve, custom_ngram)
          .c_str()));

  gruScoreWeightSpinBox->blockSignals(false);
  enableAutoAlphaCheckBox->blockSignals(false);
  RefreshAutoAlphaStatusUi();
  enableGruResegmentationCheckBox->blockSignals(false);
  gruResegmentThresholdSpinBox->blockSignals(false);
  gruKatakanaMultiplierSpinBox->blockSignals(false);
  gruHiraganaMultiplierSpinBox->blockSignals(false);
  gruHiraganaLengthPowerSpinBox->blockSignals(false);
  gruAlphabetMultiplierSpinBox->blockSignals(false);
  gruEmojiPenaltySpinBox->blockSignals(false);
  gruUserHistoryBonusSpinBox->blockSignals(false);
  enableEnglishFallbackCheckBox->blockSignals(false);
  englishFallbackCostThresholdSpinBox->blockSignals(false);
  enableEnglishFallbackScoringCheckBox->blockSignals(false);
  englishFallbackContextTriggerZenzaiLpSpinBox->blockSignals(false);
  englishFallbackContextTriggerGruLpSpinBox->blockSignals(false);
  englishFallbackPromoteMarginSpinBox->blockSignals(false);
  englishFallbackSuggestMarginSpinBox->blockSignals(false);
  englishFallbackLivePromoteMarginSpinBox->blockSignals(false);
  englishFallbackLowCostMinWordLengthSpinBox->blockSignals(false);
  englishFallbackUserWordBonusSpinBox->blockSignals(false);
  userEnglishWordsPlainTextEdit->blockSignals(false);
  enableTypoCorrectionCheckBox->blockSignals(false);
  enableLiveTypoCorrectionCheckBox->blockSignals(false);
  enableTypoContextDetectionCheckBox->blockSignals(false);
  typoEnableZenzaiRefinementCheckBox->blockSignals(false);
  typoMaxEditDistanceSpinBox->blockSignals(false);
  typoEditCostWeightSpinBox->blockSignals(false);
  typoTriggerViterbiCostSpinBox->blockSignals(false);
  typoContextTriggerLogProbSpinBox->blockSignals(false);
  typoSuggestMarginSpinBox->blockSignals(false);
  typoAutoFixMarginSpinBox->blockSignals(false);
  typoLiveBudgetMsSpinBox->blockSignals(false);
  typoKeyboardLayoutComboBox->blockSignals(false);
  typoCustomKeyboardRowsLineEdit->blockSignals(false);
  typoCustomVowelKeysLineEdit->blockSignals(false);
  typoCustomYoonKeysLineEdit->blockSignals(false);
  enableGruOnlineLearningCheckBox->blockSignals(false);
  gruOnlineLearningModeComboBox->blockSignals(false);
  gruOnlineLearningRateSpinBox->blockSignals(false);
  gruOnlineLearningWeightDecaySpinBox->blockSignals(false);
  enableInstantModeCheckBox->blockSignals(false);
  instantLearningRateSpinBox->blockSignals(false);
  instantMaxWeightDeltaSpinBox->blockSignals(false);
  neuralEngineModeComboBox->blockSignals(false);
  zenzaiProfileLineEdit->blockSignals(false);
  zenzaiTopicLineEdit->blockSignals(false);
  zenzaiStyleLineEdit->blockSignals(false);
  zenzaiPreferenceLineEdit->blockSignals(false);
  zenzaiScoreWeightSpinBox->blockSignals(false);
  enableZenzaiGruDeltaCheckBox->blockSignals(false);
  zenzaiGruDeltaWeightSpinBox->blockSignals(false);
  zenzaiMaxRerankCandidatesSpinBox->blockSignals(false);
  zenzaiMaxBeamCandidatesSpinBox->blockSignals(false);
  enableZenzaiGenFallbackCheckBox->blockSignals(false);
  enableZenzaiLiveGenFallbackCheckBox->blockSignals(false);
  zenzaiGenTriggerLogProbSpinBox->blockSignals(false);
  zenzaiGenTriggerViterbiCostSpinBox->blockSignals(false);
  zenzaiGenPromotionCostPenaltySpinBox->blockSignals(false);
  enableZenzaiPersonalizationCheckBox->blockSignals(false);
  zenzaiPersonalizationScaleSpinBox->blockSignals(false);
  zenzaiPersonalizationLearningRateSpinBox->blockSignals(false);
  zenzaiInstantBoostSpinBox->blockSignals(false);
  UpdateZenzaiAndLiveUiStates();
}

void AdvancedConfigDialog::PopulateRootWidgetsFromGruConfig(
    const GruPenaltyConfig& gru_config) {
  const bool was_loading = is_loading_ui_;
  is_loading_ui_ = true;

  enableZenzaiRewriterCheckBox->setChecked(gru_config.enable_zenzai_rewriter);
  {
    const int ver_idx = zenzaiPromptVersionComboBox->findData(
        QString::fromUtf8(gru_config.zenzai_prompt_version.c_str()));
    zenzaiPromptVersionComboBox->setCurrentIndex(ver_idx >= 0 ? ver_idx : 0);
  }
  zenzaiLiveTimeoutSpinBox->setValue(gru_config.zenzai_live_timeout_ms);
  zenzaiConversionTimeoutSpinBox->setValue(
      gru_config.zenzai_conversion_timeout_ms);
  zenzaiMaxLeftContextCharsSpinBox->setValue(
      gru_config.zenzai_max_left_context_chars);
  zenzaiMaxRightContextCharsSpinBox->setValue(
      gru_config.zenzai_max_right_context_chars);
  zenzaiThreadsSpinBox->setValue(gru_config.zenzai_threads);
  zenzaiGpuLayersSpinBox->setValue(gru_config.zenzai_gpu_layers);

  enableGruRewriterCheckBox->setChecked(gru_config.enable_gru_rewriter);
  enableLiveConversionCheckBox->setChecked(gru_config.enable_live_conversion);
  showGruScoreCheckBox->setChecked(gru_config.show_gru_score);
  showSegmentSeparatorInConversionCheckBox->setChecked(
      gru_config.show_segment_separator_in_conversion);
  showSegmentSeparatorInLiveConversionCheckBox->setChecked(
      gru_config.show_segment_separator_in_live_conversion);
  enableLiveConversionPrefixFreezingCheckBox->setChecked(
      gru_config.enable_live_conversion_prefix_freezing);
  enableLiveConversionAutoCommitCheckBox->setChecked(
      gru_config.enable_live_conversion_auto_commit);
  {
    liveConversionAutoCommitPriorityComboBox->blockSignals(true);
    const std::string prio =
        (gru_config.live_conversion_auto_commit_priority == "zenzai" ||
         gru_config.live_conversion_auto_commit_priority == "zenz")
            ? "zenzai"
            : "gru";
    const int prio_idx = liveConversionAutoCommitPriorityComboBox->findData(
        QString::fromUtf8(prio.c_str()));
    liveConversionAutoCommitPriorityComboBox->setCurrentIndex(
        prio_idx >= 0 ? prio_idx : 0);
    liveConversionAutoCommitPriorityComboBox->blockSignals(false);
  }
  enableShiftImmediateJapaneseReturnCheckBox->setChecked(
      gru_config.enable_shift_immediate_japanese_return);
  liveConversionLengthThresholdSpinBox->setValue(
      gru_config.live_conversion_length_threshold);
  liveConversionExcludedHiraganaCharactersSpinBox->setValue(
      gru_config.live_conversion_excluded_hiragana_characters);

  gruModelPathLineEdit->setText(
      QString::fromUtf8(gru_config.gru_model_path.c_str()));
  gruChardataPathLineEdit->setText(
      QString::fromUtf8(gru_config.gru_chardata_path.c_str()));
  gruUserModelPathLineEdit->setText(
      QString::fromUtf8(gru_config.gru_user_model_path.c_str()));
  zenzaiModelPathLineEdit->setText(
      QString::fromUtf8(gru_config.zenzai_model_path.c_str()));
  zenzaiUserNgramPathLineEdit->setText(
      QString::fromUtf8(gru_config.zenzai_user_ngram_path.c_str()));

  enableLiveConversionEnglishFallbackCheckBox->setChecked(
      gru_config.enable_live_conversion_english_fallback);
  englishFallbackMinWordLengthSpinBox->setValue(
      gru_config.english_fallback_min_word_length);
  gruOnlineLearningSaveIntervalSpinBox->setValue(
      std::max<int>(1, gru_config.online_learning_save_interval));
  enableConversionHistoryLogCheckBox->setChecked(
      gru_config.enable_conversion_history_log);

  enableAppProfileSwitchingCheckBox->setChecked(
      gru_config.enable_app_profile_switching);
  appProfileMapLineEdit->setText(
      QString::fromUtf8(gru_config.app_profile_map.c_str()));
  appProfileMapLineEdit->setEnabled(gru_config.enable_app_profile_switching);
  showProfileInModeIndicatorCheckBox->setChecked(
      gru_config.show_profile_in_mode_indicator);
  enableWindowProfileMemoryCheckBox->setChecked(
      gru_config.enable_window_profile_memory);

  is_loading_ui_ = was_loading;
}

void AdvancedConfigDialog::LoadGruConfigToUi(
    const GruPenaltyConfig& gru_config) {
  const bool was_loading = is_loading_ui_;
  is_loading_ui_ = true;
  LoadGruConfigIntoState(gru_config, &local_state_);
  PopulateProfileComboBox(local_state_.current_profile);
  PopulateRootWidgetsFromGruConfig(gru_config);
  PopulateWidgetsFromProfile(ActiveProfile(local_state_));
  RefreshConversionStatsUi();
  is_loading_ui_ = was_loading;
}

void AdvancedConfigDialog::ReloadGruConfigFromDisk() {
  ReloadGruConfigFromDiskIntoState(&local_state_);
  if (!local_state_.gru_config_path.empty()) {
    gruConfigFilePathLabel->setText(
        QString::fromUtf8(local_state_.gru_config_path.c_str()));
  }
  LoadGruConfigToUi(local_state_.root_gru_config);
}

void AdvancedConfigDialog::CheckGruConfigFileModified() {
  if (!has_unapplied_edits_ && !local_state_.gru_config_path.empty()) {
    const int64_t current_mtime =
        config::GruConfigManager::GetFileMtime(local_state_.gru_config_path);
    if (current_mtime > 0 && current_mtime != local_state_.gru_config_mtime) {
      ReloadGruConfigFromDisk();
      configDialogButtonBox->button(QDialogButtonBox::Apply)->setEnabled(false);
      has_unapplied_edits_ = false;
    }
  }
  const std::string alpha_path =
      config::GruConfigManager::ResolveProfileAlphaStateFilePath(
          local_state_.current_profile);
  if (!alpha_path.empty()) {
    const int64_t current_alpha_mtime =
        config::GruConfigManager::GetFileMtime(alpha_path);
    if (current_alpha_mtime != alpha_state_mtime_) {
      RefreshAutoAlphaStatusUi();
    }
  }
}

void AdvancedConfigDialog::BrowseGruModelPath() {
  const QString initial = gruModelPathLineEdit->text().isEmpty()
                              ? gruModelPathLineEdit->placeholderText()
                              : gruModelPathLineEdit->text();
  const QString selected = QFileDialog::getOpenFileName(
      this, tr("Select GRU Model File (grumodel.bin)"), initial,
      tr("Binary Models (*.bin);;All Files (*)"));
  if (!selected.isEmpty()) {
    gruModelPathLineEdit->setText(selected);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::BrowseGruChardataPath() {
  const QString initial = gruChardataPathLineEdit->text().isEmpty()
                              ? gruChardataPathLineEdit->placeholderText()
                              : gruChardataPathLineEdit->text();
  const QString selected = QFileDialog::getOpenFileName(
      this, tr("Select Char Data File (chardata.bin)"), initial,
      tr("Binary Data (*.bin);;All Files (*)"));
  if (!selected.isEmpty()) {
    gruChardataPathLineEdit->setText(selected);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::BrowseGruUserModelPath() {
  const QString initial = gruUserModelPathLineEdit->text().isEmpty()
                              ? gruUserModelPathLineEdit->placeholderText()
                              : gruUserModelPathLineEdit->text();
  const QString selected = QFileDialog::getSaveFileName(
      this, tr("Select User Model File (grumodel_user.bin)"), initial,
      tr("Binary Models (*.bin);;All Files (*)"), nullptr,
      QFileDialog::DontConfirmOverwrite);
  if (!selected.isEmpty()) {
    gruUserModelPathLineEdit->setText(selected);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::ResetGruUserModel() {
  const std::string active_prof = local_state_.current_profile.empty()
                                      ? "default"
                                      : local_state_.current_profile;
  const bool is_ja = IsJaUi();
  const QString prompt =
      is_ja ? QString::fromUtf8(
                  "選択中プロファイル「%1」の個人用GRUモデルを削除し、"
                  "初期モデルへ戻しますか？")
                  .arg(QString::fromUtf8(active_prof.c_str()))
            : tr("Do you want to delete the personalized GRU user model for "
                 "profile '%1' and revert to the base model?")
                  .arg(QString::fromUtf8(active_prof.c_str()));
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }

  const std::string custom_path =
      gruUserModelPathLineEdit->text().trimmed().toStdString();
  const std::string path =
      config::GruConfigManager::ResolveProfileUserModelFilePath(active_prof,
                                                                custom_path);
  if (!path.empty()) {
    FileUtil::UnlinkIfExists(path).IgnoreError();
  }
  if (shared_state_ != nullptr) {
    shared_state_->disk_artifacts_modified = true;
  }
  const QString done_msg =
      is_ja ? QString::fromUtf8("個人学習モデルをリセットしました:\n%1")
                  .arg(QString::fromUtf8(path.c_str()))
            : tr("Personalized GRU user model has been reset:\n%1")
                  .arg(QString::fromUtf8(path.c_str()));
  QMessageBox::information(this, windowTitle(), done_msg);
}

void AdvancedConfigDialog::BrowseZenzaiModelPath() {
  const QString initial = zenzaiModelPathLineEdit->text().isEmpty()
                              ? zenzaiModelPathLineEdit->placeholderText()
                              : zenzaiModelPathLineEdit->text();
  const QString selected = QFileDialog::getOpenFileName(
      this, tr("Select Zenzai GGUF Model File (*.gguf)"), initial,
      tr("GGUF Models (*.gguf);;All Files (*)"));
  if (!selected.isEmpty()) {
    zenzaiModelPathLineEdit->setText(selected);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::BrowseZenzaiUserNgramPath() {
  const QString initial = zenzaiUserNgramPathLineEdit->text().isEmpty()
                              ? zenzaiUserNgramPathLineEdit->placeholderText()
                              : zenzaiUserNgramPathLineEdit->text();
  const QString selected = QFileDialog::getSaveFileName(
      this, tr("Select Zenzai User N-gram File (zenzai_user_ngram.bin)"),
      initial, tr("Binary Data (*.bin);;All Files (*)"), nullptr,
      QFileDialog::DontConfirmOverwrite);
  if (!selected.isEmpty()) {
    zenzaiUserNgramPathLineEdit->setText(selected);
    EnableApplyButton();
  }
}

void AdvancedConfigDialog::ResetZenzaiUserNgram() {
  const std::string active_prof = local_state_.current_profile.empty()
                                      ? "default"
                                      : local_state_.current_profile;
  const bool is_ja = IsJaUi();
  const QString prompt =
      is_ja ? QString::fromUtf8(
                  "選択中プロファイル「%1」の Zenzai Personal N-gram 学習データを"
                  "削除しますか？")
                  .arg(QString::fromUtf8(active_prof.c_str()))
            : tr("Do you want to delete the Zenzai Personal N-gram data for "
                 "profile '%1'?")
                  .arg(QString::fromUtf8(active_prof.c_str()));
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }

  const std::string custom_path =
      zenzaiUserNgramPathLineEdit->text().trimmed().toStdString();
  const std::string path =
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(active_prof,
                                                                   custom_path);
  if (!path.empty()) {
    FileUtil::UnlinkIfExists(path).IgnoreError();
  }
  if (shared_state_ != nullptr) {
    shared_state_->disk_artifacts_modified = true;
  }
  const QString done_msg =
      is_ja ? QString::fromUtf8("Zenzai Personal N-gram をリセットしました:\n%1")
                  .arg(QString::fromUtf8(path.c_str()))
            : tr("Zenzai Personal N-gram has been reset:\n%1")
                  .arg(QString::fromUtf8(path.c_str()));
  QMessageBox::information(this, windowTitle(), done_msg);
}

void AdvancedConfigDialog::LaunchAdministrationDialog() {
#ifdef _WIN32
  if (client_ != nullptr) {
    client_->LaunchTool("administration_dialog", "");
  }
#endif  // _WIN32
}

void AdvancedConfigDialog::RefreshConversionStatsUi() {
  const FormattedConversionStats stats = LoadFormattedConversionStats(IsJaUi());
  liveConversionAccuracyValueLabel->setText(stats.live_text);
  spaceConversionAccuracyValueLabel->setText(stats.space_text);
  overallStatsValueLabel->setText(stats.overall_text);
  neuralRoutingStatsValueLabel->setText(stats.neural_text);
}

void AdvancedConfigDialog::ResetConversionStats() {
  const bool is_ja = IsJaUi();
  const QString prompt =
      is_ja ? QString::fromUtf8("変換正確率の統計を初期化（リセット）しますか？")
            : tr("Are you sure you want to reset conversion accuracy statistics?");
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }

  config::ConversionStatsManager::ResetStats();
  RefreshConversionStatsUi();
  if (shared_state_ != nullptr) {
    shared_state_->disk_artifacts_modified = true;
  }

  const QString done_msg =
      is_ja ? QString::fromUtf8("変換正確率の統計をリセットしました。")
            : tr("Conversion accuracy statistics have been reset.");
  QMessageBox::information(this, windowTitle(), done_msg);
}

void AdvancedConfigDialog::RefreshAutoAlphaStatusUi() {
  const std::string prof = local_state_.current_profile.empty()
                               ? "default"
                               : local_state_.current_profile;
  const double anchor = gruScoreWeightSpinBox->value();
  const bool auto_enabled = enableAutoAlphaCheckBox->isChecked();
  const bool is_ja = IsJaUi();

  const std::string alpha_path =
      config::GruConfigManager::ResolveProfileAlphaStateFilePath(prof);
  alpha_state_mtime_ =
      alpha_path.empty() ? 0 : config::GruConfigManager::GetFileMtime(alpha_path);
  const config::GruAlphaState state =
      config::GruConfigManager::LoadAlphaState(prof, anchor);

  QString text;
  if (!auto_enabled) {
    text = is_ja ? QString::fromUtf8("無効 (設定値 %1 を使用)")
                       .arg(anchor, 0, 'f', 1)
                 : QString::fromUtf8("Disabled (using %1)")
                       .arg(anchor, 0, 'f', 1);
  } else if (anchor <= 0.0) {
    text = is_ja ? QString::fromUtf8("0.0 (基準値 0 以下のため自動更新停止)")
                 : QString::fromUtf8("0.0 (auto-tuning paused when anchor <= 0)");
  } else {
    text = is_ja ? QString::fromUtf8("%1 (基準: %2 / 更新: %3回)")
                       .arg(state.alpha_base, 0, 'f', 1)
                       .arg(anchor, 0, 'f', 1)
                       .arg(state.update_count)
                 : QString::fromUtf8("%1 (anchor: %2, updates: %3)")
                       .arg(state.alpha_base, 0, 'f', 1)
                       .arg(anchor, 0, 'f', 1)
                       .arg(state.update_count);
  }
  autoAlphaStatusValueLabel->setText(text);
  resetAutoAlphaButton->setEnabled(alpha_state_mtime_ != 0 ||
                                   state.update_count > 0);
}

void AdvancedConfigDialog::ResetAutoAlpha() {
  const std::string prof = local_state_.current_profile.empty()
                               ? "default"
                               : local_state_.current_profile;
  const bool is_ja = IsJaUi();
  const QString prompt =
      is_ja ? QString::fromUtf8(
                  "選択中プロファイル「%1」の自動調整された α_base を基準値 (%2) にリセットしますか？")
                  .arg(QString::fromUtf8(prof.c_str()))
                  .arg(gruScoreWeightSpinBox->value(), 0, 'f', 1)
            : QString::fromUtf8(
                  "Do you want to reset the learned α_base for profile '%1' back to anchor (%2)?")
                  .arg(QString::fromUtf8(prof.c_str()))
                  .arg(gruScoreWeightSpinBox->value(), 0, 'f', 1);
  if (QMessageBox::Ok !=
      QMessageBox::question(this, windowTitle(), prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return;
  }

  config::GruConfigManager::ResetAlphaState(prof);
  RefreshAutoAlphaStatusUi();
  if (shared_state_ != nullptr) {
    shared_state_->disk_artifacts_modified = true;
  }

  const QString done_msg =
      is_ja ? QString::fromUtf8("学習済み α_base をリセットしました。")
            : QString::fromUtf8("Learned α_base has been reset.");
  QMessageBox::information(this, windowTitle(), done_msg);
}

void AdvancedConfigDialog::EnableApplyButton() {
  if (is_loading_ui_) {
    return;
  }
  configDialogButtonBox->button(QDialogButtonBox::Apply)->setEnabled(true);
  has_unapplied_edits_ = true;
}

bool AdvancedConfigDialog::eventFilter(QObject* obj, QEvent* event) {
  if (event->type() == QEvent::MouseButtonRelease) {
    if (obj == usageStatsMessage) {
#ifndef CHANNEL_DEV
      usageStatsCheckBox->toggle();
      EnableApplyButton();
#endif  // CHANNEL_DEV
    } else if (obj == incognitoModeMessage) {
      incognitoModeCheckBox->toggle();
      EnableApplyButton();
    }
  }
  return QObject::eventFilter(obj, event);
}

}  // namespace gui
}  // namespace mozc
