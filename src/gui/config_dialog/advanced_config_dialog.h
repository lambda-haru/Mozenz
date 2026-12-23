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

#ifndef MOZC_GUI_CONFIG_DIALOG_ADVANCED_CONFIG_DIALOG_H_
#define MOZC_GUI_CONFIG_DIALOG_ADVANCED_CONFIG_DIALOG_H_

#include <QAbstractButton>
#include <QDialog>
#include <QEvent>
#include <QObject>
#include <QTimer>
#include <cstdint>
#include <map>
#include <set>
#include <string>

#include "client/client_interface.h"
#include "config/gru_config.h"
#include "gui/config_dialog/settings_model.h"
#include "gui/config_dialog/ui_config_dialog.h"
#include "protocol/config.pb.h"

namespace mozc {
namespace gui {

// Modal dialog hosting the full 9-tab Mozc / Mozenz configuration UI for
// expert parameter tuning. Synchronizes in-memory working state with the
// main ConfigDialog via ConfigDialogState.
class AdvancedConfigDialog : public QDialog, private Ui::ConfigDialog {
  Q_OBJECT;

 public:
  AdvancedConfigDialog(ConfigDialogState* shared_state,
                       client::ClientInterface* client,
                       QWidget* parent = nullptr);

  bool applied_to_disk() const { return applied_to_disk_; }
  bool has_unapplied_edits() const { return has_unapplied_edits_; }

 protected slots:
  virtual void clicked(QAbstractButton* button);
  virtual void ClearUserHistory();
  virtual void EditUserDictionary();
  virtual void EditKeymap();
  virtual void EditRomanTable();
  virtual void ResetToDefaults();
  virtual void SelectInputModeSetting(int index);
  virtual void SelectAutoConversionSetting(int state);
  virtual void SelectSuggestionSetting(int state);
  virtual void LaunchAdministrationDialog();
  virtual void EnableApplyButton();
  virtual void BrowseGruModelPath();
  virtual void BrowseGruChardataPath();
  virtual void BrowseGruUserModelPath();
  virtual void ResetGruUserModel();
  virtual void BrowseZenzaiModelPath();
  virtual void BrowseZenzaiUserNgramPath();
  virtual void ResetZenzaiUserNgram();
  virtual void ReloadGruConfigFromDisk();
  virtual void CheckGruConfigFileModified();
  virtual void RefreshConversionStatsUi();
  virtual void ResetConversionStats();
  virtual void RefreshAutoAlphaStatusUi();
  virtual void ResetAutoAlpha();
  virtual void OnGruProfileChanged(int index);
  virtual void AddGruProfile();
  virtual void DeleteGruProfile();

 protected:
  bool eventFilter(QObject* obj, QEvent* event) override;

 private:
  void SetupMogruUi();
  void UpdateZenzaiAndLiveUiStates();
  void LoadFromSharedState();
  void SaveUiToLocalState();
  void SaveToSharedState();
  void LoadProtoToUi(const config::Config& config);
  void SaveUiToProto(config::Config* config) const;
  void PopulateRootWidgetsFromGruConfig(const GruPenaltyConfig& gru_config);
  void LoadGruConfigToUi(const GruPenaltyConfig& gru_config);
  void PopulateWidgetsFromProfile(const GruPenaltyConfig& p);
  void SaveWidgetsToProfile(GruPenaltyConfig* p) const;
  void PopulateProfileComboBox(const std::string& active_prof);
  bool ValidateBeforeCommit() const;
  bool ApplyToDisk();

  ConfigDialogState* shared_state_;
  client::ClientInterface* client_;

  ConfigDialogState local_state_;
  std::string custom_keymap_table_;
  std::string custom_roman_table_;
  int64_t alpha_state_mtime_ = 0;
  QTimer* gru_config_watch_timer_ = nullptr;
  bool is_loading_ui_ = false;
  bool applied_to_disk_ = false;
  bool has_unapplied_edits_ = false;
};

}  // namespace gui
}  // namespace mozc

#endif  // MOZC_GUI_CONFIG_DIALOG_ADVANCED_CONFIG_DIALOG_H_
