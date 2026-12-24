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

#include "gui/config_dialog/config_dialog_common.h"

#include <QCoreApplication>
#include <QInputDialog>
#include <QLineEdit>
#include <QLocale>
#include <QMessageBox>
#include <cmath>
#include <istream>
#include <memory>
#include <sstream>
#include <string>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "base/config_file_stream.h"
#include "base/file_util.h"
#include "config/config_handler.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "gui/base/stats_config_util.h"
#include "gui/base/util.h"
#include "gui/config_dialog/keymap_editor.h"
#include "gui/config_dialog/roman_table_editor.h"
#include "session/keymap.h"

#ifdef _WIN32
#include "gui/base/win_util.h"
#endif  // _WIN32

#ifdef __APPLE__
#include "base/mac/mac_util.h"
#endif  // __APPLE__

namespace mozc {
namespace gui {
namespace {

bool IsJapaneseUiLocale() {
  return QLocale::system().language() == QLocale::Japanese ||
         QLocale().language() == QLocale::Japanese;
}

}  // namespace

bool LoadProtoConfig(client::ClientInterface* client, config::Config* config) {
  if (config == nullptr) return false;
#ifdef __linux__
  config::ConfigHandler::Reload();
  *config = config::ConfigHandler::GetCopiedConfig();
  return true;
#else
  if (client != nullptr && client->CheckVersionOrRestartServer() &&
      client->GetConfig(config)) {
    return true;
  }
  LOG(WARNING) << "client_->GetConfig failed; falling back to "
                  "direct ConfigHandler::GetConfig";
  config::ConfigHandler::Reload();
  *config = config::ConfigHandler::GetCopiedConfig();
  return true;
#endif
}

bool SaveProtoConfig(client::ClientInterface* client,
                     const config::Config& config) {
#ifdef __linux__
  // On Linux, fcitx5-mozenz runs in-process (use_server=False), so write
  // config1.db directly via ConfigHandler first.
  config::ConfigHandler::SetConfig(config);
  return true;
#else
  if (client != nullptr && client->CheckVersionOrRestartServer() &&
      client->SetConfig(config)) {
    return true;
  }
  LOG(WARNING) << "client_->SetConfig failed; falling back to "
                  "direct ConfigHandler::SetConfig";
  config::ConfigHandler::SetConfig(config);
  return true;
#endif
}

void ReloadGruConfigFromDiskIntoState(ConfigDialogState* state) {
  if (state == nullptr) return;
  const std::string path =
      config::GruConfigManager::ResolveConfigFilePath("",
                                                      /*allow_in_test=*/true);
  const GruPenaltyConfig cfg = config::GruConfigManager::LoadConfig(path);
  state->gru_config_path = path;
  state->gru_config_mtime = config::GruConfigManager::GetFileMtime(path);
  LoadGruConfigIntoState(cfg, state);
}

bool ReloadAllStateFromDisk(client::ClientInterface* client,
                            ConfigDialogState* state) {
  if (state == nullptr) return false;
  const bool loaded = LoadProtoConfig(client, &state->proto_config);
  ReloadGruConfigFromDiskIntoState(state);

#ifndef _WIN32
  state->usage_stats_enabled = StatsConfigUtil::IsEnabled();
#else
  state->ime_hotkey_disabled = WinUtil::GetIMEHotKeyDisabled();
#endif  // !_WIN32

#ifdef __APPLE__
  state->startup_enabled = MacUtil::CheckPrelauncherLoginItemStatus();
#endif  // __APPLE__

  state->initial_preedit_method =
      static_cast<int>(state->proto_config.preedit_method());
  state->initial_use_keyboard_to_change_preedit_method =
      state->proto_config.use_keyboard_to_change_preedit_method();
  state->initial_use_mode_indicator =
      state->proto_config.use_mode_indicator();
  return loaded;
}

bool PersistConfigDialogState(QWidget* parent, client::ClientInterface* client,
                              ConfigDialogState* state) {
  if (state == nullptr) return false;
  const QString title =
      parent ? parent->windowTitle() : GuiUtil::ProductName();

  if (state->proto_config.session_keymap() == config::Config::CUSTOM &&
      state->proto_config.custom_keymap_table().empty()) {
    QMessageBox::warning(
        parent, title,
        QCoreApplication::translate(
            "mozc::gui::ConfigDialog",
            "The current custom keymap table is empty. "
            "When custom keymap is selected, "
            "you must customize it."));
    return false;
  }

#ifdef _WIN32
  if ((state->initial_preedit_method !=
       static_cast<int>(state->proto_config.preedit_method())) ||
      (state->initial_use_keyboard_to_change_preedit_method !=
       state->proto_config.use_keyboard_to_change_preedit_method())) {
    QMessageBox::information(
        parent, title,
        QCoreApplication::translate(
            "mozc::gui::ConfigDialog",
            "Romaji/Kana setting is enabled from new applications."));
    state->initial_preedit_method =
        static_cast<int>(state->proto_config.preedit_method());
    state->initial_use_keyboard_to_change_preedit_method =
        state->proto_config.use_keyboard_to_change_preedit_method();
  }
  if (state->initial_use_mode_indicator !=
      state->proto_config.use_mode_indicator()) {
    QMessageBox::information(
        parent, title,
        QCoreApplication::translate(
            "mozc::gui::ConfigDialog",
            "Input mode indicator setting is enabled from"
            " new applications."));
    state->initial_use_mode_indicator =
        state->proto_config.use_mode_indicator();
  }
#endif  // _WIN32

#ifndef _WIN32
  StatsConfigUtil::SetEnabled(state->usage_stats_enabled);
#endif  // !_WIN32

  const bool proto_saved = SaveProtoConfig(client, state->proto_config);
  if (!proto_saved) {
    QMessageBox::critical(
        parent, title,
        QCoreApplication::translate("mozc::gui::ConfigDialog",
                                    "Failed to update config"));
  }

  const GruPenaltyConfig old_root = state->root_gru_config;
  const GruPenaltyConfig new_root = FinalizeRootGruConfig(*state);
  const bool gru_saved = config::GruConfigManager::SaveConfig(new_root, "");
  if (gru_saved) {
    // Delete on-disk data files for profiles newly staged for deletion only
    // once the user commits via OK/Apply.
    for (const auto& deleted_prof : state->working_deleted_profiles) {
      if (old_root.deleted_profiles.find(deleted_prof) ==
          old_root.deleted_profiles.end()) {
        GruPenaltyConfig cleanup_cfg = old_root;
        config::GruConfigManager::DeleteProfile(&cleanup_cfg, deleted_prof,
                                                /*remove_data_files=*/true);
      }
    }
    for (const auto& prof :
         config::GruConfigManager::GetAvailableProfiles(new_root)) {
      const double old_anchor =
          config::GruConfigManager::GetEffectiveProfileConfig(old_root, prof)
              .gru_score_weight;
      const double new_anchor =
          config::GruConfigManager::GetEffectiveProfileConfig(new_root, prof)
              .gru_score_weight;
      if (std::abs(old_anchor - new_anchor) > 1e-4) {
        config::GruConfigManager::ResetAlphaState(prof);
      }
    }
    state->root_gru_config = new_root;
  } else {
    QMessageBox::warning(
        parent, title,
        QCoreApplication::translate(
            "mozc::gui::ConfigDialog",
            "Failed to save Mozenz configuration to mozenz_config.ini."));
  }

  const std::string saved_path =
      config::GruConfigManager::ResolveConfigFilePath("",
                                                      /*allow_in_test=*/true);
  if (!saved_path.empty()) {
    state->gru_config_path = saved_path;
    state->gru_config_mtime =
        config::GruConfigManager::GetFileMtime(saved_path);
  }

#ifndef __linux__
  if (client != nullptr && client->CheckVersionOrRestartServer()) {
    client->Reload();
  }
#endif  // !__linux__

#ifdef _WIN32
  if (!WinUtil::SetIMEHotKeyDisabled(state->ime_hotkey_disabled)) {
    LOG(ERROR) << "Failed to update IME HotKey status";
  }
#endif  // _WIN32

#ifdef __APPLE__
  if (state->startup_enabled) {
    if (!MacUtil::CheckPrelauncherLoginItemStatus()) {
      MacUtil::AddPrelauncherLoginItem();
    }
  } else {
    if (MacUtil::CheckPrelauncherLoginItemStatus()) {
      MacUtil::RemovePrelauncherLoginItem();
    }
  }
#endif  // __APPLE__

  return proto_saved && gru_saved;
}

bool EditKeymapInteractive(QWidget* parent, config::Config* proto_config) {
  if (proto_config == nullptr) return false;
  std::string current_keymap_table;
  const config::Config::SessionKeymap keymap = proto_config->session_keymap();
  if (keymap == config::Config::ATOK || keymap == config::Config::MSIME ||
      keymap == config::Config::KOTOERI) {
    const char* keymap_file = keymap::KeyMapManager::GetKeyMapFileName(keymap);
    std::unique_ptr<std::istream> ifs(
        ConfigFileStream::LegacyOpen(keymap_file));
    CHECK(ifs.get() != nullptr);
    std::stringstream buffer;
    buffer << ifs->rdbuf();
    current_keymap_table = buffer.str();
  } else {
    current_keymap_table = proto_config->custom_keymap_table();
  }

  std::string output;
  if (!gui::KeyMapEditorDialog::Show(parent, current_keymap_table, &output)) {
    return false;
  }
  proto_config->set_custom_keymap_table(output);
  proto_config->set_session_keymap(config::Config::CUSTOM);
  return true;
}

bool EditRomanTableInteractive(QWidget* parent, config::Config* proto_config) {
  if (proto_config == nullptr) return false;
  std::string output;
  if (!gui::RomanTableEditorDialog::Show(
          parent, proto_config->custom_roman_table(), &output)) {
    return false;
  }
  if (output.empty()) {
    proto_config->clear_custom_roman_table();
  } else {
    proto_config->set_custom_roman_table(output);
  }
  return true;
}

void ClearProfilePersonalizationFiles(const std::string& profile_name,
                                      const GruPenaltyConfig& root_config) {
  const std::string active_prof =
      profile_name.empty() ? "default" : profile_name;
  const std::string user_model_path =
      config::GruConfigManager::ResolveProfileUserModelFilePath(
          active_prof, root_config.gru_user_model_path);
  if (!user_model_path.empty()) {
    FileUtil::UnlinkIfExists(user_model_path).IgnoreError();
  }
  const std::string zenzai_ngram_path =
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
          active_prof, root_config.zenzai_user_ngram_path);
  if (!zenzai_ngram_path.empty()) {
    FileUtil::UnlinkIfExists(zenzai_ngram_path).IgnoreError();
  }
  const std::string alpha_path =
      config::GruConfigManager::ResolveProfileAlphaStateFilePath(active_prof);
  if (!alpha_path.empty()) {
    config::GruConfigManager::ResetAlphaState(active_prof, alpha_path);
  }
#ifdef __linux__
  for (const char* uri :
       {"user://segment.db", "user://boundary.db", "user://.history.db"}) {
    const std::string db_path =
        config::GruConfigManager::ResolveProfileHistoryFileName(uri,
                                                                active_prof);
    if (!db_path.empty()) {
      FileUtil::UnlinkIfExists(db_path).IgnoreError();
    }
  }
#endif
}

bool ClearPersonalizationDataInteractive(QWidget* parent,
                                         client::ClientInterface* client,
                                         const ConfigDialogState& state) {
  const QString title =
      parent ? parent->windowTitle() : GuiUtil::ProductName();
  const bool is_ja = IsJapaneseUiLocale();
  const std::string active_prof =
      state.current_profile.empty() ? "default" : state.current_profile;
  const QString prof_q = QString::fromUtf8(active_prof.c_str());
  const QString prompt =
      is_ja ? QString::fromUtf8(
                  "プロファイル「%1」の変換学習履歴と AI 個人学習データ"
                  "（GRU・Zenzai・自動α）をリセットしますか？\n"
                  "※ユーザー辞書に登録した単語は削除されません。")
                  .arg(prof_q)
            : QObject::tr(
                  "Do you want to clear all personalization and learning data "
                  "for profile '%1'?")
                  .arg(prof_q);
  if (QMessageBox::Ok !=
      QMessageBox::question(parent, title, prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return false;
  }

#ifdef __linux__
  // On Linux in-process fcitx5-mozenz, mozc_server is usually not running;
  // only invoke IPC clearing if a server is actively listening.
  if (client != nullptr && client->PingServer()) {
    if (!client->ClearUserHistory() || !client->ClearUserPrediction()) {
      QMessageBox::critical(
          parent, title,
          QCoreApplication::translate(
              "mozc::gui::ConfigDialog",
              "%1 Converter is not running. "
              "History data could not be cleared.")
              .arg(GuiUtil::ProductName()));
    }
  }
#else
  if (client != nullptr) {
    if (!client->CheckVersionOrRestartServer() || !client->ClearUserHistory() ||
        !client->ClearUserPrediction()) {
      QMessageBox::critical(
          parent, title,
          QCoreApplication::translate(
              "mozc::gui::ConfigDialog",
              "%1 Converter is not running. "
              "History data could not be cleared.")
              .arg(GuiUtil::ProductName()));
    }
  }
#endif
  ClearProfilePersonalizationFiles(active_prof, state.root_gru_config);
  return true;
}

bool AddProfileInteractive(QWidget* parent, ConfigDialogState* state) {
  if (state == nullptr) return false;
  const bool is_ja = IsJapaneseUiLocale();
  const QString title = is_ja ? QString::fromUtf8("プロファイルの追加")
                              : QString::fromUtf8("Add Profile");
  const QString label =
      is_ja ? QString::fromUtf8(
                  "新しいプロファイル名を入力してください (半角英数字・_・-):\n"
                  "※現在選択中のプロファイルの設定値を初期値として引き継ぎます。")
            : QString::fromUtf8(
                  "Enter new profile name (alphanumeric, '_', '-'):\n"
                  "* Initial settings will be copied from the currently selected profile.");

  bool ok = false;
  const QString input = QInputDialog::getText(
      parent, title, label, QLineEdit::Normal, QString(), &ok);
  if (!ok || input.trimmed().isEmpty()) {
    return false;
  }

  const std::string sanitized = config::GruConfigManager::SanitizeProfileName(
      input.trimmed().toStdString());
  if (sanitized.empty() || sanitized == "default") {
    const QString warn_msg =
        is_ja ? QString::fromUtf8(
                    "無効なプロファイル名です。半角英数字（default 以外）を指定してください。")
              : QString::fromUtf8(
                    "Invalid profile name. Please specify an alphanumeric name other than 'default'.");
    QMessageBox::warning(parent, title, warn_msg);
    return false;
  }

  if (state->working_profiles.find(sanitized) !=
      state->working_profiles.end()) {
    const QString warn_msg =
        is_ja ? QString::fromUtf8("プロファイル「%1」は既に存在します。")
                    .arg(QString::fromUtf8(sanitized.c_str()))
              : QString::fromUtf8("Profile '%1' already exists.")
                    .arg(QString::fromUtf8(sanitized.c_str()));
    QMessageBox::warning(parent, title, warn_msg);
    return false;
  }

  GruPenaltyConfig new_cfg = ActiveProfile(*state);
  new_cfg.current_profile = sanitized;
  state->working_profiles[sanitized] = std::move(new_cfg);
  state->working_deleted_profiles.erase(sanitized);
  state->current_profile = sanitized;
  return true;
}

bool DeleteProfileInteractive(QWidget* parent, const std::string& target_profile,
                              ConfigDialogState* state) {
  if (state == nullptr || target_profile.empty() ||
      target_profile == "default") {
    return false;
  }
  const QString title =
      parent ? parent->windowTitle() : GuiUtil::ProductName();
  const bool is_ja = IsJapaneseUiLocale();
  const QString prompt =
      is_ja ? QString::fromUtf8(
                  "プロファイル「%1」を削除しますか？\n"
                  "（このプロファイル専用の学習データ・履歴ファイルも削除されます）")
                  .arg(QString::fromUtf8(target_profile.c_str()))
            : QString::fromUtf8(
                  "Do you want to delete profile '%1'?\n"
                  "(Dedicated personalized user model and history files for this profile will also be deleted.)")
                  .arg(QString::fromUtf8(target_profile.c_str()));
  if (QMessageBox::Ok !=
      QMessageBox::question(parent, title, prompt,
                            QMessageBox::Ok | QMessageBox::Cancel,
                            QMessageBox::Cancel)) {
    return false;
  }

  GruPenaltyConfig temp_cfg = state->root_gru_config;
  // Stage deletion in memory only; disk files are removed in
  // PersistConfigDialogState() so Cancel remains non-destructive.
  config::GruConfigManager::DeleteProfile(&temp_cfg, target_profile,
                                          /*remove_data_files=*/false);
  state->root_gru_config.app_profile_map = temp_cfg.app_profile_map;
  state->working_profiles.erase(target_profile);
  state->working_deleted_profiles.insert(target_profile);
  state->current_profile = "default";
  return true;
}

FormattedConversionStats LoadFormattedConversionStats(bool is_ja) {
  const config::ConversionStats stats =
      config::ConversionStatsManager::LoadStats();
  FormattedConversionStats out;

  const uint64_t live_total =
      stats.live.commit_count + stats.live.fallback_to_space_count;
  if (live_total == 0) {
    out.live_text =
        is_ja ? QString::fromUtf8("-- % (確定: 0回 / スペース移行: 0回)")
              : QString::fromUtf8("-- % (Commits: 0, Fallback to Space: 0)");
  } else {
    const double live_acc = stats.live.AccuracyRate() * 100.0;
    out.live_text =
        is_ja ? QString::fromUtf8("%1 % (確定: %2回 / スペース移行: %3回)")
                    .arg(live_acc, 0, 'f', 1)
                    .arg(stats.live.commit_count)
                    .arg(stats.live.fallback_to_space_count)
              : QString::fromUtf8("%1 % (Commits: %2, Fallback to Space: %3)")
                    .arg(live_acc, 0, 'f', 1)
                    .arg(stats.live.commit_count)
                    .arg(stats.live.fallback_to_space_count);
  }

  if (stats.space.commit_count == 0) {
    out.space_text =
        is_ja ? QString::fromUtf8("-- % (確定単位: 0/0回, 文節単位: 0/0文節)")
              : QString::fromUtf8("-- % (Commits: 0/0, Segments: 0/0)");
  } else {
    const double space_commit_acc = stats.space.CommitAccuracyRate() * 100.0;
    const double space_seg_acc = stats.space.SegmentAccuracyRate() * 100.0;
    out.space_text =
        is_ja ? QString::fromUtf8(
                    "%1 % (確定単位: %2/%3回, 文節単位: %4/%5文節 [ %6 % ])")
                    .arg(space_commit_acc, 0, 'f', 1)
                    .arg(stats.space.top1_commit_count)
                    .arg(stats.space.commit_count)
                    .arg(stats.space.top1_segments)
                    .arg(stats.space.total_segments)
                    .arg(space_seg_acc, 0, 'f', 1)
              : QString::fromUtf8(
                    "%1 % (Commits: %2/%3, Segments: %4/%5 [ %6 % ])")
                    .arg(space_commit_acc, 0, 'f', 1)
                    .arg(stats.space.top1_commit_count)
                    .arg(stats.space.commit_count)
                    .arg(stats.space.top1_segments)
                    .arg(stats.space.total_segments)
                    .arg(space_seg_acc, 0, 'f', 1);
  }

  if (stats.TotalCommits() == 0) {
    out.overall_text =
        is_ja ? QString::fromUtf8("総確定: 0回 / 総文字数: 0文字")
              : QString::fromUtf8("Total: 0 commits, 0 characters");
  } else {
    const double overall_acc = stats.OverallAccuracyRate() * 100.0;
    out.overall_text =
        is_ja ? QString::fromUtf8(
                    "総確定: %1回 / 総文字数: %2文字 (無修正確定率: %3 %)")
                    .arg(stats.TotalCommits())
                    .arg(stats.TotalCharacters())
                    .arg(overall_acc, 0, 'f', 1)
              : QString::fromUtf8("Total: %1 commits, %2 chars (Top-1 Rate: %3 %)")
                    .arg(stats.TotalCommits())
                    .arg(stats.TotalCharacters())
                    .arg(overall_acc, 0, 'f', 1);
  }

  const uint64_t neural_total =
      stats.routing.zenzai_used_count + stats.routing.gru_used_count;
  if (neural_total == 0) {
    out.neural_text =
        is_ja ? QString::fromUtf8("Zenzai: 0回 / GRU: 0回 (GRU一致: 0回, タイムアウト: 0回)")
              : QString::fromUtf8("Zenzai: 0 / GRU: 0 (GRU Top-1 Match: 0, Timeouts: 0)");
  } else {
    const double zenzai_rate = stats.routing.ZenzaiUsageRate() * 100.0;
    const double spec_rate = stats.routing.SpeculativeHitRate() * 100.0;
    out.neural_text =
        is_ja ? QString::fromUtf8(
                    "Zenzai: %1回 (%2 %) / GRU: %3回 (GRU一致: %4回 [%5 %], タイムアウト: %6回)")
                    .arg(stats.routing.zenzai_used_count)
                    .arg(zenzai_rate, 0, 'f', 1)
                    .arg(stats.routing.gru_used_count)
                    .arg(stats.routing.zenzai_speculative_hit_count)
                    .arg(spec_rate, 0, 'f', 1)
                    .arg(stats.routing.zenzai_timeout_count)
              : QString::fromUtf8(
                    "Zenzai: %1 (%2 %) / GRU: %3 (GRU Top-1 Match: %4 [%5 %], Timeouts: %6)")
                    .arg(stats.routing.zenzai_used_count)
                    .arg(zenzai_rate, 0, 'f', 1)
                    .arg(stats.routing.gru_used_count)
                    .arg(stats.routing.zenzai_speculative_hit_count)
                    .arg(spec_rate, 0, 'f', 1)
                    .arg(stats.routing.zenzai_timeout_count);
  }

  return out;
}

}  // namespace gui
}  // namespace mozc
