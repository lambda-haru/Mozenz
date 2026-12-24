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

#ifndef MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_COMMON_H_
#define MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_COMMON_H_

#include <QString>
#include <QWidget>
#include <string>

#include "client/client_interface.h"
#include "gui/config_dialog/settings_model.h"
#include "protocol/config.pb.h"

namespace mozc {
namespace gui {

struct FormattedConversionStats {
  QString live_text;
  QString space_text;
  QString overall_text;
  QString neural_text;
};

// Loads Mozc proto Config via client (or ConfigHandler directly on Linux).
bool LoadProtoConfig(client::ClientInterface* client, config::Config* config);

// Saves Mozc proto Config via client (or ConfigHandler directly on Linux).
bool SaveProtoConfig(client::ClientInterface* client,
                     const config::Config& config);

// Loads both proto Config and mozenz_config.ini plus platform flags into state.
bool ReloadAllStateFromDisk(client::ClientInterface* client,
                            ConfigDialogState* state);

// Reloads only mozenz_config.ini into state (preserving proto_config).
void ReloadGruConfigFromDiskIntoState(ConfigDialogState* state);

// Validates and persists all edits in `state` (proto, mozenz_config.ini,
// platform-specific flags, and server reload). Returns false if validation
// failed or user cancelled.
bool PersistConfigDialogState(QWidget* parent, client::ClientInterface* client,
                              ConfigDialogState* state);

// Opens KeyMapEditorDialog for the given keymap selection, updating
// `custom_keymap_table` and switching `session_keymap` to CUSTOM on acceptance.
bool EditKeymapInteractive(QWidget* parent, config::Config* proto_config);

// Opens RomanTableEditorDialog, updating `proto_config->custom_roman_table`.
bool EditRomanTableInteractive(QWidget* parent, config::Config* proto_config);

// Removes profile-specific personalization files on disk (GRU user model,
// Zenzai Personal N-gram, adaptive alpha state, and on Linux the Mozc history
// databases so in-process fcitx5-mozenz drops them immediately).
void ClearProfilePersonalizationFiles(const std::string& profile_name,
                                      const GruPenaltyConfig& root_config);

// Prompts user and clears Mozc user history/prediction plus profile-specific
// GRU user model, Zenzai Personal N-gram, adaptive alpha, and (on Linux)
// history DB files.
bool ClearPersonalizationDataInteractive(QWidget* parent,
                                         client::ClientInterface* client,
                                         const ConfigDialogState& state);

// Prompts for a new profile name, clones the current active profile into it,
// and switches `state->current_profile` to the new profile.
bool AddProfileInteractive(QWidget* parent, ConfigDialogState* state);

// Confirms deletion of `target_profile`, removes its disk files and
// app_profile_map references, and switches `state->current_profile` to default.
bool DeleteProfileInteractive(QWidget* parent, const std::string& target_profile,
                              ConfigDialogState* state);

// Loads ConversionStats from disk and formats UI display strings.
FormattedConversionStats LoadFormattedConversionStats(bool is_ja);

}  // namespace gui
}  // namespace mozc

#endif  // MOZC_GUI_CONFIG_DIALOG_CONFIG_DIALOG_COMMON_H_
