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

#ifndef MOZC_GUI_CONFIG_DIALOG_SETTINGS_MODEL_H_
#define MOZC_GUI_CONFIG_DIALOG_SETTINGS_MODEL_H_

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "config/gru_config.h"
#include "protocol/config.pb.h"

namespace mozc {
namespace gui {

// Intuitive 5-stage compute/accuracy slider levels exposed in the general-user
// settings UI. kCustom indicates that individual underlying parameters were
// modified in Advanced Settings and no longer match a named preset.
enum class ComputeTier {
  kCustom = 0,
  kUltraLight = 1,
  kLight = 2,
  kBalanced = 3,
  kHighQuality = 4,
  kMaxAccuracy = 5,
};

// Tri-state status for simplified toggles that control multiple underlying flags.
enum class BundledSettingState {
  kOff = 0,
  kOn = 1,
  kPartialCustom = 2,
};

struct ComputeTierModelAvailability {
  bool has_xsmall_zenzai = false;
  bool has_small_zenzai = false;
  bool has_new_gru = false;
};

struct ComputeTierSpec {
  ComputeTier tier = ComputeTier::kBalanced;
  const char* neural_engine_mode = "auto";
  const char* zenzai_model_filename = "";
  const char* gru_model_filename = "";
  const char* gru_chardata_filename = "";
  int32_t live_conversion_length_threshold = 20;
  int32_t zenzai_max_rerank_candidates = 6;
  int32_t zenzai_max_beam_candidates = 6;
  int32_t zenzai_live_timeout_ms = 120;
  int32_t zenzai_conversion_timeout_ms = 500;
};

struct AppProfileEntry {
  std::string app_name;
  std::string profile_name;

  bool operator==(const AppProfileEntry& other) const {
    return app_name == other.app_name && profile_name == other.profile_name;
  }
};

// Shared in-memory configuration state synchronized between the main simplified
// ConfigDialog and the modal AdvancedConfigDialog.
struct ConfigDialogState {
  config::Config proto_config;
  GruPenaltyConfig root_gru_config;
  std::map<std::string, GruPenaltyConfig> working_profiles;
  std::set<std::string> working_deleted_profiles;
  std::string current_profile = "default";
  std::string gru_config_path;
  int64_t gru_config_mtime = 0;

  bool usage_stats_enabled = false;
  bool startup_enabled = false;
  bool ime_hotkey_disabled = false;

  int initial_preedit_method = 0;
  bool initial_use_keyboard_to_change_preedit_method = false;
  bool initial_use_mode_indicator = true;

  // True if disk-backed files (stats, user models, alpha state) were modified
  // while AdvancedConfigDialog was open so the main view refreshes summaries.
  bool disk_artifacts_modified = false;
};

// Probes installed Zenzai GGUF and GRU model variants using GruConfigManager.
ComputeTierModelAvailability DetectLocalComputeTierModelAvailability();

// Returns the static preset specification for tiers 1..5 (defaults to kBalanced).
ComputeTierSpec GetComputeTierSpec(ComputeTier tier);

// Detects which compute tier (1..5) matches (root, profile), or kCustom if
// underlying parameters were individually customized in Advanced Settings.
// Untouched factory defaults (auto, default models, 24 chars) map to kBalanced.
ComputeTier DetectComputeTier(const GruPenaltyConfig& root,
                              const GruPenaltyConfig& profile,
                              const ComputeTierModelAvailability& avail);

// Applies the selected tier (1..5) to root (global parameters) and
// active_profile (per-profile parameters). No-op for kCustom.
void ApplyComputeTier(ComputeTier tier,
                      const ComputeTierModelAvailability& avail,
                      GruPenaltyConfig* root,
                      GruPenaltyConfig* active_profile);

// Bundled Suggest toggle (history + system dictionary + realtime conversion).
BundledSettingState GetSuggestState(const config::Config& config);
void ApplySuggestEnabled(bool enabled, config::Config* config);

// Bundled Learning toggle (Mozc history level + GRU online + Zenzai N-gram).
BundledSettingState GetLearningState(const config::Config& config,
                                     const GruPenaltyConfig& profile);
void ApplyLearningEnabled(bool enabled, config::Config* config,
                          GruPenaltyConfig* profile);

// Bundled English Auto-Fallback toggle (conversion + live conversion).
BundledSettingState GetEnglishFallbackState(const GruPenaltyConfig& root,
                                            const GruPenaltyConfig& profile);
void ApplyEnglishFallbackEnabled(bool enabled, GruPenaltyConfig* root,
                                 GruPenaltyConfig* profile);

// Parses and serializes "app1:prof1,app2:prof2" strings cleanly.
std::vector<AppProfileEntry> ParseAppProfileMap(absl::string_view map_str);
std::string SerializeAppProfileMap(const std::vector<AppProfileEntry>& entries);

// Parses and formats custom English word lists.
std::vector<std::string> ParseUserEnglishWords(absl::string_view text);
std::string FormatUserEnglishWords(const std::vector<std::string>& words);

// Initializes ConfigDialogState's working profile maps from `root`.
void LoadGruConfigIntoState(const GruPenaltyConfig& root,
                            ConfigDialogState* state);

// Builds a complete GruPenaltyConfig ready for GruConfigManager::SaveConfig().
GruPenaltyConfig FinalizeRootGruConfig(const ConfigDialogState& state);

// Returns a pointer to the currently active working profile inside `state`.
GruPenaltyConfig* MutableActiveProfile(ConfigDialogState* state);
const GruPenaltyConfig& ActiveProfile(const ConfigDialogState& state);

// Resets proto_config and Mozenz working profiles to defaults (with Tier 3
// kBalanced preset applied to the active config).
void ResetStateToDefaults(ConfigDialogState* state,
                          const ComputeTierModelAvailability& avail);

// Localized display helpers (Japanese / English).
std::string FormatProfileDisplayName(absl::string_view profile_name,
                                     bool is_ja);
std::string GetProfileDescription(absl::string_view profile_name, bool is_ja);

}  // namespace gui
}  // namespace mozc

#endif  // MOZC_GUI_CONFIG_DIALOG_SETTINGS_MODEL_H_
