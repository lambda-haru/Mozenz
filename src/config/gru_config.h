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

#ifndef MOZC_CONFIG_GRU_CONFIG_H_
#define MOZC_CONFIG_GRU_CONFIG_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"

namespace mozc {

namespace commands {
class Context;
}

// Computes the effective user segment history bonus scaled by usage count.
// Curve: 1 -> 0.50x, 2 -> 0.67x, 4 -> 0.83x, 8+ -> 1.00x (capped).
inline double ComputeEffectiveUserHistoryBonus(double base_bonus,
                                               uint32_t count) {
  const double b = std::max(0.0, base_bonus);
  const uint32_t c = std::max<uint32_t>(1, count);
  const double factor =
      std::min(1.0, 0.5 + 0.5 * (std::log2(static_cast<double>(c)) / 3.0));
  return b * factor;
}

struct GruPenaltyConfig {
  bool enable_gru_rewriter = true;
  bool enable_live_conversion = true;
  bool show_segment_separator_in_conversion = false;
  bool show_segment_separator_in_live_conversion = false;
  bool enable_live_conversion_prefix_freezing = true;
  bool enable_live_conversion_auto_commit = false;
  std::string live_conversion_auto_commit_priority = "gru";  // "gru", "zenzai"
  int32_t live_conversion_length_threshold = 24;
  int32_t live_conversion_excluded_hiragana_characters = 0;
  std::string gru_model_path = "";
  std::string gru_chardata_path = "";
  std::string gru_user_model_path = "";
  double gru_score_weight = 800.0;
  bool enable_auto_alpha = true;
  bool show_gru_score = false;
  double katakana_multiplier = 1.3;
  double hiragana_multiplier = 1.1;
  double hiragana_length_power = 1.0;
  double emoji_penalty = 15000.0;
  double alphabet_multiplier = 2.0;
  double user_history_bonus = 1800.0;
  bool enable_resegmentation = true;
  double resegment_threshold = 400.0;
  bool enable_online_learning = true;
  std::string online_learning_mode = "output_only";
  double online_learning_rate = 0.10;
  double online_learning_weight_decay = 0.001;
  int32_t online_learning_save_interval = 5;
  bool enable_english_fallback = true;
  double english_fallback_cost_threshold = 15000.0;
  int32_t english_fallback_min_word_length = 3;
  bool enable_live_conversion_english_fallback = true;
  bool enable_english_fallback_scoring = true;
  double english_fallback_context_trigger_zenzai_lp = -0.85;
  double english_fallback_context_trigger_gru_lp = -4.5;
  double english_fallback_promote_margin = 2.5;
  double english_fallback_suggest_margin = 0.5;
  double english_fallback_live_promote_margin = 4.5;
  int32_t english_fallback_low_cost_min_word_length = 4;
  double english_fallback_user_word_bonus = 3.0;
  std::vector<std::string> user_english_words;
  bool enable_conversion_stats = true;
  std::string conversion_stats_path = "";
  bool enable_conversion_history_log = false;

  // Shift key temporary ASCII mode immediate Japanese return
  bool enable_shift_immediate_japanese_return = true;

  // Profile configuration
  std::string current_profile = "default";
  bool enable_app_profile_switching = true;
  bool enable_window_profile_memory = true;
  std::string app_profile_map = "code:coding,cursor:coding,slack:business,discord:casual";
  bool show_profile_in_mode_indicator = true;

  // Instant adaptation mode configuration
  bool enable_instant_mode = false;
  double instant_learning_rate = 0.80;
  double instant_max_weight_delta = 2.0;

  // Zenzai neural kana-kanji engine & Adaptive Router configuration
  std::string neural_engine_mode = "auto";  // "auto", "zenzai", "gru"
  bool enable_zenzai_rewriter = true;
  std::string zenzai_model_path = "";
  std::string zenzai_prompt_version = "v3";  // "v1", "v2", "v3"
  std::string zenzai_profile = "";
  std::string zenzai_topic = "";
  std::string zenzai_style = "";
  std::string zenzai_preference = "";
  int32_t zenzai_max_left_context_chars = 64;
  int32_t zenzai_max_right_context_chars = 32;
  int32_t zenzai_threads = 0;      // 0 = auto
  int32_t zenzai_gpu_layers = -1;  // -1 = auto
  int32_t zenzai_live_latency_budget_ms = 35;
  int32_t zenzai_live_timeout_ms = 120;
  int32_t zenzai_conversion_timeout_ms = 500;
  int32_t zenzai_live_escalation_min_chars = 4;
  double zenzai_live_low_confidence_margin = 250.0;
  double zenzai_score_weight = 1200.0;
  bool enable_zenzai_gru_delta = true;
  double zenzai_gru_delta_weight = 400.0;
  int32_t zenzai_max_rerank_candidates = 6;
  int32_t zenzai_max_beam_candidates = 6;
  bool enable_zenzai_generation_fallback = true;
  bool enable_zenzai_live_generation_fallback = true;
  double zenzai_gen_trigger_log_prob_per_char = -0.55;
  int32_t zenzai_gen_trigger_viterbi_cost = 9000;
  double zenzai_gen_promotion_cost_penalty = 1000.0;
  bool enable_zenzai_personalization = true;
  double zenzai_personalization_scale = 2.0;
  double zenzai_personalization_learning_rate = 1.0;
  double zenzai_instant_boost = 4.0;
  std::string zenzai_user_ngram_path = "";

  // Romaji typo detection and correction configuration
  bool enable_typo_correction = true;
  bool enable_live_typo_correction = true;
  bool enable_typo_context_detection = false;
  bool enable_typo_live_alert = true;
  int32_t typo_max_edit_distance = 2;
  double typo_edit_cost_weight = 2400.0;
  int32_t typo_trigger_viterbi_cost = 5000;
  double typo_context_trigger_log_prob_per_char = -3.4;
  double typo_auto_fix_margin = 1800.0;
  double typo_alert_margin = 600.0;
  double typo_suggest_margin = 1500.0;
  int32_t typo_live_budget_ms = 5;
  int32_t typo_max_viterbi_candidates_live = 4;
  int32_t typo_max_viterbi_candidates_conv = 8;
  bool typo_enable_zenzai_refinement = true;
  // Stage 1: Physical keyboard layout used for key adjacency distances
  // ("qwerty", "dvorak", "colemak", "onishi", or "custom").
  std::string typo_keyboard_layout = "qwerty";
  // 3-row key specification for "custom" physical layout, separated by '|' or
  // newlines (e.g. "qwertyuiop|asdfghjkl;|zxcvbnm,./").
  std::string typo_custom_keyboard_rows = "";
  // Stage 2: Optional manual overrides for custom romaji table key roles.
  // Empty string means auto-detect from the active composer::Table.
  std::string typo_custom_vowel_keys = "";
  std::string typo_custom_yoon_keys = "";

  // Profile overrides: profile_name -> profile_specific_config
  std::map<std::string, GruPenaltyConfig> profiles;

  // Profiles explicitly deleted by the user (prevents built-in presets from re-appearing)
  std::set<std::string> deleted_profiles;
};

using GruConfig = GruPenaltyConfig;

namespace config {

struct GruAlphaState {
  double alpha_base = 800.0;
  double anchor_alpha = 800.0;
  uint64_t update_count = 0;
  std::string last_updated;
};

struct ModeIndicatorProfileInfo {
  std::string active_profile = "default";
  bool show_profile_in_mode_indicator = true;
};

struct InlineCommandResult {
  bool handled = false;
  bool config_saved = false;
  std::string active_profile;
};

inline constexpr absl::string_view kWindowProfileResetCommand =
    "Mozenz: このウィンドウのプロファイル記憶を解除";

class GruConfigManager {
 public:
  // Resolves a data file path (e.g. "grumodel.bin", "chardata.bin").
  static std::string ResolveDataFilePath(const std::string& user_specified,
                                         const std::string& default_filename);

  // Resolves the Zenzai GGUF model path (defaults to zenz-v3.2-small-Q5_K_M.gguf
  // with fallback to zenz-v3.2-xsmall-Q5_K_M.gguf).
  // In Bazel/gtest environments (TEST_TMPDIR), returns empty when `user_specified`
  // is empty so unrelated tests do not auto-load external GGUF files.
  static std::string ResolveZenzaiModelFilePath(
      const std::string& user_specified = "");

  // Resolves the path to zenzai_user_ngram[_<profile>].bin.
  static std::string ResolveProfileZenzaiNgramFilePath(
      const std::string& profile_name,
      const std::string& user_specified = "");

  // Returns the preferred default path for a data file in the user profile.
  static std::string GetDefaultDataFilePath(const std::string& filename);

  // Resolves the path to mozenz_config.ini.
  // When `allow_in_test` is false (default) and `user_specified` is empty,
  // returns empty string if running inside a Bazel/gtest environment (TEST_TMPDIR).
  static std::string ResolveConfigFilePath(
      const std::string& user_specified = "",
      bool allow_in_test = false);

  // Resolves the path to grumodel_user.bin.
  static std::string ResolveUserModelFilePath(
      const std::string& user_specified = "");

  // Resolves the path to grumodel_user_<profile>.bin for a specific profile.
  // If profile_name is empty or "default", returns ResolveUserModelFilePath(user_specified).
  static std::string ResolveProfileUserModelFilePath(
      const std::string& profile_name,
      const std::string& user_specified = "");

  // Resolves the path to gru_alpha_<profile>.json for a specific profile.
  static std::string ResolveProfileAlphaStateFilePath(
      const std::string& profile_name,
      const std::string& explicit_dir = "");

  // Clamps adaptive alpha_base to the scale-invariant relative bounds
  // [0.25 * anchor_alpha, 2.5 * anchor_alpha] when anchor_alpha > 0.
  static double ClampAutoAlphaBase(double alpha_base, double anchor_alpha);

  // Loads per-profile adaptive alpha state (resetting to anchor_alpha if missing
  // or if anchor_alpha no longer matches the configured gru_score_weight).
  static GruAlphaState LoadAlphaState(const std::string& profile_name,
                                      double anchor_alpha,
                                      const std::string& explicit_path = "");

  // Saves per-profile adaptive alpha state atomically.
  static bool SaveAlphaState(const std::string& profile_name,
                             const GruAlphaState& state,
                             const std::string& explicit_path = "");

  // Removes persisted adaptive alpha state for `profile_name`.
  static bool ResetAlphaState(const std::string& profile_name,
                              const std::string& explicit_path = "");

  // Sanitizes a profile name into a safe filename token (alphanumeric, '_', '-').
  // Returns "default" if empty or invalid.
  static std::string SanitizeProfileName(absl::string_view profile_name);

  // Resolves a ConfigFileStream URI (e.g. "user://segment.db", "user://boundary.db",
  // "user://.history.db") to a profile-specific file path.
  // For "default" profile, returns ConfigFileStream::GetFileName(base_uri).
  // For other profiles, appends "_<profile>" before ".db".
  static std::string ResolveProfileHistoryFileName(
      absl::string_view base_uri,
      absl::string_view profile_name);

  // Resolves the currently active profile name by checking mozenz_config.ini
  // (with 1-second throttled mtime hot-reload) and applying app-based automatic
  // profile switching when `context` provides an application name.
  static std::string ResolveEffectiveActiveProfile(
      const commands::Context* context = nullptr,
      const std::string& explicit_config_path = "");

  // Resolves both the effective active profile and whether the mode indicator
  // should include the profile name.
  static ModeIndicatorProfileInfo ResolveModeIndicatorProfileInfo(
      const commands::Context* context = nullptr,
      const std::string& explicit_config_path = "",
      bool force_mtime_check = false);

  // Formats a mode indicator label (e.g. "あ" -> "あ [coding]").
  // Returns `mode_label` unchanged when `is_direct` is true,
  // `show_profile_in_indicator` is false, or `active_profile` is empty.
  static std::string FormatModeIndicatorLabel(
      absl::string_view mode_label,
      bool is_direct,
      absl::string_view active_profile,
      bool show_profile_in_indicator);

  // Extracts an application name from an executable path
  // (e.g. "C:\\Program Files\\Microsoft VS Code\\Code.exe" -> "Code").
  static std::string ExtractAppNameFromExecutablePath(
      absl::string_view exe_path);

  // Forces the next call to ResolveEffectiveActiveProfile / GetCachedRootConfig
  // and fast query helpers to re-read mozenz_config.ini.
  static void InvalidateConfigCache();

  // Returns a 1-second throttled cached root GruPenaltyConfig snapshot
  // (bypassing the throttle in test environments for immediate test visibility).
  static GruPenaltyConfig GetCachedRootConfig(
      const std::string& explicit_config_path = "",
      bool force_mtime_check = false);

  // Returns built-in default profile configs for presets (business, coding, casual, creative, instant).
  static std::map<std::string, GruPenaltyConfig> GetBuiltinDefaultProfiles(
      const GruPenaltyConfig& base_config = GruPenaltyConfig());

  // Returns an ordered list of available profile names ("default" first, followed by
  // active built-in presets and user-defined profiles, excluding deleted_profiles).
  static std::vector<std::string> GetAvailableProfiles(
      const GruPenaltyConfig& config);

  // Adds a profile (or restores a deleted preset) to `config->profiles`.
  // Returns false if `profile_name` is empty or resolves to "default".
  static bool AddProfile(
      GruPenaltyConfig* config,
      absl::string_view profile_name,
      const GruPenaltyConfig* base_profile = nullptr);

  // Deletes a profile (anything other than "default") from `config`, recording it
  // in `config->deleted_profiles`, resetting `current_profile` to "default" if needed,
  // cleaning up `app_profile_map` entries pointing to it, and optionally removing
  // its dedicated user model / history DB files.
  // Returns false if `profile_name` is empty or resolves to "default".
  static bool DeleteProfile(
      GruPenaltyConfig* config,
      absl::string_view profile_name,
      bool remove_data_files = false);

  // Resolves effective configuration for a given profile by applying profile overrides on top of base_config.
  static GruPenaltyConfig GetEffectiveProfileConfig(
      const GruPenaltyConfig& root_config,
      const std::string& profile_name);

  // Matches active application name against app_profile_map and returns target profile name (or empty if no match).
  static std::string DetectProfileFromApplication(
      const std::string& app_name,
      const GruPenaltyConfig& config);

  // Resolves the effective active profile name given |root_config| and |context|
  // (accounting for app-based auto-switching when enabled and deleted profiles).
  static std::string ResolveActiveProfileForContext(
      const GruPenaltyConfig& root_config,
      const commands::Context* context = nullptr);

  // Sets |enable_instant_mode| on |active_profile| (or root config when empty
  // or "default") so saving and reloading preserves the setting for that profile.
  static void SetInstantModeEnabled(GruPenaltyConfig* config,
                                    absl::string_view active_profile,
                                    bool enabled);

  // Returns true if |name| refers to a Wayland/XWayland compositor or IM portal
  // proxy rather than a real user application.
  static bool IsCompositorOrProxyAppName(absl::string_view name);

  // Resolves the current application name from Context, env vars, or active window.
  static std::string GetCurrentApplicationName(
      const commands::Context* context = nullptr);

  // Resolves the platform window identifier from Context (`window_id` or
  // `experimental_features` `"win:..."`).
  static std::string GetCurrentWindowId(
      const commands::Context* context = nullptr);

  // Per-window in-memory profile override store (thread-safe, LRU-bounded).
  static std::string GetWindowProfileOverride(absl::string_view window_id);
  static void SetWindowProfileOverride(absl::string_view window_id,
                                       absl::string_view profile_name);
  static bool ClearWindowProfileOverride(absl::string_view window_id);
  static void ClearWindowProfileOverridesByPrefix(absl::string_view prefix);
  static void ClearAllWindowProfileOverrides();

  // Processes window-lifecycle hints carried in Context (e.g.
  // `experimental_features` `"close_window:<id>"`).
  static void ProcessContextNotifications(const commands::Context* context);

  // Executes a Mozenz / legacy MoGRU inline command candidate
  // ("プロファイル切替", "記憶解除", "現在のアプリ登録", "インスタント速習モード",
  // "エンジン切替") consistently across EngineConverter, GruRewriter, and ZenzaiRewriter.
  static InlineCommandResult ExecuteInlineCommandCandidate(
      absl::string_view candidate_value,
      const commands::Context* context,
      const std::string& explicit_config_path = "",
      GruPenaltyConfig* out_root_config = nullptr);

  // Adds or updates an app-to-profile mapping in config->app_profile_map,
  // enabling app profile switching.
  static void AddOrUpdateAppProfileMapping(
      GruPenaltyConfig* config,
      absl::string_view app_name,
      absl::string_view profile_name);

  // Returns the modification timestamp of `path` (or 0 if missing).
  static int64_t GetFileMtime(const std::string& path);

  // Ensures mozenz_config.ini exists at `path` and upgrades/appends missing keys.
  static void EnsureConfigFileExists(const std::string& path);

  // Parses mozenz_config.ini at `path`, using `base_config` for unspecified keys.
  static GruPenaltyConfig ParseConfigFile(
      const std::string& path,
      const GruPenaltyConfig& base_config = GruPenaltyConfig());

  // Applies MOZC_GRU_* environment variable overrides.
  static void ApplyEnvOverrides(GruPenaltyConfig* config);

  // Formats `config` into a complete mozenz_config.ini string with comments.
  static std::string FormatConfigIni(const GruPenaltyConfig& config);

  // Loads GruPenaltyConfig from disk (creating mozenz_config.ini if needed).
  static GruPenaltyConfig LoadConfig(
      const std::string& explicit_path = "",
      const GruPenaltyConfig& base_config = GruPenaltyConfig());

  // Saves `config` to mozenz_config.ini and synchronizes any secondary profile
  // copies if present.
  static bool SaveConfig(const GruPenaltyConfig& config,
                         const std::string& explicit_path = "");

  // Fast (1-second throttled mtime check) query for whether live conversion is
  // enabled in mozenz_config.ini.
  static bool IsLiveConversionEnabled(
      bool flag_default,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether segment separator
  // in conversion is enabled in mozenz_config.ini.
  static bool IsShowSegmentSeparatorInConversionEnabled(
      bool flag_default = false,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether segment separator
  // in live conversion is enabled in mozenz_config.ini.
  static bool IsShowSegmentSeparatorInLiveConversionEnabled(
      bool flag_default = false,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether live conversion prefix
  // freezing is enabled in mozenz_config.ini.
  static bool IsLiveConversionPrefixFreezingEnabled(
      bool flag_default = true,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether live conversion auto
  // commit is enabled in mozenz_config.ini.
  static bool IsLiveConversionAutoCommitEnabled(
      bool flag_default = false,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for live conversion length threshold
  // in mozenz_config.ini.
  static int32_t GetLiveConversionLengthThreshold(
      int32_t flag_default = 24,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for excluded trailing hiragana
  // character count in live conversion in mozenz_config.ini.
  static int32_t GetLiveConversionExcludedHiraganaCharacters(
      int32_t flag_default = 0,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether conversion stats
  // recording is enabled in mozenz_config.ini.
  static bool IsConversionStatsEnabled(
      bool flag_default = true,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether live-conversion
  // typo alert highlighting is enabled in mozenz_config.ini.
  static bool IsTypoLiveAlertEnabled(
      bool flag_default = true,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for custom conversion stats path
  // in mozenz_config.ini.
  static std::string GetConversionStatsPath(
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether conversion history
  // TSV logging is enabled in mozenz_config.ini.
  static bool IsConversionHistoryLogEnabled(
      bool flag_default = false,
      const std::string& explicit_config_path = "");

  // Fast (1-second throttled mtime check) query for whether releasing Shift
  // immediately restores the original (Japanese) input mode on non-uppercase
  // ASCII, symbols, and space.
  static bool IsShiftImmediateJapaneseReturnEnabled(
      bool flag_default = true,
      const std::string& explicit_config_path = "");
};

}  // namespace config
}  // namespace mozc

#endif  // MOZC_CONFIG_GRU_CONFIG_H_
