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

#include "gui/config_dialog/settings_model.h"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "config/config_handler.h"
#include "config/gru_config.h"

namespace mozc {
namespace gui {
namespace {

constexpr absl::string_view kXsmallZenzaiModel = "zenz-v3.2-xsmall-Q5_K_M.gguf";
constexpr absl::string_view kSmallZenzaiModel = "zenz-v3.2-small-Q5_K_M.gguf";
constexpr absl::string_view kNewGruModel = "grumodel_new.bin";
constexpr absl::string_view kNewGruChardata = "chardata_new.bin";

constexpr std::array<ComputeTierSpec, 5> kTierSpecs = {{
    {ComputeTier::kUltraLight, "gru", "", "", "", 12, 4, 4, 120, 500},
    {ComputeTier::kLight, "auto", "zenz-v3.2-xsmall-Q5_K_M.gguf", "", "", 16, 4,
     4, 80, 350},
    {ComputeTier::kBalanced, "auto", "", "", "", 20, 6, 6, 120, 500},
    {ComputeTier::kHighQuality, "auto", "", "grumodel_new.bin",
     "chardata_new.bin", 24, 6, 6, 120, 500},
    {ComputeTier::kMaxAccuracy, "zenzai", "", "grumodel_new.bin",
     "chardata_new.bin", 28, 8, 8, 180, 800},
}};

std::string ResolveTierZenzaiModel(const ComputeTierSpec& spec,
                                   const ComputeTierModelAvailability& avail) {
  if (absl::string_view(spec.zenzai_model_filename) == kXsmallZenzaiModel &&
      avail.has_xsmall_zenzai) {
    return std::string(kXsmallZenzaiModel);
  }
  return "";
}

std::string ResolveTierGruModel(const ComputeTierSpec& spec,
                                const ComputeTierModelAvailability& avail) {
  if (absl::string_view(spec.gru_model_filename) == kNewGruModel &&
      avail.has_new_gru) {
    return std::string(kNewGruModel);
  }
  return "";
}

std::string ResolveTierGruChardata(const ComputeTierSpec& spec,
                                   const ComputeTierModelAvailability& avail) {
  if (absl::string_view(spec.gru_chardata_filename) == kNewGruChardata &&
      avail.has_new_gru) {
    return std::string(kNewGruChardata);
  }
  return "";
}

bool MatchesTierSpec(const GruPenaltyConfig& root,
                     const GruPenaltyConfig& profile,
                     const ComputeTierSpec& spec,
                     const ComputeTierModelAvailability& avail) {
  const std::string mode =
      profile.neural_engine_mode.empty() ? "auto" : profile.neural_engine_mode;
  if (mode != spec.neural_engine_mode) {
    return false;
  }
  if (root.gru_model_path != ResolveTierGruModel(spec, avail) ||
      root.gru_chardata_path != ResolveTierGruChardata(spec, avail)) {
    return false;
  }
  if (root.live_conversion_length_threshold !=
      spec.live_conversion_length_threshold) {
    return false;
  }
  if (spec.tier == ComputeTier::kUltraLight) {
    // In GRU-only mode, Zenzai model/rerank/timeout values do not apply.
    return root.zenzai_model_path.empty();
  }

  const std::string expected_zenzai = ResolveTierZenzaiModel(spec, avail);
  if (expected_zenzai.empty()) {
    if (!root.zenzai_model_path.empty() &&
        root.zenzai_model_path != kSmallZenzaiModel) {
      return false;
    }
  } else if (root.zenzai_model_path != expected_zenzai) {
    return false;
  }

  return profile.zenzai_max_rerank_candidates ==
             spec.zenzai_max_rerank_candidates &&
         profile.zenzai_max_beam_candidates ==
             spec.zenzai_max_beam_candidates &&
         root.zenzai_live_timeout_ms == spec.zenzai_live_timeout_ms &&
         root.zenzai_conversion_timeout_ms == spec.zenzai_conversion_timeout_ms;
}

bool IsUntouchedFactoryDefaultCompute(const GruPenaltyConfig& root,
                                      const GruPenaltyConfig& profile) {
  const std::string mode =
      profile.neural_engine_mode.empty() ? "auto" : profile.neural_engine_mode;
  return mode == "auto" && root.zenzai_model_path.empty() &&
         root.gru_model_path.empty() && root.gru_chardata_path.empty() &&
         root.live_conversion_length_threshold == 24 &&
         profile.zenzai_max_rerank_candidates == 6 &&
         profile.zenzai_max_beam_candidates == 6 &&
         root.zenzai_live_timeout_ms == 120 &&
         root.zenzai_conversion_timeout_ms == 500;
}

struct ProfileTextMeta {
  const char* name;
  const char* label_ja;
  const char* label_en;
  const char* desc_ja;
  const char* desc_en;
};

constexpr std::array<ProfileTextMeta, 6> kProfileMetas = {{
    {"default", "標準 (default)", "Default (default)",
     "日常的な入力全般に向いたバランスの良い標準設定",
     "Balanced settings suitable for everyday Japanese input"},
    {"business", "ビジネス (business)", "Business (business)",
     "敬語・ビジネス文書向け（絵文字を抑制・丁寧な文体）",
     "Formal writing with suppressed emojis and polite style"},
    {"coding", "コーディング (coding)", "Coding (coding)",
     "技術文書・開発向け（英単語や半角英数の自動変換を優先）",
     "Technical writing with stronger English & alphanumeric support"},
    {"casual", "日常・SNS (casual)", "Casual / SNS (casual)",
     "チャット・SNS向け（くだけた表現や絵文字・カタカナを出やすく）",
     "Casual chat & SNS with relaxed emoji and katakana handling"},
    {"creative", "創作・文芸 (creative)", "Creative (creative)",
     "小説・エッセイ向け（文脈重視の深い言い換え・文節再分割）",
     "Literary & creative text with stronger contextual scoring"},
    {"instant", "インスタント (instant)", "Instant (instant)",
     "固有名詞や新語を1回の確定で素早く記憶する即学習モード",
     "Immediate one-shot adaptation for new terms and names"},
}};

}  // namespace

ComputeTierModelAvailability DetectLocalComputeTierModelAvailability() {
  ComputeTierModelAvailability avail;
  avail.has_xsmall_zenzai =
      !config::GruConfigManager::ResolveZenzaiModelFilePath(
           std::string(kXsmallZenzaiModel))
           .empty();
  avail.has_small_zenzai =
      !config::GruConfigManager::ResolveZenzaiModelFilePath(
           std::string(kSmallZenzaiModel))
           .empty();
  avail.has_new_gru =
      !config::GruConfigManager::ResolveDataFilePath(std::string(kNewGruModel),
                                                     std::string(kNewGruModel))
           .empty() &&
      !config::GruConfigManager::ResolveDataFilePath(
           std::string(kNewGruChardata), std::string(kNewGruChardata))
           .empty();
  return avail;
}

ComputeTierSpec GetComputeTierSpec(ComputeTier tier) {
  for (const auto& spec : kTierSpecs) {
    if (spec.tier == tier) {
      return spec;
    }
  }
  return kTierSpecs[2];  // kBalanced
}

ComputeTier DetectComputeTier(const GruPenaltyConfig& root,
                              const GruPenaltyConfig& profile,
                              const ComputeTierModelAvailability& avail) {
  if (!root.enable_zenzai_rewriter || !root.enable_gru_rewriter) {
    return ComputeTier::kCustom;
  }
  for (const auto& spec : kTierSpecs) {
    if (MatchesTierSpec(root, profile, spec, avail)) {
      return spec.tier;
    }
  }
  // Treat untouched factory defaults (grumodel.bin + 24 chars) as balanced
  // Tier 3 when grumodel_new.bin is present so initial launch is never "Custom".
  if (IsUntouchedFactoryDefaultCompute(root, profile)) {
    return ComputeTier::kBalanced;
  }
  return ComputeTier::kCustom;
}

void ApplyComputeTier(ComputeTier tier,
                      const ComputeTierModelAvailability& avail,
                      GruPenaltyConfig* root,
                      GruPenaltyConfig* active_profile) {
  if (tier == ComputeTier::kCustom || root == nullptr) {
    return;
  }
  const ComputeTierSpec spec = GetComputeTierSpec(tier);
  root->enable_zenzai_rewriter = true;
  root->enable_gru_rewriter = true;
  root->zenzai_model_path = ResolveTierZenzaiModel(spec, avail);
  root->gru_model_path = ResolveTierGruModel(spec, avail);
  root->gru_chardata_path = ResolveTierGruChardata(spec, avail);
  root->live_conversion_length_threshold = spec.live_conversion_length_threshold;
  root->zenzai_live_timeout_ms = spec.zenzai_live_timeout_ms;
  root->zenzai_conversion_timeout_ms = spec.zenzai_conversion_timeout_ms;

  if (active_profile != nullptr) {
    active_profile->neural_engine_mode = spec.neural_engine_mode;
    active_profile->zenzai_max_rerank_candidates =
        spec.zenzai_max_rerank_candidates;
    active_profile->zenzai_max_beam_candidates = spec.zenzai_max_beam_candidates;
  }
}

BundledSettingState GetSuggestState(const config::Config& config) {
  const bool all_on = config.use_history_suggest() &&
                      config.use_dictionary_suggest() &&
                      config.use_realtime_conversion();
  const bool all_off = !config.use_history_suggest() &&
                       !config.use_dictionary_suggest() &&
                       !config.use_realtime_conversion();
  if (all_on) return BundledSettingState::kOn;
  if (all_off) return BundledSettingState::kOff;
  return BundledSettingState::kPartialCustom;
}

void ApplySuggestEnabled(bool enabled, config::Config* config) {
  if (config == nullptr) return;
  config->set_use_history_suggest(enabled);
  config->set_use_dictionary_suggest(enabled);
  config->set_use_realtime_conversion(enabled);
}

BundledSettingState GetLearningState(const config::Config& config,
                                     const GruPenaltyConfig& profile) {
  const bool all_on =
      config.history_learning_level() == config::Config::DEFAULT_HISTORY &&
      profile.enable_online_learning && profile.enable_zenzai_personalization;
  const bool all_off =
      config.history_learning_level() == config::Config::NO_HISTORY &&
      !profile.enable_online_learning && !profile.enable_zenzai_personalization;
  if (all_on) return BundledSettingState::kOn;
  if (all_off) return BundledSettingState::kOff;
  return BundledSettingState::kPartialCustom;
}

void ApplyLearningEnabled(bool enabled, config::Config* config,
                          GruPenaltyConfig* profile) {
  if (config != nullptr) {
    config->set_history_learning_level(enabled ? config::Config::DEFAULT_HISTORY
                                               : config::Config::NO_HISTORY);
  }
  if (profile != nullptr) {
    profile->enable_online_learning = enabled;
    profile->enable_zenzai_personalization = enabled;
  }
}

BundledSettingState GetEnglishFallbackState(const GruPenaltyConfig& root,
                                            const GruPenaltyConfig& profile) {
  const bool all_on =
      profile.enable_english_fallback && root.enable_live_conversion_english_fallback;
  const bool all_off =
      !profile.enable_english_fallback && !root.enable_live_conversion_english_fallback;
  if (all_on) return BundledSettingState::kOn;
  if (all_off) return BundledSettingState::kOff;
  return BundledSettingState::kPartialCustom;
}

void ApplyEnglishFallbackEnabled(bool enabled, GruPenaltyConfig* root,
                                 GruPenaltyConfig* profile) {
  if (root != nullptr) {
    root->enable_live_conversion_english_fallback = enabled;
  }
  if (profile != nullptr) {
    profile->enable_english_fallback = enabled;
  }
}

std::vector<AppProfileEntry> ParseAppProfileMap(absl::string_view map_str) {
  std::vector<AppProfileEntry> entries;
  for (absl::string_view raw_pair :
       absl::StrSplit(map_str, ',', absl::SkipEmpty())) {
    const std::pair<absl::string_view, absl::string_view> kv =
        absl::StrSplit(raw_pair, absl::MaxSplits(':', 1));
    const absl::string_view app = absl::StripAsciiWhitespace(kv.first);
    const absl::string_view prof = absl::StripAsciiWhitespace(kv.second);
    if (!app.empty() && !prof.empty()) {
      entries.push_back(
          {std::string(app), config::GruConfigManager::SanitizeProfileName(prof)});
    }
  }
  return entries;
}

std::string SerializeAppProfileMap(
    const std::vector<AppProfileEntry>& entries) {
  std::vector<std::string> parts;
  parts.reserve(entries.size());
  for (const auto& entry : entries) {
    std::string sanitized_app;
    sanitized_app.reserve(entry.app_name.size());
    for (char c : entry.app_name) {
      if (c != ',' && c != ':' && c != '\r' && c != '\n') {
        sanitized_app.push_back(c);
      }
    }
    const absl::string_view app = absl::StripAsciiWhitespace(sanitized_app);
    const std::string prof =
        config::GruConfigManager::SanitizeProfileName(entry.profile_name);
    if (!app.empty() && !prof.empty()) {
      parts.push_back(absl::StrCat(app, ":", prof));
    }
  }
  return absl::StrJoin(parts, ",");
}

std::vector<std::string> ParseUserEnglishWords(absl::string_view text) {
  std::vector<std::string> words;
  for (absl::string_view w : absl::StrSplit(text, absl::ByAnyChar(",\r\n;"))) {
    const absl::string_view trimmed = absl::StripAsciiWhitespace(w);
    if (!trimmed.empty()) {
      words.push_back(std::string(trimmed));
    }
  }
  return words;
}

std::string FormatUserEnglishWords(const std::vector<std::string>& words) {
  return absl::StrJoin(words, "\n");
}

void LoadGruConfigIntoState(const GruPenaltyConfig& root,
                            ConfigDialogState* state) {
  if (state == nullptr) return;
  state->root_gru_config = root;
  state->working_profiles.clear();
  state->working_deleted_profiles = root.deleted_profiles;

  state->working_profiles["default"] = root;
  state->working_profiles["default"].current_profile = "default";

  const std::vector<std::string> avail_profiles =
      config::GruConfigManager::GetAvailableProfiles(root);
  std::set<std::string> known_profiles;
  for (const auto& prof_name : avail_profiles) {
    known_profiles.insert(prof_name);
    if (prof_name != "default") {
      GruPenaltyConfig eff =
          config::GruConfigManager::GetEffectiveProfileConfig(root, prof_name);
      // Keep raw global user paths instead of profile-resolved paths so
      // saving does not freeze auto-resolved disk paths into mozenz_config.ini.
      eff.gru_user_model_path = root.gru_user_model_path;
      eff.zenzai_user_ngram_path = root.zenzai_user_ngram_path;
      state->working_profiles[prof_name] = std::move(eff);
    }
  }

  std::string active_prof =
      root.current_profile.empty() ? "default" : root.current_profile;
  if (known_profiles.find(active_prof) == known_profiles.end()) {
    active_prof = "default";
  }
  state->current_profile = active_prof;
}

GruPenaltyConfig FinalizeRootGruConfig(const ConfigDialogState& state) {
  GruPenaltyConfig cfg = state.root_gru_config;
  cfg.current_profile =
      state.current_profile.empty() ? "default" : state.current_profile;
  cfg.deleted_profiles = state.working_deleted_profiles;

  auto it_def = state.working_profiles.find("default");
  if (it_def != state.working_profiles.end()) {
    const auto& def = it_def->second;
    cfg.gru_score_weight = def.gru_score_weight;
    cfg.enable_auto_alpha = def.enable_auto_alpha;
    cfg.enable_resegmentation = def.enable_resegmentation;
    cfg.resegment_threshold = def.resegment_threshold;
    cfg.katakana_multiplier = def.katakana_multiplier;
    cfg.hiragana_multiplier = def.hiragana_multiplier;
    cfg.hiragana_length_power = def.hiragana_length_power;
    cfg.alphabet_multiplier = def.alphabet_multiplier;
    cfg.emoji_penalty = def.emoji_penalty;
    cfg.user_history_bonus = def.user_history_bonus;
    cfg.enable_english_fallback = def.enable_english_fallback;
    cfg.english_fallback_cost_threshold = def.english_fallback_cost_threshold;
    cfg.enable_english_fallback_scoring = def.enable_english_fallback_scoring;
    cfg.english_fallback_context_trigger_zenzai_lp =
        def.english_fallback_context_trigger_zenzai_lp;
    cfg.english_fallback_context_trigger_gru_lp =
        def.english_fallback_context_trigger_gru_lp;
    cfg.english_fallback_promote_margin = def.english_fallback_promote_margin;
    cfg.english_fallback_suggest_margin = def.english_fallback_suggest_margin;
    cfg.english_fallback_live_promote_margin =
        def.english_fallback_live_promote_margin;
    cfg.english_fallback_low_cost_min_word_length =
        def.english_fallback_low_cost_min_word_length;
    cfg.english_fallback_user_word_bonus = def.english_fallback_user_word_bonus;
    cfg.user_english_words = def.user_english_words;
    cfg.enable_online_learning = def.enable_online_learning;
    cfg.online_learning_mode = def.online_learning_mode;
    cfg.online_learning_rate = def.online_learning_rate;
    cfg.online_learning_weight_decay = def.online_learning_weight_decay;
    cfg.enable_instant_mode = def.enable_instant_mode;
    cfg.instant_learning_rate = def.instant_learning_rate;
    cfg.instant_max_weight_delta = def.instant_max_weight_delta;
    cfg.neural_engine_mode = def.neural_engine_mode;
    cfg.zenzai_profile = def.zenzai_profile;
    cfg.zenzai_topic = def.zenzai_topic;
    cfg.zenzai_style = def.zenzai_style;
    cfg.zenzai_preference = def.zenzai_preference;
    cfg.zenzai_score_weight = def.zenzai_score_weight;
    cfg.enable_zenzai_gru_delta = def.enable_zenzai_gru_delta;
    cfg.zenzai_gru_delta_weight = def.zenzai_gru_delta_weight;
    cfg.zenzai_max_rerank_candidates = def.zenzai_max_rerank_candidates;
    cfg.zenzai_max_beam_candidates = def.zenzai_max_beam_candidates;
    cfg.enable_zenzai_generation_fallback =
        def.enable_zenzai_generation_fallback;
    cfg.enable_zenzai_live_generation_fallback =
        def.enable_zenzai_live_generation_fallback;
    cfg.zenzai_gen_trigger_log_prob_per_char =
        def.zenzai_gen_trigger_log_prob_per_char;
    cfg.zenzai_gen_trigger_viterbi_cost = def.zenzai_gen_trigger_viterbi_cost;
    cfg.zenzai_gen_promotion_cost_penalty =
        def.zenzai_gen_promotion_cost_penalty;
    cfg.enable_zenzai_personalization = def.enable_zenzai_personalization;
    cfg.zenzai_personalization_scale = def.zenzai_personalization_scale;
    cfg.zenzai_personalization_learning_rate =
        def.zenzai_personalization_learning_rate;
    cfg.zenzai_instant_boost = def.zenzai_instant_boost;
    cfg.enable_typo_correction = def.enable_typo_correction;
    cfg.enable_live_typo_correction = def.enable_live_typo_correction;
    cfg.enable_typo_context_detection = def.enable_typo_context_detection;
    cfg.enable_typo_live_alert = def.enable_typo_live_alert;
    cfg.typo_max_edit_distance = def.typo_max_edit_distance;
    cfg.typo_edit_cost_weight = def.typo_edit_cost_weight;
    cfg.typo_trigger_viterbi_cost = def.typo_trigger_viterbi_cost;
    cfg.typo_context_trigger_log_prob_per_char =
        def.typo_context_trigger_log_prob_per_char;
    cfg.typo_auto_fix_margin = def.typo_auto_fix_margin;
    cfg.typo_alert_margin = def.typo_alert_margin;
    cfg.typo_suggest_margin = def.typo_suggest_margin;
    cfg.typo_live_budget_ms = def.typo_live_budget_ms;
    cfg.typo_max_viterbi_candidates_live = def.typo_max_viterbi_candidates_live;
    cfg.typo_max_viterbi_candidates_conv = def.typo_max_viterbi_candidates_conv;
    cfg.typo_enable_zenzai_refinement = def.typo_enable_zenzai_refinement;
    cfg.typo_keyboard_layout = def.typo_keyboard_layout;
    cfg.typo_custom_keyboard_rows = def.typo_custom_keyboard_rows;
    cfg.typo_custom_vowel_keys = def.typo_custom_vowel_keys;
    cfg.typo_custom_yoon_keys = def.typo_custom_yoon_keys;
  }

  cfg.profiles.clear();
  for (const auto& kv : state.working_profiles) {
    if (kv.first == "default") continue;
    GruPenaltyConfig prof_copy = kv.second;
    prof_copy.enable_zenzai_rewriter = cfg.enable_zenzai_rewriter;
    prof_copy.zenzai_model_path = cfg.zenzai_model_path;
    prof_copy.zenzai_prompt_version = cfg.zenzai_prompt_version;
    prof_copy.zenzai_max_left_context_chars = cfg.zenzai_max_left_context_chars;
    prof_copy.zenzai_max_right_context_chars =
        cfg.zenzai_max_right_context_chars;
    prof_copy.zenzai_threads = cfg.zenzai_threads;
    prof_copy.zenzai_gpu_layers = cfg.zenzai_gpu_layers;
    prof_copy.zenzai_live_latency_budget_ms = cfg.zenzai_live_latency_budget_ms;
    prof_copy.zenzai_live_timeout_ms = cfg.zenzai_live_timeout_ms;
    prof_copy.zenzai_conversion_timeout_ms = cfg.zenzai_conversion_timeout_ms;
    prof_copy.zenzai_live_escalation_min_chars =
        cfg.zenzai_live_escalation_min_chars;
    prof_copy.zenzai_live_low_confidence_margin =
        cfg.zenzai_live_low_confidence_margin;
    prof_copy.zenzai_user_ngram_path = cfg.zenzai_user_ngram_path;
    prof_copy.live_conversion_auto_commit_priority =
        cfg.live_conversion_auto_commit_priority;
    cfg.profiles[kv.first] = std::move(prof_copy);
  }

  return cfg;
}

GruPenaltyConfig* MutableActiveProfile(ConfigDialogState* state) {
  if (state == nullptr) return nullptr;
  const std::string prof =
      state->current_profile.empty() ? "default" : state->current_profile;
  auto it = state->working_profiles.find(prof);
  if (it != state->working_profiles.end()) {
    return &it->second;
  }
  return &state->working_profiles["default"];
}

const GruPenaltyConfig& ActiveProfile(const ConfigDialogState& state) {
  static const GruPenaltyConfig* kFallback = new GruPenaltyConfig();
  const std::string prof =
      state.current_profile.empty() ? "default" : state.current_profile;
  auto it = state.working_profiles.find(prof);
  if (it != state.working_profiles.end()) {
    return it->second;
  }
  auto it_def = state.working_profiles.find("default");
  if (it_def != state.working_profiles.end()) {
    return it_def->second;
  }
  return *kFallback;
}

void ResetStateToDefaults(ConfigDialogState* state,
                          const ComputeTierModelAvailability& avail) {
  if (state == nullptr) return;
  state->proto_config = config::ConfigHandler::DefaultConfig();
  GruPenaltyConfig default_gru;
  ApplyComputeTier(ComputeTier::kBalanced, avail, &default_gru, &default_gru);
  LoadGruConfigIntoState(default_gru, state);
}

std::string FormatProfileDisplayName(absl::string_view profile_name,
                                     bool is_ja) {
  for (const auto& meta : kProfileMetas) {
    if (profile_name == meta.name) {
      return is_ja ? meta.label_ja : meta.label_en;
    }
  }
  return std::string(profile_name);
}

std::string GetProfileDescription(absl::string_view profile_name, bool is_ja) {
  for (const auto& meta : kProfileMetas) {
    if (profile_name == meta.name) {
      return is_ja ? meta.desc_ja : meta.desc_en;
    }
  }
  return is_ja ? "ユーザー作成のカスタムプロファイル"
               : "User-defined custom profile";
}

}  // namespace gui
}  // namespace mozc
