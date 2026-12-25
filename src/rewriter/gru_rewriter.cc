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

#include "rewriter/gru_rewriter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "base/util.h"
#include "base/vlog.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/converter_util.h"
#include "converter/immutable_converter_interface.h"
#include "gru_scorer/charindex.hh"
#include "gru_scorer/gru_model.hh"
#include "protocol/config.pb.h"
#include "rewriter/english_fallback_rewriter.h"

ABSL_FLAG(bool, enable_gru_rewriter, false, "Enable GRU neural LM rewriter.");
ABSL_FLAG(bool, enable_gru_resegmentation, true,
          "Enable GRU-based segment boundary resegmentation.");
ABSL_FLAG(bool, enable_gru_online_learning, true,
          "Enable in-process online learning from committed user history.");
ABSL_FLAG(int32_t, gru_resegment_cost_threshold, 400,
          "Minimum cost improvement required to trigger resegmentation.");
ABSL_FLAG(bool, show_gru_score, false,
          "Show GRU score in candidate description.");
ABSL_FLAG(double, gru_score_weight, 800.0,
          "Weight for GRU score combining with Viterbi cost.");
ABSL_FLAG(bool, enable_gru_auto_alpha, true,
          "Enable hybrid online + context-aware automatic alpha adjustment.");
ABSL_FLAG(double, gru_katakana_multiplier, 1.3,
          "Score multiplier for all-katakana candidates (>= 1.0 penalizes).");
ABSL_FLAG(double, gru_hiragana_multiplier, 1.1,
          "Score multiplier for all-hiragana candidates (>= 1.0 penalizes).");
ABSL_FLAG(double, gru_hiragana_length_power, 1.0,
          "Exponent for hiragana length penalty scaling.");
ABSL_FLAG(std::string, gru_model_path, "",
          "Path to GRU model file. If empty, uses default path.");
ABSL_FLAG(std::string, gru_user_model_path, "",
          "Path to user-adapted GRU model file. If empty, uses ~/.config/mozenz/grumodel_user.bin");
ABSL_FLAG(std::string, gru_chardata_path, "",
          "Path to CharIndex data file. If empty, uses default path.");
ABSL_FLAG(std::string, gru_config_path, "",
          "Path to mozenz_config.ini. If empty, uses ~/.config/mozenz/mozenz_config.ini");

namespace mozc {
namespace {

constexpr size_t kMaxCandidateEvaluation = 10;
constexpr size_t kBeamSize = 8;
constexpr size_t kMaxCandidatesPerSegmentForBeam = 5;
constexpr int32_t kMaxCostDiff = 4000;

enum class PenaltyType { NONE, KATAKANA, HIRAGANA, EMOJI };

struct PenaltyResult {
  double penalty = 0.0;
  PenaltyType type = PenaltyType::NONE;
};

bool ContainsEmoji(absl::string_view str) {
  for (ConstChar32Iterator iter(str); !iter.Done(); iter.Next()) {
    if (charindex::IsEmojiCodePoint(iter.Get())) return true;
  }
  return false;
}

bool IsCandidateEmoji(const Segment::Candidate& cand) {
  if (cand.category == converter::Candidate::SYMBOL) return true;
  if (absl::StrContains(cand.description, "絵文字")) return true;
  return ContainsEmoji(cand.value);
}

bool SafeFileExists(const std::string& path) {
  if (path.empty()) return false;
  std::error_code ec;
  return std::filesystem::exists(path, ec) && !ec;
}

bool IsSymbolSegment(const Segment& seg) {
  return !Util::ContainsScriptType(seg.key(), Util::HIRAGANA);
}

bool IsAlphabetText(absl::string_view text) {
  return Util::ContainsScriptType(text, Util::ALPHABET);
}

bool IsAlphabetCandidate(const Segment::Candidate& cand) {
  return IsAlphabetText(cand.value);
}

bool IsNumericSeparator(char32_t cp) {
  return cp == U',' || cp == U'.' || cp == U'，' || cp == U'．';
}

bool IsPureNumberText(absl::string_view text) {
  if (text.empty()) {
    return false;
  }
  bool has_digit = false;
  bool prev_was_separator = false;
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (Util::GetScriptType(cp) == Util::NUMBER) {
      has_digit = true;
      prev_was_separator = false;
    } else if (IsNumericSeparator(cp)) {
      // Separators (',' / '.' / '，' / '．') are only allowed between digits.
      if (!has_digit || prev_was_separator) {
        return false;
      }
      prev_was_separator = true;
    } else {
      return false;
    }
  }
  return has_digit && !prev_was_separator;
}

bool IsAlphanumericPenaltyTargetText(absl::string_view text) {
  return IsAlphabetText(text) || IsPureNumberText(text);
}

bool IsEnglishFallbackSegment(const Segment& seg) {
  return seg.candidates_size() > 0 &&
         (seg.candidate(0).attributes &
          converter::Attribute::DISABLE_RESCORING) != 0 &&
         IsAlphabetCandidate(seg.candidate(0));
}

bool ShouldBypassSegment(const Segment& seg) {
  return seg.segment_type() == Segment::FIXED_VALUE ||
         IsSymbolSegment(seg) || IsEnglishFallbackSegment(seg);
}

bool IsKatakanaText(absl::string_view text) {
  return !text.empty() && Util::IsScriptType(text, Util::KATAKANA);
}

bool IsHiraganaText(absl::string_view text) {
  return !text.empty() && Util::IsScriptType(text, Util::HIRAGANA);
}

PenaltyResult CalculatePenalty(const Segment::Candidate& cand,
                               bool is_emoji,
                               const GruPenaltyConfig& config) {
  if (is_emoji) {
    return {config.emoji_penalty, PenaltyType::EMOJI};
  }
  return {0.0, PenaltyType::NONE};
}

double ComputeScriptMultiplierImpl(absl::string_view text,
                                   const GruPenaltyConfig& config) {
  if (text.empty()) {
    return 1.0;
  }
  if (IsAlphanumericPenaltyTargetText(text)) {
    return config.alphabet_multiplier;
  }
  if (IsKatakanaText(text)) {
    return config.katakana_multiplier;
  }
  if (IsHiraganaText(text)) {
    const size_t char_len = Util::CharsLen(text);
    if (char_len > 1) {
      const double excess = static_cast<double>(char_len - 1);
      const double scale =
          (config.hiragana_length_power == 1.0)
              ? excess
              : (config.hiragana_length_power == 0.0)
                    ? 1.0
                    : std::pow(excess, config.hiragana_length_power);
      return 1.0 + (config.hiragana_multiplier - 1.0) * scale;
    }
  }
  return 1.0;
}

float ScoreCandidateWithContext(const gruscorer::GruModel& model,
                                const charindex::CharIndex& indexer,
                                const Segment::Candidate& cand,
                                const gruscorer::GruContext& context,
                                const GruPenaltyConfig& config,
                                gruscorer::GruContext* out_next_ctx = nullptr) {
  const float score = model.ScoreStringWithContext(
      indexer, cand.value, context, /*normalize=*/true, out_next_ctx);
  return score * static_cast<float>(
                     ComputeScriptMultiplierImpl(cand.value, config));
}

std::string GetHistoryPrefix(const ConversionRequest* request,
                             const Segments& segments) {
  if (segments.history_segments_size() > 0) {
    return segments.history_value();
  }
  if (request != nullptr && request->context().has_preceding_text()) {
    return request->GetSurroundingContext().first;
  }
  return std::string(segments.preceding_text());
}

constexpr size_t kMaxPrefixChars = 32;

std::string TruncatePrefixTail(std::string full) {
  const size_t prefix_chars = Util::CharsLen(full);
  if (prefix_chars > kMaxPrefixChars) {
    return std::string(Util::Utf8SubString(
        full, prefix_chars - kMaxPrefixChars, kMaxPrefixChars));
  }
  return full;
}

gruscorer::GruContext ComputePrefixContext(
    const gruscorer::GruModel& model,
    const charindex::CharIndex& indexer,
    const std::string& hist_prefix,
    const std::string& current_prefix) {
  std::string full = TruncatePrefixTail(hist_prefix + current_prefix);
  if (full.empty()) {
    return gruscorer::GruContext();
  }
  return model.ComputeContext(indexer, full);
}

struct CandidateScore {
  const Segment::Candidate* cand_ptr = nullptr;
  int32_t viterbi_cost = 0;
  double combined_cost = 0.0;
  float gru_score = 0.0f;
  PenaltyType penalty_type = PenaltyType::NONE;
  double penalty_val = 0.0;
  bool has_user_history = false;
  double history_bonus = 0.0;
  uint32_t user_history_count = 0;
  bool within_cost_diff = true;
  bool is_best = false;
};

bool HasUserSegmentHistoryAttr(const Segment::Candidate& cand) {
  return (cand.attributes &
          converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0;
}

double GetUserHistoryBonus(const GruPenaltyConfig& config,
                           const Segment::Candidate& cand) {
  return ComputeEffectiveUserHistoryBonus(config.user_history_bonus,
                                          cand.user_history_count);
}

size_t ComputeEffectivePrefixChars(const std::string& hist_prefix,
                                   const std::string& current_prefix) {
  return std::min(kMaxPrefixChars,
                  Util::CharsLen(hist_prefix) + Util::CharsLen(current_prefix));
}

double ComputeDynamicAlpha(double alpha_base,
                           size_t prefix_char_len,
                           const std::vector<CandidateScore>& candidates,
                           size_t max_stat_cands,
                           bool enable_auto_alpha) {
  if (!enable_auto_alpha || !std::isfinite(alpha_base) || alpha_base <= 0.0) {
    return alpha_base;
  }

  const size_t clipped_ctx = std::min(prefix_char_len, kMaxPrefixChars);
  const double ctx_ratio = std::min(1.0, static_cast<double>(clipped_ctx) / 16.0);
  const double delta_ctx = -0.15 + 0.30 * ctx_ratio;

  double min_mozc_cost = std::numeric_limits<double>::infinity();
  double second_mozc_cost = std::numeric_limits<double>::infinity();
  double max_gru_score = -std::numeric_limits<double>::infinity();
  double second_gru_score = -std::numeric_limits<double>::infinity();
  double max_non_emoji_gru = -std::numeric_limits<double>::infinity();
  double second_non_emoji_gru = -std::numeric_limits<double>::infinity();
  size_t valid_count = 0;
  size_t valid_non_emoji_count = 0;

  const size_t limit = std::min(candidates.size(), max_stat_cands);
  for (size_t i = 0; i < limit; ++i) {
    const CandidateScore& c = candidates[i];
    if (!c.within_cost_diff) continue;
    ++valid_count;

    const double mozc_cost = static_cast<double>(c.viterbi_cost) + c.penalty_val;
    if (mozc_cost < min_mozc_cost) {
      second_mozc_cost = min_mozc_cost;
      min_mozc_cost = mozc_cost;
    } else if (mozc_cost < second_mozc_cost) {
      second_mozc_cost = mozc_cost;
    }

    const double gs = static_cast<double>(c.gru_score);
    if (gs > max_gru_score) {
      second_gru_score = max_gru_score;
      max_gru_score = gs;
    } else if (gs > second_gru_score) {
      second_gru_score = gs;
    }

    if (c.penalty_type != PenaltyType::EMOJI) {
      ++valid_non_emoji_count;
      if (gs > max_non_emoji_gru) {
        second_non_emoji_gru = max_non_emoji_gru;
        max_non_emoji_gru = gs;
      } else if (gs > second_non_emoji_gru) {
        second_non_emoji_gru = gs;
      }
    }
  }

  double delta_vit = 0.0;
  double delta_gru = 0.0;
  if (valid_count >= 2 && std::isfinite(second_mozc_cost)) {
    const double gap_vit = std::max(0.0, second_mozc_cost - min_mozc_cost);
    if (gap_vit <= 1000.0) {
      delta_vit = 0.25 * (1.0 - gap_vit / 1000.0);
    } else {
      delta_vit = -0.25 * std::min(1.0, (gap_vit - 1000.0) / 1500.0);
    }
  }

  const double ref_max_gs =
      (valid_non_emoji_count >= 2) ? max_non_emoji_gru : max_gru_score;
  const double ref_second_gs =
      (valid_non_emoji_count >= 2) ? second_non_emoji_gru : second_gru_score;
  const size_t ref_count =
      (valid_non_emoji_count >= 2) ? valid_non_emoji_count : valid_count;

  if (ref_count >= 2 && std::isfinite(ref_max_gs) &&
      std::isfinite(ref_second_gs)) {
    const double spread = std::max(0.0, ref_max_gs - ref_second_gs);
    double spread_term = 0.0;
    if (spread < 0.15) {
      spread_term = -0.10 * (1.0 - spread / 0.15);
    } else if (spread > 0.40) {
      spread_term = 0.20 * std::min(1.0, (spread - 0.40) / 1.20);
    }
    double oov_damp = 0.0;
    if (ref_max_gs < -6.0) {
      oov_damp = -0.25 * std::min(1.0, (-6.0 - ref_max_gs) / 4.0);
    }
    delta_gru = std::clamp(spread_term + oov_damp, -0.30, 0.20);
  } else if (valid_count == 1 && std::isfinite(max_gru_score) &&
             max_gru_score < -6.0) {
    delta_gru = -0.25 * std::min(1.0, (-6.0 - max_gru_score) / 4.0);
  }

  const double mult = std::clamp(1.0 + delta_ctx + delta_vit + delta_gru, 0.5, 1.5);
  return alpha_base * mult;
}

int32_t ComputeSegmentMinCost(const Segment& seg,
                              size_t max_eval = kMaxCandidateEvaluation) {
  if (seg.candidates_size() == 0) {
    return 0;
  }
  const size_t limit = std::min(seg.candidates_size(), max_eval);
  int32_t min_cost = seg.candidate(0).cost;
  for (size_t i = 1; i < limit; ++i) {
    min_cost = std::min(min_cost, seg.candidate(i).cost);
  }
  return min_cost;
}

bool IsCandidateWithinCostDiff(const Segment::Candidate& cand,
                               int32_t ref_min_cost) {
  if (HasUserSegmentHistoryAttr(cand)) {
    return true;
  }
  return cand.cost <= ref_min_cost + kMaxCostDiff;
}

bool CompareCandidateScores(const CandidateScore& a,
                            const CandidateScore& b) {
  if (a.within_cost_diff != b.within_cost_diff) {
    return a.within_cost_diff;
  }
  return a.combined_cost < b.combined_cost;
}

std::vector<CandidateScore> EvaluateSegmentCandidates(
    const gruscorer::GruModel& model,
    const charindex::CharIndex& indexer,
    const Segment& seg,
    const gruscorer::GruContext& context,
    size_t prefix_char_len,
    size_t max_eval,
    size_t max_stat_cands,
    int32_t ref_min_cost,
    const GruPenaltyConfig& penalty_config,
    double alpha_base,
    bool enable_auto_alpha,
    double* out_alpha_eff,
    std::vector<gruscorer::GruContext>* out_next_contexts = nullptr) {
  const size_t num_eval = std::min(seg.candidates_size(), max_eval);
  std::vector<CandidateScore> scored;
  scored.reserve(num_eval);
  if (out_next_contexts != nullptr) {
    out_next_contexts->clear();
    out_next_contexts->resize(num_eval);
  }

  for (size_t i = 0; i < num_eval; ++i) {
    const auto& cand = seg.candidate(i);
    const bool is_emoji = IsCandidateEmoji(cand);
    gruscorer::GruContext* next_ctx_ptr =
        (out_next_contexts != nullptr) ? &(*out_next_contexts)[i] : nullptr;
    const float gru_score = ScoreCandidateWithContext(
        model, indexer, cand, context, penalty_config, next_ctx_ptr);
    const PenaltyResult penalty_res =
        CalculatePenalty(cand, is_emoji, penalty_config);
    const bool has_hist = HasUserSegmentHistoryAttr(cand);
    const bool within = IsCandidateWithinCostDiff(cand, ref_min_cost);

    CandidateScore cs;
    cs.cand_ptr = &cand;
    cs.viterbi_cost = cand.cost;
    cs.gru_score = gru_score;
    cs.penalty_type = penalty_res.type;
    cs.penalty_val = penalty_res.penalty;
    cs.has_user_history = has_hist;
    cs.user_history_count =
        has_hist ? std::max<uint32_t>(1, cand.user_history_count) : 0;
    cs.history_bonus =
        has_hist ? GetUserHistoryBonus(penalty_config, cand) : 0.0;
    cs.within_cost_diff = within;
    scored.push_back(cs);
  }

  const double alpha_eff = ComputeDynamicAlpha(
      alpha_base, prefix_char_len, scored, max_stat_cands, enable_auto_alpha);
  if (out_alpha_eff != nullptr) {
    *out_alpha_eff = alpha_eff;
  }

  for (auto& cs : scored) {
    cs.combined_cost = static_cast<double>(cs.viterbi_cost) -
                       (alpha_eff * cs.gru_score) + cs.penalty_val -
                       cs.history_bonus;
  }
  return scored;
}

void UpdateCandidateDescription(Segment::Candidate* cand,
                                float gru_score,
                                double combined_cost,
                                double effective_alpha,
                                PenaltyType penalty_type,
                                double penalty_val,
                                bool within_cost_diff,
                                bool is_promoted,
                                bool has_user_history = false,
                                double history_bonus = 0.0,
                                uint32_t user_history_count = 0) {
  std::string penalty_tag;
  if (penalty_type == PenaltyType::KATAKANA && penalty_val > 0.0) {
    penalty_tag = absl::StrFormat("[K+%.0f]", penalty_val);
  } else if (penalty_type == PenaltyType::HIRAGANA && penalty_val > 0.0) {
    penalty_tag = absl::StrFormat("[H+%.0f]", penalty_val);
  }
  std::string hist_tag;
  if (has_user_history) {
    const uint32_t disp_count = std::max<uint32_t>(1, user_history_count);
    hist_tag =
        (history_bonus > 0.0)
            ? absl::StrFormat("[HIST-%.0f(x%u)]", history_bonus, disp_count)
            : absl::StrFormat("[HIST(x%u)]", disp_count);
  }

  std::string tag = (penalty_type == PenaltyType::EMOJI)
      ? absl::StrFormat("GRU:EMOJI%s[E:%.0f]", hist_tag, combined_cost)
      : absl::StrFormat("GRU:%.2f%s%s[E:%.0f][α:%.0f]", gru_score, penalty_tag,
                        hist_tag, combined_cost, effective_alpha);
  if (!within_cost_diff) {
    tag += "[CUT]";
  }
  if (is_promoted) {
    tag += "*";
  }
  const size_t pos = cand->description.find("GRU:");
  if (pos != std::string::npos) {
    const size_t end_pos = cand->description.find(' ', pos);
    if (end_pos != std::string::npos) {
      cand->description.replace(pos, end_pos - pos, tag);
    } else {
      cand->description.replace(pos, std::string::npos, tag);
    }
  } else {
    if (cand->description.empty()) {
      cand->description = std::move(tag);
    } else {
      cand->description = absl::StrCat(cand->description, " ", tag);
    }
  }
}

// Sorts evaluated candidates of `seg` by within_cost_diff and combined_cost.
// Ensures that the candidate marked with is_best (if any) is placed at index 0.
bool SortSegmentCandidates(Segment* seg,
                           std::vector<CandidateScore> scored,
                           double effective_alpha,
                           bool show_score) {
  if (scored.empty()) return false;

  const Segment::Candidate* original_top = &seg->candidate(0);

  // Sort by within_cost_diff (valid first), then combined_cost ascending.
  // If is_best is true for one candidate, ensure it sorts first.
  std::stable_sort(scored.begin(), scored.end(),
                   [](const CandidateScore& a, const CandidateScore& b) {
                     if (a.is_best != b.is_best) {
                       return a.is_best;
                     }
                     return CompareCandidateScores(a, b);
                   });

  // Reorder candidates in seg using move_candidate
  bool modified = false;
  for (size_t target_idx = 0; target_idx < scored.size(); ++target_idx) {
    const Segment::Candidate* target_ptr = scored[target_idx].cand_ptr;
    for (size_t cur_idx = target_idx; cur_idx < seg->candidates_size(); ++cur_idx) {
      if (&seg->candidate(cur_idx) == target_ptr) {
        if (cur_idx != target_idx) {
          seg->move_candidate(cur_idx, target_idx);
          modified = true;
        }
        break;
      }
    }
  }

  // Update descriptions and attribute for the top candidate
  for (size_t i = 0; i < scored.size(); ++i) {
    auto* cand = seg->mutable_candidate(i);
    const bool is_promoted = (i == 0 && cand != original_top);
    if (show_score) {
      UpdateCandidateDescription(cand, scored[i].gru_score, scored[i].combined_cost,
                                 effective_alpha, scored[i].penalty_type,
                                 scored[i].penalty_val, scored[i].within_cost_diff,
                                 is_promoted, scored[i].has_user_history,
                                 scored[i].history_bonus,
                                 scored[i].user_history_count);
    }
  }

  if (&seg->candidate(0) != original_top) {
    seg->mutable_candidate(0)->attributes |= converter::Attribute::CONTEXT_SENSITIVE;
  }

  return modified;
}

}  // namespace

GruRewriter::GruRewriter(const ImmutableConverterInterface* immutable_converter)
    : immutable_converter_(immutable_converter),
      typo_corrector_(
          std::make_unique<TypoCorrector>(nullptr, immutable_converter)) {}
GruRewriter::~GruRewriter() {
  Sync();
}

void GruRewriter::RefreshConfigLocked(const commands::Context* context) const {
  const absl::Time now = absl::Now();
  const bool should_check =
      !config_loaded_ || (now - last_config_check_time_) >= absl::Seconds(1);

  if (should_check) {
    last_config_check_time_ = now;
    if (config_file_path_.empty()) {
      config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
          absl::GetFlag(FLAGS_gru_config_path), /*allow_in_test=*/false);
      config::GruConfigManager::EnsureConfigFileExists(config_file_path_);
    }

    const int64_t current_mtime =
        config::GruConfigManager::GetFileMtime(config_file_path_);

    if (!config_loaded_ || current_mtime != last_config_mtime_) {
      config_loaded_ = true;
      last_config_mtime_ = current_mtime;
      GruPenaltyConfig base;
      base.enable_gru_rewriter = absl::GetFlag(FLAGS_enable_gru_rewriter);
      base.gru_model_path = absl::GetFlag(FLAGS_gru_model_path);
      base.gru_chardata_path = absl::GetFlag(FLAGS_gru_chardata_path);
      base.gru_user_model_path = absl::GetFlag(FLAGS_gru_user_model_path);
      base.gru_score_weight = absl::GetFlag(FLAGS_gru_score_weight);
      base.enable_auto_alpha = absl::GetFlag(FLAGS_enable_gru_auto_alpha);
      base.show_gru_score = absl::GetFlag(FLAGS_show_gru_score);
      base.katakana_multiplier = absl::GetFlag(FLAGS_gru_katakana_multiplier);
      base.hiragana_multiplier = absl::GetFlag(FLAGS_gru_hiragana_multiplier);
      base.hiragana_length_power =
          absl::GetFlag(FLAGS_gru_hiragana_length_power);
      base.enable_resegmentation =
          absl::GetFlag(FLAGS_enable_gru_resegmentation);
      base.resegment_threshold =
          static_cast<double>(absl::GetFlag(FLAGS_gru_resegment_cost_threshold));
      base.enable_online_learning =
          absl::GetFlag(FLAGS_enable_gru_online_learning);

      GruPenaltyConfig root_config;
      if (SafeFileExists(config_file_path_)) {
        root_config = config::GruConfigManager::ParseConfigFile(
            config_file_path_, base);
      } else {
        root_config = base;
      }
      config::GruConfigManager::ApplyEnvOverrides(&root_config);
      root_penalty_config_ = root_config;

      const std::string root_default = root_config.current_profile.empty()
                                           ? "default"
                                           : root_config.current_profile;
      std::string target_profile;
      if (context != nullptr) {
        target_profile =
            config::GruConfigManager::ResolveActiveProfileForContext(
                root_config, context);
      } else if (root_default != last_root_default_profile_) {
        target_profile = root_default;
      } else {
        target_profile = active_profile_.empty() ? root_default : active_profile_;
      }
      last_root_default_profile_ = root_default;
      SwitchProfileLocked(target_profile, root_config);

      LOG(INFO) << "GruRewriter: Hot-reloaded configuration from "
                << config_file_path_ << ": profile=" << active_profile_
                << ", enable_gru_rewriter=" << penalty_config_.enable_gru_rewriter
                << ", enable_live_conversion=" << penalty_config_.enable_live_conversion
                << ", gru_score_weight=" << penalty_config_.gru_score_weight
                << ", enable_auto_alpha=" << penalty_config_.enable_auto_alpha
                << ", alpha_base=" << alpha_base_
                << ", show_gru_score=" << penalty_config_.show_gru_score
                << ", katakana_multiplier=" << penalty_config_.katakana_multiplier
                << ", hiragana_multiplier=" << penalty_config_.hiragana_multiplier
                << ", alphabet_multiplier=" << penalty_config_.alphabet_multiplier
                << ", emoji_penalty=" << penalty_config_.emoji_penalty
                << ", enable_instant_mode=" << penalty_config_.enable_instant_mode
                << ", instant_learning_rate=" << penalty_config_.instant_learning_rate;
    } else {
      CheckAlphaStateFileExternalChangeLocked();
      // Throttled check (1s) for external deletion of the user weights file.
      if (model_ && model_->is_loaded() && loaded_has_user_model_ &&
          !user_model_path_.empty() && !SafeFileExists(user_model_path_)) {
        model_->ResetToBaseWeights();
        ++weights_epoch_;
        unsaved_updates_count_ = 0;
        loaded_has_user_model_ = false;
        last_weight_revert_id_ = 0;
        last_commit_trained_weights_ = false;
        LOG(INFO) << "GruRewriter: Reset weights to base model after user model removal.";
      }
    }
  }

  if (context != nullptr) {
    CheckAndApplyAppProfileLocked(context);
  }
}

GruPenaltyConfig GruRewriter::GetPenaltyConfig() const {
  absl::MutexLock l(mutex_);
  RefreshConfigLocked(nullptr);
  return penalty_config_;
}

double GruRewriter::GetEffectiveBaseAlphaLocked(
    const GruPenaltyConfig& config) const {
  if (!absl::GetFlag(FLAGS_enable_gru_auto_alpha) ||
      !config.enable_auto_alpha ||
      config.gru_score_weight <= 0.0) {
    return config.gru_score_weight;
  }
  return alpha_base_;
}

void GruRewriter::SyncAlphaStateOnProfileLocked(
    bool profile_or_path_changed) const {
  const double anchor = penalty_config_.gru_score_weight;
  const std::string target_alpha_path =
      config::GruConfigManager::ResolveProfileAlphaStateFilePath(active_profile_);

  if (profile_or_path_changed || alpha_state_path_ != target_alpha_path) {
    alpha_state_path_ = target_alpha_path;
    has_alpha_revert_snapshot_ = false;
    if (anchor > 0.0 && !alpha_state_path_.empty()) {
      const config::GruAlphaState state =
          config::GruConfigManager::LoadAlphaState(
              active_profile_, anchor, alpha_state_path_);
      alpha_base_ = state.alpha_base;
      alpha_anchor_ = anchor;
      alpha_update_count_ = state.update_count;
      const int64_t disk_mtime =
          config::GruConfigManager::GetFileMtime(alpha_state_path_);
      if (disk_mtime != 0 && state.update_count == 0) {
        config::GruConfigManager::ResetAlphaState(active_profile_,
                                                  alpha_state_path_);
        last_alpha_mtime_ = 0;
        loaded_has_alpha_state_ = false;
      } else {
        last_alpha_mtime_ = disk_mtime;
        loaded_has_alpha_state_ = (disk_mtime != 0 && state.update_count > 0);
      }
    } else {
      alpha_base_ = anchor;
      alpha_anchor_ = anchor;
      alpha_update_count_ = 0;
      last_alpha_mtime_ = 0;
      loaded_has_alpha_state_ = false;
    }
    return;
  }

  if (std::abs(alpha_anchor_ - anchor) > 1e-4) {
    alpha_base_ = anchor;
    alpha_anchor_ = anchor;
    alpha_update_count_ = 0;
    has_alpha_revert_snapshot_ = false;
    loaded_has_alpha_state_ = false;
    last_alpha_mtime_ = 0;
    if (!alpha_state_path_.empty()) {
      config::GruConfigManager::ResetAlphaState(active_profile_,
                                                alpha_state_path_);
    }
  }
}

void GruRewriter::CheckAlphaStateFileExternalChangeLocked() const {
  if (alpha_state_path_.empty()) {
    return;
  }
  const int64_t cur_mtime =
      config::GruConfigManager::GetFileMtime(alpha_state_path_);
  if (loaded_has_alpha_state_ && cur_mtime == 0) {
    alpha_base_ = penalty_config_.gru_score_weight;
    alpha_anchor_ = penalty_config_.gru_score_weight;
    alpha_update_count_ = 0;
    has_alpha_revert_snapshot_ = false;
    loaded_has_alpha_state_ = false;
    last_alpha_mtime_ = 0;
  } else if (cur_mtime != 0 && cur_mtime != last_alpha_mtime_) {
    const config::GruAlphaState state =
        config::GruConfigManager::LoadAlphaState(
            active_profile_, penalty_config_.gru_score_weight, alpha_state_path_);
    alpha_base_ = state.alpha_base;
    alpha_anchor_ = state.anchor_alpha;
    alpha_update_count_ = state.update_count;
    has_alpha_revert_snapshot_ = false;
    loaded_has_alpha_state_ = (state.update_count > 0);
    last_alpha_mtime_ = cur_mtime;
  }
}

bool GruRewriter::PrepareRuntimeTuning(const commands::Context* context,
                                       GruPenaltyConfig* out_config,
                                       double* out_alpha_base,
                                       bool* out_enable_auto_alpha) const {
  absl::MutexLock l(mutex_);
  RefreshConfigLocked(context);
  if (!penalty_config_.enable_gru_rewriter) {
    return false;
  }
  if (!EnsureInitializedLocked()) {
    return false;
  }
  if (out_config != nullptr) {
    *out_config = penalty_config_;
  }
  if (out_alpha_base != nullptr) {
    *out_alpha_base = GetEffectiveBaseAlphaLocked(penalty_config_);
  }
  if (out_enable_auto_alpha != nullptr) {
    *out_enable_auto_alpha = absl::GetFlag(FLAGS_enable_gru_auto_alpha) &&
                             penalty_config_.enable_auto_alpha &&
                             penalty_config_.gru_score_weight > 0.0;
  }
  return true;
}

void GruRewriter::CheckAndApplyAppProfileLocked(
    const commands::Context* context) const {
  const bool has_window_id =
      root_penalty_config_.enable_window_profile_memory &&
      !config::GruConfigManager::GetCurrentWindowId(context).empty();
  const std::string app_name =
      config::GruConfigManager::GetCurrentApplicationName(context);
  if (!has_window_id &&
      (!root_penalty_config_.enable_app_profile_switching ||
       app_name.empty())) {
    return;
  }
  const std::string final_profile =
      config::GruConfigManager::ResolveActiveProfileForContext(
          root_penalty_config_, context);
  if (final_profile != active_profile_) {
    SwitchProfileLocked(final_profile, root_penalty_config_);
  }
}

bool GruRewriter::SwitchProfileLocked(
    const std::string& new_profile,
    const GruPenaltyConfig& root_config) const {
  const std::string effective_profile =
      new_profile.empty() ? "default" : new_profile;

  penalty_config_ = config::GruConfigManager::GetEffectiveProfileConfig(
      root_config, effective_profile);
  // Keep profiles map only in root_penalty_config_ to avoid deep recursive
  // copies on every penalty_config_ snapshot.
  penalty_config_.profiles.clear();

  const std::string target_user_model_path =
      !penalty_config_.gru_user_model_path.empty()
          ? penalty_config_.gru_user_model_path
          : config::GruConfigManager::ResolveProfileUserModelFilePath(
                effective_profile, root_config.gru_user_model_path);

  bool profile_or_path_changed = false;
  if (active_profile_ != effective_profile || user_model_path_ != target_user_model_path) {
    if (model_ && unsaved_updates_count_ > 0 && !user_model_path_.empty()) {
      model_->SaveModel(user_model_path_);
      unsaved_updates_count_ = 0;
    }

    active_profile_ = effective_profile;
    user_model_path_ = target_user_model_path;
    profile_or_path_changed = true;

    if (model_ && model_->is_loaded()) {
      const bool user_model_exists = SafeFileExists(user_model_path_);
      const bool swapped = model_->SwapUserWeights(user_model_path_);
      loaded_has_user_model_ = user_model_exists && swapped;
      ++weights_epoch_;
      last_weight_revert_id_ = 0;
      last_alpha_revert_id_ = 0;
      last_commit_trained_weights_ = false;
      LOG(INFO) << "GruRewriter: Swapped active profile to '" << active_profile_
                << "' with user model " << user_model_path_;
    }
  }
  SyncAlphaStateOnProfileLocked(profile_or_path_changed);
  return true;
}

bool GruRewriter::EnsureInitialized() const {
  absl::MutexLock l(mutex_);
  return EnsureInitializedLocked();
}

bool GruRewriter::EnsureInitializedLocked() const {
  const std::string configured_chardata =
      !penalty_config_.gru_chardata_path.empty()
          ? penalty_config_.gru_chardata_path
          : absl::GetFlag(FLAGS_gru_chardata_path);
  const std::string configured_model =
      !penalty_config_.gru_model_path.empty()
          ? penalty_config_.gru_model_path
          : absl::GetFlag(FLAGS_gru_model_path);
  const std::string configured_user_model =
      !penalty_config_.gru_user_model_path.empty()
          ? penalty_config_.gru_user_model_path
          : absl::GetFlag(FLAGS_gru_user_model_path);

  const bool inputs_unchanged =
      is_initialized_ &&
      last_cfg_chardata_ == configured_chardata &&
      last_cfg_model_ == configured_model &&
      last_cfg_user_model_ == configured_user_model &&
      last_cfg_profile_ == active_profile_;
  if (inputs_unchanged) {
    if (model_ && model_->is_loaded() && indexer_) {
      return true;
    }
    if (init_failed_) {
      return false;
    }
  }

  last_cfg_chardata_ = configured_chardata;
  last_cfg_model_ = configured_model;
  last_cfg_user_model_ = configured_user_model;
  last_cfg_profile_ = active_profile_;

  const std::string chardata_path =
      config::GruConfigManager::ResolveDataFilePath(
          configured_chardata, "chardata.bin");
  const std::string model_path =
      config::GruConfigManager::ResolveDataFilePath(
          configured_model, "grumodel.bin");
  const std::string user_model_path =
      !penalty_config_.gru_user_model_path.empty()
          ? penalty_config_.gru_user_model_path
          : config::GruConfigManager::ResolveProfileUserModelFilePath(
                active_profile_, configured_user_model);

  if (is_initialized_ && model_ && model_->is_loaded() && indexer_ &&
      loaded_chardata_path_ == chardata_path &&
      loaded_model_path_ == model_path) {
    init_failed_ = false;
    if (user_model_path_ != user_model_path) {
      if (unsaved_updates_count_ > 0 && !user_model_path_.empty()) {
        model_->SaveModel(user_model_path_);
        unsaved_updates_count_ = 0;
      }
      user_model_path_ = user_model_path;
      const bool user_model_exists = SafeFileExists(user_model_path_);
      const bool swapped = model_->SwapUserWeights(user_model_path_);
      loaded_has_user_model_ = user_model_exists && swapped;
      ++weights_epoch_;
      last_weight_revert_id_ = 0;
      last_commit_trained_weights_ = false;
      LOG(INFO) << "GruRewriter: Swapped user model to " << user_model_path;
    }
    return true;
  }

  is_initialized_ = true;
  init_failed_ = true;
  loaded_chardata_path_ = chardata_path;
  loaded_model_path_ = model_path;
  user_model_path_ = user_model_path;
  unsaved_updates_count_ = 0;
  last_weight_revert_id_ = 0;
  last_alpha_revert_id_ = 0;
  last_commit_trained_weights_ = false;
  loaded_has_user_model_ = false;
  model_.reset();
  indexer_.reset();

  if (chardata_path.empty()) {
    MOZC_VLOG(1) << "GruRewriter: chardata.bin not found.";
    return false;
  }

  if (model_path.empty()) {
    MOZC_VLOG(1) << "GruRewriter: grumodel.bin not found. GruRewriter disabled.";
    return false;
  }

  auto indexer = std::make_unique<charindex::CharIndex>();
  if (!indexer->LoadFile(chardata_path)) {
    LOG(WARNING) << "GruRewriter: Failed to load chardata: " << chardata_path;
    return false;
  }

  auto model = std::make_unique<gruscorer::GruModel>();
  if (!model->LoadModel(model_path)) {
    LOG(WARNING) << "GruRewriter: Failed to load model: " << model_path;
    return false;
  }

  if (SafeFileExists(user_model_path_)) {
    if (model->LoadUserWeights(user_model_path_)) {
      loaded_has_user_model_ = true;
      LOG(INFO) << "GruRewriter: Loaded user-adapted GRU weights from " << user_model_path_;
    } else {
      LOG(WARNING) << "GruRewriter: Ignored incompatible or corrupted user model at "
                   << user_model_path_;
    }
  }

  model_ = std::move(model);
  indexer_ = std::move(indexer);
  init_failed_ = false;
  ++weights_epoch_;
  LOG(INFO) << "GruRewriter: Successfully loaded GRU model from " << model_path;
  return true;
}

bool GruRewriter::Reload() {
  if (typo_corrector_) {
    typo_corrector_->InvalidateCache();
  }
  {
    absl::MutexLock bl(beam_mutex_);
    last_beam_keys_.clear();
    last_beam_paths_.clear();
    last_beam_start_seg_idx_ = 0;
  }
  SetLastConfidenceMargin(0.0f);

  absl::MutexLock l(mutex_);
  if (unsaved_updates_count_ > 0 && model_ && model_->is_loaded() &&
      !user_model_path_.empty()) {
    if (model_->SaveModel(user_model_path_)) {
      unsaved_updates_count_ = 0;
      loaded_has_user_model_ = true;
    }
  }
  is_initialized_ = false;
  init_failed_ = false;
  config_loaded_ = false;
  loaded_chardata_path_.clear();
  loaded_model_path_.clear();
  user_model_path_.clear();
  last_cfg_chardata_.clear();
  last_cfg_model_.clear();
  last_cfg_user_model_.clear();
  last_cfg_profile_.clear();
  config_file_path_.clear();
  alpha_state_path_.clear();
  last_config_mtime_ = 0;
  last_alpha_mtime_ = 0;
  last_config_check_time_ = absl::InfinitePast();
  last_weight_revert_id_ = 0;
  last_alpha_revert_id_ = 0;
  last_commit_trained_weights_ = false;
  unsaved_updates_count_ = 0;
  loaded_has_user_model_ = false;
  loaded_has_alpha_state_ = false;
  has_alpha_revert_snapshot_ = false;
  model_.reset();
  indexer_.reset();
  ++weights_epoch_;
  RefreshConfigLocked(nullptr);
  return EnsureInitializedLocked();
}

bool GruRewriter::UpdateAlphaOnFinishLocked(
    const Segments& segments,
    const std::string& hist_prefix,
    const GruPenaltyConfig& penalty_config) const {
  if (!model_ || !model_->is_loaded() || !indexer_) {
    return false;
  }
  const double anchor_alpha = penalty_config.gru_score_weight;
  if (!std::isfinite(anchor_alpha) || anchor_alpha <= 0.0) {
    return false;
  }

  prev_alpha_base_ = alpha_base_;
  prev_alpha_update_count_ = alpha_update_count_;
  has_alpha_revert_snapshot_ = false;

  const size_t start_seg_idx = segments.history_segments_size();
  const size_t num_total = segments.segments_size();
  const size_t num_target =
      (num_total > start_seg_idx) ? (num_total - start_seg_idx) : 0;
  const size_t stat_limit =
      (num_target > 1) ? kMaxCandidatesPerSegmentForBeam : kMaxCandidateEvaluation;

  std::string accum_text;
  double total_delta = 0.0;
  bool any_signal = false;

  for (size_t i = start_seg_idx; i < num_total;) {
    const Segment& seg = segments.segment(i);
    const size_t step =
        seg.candidates_size() > 0
            ? std::max<size_t>(
                  1, seg.candidate(0).effective_converted_segment_count())
            : 1;
    if (seg.candidates_size() == 0 || seg.segment_type() != Segment::FIXED_VALUE) {
      i += std::min(step, num_total - i);
      continue;
    }
    const Segment::Candidate& chosen = seg.candidate(0);
    const std::string chosen_val = chosen.value;

    const bool skip_seg =
        IsSymbolSegment(seg) || IsEnglishFallbackSegment(seg) ||
        seg.candidates_size() <= 1 ||
        ((chosen.attributes & (converter::Attribute::NO_HISTORY_LEARNING |
                               converter::Attribute::COMMAND_CANDIDATE)) != 0);
    if (skip_seg) {
      accum_text.append(chosen_val);
      i += std::min(step, num_total - i);
      continue;
    }

    const size_t num_eval = std::min(seg.candidates_size(), kMaxCandidateEvaluation);
    const int32_t min_cost = ComputeSegmentMinCost(seg, num_eval);
    if (chosen.cost > min_cost + kMaxCostDiff) {
      accum_text.append(chosen_val);
      i += std::min(step, num_total - i);
      continue;
    }

    const gruscorer::GruContext seg_ctx =
        ComputePrefixContext(*model_, *indexer_, hist_prefix, accum_text);
    const size_t prefix_len = ComputeEffectivePrefixChars(hist_prefix, accum_text);

    double alpha_eff = alpha_base_;
    std::vector<CandidateScore> scored = EvaluateSegmentCandidates(
        *model_, *indexer_, seg, seg_ctx, prefix_len, num_eval, stat_limit,
        min_cost, penalty_config, alpha_base_, /*enable_auto_alpha=*/true,
        &alpha_eff);

    size_t best_rival_idx = 0;
    bool found_rival = false;
    for (size_t j = 1; j < scored.size(); ++j) {
      if (!scored[j].within_cost_diff) {
        continue;
      }
      if (!found_rival || scored[j].combined_cost < scored[best_rival_idx].combined_cost) {
        best_rival_idx = j;
        found_rival = true;
      }
    }

    if (!found_rival) {
      accum_text.append(chosen_val);
      i += std::min(step, num_total - i);
      continue;
    }

    const CandidateScore& c_star = scored[0];
    const CandidateScore& c_rival = scored[best_rival_idx];
    const double m = alpha_eff / alpha_base_;
    const double margin_cur = c_rival.combined_cost - c_star.combined_cost;
    const double delta_s =
        static_cast<double>(c_star.gru_score) - static_cast<double>(c_rival.gru_score);

    const bool was_reranked =
        (chosen.attributes & converter::Attribute::RERANKED) != 0;
    constexpr double kErrTargetMargin = 200.0;
    constexpr double kPosTargetMargin = 200.0;
    constexpr double kErrStepRate = 0.50;
    constexpr double kPosStepRate = 0.20;
    constexpr double kPaReg = 0.25;

    if (was_reranked || margin_cur < 0.0) {
      const double loss = std::max(0.0, kErrTargetMargin - margin_cur);
      if (loss > 0.0 && std::abs(delta_s) > 1e-4) {
        const double eff_ds = m * delta_s;
        total_delta += kErrStepRate * (loss * eff_ds) / (eff_ds * eff_ds + kPaReg);
        any_signal = true;
      }
    } else {
      const double mozc_cost_star =
          static_cast<double>(c_star.viterbi_cost) + c_star.penalty_val;
      const double mozc_cost_rival =
          static_cast<double>(c_rival.viterbi_cost) + c_rival.penalty_val;
      const bool gru_overruled_viterbi =
          (mozc_cost_star > mozc_cost_rival) && (delta_s > 1e-4);
      if (gru_overruled_viterbi && margin_cur < kPosTargetMargin) {
        const double loss = kPosTargetMargin - margin_cur;
        const double eff_ds = m * delta_s;
        total_delta += kPosStepRate * (loss * eff_ds) / (eff_ds * eff_ds + kPaReg);
        any_signal = true;
      }
    }

    accum_text.append(chosen_val);
    i += std::min(step, num_total - i);
  }

  if (!any_signal) {
    return false;
  }

  constexpr double kAnchorPullRate = 0.005;
  total_delta -= kAnchorPullRate * (alpha_base_ - anchor_alpha);

  const double max_step = 0.04 * anchor_alpha;
  total_delta = std::clamp(total_delta, -max_step, max_step);

  alpha_base_ = config::GruConfigManager::ClampAutoAlphaBase(
      alpha_base_ + total_delta, anchor_alpha);
  alpha_anchor_ = anchor_alpha;
  ++alpha_update_count_;
  has_alpha_revert_snapshot_ = true;

  if (!alpha_state_path_.empty()) {
    config::GruAlphaState state;
    state.alpha_base = alpha_base_;
    state.anchor_alpha = alpha_anchor_;
    state.update_count = alpha_update_count_;
    if (config::GruConfigManager::SaveAlphaState(
            active_profile_, state, alpha_state_path_)) {
      loaded_has_alpha_state_ = true;
      last_alpha_mtime_ =
          config::GruConfigManager::GetFileMtime(alpha_state_path_);
    }
  }
  return true;
}

void GruRewriter::Finish(const ConversionRequest& request,
                         const Segments& segments) {
  if (!absl::GetFlag(FLAGS_enable_gru_rewriter)) {
    return;
  }

  bool gru_enabled = false;
  {
    absl::MutexLock l(mutex_);
    RefreshConfigLocked(&request.context());
    gru_enabled = penalty_config_.enable_gru_rewriter;
  }
  if (!gru_enabled) {
    return;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  // Check for Mozenz inline command candidate selection (only for normal explicit conversions)
  if (!is_live_conversion) {
    for (size_t i = 0; i < segments.segments_size(); ++i) {
      const Segment& seg = segments.segment(i);
      if (seg.candidates_size() > 0 && seg.segment_type() == Segment::FIXED_VALUE) {
        const std::string& val = seg.candidate(0).value;
        if (!absl::StartsWith(val, "Mozenz:")) {
          continue;
        }
        absl::MutexLock l(mutex_);
        if (config_file_path_.empty()) {
          config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
              "", /*allow_in_test=*/true);
        }
        GruPenaltyConfig root_config;
        const config::InlineCommandResult cmd_res =
            config::GruConfigManager::ExecuteInlineCommandCandidate(
                val, &request.context(), config_file_path_, &root_config);
        if (cmd_res.handled) {
          root_penalty_config_ = root_config;
          if (cmd_res.config_saved) {
            last_config_mtime_ =
                config::GruConfigManager::GetFileMtime(config_file_path_);
          }
          SwitchProfileLocked(cmd_res.active_profile, root_config);
          return;
        }
      }
    }
  }

  if (request.incognito_mode()) {
    return;
  }

  if (typo_corrector_) {
    typo_corrector_->OnFinish(segments);
  }

  if (request.config().history_learning_level() != config::Config::DEFAULT_HISTORY) {
    return;
  }

  std::string committed_text;
  const size_t start_seg_idx = segments.history_segments_size();
  for (size_t i = start_seg_idx; i < segments.segments_size();) {
    const Segment& seg = segments.segment(i);
    const size_t step =
        seg.candidates_size() > 0
            ? std::max<size_t>(
                  1, seg.candidate(0).effective_converted_segment_count())
            : 1;
    if (seg.candidates_size() <= 0 ||
        seg.segment_type() != Segment::FIXED_VALUE) {
      i += std::min(step, segments.segments_size() - i);
      continue;
    }
    const Segment::Candidate& cand = seg.candidate(0);
    const bool is_typo_corr =
        (cand.attributes & converter::Attribute::TYPING_CORRECTION) != 0;
    const bool is_english_fb =
        (cand.attributes & converter::Attribute::ENGLISH) != 0;
    if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0 ||
        (!is_typo_corr && !is_english_fb &&
         (cand.attributes & converter::Attribute::NO_HISTORY_LEARNING) != 0)) {
      return;
    }
    committed_text.append(cand.value);
    i += std::min(step, segments.segments_size() - i);
  }

  if (committed_text.empty()) {
    return;
  }

  if (!Util::ContainsScriptType(committed_text, Util::HIRAGANA) &&
      !Util::ContainsScriptType(committed_text, Util::KATAKANA) &&
      !Util::ContainsScriptType(committed_text, Util::KANJI)) {
    return;
  }

  const std::string hist_prefix = GetHistoryPrefix(&request, segments);

  absl::MutexLock l(mutex_);
  RefreshConfigLocked(&request.context());
  const GruPenaltyConfig effective_config = penalty_config_;

  const bool eff_run_auto_alpha =
      absl::GetFlag(FLAGS_enable_gru_auto_alpha) &&
      effective_config.enable_auto_alpha &&
      !effective_config.enable_instant_mode &&
      effective_config.gru_score_weight > 0.0;
  const double effective_lr = effective_config.enable_instant_mode
                                  ? effective_config.instant_learning_rate
                                  : effective_config.online_learning_rate;
  const bool eff_run_weight_learning =
      absl::GetFlag(FLAGS_enable_gru_online_learning) &&
      effective_config.enable_online_learning &&
      effective_lr > 0.0;

  if (!eff_run_weight_learning && !eff_run_auto_alpha) {
    return;
  }
  if (!EnsureInitializedLocked() || !model_ || !model_->is_loaded() ||
      !indexer_) {
    return;
  }

  // Clear previous commit's revert flags so Revert() cannot roll back state
  // from an unrelated earlier commit.
  has_alpha_revert_snapshot_ = false;
  last_commit_trained_weights_ = false;

  // Evaluate candidate scores with pre-update model weights before online training.
  bool alpha_updated = false;
  if (eff_run_auto_alpha) {
    alpha_updated = UpdateAlphaOnFinishLocked(segments, hist_prefix, effective_config);
  }

  if (eff_run_weight_learning) {
    const gruscorer::GruContext init_ctx =
        ComputePrefixContext(*model_, *indexer_, hist_prefix, "");

    gruscorer::TrainConfig train_cfg;
    if (effective_config.enable_instant_mode) {
      train_cfg.instant_mode = true;
      train_cfg.mode = gruscorer::TrainMode::kOutputOnly;
      train_cfg.learning_rate = static_cast<float>(effective_config.instant_learning_rate);
      train_cfg.max_weight_delta = static_cast<float>(effective_config.instant_max_weight_delta);
      train_cfg.max_grad_norm = std::max(1.0f, train_cfg.learning_rate * 2.0f);
      train_cfg.weight_decay = static_cast<float>(effective_config.online_learning_weight_decay);
    } else {
      train_cfg.instant_mode = false;
      if (effective_config.online_learning_mode == "full" ||
          effective_config.online_learning_mode == "full_bptt") {
        train_cfg.mode = gruscorer::TrainMode::kFullBptt;
      } else {
        train_cfg.mode = gruscorer::TrainMode::kOutputOnly;
      }
      train_cfg.learning_rate =
          static_cast<float>(effective_config.online_learning_rate);
      train_cfg.weight_decay =
          static_cast<float>(effective_config.online_learning_weight_decay);
      train_cfg.max_grad_norm = 1.0f;
      train_cfg.max_weight_delta = 0.0f;
    }

    model_->TrainOnStringWithContext(*indexer_, committed_text, init_ctx, train_cfg);
    ++weights_epoch_;
    ++unsaved_updates_count_;
    last_commit_trained_weights_ = true;
    last_weight_revert_id_ = segments.revert_id();

    const bool should_save_immediately = effective_config.enable_instant_mode;
    if ((should_save_immediately ||
         (effective_config.online_learning_save_interval > 0 &&
          unsaved_updates_count_ >= effective_config.online_learning_save_interval)) &&
        !user_model_path_.empty()) {
      if (model_->SaveModel(user_model_path_)) {
        unsaved_updates_count_ = 0;
        loaded_has_user_model_ = true;
      }
    }
  }

  if (alpha_updated) {
    last_alpha_revert_id_ = segments.revert_id();
  }

  if (alpha_updated || eff_run_weight_learning) {
    if (typo_corrector_) {
      typo_corrector_->InvalidateCache();
    }
  }
}

void GruRewriter::Revert(const Segments& segments) {
  if (typo_corrector_) {
    typo_corrector_->OnRevert(segments);
    typo_corrector_->InvalidateCache();
  }
  absl::MutexLock l(mutex_);
  const uint64_t rid = segments.revert_id();

  const bool weight_id_matches =
      last_commit_trained_weights_ &&
      (rid == 0 || rid == last_weight_revert_id_);
  if (weight_id_matches && model_ && model_->is_loaded() &&
      model_->has_revert_snapshot()) {
    if (model_->RevertLastTrainStep()) {
      ++weights_epoch_;
      last_commit_trained_weights_ = false;
      last_weight_revert_id_ = 0;
      if (unsaved_updates_count_ > 0) {
        --unsaved_updates_count_;
      } else if (SafeFileExists(user_model_path_)) {
        model_->SaveModel(user_model_path_);
      }
    }
  }

  const bool alpha_id_matches =
      has_alpha_revert_snapshot_ &&
      (rid == 0 || rid == last_alpha_revert_id_);
  if (alpha_id_matches) {
    alpha_base_ = prev_alpha_base_;
    alpha_update_count_ = prev_alpha_update_count_;
    has_alpha_revert_snapshot_ = false;
    last_alpha_revert_id_ = 0;
    if (!alpha_state_path_.empty()) {
      if (alpha_update_count_ == 0) {
        config::GruConfigManager::ResetAlphaState(active_profile_,
                                                  alpha_state_path_);
        loaded_has_alpha_state_ = false;
        last_alpha_mtime_ = 0;
      } else {
        config::GruAlphaState state;
        state.alpha_base = alpha_base_;
        state.anchor_alpha = alpha_anchor_;
        state.update_count = alpha_update_count_;
        if (config::GruConfigManager::SaveAlphaState(
                active_profile_, state, alpha_state_path_)) {
          last_alpha_mtime_ =
              config::GruConfigManager::GetFileMtime(alpha_state_path_);
        }
      }
    }
  }
}

bool GruRewriter::Sync() {
  absl::MutexLock l(mutex_);
  if (unsaved_updates_count_ > 0 && model_ && model_->is_loaded() &&
      !user_model_path_.empty()) {
    if (model_->SaveModel(user_model_path_)) {
      unsaved_updates_count_ = 0;
      loaded_has_user_model_ = true;
    } else {
      return false;
    }
  }
  return true;
}

void GruRewriter::Clear() {
  if (typo_corrector_) {
    typo_corrector_->ClearSessionState();
  }
  {
    absl::MutexLock bl(beam_mutex_);
    last_beam_keys_.clear();
    last_beam_paths_.clear();
    last_beam_start_seg_idx_ = 0;
  }
  SetLastConfidenceMargin(0.0f);

  absl::MutexLock l(mutex_);
  if (model_ && model_->is_loaded()) {
    model_->ResetToBaseWeights();
    ++weights_epoch_;
  }
  unsaved_updates_count_ = 0;
  last_weight_revert_id_ = 0;
  last_alpha_revert_id_ = 0;
  last_commit_trained_weights_ = false;
  loaded_has_user_model_ = false;

  alpha_base_ = penalty_config_.gru_score_weight;
  alpha_anchor_ = penalty_config_.gru_score_weight;
  alpha_update_count_ = 0;
  has_alpha_revert_snapshot_ = false;
  loaded_has_alpha_state_ = false;
  last_alpha_mtime_ = 0;

  const std::string target_path =
      user_model_path_.empty()
          ? config::GruConfigManager::ResolveUserModelFilePath(
                absl::GetFlag(FLAGS_gru_user_model_path))
          : user_model_path_;
  if (SafeFileExists(target_path)) {
    std::error_code ec;
    std::filesystem::remove(target_path, ec);
  }
  const std::string target_alpha_path =
      alpha_state_path_.empty()
          ? config::GruConfigManager::ResolveProfileAlphaStateFilePath(
                active_profile_)
          : alpha_state_path_;
  if (!target_alpha_path.empty()) {
    config::GruConfigManager::ResetAlphaState(active_profile_,
                                              target_alpha_path);
  }
}

bool GruRewriter::Rewrite(const ConversionRequest& request,
                          Segments* segments) const {
  if (!absl::GetFlag(FLAGS_enable_gru_rewriter)) {
    return false;
  }

  if (request.options().skip_slow_rewriters) {
    return false;
  }

  if (segments == nullptr || segments->conversion_segments_size() == 0) {
    return false;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  GruPenaltyConfig penalty_config;
  double alpha_base = 800.0;
  bool enable_auto_alpha = true;
  bool modified = false;
  if (PrepareRuntimeTuning(&request.context(), &penalty_config, &alpha_base,
                           &enable_auto_alpha)) {
    const std::string hist_prefix = GetHistoryPrefix(&request, *segments);
    const bool show_score = penalty_config.show_gru_score;

    const size_t start_seg_idx = segments->history_segments_size();
    modified = RerankSegmentsWithBeamSearch(
        segments, start_seg_idx, hist_prefix, penalty_config, alpha_base,
        enable_auto_alpha, show_score);

    const bool is_live_typo_mode =
        is_live_conversion || request.options().force_live_typo_mode;
    std::string prof;
    if (request.request_type() == ConversionRequest::CONVERSION &&
        typo_corrector_) {
      absl::ReaderMutexLock rl(mutex_);
      const gruscorer::GruModel* model_ptr =
          (model_ && model_->is_loaded()) ? model_.get() : nullptr;
      const charindex::CharIndex* indexer_ptr = indexer_.get();
      prof = active_profile_;
      if (!is_live_typo_mode) {
        modified |= typo_corrector_->ApplyNormalConversionCorrections(
            request, penalty_config, alpha_base, prof, model_ptr, indexer_ptr,
            segments);
      } else if (penalty_config.enable_live_typo_correction) {
        modified |= typo_corrector_->ApplyLiveConversionCorrections(
            request, penalty_config, alpha_base, prof, model_ptr, indexer_ptr,
            segments);
      }
    } else {
      absl::ReaderMutexLock rl(mutex_);
      prof = active_profile_;
    }

    // Score-based English fallback verification & Stage-2 low-cost kana rescue
    // using GRU when Zenzai is not handling this conversion pass (e.g. `gru`
    // mode, model unloaded/cooldown, or per-keystroke live conversion).
    if (request.request_type() == ConversionRequest::CONVERSION &&
        penalty_config.enable_english_fallback &&
        penalty_config.enable_english_fallback_scoring &&
        (!is_live_conversion ||
         penalty_config.enable_live_conversion_english_fallback) &&
        !ShouldYieldToZenzai(request, *segments)) {
      modified |= ApplyGruEnglishFallbackScoring(
          request, penalty_config, is_live_conversion, hist_prefix, prof,
          segments);
    }
  } else {
    {
      absl::MutexLock bl(beam_mutex_);
      last_beam_keys_.clear();
      last_beam_paths_.clear();
    }
    SetLastConfidenceMargin(0.0f);
    std::string prof;
    {
      absl::MutexLock l(mutex_);
      RefreshConfigLocked(&request.context());
      penalty_config = penalty_config_;
      prof = active_profile_;
    }
    if (!penalty_config.enable_gru_rewriter) {
      return false;
    }
    const bool is_live_typo_mode =
        is_live_conversion || request.options().force_live_typo_mode;
    if (request.request_type() == ConversionRequest::CONVERSION &&
        penalty_config.enable_typo_correction && typo_corrector_) {
      if (!is_live_typo_mode) {
        modified |= typo_corrector_->ApplyNormalConversionCorrections(
            request, penalty_config, penalty_config.gru_score_weight, prof,
            nullptr, nullptr, segments);
      } else if (penalty_config.enable_live_typo_correction) {
        modified |= typo_corrector_->ApplyLiveConversionCorrections(
            request, penalty_config, penalty_config.gru_score_weight, prof,
            nullptr, nullptr, segments);
      }
    }
  }

  // Inline MoGRU command candidate suggestion:
  // Must NEVER be suggested during Live Conversion (to prevent auto-commit/conversion),
  // and must be added AFTER RerankSegmentsWithBeamSearch so that GRU does not score
  // or sort them to Top-1.
  if (!is_live_conversion && segments->conversion_segments_size() == 1) {
    Segment* seg = segments->mutable_conversion_segment(0);
    const absl::string_view key = seg->key();
    bool match_profile =
        (key == "ぷろふぁいる" || key == "プロファイル" || key == "profile" ||
         key == "pろふぃぇ" || key == "ｐろふぃぇ");
    bool match_instant =
        (key == "いんすたんと" || key == "インスタント" || key == "instant" ||
         key == "いんsたんt" || key == "いんｓたんｔ");

    if (!match_profile && !match_instant &&
        request.composer().GetLength() > 0) {
      const std::string raw_input = request.composer().GetRawString();
      if (raw_input == "profile") {
        match_profile = true;
      } else if (raw_input == "instant") {
        match_instant = true;
      }
    }

    if (!match_profile && !match_instant) {
      for (size_t ci = 0; ci < seg->candidates_size(); ++ci) {
        const absl::string_view val = seg->candidate(ci).value;
        if (val == "プロファイル" || val == "ぷろふぁいる" ||
            val == "profile") {
          match_profile = true;
        } else if (val == "インスタント" || val == "いんすたんと" ||
                   val == "instant") {
          match_instant = true;
        }
      }
    }

    if (match_profile || match_instant) {
      auto add_cmd = [&](const std::string& val, const std::string& desc) {
        Segment::Candidate* cand = seg->add_candidate();
        cand->value = val;
        cand->content_value = val;
        cand->content_key = std::string(key);
        cand->key = std::string(key);
        cand->description = desc;
        cand->cost = 100000;
        cand->attributes |= (converter::Attribute::NO_LEARNING |
                             converter::Attribute::COMMAND_CANDIDATE |
                             converter::Attribute::NO_VARIANTS_EXPANSION);
      };

      if (match_profile) {
        const std::string current_app =
            config::GruConfigManager::GetCurrentApplicationName(&request.context());
        const std::string window_id =
            config::GruConfigManager::GetCurrentWindowId(&request.context());
        const bool use_window_memory =
            penalty_config.enable_window_profile_memory && !window_id.empty();
        const bool has_window_override =
            use_window_memory &&
            !config::GruConfigManager::GetWindowProfileOverride(window_id).empty();
        const std::string prof = active_profile();
        if (!current_app.empty()) {
          add_cmd(absl::StrFormat("Mozenz: 現在のアプリ (%s) を [%s] に登録",
                                  current_app, prof),
                  absl::StrFormat("アプリ「%s」使用時にプロファイル [%s] を自動適用",
                                  current_app, prof));
        }
        if (has_window_override) {
          add_cmd(std::string(config::kWindowProfileResetCommand),
                  "ウィンドウ固有の記憶を解除し、アプリ別／設定画面の既定値へ戻す");
        }
        std::vector<std::string> avail_profiles;
        {
          absl::MutexLock l(mutex_);
          avail_profiles =
              config::GruConfigManager::GetAvailableProfiles(root_penalty_config_);
        }
        auto profile_desc = [use_window_memory](const std::string& p) -> std::string {
          std::string base;
          if (p == "coding") base = "プログラミング・技術向けに切替";
          else if (p == "business") base = "公用文・ビジネス向けに切替";
          else if (p == "casual") base = "日常会話・SNS向けに切替";
          else if (p == "creative") base = "小説・創作向けに切替";
          else if (p == "instant") base = "インスタント速習プロファイルに切替";
          else if (p == "default") base = "標準プロファイルに切替";
          else base = absl::StrFormat("カスタムプロファイル [%s] に切替", p);
          if (use_window_memory) {
            base += "（このウィンドウに記憶）";
          }
          return base;
        };
        for (const auto& p : avail_profiles) {
          if (p == "default") continue;
          add_cmd(absl::StrFormat("Mozenz: プロファイル切替 [%s]", p),
                  profile_desc(p));
        }
        add_cmd("Mozenz: プロファイル切替 [default]", profile_desc("default"));
      }
      if (match_instant) {
        if (!penalty_config.enable_instant_mode) {
          add_cmd("Mozenz: インスタント速習モード ON", "1回確定で限界学習するモードを有効化");
        } else {
          add_cmd("Mozenz: インスタント速習モード OFF", "インスタント速習モードを解除");
        }
      }
      return true;
    }
  }

  return modified;
}

TypoCorrectSpanResult GruRewriter::EvaluateTypoCorrectionForSpan(
    const ConversionRequest& request, const Segments& segments,
    size_t seg_start, size_t seg_end, bool force_stage2_trigger) const {
  if (!typo_corrector_) {
    return {};
  }
  GruPenaltyConfig cfg;
  double alpha = 800.0;
  bool enable_auto_alpha = true;
  const bool tuned =
      PrepareRuntimeTuning(&request.context(), &cfg, &alpha, &enable_auto_alpha);
  if (!tuned) {
    absl::MutexLock l(mutex_);
    RefreshConfigLocked(&request.context());
    cfg = penalty_config_;
    alpha = cfg.gru_score_weight;
  }
  const TypoCorrectionOptions opts = TypoCorrectionOptions::FromGruConfig(
      cfg, /*is_live_conversion=*/false, alpha);
  absl::ReaderMutexLock rl(mutex_);
  const gruscorer::GruModel* model_ptr =
      (tuned && model_ && model_->is_loaded()) ? model_.get() : nullptr;
  const charindex::CharIndex* indexer_ptr =
      (tuned && model_ptr != nullptr) ? indexer_.get() : nullptr;
  return typo_corrector_->CorrectSegmentSpan(
      request, segments, seg_start, seg_end, opts, active_profile_,
      model_ptr, indexer_ptr, force_stage2_trigger);
}

bool GruRewriter::RerankSegmentsWithBeamSearch(
    Segments* segments,
    size_t start_seg_idx,
    const std::string& prefix_context,
    const GruPenaltyConfig& penalty_config,
    double alpha_base,
    bool enable_auto_alpha,
    bool show_score) const {
  if (segments == nullptr || start_seg_idx >= segments->segments_size()) {
    return false;
  }
  const size_t num_total = segments->segments_size();
  const size_t num_target = num_total - start_seg_idx;
  if (num_target == 0) {
    return false;
  }

  absl::ReaderMutexLock rl(mutex_);
  if (!model_ || !model_->is_loaded() || !indexer_) {
    {
      absl::MutexLock bl(beam_mutex_);
      last_beam_keys_.clear();
      last_beam_paths_.clear();
    }
    SetLastConfidenceMargin(0.0f);
    return false;
  }

  // Single-segment case
  if (num_target == 1) {
    {
      absl::MutexLock bl(beam_mutex_);
      last_beam_keys_.clear();
      last_beam_paths_.clear();
      last_beam_start_seg_idx_ = start_seg_idx;
    }
    Segment* seg = segments->mutable_segment(start_seg_idx);
    if (ShouldBypassSegment(*seg)) {
      SetLastConfidenceMargin(0.0f);
      return false;
    }
    const gruscorer::GruContext init_context =
        ComputePrefixContext(*model_, *indexer_, prefix_context, "");
    const size_t prefix_len = ComputeEffectivePrefixChars(prefix_context, "");

    if (seg->candidates_size() <= 1) {
      SetLastConfidenceMargin(0.0f);
      if (seg->candidates_size() == 1 && show_score) {
        auto* cand = seg->mutable_candidate(0);
        if (IsAlphabetCandidate(*cand)) {
          return false;
        }
        double alpha_eff = alpha_base;
        std::vector<CandidateScore> scored = EvaluateSegmentCandidates(
            *model_, *indexer_, *seg, init_context, prefix_len, 1, 1,
            cand->cost, penalty_config, alpha_base, enable_auto_alpha,
            &alpha_eff);
        if (!scored.empty()) {
          UpdateCandidateDescription(
              cand, scored[0].gru_score, scored[0].combined_cost, alpha_eff,
              scored[0].penalty_type, scored[0].penalty_val,
              scored[0].within_cost_diff, false, scored[0].has_user_history,
              scored[0].history_bonus, scored[0].user_history_count);
        }
      }
      return false;
    }

    const int32_t min_cost = ComputeSegmentMinCost(*seg);
    double alpha_eff = alpha_base;
    std::vector<CandidateScore> scored = EvaluateSegmentCandidates(
        *model_, *indexer_, *seg, init_context, prefix_len,
        kMaxCandidateEvaluation, kMaxCandidateEvaluation, min_cost,
        penalty_config, alpha_base, enable_auto_alpha, &alpha_eff);

    float margin = 0.0f;
    if (scored.size() >= 2) {
      const CandidateScore* first = nullptr;
      const CandidateScore* second = nullptr;
      for (const auto& entry : scored) {
        if (first == nullptr || CompareCandidateScores(entry, *first)) {
          second = first;
          first = &entry;
        } else if (second == nullptr ||
                   CompareCandidateScores(entry, *second)) {
          second = &entry;
        }
      }
      if (first != nullptr && second != nullptr) {
        margin = static_cast<float>(
            std::max(0.0, second->combined_cost - first->combined_cost));
      }
    }
    SetLastConfidenceMargin(margin);

    auto best_it = std::min_element(scored.begin(), scored.end(),
                                    CompareCandidateScores);
    if (best_it != scored.end()) {
      best_it->is_best = true;
    }

    return SortSegmentCandidates(seg, std::move(scored), alpha_eff, show_score);
  }

  // Multi-segment beam search optimization with incremental GruContext
  // advancement and per-segment cached top-5 evaluations for Step 3.
  struct SegmentEvalCache {
    bool valid = false;
    gruscorer::GruContext pre_ctx;
    size_t prefix_len = 0;
    double alpha_eff = 0.0;
    std::vector<CandidateScore> top_scored;
  };
  struct BeamPath {
    std::vector<size_t> indices;
    std::vector<double> penalties;
    gruscorer::GruContext ctx;
    size_t text_char_len = 0;
    int32_t total_viterbi_cost = 0;
    double eval_score = 0.0;
    std::vector<SegmentEvalCache> seg_evals;
  };
  auto compare_beam_paths = [](const BeamPath& a, const BeamPath& b) {
    return a.eval_score < b.eval_score;
  };
  const size_t base_prefix_chars = Util::CharsLen(prefix_context);
  const gruscorer::GruContext init_context =
      ComputePrefixContext(*model_, *indexer_, prefix_context, "");
  std::vector<BeamPath> beam;

  // 1. Initialize beam with first target segment candidates
  {
    const Segment& seg0 = segments->segment(start_seg_idx);
    if (seg0.candidates_size() == 0) {
      {
        absl::MutexLock bl(beam_mutex_);
        last_beam_keys_.clear();
        last_beam_paths_.clear();
      }
      SetLastConfidenceMargin(0.0f);
      return false;
    }
    const bool bypass_seg0 = ShouldBypassSegment(seg0);
    const size_t num_eval =
        bypass_seg0
            ? std::min<size_t>(seg0.candidates_size(), 1)
            : std::min(seg0.candidates_size(), kMaxCandidatesPerSegmentForBeam);
    const int32_t min_cost =
        bypass_seg0 ? ComputeSegmentMinCost(seg0, num_eval)
                    : ComputeSegmentMinCost(seg0);
    const size_t prefix_len = std::min(kMaxPrefixChars, base_prefix_chars);

    if (bypass_seg0) {
      for (size_t j = 0; j < num_eval; ++j) {
        const auto& cand = seg0.candidate(j);
        if (!IsCandidateWithinCostDiff(cand, min_cost)) continue;
        const PenaltyResult penalty_res =
            CalculatePenalty(cand, /*is_emoji=*/false, penalty_config);
        const double cand_hist_bonus =
            HasUserSegmentHistoryAttr(cand)
                ? GetUserHistoryBonus(penalty_config, cand)
                : 0.0;
        const double eval = static_cast<double>(cand.cost) +
                            penalty_res.penalty - cand_hist_bonus;
        BeamPath bp;
        bp.indices = {j};
        bp.penalties = {penalty_res.penalty};
        bp.ctx = model_->AdvanceContext(*indexer_, cand.value, init_context);
        bp.text_char_len = Util::CharsLen(cand.value);
        bp.total_viterbi_cost = cand.cost;
        bp.eval_score = eval;
        bp.seg_evals.push_back(SegmentEvalCache{});
        beam.push_back(std::move(bp));
      }
    } else {
      double alpha_eff = alpha_base;
      std::vector<gruscorer::GruContext> next_ctxs;
      std::vector<CandidateScore> scored = EvaluateSegmentCandidates(
          *model_, *indexer_, seg0, init_context, prefix_len, num_eval,
          kMaxCandidatesPerSegmentForBeam, min_cost, penalty_config, alpha_base,
          enable_auto_alpha, &alpha_eff, &next_ctxs);
      SegmentEvalCache eval0;
      eval0.valid = true;
      eval0.pre_ctx = init_context;
      eval0.prefix_len = prefix_len;
      eval0.alpha_eff = alpha_eff;
      eval0.top_scored = scored;

      for (size_t j = 0; j < scored.size(); ++j) {
        if (!scored[j].within_cost_diff) continue;
        const auto& cand = seg0.candidate(j);
        BeamPath bp;
        bp.indices = {j};
        bp.penalties = {scored[j].penalty_val};
        bp.ctx = next_ctxs[j];
        bp.text_char_len = Util::CharsLen(cand.value);
        bp.total_viterbi_cost = cand.cost;
        bp.eval_score = scored[j].combined_cost;
        bp.seg_evals.push_back(eval0);
        beam.push_back(std::move(bp));
      }
      if (beam.empty() && !scored.empty()) {
        const auto& cand = seg0.candidate(0);
        BeamPath bp;
        bp.indices = {0};
        bp.penalties = {scored[0].penalty_val};
        bp.ctx = next_ctxs[0];
        bp.text_char_len = Util::CharsLen(cand.value);
        bp.total_viterbi_cost = cand.cost;
        bp.eval_score = scored[0].combined_cost;
        bp.seg_evals.push_back(eval0);
        beam.push_back(std::move(bp));
      }
    }

    std::sort(beam.begin(), beam.end(), compare_beam_paths);
    if (beam.size() > kBeamSize) beam.resize(kBeamSize);
  }

  if (beam.empty()) {
    {
      absl::MutexLock bl(beam_mutex_);
      last_beam_keys_.clear();
      last_beam_paths_.clear();
    }
    SetLastConfidenceMargin(0.0f);
    return false;
  }

  // 2. Expand beam through subsequent segments
  for (size_t rel_idx = 1; rel_idx < num_target; ++rel_idx) {
    const size_t seg_idx = start_seg_idx + rel_idx;
    const Segment& seg = segments->segment(seg_idx);
    if (seg.candidates_size() == 0) {
      break;
    }
    const bool bypass_seg = ShouldBypassSegment(seg);
    const size_t num_eval =
        bypass_seg
            ? std::min<size_t>(seg.candidates_size(), 1)
            : std::min(seg.candidates_size(), kMaxCandidatesPerSegmentForBeam);
    const int32_t min_cost =
        bypass_seg ? ComputeSegmentMinCost(seg, num_eval)
                   : ComputeSegmentMinCost(seg);

    std::vector<BeamPath> next_beam;
    next_beam.reserve(beam.size() * num_eval);

    for (const auto& path : beam) {
      if (bypass_seg) {
        for (size_t j = 0; j < num_eval; ++j) {
          const auto& cand = seg.candidate(j);
          if (!IsCandidateWithinCostDiff(cand, min_cost)) continue;
          const PenaltyResult penalty_res =
              CalculatePenalty(cand, /*is_emoji=*/false, penalty_config);
          const double cand_hist_bonus =
              HasUserSegmentHistoryAttr(cand)
                  ? GetUserHistoryBonus(penalty_config, cand)
                  : 0.0;
          const double cand_eval = static_cast<double>(cand.cost) +
                                   penalty_res.penalty - cand_hist_bonus;
          BeamPath nb;
          nb.indices = path.indices;
          nb.indices.push_back(j);
          nb.penalties = path.penalties;
          nb.penalties.push_back(penalty_res.penalty);
          nb.ctx = model_->AdvanceContext(*indexer_, cand.value, path.ctx);
          nb.text_char_len = path.text_char_len + Util::CharsLen(cand.value);
          nb.total_viterbi_cost = path.total_viterbi_cost + cand.cost;
          nb.eval_score = path.eval_score + cand_eval;
          nb.seg_evals = path.seg_evals;
          nb.seg_evals.push_back(SegmentEvalCache{});
          next_beam.push_back(std::move(nb));
        }
        continue;
      }

      const size_t prefix_len =
          std::min(kMaxPrefixChars, base_prefix_chars + path.text_char_len);
      double alpha_eff = alpha_base;
      std::vector<gruscorer::GruContext> next_ctxs;
      std::vector<CandidateScore> scored = EvaluateSegmentCandidates(
          *model_, *indexer_, seg, path.ctx, prefix_len, num_eval,
          kMaxCandidatesPerSegmentForBeam, min_cost, penalty_config, alpha_base,
          enable_auto_alpha, &alpha_eff, &next_ctxs);

      SegmentEvalCache seg_eval;
      seg_eval.valid = true;
      seg_eval.pre_ctx = path.ctx;
      seg_eval.prefix_len = prefix_len;
      seg_eval.alpha_eff = alpha_eff;
      seg_eval.top_scored = scored;

      for (size_t j = 0; j < scored.size(); ++j) {
        if (!scored[j].within_cost_diff) continue;
        const auto& cand = seg.candidate(j);
        BeamPath nb;
        nb.indices = path.indices;
        nb.indices.push_back(j);
        nb.penalties = path.penalties;
        nb.penalties.push_back(scored[j].penalty_val);
        nb.ctx = next_ctxs[j];
        nb.text_char_len = path.text_char_len + Util::CharsLen(cand.value);
        nb.total_viterbi_cost = path.total_viterbi_cost + cand.cost;
        nb.eval_score = path.eval_score + scored[j].combined_cost;
        nb.seg_evals = path.seg_evals;
        nb.seg_evals.push_back(seg_eval);
        next_beam.push_back(std::move(nb));
      }
    }

    if (next_beam.empty()) {
      // Fallback if all top-5 candidates exceed min_cost + kMaxCostDiff.
      const auto& cand = seg.candidate(0);
      const double cand_hist_bonus =
          HasUserSegmentHistoryAttr(cand)
              ? GetUserHistoryBonus(penalty_config, cand)
              : 0.0;
      for (const auto& path : beam) {
        BeamPath nb;
        nb.indices = path.indices;
        nb.indices.push_back(0);
        nb.penalties = path.penalties;
        nb.penalties.push_back(0.0);
        nb.ctx = model_->AdvanceContext(*indexer_, cand.value, path.ctx);
        nb.text_char_len = path.text_char_len + Util::CharsLen(cand.value);
        nb.total_viterbi_cost = path.total_viterbi_cost + cand.cost;
        nb.eval_score = path.eval_score + static_cast<double>(cand.cost) -
                        cand_hist_bonus;
        nb.seg_evals = path.seg_evals;
        nb.seg_evals.push_back(SegmentEvalCache{});
        next_beam.push_back(std::move(nb));
      }
    }

    std::sort(next_beam.begin(), next_beam.end(), compare_beam_paths);
    if (next_beam.size() > kBeamSize) next_beam.resize(kBeamSize);
    beam = std::move(next_beam);
  }

  if (beam.empty()) {
    {
      absl::MutexLock bl(beam_mutex_);
      last_beam_keys_.clear();
      last_beam_paths_.clear();
    }
    SetLastConfidenceMargin(0.0f);
    return false;
  }

  {
    absl::MutexLock bl(beam_mutex_);
    last_beam_start_seg_idx_ = start_seg_idx;
    last_beam_keys_.clear();
    last_beam_keys_.reserve(num_target);
    for (size_t seg_idx = start_seg_idx; seg_idx < num_total; ++seg_idx) {
      last_beam_keys_.push_back(std::string(segments->segment(seg_idx).key()));
    }
    last_beam_paths_.clear();
    last_beam_paths_.reserve(beam.size());
    for (const auto& path : beam) {
      StoredBeamPath stored;
      stored.segment_values.reserve(path.indices.size());
      for (size_t k = 0; k < path.indices.size(); ++k) {
        const Segment& s = segments->segment(start_seg_idx + k);
        stored.segment_values.push_back(
            std::string(s.candidate(path.indices[k]).value));
      }
      stored.segment_penalties = path.penalties;
      last_beam_paths_.push_back(std::move(stored));
    }
  }

  const float multi_margin =
      beam.size() >= 2
          ? static_cast<float>(
                std::max(0.0, beam[1].eval_score - beam[0].eval_score))
          : 0.0f;
  SetLastConfidenceMargin(multi_margin);

  const BeamPath& best_path = beam[0];

  // 3. Reorder candidates in each segment based on best_path selection,
  // reusing already-computed top-5 scores and incremental GruContext.
  bool any_modified = false;
  gruscorer::GruContext cur_ctx = init_context;
  size_t accum_chars = 0;

  for (size_t rel_idx = 0; rel_idx < num_target; ++rel_idx) {
    const size_t seg_idx = start_seg_idx + rel_idx;
    Segment* seg = segments->mutable_segment(seg_idx);
    if (ShouldBypassSegment(*seg) || seg->candidates_size() <= 1) {
      if (seg->candidates_size() > 0) {
        const auto& val = seg->candidate(0).value;
        cur_ctx = model_->AdvanceContext(*indexer_, val, cur_ctx);
        accum_chars += Util::CharsLen(val);
      }
      continue;
    }

    const int32_t min_cost = ComputeSegmentMinCost(*seg);
    const size_t num_eval =
        std::min(seg->candidates_size(), kMaxCandidateEvaluation);
    double alpha_eff = alpha_base;
    std::vector<CandidateScore> scored;

    if (rel_idx < best_path.seg_evals.size() &&
        best_path.seg_evals[rel_idx].valid) {
      const auto& cached = best_path.seg_evals[rel_idx];
      alpha_eff = cached.alpha_eff;
      scored = cached.top_scored;
      if (num_eval > scored.size()) {
        scored.reserve(num_eval);
        for (size_t ci = scored.size(); ci < num_eval; ++ci) {
          const auto& cand = seg->candidate(ci);
          const bool is_emoji = IsCandidateEmoji(cand);
          const float gru_score = ScoreCandidateWithContext(
              *model_, *indexer_, cand, cached.pre_ctx, penalty_config);
          const PenaltyResult penalty_res =
              CalculatePenalty(cand, is_emoji, penalty_config);
          const bool has_hist = HasUserSegmentHistoryAttr(cand);
          const bool within = IsCandidateWithinCostDiff(cand, min_cost);
          CandidateScore cs;
          cs.cand_ptr = &cand;
          cs.viterbi_cost = cand.cost;
          cs.gru_score = gru_score;
          cs.penalty_type = penalty_res.type;
          cs.penalty_val = penalty_res.penalty;
          cs.has_user_history = has_hist;
          cs.user_history_count =
              has_hist ? std::max<uint32_t>(1, cand.user_history_count) : 0;
          cs.history_bonus =
              has_hist ? GetUserHistoryBonus(penalty_config, cand) : 0.0;
          cs.within_cost_diff = within;
          cs.combined_cost = static_cast<double>(cs.viterbi_cost) -
                             (alpha_eff * cs.gru_score) + cs.penalty_val -
                             cs.history_bonus;
          scored.push_back(cs);
        }
      }
    } else {
      const size_t prefix_len =
          std::min(kMaxPrefixChars, base_prefix_chars + accum_chars);
      scored = EvaluateSegmentCandidates(
          *model_, *indexer_, *seg, cur_ctx, prefix_len, num_eval,
          kMaxCandidatesPerSegmentForBeam, min_cost, penalty_config, alpha_base,
          enable_auto_alpha, &alpha_eff);
    }

    if (rel_idx < best_path.indices.size()) {
      const size_t best_cand_idx = best_path.indices[rel_idx];
      if (best_cand_idx < scored.size() &&
          scored[best_cand_idx].within_cost_diff) {
        scored[best_cand_idx].is_best = true;
      }
    }

    if (SortSegmentCandidates(seg, std::move(scored), alpha_eff, show_score)) {
      any_modified = true;
    }

    if (seg->candidates_size() > 0) {
      const auto& chosen_val = seg->candidate(0).value;
      cur_ctx = model_->AdvanceContext(*indexer_, chosen_val, cur_ctx);
      accum_chars += Util::CharsLen(chosen_val);
    }
  }

  return any_modified;
}

bool GruRewriter::Focus(Segments* segments, size_t segment_index,
                        int candidate_index) const {
  if (segments == nullptr) {
    return false;
  }
  if (!absl::GetFlag(FLAGS_enable_gru_rewriter)) {
    return false;
  }
  if (segment_index >= segments->segments_size()) {
    return false;
  }
  const size_t next_segment_index = segment_index + 1;
  if (next_segment_index >= segments->segments_size()) {
    return false;
  }

  Segment* focused_seg = segments->mutable_segment(segment_index);
  if (candidate_index < 0 || candidate_index >= focused_seg->candidates_size()) {
    return false;
  }

  ConversionRequest focus_req;
  if (ShouldYieldToZenzai(focus_req, *segments)) {
    return false;
  }

  GruPenaltyConfig penalty_config;
  double alpha_base = 800.0;
  bool enable_auto_alpha = true;
  if (!PrepareRuntimeTuning(nullptr, &penalty_config, &alpha_base,
                            &enable_auto_alpha)) {
    return false;
  }

  const bool show_score = penalty_config.show_gru_score;

  // Build prefix text up to segment_index, incorporating the chosen candidate.
  std::string prefix_text;
  if (segments->history_segments_size() == 0 &&
      !segments->preceding_text().empty()) {
    prefix_text.append(segments->preceding_text());
  }
  for (size_t i = 0; i < segment_index; ++i) {
    const Segment& seg = segments->segment(i);
    if (seg.candidates_size() > 0) {
      prefix_text.append(seg.candidate(0).value);
    }
  }
  prefix_text.append(focused_seg->candidate(candidate_index).value);

  bool modified = false;

  // 1. Resegment subsequent segments if enabled and supported.
  if (penalty_config.enable_resegmentation && immutable_converter_ != nullptr) {
    auto reseg_result = EvaluateResegmentation(
        *segments, next_segment_index, prefix_text, penalty_config, alpha_base,
        enable_auto_alpha, segment_index, candidate_index);
    if (reseg_result.has_value()) {
      MOZC_VLOG(1) << "GruRewriter::Focus triggered resegmentation: diff="
                   << reseg_result->score_diff;
      Segment saved_focused_seg = *focused_seg;

      if (segments->Resize(next_segment_index, reseg_result->new_sizes)) {
        const size_t hist_size = segments->history_segments_size();
        std::vector<Segment::SegmentType> saved_preceding_types;
        if (segment_index > hist_size) {
          saved_preceding_types.reserve(segment_index - hist_size);
          for (size_t i = hist_size; i < segment_index; ++i) {
            saved_preceding_types.push_back(segments->segment(i).segment_type());
            segments->mutable_segment(i)->set_segment_type(Segment::FIXED_VALUE);
          }
        }
        Segment* cur_focused = segments->mutable_segment(segment_index);
        cur_focused->set_segment_type(Segment::FIXED_VALUE);
        if (candidate_index > 0 &&
            candidate_index < static_cast<int>(cur_focused->candidates_size())) {
          cur_focused->move_candidate(candidate_index, 0);
        }

        ConversionOptions conv_options;
        conv_options.request_type = RequestType::CONVERSION;
        immutable_converter_->Convert(conv_options, segments);

        // Restore preceding segment types and original focused segment state.
        for (size_t idx = 0; idx < saved_preceding_types.size(); ++idx) {
          segments->mutable_segment(hist_size + idx)
              ->set_segment_type(saved_preceding_types[idx]);
        }
        *segments->mutable_segment(segment_index) = std::move(saved_focused_seg);
        modified = true;
      }
    }
  }

  // 2. Rerank subsequent segments based on the chosen candidate prefix.
  modified |= RerankSegmentsWithBeamSearch(
      segments, next_segment_index, prefix_text, penalty_config, alpha_base,
      enable_auto_alpha, show_score);
  return modified;
}

namespace {

std::optional<RewriterInterface::ResizeSegmentsRequest> BuildResizeSegmentsRequest(
    size_t segment_index, const std::vector<uint8_t>& new_sizes) {
  RewriterInterface::ResizeSegmentsRequest resize_req;
  if (new_sizes.size() > resize_req.segment_sizes.size()) {
    return std::nullopt;
  }
  resize_req.segment_index = segment_index;
  for (size_t i = 0; i < new_sizes.size(); ++i) {
    resize_req.segment_sizes[i] = new_sizes[i];
  }
  return resize_req;
}

std::string SegmentTopText(const Segment& seg) {
  if (seg.candidates_size() > 0) {
    return seg.candidate(0).value;
  }
  return std::string(seg.key());
}

}  // namespace

bool GruRewriter::CanCheckConversionResegmentation(
    const ConversionRequest& request, const Segments& segments,
    const bool allow_when_resized) const {
  if (!absl::GetFlag(FLAGS_enable_gru_rewriter)) {
    return false;
  }
  if (request.options().skip_slow_rewriters) {
    return false;
  }
  if (!allow_when_resized && segments.resized()) {
    return false;
  }
  if (!allow_when_resized && HasUserBoundaryHistory(request, segments)) {
    return false;
  }
  if (segments.conversion_segments_size() == 0) {
    return false;
  }
  if (request.request_type() != ConversionRequest::CONVERSION) {
    return false;
  }
  return true;
}

std::optional<GruPenaltyConfig> GruRewriter::PrepareResegmentationConfig(
    const commands::Context* context,
    double* out_alpha_base,
    bool* out_enable_auto_alpha) const {
  if (immutable_converter_ == nullptr) {
    return std::nullopt;
  }
  GruPenaltyConfig penalty_config;
  if (!PrepareRuntimeTuning(context, &penalty_config, out_alpha_base,
                            out_enable_auto_alpha) ||
      !penalty_config.enable_resegmentation) {
    return std::nullopt;
  }
  return penalty_config;
}

bool GruRewriter::ShouldYieldToZenzai(const ConversionRequest& request,
                                      const Segments& segments) const {
  ZenzaiActiveCallback cb;
  {
    absl::MutexLock l(callback_mutex_);
    cb = zenzai_active_callback_;
  }
  return cb ? cb(request, segments) : false;
}

bool GruRewriter::HasUserBoundaryHistory(const ConversionRequest& request,
                                         const Segments& segments) const {
  UserBoundaryHistoryCallback cb;
  {
    absl::MutexLock l(callback_mutex_);
    cb = user_boundary_history_callback_;
  }
  return cb ? cb(request, segments) : false;
}

void GruRewriter::SetLastConfidenceMargin(float margin) const {
  absl::MutexLock l(margin_mutex_);
  last_confidence_margin_ = margin;
}

bool GruRewriter::HasUserWeightsDelta() const {
  absl::ReaderMutexLock l(mutex_);
  return model_ && model_->is_loaded() && model_->has_user_delta();
}

std::vector<float> GruRewriter::ScoreCandidateDeltas(
    absl::string_view prefix_context,
    const std::vector<std::string>& candidates) const {
  std::vector<float> deltas(candidates.size(), 0.0f);
  if (candidates.empty()) {
    return deltas;
  }
  absl::ReaderMutexLock l(mutex_);
  if (!model_ || !model_->is_loaded() || !model_->has_user_delta() ||
      !indexer_) {
    return deltas;
  }
  const std::string truncated_prefix = TruncatePrefixTail(std::string(prefix_context));
  const gruscorer::GruContext user_ctx =
      truncated_prefix.empty() ? gruscorer::GruContext()
                               : model_->ComputeContext(*indexer_, truncated_prefix);
  const gruscorer::GruContext base_ctx =
      model_->is_output_only_delta()
          ? user_ctx
          : model_->ComputeBaseContext(*indexer_, truncated_prefix);

  for (size_t i = 0; i < candidates.size(); ++i) {
    const float delta = model_->ScoreDeltaWithContext(
        *indexer_, candidates[i], user_ctx, base_ctx, /*normalize=*/true);
    deltas[i] = std::clamp(delta, -2.5f, 2.5f);
  }
  return deltas;
}

std::optional<float> GruRewriter::ScoreTextWithContext(
    absl::string_view prefix_context, absl::string_view text) const {
  if (text.empty()) {
    return std::nullopt;
  }
  absl::ReaderMutexLock l(mutex_);
  if (!model_ || !model_->is_loaded() || !indexer_) {
    return std::nullopt;
  }
  const std::string truncated_prefix =
      TruncatePrefixTail(std::string(prefix_context));
  const gruscorer::GruContext ctx =
      truncated_prefix.empty()
          ? gruscorer::GruContext()
          : model_->ComputeContext(*indexer_, truncated_prefix);
  return model_->ScoreStringWithContext(*indexer_, std::string(text), ctx,
                                        /*normalize=*/true);
}

bool GruRewriter::ApplyGruEnglishFallbackScoring(
    const ConversionRequest& request, const GruPenaltyConfig& penalty_config,
    bool is_live_conversion, const std::string& hist_prefix,
    const std::string& active_profile, Segments* segments) const {
  if (segments == nullptr || segments->conversion_segments_size() == 0) {
    return false;
  }
  {
    absl::ReaderMutexLock l(mutex_);
    if (!model_ || !model_->is_loaded() || !indexer_) {
      return false;
    }
  }

  auto build_right_tail = [&](size_t after_idx, size_t max_chars) {
    std::string tail;
    size_t chars = 0;
    for (size_t j = after_idx;
         j < segments->segments_size() && chars < max_chars;) {
      const Segment& s = segments->segment(j);
      const std::string txt = SegmentTopText(s);
      const size_t step =
          s.candidates_size() > 0
              ? std::max<size_t>(
                    1, s.candidate(0).effective_converted_segment_count())
              : 1;
      for (ConstChar32Iterator it(txt); !it.Done() && chars < max_chars;
           it.Next()) {
        Util::CodepointToUtf8Append(it.Get(), &tail);
        ++chars;
      }
      j += step;
    }
    if (chars < max_chars && request.context().has_following_text()) {
      const std::string following = request.GetSurroundingContext().second;
      for (ConstChar32Iterator it(following); !it.Done() && chars < max_chars;
           it.Next()) {
        Util::CodepointToUtf8Append(it.Get(), &tail);
        ++chars;
      }
    }
    return tail;
  };

  const double alpha_pen =
      EnglishFallbackRewriter::ComputeAlphabetAdvantagePenalty(penalty_config);
  const double promote_thr =
      is_live_conversion ? penalty_config.english_fallback_live_promote_margin
                         : penalty_config.english_fallback_promote_margin;
  const double suggest_thr = penalty_config.english_fallback_suggest_margin;

  bool any_modified = false;
  std::string running_left = hist_prefix;
  for (size_t i = segments->history_segments_size();
       i < segments->segments_size();) {
    Segment& seg = *segments->mutable_segment(i);
    if (seg.candidates_size() == 0 ||
        seg.segment_type() == Segment::FIXED_VALUE) {
      running_left.append(SegmentTopText(seg));
      ++i;
      continue;
    }

    const Segment::Candidate& c0 = seg.candidate(0);
    if ((c0.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      running_left.append(c0.value);
      ++i;
      continue;
    }

    // Pass A: False-positive verification for ambiguous Pass-1 English
    // fallbacks (pure-kana, 'w'-boundary, custom-romaji symbol; hard ASCII
    // anomalies remain protected).
    if ((c0.attributes & converter::Attribute::ENGLISH) != 0) {
      if (!EnglishFallbackRewriter::IsHardAsciiAnomalyKey(seg.key()) &&
          seg.candidates_size() >= 2) {
        int hist_jp_idx = -1;
        int best_jp_idx = -1;
        for (size_t ci = 1; ci < seg.candidates_size(); ++ci) {
          const auto& cand = seg.candidate(ci);
          if ((cand.attributes & (converter::Attribute::ENGLISH |
                                  converter::Attribute::COMMAND_CANDIDATE)) !=
              0) {
            continue;
          }
          if (HasUserSegmentHistoryAttr(cand)) {
            hist_jp_idx = static_cast<int>(ci);
            break;
          }
          if (best_jp_idx < 0) {
            best_jp_idx = static_cast<int>(ci);
          }
        }
        const int jp_idx = (hist_jp_idx >= 0) ? hist_jp_idx : best_jp_idx;
        if (jp_idx > 0) {
          bool demote_to_jp = (hist_jp_idx >= 0);
          if (!demote_to_jp) {
            const std::string right_tail = build_right_tail(i + 1, 8);
            const std::string eng_val = c0.value;
            const std::string jp_val = seg.candidate(jp_idx).value;
            const auto g_eng =
                ScoreTextWithContext(running_left, eng_val + right_tail);
            const auto g_jp =
                ScoreTextWithContext(running_left, jp_val + right_tail);
            if (g_eng.has_value() && g_jp.has_value()) {
              const double user_bonus =
                  EnglishFallbackRewriter::IsUserEnglishWord(eng_val,
                                                             penalty_config)
                      ? penalty_config.english_fallback_user_word_bonus
                      : 0.0;
              const double advantage =
                  4.0 * static_cast<double>(*g_eng - *g_jp) + user_bonus -
                  alpha_pen;
              const double keep_thr =
                  is_live_conversion ? suggest_thr : promote_thr;
              if (advantage < keep_thr) {
                demote_to_jp = true;
              } else if (penalty_config.show_gru_score) {
                const std::string tag =
                    absl::StrFormat("ENG-G:%+.2f", advantage);
                if (seg.mutable_candidate(0)->description.find("ENG-G:") ==
                    std::string::npos) {
                  if (!seg.mutable_candidate(0)->description.empty()) {
                    seg.mutable_candidate(0)->description.append(" ");
                  }
                  seg.mutable_candidate(0)->description.append(tag);
                }
              }
            }
          }
          if (demote_to_jp) {
            seg.move_candidate(jp_idx, 0);
            seg.mutable_candidate(0)->attributes &=
                ~converter::Attribute::DISABLE_RESCORING;
            any_modified = true;
          }
        }
      }
      const size_t step = std::max<size_t>(
          1, seg.candidate(0).effective_converted_segment_count());
      running_left.append(seg.candidate(0).value);
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    // Pass B: Stage-2 context-triggered rescue for low-cost pure-kana English.
    if ((c0.attributes & converter::Attribute::DISABLE_RESCORING) != 0 ||
        HasUserSegmentHistoryAttr(c0) ||
        !Util::ContainsScriptType(seg.key(), Util::HIRAGANA)) {
      const size_t step =
          std::max<size_t>(1, c0.effective_converted_segment_count());
      running_left.append(c0.value);
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    const auto match_opt = EnglishFallbackRewriter::FindEnglishMatchForSpan(
        request, *segments, i, segments->segments_size(), penalty_config,
        static_cast<size_t>(
            std::max<int32_t>(1, penalty_config.english_fallback_low_cost_min_word_length)));
    if (!match_opt.has_value()) {
      const size_t step =
          std::max<size_t>(1, c0.effective_converted_segment_count());
      running_left.append(c0.value);
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    const auto& match = *match_opt;
    bool has_history_in_span = false;
    bool has_typo_in_span = false;
    for (size_t k = match.seg_start; k < match.seg_end; ++k) {
      const Segment& ks = segments->segment(k);
      if (ks.candidates_size() > 0) {
        if (HasUserSegmentHistoryAttr(ks.candidate(0))) {
          has_history_in_span = true;
          break;
        }
        if ((ks.candidate(0).attributes &
             converter::Attribute::TYPING_CORRECTION) != 0) {
          has_typo_in_span = true;
        }
      }
    }
    if (has_history_in_span) {
      running_left.append(c0.value);
      ++i;
      continue;
    }

    std::string jp_core;
    std::string trailing_key;
    EnglishFallbackRewriter::ExtractMatchJapaneseParts(
        *segments, match, &jp_core, &trailing_key);
    const std::string eng_display =
        EnglishFallbackRewriter::SelectEnglishDisplayWord(match.word,
                                                          match.original_word);
    const auto g_jp_only = ScoreTextWithContext(running_left, jp_core);
    const double trigger_thr =
        penalty_config.english_fallback_context_trigger_gru_lp +
        (match.is_user_word ? 0.5 : 0.0);
    if (!g_jp_only.has_value() ||
        static_cast<double>(*g_jp_only) > trigger_thr) {
      running_left.append(c0.value);
      ++i;
      continue;
    }

    const std::string right_tail =
        trailing_key + build_right_tail(match.seg_end, 8);
    const auto g_eng_full =
        ScoreTextWithContext(running_left, eng_display + right_tail);
    const auto g_jp_full =
        ScoreTextWithContext(running_left, jp_core + right_tail);
    if (!g_eng_full.has_value() || !g_jp_full.has_value()) {
      running_left.append(c0.value);
      ++i;
      continue;
    }

    const double user_bonus =
        match.is_user_word ? penalty_config.english_fallback_user_word_bonus
                           : 0.0;
    const double advantage =
        4.0 * static_cast<double>(*g_eng_full - *g_jp_full) + user_bonus -
        alpha_pen;
    const double eff_promote_thr =
        (has_typo_in_span && active_profile == "coding") ? suggest_thr
                                                         : promote_thr;

    const std::string score_tag =
        penalty_config.show_gru_score
            ? absl::StrFormat("ENG-G:%+.2f", advantage)
            : std::string();

    if (advantage >= eff_promote_thr) {
      bool applied = false;
      EnglishFallbackRewriter::ApplyScoreFallbackMatch(
          request, match, immutable_converter_, /*promote_top1=*/true,
          /*allow_boundary_change=*/true, score_tag, segments, &applied);
      any_modified |= applied;
      const Segment& updated = segments->segment(match.seg_start);
      const size_t step =
          updated.candidates_size() > 0
              ? std::max<size_t>(
                    1, updated.candidate(0).effective_converted_segment_count())
              : 1;
      running_left.append(SegmentTopText(updated));
      i = match.seg_start + std::min(step, segments->segments_size() - match.seg_start);
      continue;
    }

    if (!is_live_conversion && advantage >= suggest_thr) {
      bool applied = false;
      EnglishFallbackRewriter::ApplyScoreFallbackMatch(
          request, match, immutable_converter_, /*promote_top1=*/false,
          /*allow_boundary_change=*/false, score_tag, segments, &applied);
      any_modified |= applied;
    }

    running_left.append(SegmentTopText(segments->segment(i)));
    ++i;
  }

  return any_modified;
}

double GruRewriter::ComputeCandidatePenalty(
    const Segment::Candidate& cand, const GruPenaltyConfig& config) {
  const bool is_emoji = IsCandidateEmoji(cand);
  return CalculatePenalty(cand, is_emoji, config).penalty;
}

double GruRewriter::ComputeCandidatePenalty(
    const Segment::Candidate& cand) const {
  double emoji_penalty = 15000.0;
  {
    absl::MutexLock l(mutex_);
    RefreshConfigLocked(nullptr);
    emoji_penalty = penalty_config_.emoji_penalty;
  }
  return IsCandidateEmoji(cand) ? emoji_penalty : 0.0;
}

double GruRewriter::ComputeCandidateScriptMultiplier(
    const Segment::Candidate& cand) const {
  return ComputeTextScriptMultiplier(cand.value);
}

double GruRewriter::ComputeTextScriptMultiplier(
    absl::string_view text, const GruPenaltyConfig& config) {
  return ComputeScriptMultiplierImpl(text, config);
}

double GruRewriter::ComputeTextScriptMultiplier(absl::string_view text) const {
  GruPenaltyConfig slim_cfg;
  {
    absl::MutexLock l(mutex_);
    RefreshConfigLocked(nullptr);
    slim_cfg.alphabet_multiplier = penalty_config_.alphabet_multiplier;
    slim_cfg.katakana_multiplier = penalty_config_.katakana_multiplier;
    slim_cfg.hiragana_multiplier = penalty_config_.hiragana_multiplier;
    slim_cfg.hiragana_length_power = penalty_config_.hiragana_length_power;
  }
  return ComputeScriptMultiplierImpl(text, slim_cfg);
}

std::vector<GruRewriter::BeamPathSnapshot> GruRewriter::GetLastBeamPathsForSpan(
    const Segments& segments, size_t span_start, size_t span_end) const {
  std::vector<BeamPathSnapshot> result;
  if (span_start >= span_end || span_end > segments.segments_size()) {
    return result;
  }

  std::vector<StoredBeamPath> snapshot_paths;
  size_t rel_start = 0;
  size_t rel_end = 0;
  {
    absl::MutexLock bl(beam_mutex_);
    if (last_beam_paths_.empty() || span_start < last_beam_start_seg_idx_ ||
        span_end > last_beam_start_seg_idx_ + last_beam_keys_.size()) {
      return result;
    }
    rel_start = span_start - last_beam_start_seg_idx_;
    rel_end = span_end - last_beam_start_seg_idx_;
    for (size_t seg_idx = span_start; seg_idx < span_end; ++seg_idx) {
      if (segments.segment(seg_idx).key() !=
          last_beam_keys_[seg_idx - last_beam_start_seg_idx_]) {
        return result;
      }
    }
    snapshot_paths = last_beam_paths_;
  }

  const size_t span_len = span_end - span_start;
  for (const StoredBeamPath& sp : snapshot_paths) {
    if (rel_end > sp.segment_values.size()) {
      continue;
    }
    BeamPathSnapshot out;
    out.segment_values.reserve(span_len);
    bool valid = true;
    for (size_t offset = 0; offset < span_len; ++offset) {
      const Segment& seg = segments.segment(span_start + offset);
      const std::string& val = sp.segment_values[rel_start + offset];
      int32_t matched_cost = 0;
      bool found = false;
      for (size_t ci = 0; ci < seg.candidates_size(); ++ci) {
        if (seg.candidate(ci).value == val) {
          matched_cost = seg.candidate(ci).cost;
          found = true;
          break;
        }
      }
      if (!found) {
        valid = false;
        break;
      }
      out.segment_values.push_back(val);
      out.text.append(val);
      out.total_viterbi_cost += matched_cost;
      if (rel_start + offset < sp.segment_penalties.size()) {
        out.total_penalty += sp.segment_penalties[rel_start + offset];
      }
    }
    if (!valid || out.text.empty()) {
      continue;
    }
    bool duplicate = false;
    for (const auto& existing : result) {
      if (existing.text == out.text) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      result.push_back(std::move(out));
    }
  }
  return result;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
GruRewriter::CheckResizeSegmentsRequest(const ConversionRequest& request,
                                        const Segments& segments) const {
  if (!CanCheckConversionResegmentation(request, segments,
                                        /*allow_when_resized=*/false)) {
    return std::nullopt;
  }

  // Merge segments when typing inline command keywords ("profile", "instant",
  // "engine", "zenzai") in Japanese Romaji mode if they were split.
  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  if (!is_live_conversion && segments.conversion_segments_size() > 1) {
    const std::string raw_input = request.composer().GetLength() > 0
                                      ? request.composer().GetRawString()
                                      : std::string();
    std::string concat_key;
    size_t total_char_len = 0;
    for (size_t i = 0; i < segments.conversion_segments_size(); ++i) {
      const absl::string_view k = segments.conversion_segment(i).key();
      concat_key.append(k.data(), k.size());
      total_char_len += Util::CharsLen(k);
    }
    if ((raw_input == "profile" || raw_input == "instant" ||
         raw_input == "engine" || raw_input == "zenzai" ||
         concat_key == "pろふぃぇ" || concat_key == "ｐろふぃぇ" ||
         concat_key == "いんsたんt" || concat_key == "いんｓたんｔ" ||
         concat_key == "ぷろふぁいる" || concat_key == "いんすたんと" ||
         concat_key == "えんじん" || concat_key == "ぜんざい" ||
         concat_key == "えんぎね") &&
        total_char_len > 0 && total_char_len <= 255) {
      ResizeSegmentsRequest resize_req;
      resize_req.segment_index = 0;
      resize_req.segment_sizes[0] = static_cast<uint8_t>(total_char_len);
      return resize_req;
    }
  }

  if (ShouldYieldToZenzai(request, segments)) {
    return std::nullopt;
  }

  double alpha_base = 800.0;
  bool enable_auto_alpha = true;
  const std::optional<GruPenaltyConfig> penalty_config =
      PrepareResegmentationConfig(&request.context(), &alpha_base,
                                  &enable_auto_alpha);
  if (!penalty_config.has_value()) {
    return std::nullopt;
  }

  const std::string hist_prefix = GetHistoryPrefix(&request, segments);
  const size_t start_seg_idx = segments.history_segments_size();

  auto result = EvaluateResegmentation(
      segments, start_seg_idx, hist_prefix, *penalty_config, alpha_base,
      enable_auto_alpha);
  if (!result.has_value()) {
    return std::nullopt;
  }

  return BuildResizeSegmentsRequest(0, result->new_sizes);
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
GruRewriter::CheckAdditionalResizeSegmentsRequest(
    const ConversionRequest& request, const Segments& segments) const {
  if (!CanCheckConversionResegmentation(request, segments,
                                        /*allow_when_resized=*/true)) {
    return std::nullopt;
  }

  if (ShouldYieldToZenzai(request, segments)) {
    return std::nullopt;
  }

  double alpha_base = 800.0;
  bool enable_auto_alpha = true;
  const std::optional<GruPenaltyConfig> penalty_config =
      PrepareResegmentationConfig(&request.context(), &alpha_base,
                                  &enable_auto_alpha);
  if (!penalty_config.has_value()) {
    return std::nullopt;
  }

  std::string running_prefix = GetHistoryPrefix(&request, segments);
  const size_t history_size = segments.history_segments_size();
  const size_t total_size = segments.segments_size();

  auto is_resegmentable_free = [](const Segment& seg) {
    return seg.segment_type() == Segment::FREE && !ShouldBypassSegment(seg);
  };

  for (size_t idx = history_size; idx < total_size;) {
    const Segment& seg = segments.segment(idx);
    if (!is_resegmentable_free(seg)) {
      running_prefix.append(SegmentTopText(seg));
      ++idx;
      continue;
    }

    const size_t span_start = idx;
    while (idx < total_size && is_resegmentable_free(segments.segment(idx))) {
      ++idx;
    }
    const size_t span_end = idx;

    auto result = EvaluateResegmentation(
        segments, span_start, running_prefix, *penalty_config, alpha_base,
        enable_auto_alpha, static_cast<size_t>(-1), 0, span_end);
    if (result.has_value()) {
      return BuildResizeSegmentsRequest(span_start - history_size,
                                        result->new_sizes);
    }

    for (size_t j = span_start; j < span_end; ++j) {
      running_prefix.append(SegmentTopText(segments.segment(j)));
    }
  }

  return std::nullopt;
}

std::optional<GruRewriter::ResegmentResult> GruRewriter::EvaluateResegmentation(
    const Segments& segments,
    size_t start_seg_idx,
    const std::string& prefix_context,
    const GruPenaltyConfig& penalty_config,
    double alpha,
    bool enable_auto_alpha,
    size_t focused_seg_idx,
    int focused_cand_idx,
    size_t end_seg_idx) const {
  if (immutable_converter_ == nullptr) {
    return std::nullopt;
  }

  const size_t num_total = std::min(end_seg_idx, segments.segments_size());
  if (start_seg_idx >= num_total) {
    return std::nullopt;
  }

  std::string target_key;
  std::vector<uint8_t> default_sizes;
  for (size_t i = start_seg_idx; i < num_total; ++i) {
    const Segment& seg = segments.segment(i);
    if (ShouldBypassSegment(seg)) {
      return std::nullopt;
    }
    target_key.append(seg.key());
    const size_t seg_char_len = Util::CharsLen(seg.key());
    if (seg_char_len == 0 || seg_char_len > 255) {
      return std::nullopt;
    }
    default_sizes.push_back(static_cast<uint8_t>(seg_char_len));
  }

  const size_t total_char_len = Util::CharsLen(target_key);
  if (total_char_len < 3 || total_char_len > 60) {
    return std::nullopt;
  }

  // Build simulation Segments
  Segments tmp_segments;
  size_t target_conv_char_offset = 0;
  const size_t hist_size = segments.history_segments_size();
  for (size_t i = 0; i < start_seg_idx; ++i) {
    Segment* copy_seg = tmp_segments.add_segment();
    *copy_seg = segments.segment(i);
    copy_seg->set_segment_type(i < hist_size ? Segment::HISTORY
                                             : Segment::FIXED_VALUE);
    if (i == focused_seg_idx && focused_cand_idx > 0 &&
        focused_cand_idx < copy_seg->candidates_size()) {
      copy_seg->move_candidate(focused_cand_idx, 0);
    }
    if (i >= segments.history_segments_size()) {
      target_conv_char_offset += Util::CharsLen(segments.segment(i).key());
    }
  }
  Segment* target_seg = tmp_segments.add_segment();
  target_seg->set_key(target_key);
  target_seg->set_segment_type(Segment::FREE);
  tmp_segments.set_atomic_romaji_spans(converter::SliceAtomicRomajiSpans(
      segments.atomic_romaji_spans(), 0,
      target_conv_char_offset + total_char_len));
  const std::vector<std::pair<size_t, size_t>> target_atomic_spans =
      converter::SliceAtomicRomajiSpans(segments.atomic_romaji_spans(),
                                        target_conv_char_offset,
                                        total_char_len);

  ConversionOptions options;
  options.request_type = RequestType::PREDICTION;
  options.create_partial_candidates = false;
  constexpr size_t kMaxCandidatesForResegment = 8;
  options.max_conversion_candidates_size = kMaxCandidatesForResegment;

  if (!immutable_converter_->Convert(options, &tmp_segments)) {
    return std::nullopt;
  }

  if (tmp_segments.segments_size() <= start_seg_idx) {
    return std::nullopt;
  }
  const Segment& sim_seg = tmp_segments.segment(start_seg_idx);
  if (sim_seg.candidates_size() == 0) {
    return std::nullopt;
  }

  absl::ReaderMutexLock rl(mutex_);
  if (!model_ || !model_->is_loaded() || !indexer_) {
    return std::nullopt;
  }

  const gruscorer::GruContext init_context =
      ComputePrefixContext(*model_, *indexer_, prefix_context, "");

  // Evaluate default path cost.
  std::string default_top_text;
  int32_t default_total_cost = 0;
  for (size_t i = start_seg_idx; i < num_total; ++i) {
    const Segment& seg = segments.segment(i);
    if (seg.candidates_size() > 0) {
      default_top_text.append(seg.candidate(0).value);
      default_total_cost += seg.candidate(0).cost;
    }
  }

  double default_eval_score = 1e9;
  if (!default_top_text.empty()) {
    Segment::Candidate default_cand;
    default_cand.value = default_top_text;
    default_cand.cost = default_total_cost;
    const bool is_emoji = IsCandidateEmoji(default_cand);
    const float score = ScoreCandidateWithContext(
        *model_, *indexer_, default_cand, init_context,
        penalty_config);
    const PenaltyResult penalty_res =
        CalculatePenalty(default_cand, is_emoji, penalty_config);
    default_eval_score = static_cast<double>(default_cand.cost) -
                         (alpha * score) + penalty_res.penalty;
  }

  double best_eval_score = default_eval_score;
  std::vector<uint8_t> best_sizes = default_sizes;

  for (int i = 0; i < sim_seg.candidates_size(); ++i) {
    const Segment::Candidate& cand = sim_seg.candidate(i);
    std::vector<uint8_t> cand_sizes;
    size_t cand_sizes_sum = 0;
    for (const auto& inner : cand.inner_segments()) {
      const size_t len = Util::CharsLen(inner.GetKey());
      if (len == 0 || len > 255) {
        cand_sizes.clear();
        break;
      }
      cand_sizes.push_back(static_cast<uint8_t>(len));
      cand_sizes_sum += len;
    }
    if (cand_sizes.empty() || cand_sizes_sum != total_char_len) {
      continue;
    }
    bool splits_atomic_span = false;
    size_t boundary = 0;
    for (size_t bi = 0; bi + 1 < cand_sizes.size(); ++bi) {
      boundary += cand_sizes[bi];
      for (const auto& [span_start, span_len] : target_atomic_spans) {
        if (boundary > span_start && boundary < span_start + span_len) {
          splits_atomic_span = true;
          break;
        }
      }
      if (splits_atomic_span) {
        break;
      }
    }
    if (splits_atomic_span) {
      continue;
    }

    const bool is_emoji = IsCandidateEmoji(cand);
    const float score = ScoreCandidateWithContext(
        *model_, *indexer_, cand, init_context,
        penalty_config);
    const PenaltyResult penalty_res =
        CalculatePenalty(cand, is_emoji, penalty_config);
    const double eval_score =
        static_cast<double>(cand.cost) - (alpha * score) + penalty_res.penalty;

    if (cand_sizes == default_sizes) {
      if (eval_score < default_eval_score) {
        default_eval_score = eval_score;
      }
    }

    if (eval_score < best_eval_score) {
      best_eval_score = eval_score;
      best_sizes = std::move(cand_sizes);
    }
  }

  double effective_threshold = penalty_config.resegment_threshold;
  if (enable_auto_alpha && penalty_config.gru_score_weight > 0.0 && alpha > 0.0) {
    effective_threshold *= (alpha / penalty_config.gru_score_weight);
  }

  if (best_sizes != default_sizes &&
      (default_eval_score - best_eval_score) >= effective_threshold) {
    return ResegmentResult{std::move(best_sizes), default_eval_score - best_eval_score};
  }

  return std::nullopt;
}

}  // namespace mozc
