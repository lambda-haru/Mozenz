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

#include "rewriter/zenzai_rewriter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/strings/unicode.h"
#include "base/util.h"
#include "base/vlog.h"
#include "composer/composer.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "converter/attribute.h"
#include "converter/converter_util.h"
#include "converter/immutable_converter_interface.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "rewriter/english_fallback_rewriter.h"
#include "rewriter/gru_rewriter.h"
#include "rewriter/typo_corrector.h"
#include "zenzai/adaptive_router.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"
#include "zenzai/segment_aligner.h"
#include "zenzai/zenzai_engine.h"

ABSL_FLAG(bool, enable_zenzai_rewriter, false,
          "Enable Zenzai neural kana-kanji rewriter.");
ABSL_FLAG(std::string, zenzai_model_path, "",
          "Path to Zenzai GGUF model file. Empty uses configured/default path.");
ABSL_FLAG(std::string, zenzai_engine_mode, "",
          "Override neural engine routing mode ('auto', 'zenzai', 'gru').");

namespace mozc {
namespace {

constexpr size_t kMaxScoreCacheEntries = 256;
constexpr size_t kMaxGenCacheEntries = 64;
constexpr int32_t kMaxCandidateCostDiff = 4000;
constexpr double kOptionBTop2MaxCostMargin = 2400.0;

bool HasUserSegmentHistoryAttr(const Segment::Candidate& cand) {
  return (cand.attributes &
          converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0;
}

double ComputeCandidateHistoryBonus(const GruPenaltyConfig& config,
                                    const Segment::Candidate& cand) {
  return ComputeEffectiveUserHistoryBonus(config.user_history_bonus,
                                          cand.user_history_count);
}

double ApplyScriptMultiplierToLogProb(float log_prob, double multiplier) {
  if (log_prob >= 0.0f) {
    return static_cast<double>(log_prob);
  }
  return static_cast<double>(log_prob) * std::max(0.0, multiplier);
}

double ComputeCombinedConversionCost(int32_t viterbi_cost, double penalty,
                                     float zenzai_lp, double script_mult,
                                     float gru_delta, double gamma,
                                     double alpha_delta) {
  return static_cast<double>(viterbi_cost) + penalty -
         gamma * ApplyScriptMultiplierToLogProb(zenzai_lp, script_mult) -
         alpha_delta * static_cast<double>(gru_delta);
}

double ComputeWeightedSpanScriptMultiplier(
    const GruRewriter* gru_rewriter, const GruPenaltyConfig& config,
    const std::vector<std::string>& pieces) {
  if (gru_rewriter == nullptr || pieces.empty()) {
    return 1.0;
  }
  double weighted_sum = 0.0;
  size_t total_chars = 0;
  for (const std::string& piece : pieces) {
    const size_t chars = Util::CharsLen(piece);
    if (chars == 0) {
      continue;
    }
    const double mult = GruRewriter::ComputeTextScriptMultiplier(piece, config);
    weighted_sum += static_cast<double>(chars) * mult;
    total_chars += chars;
  }
  if (total_chars == 0) {
    return 1.0;
  }
  return weighted_sum / static_cast<double>(total_chars);
}

struct JapaneseSpan {
  size_t start = 0;
  size_t end = 0;
};

bool IsProtectedPunctuationChar(char32_t cp) {
  switch (cp) {
    case U'、':
    case U'。':
    case U'，':
    case U'．':
    case U'？':
    case U'！':
    case U'「':
    case U'」':
    case U'（':
    case U'）':
    case U'『':
    case U'』':
    case U'【':
    case U'】':
    case U'…':
      return true;
    default:
      return false;
  }
}

bool IsJapanesePunctuationKey(absl::string_view key) {
  if (key.empty()) {
    return false;
  }
  for (ConstChar32Iterator iter(key); !iter.Done(); iter.Next()) {
    switch (iter.Get()) {
      case U'、':
      case U'。':
      case U'，':
      case U'．':
      case U'？':
      case U'！':
      case U'・':
      case U'「':
      case U'」':
      case U'（':
      case U'）':
      case U'『':
      case U'』':
      case U'【':
      case U'】':
      case U'…':
        break;
      default:
        return false;
    }
  }
  return true;
}

std::vector<char32_t> ExtractPunctuationSequence(absl::string_view text) {
  std::vector<char32_t> seq;
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (IsProtectedPunctuationChar(cp)) {
      seq.push_back(cp);
    }
  }
  return seq;
}

bool AreEquivalentPunctuationPair(char32_t a, char32_t b) {
  if (a == b) {
    return true;
  }
  const bool a_comma = (a == U'、' || a == U'，' || a == U',');
  const bool b_comma = (b == U'、' || b == U'，' || b == U',');
  if (a_comma && b_comma) {
    return true;
  }
  const bool a_period = (a == U'。' || a == U'．' || a == U'.');
  const bool b_period = (b == U'。' || b == U'．' || b == U'.');
  return a_period && b_period;
}

// Restores equivalent punctuation variants (e.g. '、' -> '，', '。' -> '．')
// in Zenzai's generated output to match the user's draft punctuation style,
// preserving kanji improvements without clobbering punctuation preferences.
std::string NormalizeOutputPunctuationToMatchDraft(
    absl::string_view draft_text, absl::string_view output_text) {
  const std::vector<char32_t> draft_puncts =
      ExtractPunctuationSequence(draft_text);
  const std::vector<char32_t> out_puncts =
      ExtractPunctuationSequence(output_text);
  if (draft_puncts.empty() || draft_puncts.size() != out_puncts.size()) {
    return std::string(output_text);
  }
  bool any_diff = false;
  for (size_t k = 0; k < draft_puncts.size(); ++k) {
    if (!AreEquivalentPunctuationPair(draft_puncts[k], out_puncts[k])) {
      return std::string(output_text);
    }
    if (draft_puncts[k] != out_puncts[k]) {
      any_diff = true;
    }
  }
  if (!any_diff) {
    return std::string(output_text);
  }
  std::string restored;
  restored.reserve(output_text.size());
  size_t punct_idx = 0;
  for (ConstChar32Iterator iter(output_text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (IsProtectedPunctuationChar(cp) && punct_idx < draft_puncts.size()) {
      Util::CodepointToUtf8Append(draft_puncts[punct_idx++], &restored);
    } else {
      Util::CodepointToUtf8Append(cp, &restored);
    }
  }
  return restored;
}

bool PreservesSegmentPunctuation(absl::string_view seg_key,
                                 absl::string_view orig_top_value,
                                 absl::string_view candidate_text) {
  if (IsJapanesePunctuationKey(seg_key)) {
    return candidate_text == orig_top_value;
  }
  return ExtractPunctuationSequence(orig_top_value) ==
         ExtractPunctuationSequence(candidate_text);
}

// Guards Zenzai Option B / live-review generation against reading-mutating
// rewrites (e.g., "はれ" -> "それ" or "今日の天気は晴れです．" ->
// "今日の天気はそれです．") while preserving legitimate kanji/katakana OOV
// generation (e.g., "はれです" -> "晴れです", "ぜんざい" -> "Zenzai").
bool PreservesReadingForGeneration(absl::string_view reading_key,
                                   absl::string_view candidate_text) {
  auto is_hira_letter = [](char32_t cp) {
    return cp >= 0x3041 && cp <= 0x3096;
  };
  auto is_skip_char = [](char32_t cp) {
    return IsProtectedPunctuationChar(cp) || cp == U' ' || cp == U'\t' ||
           cp == U'\n' || cp == U'\r' || cp == U'　';
  };

  std::string key_core;
  key_core.reserve(reading_key.size());
  bool key_is_pure_hira = true;
  for (ConstChar32Iterator iter(reading_key); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (is_skip_char(cp)) {
      continue;
    }
    if (!is_hira_letter(cp) && cp != U'ー') {
      key_is_pure_hira = false;
    }
    Util::CodepointToUtf8Append(cp, &key_core);
  }
  if (key_core.empty() || !key_is_pure_hira) {
    return true;
  }

  struct Run {
    bool is_hira = false;
    std::string text;
  };
  std::vector<Run> runs;
  std::string gen_core;
  gen_core.reserve(candidate_text.size());
  bool gen_is_pure_hira = true;
  for (ConstChar32Iterator iter(candidate_text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (is_skip_char(cp)) {
      continue;
    }
    const bool hira_letter = is_hira_letter(cp);
    if (!hira_letter && cp != U'ー') {
      gen_is_pure_hira = false;
    }
    Util::CodepointToUtf8Append(cp, &gen_core);
    if (runs.empty() || runs.back().is_hira != hira_letter) {
      runs.push_back(Run{hira_letter, {}});
    }
    Util::CodepointToUtf8Append(cp, &runs.back().text);
  }
  if (gen_core.empty()) {
    return true;
  }
  if (gen_is_pure_hira) {
    return gen_core == key_core;
  }

  size_t pos = 0;
  size_t end_limit = key_core.size();
  size_t start_idx = 0;
  size_t end_idx = runs.size();

  if (runs.front().is_hira) {
    if (!absl::StartsWith(key_core, runs.front().text)) {
      return false;
    }
    pos = runs.front().text.size();
    start_idx = 1;
  }
  if (end_idx > start_idx && runs.back().is_hira) {
    if (key_core.size() < pos + runs.back().text.size() ||
        !absl::EndsWith(key_core, runs.back().text)) {
      return false;
    }
    end_limit = key_core.size() - runs.back().text.size();
    --end_idx;
  }
  for (size_t idx = start_idx; idx < end_idx; ++idx) {
    if (!runs[idx].is_hira) {
      continue;
    }
    const size_t found = key_core.find(runs[idx].text, pos);
    if (found == std::string::npos ||
        found + runs[idx].text.size() > end_limit) {
      return false;
    }
    pos = found + runs[idx].text.size();
  }
  return pos <= end_limit;
}

bool PreservesPunctuationBoundaries(const Segments& segments, size_t span_start,
                                    size_t span_end,
                                    const std::vector<uint8_t>& new_sizes) {
  std::vector<size_t> boundaries;
  boundaries.reserve(new_sizes.size() + 1);
  boundaries.push_back(0);
  size_t acc = 0;
  for (uint8_t sz : new_sizes) {
    acc += sz;
    boundaries.push_back(acc);
  }
  size_t cur_off = 0;
  for (size_t i = span_start; i < span_end; ++i) {
    const Segment& seg = segments.segment(i);
    const size_t len = Util::CharsLen(seg.key());
    const size_t seg_end = cur_off + len;
    if (IsJapanesePunctuationKey(seg.key())) {
      auto it_start =
          std::lower_bound(boundaries.begin(), boundaries.end(), cur_off);
      if (it_start == boundaries.end() || *it_start != cur_off ||
          std::next(it_start) == boundaries.end() ||
          *std::next(it_start) != seg_end) {
        return false;
      }
    }
    cur_off = seg_end;
  }
  return true;
}

bool IsSpanCandidateSegment(const Segment& seg, bool only_free,
                            bool allow_fixed_value,
                            bool* out_has_hiragana) {
  if (only_free && seg.segment_type() != Segment::FREE) {
    return false;
  }
  if (allow_fixed_value && seg.segment_type() != Segment::FIXED_VALUE) {
    return false;
  }
  if (!allow_fixed_value && seg.segment_type() == Segment::FIXED_VALUE) {
    return false;
  }
  if (seg.candidates_size() > 0) {
    const uint32_t attrs = seg.candidate(0).attributes;
    if ((attrs & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      return false;
    }
    const bool is_score_english_commit =
        allow_fixed_value &&
        (attrs & converter::Attribute::ENGLISH) != 0 &&
        (attrs & converter::Attribute::NO_HISTORY_LEARNING) != 0;
    if ((attrs & converter::Attribute::DISABLE_RESCORING) != 0 &&
        !is_score_english_commit) {
      return false;
    }
    if (!allow_fixed_value &&
        (attrs & converter::Attribute::TYPING_CORRECTION) != 0) {
      return false;
    }
  }
  const bool has_hiragana = Util::ContainsScriptType(seg.key(), Util::HIRAGANA);
  if (!has_hiragana && !IsJapanesePunctuationKey(seg.key())) {
    return false;
  }
  if (out_has_hiragana != nullptr) {
    *out_has_hiragana = has_hiragana;
  }
  return true;
}

std::string SegmentTopText(const Segment& seg) {
  if (seg.candidates_size() > 0) {
    return seg.candidate(0).value;
  }
  return std::string(seg.key());
}

std::vector<JapaneseSpan> ExtractJapaneseSpans(const Segments& segments,
                                               size_t start_seg_idx,
                                               bool only_free,
                                               bool allow_fixed_value) {
  std::vector<JapaneseSpan> spans;
  const size_t total = segments.segments_size();
  for (size_t i = start_seg_idx; i < total;) {
    const Segment& cur = segments.segment(i);
    if (!allow_fixed_value && cur.candidates_size() > 0) {
      const size_t cur_span = std::max<size_t>(
          1, cur.candidate(0).effective_converted_segment_count());
      const bool is_typo = (cur.candidate(0).attributes &
                            converter::Attribute::TYPING_CORRECTION) != 0;
      if (cur_span > 1 || is_typo) {
        i += std::min(cur_span, total - i);
        continue;
      }
    }
    bool seg_has_hiragana = false;
    if (!IsSpanCandidateSegment(cur, only_free, allow_fixed_value,
                                &seg_has_hiragana)) {
      ++i;
      continue;
    }
    const size_t span_start = i;
    bool any_hiragana = seg_has_hiragana;
    ++i;
    while (i < total) {
      const Segment& next_seg = segments.segment(i);
      if (!allow_fixed_value && next_seg.candidates_size() > 0 &&
          (next_seg.candidate(0).effective_converted_segment_count() > 1 ||
           (next_seg.candidate(0).attributes &
            converter::Attribute::TYPING_CORRECTION) != 0)) {
        break;
      }
      bool cur_has_hiragana = false;
      if (!IsSpanCandidateSegment(next_seg, only_free, allow_fixed_value,
                                  &cur_has_hiragana)) {
        break;
      }
      any_hiragana |= cur_has_hiragana;
      ++i;
    }
    if (any_hiragana) {
      spans.push_back({span_start, i});
    }
  }
  return spans;
}

std::string BuildInitialLeftContext(const ConversionRequest* request,
                                    const Segments& segments) {
  std::string best;
  if (segments.history_segments_size() > 0) {
    best = segments.history_value();
  }
  auto consider = [&](absl::string_view cand) {
    if (cand.empty()) {
      return;
    }
    if (best.empty()) {
      best.assign(cand.data(), cand.size());
      return;
    }
    if (cand.size() > best.size() && absl::EndsWith(cand, best)) {
      best.assign(cand.data(), cand.size());
    }
  };
  if (request != nullptr && request->context().has_preceding_text()) {
    consider(request->GetSurroundingContext().first);
  }
  consider(segments.preceding_text());
  return best;
}

std::string BuildSpanLeftContext(const ConversionRequest* request,
                                 const Segments& segments, size_t span_start,
                                 size_t override_seg_idx = static_cast<size_t>(-1),
                                 int override_cand_idx = 0) {
  std::string left = BuildInitialLeftContext(request, segments);
  const size_t hist_size = segments.history_segments_size();
  for (size_t i = hist_size; i < span_start;) {
    const Segment& seg = segments.segment(i);
    size_t step = 1;
    if (i == override_seg_idx && override_cand_idx >= 0 &&
        override_cand_idx < static_cast<int>(seg.candidates_size())) {
      const auto& chosen = seg.candidate(override_cand_idx);
      left.append(chosen.value);
      step = chosen.effective_converted_segment_count();
    } else {
      left.append(SegmentTopText(seg));
      if (seg.candidates_size() > 0) {
        step = seg.candidate(0).effective_converted_segment_count();
      }
    }
    i += step;
  }
  return left;
}

std::string BuildSpanRightContext(const ConversionRequest* request,
                                  const Segments& segments, size_t span_end) {
  std::string right;
  bool reached_end = true;
  for (size_t i = span_end; i < segments.segments_size();) {
    const Segment& seg = segments.segment(i);
    const bool anchored =
        (seg.segment_type() == Segment::FIXED_VALUE) ||
        (seg.candidates_size() > 0 &&
         (seg.candidate(0).attributes &
          converter::Attribute::DISABLE_RESCORING) != 0);
    if (!anchored) {
      reached_end = false;
      break;
    }
    right.append(SegmentTopText(seg));
    const size_t step =
        (seg.candidates_size() > 0)
            ? seg.candidate(0).effective_converted_segment_count()
            : 1;
    i += step;
  }
  if (reached_end && request != nullptr &&
      request->context().has_following_text()) {
    right.append(request->GetSurroundingContext().second);
  }
  return right;
}

zenzai::PromptInput BuildSpanPromptInput(
    const ConversionRequest* request, const Segments& segments,
    const JapaneseSpan& span, const GruPenaltyConfig& cfg,
    size_t override_seg_idx = static_cast<size_t>(-1),
    int override_cand_idx = 0) {
  zenzai::PromptInput prompt;
  for (size_t i = span.start; i < span.end;) {
    const Segment& seg = segments.segment(i);
    size_t step = 1;
    if (seg.candidates_size() > 0) {
      const auto& c0 = seg.candidate(0);
      step = std::max<size_t>(1, c0.effective_converted_segment_count());
      if (((c0.attributes & converter::Attribute::TYPING_CORRECTION) != 0 ||
           step > 1) &&
          !c0.key.empty()) {
        prompt.reading_hiragana.append(c0.key);
      } else {
        const absl::string_view k = seg.key();
        prompt.reading_hiragana.append(k.data(), k.size());
      }
    } else {
      const absl::string_view k = seg.key();
      prompt.reading_hiragana.append(k.data(), k.size());
    }
    i += std::min(step, span.end - i);
  }
  prompt.left_context = BuildSpanLeftContext(
      request, segments, span.start, override_seg_idx, override_cand_idx);
  prompt.right_context = BuildSpanRightContext(request, segments, span.end);
  prompt.profile = cfg.zenzai_profile;
  prompt.topic = cfg.zenzai_topic;
  prompt.style = cfg.zenzai_style;
  prompt.preference = cfg.zenzai_preference;
  prompt.version = zenzai::ParsePromptVersion(cfg.zenzai_prompt_version);
  prompt.max_left_context_chars =
      static_cast<size_t>(std::max<int32_t>(0, cfg.zenzai_max_left_context_chars));
  prompt.max_right_context_chars =
      static_cast<size_t>(std::max<int32_t>(0, cfg.zenzai_max_right_context_chars));
  return prompt;
}

bool SplitsAtomicSpan(const std::vector<uint8_t>& sizes,
                      const std::vector<std::pair<size_t, size_t>>& spans) {
  size_t boundary = 0;
  for (size_t i = 0; i + 1 < sizes.size(); ++i) {
    boundary += sizes[i];
    for (const auto& [span_start, span_len] : spans) {
      if (boundary > span_start && boundary < span_start + span_len) {
        return true;
      }
    }
  }
  return false;
}

// Keeps non-structural TYPING_CORRECTION suggestions directly underneath
// Top-1 (indices 1..2) after Zenzai reranks the original reading's candidates.
bool PinNonTop1TypoCandidates(Segment* seg) {
  if (seg == nullptr || seg->candidates_size() <= 1 ||
      (seg->candidate(0).attributes & converter::Attribute::TYPING_CORRECTION) !=
          0) {
    return false;
  }
  bool moved = false;
  size_t pin_pos = 1;
  for (size_t ci = 1; ci < seg->candidates_size() && pin_pos <= 2; ++ci) {
    if ((seg->candidate(ci).attributes &
         converter::Attribute::TYPING_CORRECTION) != 0) {
      if (ci != pin_pos) {
        seg->move_candidate(static_cast<int>(ci), static_cast<int>(pin_pos));
        moved = true;
      }
      ++pin_pos;
    }
  }
  return moved;
}

int32_t ComputeSegmentMinCost(const Segment& seg) {
  int32_t min_cost = std::numeric_limits<int32_t>::max();
  const size_t limit = std::min<size_t>(seg.candidates_size(), 16);
  for (size_t i = 0; i < limit; ++i) {
    const auto& cand = seg.candidate(i);
    if ((cand.attributes & (converter::Attribute::COMMAND_CANDIDATE |
                            converter::Attribute::TYPING_CORRECTION)) != 0) {
      continue;
    }
    min_cost = std::min(min_cost, cand.cost);
  }
  return min_cost == std::numeric_limits<int32_t>::max() ? 0 : min_cost;
}

bool IsCandidateWithinCostDiff(const Segment::Candidate& cand,
                               int32_t min_cost) {
  if ((cand.attributes &
       converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0) {
    return true;
  }
  return cand.cost <= min_cost + kMaxCandidateCostDiff;
}

bool HasUserSegmentHistory(const Segment& seg) {
  return seg.candidates_size() > 0 &&
         (seg.candidate(0).attributes &
          converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0;
}

void UpdateZenzaiCandidateDescription(Segment::Candidate* cand, float zenzai_lp,
                                      float gru_delta, double combined_cost,
                                      absl::string_view tag_prefix = "ZENZ:",
                                      bool has_user_history = false,
                                      double history_bonus = 0.0,
                                      uint32_t user_history_count = 0) {
  if (cand == nullptr) {
    return;
  }
  std::string hist_tag;
  if (has_user_history) {
    const uint32_t disp_count = std::max<uint32_t>(1, user_history_count);
    hist_tag =
        (history_bonus > 0.0)
            ? absl::StrFormat("[HIST-%.0f(x%u)]", history_bonus, disp_count)
            : absl::StrFormat("[HIST(x%u)]", disp_count);
  }
  std::string tag =
      (std::abs(gru_delta) >= 1e-3f)
          ? absl::StrFormat("%s%.2f[Δ:%+.2f]%s[E:%.0f]", tag_prefix, zenzai_lp,
                            gru_delta, hist_tag, combined_cost)
          : absl::StrFormat("%s%.2f%s[E:%.0f]", tag_prefix, zenzai_lp,
                            hist_tag, combined_cost);

  size_t pos = cand->description.find("ZENZ-GEN:");
  if (pos == std::string::npos) {
    pos = cand->description.find("ZENZ:");
  }
  if (pos != std::string::npos) {
    const size_t end_pos = cand->description.find(' ', pos);
    if (end_pos != std::string::npos) {
      cand->description.replace(pos, end_pos - pos, tag);
    } else {
      cand->description.replace(pos, std::string::npos, tag);
    }
  } else if (cand->description.empty()) {
    cand->description = std::move(tag);
  } else {
    cand->description = absl::StrCat(cand->description, " ", tag);
  }
}

bool ShouldTriggerGenerationFallback(const GruPenaltyConfig& cfg,
                                     bool is_live_conversion,
                                     size_t reading_chars,
                                     float best_zenzai_lp,
                                     int32_t max_seg_min_cost, bool timed_out,
                                     int32_t remaining_ms) {
  if (!cfg.enable_zenzai_generation_fallback ||
      (is_live_conversion && !cfg.enable_zenzai_live_generation_fallback) ||
      timed_out || remaining_ms < 25 || reading_chars < 2 ||
      (is_live_conversion && reading_chars > 24)) {
    return false;
  }
  const bool poor_fit =
      (best_zenzai_lp <= -2.5f) &&
      ((static_cast<double>(best_zenzai_lp) /
        static_cast<double>(reading_chars)) <=
       cfg.zenzai_gen_trigger_log_prob_per_char);
  const bool high_cost =
      (max_seg_min_cost >= cfg.zenzai_gen_trigger_viterbi_cost);
  return poor_fit || high_cost;
}

Segment::Candidate MakeSyntheticCandidate(const Segment* seg,
                                          absl::string_view piece,
                                          int32_t fallback_cost) {
  Segment::Candidate cand;
  cand.key = std::string(seg->key());
  cand.content_key = cand.key;
  cand.value = std::string(piece);
  cand.content_value = cand.value;
  cand.cost = fallback_cost;
  cand.wcost = fallback_cost;
  cand.attributes = converter::Attribute::CONTEXT_SENSITIVE;
  if (seg->candidates_size() > 0) {
    const Segment::Candidate& ref = seg->candidate(0);
    cand.lid = ref.lid;
    cand.rid = ref.rid;
  }
  return cand;
}

// Places `piece` at `target_pos` (0 for Top-1 promotion, 1 for Top-2 insertion)
// inside `seg`. Returns the candidate index where `piece` now resides, or -1 if
// no placement was performed (e.g., target_pos == 1 when already at index 0).
int MoveOrInsertGeneratedPiece(Segment* seg, absl::string_view piece,
                                 int32_t fallback_cost, int target_pos,
                                 bool* out_modified) {
  if (seg == nullptr || piece.empty()) {
    return -1;
  }
  const int n = static_cast<int>(seg->candidates_size());
  if (n > 0 && seg->candidate(0).value == piece) {
    return (target_pos == 0) ? 0 : -1;
  }
  for (int ci = 1; ci < n; ++ci) {
    const auto& cand = seg->candidate(ci);
    if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      continue;
    }
    if (cand.value == piece) {
      if (target_pos == 1 && ci == 1) {
        return 1;
      }
      seg->move_candidate(ci, target_pos);
      seg->mutable_candidate(target_pos)->attributes |=
          converter::Attribute::CONTEXT_SENSITIVE;
      if (out_modified != nullptr) {
        *out_modified = true;
      }
      return target_pos;
    }
  }

  const Segment::Candidate snapshot =
      MakeSyntheticCandidate(seg, piece, fallback_cost);
  const int insert_pos = std::clamp(target_pos, 0, n);
  Segment::Candidate* ins = seg->insert_candidate(insert_pos);
  if (ins == nullptr) {
    return -1;
  }
  *ins = snapshot;
  if (out_modified != nullptr) {
    *out_modified = true;
  }
  return insert_pos;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
BuildResizeSegmentsRequest(size_t conv_seg_index,
                           const std::vector<uint8_t>& new_sizes) {
  RewriterInterface::ResizeSegmentsRequest req;
  if (new_sizes.empty() || new_sizes.size() > req.segment_sizes.size()) {
    return std::nullopt;
  }
  req.segment_index = conv_seg_index;
  for (size_t i = 0; i < new_sizes.size(); ++i) {
    req.segment_sizes[i] = new_sizes[i];
  }
  return req;
}

bool MatchesEngineCommand(const ConversionRequest& request,
                          const Segment& seg) {
  const absl::string_view key = seg.key();
  if (key == "えんじん" || key == "エンジン" || key == "engine" ||
      key == "ぜんざい" || key == "ゼンザイ" || key == "zenzai" ||
      key == "えんぎね") {
    return true;
  }
  if (request.composer().GetLength() > 0) {
    const std::string raw = request.composer().GetRawString();
    if (raw == "engine" || raw == "zenzai") {
      return true;
    }
  }
  for (size_t i = 0; i < seg.candidates_size(); ++i) {
    const absl::string_view val = seg.candidate(i).value;
    if (val == "エンジン" || val == "えんじん" || val == "engine" ||
        val == "ゼンザイ" || val == "ぜんざい" || val == "zenzai") {
      return true;
    }
  }
  return false;
}

bool MaybeInjectEngineSwitchCommands(const ConversionRequest& request,
                                     Segments* segments,
                                     zenzai::EngineMode active_mode) {
  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  if (is_live_conversion || request.options().skip_slow_rewriters ||
      segments == nullptr || segments->conversion_segments_size() != 1) {
    return false;
  }

  Segment* seg = segments->mutable_conversion_segment(0);
  if (!MatchesEngineCommand(request, *seg)) {
    return false;
  }

  constexpr absl::string_view kAutoCmd = "Mozenz: エンジン切替 [auto]";
  constexpr absl::string_view kZenzaiCmd = "Mozenz: エンジン切替 [zenzai]";
  constexpr absl::string_view kGruCmd = "Mozenz: エンジン切替 [gru]";

  for (size_t i = 0; i < seg->candidates_size(); ++i) {
    if (seg->candidate(i).value == kAutoCmd) {
      return false;
    }
  }

  const absl::string_view key = seg->key();
  auto add_cmd = [&](absl::string_view val, const std::string& desc) {
    Segment::Candidate* cand = seg->add_candidate();
    cand->value = std::string(val);
    cand->content_value = std::string(val);
    cand->key = std::string(key);
    cand->content_key = std::string(key);
    cand->description = desc;
    cand->cost = 100000;
    cand->attributes |= (converter::Attribute::NO_LEARNING |
                         converter::Attribute::COMMAND_CANDIDATE |
                         converter::Attribute::NO_VARIANTS_EXPANSION);
  };

  auto tag = [&](zenzai::EngineMode m, absl::string_view base_desc) {
    if (m == active_mode) {
      return absl::StrFormat("%s (現在有効)", base_desc);
    }
    return std::string(base_desc);
  };

  add_cmd(kAutoCmd,
          tag(zenzai::EngineMode::kAuto,
              "自動切替 (Live: GRU+Zenzai適応 / 通常変換: Zenzai再ランキング)"));
  add_cmd(kZenzaiCmd,
          tag(zenzai::EngineMode::kZenzai, "常に Zenzai ニューラル変換を使用"));
  add_cmd(kGruCmd,
          tag(zenzai::EngineMode::kGru, "高速な GRU スコアラーのみを使用"));
  return true;
}

std::string FirstUtf8Char(absl::string_view text) {
  if (text.empty()) {
    return "";
  }
  return std::string(Util::Utf8SubString(text, 0, 1));
}

}  // namespace

ZenzaiRewriter::ZenzaiRewriter(
    const ImmutableConverterInterface* immutable_converter,
    const GruRewriter* gru_rewriter)
    : immutable_converter_(immutable_converter),
      gru_rewriter_(gru_rewriter),
      engine_(std::make_unique<zenzai::LlamaZenzaiEngine>()) {}

ZenzaiRewriter::ZenzaiRewriter(
    const ImmutableConverterInterface* immutable_converter,
    const GruRewriter* gru_rewriter,
    std::unique_ptr<zenzai::ZenzaiEngineInterface> engine)
    : immutable_converter_(immutable_converter),
      gru_rewriter_(gru_rewriter),
      engine_(std::move(engine)) {}

ZenzaiRewriter::~ZenzaiRewriter() { SavePersonalNgramIfDirtyUnlocked(); }

void ZenzaiRewriter::ClearCacheLocked() const {
  score_cache_index_.clear();
  score_cache_.clear();
  gen_cache_index_.clear();
  gen_cache_.clear();
}

std::optional<float> ZenzaiRewriter::LookupScoreCacheLocked(
    absl::string_view prompt, absl::string_view candidate,
    uint64_t epoch) const {
  auto map_it = score_cache_index_.find(std::make_pair(prompt, candidate));
  if (map_it == score_cache_index_.end()) {
    return std::nullopt;
  }
  auto list_it = map_it->second;
  if (list_it->ngram_epoch != epoch) {
    return std::nullopt;
  }
  const float lp = list_it->log_prob;
  score_cache_.splice(score_cache_.begin(), score_cache_, list_it);
  return lp;
}

void ZenzaiRewriter::StoreScoreCacheLocked(std::string prompt,
                                           std::string candidate,
                                           uint64_t epoch,
                                           float log_prob) const {
  auto map_it = score_cache_index_.find(
      std::make_pair(absl::string_view(prompt), absl::string_view(candidate)));
  if (map_it != score_cache_index_.end()) {
    auto list_it = map_it->second;
    list_it->ngram_epoch = epoch;
    list_it->log_prob = log_prob;
    score_cache_.splice(score_cache_.begin(), score_cache_, list_it);
    return;
  }
  score_cache_.push_front(
      {std::move(prompt), std::move(candidate), epoch, log_prob});
  auto it = score_cache_.begin();
  score_cache_index_.emplace(
      std::make_pair(absl::string_view(it->prompt),
                     absl::string_view(it->candidate)),
      it);
  while (score_cache_.size() > kMaxScoreCacheEntries) {
    const auto& back = score_cache_.back();
    score_cache_index_.erase(std::make_pair(absl::string_view(back.prompt),
                                            absl::string_view(back.candidate)));
    score_cache_.pop_back();
  }
}

const ZenzaiRewriter::GenCacheEntry* ZenzaiRewriter::LookupGenCacheLocked(
    absl::string_view prompt, uint64_t epoch) const {
  auto map_it = gen_cache_index_.find(prompt);
  if (map_it == gen_cache_index_.end()) {
    return nullptr;
  }
  auto list_it = map_it->second;
  if (list_it->ngram_epoch != epoch) {
    return nullptr;
  }
  gen_cache_.splice(gen_cache_.begin(), gen_cache_, list_it);
  return &(*list_it);
}

void ZenzaiRewriter::StoreGenCacheLocked(std::string prompt, uint64_t epoch,
                                         bool ok, std::string output_text,
                                         float sum_log_prob) const {
  auto map_it = gen_cache_index_.find(absl::string_view(prompt));
  if (map_it != gen_cache_index_.end()) {
    auto list_it = map_it->second;
    list_it->ngram_epoch = epoch;
    list_it->ok = ok;
    list_it->output_text = std::move(output_text);
    list_it->sum_log_prob = sum_log_prob;
    gen_cache_.splice(gen_cache_.begin(), gen_cache_, list_it);
    return;
  }
  gen_cache_.push_front(
      {std::move(prompt), epoch, ok, std::move(output_text), sum_log_prob});
  auto it = gen_cache_.begin();
  gen_cache_index_.emplace(absl::string_view(it->prompt), it);
  while (gen_cache_.size() > kMaxGenCacheEntries) {
    const auto& back = gen_cache_.back();
    gen_cache_index_.erase(absl::string_view(back.prompt));
    gen_cache_.pop_back();
  }
}

std::string ZenzaiRewriter::ResolveModelPathCachedLocked() const {
  const std::string configured_model_path =
      !effective_config_.zenzai_model_path.empty()
          ? effective_config_.zenzai_model_path
          : absl::GetFlag(FLAGS_zenzai_model_path);
  if (!cached_model_path_valid_ ||
      cached_configured_model_path_ != configured_model_path) {
    cached_configured_model_path_ = configured_model_path;
    cached_resolved_model_path_ =
        config::GruConfigManager::ResolveZenzaiModelFilePath(
            configured_model_path);
    cached_model_path_valid_ = true;
  }
  return cached_resolved_model_path_;
}

std::string ZenzaiRewriter::ResolveNgramPathCachedLocked() const {
  if (!cached_ngram_path_valid_ || cached_ngram_profile_ != active_profile_ ||
      cached_configured_ngram_path_ !=
          effective_config_.zenzai_user_ngram_path) {
    cached_ngram_profile_ = active_profile_;
    cached_configured_ngram_path_ = effective_config_.zenzai_user_ngram_path;
    cached_resolved_ngram_path_ =
        !cached_configured_ngram_path_.empty()
            ? cached_configured_ngram_path_
            : config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
                  active_profile_);
    cached_ngram_path_valid_ = true;
  }
  return cached_resolved_ngram_path_;
}

bool ZenzaiRewriter::SavePersonalNgramIfDirtyUnlocked() const {
  absl::MutexLock io_lock(io_mutex_);
  std::string save_path;
  uint64_t save_epoch = 0;
  {
    absl::MutexLock l(mutex_);
    if (!ngram_dirty_ || user_ngram_path_.empty()) {
      return true;
    }
    save_path = user_ngram_path_;
    save_epoch = personal_ngram_epoch_;
  }
  if (!personal_ngram_.Save(save_path)) {
    return false;
  }
  {
    absl::MutexLock l(mutex_);
    if (user_ngram_path_ == save_path && personal_ngram_epoch_ == save_epoch) {
      ngram_dirty_ = false;
      unsaved_ngram_updates_ = 0;
      loaded_has_ngram_file_ = true;
      last_ngram_exists_check_time_ = absl::InfinitePast();
    }
  }
  return true;
}

void ZenzaiRewriter::EnsurePersonalNgramLoadedUnlocked() const {
  const uint64_t vocab_fp = engine_ ? engine_->VocabFingerprint() : 0;

  // Fast path: already loaded for the active profile/path/vocab.
  {
    absl::MutexLock l(mutex_);
    const std::string target_ngram_path = ResolveNgramPathCachedLocked();
    if (ngram_loaded_ && user_ngram_path_ == target_ngram_path &&
        loaded_vocab_fp_ == vocab_fp) {
      if (loaded_has_ngram_file_ && !user_ngram_path_.empty()) {
        const absl::Time now = absl::Now();
        if (last_ngram_exists_check_time_ == absl::InfinitePast() ||
            (now - last_ngram_exists_check_time_) >= absl::Seconds(1)) {
          last_ngram_exists_check_time_ = now;
          std::error_code ec;
          if (!std::filesystem::exists(user_ngram_path_, ec)) {
            const_cast<zenzai::PersonalNgramModel&>(personal_ngram_).Reset();
            const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
                .set_vocab_fingerprint(vocab_fp);
            ngram_dirty_ = false;
            unsaved_ngram_updates_ = 0;
            loaded_has_ngram_file_ = false;
            ++personal_ngram_epoch_;
            last_revert_id_ = 0;
            ClearCacheLocked();
          }
        }
      }
      return;
    }
  }

  // Slow path: serialize disk Save + Load under io_mutex_ without holding mutex_.
  absl::MutexLock io_lock(io_mutex_);
  std::string save_path;
  std::string target_ngram_path;
  {
    absl::MutexLock l(mutex_);
    target_ngram_path = ResolveNgramPathCachedLocked();
    if (ngram_loaded_ && user_ngram_path_ == target_ngram_path &&
        loaded_vocab_fp_ == vocab_fp) {
      return;
    }
    if (ngram_dirty_ && !user_ngram_path_.empty()) {
      save_path = user_ngram_path_;
    }
  }

  if (!save_path.empty()) {
    personal_ngram_.Save(save_path);
  }

  const_cast<zenzai::PersonalNgramModel&>(personal_ngram_).Reset();
  bool file_loaded = false;
  std::error_code exists_ec;
  if (!target_ngram_path.empty() &&
      std::filesystem::exists(target_ngram_path, exists_ec)) {
    if (const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
            .Load(target_ngram_path, vocab_fp)) {
      file_loaded = true;
    } else {
      const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
          .set_vocab_fingerprint(vocab_fp);
    }
  } else {
    const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
        .set_vocab_fingerprint(vocab_fp);
  }

  {
    absl::MutexLock l(mutex_);
    user_ngram_path_ = std::move(target_ngram_path);
    loaded_vocab_fp_ = vocab_fp;
    ngram_loaded_ = true;
    ngram_dirty_ = false;
    unsaved_ngram_updates_ = 0;
    loaded_has_ngram_file_ = file_loaded;
    last_ngram_exists_check_time_ = absl::InfinitePast();
    ++personal_ngram_epoch_;
    last_revert_id_ = 0;
    ClearCacheLocked();
  }
}

void ZenzaiRewriter::SwitchProfileLocked(
    const std::string& target_profile, const GruPenaltyConfig& root_config,
    bool force_refresh) const {
  const std::string effective =
      target_profile.empty() ? "default" : target_profile;
  if (!force_refresh && config_loaded_ && active_profile_ == effective) {
    return;
  }
  effective_config_ = config::GruConfigManager::GetEffectiveProfileConfig(
      root_config, effective);
  effective_config_.profiles.clear();
  cached_model_path_valid_ = false;
  cached_ngram_path_valid_ = false;

  if (personalization_state_initialized_ &&
      (effective_config_.enable_zenzai_personalization !=
           last_personalization_enabled_ ||
       effective_config_.zenzai_personalization_scale !=
           last_personalization_scale_)) {
    ++personal_ngram_epoch_;
    ClearCacheLocked();
  }
  last_personalization_enabled_ =
      effective_config_.enable_zenzai_personalization;
  last_personalization_scale_ = effective_config_.zenzai_personalization_scale;
  personalization_state_initialized_ = true;

  if (active_profile_ != effective) {
    active_profile_ = effective;
    ngram_loaded_ = false;
  }
}

bool ZenzaiRewriter::RefreshConfigAndProfileLocked(
    const commands::Context* context) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter)) {
    return false;
  }

  const absl::Time now = absl::Now();
  const bool should_check_config =
      (!config_loaded_ ||
       (now - last_config_check_time_) >= absl::Seconds(1));

  if (should_check_config) {
    last_config_check_time_ = now;
    if (config_file_path_.empty()) {
      config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
          absl::GetFlag(FLAGS_gru_config_path), /*allow_in_test=*/false);
    }

    const int64_t current_mtime =
        config::GruConfigManager::GetFileMtime(config_file_path_);
    if (!config_loaded_ || current_mtime != last_config_mtime_) {
      last_config_mtime_ = current_mtime;
      GruPenaltyConfig base;
      base.enable_zenzai_rewriter = absl::GetFlag(FLAGS_enable_zenzai_rewriter);
      base.zenzai_model_path = absl::GetFlag(FLAGS_zenzai_model_path);
      if (!absl::GetFlag(FLAGS_zenzai_engine_mode).empty()) {
        base.neural_engine_mode = absl::GetFlag(FLAGS_zenzai_engine_mode);
      }

      GruPenaltyConfig root_cfg;
      std::error_code ec;
      if (!config_file_path_.empty() &&
          std::filesystem::exists(config_file_path_, ec)) {
        root_cfg =
            config::GruConfigManager::ParseConfigFile(config_file_path_, base);
      } else {
        root_cfg = base;
      }
      config::GruConfigManager::ApplyEnvOverrides(&root_cfg);
      root_config_ = root_cfg;

      const std::string target_profile =
          config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                   context);
      SwitchProfileLocked(target_profile, root_config_, /*force_refresh=*/true);
      config_loaded_ = true;
    } else if (context != nullptr) {
      const std::string target_profile =
          config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                   context);
      SwitchProfileLocked(target_profile, root_config_,
                          /*force_refresh=*/false);
    }
  } else if (context != nullptr) {
    const std::string target_profile =
        config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                 context);
    SwitchProfileLocked(target_profile, root_config_, /*force_refresh=*/false);
  }

  return effective_config_.enable_zenzai_rewriter;
}

bool ZenzaiRewriter::PrepareRuntimeState(const commands::Context* context,
                                         bool ensure_engine_loaded,
                                         RuntimeSnapshot* out_snap,
                                         bool skip_live_non_zenzai) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter)) {
    return false;
  }

  bool need_model_load = false;
  std::string target_model_path;
  int32_t target_threads = 0;
  int32_t target_gpu_layers = -1;
  bool need_ngram_ensure = false;

  {
    absl::MutexLock l(mutex_);
    if (!RefreshConfigAndProfileLocked(context)) {
      return false;
    }
    const std::string mode_override = absl::GetFlag(FLAGS_zenzai_engine_mode);
    const zenzai::EngineMode active_mode = zenzai::ParseEngineMode(
        !mode_override.empty() ? mode_override
                               : effective_config_.neural_engine_mode);
    if (skip_live_non_zenzai && active_mode != zenzai::EngineMode::kZenzai) {
      last_used_zenzai_ = false;
      last_speculative_hit_ = false;
      last_timed_out_ = false;
      return false;
    }

    target_model_path = ResolveModelPathCachedLocked();
    if (ensure_engine_loaded && engine_ && !target_model_path.empty()) {
      need_model_load =
          !engine_->IsLoaded() || loaded_model_path_ != target_model_path ||
          loaded_threads_ != effective_config_.zenzai_threads ||
          loaded_gpu_layers_ != effective_config_.zenzai_gpu_layers;
      target_threads = effective_config_.zenzai_threads;
      target_gpu_layers = effective_config_.zenzai_gpu_layers;
    }

    if (!need_model_load) {
      if (ensure_engine_loaded) {
        const uint64_t vocab_fp = engine_ ? engine_->VocabFingerprint() : 0;
        const std::string target_ngram_path = ResolveNgramPathCachedLocked();
        const bool ngram_ready =
            ngram_loaded_ && user_ngram_path_ == target_ngram_path &&
            loaded_vocab_fp_ == vocab_fp;
        if (ngram_ready) {
          if (loaded_has_ngram_file_ && !user_ngram_path_.empty()) {
            const absl::Time now = absl::Now();
            if (last_ngram_exists_check_time_ == absl::InfinitePast() ||
                (now - last_ngram_exists_check_time_) >= absl::Seconds(1)) {
              last_ngram_exists_check_time_ = now;
              std::error_code ec;
              if (!std::filesystem::exists(user_ngram_path_, ec)) {
                const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
                    .Reset();
                const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
                    .set_vocab_fingerprint(vocab_fp);
                ngram_dirty_ = false;
                unsaved_ngram_updates_ = 0;
                loaded_has_ngram_file_ = false;
                ++personal_ngram_epoch_;
                last_revert_id_ = 0;
                ClearCacheLocked();
              }
            }
          }
          if (out_snap != nullptr) {
            *out_snap = MakeRuntimeSnapshotLocked();
          }
          return true;
        }
        need_ngram_ensure = true;
      } else {
        if (out_snap != nullptr) {
          *out_snap = MakeRuntimeSnapshotLocked();
        }
        return true;
      }
    }
  }

  if (need_model_load && engine_) {
    absl::MutexLock io_lock(io_mutex_);
    bool still_needed = false;
    {
      absl::MutexLock l(mutex_);
      still_needed =
          !engine_->IsLoaded() || loaded_model_path_ != target_model_path ||
          loaded_threads_ != target_threads ||
          loaded_gpu_layers_ != target_gpu_layers;
    }
    if (still_needed) {
      zenzai::ZenzaiModelOptions opts;
      opts.n_threads = target_threads;
      opts.n_gpu_layers = target_gpu_layers;
      if (engine_->LoadModel(target_model_path, opts)) {
        absl::MutexLock l(mutex_);
        loaded_model_path_ = target_model_path;
        loaded_threads_ = target_threads;
        loaded_gpu_layers_ = target_gpu_layers;
        ClearCacheLocked();
      } else {
        LOG(WARNING) << "ZenzaiRewriter: Failed to load GGUF model from "
                     << target_model_path;
      }
    }
    need_ngram_ensure = ensure_engine_loaded;
  }

  if (need_ngram_ensure) {
    EnsurePersonalNgramLoadedUnlocked();
  }

  if (out_snap != nullptr) {
    absl::MutexLock l(mutex_);
    *out_snap = MakeRuntimeSnapshotLocked();
  }
  return true;
}

ZenzaiRewriter::RuntimeSnapshot ZenzaiRewriter::MakeRuntimeSnapshotLocked()
    const {
  RuntimeSnapshot snap;
  snap.config = effective_config_;
  const std::string mode_override = absl::GetFlag(FLAGS_zenzai_engine_mode);
  snap.engine_mode = zenzai::ParseEngineMode(
      !mode_override.empty() ? mode_override
                             : effective_config_.neural_engine_mode);
  snap.router_config.live_latency_budget_ms = static_cast<double>(
      std::max<int32_t>(1, effective_config_.zenzai_live_latency_budget_ms));
  snap.router_config.live_escalation_min_chars = static_cast<size_t>(
      std::max<int32_t>(1, effective_config_.zenzai_live_escalation_min_chars));
  snap.router_config.live_low_confidence_margin =
      effective_config_.zenzai_live_low_confidence_margin;

  snap.resolved_model_path = ResolveModelPathCachedLocked();
  snap.engine_loaded = engine_ && engine_->IsLoaded();
  snap.ngram_epoch = personal_ngram_epoch_;
  return snap;
}

bool ZenzaiRewriter::ShouldHandle(const ConversionRequest& request,
                                  const Segments& segments) const {
  // Yield live conversion resegmentation to fast GruRewriter in both auto
  // and zenzai modes so keystrokes never trigger Zenzai twice before Rewrite().
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters ||
      request.options().skip_zenzai_rewriter ||
      request.options().composer_key_selection ==
          ConversionRequest::PREDICTION_KEY) {
    return false;
  }

  RuntimeSnapshot snap;
  if (!PrepareRuntimeState(&request.context(), /*ensure_engine_loaded=*/false,
                           &snap)) {
    return false;
  }
  const bool zenzai_available =
      snap.engine_loaded || !snap.resolved_model_path.empty();
  if (!zenzai_available || snap.engine_mode == zenzai::EngineMode::kGru) {
    return false;
  }
  if (snap.engine_mode == zenzai::EngineMode::kZenzai) {
    return true;
  }
  if (router_.is_in_cooldown()) {
    return false;
  }
  return true;
}

zenzai::ZenzaiScoreResult ZenzaiRewriter::ScoreSpanCandidates(
    const zenzai::PromptInput& prompt,
    const std::vector<std::string>& candidates, const RuntimeSnapshot& snap,
    int32_t timeout_ms, bool record_router_outcome,
    bool update_latency_ema) const {
  zenzai::ZenzaiScoreResult final_res;
  final_res.log_probs.assign(candidates.size(), std::nullopt);
  if (candidates.empty() || !engine_ || !snap.engine_loaded) {
    return final_res;
  }

  const std::string prompt_key = zenzai::BuildZenzaiPrompt(prompt);
  std::vector<size_t> missed_orig_indices;
  missed_orig_indices.reserve(candidates.size());

  zenzai::ZenzaiScoreRequest zreq;
  zreq.prompt = prompt;
  zreq.timeout_ms = timeout_ms;
  if (snap.config.enable_zenzai_personalization) {
    zreq.personal_ngram = &personal_ngram_;
    zreq.personalization_scale =
        static_cast<float>(snap.config.zenzai_personalization_scale);
  }

  {
    absl::MutexLock l(mutex_);
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (auto cached = LookupScoreCacheLocked(prompt_key, candidates[i],
                                               snap.ngram_epoch);
          cached.has_value()) {
        final_res.log_probs[i] = *cached;
        ++final_res.scored_count;
      } else {
        missed_orig_indices.push_back(i);
        zreq.candidates.push_back(candidates[i]);
      }
    }
  }

  if (missed_orig_indices.empty()) {
    final_res.ok = (final_res.scored_count > 0);
    return final_res;
  }

  const zenzai::ZenzaiScoreResult miss_res = engine_->ScoreCandidates(zreq);
  if (record_router_outcome) {
    router_.RecordZenzaiOutcome(miss_res.elapsed_ms, miss_res.timed_out,
                                snap.router_config, absl::Now(),
                                update_latency_ema);
  }
  final_res.timed_out = miss_res.timed_out;
  final_res.elapsed_ms = miss_res.elapsed_ms;

  {
    absl::MutexLock l(mutex_);
    const bool can_store = (personal_ngram_epoch_ == snap.ngram_epoch);
    for (size_t m = 0;
         m < missed_orig_indices.size() && m < miss_res.log_probs.size(); ++m) {
      if (!miss_res.log_probs[m].has_value()) {
        continue;
      }
      const float lp = *miss_res.log_probs[m];
      const size_t orig_idx = missed_orig_indices[m];
      final_res.log_probs[orig_idx] = lp;
      ++final_res.scored_count;
      if (can_store) {
        StoreScoreCacheLocked(prompt_key, candidates[orig_idx],
                              snap.ngram_epoch, lp);
      }
    }
  }

  final_res.ok = (final_res.scored_count > 0);
  return final_res;
}

zenzai::ZenzaiScoreResult ZenzaiRewriter::ScoreReadingFreeCandidates(
    const zenzai::PromptInput& prompt,
    const std::vector<std::string>& candidates, const RuntimeSnapshot& snap,
    int32_t timeout_ms, bool record_router_outcome,
    bool update_latency_ema) const {
  zenzai::ZenzaiScoreResult final_res;
  final_res.log_probs.assign(candidates.size(), std::nullopt);
  if (candidates.empty() || !engine_ || !snap.engine_loaded) {
    return final_res;
  }

  const std::string prompt_key = zenzai::BuildZenzaiReadingFreePrompt(prompt);
  std::vector<size_t> missed_orig_indices;
  missed_orig_indices.reserve(candidates.size());

  zenzai::ZenzaiScoreRequest zreq;
  zreq.prompt = prompt;
  zreq.raw_prompt_override = prompt_key;
  zreq.include_eos = true;
  zreq.timeout_ms = timeout_ms;
  if (snap.config.enable_zenzai_personalization) {
    zreq.personal_ngram = &personal_ngram_;
    zreq.personalization_scale =
        static_cast<float>(snap.config.zenzai_personalization_scale);
  }

  {
    absl::MutexLock l(mutex_);
    for (size_t i = 0; i < candidates.size(); ++i) {
      if (auto cached = LookupScoreCacheLocked(prompt_key, candidates[i],
                                               snap.ngram_epoch);
          cached.has_value()) {
        final_res.log_probs[i] = *cached;
        ++final_res.scored_count;
      } else {
        missed_orig_indices.push_back(i);
        zreq.candidates.push_back(candidates[i]);
      }
    }
  }

  if (missed_orig_indices.empty()) {
    final_res.ok = (final_res.scored_count > 0);
    return final_res;
  }

  const zenzai::ZenzaiScoreResult miss_res = engine_->ScoreCandidates(zreq);
  if (record_router_outcome) {
    router_.RecordZenzaiOutcome(miss_res.elapsed_ms, miss_res.timed_out,
                                snap.router_config, absl::Now(),
                                update_latency_ema);
  }
  final_res.timed_out = miss_res.timed_out;
  final_res.elapsed_ms = miss_res.elapsed_ms;

  {
    absl::MutexLock l(mutex_);
    const bool can_store = (personal_ngram_epoch_ == snap.ngram_epoch);
    for (size_t m = 0;
         m < missed_orig_indices.size() && m < miss_res.log_probs.size(); ++m) {
      if (!miss_res.log_probs[m].has_value()) {
        continue;
      }
      const float lp = *miss_res.log_probs[m];
      const size_t orig_idx = missed_orig_indices[m];
      final_res.log_probs[orig_idx] = lp;
      ++final_res.scored_count;
      if (can_store) {
        StoreScoreCacheLocked(prompt_key, candidates[orig_idx],
                              snap.ngram_epoch, lp);
      }
    }
  }

  final_res.ok = (final_res.scored_count > 0);
  return final_res;
}

std::optional<double> ZenzaiRewriter::EvaluateEnglishFallbackAdvantage(
    const zenzai::PromptInput& prompt, absl::string_view jp_text,
    absl::string_view eng_text, absl::string_view gru_right_tail,
    bool is_user_word, const RuntimeSnapshot& snap, int32_t timeout_ms,
    bool update_latency_ema, bool* out_used_zenzai,
    bool* out_timed_out) const {
  if (jp_text.empty() || eng_text.empty()) {
    return std::nullopt;
  }
  const zenzai::ZenzaiScoreResult nr_res = ScoreReadingFreeCandidates(
      prompt, {std::string(jp_text), std::string(eng_text)}, snap, timeout_ms,
      /*record_router_outcome=*/true, update_latency_ema);
  if (out_timed_out != nullptr) {
    *out_timed_out |= nr_res.timed_out;
  }
  if (!nr_res.ok || nr_res.log_probs.size() < 2 ||
      !nr_res.log_probs[0].has_value() || !nr_res.log_probs[1].has_value()) {
    return std::nullopt;
  }
  if (out_used_zenzai != nullptr) {
    *out_used_zenzai = true;
  }

  const double d_nr =
      static_cast<double>(*nr_res.log_probs[1] - *nr_res.log_probs[0]);
  double gru_term = 0.0;
  if (gru_rewriter_ != nullptr) {
    const std::string jp_full = absl::StrCat(jp_text, gru_right_tail);
    const std::string eng_full = absl::StrCat(eng_text, gru_right_tail);
    const auto g_jp =
        gru_rewriter_->ScoreTextWithContext(prompt.left_context, jp_full);
    const auto g_eng =
        gru_rewriter_->ScoreTextWithContext(prompt.left_context, eng_full);
    if (g_jp.has_value() && g_eng.has_value()) {
      gru_term = 2.0 * static_cast<double>(*g_eng - *g_jp);
    }
  }

  const double user_bonus =
      is_user_word ? snap.config.english_fallback_user_word_bonus : 0.0;
  const double alpha_pen =
      EnglishFallbackRewriter::ComputeAlphabetAdvantagePenalty(snap.config);
  return d_nr + gru_term + user_bonus - alpha_pen;
}

bool ZenzaiRewriter::ApplyZenzaiEnglishFallbackScoring(
    const ConversionRequest& request,
    const std::vector<std::optional<float>>& seg_zenzai_lp_per_char,
    const RuntimeSnapshot& snap, int32_t timeout_ms, bool is_live_conversion,
    Segments* segments, bool* out_used_zenzai, bool* out_timed_out) const {
  if (segments == nullptr || segments->conversion_segments_size() == 0 ||
      !snap.config.enable_english_fallback ||
      !snap.config.enable_english_fallback_scoring ||
      request.request_type() != ConversionRequest::CONVERSION ||
      (is_live_conversion &&
       !snap.config.enable_live_conversion_english_fallback)) {
    return false;
  }

  auto build_right_context = [&](size_t after_idx, size_t max_chars) {
    std::string right;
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
        Util::CodepointToUtf8Append(it.Get(), &right);
        ++chars;
      }
      j += step;
    }
    if (chars < max_chars && request.context().has_following_text()) {
      const std::string following = request.GetSurroundingContext().second;
      for (ConstChar32Iterator it(following); !it.Done() && chars < max_chars;
           it.Next()) {
        Util::CodepointToUtf8Append(it.Get(), &right);
        ++chars;
      }
    }
    return right;
  };

  auto make_context_prompt = [&](size_t seg_start,
                                 const std::string& right_ctx) {
    zenzai::PromptInput p;
    p.left_context = BuildSpanLeftContext(&request, *segments, seg_start);
    p.right_context = right_ctx;
    p.profile = snap.config.zenzai_profile;
    p.topic = snap.config.zenzai_topic;
    p.style = snap.config.zenzai_style;
    p.preference = snap.config.zenzai_preference;
    p.version = zenzai::ParsePromptVersion(snap.config.zenzai_prompt_version);
    p.max_left_context_chars = static_cast<size_t>(
        std::max<int32_t>(0, snap.config.zenzai_max_left_context_chars));
    p.max_right_context_chars = static_cast<size_t>(
        std::max<int32_t>(0, snap.config.zenzai_max_right_context_chars));
    return p;
  };

  const std::string prof = active_profile();
  const double promote_thr = snap.config.english_fallback_promote_margin;
  const double suggest_thr = snap.config.english_fallback_suggest_margin;

  bool any_modified = false;
  for (size_t i = segments->history_segments_size();
       i < segments->segments_size();) {
    Segment& seg = *segments->mutable_segment(i);
    if (seg.candidates_size() == 0 ||
        seg.segment_type() == Segment::FIXED_VALUE) {
      ++i;
      continue;
    }
    const Segment::Candidate& c0 = seg.candidate(0);
    if ((c0.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      ++i;
      continue;
    }

    // Pass A: Verify ambiguous Pass-1 English fallbacks (pure-kana, 'w',
    // custom-romaji symbol). Hard ASCII anomalies remain protected.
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
          std::optional<double> adv;
          if (!demote_to_jp) {
            const std::string right_ctx = build_right_context(
                i + 1,
                static_cast<size_t>(std::max<int32_t>(
                    8, snap.config.zenzai_max_right_context_chars)));
            const std::string gru_tail = build_right_context(i + 1, 8);
            const zenzai::PromptInput p = make_context_prompt(i, right_ctx);
            const bool is_user = EnglishFallbackRewriter::IsUserEnglishWord(
                c0.value, snap.config);
            adv = EvaluateEnglishFallbackAdvantage(
                p, seg.candidate(jp_idx).value, c0.value, gru_tail, is_user,
                snap, timeout_ms, /*update_latency_ema=*/is_live_conversion,
                out_used_zenzai, out_timed_out);
            if (adv.has_value() && *adv < promote_thr) {
              demote_to_jp = true;
            }
          }
          if (demote_to_jp) {
            seg.move_candidate(jp_idx, 0);
            seg.mutable_candidate(0)->attributes &=
                ~converter::Attribute::DISABLE_RESCORING;
            if (adv.has_value() && snap.config.show_gru_score &&
                seg.candidates_size() > 1) {
              const std::string tag = absl::StrFormat("ENG-Z:%+.2f", *adv);
              Segment::Candidate* eng_c = seg.mutable_candidate(1);
              if (eng_c->description.find("ENG-Z:") == std::string::npos) {
                if (!eng_c->description.empty()) {
                  eng_c->description.append(" ");
                }
                eng_c->description.append(tag);
              }
            }
            any_modified = true;
          } else if (adv.has_value() && snap.config.show_gru_score) {
            const std::string tag = absl::StrFormat("ENG-Z:%+.2f", *adv);
            Segment::Candidate* eng_c = seg.mutable_candidate(0);
            if (eng_c->description.find("ENG-Z:") == std::string::npos) {
              if (!eng_c->description.empty()) {
                eng_c->description.append(" ");
              }
              eng_c->description.append(tag);
            }
          }
        }
      }
      const size_t step = std::max<size_t>(
          1, seg.candidate(0).effective_converted_segment_count());
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    // Pass B: Stage-2 context-triggered low-cost pure-kana English rescue.
    if ((c0.attributes & converter::Attribute::DISABLE_RESCORING) != 0 ||
        HasUserSegmentHistoryAttr(c0) ||
        !Util::ContainsScriptType(seg.key(), Util::HIRAGANA)) {
      const size_t step =
          std::max<size_t>(1, c0.effective_converted_segment_count());
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    const auto match_opt = EnglishFallbackRewriter::FindEnglishMatchForSpan(
        request, *segments, i, segments->segments_size(), snap.config,
        static_cast<size_t>(std::max<int32_t>(
            1, snap.config.english_fallback_low_cost_min_word_length)));
    if (!match_opt.has_value()) {
      const size_t step =
          std::max<size_t>(1, c0.effective_converted_segment_count());
      i += std::min(step, segments->segments_size() - i);
      continue;
    }

    const auto& match = *match_opt;
    bool has_history_in_span = false;
    bool has_typo_in_span = false;
    bool zenzai_triggered = false;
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
      if (k < seg_zenzai_lp_per_char.size() &&
          seg_zenzai_lp_per_char[k].has_value() &&
          static_cast<double>(*seg_zenzai_lp_per_char[k]) <=
              snap.config.english_fallback_context_trigger_zenzai_lp) {
        zenzai_triggered = true;
      }
    }
    if (has_history_in_span) {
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

    bool gru_triggered = false;
    if (!zenzai_triggered && gru_rewriter_ != nullptr) {
      const std::string left_ctx =
          BuildSpanLeftContext(&request, *segments, match.seg_start);
      const auto g_jp = gru_rewriter_->ScoreTextWithContext(left_ctx, jp_core);
      const double gru_thr =
          snap.config.english_fallback_context_trigger_gru_lp +
          (match.is_user_word ? 0.5 : 0.0);
      if (g_jp.has_value() && static_cast<double>(*g_jp) <= gru_thr) {
        gru_triggered = true;
      }
    }

    if (!zenzai_triggered && !gru_triggered &&
        !(has_typo_in_span && prof == "coding")) {
      ++i;
      continue;
    }

    const std::string right_ctx = absl::StrCat(
        trailing_key,
        build_right_context(
            match.seg_end,
            static_cast<size_t>(std::max<int32_t>(
                8, snap.config.zenzai_max_right_context_chars))));
    const std::string gru_tail =
        absl::StrCat(trailing_key, build_right_context(match.seg_end, 8));
    const zenzai::PromptInput p = make_context_prompt(match.seg_start, right_ctx);
    const auto adv = EvaluateEnglishFallbackAdvantage(
        p, jp_core, eng_display, gru_tail, match.is_user_word, snap, timeout_ms,
        /*update_latency_ema=*/is_live_conversion, out_used_zenzai,
        out_timed_out);
    if (!adv.has_value()) {
      ++i;
      continue;
    }

    const double eff_promote_thr =
        (has_typo_in_span && prof == "coding") ? suggest_thr : promote_thr;
    const std::string score_tag =
        snap.config.show_gru_score ? absl::StrFormat("ENG-Z:%+.2f", *adv)
                                   : std::string();

    if (*adv >= eff_promote_thr) {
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
      i = match.seg_start +
          std::min(step, segments->segments_size() - match.seg_start);
      continue;
    }

    if (!is_live_conversion && *adv >= suggest_thr) {
      bool applied = false;
      EnglishFallbackRewriter::ApplyScoreFallbackMatch(
          request, match, immutable_converter_, /*promote_top1=*/false,
          /*allow_boundary_change=*/false, score_tag, segments, &applied);
      any_modified |= applied;
    }

    ++i;
  }

  return any_modified;
}

bool ZenzaiRewriter::ReviewLiveAutoCommitEnglishFallback(
    const ConversionRequest& request, size_t review_start_index,
    absl::string_view right_context, bool zenzai_priority,
    const RuntimeSnapshot& snap, Segments* segments,
    std::vector<bool>* flagged_segments, bool* out_used_zenzai,
    bool* out_timed_out) const {
  if (segments == nullptr || flagged_segments == nullptr ||
      !snap.config.enable_english_fallback ||
      !snap.config.enable_english_fallback_scoring ||
      !snap.config.enable_live_conversion_english_fallback ||
      request.request_type() != ConversionRequest::CONVERSION) {
    return false;
  }

  const size_t hist_size = segments->history_segments_size();
  const double promote_thr = snap.config.english_fallback_promote_margin;

  auto build_full_right = [&](size_t after_idx, size_t max_chars) {
    std::string right;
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
        Util::CodepointToUtf8Append(it.Get(), &right);
        ++chars;
      }
      j += step;
    }
    for (ConstChar32Iterator it(right_context); !it.Done() && chars < max_chars;
         it.Next()) {
      Util::CodepointToUtf8Append(it.Get(), &right);
      ++chars;
    }
    if (chars < max_chars && request.context().has_following_text()) {
      const std::string following = request.GetSurroundingContext().second;
      for (ConstChar32Iterator it(following); !it.Done() && chars < max_chars;
           it.Next()) {
        Util::CodepointToUtf8Append(it.Get(), &right);
        ++chars;
      }
    }
    return right;
  };

  auto make_prompt = [&](size_t seg_start, const std::string& right_ctx) {
    zenzai::PromptInput p;
    p.left_context = BuildSpanLeftContext(&request, *segments, seg_start);
    p.right_context = right_ctx;
    p.profile = snap.config.zenzai_profile;
    p.topic = snap.config.zenzai_topic;
    p.style = snap.config.zenzai_style;
    p.preference = snap.config.zenzai_preference;
    p.version = zenzai::ParsePromptVersion(snap.config.zenzai_prompt_version);
    p.max_left_context_chars = static_cast<size_t>(
        std::max<int32_t>(0, snap.config.zenzai_max_left_context_chars));
    p.max_right_context_chars = static_cast<size_t>(
        std::max<int32_t>(0, snap.config.zenzai_max_right_context_chars));
    return p;
  };

  bool any_flagged = false;
  for (size_t i = hist_size + review_start_index;
       i < segments->segments_size();) {
    const size_t conv_idx = i - hist_size;
    if (conv_idx >= flagged_segments->size()) {
      break;
    }
    if ((*flagged_segments)[conv_idx]) {
      ++i;
      continue;
    }
    Segment& seg = *segments->mutable_segment(i);
    if (seg.candidates_size() == 0 ||
        seg.segment_type() == Segment::FIXED_VALUE) {
      ++i;
      continue;
    }
    const Segment::Candidate& c0 = seg.candidate(0);
    if ((c0.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      ++i;
      continue;
    }

    // Case 1: Audit ambiguous English Top-1 produced during live conversion.
    if ((c0.attributes & converter::Attribute::ENGLISH) != 0) {
      if (!EnglishFallbackRewriter::IsHardAsciiAnomalyKey(seg.key()) &&
          seg.candidates_size() >= 2) {
        int jp_idx = -1;
        for (size_t ci = 1; ci < seg.candidates_size(); ++ci) {
          const auto& cand = seg.candidate(ci);
          if ((cand.attributes & (converter::Attribute::ENGLISH |
                                  converter::Attribute::COMMAND_CANDIDATE)) !=
              0) {
            continue;
          }
          jp_idx = static_cast<int>(ci);
          break;
        }
        if (jp_idx > 0) {
          const std::string eng_val = c0.value;
          const std::string jp_val = seg.candidate(jp_idx).value;
          const std::string right_ctx = build_full_right(
              i + 1,
              static_cast<size_t>(std::max<int32_t>(
                  8, snap.config.zenzai_max_right_context_chars)));
          const std::string gru_tail = build_full_right(i + 1, 8);
          const zenzai::PromptInput p = make_prompt(i, right_ctx);
          const bool is_user = EnglishFallbackRewriter::IsUserEnglishWord(
              eng_val, snap.config);
          const auto adv = EvaluateEnglishFallbackAdvantage(
              p, jp_val, eng_val, gru_tail, is_user, snap,
              snap.config.zenzai_conversion_timeout_ms,
              /*update_latency_ema=*/false, out_used_zenzai, out_timed_out);
          if (adv.has_value() && *adv < promote_thr) {
            if (zenzai_priority) {
              seg.move_candidate(jp_idx, 0);
              seg.mutable_candidate(0)->attributes &=
                  ~converter::Attribute::DISABLE_RESCORING;
            } else if (jp_idx != 1) {
              seg.move_candidate(jp_idx, 1);
            }
            (*flagged_segments)[conv_idx] = true;
            any_flagged = true;
            segments->mutable_live_alert_diffs()->push_back(
                {std::string(seg.key()), jp_val, eng_val});
          }
        }
      }
      ++i;
      continue;
    }

    // Case 2: Stage-2 low-cost kana English rescue audit for live conversion.
    if ((c0.attributes & converter::Attribute::DISABLE_RESCORING) != 0 ||
        HasUserSegmentHistoryAttr(c0) ||
        !Util::ContainsScriptType(seg.key(), Util::HIRAGANA)) {
      ++i;
      continue;
    }

    const auto match_opt = EnglishFallbackRewriter::FindEnglishMatchForSpan(
        request, *segments, i, segments->segments_size(), snap.config,
        static_cast<size_t>(std::max<int32_t>(
            1, snap.config.english_fallback_low_cost_min_word_length)));
    if (!match_opt.has_value()) {
      ++i;
      continue;
    }

    const auto& match = *match_opt;
    bool skip_span = false;
    for (size_t k = match.seg_start; k < match.seg_end; ++k) {
      const size_t ck = k - hist_size;
      if (ck >= flagged_segments->size() || (*flagged_segments)[ck]) {
        skip_span = true;
        break;
      }
      const Segment& ks = segments->segment(k);
      if (ks.candidates_size() > 0 &&
          HasUserSegmentHistoryAttr(ks.candidate(0))) {
        skip_span = true;
        break;
      }
    }
    if (skip_span) {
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

    // Stage-2 trigger check (use GRU when available, or Zenzai reading-based
    // score if GRU is absent).
    bool triggered = false;
    if (gru_rewriter_ != nullptr) {
      const std::string left_ctx =
          BuildSpanLeftContext(&request, *segments, match.seg_start);
      const auto g_jp = gru_rewriter_->ScoreTextWithContext(left_ctx, jp_core);
      const double gru_thr =
          snap.config.english_fallback_context_trigger_gru_lp +
          (match.is_user_word ? 0.5 : 0.0);
      if (g_jp.has_value() && static_cast<double>(*g_jp) <= gru_thr) {
        triggered = true;
      }
    } else {
      zenzai::PromptInput ztrig = make_prompt(
          match.seg_start,
          absl::StrCat(trailing_key, build_full_right(match.seg_end, 16)));
      for (size_t k = match.seg_start; k < match.seg_end; ++k) {
        ztrig.reading_hiragana.append(segments->segment(k).key());
      }
      const auto zres = ScoreSpanCandidates(
          ztrig, {absl::StrCat(jp_core, trailing_key)}, snap,
          snap.config.zenzai_conversion_timeout_ms,
          /*record_router_outcome=*/true, /*update_latency_ema=*/false);
      if (zres.ok && !zres.log_probs.empty() && zres.log_probs[0].has_value()) {
        const size_t rchars = std::max<size_t>(
            1, Util::CharsLen(ztrig.reading_hiragana));
        const double z_pc =
            static_cast<double>(*zres.log_probs[0]) / static_cast<double>(rchars);
        if (z_pc <= snap.config.english_fallback_context_trigger_zenzai_lp) {
          triggered = true;
        }
      }
    }

    if (!triggered) {
      ++i;
      continue;
    }

    const std::string right_ctx = absl::StrCat(
        trailing_key,
        build_full_right(
            match.seg_end,
            static_cast<size_t>(std::max<int32_t>(
                8, snap.config.zenzai_max_right_context_chars))));
    const std::string gru_tail =
        absl::StrCat(trailing_key, build_full_right(match.seg_end, 8));
    const zenzai::PromptInput p = make_prompt(match.seg_start, right_ctx);
    const auto adv = EvaluateEnglishFallbackAdvantage(
        p, jp_core, eng_display, gru_tail, match.is_user_word, snap,
        snap.config.zenzai_conversion_timeout_ms, /*update_latency_ema=*/false,
        out_used_zenzai, out_timed_out);
    if (!adv.has_value() || *adv < promote_thr) {
      ++i;
      continue;
    }

    std::string span_key;
    for (size_t k = match.seg_start; k < match.seg_end; ++k) {
      span_key.append(segments->segment(k).key());
    }
    const std::string eng_alert =
        trailing_key.empty() ? eng_display : absl::StrCat(eng_display, trailing_key);
    const std::string jp_alert =
        trailing_key.empty() ? jp_core : absl::StrCat(jp_core, trailing_key);
    const std::string score_tag =
        snap.config.show_gru_score ? absl::StrFormat("ENG-Z:%+.2f", *adv)
                                   : std::string();

    if (zenzai_priority) {
      bool applied = false;
      const size_t span_len = match.seg_end - match.seg_start;
      const std::ptrdiff_t delta =
          EnglishFallbackRewriter::ApplyScoreFallbackMatch(
              request, match, immutable_converter_, /*promote_top1=*/true,
              /*allow_boundary_change=*/true, score_tag, segments, &applied);
      if (applied) {
        const size_t new_span_len = static_cast<size_t>(
            static_cast<std::ptrdiff_t>(span_len) + delta);
        flagged_segments->erase(
            flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_idx),
            flagged_segments->begin() +
                static_cast<std::ptrdiff_t>(conv_idx + span_len));
        flagged_segments->insert(
            flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_idx),
            new_span_len, false);
        if (conv_idx < flagged_segments->size()) {
          (*flagged_segments)[conv_idx] = true;
        }
        segments->mutable_live_alert_diffs()->push_back(
            {std::move(span_key), eng_alert, jp_alert});
        any_flagged = true;
        i = match.seg_start + std::max<size_t>(1, new_span_len);
        continue;
      }
    } else {
      bool applied = false;
      EnglishFallbackRewriter::ApplyScoreFallbackMatch(
          request, match, immutable_converter_, /*promote_top1=*/false,
          /*allow_boundary_change=*/false, score_tag, segments, &applied);
      if (applied) {
        for (size_t k = match.seg_start; k < match.seg_end; ++k) {
          (*flagged_segments)[k - hist_size] = true;
        }
        segments->mutable_live_alert_diffs()->push_back(
            {std::move(span_key), eng_alert, jp_alert});
        any_flagged = true;
        i = match.seg_end;
        continue;
      }
    }

    ++i;
  }

  return any_flagged;
}

std::optional<std::pair<std::string, float>>
ZenzaiRewriter::GenerateSpanCandidate(const zenzai::PromptInput& prompt,
                                      const RuntimeSnapshot& snap,
                                      int32_t remaining_ms,
                                      bool is_live_conversion) const {
  if (!engine_ || !snap.engine_loaded || remaining_ms < 25 ||
      prompt.reading_hiragana.empty()) {
    return std::nullopt;
  }

  const std::string prompt_key = zenzai::BuildZenzaiPrompt(prompt);
  {
    absl::MutexLock l(mutex_);
    if (const GenCacheEntry* cached =
            LookupGenCacheLocked(prompt_key, snap.ngram_epoch);
        cached != nullptr) {
      if (!cached->ok) {
        return std::nullopt;
      }
      return std::make_pair(cached->output_text, cached->sum_log_prob);
    }
  }

  const size_t reading_chars = Util::CharsLen(prompt.reading_hiragana);
  zenzai::ZenzaiRequest zreq;
  zreq.prompt = prompt;
  zreq.timeout_ms = remaining_ms;
  zreq.max_new_tokens =
      std::min<int32_t>(64, static_cast<int32_t>(reading_chars * 3 + 8));
  if (snap.config.enable_zenzai_personalization) {
    zreq.personal_ngram = &personal_ngram_;
    zreq.personalization_scale =
        static_cast<float>(snap.config.zenzai_personalization_scale);
  }

  const zenzai::ZenzaiResult gen_res = engine_->Convert(zreq);
  if (gen_res.timed_out) {
    router_.RecordZenzaiOutcome(gen_res.elapsed_ms, /*timed_out=*/true,
                                snap.router_config, absl::Now(),
                                is_live_conversion);
    return std::nullopt;
  }

  const bool valid_out =
      gen_res.ok && !gen_res.output_text.empty() &&
      strings::IsValidUtf8(gen_res.output_text) &&
      (Util::CharsLen(gen_res.output_text) <= reading_chars * 2 + 4);
  const float gen_lp =
      (gen_res.sum_log_prob == 0.0f && gen_res.avg_log_prob < 0.0f)
          ? gen_res.avg_log_prob
          : gen_res.sum_log_prob;

  {
    absl::MutexLock l(mutex_);
    if (personal_ngram_epoch_ == snap.ngram_epoch) {
      StoreGenCacheLocked(prompt_key, snap.ngram_epoch, valid_out,
                          valid_out ? gen_res.output_text : std::string(),
                          gen_lp);
    }
  }

  if (!valid_out) {
    return std::nullopt;
  }
  return std::make_pair(gen_res.output_text, gen_lp);
}

ZenzaiRewriter::SpanRerankOutcome ZenzaiRewriter::RerankSpanWithZenzai(
    Segments* segments, size_t span_start, size_t span_end,
    const zenzai::PromptInput& prompt, const RuntimeSnapshot& snap,
    int32_t timeout_ms, bool is_live_conversion) const {
  SpanRerankOutcome out;
  if (segments == nullptr || span_start >= span_end ||
      span_end > segments->segments_size()) {
    return out;
  }

  const size_t num_segs = span_end - span_start;
  const double gamma = std::max(0.0, snap.config.zenzai_score_weight);
  const double alpha_delta =
      (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr)
          ? std::max(0.0, snap.config.zenzai_gru_delta_weight)
          : 0.0;
  const bool gen_fallback_allowed =
      snap.config.enable_zenzai_generation_fallback &&
      (!is_live_conversion || snap.config.enable_zenzai_live_generation_fallback);

  if (num_segs == 1) {
    Segment* seg = segments->mutable_segment(span_start);
    if (seg->candidates_size() == 0 || IsJapanesePunctuationKey(seg->key())) {
      return out;
    }

    const Segment::Candidate* original_top = &seg->candidate(0);
    const std::string original_top_value = original_top->value;
    const int32_t min_cost = ComputeSegmentMinCost(*seg);
    const size_t max_cands = static_cast<size_t>(
        std::max<int32_t>(2, snap.config.zenzai_max_rerank_candidates));

    struct SingleEntry {
      const Segment::Candidate* cand_ptr = nullptr;
      double combined_cost = 0.0;
      float zenzai_lp = 0.0f;
      float gru_delta = 0.0f;
      bool scored = false;
      size_t orig_order = 0;
      bool has_user_history = false;
      double history_bonus = 0.0;
      uint32_t user_history_count = 0;
    };
    std::vector<SingleEntry> entries;
    std::vector<std::string> cand_texts;
    entries.reserve(max_cands);
    cand_texts.reserve(max_cands);

    for (size_t ci = 0;
         ci < seg->candidates_size() && entries.size() < max_cands; ++ci) {
      const Segment::Candidate& cand = seg->candidate(ci);
      if ((cand.attributes & (converter::Attribute::COMMAND_CANDIDATE |
                              converter::Attribute::TYPING_CORRECTION)) != 0 ||
          cand.value.empty()) {
        continue;
      }
      if (ci > 0 &&
          (!IsCandidateWithinCostDiff(cand, min_cost) ||
           !PreservesSegmentPunctuation(seg->key(), original_top_value,
                                        cand.value))) {
        continue;
      }
      bool duplicate = false;
      for (const auto& t : cand_texts) {
        if (t == cand.value) {
          duplicate = true;
          break;
        }
      }
      if (duplicate) {
        continue;
      }
      entries.push_back({&cand, 0.0, 0.0f, 0.0f, false, entries.size()});
      cand_texts.push_back(cand.value);
    }

    // Ensure a USER_SEGMENT_HISTORY_REWRITER candidate pushed past top
    // `max_cands` by upstream rewriters (e.g. GruRewriter) is still scored.
    bool has_history_entry = false;
    for (const auto& e : entries) {
      if ((e.cand_ptr->attributes &
           converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0) {
        has_history_entry = true;
        break;
      }
    }
    if (!has_history_entry) {
      const size_t scan_limit = std::min<size_t>(seg->candidates_size(), 32);
      for (size_t ci = 0; ci < scan_limit; ++ci) {
        const Segment::Candidate& cand = seg->candidate(ci);
        if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0 ||
            cand.value.empty() ||
            (cand.attributes &
             converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) == 0) {
          continue;
        }
        bool dup = false;
        for (const auto& t : cand_texts) {
          if (t == cand.value) {
            dup = true;
            break;
          }
        }
        if (dup) {
          break;
        }
        if (entries.size() < max_cands) {
          entries.push_back({&cand, 0.0, 0.0f, 0.0f, false, entries.size()});
          cand_texts.push_back(cand.value);
        } else if (entries.size() >= 2) {
          const size_t last_idx = entries.size() - 1;
          entries[last_idx] = {&cand, 0.0, 0.0f, 0.0f, false, last_idx};
          cand_texts[last_idx] = cand.value;
        }
        break;
      }
    }

    if (entries.empty() || (entries.size() < 2 && !gen_fallback_allowed)) {
      return out;
    }

    const zenzai::ZenzaiScoreResult score_res = ScoreSpanCandidates(
        prompt, cand_texts, snap, timeout_ms, /*record_router_outcome=*/true,
        /*update_latency_ema=*/is_live_conversion);
    out.timed_out = score_res.timed_out;
    if (!score_res.ok) {
      return out;
    }
    out.used_zenzai = true;

    std::vector<float> gru_deltas(cand_texts.size(), 0.0f);
    if (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr) {
      gru_deltas = gru_rewriter_->ScoreCandidateDeltas(prompt.left_context,
                                                       cand_texts);
    }

    for (size_t e = 0; e < entries.size(); ++e) {
      if (e >= score_res.log_probs.size() || !score_res.log_probs[e].has_value()) {
        continue;
      }
      const double pen =
          (gru_rewriter_ != nullptr)
              ? GruRewriter::ComputeCandidatePenalty(*entries[e].cand_ptr,
                                                     snap.config)
              : 0.0;
      const double mult =
          (gru_rewriter_ != nullptr)
              ? GruRewriter::ComputeTextScriptMultiplier(
                    entries[e].cand_ptr->value, snap.config)
              : 1.0;
      entries[e].zenzai_lp = *score_res.log_probs[e];
      entries[e].gru_delta = gru_deltas[e];
      entries[e].has_user_history =
          HasUserSegmentHistoryAttr(*entries[e].cand_ptr);
      entries[e].user_history_count =
          entries[e].has_user_history
              ? std::max<uint32_t>(1, entries[e].cand_ptr->user_history_count)
              : 0;
      entries[e].history_bonus =
          entries[e].has_user_history
              ? ComputeCandidateHistoryBonus(snap.config, *entries[e].cand_ptr)
              : 0.0;
      entries[e].combined_cost =
          static_cast<double>(entries[e].cand_ptr->cost) + pen -
          gamma * ApplyScriptMultiplierToLogProb(entries[e].zenzai_lp, mult) -
          alpha_delta * static_cast<double>(entries[e].gru_delta) -
          entries[e].history_bonus;
      entries[e].scored = true;
    }

    std::stable_sort(entries.begin(), entries.end(),
                     [](const SingleEntry& a, const SingleEntry& b) {
                       if (a.scored != b.scored) {
                         return a.scored;
                       }
                       if (!a.scored) {
                         return a.orig_order < b.orig_order;
                       }
                       if (a.combined_cost != b.combined_cost) {
                         return a.combined_cost < b.combined_cost;
                       }
                       return a.orig_order < b.orig_order;
                     });

    for (size_t target_idx = 0; target_idx < entries.size(); ++target_idx) {
      const Segment::Candidate* target_ptr = entries[target_idx].cand_ptr;
      for (size_t cur_idx = target_idx; cur_idx < seg->candidates_size();
           ++cur_idx) {
        if (&seg->candidate(cur_idx) == target_ptr) {
          if (cur_idx != target_idx) {
            seg->move_candidate(static_cast<int>(cur_idx),
                                static_cast<int>(target_idx));
            out.modified = true;
          }
          break;
        }
      }
    }

    if (snap.config.show_gru_score) {
      for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].scored) {
          continue;
        }
        UpdateZenzaiCandidateDescription(
            seg->mutable_candidate(static_cast<int>(i)), entries[i].zenzai_lp,
            entries[i].gru_delta, entries[i].combined_cost, "ZENZ:",
            entries[i].has_user_history, entries[i].history_bonus,
            entries[i].user_history_count);
      }
    }

    if (PinNonTop1TypoCandidates(seg)) {
      out.modified = true;
    }

    out.speculative_hit = (&seg->candidate(0) == original_top);
    if (!out.speculative_hit) {
      seg->mutable_candidate(0)->attributes |=
          converter::Attribute::CONTEXT_SENSITIVE;
    }

    // Phase 2 (Option B): Conditional OOV generation fallback when Mozc/Zenzai
    // Option A best candidate fits poorly or has high Viterbi cost.
    if (entries[0].scored) {
      const size_t reading_chars = Util::CharsLen(prompt.reading_hiragana);
      if (reading_chars > 0) {
        out.best_zenzai_lp_per_char =
            entries[0].zenzai_lp / static_cast<float>(reading_chars);
      }
      const int32_t remaining_ms =
          timeout_ms - static_cast<int32_t>(std::ceil(score_res.elapsed_ms));
      if (ShouldTriggerGenerationFallback(
              snap.config, is_live_conversion, reading_chars,
              entries[0].zenzai_lp, min_cost, score_res.timed_out,
              remaining_ms)) {
        const auto gen_opt = GenerateSpanCandidate(
            prompt, snap, remaining_ms, is_live_conversion);
        if (gen_opt.has_value()) {
          const std::string gen_text = NormalizeOutputPunctuationToMatchDraft(
              original_top_value, gen_opt->first);
          const float gen_lp = gen_opt->second;
          if (!PreservesSegmentPunctuation(seg->key(), original_top_value,
                                           gen_text) ||
              !PreservesReadingForGeneration(seg->key(), gen_text)) {
            return out;
          }
          bool already_scored = false;
          for (const auto& t : cand_texts) {
            if (t == gen_text) {
              already_scored = true;
              break;
            }
          }
          if (!already_scored) {
            float gen_delta = 0.0f;
            if (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr) {
              const std::vector<float> deltas =
                  gru_rewriter_->ScoreCandidateDeltas(prompt.left_context,
                                                      {gen_text});
              if (!deltas.empty()) {
                gen_delta = deltas[0];
              }
            }
            const Segment::Candidate synth_cand =
                MakeSyntheticCandidate(seg, gen_text, min_cost);
            const double gen_pen =
                (gru_rewriter_ != nullptr)
                    ? GruRewriter::ComputeCandidatePenalty(synth_cand,
                                                           snap.config)
                    : 0.0;
            const double gen_mult =
                (gru_rewriter_ != nullptr)
                    ? GruRewriter::ComputeTextScriptMultiplier(synth_cand.value,
                                                               snap.config)
                    : 1.0;
            // Option A already subtracted user_history_bonus from
            // entries[0].combined_cost when candidate(0) came from history, so
            // do not double-penalize Option B here.
            const double gen_cost =
                static_cast<double>(entries[0].cand_ptr->cost) +
                snap.config.zenzai_gen_promotion_cost_penalty + gen_pen -
                gamma * ApplyScriptMultiplierToLogProb(gen_lp, gen_mult) -
                alpha_delta * static_cast<double>(gen_delta);

            const bool promote_top1 = (gen_cost < entries[0].combined_cost);
            const bool insert_top2 =
                (!promote_top1 && !is_live_conversion &&
                 gen_cost < entries[0].combined_cost + kOptionBTop2MaxCostMargin);
            if (promote_top1 || insert_top2) {
              const int placed_idx = MoveOrInsertGeneratedPiece(
                  seg, gen_text, min_cost, promote_top1 ? 0 : 1, &out.modified);
              if (promote_top1 && placed_idx == 0) {
                out.speculative_hit = false;
              }
              if (snap.config.show_gru_score && placed_idx >= 0 &&
                  placed_idx < static_cast<int>(seg->candidates_size())) {
                UpdateZenzaiCandidateDescription(
                    seg->mutable_candidate(placed_idx), gen_lp, gen_delta,
                    gen_cost, "ZENZ-GEN:");
              }
            }
          }
        }
      }
    }
    return out;
  }

  // Multi-segment beam path reranking (preserves all segment boundaries).
  const size_t max_beams = static_cast<size_t>(
      std::max<int32_t>(2, snap.config.zenzai_max_beam_candidates));

  std::vector<GruRewriter::BeamPathSnapshot> paths;
  paths.reserve(max_beams);

  GruRewriter::BeamPathSnapshot path0;
  path0.segment_values.reserve(num_segs);
  std::vector<double> path0_penalties(num_segs, 0.0);
  int32_t max_seg_min_cost = 0;
  for (size_t offset = 0; offset < num_segs; ++offset) {
    const Segment& seg = segments->segment(span_start + offset);
    if (seg.candidates_size() > 0) {
      if (!IsJapanesePunctuationKey(seg.key())) {
        max_seg_min_cost =
            std::max(max_seg_min_cost, ComputeSegmentMinCost(seg));
      }
      const Segment::Candidate& top = seg.candidate(0);
      path0.segment_values.push_back(top.value);
      path0.text.append(top.value);
      path0.total_viterbi_cost += top.cost;
      if (gru_rewriter_ != nullptr) {
        const double p = GruRewriter::ComputeCandidatePenalty(top, snap.config);
        path0_penalties[offset] = p;
        path0.total_penalty += p;
      }
    } else {
      const std::string key_str(seg.key());
      path0.segment_values.push_back(key_str);
      path0.text.append(key_str);
    }
  }
  paths.push_back(path0);

  auto append_unique_path = [&](GruRewriter::BeamPathSnapshot p) {
    if (paths.size() >= max_beams || p.text.empty() ||
        p.segment_values.size() != num_segs) {
      return;
    }
    for (size_t offset = 0; offset < num_segs; ++offset) {
      const Segment& seg = segments->segment(span_start + offset);
      if (!PreservesSegmentPunctuation(seg.key(), path0.segment_values[offset],
                                       p.segment_values[offset])) {
        return;
      }
    }
    for (const auto& existing : paths) {
      if (existing.text == p.text) {
        return;
      }
    }
    paths.push_back(std::move(p));
  };

  // Guarantee user-learned segment history selections appear in the Zenzai beam
  // pool even when demoted below candidate(0) by GruRewriter or Viterbi cost.
  {
    GruRewriter::BeamPathSnapshot history_path;
    history_path.segment_values.reserve(num_segs);
    bool has_history_choice = false;
    for (size_t offset = 0; offset < num_segs; ++offset) {
      const Segment& seg = segments->segment(span_start + offset);
      const Segment::Candidate* chosen = nullptr;
      const size_t scan_limit = std::min<size_t>(seg.candidates_size(), 32);
      for (size_t ci = 0; ci < scan_limit; ++ci) {
        const Segment::Candidate& cand = seg.candidate(ci);
        if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0 ||
            cand.value.empty()) {
          continue;
        }
        if ((cand.attributes &
             converter::Attribute::USER_SEGMENT_HISTORY_REWRITER) != 0) {
          chosen = &cand;
          break;
        }
      }
      if (chosen != nullptr) {
        has_history_choice = true;
      } else if (seg.candidates_size() > 0) {
        chosen = &seg.candidate(0);
      }
      if (chosen != nullptr) {
        history_path.segment_values.push_back(chosen->value);
        history_path.text.append(chosen->value);
        history_path.total_viterbi_cost += chosen->cost;
        if (gru_rewriter_ != nullptr) {
          history_path.total_penalty +=
              GruRewriter::ComputeCandidatePenalty(*chosen, snap.config);
        }
      } else {
        const std::string key_str(seg.key());
        history_path.segment_values.push_back(key_str);
        history_path.text.append(key_str);
      }
    }
    if (has_history_choice) {
      append_unique_path(std::move(history_path));
    }
  }

  std::vector<GruRewriter::BeamPathSnapshot> gru_beams;
  size_t gru_cursor = 0;
  if (gru_rewriter_ != nullptr) {
    gru_beams =
        gru_rewriter_->GetLastBeamPathsForSpan(*segments, span_start, span_end);
    const size_t gru_quota =
        (max_beams >= 4) ? (max_beams - 2) : max_beams;
    while (gru_cursor < gru_beams.size() && paths.size() < gru_quota) {
      append_unique_path(std::move(gru_beams[gru_cursor++]));
    }
  }

  if (paths.size() < max_beams) {
    // Fallback Mozc cost+penalty beam search across segments so correlated
    // multi-segment combinations are explored alongside GRU beams.
    struct MozcBeamNode {
      std::vector<std::string> segment_values;
      double total_cost = 0.0;
      int32_t total_viterbi_cost = 0;
      double total_penalty = 0.0;
    };
    const size_t beam_cap = max_beams * 2;
    std::vector<MozcBeamNode> mbeam(1);
    mbeam[0].segment_values.reserve(num_segs);

    for (size_t offset = 0; offset < num_segs; ++offset) {
      const Segment& seg = segments->segment(span_start + offset);
      std::vector<size_t> cand_indices;
      if (seg.candidates_size() > 0) {
        if (IsJapanesePunctuationKey(seg.key())) {
          cand_indices.push_back(0);
        } else {
          const int32_t min_cost = ComputeSegmentMinCost(seg);
          const size_t max_ci = std::min<size_t>(seg.candidates_size(), 6);
          for (size_t ci = 0; ci < max_ci; ++ci) {
            const Segment::Candidate& cand = seg.candidate(ci);
            if ((cand.attributes & (converter::Attribute::COMMAND_CANDIDATE |
                                    converter::Attribute::TYPING_CORRECTION)) !=
                    0 ||
                cand.value.empty()) {
              continue;
            }
            if (ci > 0 &&
                (!IsCandidateWithinCostDiff(cand, min_cost) ||
                 !PreservesSegmentPunctuation(seg.key(), seg.candidate(0).value,
                                              cand.value))) {
              continue;
            }
            bool dup_val = false;
            for (size_t prev_ci : cand_indices) {
              if (seg.candidate(prev_ci).value == cand.value) {
                dup_val = true;
                break;
              }
            }
            if (!dup_val) {
              cand_indices.push_back(ci);
              if (cand_indices.size() >= 5) {
                break;
              }
            }
          }
        }
      }

      std::vector<MozcBeamNode> next_mbeam;
      if (cand_indices.empty()) {
        const std::string key_str(seg.key());
        for (auto& node : mbeam) {
          node.segment_values.push_back(key_str);
          next_mbeam.push_back(std::move(node));
        }
      } else {
        std::vector<double> cand_penalties(cand_indices.size(), 0.0);
        if (gru_rewriter_ != nullptr) {
          for (size_t k = 0; k < cand_indices.size(); ++k) {
            cand_penalties[k] = GruRewriter::ComputeCandidatePenalty(
                seg.candidate(cand_indices[k]), snap.config);
          }
        }
        next_mbeam.reserve(mbeam.size() * cand_indices.size());
        for (const auto& node : mbeam) {
          for (size_t k = 0; k < cand_indices.size(); ++k) {
            const Segment::Candidate& cand = seg.candidate(cand_indices[k]);
            const double pen = cand_penalties[k];
            MozcBeamNode next_node = node;
            next_node.segment_values.push_back(cand.value);
            next_node.total_viterbi_cost += cand.cost;
            next_node.total_penalty += pen;
            next_node.total_cost += static_cast<double>(cand.cost) + pen;
            next_mbeam.push_back(std::move(next_node));
          }
        }
        std::stable_sort(next_mbeam.begin(), next_mbeam.end(),
                         [](const MozcBeamNode& a, const MozcBeamNode& b) {
                           return a.total_cost < b.total_cost;
                         });
        if (next_mbeam.size() > beam_cap) {
          next_mbeam.resize(beam_cap);
        }
      }
      mbeam = std::move(next_mbeam);
    }

    // Fill remaining slots from Mozc beams: first prioritize paths introducing
    // an unseen runner-up value on any segment (prioritizing segments that
    // still have only 1 distinct value in `paths`), then fill by total_cost.
    std::vector<size_t> seg_distinct_counts(num_segs, 0);
    auto update_distinct_for = [&](const GruRewriter::BeamPathSnapshot& p) {
      for (size_t off = 0; off < num_segs; ++off) {
        bool seen = false;
        for (size_t pi = 0; pi + 1 < paths.size(); ++pi) {
          if (paths[pi].segment_values[off] == p.segment_values[off]) {
            seen = true;
            break;
          }
        }
        if (!seen) {
          ++seg_distinct_counts[off];
        }
      }
    };
    for (size_t off = 0; off < num_segs; ++off) {
      std::vector<absl::string_view> uniq;
      for (const auto& ep : paths) {
        if (std::find(uniq.begin(), uniq.end(),
                      absl::string_view(ep.segment_values[off])) ==
            uniq.end()) {
          uniq.push_back(ep.segment_values[off]);
        }
      }
      seg_distinct_counts[off] = uniq.size();
    }

    std::vector<bool> mbeam_used(mbeam.size(), false);
    while (paths.size() < max_beams) {
      int best_mi = -1;
      int best_priority = 0;  // 2 = covers single-value seg, 1 = any new piece
      for (size_t mi = 0; mi < mbeam.size(); ++mi) {
        if (mbeam_used[mi]) {
          continue;
        }
        int prio = 0;
        for (size_t off = 0; off < num_segs; ++off) {
          bool seen = false;
          for (const auto& ep : paths) {
            if (ep.segment_values[off] == mbeam[mi].segment_values[off]) {
              seen = true;
              break;
            }
          }
          if (!seen) {
            prio = std::max(prio, seg_distinct_counts[off] <= 1 ? 2 : 1);
          }
        }
        if (prio > best_priority) {
          best_priority = prio;
          best_mi = static_cast<int>(mi);
          if (best_priority == 2) {
            break;
          }
        }
      }
      if (best_mi < 0) {
        break;
      }
      mbeam_used[best_mi] = true;
      GruRewriter::BeamPathSnapshot p;
      p.segment_values = std::move(mbeam[best_mi].segment_values);
      p.total_viterbi_cost = mbeam[best_mi].total_viterbi_cost;
      p.total_penalty = mbeam[best_mi].total_penalty;
      for (const auto& v : p.segment_values) {
        p.text.append(v);
      }
      const size_t before = paths.size();
      append_unique_path(std::move(p));
      if (paths.size() > before) {
        update_distinct_for(paths.back());
      }
    }

    for (size_t mi = 0; mi < mbeam.size() && paths.size() < max_beams; ++mi) {
      if (mbeam_used[mi]) {
        continue;
      }
      GruRewriter::BeamPathSnapshot p;
      p.segment_values = std::move(mbeam[mi].segment_values);
      p.total_viterbi_cost = mbeam[mi].total_viterbi_cost;
      p.total_penalty = mbeam[mi].total_penalty;
      for (const auto& v : p.segment_values) {
        p.text.append(v);
      }
      append_unique_path(std::move(p));
    }
  }

  while (gru_cursor < gru_beams.size() && paths.size() < max_beams) {
    append_unique_path(std::move(gru_beams[gru_cursor++]));
  }

  if (paths.empty() || (paths.size() < 2 && !gen_fallback_allowed)) {
    return out;
  }

  std::vector<std::string> path_texts;
  path_texts.reserve(paths.size());
  for (const auto& p : paths) {
    path_texts.push_back(p.text);
  }

  const zenzai::ZenzaiScoreResult score_res = ScoreSpanCandidates(
      prompt, path_texts, snap, timeout_ms, /*record_router_outcome=*/true,
      /*update_latency_ema=*/is_live_conversion);
  out.timed_out = score_res.timed_out;
  if (!score_res.ok) {
    return out;
  }
  out.used_zenzai = true;

  std::vector<float> gru_deltas(path_texts.size(), 0.0f);
  if (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr) {
    gru_deltas = gru_rewriter_->ScoreCandidateDeltas(prompt.left_context,
                                                     path_texts);
  }

  struct RankedPath {
    size_t path_idx = 0;
    double cost = 0.0;
  };
  std::vector<RankedPath> ranked;
  ranked.reserve(paths.size());
  for (size_t p = 0; p < paths.size(); ++p) {
    if (p >= score_res.log_probs.size() || !score_res.log_probs[p].has_value()) {
      continue;
    }
    const double m_span = ComputeWeightedSpanScriptMultiplier(
        gru_rewriter_, snap.config, paths[p].segment_values);
    double total_hist_bonus = 0.0;
    for (size_t offset = 0; offset < num_segs; ++offset) {
      const Segment& seg = segments->segment(span_start + offset);
      const std::string& val = paths[p].segment_values[offset];
      for (size_t ci = 0; ci < seg.candidates_size(); ++ci) {
        const auto& cand = seg.candidate(ci);
        if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
          continue;
        }
        if (cand.value == val) {
          if (HasUserSegmentHistoryAttr(cand)) {
            total_hist_bonus += ComputeCandidateHistoryBonus(snap.config, cand);
          }
          break;
        }
      }
    }
    const double cost =
        ComputeCombinedConversionCost(
            paths[p].total_viterbi_cost, paths[p].total_penalty,
            *score_res.log_probs[p], m_span, gru_deltas[p], gamma,
            alpha_delta) -
        total_hist_bonus;
    ranked.push_back({p, cost});
  }
  if (ranked.empty()) {
    return out;
  }
  std::stable_sort(ranked.begin(), ranked.end(),
                   [](const RankedPath& a, const RankedPath& b) {
                     return a.cost < b.cost;
                   });
  const size_t best_idx = ranked[0].path_idx;
  const double best_combined_cost = ranked[0].cost;

  out.speculative_hit = (best_idx == 0);
  for (size_t offset = 0; offset < num_segs; ++offset) {
    Segment* seg = segments->mutable_segment(span_start + offset);
    if (seg->candidates_size() == 0) {
      continue;
    }
    int next_pos = 0;
    for (size_t r = 0; r < ranked.size(); ++r) {
      const size_t path_idx = ranked[r].path_idx;
      const std::string& target = paths[path_idx].segment_values[offset];
      if (target.empty()) {
        continue;
      }
      bool already_placed = false;
      for (int p_idx = 0;
           p_idx < next_pos && p_idx < static_cast<int>(seg->candidates_size());
           ++p_idx) {
        if (seg->candidate(p_idx).value == target) {
          already_placed = true;
          break;
        }
      }
      if (already_placed) {
        continue;
      }
      for (int ci = next_pos; ci < static_cast<int>(seg->candidates_size());
           ++ci) {
        const auto& cand = seg->candidate(ci);
        if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
          continue;
        }
        if (cand.value == target) {
          if (ci != next_pos) {
            seg->move_candidate(ci, next_pos);
            out.modified = true;
            if (next_pos == 0) {
              seg->mutable_candidate(0)->attributes |=
                  converter::Attribute::CONTEXT_SENSITIVE;
            }
          }
          if (snap.config.show_gru_score &&
              path_idx < score_res.log_probs.size() &&
              score_res.log_probs[path_idx].has_value()) {
            Segment::Candidate* placed = seg->mutable_candidate(next_pos);
            const bool has_hist = HasUserSegmentHistoryAttr(*placed);
            UpdateZenzaiCandidateDescription(
                placed, *score_res.log_probs[path_idx], gru_deltas[path_idx],
                ranked[r].cost, "ZENZ:", has_hist,
                has_hist ? ComputeCandidateHistoryBonus(snap.config, *placed)
                         : 0.0,
                has_hist ? std::max<uint32_t>(1, placed->user_history_count)
                         : 0);
          }
          ++next_pos;
          break;
        }
      }
    }
    if (PinNonTop1TypoCandidates(seg)) {
      out.modified = true;
    }
  }

  // Phase 2 (Option B): Conditional multi-segment OOV generation fallback.
  // Preserves all segment boundaries via AlignToExistingSegments; never merges.
  if (score_res.log_probs[best_idx].has_value()) {
    const size_t reading_chars = Util::CharsLen(prompt.reading_hiragana);
    if (reading_chars > 0) {
      out.best_zenzai_lp_per_char =
          *score_res.log_probs[best_idx] / static_cast<float>(reading_chars);
    }
    const int32_t remaining_ms =
        timeout_ms - static_cast<int32_t>(std::ceil(score_res.elapsed_ms));
    if (ShouldTriggerGenerationFallback(
            snap.config, is_live_conversion, reading_chars,
            *score_res.log_probs[best_idx], max_seg_min_cost,
            score_res.timed_out, remaining_ms)) {
      const auto gen_opt = GenerateSpanCandidate(
          prompt, snap, remaining_ms, is_live_conversion);
      if (gen_opt.has_value()) {
        const std::string gen_text = NormalizeOutputPunctuationToMatchDraft(
            path_texts[best_idx], gen_opt->first);
        const float gen_lp = gen_opt->second;
        bool already_scored = false;
        for (const auto& t : path_texts) {
          if (t == gen_text) {
            already_scored = true;
            break;
          }
        }
        if (!already_scored &&
            ExtractPunctuationSequence(gen_text) ==
                ExtractPunctuationSequence(path_texts[best_idx]) &&
            PreservesReadingForGeneration(prompt.reading_hiragana, gen_text)) {
          const std::optional<std::vector<std::string>> aligned =
              zenzai::AlignToExistingSegments(*segments, span_start, span_end,
                                              gen_text);
          bool punct_ok = aligned.has_value() && aligned->size() == num_segs;
          if (punct_ok) {
            for (size_t offset = 0; offset < num_segs; ++offset) {
              const Segment& seg = segments->segment(span_start + offset);
              if (!PreservesSegmentPunctuation(seg.key(), SegmentTopText(seg),
                                               (*aligned)[offset]) ||
                  !PreservesReadingForGeneration(seg.key(),
                                                 (*aligned)[offset])) {
                punct_ok = false;
                break;
              }
            }
          }
          if (punct_ok) {
            double gen_pen = 0.0;
            for (size_t offset = 0; offset < num_segs; ++offset) {
              if (gru_rewriter_ == nullptr) {
                break;
              }
              const Segment& seg = segments->segment(span_start + offset);
              const int32_t seg_cost =
                  seg.candidates_size() > 0 ? ComputeSegmentMinCost(seg) : 1000;
              const Segment::Candidate synth =
                  MakeSyntheticCandidate(&seg, (*aligned)[offset], seg_cost);
              gen_pen += GruRewriter::ComputeCandidatePenalty(synth, snap.config);
            }
            float gen_delta = 0.0f;
            if (snap.config.enable_zenzai_gru_delta &&
                gru_rewriter_ != nullptr) {
              const std::vector<float> deltas =
                  gru_rewriter_->ScoreCandidateDeltas(prompt.left_context,
                                                      {gen_text});
              if (!deltas.empty()) {
                gen_delta = deltas[0];
              }
            }
            const double gen_mult = ComputeWeightedSpanScriptMultiplier(
                gru_rewriter_, snap.config, *aligned);
            // Option A already subtracted user_history_bonus per history
            // segment in best_combined_cost; do not double-penalize Option B.
            const double gen_cost = ComputeCombinedConversionCost(
                paths[best_idx].total_viterbi_cost,
                snap.config.zenzai_gen_promotion_cost_penalty + gen_pen,
                gen_lp, gen_mult, gen_delta, gamma, alpha_delta);

            const bool promote_top1 = (gen_cost < best_combined_cost);
            const bool insert_top2 =
                (!promote_top1 && !is_live_conversion &&
                 gen_cost < best_combined_cost + kOptionBTop2MaxCostMargin);
            if (promote_top1 || insert_top2) {
              const int target_pos = promote_top1 ? 0 : 1;
              for (size_t offset = 0; offset < num_segs; ++offset) {
                Segment* seg = segments->mutable_segment(span_start + offset);
                if (IsJapanesePunctuationKey(seg->key())) {
                  continue;
                }
                const int32_t seg_cost =
                    seg->candidates_size() > 0 ? ComputeSegmentMinCost(*seg) : 1000;
                const int placed_idx = MoveOrInsertGeneratedPiece(
                    seg, (*aligned)[offset], seg_cost, target_pos,
                    &out.modified);
                if (snap.config.show_gru_score && placed_idx >= 0 &&
                    placed_idx < static_cast<int>(seg->candidates_size()) &&
                    (promote_top1 || placed_idx == 1)) {
                  UpdateZenzaiCandidateDescription(
                      seg->mutable_candidate(placed_idx), gen_lp, gen_delta,
                      gen_cost, "ZENZ-GEN:");
                }
              }
              if (promote_top1) {
                out.speculative_hit = false;
              }
            }
          }
        }
      }
    }
  }
  return out;
}

ZenzaiRewriter::SpanRerankOutcome ZenzaiRewriter::RefineTypoSpanWithZenzai(
    const ConversionRequest& request, Segments* segments, size_t seg_idx,
    size_t span_count, const RuntimeSnapshot& snap) const {
  SpanRerankOutcome out;
  if (segments == nullptr || seg_idx >= segments->segments_size() ||
      span_count == 0 || seg_idx + span_count > segments->segments_size() ||
      !snap.config.typo_enable_zenzai_refinement) {
    return out;
  }

  Segment* seg = segments->mutable_segment(seg_idx);
  if (seg->candidates_size() == 0 ||
      (seg->candidate(0).attributes & converter::Attribute::TYPING_CORRECTION) ==
          0) {
    return out;
  }

  const std::string target_reading = seg->candidate(0).key;
  if (target_reading.empty()) {
    return out;
  }

  const double gamma = std::max(0.0, snap.config.zenzai_score_weight);
  const double alpha_delta =
      (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr)
          ? std::max(0.0, snap.config.zenzai_gru_delta_weight)
          : 0.0;
  const size_t max_cands = static_cast<size_t>(
      std::max<int32_t>(2, snap.config.zenzai_max_rerank_candidates));

  struct TypoEntry {
    const Segment::Candidate* cand_ptr = nullptr;
    double combined_cost = 0.0;
    float zenzai_lp = 0.0f;
    float gru_delta = 0.0f;
    bool scored = false;
    size_t orig_order = 0;
  };
  std::vector<TypoEntry> entries;
  std::vector<std::string> cand_texts;
  size_t group_end = 0;
  while (group_end < seg->candidates_size()) {
    const Segment::Candidate& cand = seg->candidate(group_end);
    if ((cand.attributes & converter::Attribute::TYPING_CORRECTION) == 0 ||
        cand.key != target_reading ||
        cand.effective_converted_segment_count() != span_count) {
      break;
    }
    if (entries.size() < max_cands && !cand.value.empty()) {
      bool dup = false;
      for (const auto& t : cand_texts) {
        if (t == cand.value) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        entries.push_back({&cand, 0.0, 0.0f, 0.0f, false, entries.size()});
        cand_texts.push_back(cand.value);
      }
    }
    ++group_end;
  }

  if (entries.size() < 2) {
    return out;
  }

  zenzai::PromptInput prompt;
  prompt.reading_hiragana = target_reading;
  prompt.left_context = BuildSpanLeftContext(&request, *segments, seg_idx);
  prompt.right_context =
      BuildSpanRightContext(&request, *segments, seg_idx + span_count);
  prompt.profile = snap.config.zenzai_profile;
  prompt.topic = snap.config.zenzai_topic;
  prompt.style = snap.config.zenzai_style;
  prompt.preference = snap.config.zenzai_preference;
  prompt.version = zenzai::ParsePromptVersion(snap.config.zenzai_prompt_version);
  prompt.max_left_context_chars = static_cast<size_t>(
      std::max<int32_t>(0, snap.config.zenzai_max_left_context_chars));
  prompt.max_right_context_chars = static_cast<size_t>(
      std::max<int32_t>(0, snap.config.zenzai_max_right_context_chars));

  const zenzai::ZenzaiScoreResult score_res = ScoreSpanCandidates(
      prompt, cand_texts, snap, snap.config.zenzai_conversion_timeout_ms,
      /*record_router_outcome=*/true, /*update_latency_ema=*/false);
  out.timed_out = score_res.timed_out;
  if (!score_res.ok) {
    return out;
  }
  out.used_zenzai = true;

  std::vector<float> gru_deltas(cand_texts.size(), 0.0f);
  if (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr) {
    gru_deltas =
        gru_rewriter_->ScoreCandidateDeltas(prompt.left_context, cand_texts);
  }

  const Segment::Candidate* orig_top = &seg->candidate(0);
  for (size_t e = 0; e < entries.size(); ++e) {
    if (e >= score_res.log_probs.size() || !score_res.log_probs[e].has_value()) {
      continue;
    }
    const double pen =
        (gru_rewriter_ != nullptr)
            ? GruRewriter::ComputeCandidatePenalty(*entries[e].cand_ptr,
                                                   snap.config)
            : 0.0;
    const double mult =
        (gru_rewriter_ != nullptr)
            ? GruRewriter::ComputeTextScriptMultiplier(
                  entries[e].cand_ptr->value, snap.config)
            : 1.0;
    entries[e].zenzai_lp = *score_res.log_probs[e];
    entries[e].gru_delta = gru_deltas[e];
    entries[e].combined_cost =
        static_cast<double>(entries[e].cand_ptr->cost) + pen -
        gamma * ApplyScriptMultiplierToLogProb(entries[e].zenzai_lp, mult) -
        alpha_delta * static_cast<double>(entries[e].gru_delta);
    entries[e].scored = true;
  }

  std::stable_sort(entries.begin(), entries.end(),
                   [](const TypoEntry& a, const TypoEntry& b) {
                     if (a.scored != b.scored) {
                       return a.scored;
                     }
                     if (!a.scored) {
                       return a.orig_order < b.orig_order;
                     }
                     if (a.combined_cost != b.combined_cost) {
                       return a.combined_cost < b.combined_cost;
                     }
                     return a.orig_order < b.orig_order;
                   });

  for (size_t target_idx = 0; target_idx < entries.size(); ++target_idx) {
    const Segment::Candidate* target_ptr = entries[target_idx].cand_ptr;
    for (size_t cur_idx = target_idx; cur_idx < group_end; ++cur_idx) {
      if (&seg->candidate(cur_idx) == target_ptr) {
        if (cur_idx != target_idx) {
          seg->move_candidate(static_cast<int>(cur_idx),
                              static_cast<int>(target_idx));
          out.modified = true;
        }
        break;
      }
    }
  }
  out.speculative_hit = (&seg->candidate(0) == orig_top);
  if (snap.config.show_gru_score) {
    for (size_t i = 0; i < entries.size(); ++i) {
      if (!entries[i].scored) {
        continue;
      }
      UpdateZenzaiCandidateDescription(
          seg->mutable_candidate(static_cast<int>(i)), entries[i].zenzai_lp,
          entries[i].gru_delta, entries[i].combined_cost);
    }
  }
  return out;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckResizeInternal(const ConversionRequest& request,
                                    const Segments& segments,
                                    bool allow_when_resized) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters ||
      request.options().skip_zenzai_rewriter ||
      immutable_converter_ == nullptr) {
    return std::nullopt;
  }
  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  // Live conversion resegmentation is handled locally by GruRewriter.
  if (is_live_conversion) {
    return std::nullopt;
  }
  if (!allow_when_resized && segments.resized()) {
    return std::nullopt;
  }
  if (!allow_when_resized && HasUserBoundaryHistory(request, segments)) {
    return std::nullopt;
  }
  if (segments.conversion_segments_size() == 0 ||
      request.request_type() != ConversionRequest::CONVERSION) {
    return std::nullopt;
  }

  RuntimeSnapshot snap;
  if (!PrepareRuntimeState(&request.context(), /*ensure_engine_loaded=*/true,
                           &snap)) {
    return std::nullopt;
  }
  if (!snap.engine_loaded || snap.engine_mode == zenzai::EngineMode::kGru ||
      !snap.config.enable_resegmentation) {
    return std::nullopt;
  }

  const size_t history_size = segments.history_segments_size();
  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      segments, history_size, /*only_free=*/allow_when_resized,
      /*allow_fixed_value=*/false);

  for (const JapaneseSpan& span : spans) {
    std::string total_key;
    std::vector<uint8_t> default_sizes;
    default_sizes.reserve(span.end - span.start);
    size_t total_char_len = 0;
    std::string default_top_text;
    std::vector<std::string> default_pieces;
    default_pieces.reserve(span.end - span.start);
    int32_t default_viterbi_cost = 0;
    double default_penalty = 0.0;
    bool valid_span = true;

    for (size_t i = span.start; i < span.end; ++i) {
      const Segment& seg = segments.segment(i);
      const size_t seg_chars = Util::CharsLen(seg.key());
      if (seg_chars == 0 || seg_chars > 255) {
        valid_span = false;
        break;
      }
      total_key.append(seg.key());
      default_sizes.push_back(static_cast<uint8_t>(seg_chars));
      total_char_len += seg_chars;
      if (seg.candidates_size() > 0) {
        const Segment::Candidate& top = seg.candidate(0);
        default_top_text.append(top.value);
        default_pieces.push_back(top.value);
        default_viterbi_cost += top.cost;
        if (gru_rewriter_ != nullptr) {
          default_penalty +=
              GruRewriter::ComputeCandidatePenalty(top, snap.config);
        }
      } else {
        default_top_text.append(seg.key());
        default_pieces.emplace_back(seg.key());
      }
    }
    if (!valid_span || total_char_len < 3 || total_char_len > 60) {
      continue;
    }

    const zenzai::PromptInput prompt =
        BuildSpanPromptInput(&request, segments, span, snap.config);

    zenzai::RouteInput rinput;
    rinput.mode = snap.engine_mode;
    rinput.zenzai_available = true;
    rinput.is_live_conversion = false;
    rinput.span_char_len = total_char_len;
    rinput.num_segments = span.end - span.start;
    rinput.has_left_context = !prompt.left_context.empty();
    if (gru_rewriter_ != nullptr) {
      rinput.gru_confidence_margin =
          static_cast<double>(gru_rewriter_->last_confidence_margin());
    }

    if (router_.SelectEngine(rinput, snap.router_config) !=
        zenzai::SelectedEngine::kZenzai) {
      continue;
    }

    size_t conv_char_offset = 0;
    for (size_t i = history_size; i < span.start; ++i) {
      conv_char_offset += Util::CharsLen(segments.segment(i).key());
    }
    const std::vector<std::pair<size_t, size_t>> target_atomic_spans =
        converter::SliceAtomicRomajiSpans(segments.atomic_romaji_spans(),
                                          conv_char_offset, total_char_len);

    Segments tmp_segments;
    for (size_t i = 0; i < span.start; ++i) {
      const Segment& src_seg = segments.segment(i);
      if (src_seg.key().empty()) {
        continue;
      }
      Segment* copy_seg = tmp_segments.add_segment();
      *copy_seg = src_seg;
      copy_seg->set_segment_type(Segment::HISTORY);
      if (copy_seg->candidates_size() == 0) {
        Segment::Candidate* cand = copy_seg->add_candidate();
        cand->key = copy_seg->key();
        cand->value = copy_seg->key();
        cand->content_key = copy_seg->key();
        cand->content_value = copy_seg->key();
      }
    }
    Segment* target_seg = tmp_segments.add_segment();
    target_seg->set_key(total_key);
    target_seg->set_segment_type(Segment::FREE);
    tmp_segments.set_atomic_romaji_spans(target_atomic_spans);

    ConversionOptions options;
    options.request_type = RequestType::PREDICTION;
    options.create_partial_candidates = false;
    options.max_conversion_candidates_size = 12;

    const bool imm_ok = immutable_converter_->Convert(options, &tmp_segments) &&
                        tmp_segments.conversion_segments_size() > 0 &&
                        tmp_segments.conversion_segment(0).candidates_size() > 0;

    struct SegOption {
      std::string value;
      std::vector<uint8_t> sizes;
      int32_t viterbi_cost = 0;
      double penalty = 0.0;
      double script_mult = 1.0;
    };
    const double default_script_mult = ComputeWeightedSpanScriptMultiplier(
        gru_rewriter_, snap.config, default_pieces);
    std::vector<SegOption> options_list;
    options_list.push_back({default_top_text, default_sizes,
                            default_viterbi_cost, default_penalty,
                            default_script_mult});

    const size_t max_cands = static_cast<size_t>(
        std::max<int32_t>(2, snap.config.zenzai_max_rerank_candidates));

    std::optional<int32_t> min_pred_default_cost;
    if (imm_ok) {
      const Segment& sim_seg = tmp_segments.conversion_segment(0);
      for (int ci = 0; ci < sim_seg.candidates_size(); ++ci) {
        const Segment::Candidate& cand = sim_seg.candidate(ci);
        if (cand.value.empty()) {
          continue;
        }
        std::vector<uint8_t> cand_sizes;
        std::vector<std::string> inner_pieces;
        size_t sum = 0;
        for (const auto& inner : cand.inner_segments()) {
          const size_t len = Util::CharsLen(inner.GetKey());
          if (len == 0 || len > 255) {
            cand_sizes.clear();
            break;
          }
          cand_sizes.push_back(static_cast<uint8_t>(len));
          inner_pieces.emplace_back(inner.GetValue());
          sum += len;
        }
        if (cand_sizes.empty() || sum != total_char_len ||
            cand_sizes.size() > 8 ||
            SplitsAtomicSpan(cand_sizes, target_atomic_spans) ||
            !PreservesPunctuationBoundaries(segments, span.start, span.end,
                                            cand_sizes) ||
            ExtractPunctuationSequence(cand.value) !=
                ExtractPunctuationSequence(default_top_text)) {
          continue;
        }
        if (cand_sizes == default_sizes &&
            (!min_pred_default_cost.has_value() ||
             cand.cost < *min_pred_default_cost)) {
          min_pred_default_cost = cand.cost;
        }

        const double cand_pen =
            (gru_rewriter_ != nullptr)
                ? GruRewriter::ComputeCandidatePenalty(cand, snap.config)
                : 0.0;
        const double cand_script_mult = ComputeWeightedSpanScriptMultiplier(
            gru_rewriter_, snap.config, inner_pieces);

        bool duplicate = false;
        for (size_t oi = 0; oi < options_list.size(); ++oi) {
          if (options_list[oi].value == cand.value) {
            duplicate = true;
            if (oi > 0 &&
                static_cast<double>(cand.cost) + cand_pen <
                    static_cast<double>(options_list[oi].viterbi_cost) +
                        options_list[oi].penalty) {
              options_list[oi].viterbi_cost = cand.cost;
              options_list[oi].penalty = cand_pen;
              options_list[oi].script_mult = cand_script_mult;
              options_list[oi].sizes = std::move(cand_sizes);
            }
            break;
          }
        }
        if (!duplicate && options_list.size() < max_cands) {
          options_list.push_back({cand.value, std::move(cand_sizes), cand.cost,
                                  cand_pen, cand_script_mult});
        }
      }
    }

    if (min_pred_default_cost.has_value()) {
      // Align default_sizes cost to the PREDICTION scale used by imm_ok
      // candidates so multi-segment CONVERSION sums do not falsely lose to
      // PREDICTION candidates on Viterbi baseline differences alone.
      options_list[0].viterbi_cost =
          std::min(options_list[0].viterbi_cost, *min_pred_default_cost);
    }

    // Also run Zenzai generation (speculative with default_top_text) on
    // multi-segment spans so Zenzai can propose clean multi-segment
    // re-segmentations when Mozc's top lattice predictions missed them.
    if (span.end - span.start >= 2 && imm_ok) {
      const std::string prompt_key = zenzai::BuildZenzaiPrompt(prompt);
      bool gen_cached = false;
      bool gen_ok = false;
      bool gen_speculative_hit = false;
      bool gen_timed_out = false;
      std::string gen_output_text;

      {
        absl::MutexLock l(mutex_);
        if (const GenCacheEntry* cached =
                LookupGenCacheLocked(prompt_key, snap.ngram_epoch);
            cached != nullptr) {
          gen_cached = true;
          gen_ok = cached->ok;
          gen_output_text = cached->output_text;
          gen_speculative_hit = (gen_ok && gen_output_text == default_top_text);
        }
      }

      if (!gen_cached) {
        zenzai::ZenzaiRequest zreq;
        zreq.prompt = prompt;
        zreq.draft_text = default_top_text;
        zreq.timeout_ms = snap.config.zenzai_conversion_timeout_ms;
        zreq.max_new_tokens = static_cast<int32_t>(
            std::min<size_t>(96, total_char_len * 3 + 8));
        if (snap.config.enable_zenzai_personalization) {
          zreq.personal_ngram = &personal_ngram_;
          zreq.personalization_scale =
              static_cast<float>(snap.config.zenzai_personalization_scale);
        }
        const zenzai::ZenzaiResult zres = engine_->Convert(zreq);
        if (zres.timed_out) {
          router_.RecordZenzaiOutcome(zres.elapsed_ms, /*timed_out=*/true,
                                      snap.router_config, absl::Now(),
                                      /*update_latency_ema=*/false);
          gen_timed_out = true;
        } else {
          const bool valid_out =
              zres.ok && !zres.output_text.empty() &&
              strings::IsValidUtf8(zres.output_text) &&
              (Util::CharsLen(zres.output_text) <= total_char_len * 2 + 4);
          const float gen_lp =
              (zres.sum_log_prob == 0.0f && zres.avg_log_prob < 0.0f)
                  ? zres.avg_log_prob
                  : zres.sum_log_prob;
          {
            absl::MutexLock l(mutex_);
            if (personal_ngram_epoch_ == snap.ngram_epoch) {
              StoreGenCacheLocked(
                  prompt_key, snap.ngram_epoch, valid_out,
                  valid_out ? zres.output_text : std::string(), gen_lp);
            }
          }
          gen_ok = valid_out;
          gen_speculative_hit = zres.speculative_hit;
          if (valid_out) {
            gen_output_text = zres.output_text;
          }
        }
      }

      if (gen_timed_out) {
        continue;
      }

      const std::string norm_zres_text =
          (gen_ok && !gen_output_text.empty())
              ? NormalizeOutputPunctuationToMatchDraft(default_top_text,
                                                       gen_output_text)
              : std::string();
      if (gen_ok && !gen_speculative_hit && !norm_zres_text.empty() &&
          norm_zres_text != default_top_text &&
          ExtractPunctuationSequence(norm_zres_text) ==
              ExtractPunctuationSequence(default_top_text) &&
          !zenzai::AlignToExistingSegments(segments, span.start, span.end,
                                           norm_zres_text)
               .has_value()) {
        // Reuse the already-computed PREDICTION lattice from tmp_segments
        // instead of invoking ImmutableConverter::Convert a second time.
        const Segment& sim_seg = tmp_segments.conversion_segment(0);
        std::optional<zenzai::ResizeProposal> proposal;
        for (int ci = 0; ci < sim_seg.candidates_size(); ++ci) {
          const Segment::Candidate& cand = sim_seg.candidate(ci);
          if (cand.value != norm_zres_text) {
            continue;
          }
          std::vector<uint8_t> cand_sizes;
          std::vector<std::string> cand_values;
          size_t sum = 0;
          for (const auto& inner : cand.inner_segments()) {
            const size_t len = Util::CharsLen(inner.GetKey());
            if (len == 0 || len > 255) {
              cand_sizes.clear();
              cand_values.clear();
              break;
            }
            cand_sizes.push_back(static_cast<uint8_t>(len));
            cand_values.emplace_back(inner.GetValue());
            sum += len;
          }
          if (cand_sizes.size() >= 2 && sum == total_char_len &&
              cand_sizes.size() <= 8 && cand_sizes != default_sizes &&
              !SplitsAtomicSpan(cand_sizes, target_atomic_spans) &&
              PreservesPunctuationBoundaries(segments, span.start, span.end,
                                             cand_sizes)) {
            proposal = zenzai::ResizeProposal{std::move(cand_sizes),
                                              std::move(cand_values)};
            break;
          }
        }
        if (proposal.has_value()) {
          bool already = false;
          for (const auto& opt : options_list) {
            if (opt.value == norm_zres_text &&
                opt.sizes == proposal->segment_char_sizes) {
              already = true;
              break;
            }
          }
          if (!already) {
            Segment synth_span_seg;
            synth_span_seg.set_key(total_key);
            if (segments.segment(span.start).candidates_size() > 0) {
              Segment::Candidate* r = synth_span_seg.add_candidate();
              *r = segments.segment(span.start).candidate(0);
              r->key = total_key;
              r->value = norm_zres_text;
            }
            const Segment::Candidate synth_cand = MakeSyntheticCandidate(
                &synth_span_seg, norm_zres_text, options_list[0].viterbi_cost);
            const double cand_pen =
                (gru_rewriter_ != nullptr)
                    ? GruRewriter::ComputeCandidatePenalty(synth_cand,
                                                           snap.config)
                    : 0.0;
            const double cand_script_mult =
                proposal->segment_values.empty()
                    ? 1.0
                    : ComputeWeightedSpanScriptMultiplier(
                          gru_rewriter_, snap.config, proposal->segment_values);
            options_list.push_back({norm_zres_text,
                                    std::move(proposal->segment_char_sizes),
                                    options_list[0].viterbi_cost,
                                    cand_pen +
                                        snap.config.zenzai_gen_promotion_cost_penalty,
                                    cand_script_mult});
          }
        }
      }
    }

    bool has_alternative_boundary = false;
    for (size_t oi = 1; oi < options_list.size(); ++oi) {
      if (options_list[oi].sizes != default_sizes) {
        has_alternative_boundary = true;
        break;
      }
    }
    if (!has_alternative_boundary) {
      continue;
    }

    std::vector<std::string> cand_texts;
    cand_texts.reserve(options_list.size());
    for (const auto& opt : options_list) {
      cand_texts.push_back(opt.value);
    }

    const zenzai::ZenzaiScoreResult score_res = ScoreSpanCandidates(
        prompt, cand_texts, snap, snap.config.zenzai_conversion_timeout_ms,
        /*record_router_outcome=*/true, /*update_latency_ema=*/false);
    if (!score_res.ok || !score_res.log_probs[0].has_value()) {
      continue;
    }

    std::vector<float> gru_deltas(cand_texts.size(), 0.0f);
    if (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr) {
      gru_deltas = gru_rewriter_->ScoreCandidateDeltas(prompt.left_context,
                                                       cand_texts);
    }

    const double gamma = std::max(0.0, snap.config.zenzai_score_weight);
    const double alpha_delta =
        (snap.config.enable_zenzai_gru_delta && gru_rewriter_ != nullptr)
            ? std::max(0.0, snap.config.zenzai_gru_delta_weight)
            : 0.0;

    auto eval_option = [&](size_t oi) {
      return static_cast<double>(options_list[oi].viterbi_cost) +
             options_list[oi].penalty -
             gamma * ApplyScriptMultiplierToLogProb(
                         *score_res.log_probs[oi],
                         options_list[oi].script_mult) -
             alpha_delta * static_cast<double>(gru_deltas[oi]);
    };

    double default_eval_cost = eval_option(0);
    double best_eval_cost = default_eval_cost;
    std::vector<uint8_t> best_sizes = default_sizes;

    for (size_t oi = 1; oi < options_list.size(); ++oi) {
      if (oi >= score_res.log_probs.size() ||
          !score_res.log_probs[oi].has_value()) {
        continue;
      }
      const double cost = eval_option(oi);
      if (options_list[oi].sizes == default_sizes) {
        default_eval_cost = std::min(default_eval_cost, cost);
      } else if (!min_pred_default_cost.has_value() && gamma > 0.0 &&
                 options_list[oi].script_mult >= options_list[0].script_mult &&
                 (*score_res.log_probs[oi] + 1.5 <
                  *score_res.log_probs[0])) {
        // Without a same-segmentation PREDICTION Viterbi baseline, block splits
        // that Zenzai itself considers substantially less natural.
        continue;
      }
      if (cost < best_eval_cost) {
        best_eval_cost = cost;
        best_sizes = options_list[oi].sizes;
      }
    }

    if (best_sizes != default_sizes &&
        (default_eval_cost - best_eval_cost) >=
            snap.config.resegment_threshold) {
      if (auto req = BuildResizeSegmentsRequest(span.start - history_size,
                                                best_sizes);
          req.has_value()) {
        return req;
      }
    }
  }
  return std::nullopt;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckResizeSegmentsRequest(const ConversionRequest& request,
                                           const Segments& segments) const {
  return CheckResizeInternal(request, segments, /*allow_when_resized=*/false);
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckAdditionalResizeSegmentsRequest(
    const ConversionRequest& request, const Segments& segments) const {
  return CheckResizeInternal(request, segments, /*allow_when_resized=*/true);
}

bool ZenzaiRewriter::HasUserBoundaryHistory(const ConversionRequest& request,
                                            const Segments& segments) const {
  UserBoundaryHistoryCallback cb;
  {
    absl::MutexLock l(callback_mutex_);
    cb = user_boundary_history_callback_;
  }
  return cb ? cb(request, segments) : false;
}

bool ZenzaiRewriter::Rewrite(const ConversionRequest& request,
                             Segments* segments) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters ||
      request.options().skip_zenzai_rewriter || segments == nullptr ||
      segments->conversion_segments_size() == 0) {
    return false;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  RuntimeSnapshot snap;
  // Keep live conversion keystrokes on fast GRU unless explicit "zenzai" mode
  // is selected; pre-auto-commit verification uses ReviewLiveAutoCommit().
  if (!PrepareRuntimeState(&request.context(), /*ensure_engine_loaded=*/true,
                           &snap,
                           /*skip_live_non_zenzai=*/is_live_conversion)) {
    return false;
  }

  // Detect fresh composition session after Esc/Cancel so live hysteresis does
  // not bleed across unrelated inputs.
  if (is_live_conversion) {
    std::string cur_key;
    for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
      const absl::string_view k = segments->conversion_segment(i).key();
      cur_key.append(k.data(), k.size());
    }
    absl::MutexLock l(mutex_);
    if (!cur_key.empty() && !last_live_key_.empty() &&
        FirstUtf8Char(cur_key) != FirstUtf8Char(last_live_key_)) {
      router_.ResetLiveSession();
    }
    last_live_key_ = std::move(cur_key);
  }

  bool any_modified = false;
  bool used_zenzai_any = false;
  bool any_spec_hit = false;
  bool any_timed_out = false;

  if (snap.engine_loaded && snap.engine_mode != zenzai::EngineMode::kGru) {
    // Stage C2: Refine Top-1 TYPING_CORRECTION readings already chosen by
    // GruRewriter + TypoCorrector during normal conversion.
    if (!is_live_conversion && snap.config.typo_enable_zenzai_refinement &&
        (snap.engine_mode == zenzai::EngineMode::kZenzai ||
         !router_.is_in_cooldown())) {
      for (size_t i = segments->history_segments_size();
           i < segments->segments_size();) {
        const Segment& seg = segments->segment(i);
        if (seg.candidates_size() > 0 &&
            (seg.candidate(0).attributes &
             converter::Attribute::TYPING_CORRECTION) != 0) {
          const size_t span_count =
              seg.candidate(0).effective_converted_segment_count();
          const SpanRerankOutcome refine_res =
              RefineTypoSpanWithZenzai(request, segments, i, span_count, snap);
          any_timed_out |= refine_res.timed_out;
          used_zenzai_any |= refine_res.used_zenzai;
          if (refine_res.used_zenzai) {
            any_spec_hit |= refine_res.speculative_hit;
          }
          any_modified |= refine_res.modified;
          i += span_count;
          continue;
        }
        ++i;
      }
    }

    const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
        *segments, segments->history_segments_size(), /*only_free=*/false,
        /*allow_fixed_value=*/false);
    std::vector<std::optional<float>> seg_zenzai_lp_per_char(
        segments->segments_size(), std::nullopt);

    for (const JapaneseSpan& span : spans) {
      const zenzai::PromptInput prompt =
          BuildSpanPromptInput(&request, *segments, span, snap.config);

      zenzai::RouteInput rinput;
      rinput.mode = snap.engine_mode;
      rinput.zenzai_available = true;
      rinput.is_live_conversion = is_live_conversion;
      rinput.span_char_len = Util::CharsLen(prompt.reading_hiragana);
      rinput.num_segments = span.end - span.start;
      rinput.has_left_context = !prompt.left_context.empty();
      if (gru_rewriter_ != nullptr) {
        rinput.gru_confidence_margin =
            static_cast<double>(gru_rewriter_->last_confidence_margin());
      }

      if (router_.SelectEngine(rinput, snap.router_config) !=
          zenzai::SelectedEngine::kZenzai) {
        continue;
      }

      const int32_t timeout_ms =
          is_live_conversion ? snap.config.zenzai_live_timeout_ms
                             : snap.config.zenzai_conversion_timeout_ms;
      const SpanRerankOutcome res = RerankSpanWithZenzai(
          segments, span.start, span.end, prompt, snap, timeout_ms,
          is_live_conversion);
      any_timed_out |= res.timed_out;
      used_zenzai_any |= res.used_zenzai;
      if (res.used_zenzai) {
        any_spec_hit |= res.speculative_hit;
      }
      any_modified |= res.modified;
      if (res.best_zenzai_lp_per_char.has_value()) {
        for (size_t k = span.start;
             k < span.end && k < seg_zenzai_lp_per_char.size(); ++k) {
          seg_zenzai_lp_per_char[k] = res.best_zenzai_lp_per_char;
        }
      }

      // Stage 2 Zenzai-side trigger: if Zenzai detected poor context fit on a
      // normal-conversion span not already corrected by GruRewriter, run
      // TypoCorrector (Viterbi + GRU) and refine Top-1 corrected reading.
      if (!is_live_conversion &&
          request.request_type() == ConversionRequest::CONVERSION &&
          snap.config.enable_typo_correction &&
          snap.config.enable_typo_context_detection &&
          gru_rewriter_ != nullptr &&
          res.best_zenzai_lp_per_char.has_value() &&
          static_cast<double>(*res.best_zenzai_lp_per_char) <=
              snap.config.typo_context_trigger_log_prob_per_char) {
        const TypoCorrectSpanResult typo_res =
            gru_rewriter_->EvaluateTypoCorrectionForSpan(
                request, *segments, span.start, span.end,
                /*force_stage2_trigger=*/true);
        if (!typo_res.candidates.empty()) {
          const size_t span_count = span.end - span.start;
          if (TypoCorrector::InjectCandidatesToSegment(
                  typo_res, span_count, snap.config.show_gru_score,
                  segments->mutable_segment(span.start))) {
            any_modified = true;
            if (typo_res.promote_top1 &&
                snap.config.typo_enable_zenzai_refinement) {
              const SpanRerankOutcome refine_res = RefineTypoSpanWithZenzai(
                  request, segments, span.start, span_count, snap);
              any_timed_out |= refine_res.timed_out;
              if (refine_res.used_zenzai) {
                used_zenzai_any = true;
                any_spec_hit |= refine_res.speculative_hit;
              }
            }
          }
        }
      }
    }

    // Score-based English fallback verification (false-positive suppression)
    // and Stage-2 low-cost pure-kana English rescue.
    if (request.request_type() == ConversionRequest::CONVERSION &&
        snap.config.enable_english_fallback &&
        snap.config.enable_english_fallback_scoring &&
        (snap.engine_mode == zenzai::EngineMode::kZenzai ||
         !router_.is_in_cooldown())) {
      const int32_t eng_timeout_ms =
          is_live_conversion ? snap.config.zenzai_live_timeout_ms
                             : snap.config.zenzai_conversion_timeout_ms;
      any_modified |= ApplyZenzaiEnglishFallbackScoring(
          request, seg_zenzai_lp_per_char, snap, eng_timeout_ms,
          is_live_conversion, segments, &used_zenzai_any, &any_timed_out);
    }
  }

  {
    absl::MutexLock l(mutex_);
    last_used_zenzai_ = used_zenzai_any;
    last_speculative_hit_ = any_spec_hit;
    last_timed_out_ = any_timed_out;
  }

  // Always allow switching neural engine mode via inline commands in non-live
  // mode (added AFTER scoring so they never appear as Top-1).
  if (MaybeInjectEngineSwitchCommands(request, segments, snap.engine_mode)) {
    any_modified = true;
  }

  return any_modified;
}

namespace {

bool ShouldSuppressLiveReviewFalsePositive(
    const Segments& segments, size_t cur_start, size_t cur_end,
    const zenzai::PromptInput& prompt, const std::string& draft_text,
    const std::string& out_text,
    const std::optional<std::vector<std::string>>& aligned, float draft_zlp,
    float out_zlp, const GruPenaltyConfig& config,
    const GruRewriter* gru_rewriter) {
  if (config.zenzai_score_weight <= 0.0 || cur_start >= cur_end ||
      cur_end > segments.segments_size()) {
    return false;
  }
  const size_t num_segs = cur_end - cur_start;
  const double gamma = std::max(0.0, config.zenzai_score_weight);
  const double alpha_delta =
      (config.enable_zenzai_gru_delta && gru_rewriter != nullptr)
          ? std::max(0.0, config.zenzai_gru_delta_weight)
          : 0.0;

  std::vector<std::string> draft_pieces;
  draft_pieces.reserve(num_segs);
  int32_t draft_vit = 0;
  double draft_pen = 0.0;
  for (size_t o = 0; o < num_segs; ++o) {
    const Segment& seg = segments.segment(cur_start + o);
    if (seg.candidates_size() > 0) {
      const Segment::Candidate& c0 = seg.candidate(0);
      draft_pieces.push_back(c0.value);
      draft_vit += c0.cost;
      if (gru_rewriter != nullptr) {
        draft_pen += GruRewriter::ComputeCandidatePenalty(c0, config);
      }
    } else {
      draft_pieces.emplace_back(seg.key());
    }
  }
  const double draft_mult =
      ComputeWeightedSpanScriptMultiplier(gru_rewriter, config, draft_pieces);

  float draft_gd = 0.0f;
  float out_gd = 0.0f;
  if (alpha_delta > 0.0 && gru_rewriter != nullptr) {
    const std::vector<float> deltas = gru_rewriter->ScoreCandidateDeltas(
        prompt.left_context, {draft_text, out_text});
    if (deltas.size() == 2) {
      draft_gd = deltas[0];
      out_gd = deltas[1];
    }
  }

  const double draft_combined = ComputeCombinedConversionCost(
      draft_vit, draft_pen, draft_zlp, draft_mult, draft_gd, gamma,
      alpha_delta);

  const double promo_penalty =
      std::max(0.0, config.zenzai_gen_promotion_cost_penalty);
  bool all_dict_candidates = false;
  int32_t out_vit = draft_vit;
  double out_pen = 0.0;
  double out_mult = 1.0;

  if (aligned.has_value() && aligned->size() == num_segs) {
    out_mult =
        ComputeWeightedSpanScriptMultiplier(gru_rewriter, config, *aligned);
    all_dict_candidates = true;
    int32_t matched_vit = 0;
    double matched_pen = 0.0;
    for (size_t o = 0; o < num_segs; ++o) {
      const Segment& seg = segments.segment(cur_start + o);
      const std::string& piece = (*aligned)[o];
      const Segment::Candidate* best_cand = nullptr;
      double best_cand_score = 0.0;
      double best_cand_pen = 0.0;
      for (size_t ci = 0; ci < seg.candidates_size(); ++ci) {
        const Segment::Candidate& cand = seg.candidate(ci);
        if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0 ||
            cand.value != piece) {
          continue;
        }
        const double cand_pen =
            (gru_rewriter != nullptr)
                ? GruRewriter::ComputeCandidatePenalty(cand, config)
                : 0.0;
        const double total = static_cast<double>(cand.cost) + cand_pen;
        if (best_cand == nullptr || total < best_cand_score) {
          best_cand = &cand;
          best_cand_score = total;
          best_cand_pen = cand_pen;
        }
      }
      if (best_cand == nullptr) {
        all_dict_candidates = false;
        break;
      }
      matched_vit += best_cand->cost;
      matched_pen += best_cand_pen;
    }
    if (all_dict_candidates) {
      out_vit = matched_vit;
      out_pen = matched_pen;
    } else if (gru_rewriter != nullptr) {
      for (size_t o = 0; o < num_segs; ++o) {
        const Segment& seg = segments.segment(cur_start + o);
        const int32_t seg_cost =
            seg.candidates_size() > 0 ? ComputeSegmentMinCost(seg) : 1000;
        const Segment::Candidate synth =
            MakeSyntheticCandidate(&seg, (*aligned)[o], seg_cost);
        out_pen += GruRewriter::ComputeCandidatePenalty(synth, config);
      }
    }
  } else {
    out_mult = (gru_rewriter != nullptr)
                   ? GruRewriter::ComputeTextScriptMultiplier(out_text, config)
                   : 1.0;
  }

  const double out_combined = ComputeCombinedConversionCost(
      out_vit, out_pen + (all_dict_candidates ? 0.0 : promo_penalty), out_zlp,
      out_mult, out_gd, gamma, alpha_delta);

  // If Space-equivalent combined scoring already prefers the current draft
  // over Zenzai's greedy output, do not raise an alert telling the user to
  // press Space.
  if (draft_combined <= out_combined) {
    return true;
  }

  // If Zenzai's output could not align to existing segments and the draft
  // already fits Zenzai well per character, suppress weak unaligned OOV flips.
  if (!aligned.has_value()) {
    const size_t reading_chars =
        std::max<size_t>(1, Util::CharsLen(prompt.reading_hiragana));
    const double draft_avg_zlp =
        static_cast<double>(draft_zlp) / static_cast<double>(reading_chars);
    if (draft_avg_zlp >= config.zenzai_gen_trigger_log_prob_per_char &&
        out_combined + 0.5 * promo_penalty >= draft_combined) {
      return true;
    }
  }
  return false;
}

bool AppendAlignedAlertDiffs(
    Segments* segments, size_t seg_begin, size_t seg_count,
    const std::vector<std::string>& aligned_pieces,
    std::vector<bool>* flagged_segments, size_t hist_size, bool zenzai_priority,
    int target_pos_for_gru_priority,
    std::vector<converter::Segments::LiveAlertSpanDiff>* out_diffs) {
  bool any_flagged = false;
  bool in_run = false;
  converter::Segments::LiveAlertSpanDiff cur_diff;
  auto flush_run = [&]() {
    if (in_run && cur_diff.zenzai_value != cur_diff.gru_value &&
        out_diffs != nullptr) {
      out_diffs->push_back(std::move(cur_diff));
    }
    cur_diff = {};
    in_run = false;
  };

  for (size_t o = 0; o < seg_count; ++o) {
    Segment* seg = segments->mutable_segment(seg_begin + o);
    const std::string gru_val = SegmentTopText(*seg);
    const std::string& zenz_val = aligned_pieces[o];
    if (HasUserSegmentHistory(*seg) || IsJapanesePunctuationKey(seg->key()) ||
        !PreservesSegmentPunctuation(seg->key(), gru_val, zenz_val) ||
        !PreservesReadingForGeneration(seg->key(), zenz_val) ||
        gru_val == zenz_val || zenz_val.empty()) {
      flush_run();
      continue;
    }
    (*flagged_segments)[(seg_begin - hist_size) + o] = true;
    any_flagged = true;
    const int32_t seg_cost =
        seg->candidates_size() > 0 ? ComputeSegmentMinCost(*seg) : 1000;
    bool dummy_mod = false;
    MoveOrInsertGeneratedPiece(
        seg, zenz_val, seg_cost,
        zenzai_priority ? 0 : target_pos_for_gru_priority, &dummy_mod);
    cur_diff.reading.append(seg->key());
    cur_diff.zenzai_value.append(zenz_val);
    cur_diff.gru_value.append(gru_val);
    in_run = true;
  }
  flush_run();
  return any_flagged;
}

}  // namespace

bool ZenzaiRewriter::ReviewLiveAutoCommit(
    const ConversionRequest& request, size_t review_start_index,
    absl::string_view right_context, Segments* segments,
    std::vector<bool>* flagged_segments) const {
  if (segments == nullptr || flagged_segments == nullptr) {
    return false;
  }
  segments->clear_live_alert_diffs();
  const size_t total_conv = segments->conversion_segments_size();
  flagged_segments->assign(total_conv, false);
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters ||
      request.options().skip_zenzai_rewriter ||
      review_start_index >= total_conv) {
    return false;
  }

  RuntimeSnapshot snap;
  if (!PrepareRuntimeState(&request.context(), /*ensure_engine_loaded=*/true,
                           &snap)) {
    return false;
  }
  if (!snap.engine_loaded || snap.engine_mode == zenzai::EngineMode::kGru ||
      (snap.engine_mode == zenzai::EngineMode::kAuto &&
       router_.is_in_cooldown())) {
    return false;
  }

  const size_t hist_size = segments->history_segments_size();
  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      *segments, hist_size + review_start_index, /*only_free=*/false,
      /*allow_fixed_value=*/false);

  const bool zenzai_priority =
      (snap.config.live_conversion_auto_commit_priority == "zenzai" ||
       snap.config.live_conversion_auto_commit_priority == "zenz");

  std::ptrdiff_t idx_delta = 0;
  bool any_flagged = false;
  bool used_zenzai_any = false;
  bool any_spec_hit = false;
  bool any_timed_out = false;

  for (const JapaneseSpan& orig_span : spans) {
    const size_t cur_start = static_cast<size_t>(
        static_cast<std::ptrdiff_t>(orig_span.start) + idx_delta);
    const size_t cur_end = static_cast<size_t>(
        static_cast<std::ptrdiff_t>(orig_span.end) + idx_delta);
    if (cur_start >= cur_end || cur_end > segments->segments_size()) {
      continue;
    }
    const size_t num_segs = cur_end - cur_start;

    zenzai::PromptInput prompt =
        BuildSpanPromptInput(&request, *segments, {cur_start, cur_end},
                             snap.config);
    {
      std::string full_right;
      for (size_t i = cur_end; i < segments->segments_size();) {
        const Segment& seg = segments->segment(i);
        full_right.append(SegmentTopText(seg));
        const size_t step =
            (seg.candidates_size() > 0)
                ? seg.candidate(0).effective_converted_segment_count()
                : 1;
        i += std::max<size_t>(1, step);
      }
      full_right.append(right_context.data(), right_context.size());
      if (request.context().has_following_text()) {
        full_right.append(request.GetSurroundingContext().second);
      }
      prompt.right_context = std::move(full_right);
    }

    std::string draft_text;
    for (size_t o = 0; o < num_segs; ++o) {
      draft_text.append(SegmentTopText(segments->segment(cur_start + o)));
    }
    if (prompt.reading_hiragana.empty() || draft_text.empty()) {
      continue;
    }

    const size_t reading_chars = Util::CharsLen(prompt.reading_hiragana);
    zenzai::ZenzaiRequest zreq;
    zreq.prompt = prompt;
    zreq.draft_text = draft_text;
    zreq.timeout_ms = snap.config.zenzai_conversion_timeout_ms;
    zreq.max_new_tokens =
        std::min<int32_t>(96, static_cast<int32_t>(reading_chars * 3 + 8));
    // Audit against the clean base Zenzai model so past personal n-grams cannot
    // mask homophone errors; explicit user segment-history overrides are already
    // honored via HasUserSegmentHistory(*seg).
    zreq.personal_ngram = nullptr;
    zreq.personalization_scale = 0.0f;

    const zenzai::ZenzaiResult res = engine_->Convert(zreq);
    router_.RecordZenzaiOutcome(res.elapsed_ms, res.timed_out,
                                snap.router_config, absl::Now(),
                                /*update_latency_ema=*/false);
    used_zenzai_any = true;
    any_timed_out |= res.timed_out;

    if (res.timed_out || !res.ok || res.output_text.empty() ||
        !strings::IsValidUtf8(res.output_text) ||
        Util::CharsLen(res.output_text) > reading_chars * 2 + 4) {
      continue;
    }
    const std::string output_text =
        NormalizeOutputPunctuationToMatchDraft(draft_text, res.output_text);
    if (res.speculative_hit || output_text == draft_text) {
      any_spec_hit = true;
      continue;
    }

    const std::optional<std::vector<std::string>> aligned =
        zenzai::AlignToExistingSegments(*segments, cur_start, cur_end,
                                        output_text);

    {
      // When Zenzai's Convert() produced an exact un-normalized output with
      // valid log-probabilities (sum_log_prob and avg_log_prob both negative),
      // reuse res.sum_log_prob and only score draft_text.
      const bool reuse_out_lp =
          (output_text == res.output_text && res.sum_log_prob < 0.0f &&
           res.avg_log_prob < 0.0f);
      zenzai::ZenzaiScoreRequest clean_sreq;
      clean_sreq.prompt = prompt;
      if (reuse_out_lp) {
        clean_sreq.candidates = {draft_text};
      } else {
        clean_sreq.candidates = {draft_text, output_text};
      }
      clean_sreq.timeout_ms = snap.config.zenzai_conversion_timeout_ms;
      clean_sreq.personal_ngram = nullptr;
      clean_sreq.personalization_scale = 0.0f;
      const zenzai::ZenzaiScoreResult clean_sres =
          engine_->ScoreCandidates(clean_sreq);
      if (clean_sres.timed_out) {
        router_.RecordZenzaiOutcome(clean_sres.elapsed_ms, /*timed_out=*/true,
                                    snap.router_config, absl::Now(),
                                    /*update_latency_ema=*/false);
        any_timed_out = true;
      }
      std::optional<float> draft_zlp;
      std::optional<float> out_zlp;
      if (clean_sres.ok && !clean_sres.log_probs.empty() &&
          clean_sres.log_probs[0].has_value()) {
        draft_zlp = *clean_sres.log_probs[0];
        if (reuse_out_lp) {
          out_zlp = res.sum_log_prob;
        } else if (clean_sres.log_probs.size() >= 2 &&
                   clean_sres.log_probs[1].has_value()) {
          out_zlp = *clean_sres.log_probs[1];
        }
      }
      if (draft_zlp.has_value() && out_zlp.has_value() &&
          std::abs(*draft_zlp - *out_zlp) >= 1e-4f) {
        if (ShouldSuppressLiveReviewFalsePositive(
                *segments, cur_start, cur_end, prompt, draft_text,
                output_text, aligned, *draft_zlp, *out_zlp, snap.config,
                gru_rewriter_)) {
          continue;
        }
      }
    }

    if (aligned.has_value() && aligned->size() == num_segs) {
      if (AppendAlignedAlertDiffs(segments, cur_start, num_segs, *aligned,
                                  flagged_segments, hist_size, zenzai_priority,
                                  /*target_pos_for_gru_priority=*/1,
                                  segments->mutable_live_alert_diffs())) {
        any_flagged = true;
      }
      continue;
    }

    // Unaligned output (e.g., segment boundary mismatch or non-adjacent diffs):
    // localize via UTF-8 character edit-distance DP so unrelated unchanged
    // segments are never dragged into a mismatch chunk.
    std::vector<std::string> seg_draft_texts;
    std::vector<std::string> seg_keys;
    seg_draft_texts.reserve(num_segs);
    seg_keys.reserve(num_segs);
    for (size_t o = 0; o < num_segs; ++o) {
      const Segment& seg = segments->segment(cur_start + o);
      seg_draft_texts.push_back(SegmentTopText(seg));
      seg_keys.emplace_back(seg.key());
    }
    const std::vector<zenzai::AlignedDiffChunk> chunks =
        zenzai::ComputeSegmentDiffChunks(seg_draft_texts, output_text);

    // Iterate chunks in reverse order so earlier segment indices remain valid
    // if a Zenzai-priority diff chunk resizes or merges segments.
    std::ptrdiff_t span_seg_delta = 0;
    size_t processed_next_start = num_segs;
    std::vector<converter::Segments::LiveAlertSpanDiff> reversed_span_diffs;

    for (auto chunk_it = chunks.rbegin(); chunk_it != chunks.rend();
         ++chunk_it) {
      size_t first_diff = chunk_it->first_seg;
      size_t last_diff = chunk_it->last_seg;
      std::string replacement = chunk_it->zenzai_text;
      if (first_diff >= num_segs || last_diff >= num_segs ||
          first_diff > last_diff) {
        continue;
      }

      // Never allow Zenzai unaligned chunks to delete, alter, or merge across
      // punctuation segments or mutate punctuation sequences.
      bool chunk_touches_punct_seg = false;
      std::string raw_chunk_gru;
      for (size_t o = first_diff; o <= last_diff; ++o) {
        if (IsJapanesePunctuationKey(seg_keys[o])) {
          chunk_touches_punct_seg = true;
        }
        raw_chunk_gru.append(seg_draft_texts[o]);
      }
      if (chunk_touches_punct_seg ||
          ExtractPunctuationSequence(raw_chunk_gru) !=
              ExtractPunctuationSequence(replacement)) {
        processed_next_start = first_diff;
        continue;
      }

      if (replacement.empty()) {
        // Zenzai omitted text across this slice: in GRU priority just flag
        // without inserting an empty candidate; in Zenzai priority expand into
        // an adjacent clean non-punctuation segment if safe so candidate text
        // stays non-empty.
        if (zenzai_priority && last_diff + 1 < processed_next_start &&
            !IsJapanesePunctuationKey(seg_keys[last_diff + 1]) &&
            !HasUserSegmentHistory(
                segments->segment(cur_start + last_diff + 1))) {
          ++last_diff;
          replacement = seg_draft_texts[last_diff];
        } else if (zenzai_priority && first_diff > 0 &&
                   !IsJapanesePunctuationKey(seg_keys[first_diff - 1]) &&
                   !HasUserSegmentHistory(
                       segments->segment(cur_start + first_diff - 1))) {
          const bool overlaps_earlier = [&]() {
            auto prev_it = std::next(chunk_it);
            return prev_it != chunks.rend() &&
                   prev_it->last_seg >= first_diff - 1;
          }();
          if (!overlaps_earlier) {
            --first_diff;
            replacement = seg_draft_texts[first_diff];
          }
        }
        if (replacement.empty()) {
          std::string chunk_reading;
          std::string chunk_gru;
          bool any_chunk_flagged = false;
          for (size_t o = first_diff; o <= last_diff; ++o) {
            if (HasUserSegmentHistory(segments->segment(cur_start + o))) {
              continue;
            }
            (*flagged_segments)[(cur_start - hist_size) + o] = true;
            any_flagged = true;
            any_chunk_flagged = true;
            chunk_reading.append(seg_keys[o]);
            chunk_gru.append(seg_draft_texts[o]);
          }
          if (any_chunk_flagged && !chunk_gru.empty()) {
            reversed_span_diffs.push_back(
                {std::move(chunk_reading), "", std::move(chunk_gru)});
          }
          processed_next_start = first_diff;
          continue;
        }
      }

      const size_t seg_begin = cur_start + first_diff;
      const size_t seg_end = cur_start + last_diff + 1;
      const size_t sub_len = seg_end - seg_begin;
      std::string chunk_reading;
      std::string chunk_gru;
      for (size_t o = first_diff; o <= last_diff; ++o) {
        chunk_reading.append(seg_keys[o]);
        chunk_gru.append(seg_draft_texts[o]);
      }
      if (!PreservesReadingForGeneration(chunk_reading, replacement)) {
        processed_next_start = first_diff;
        continue;
      }

      if (!zenzai_priority) {
        if (sub_len >= 2) {
          if (auto sub_aligned = zenzai::AlignToExistingSegments(
                  *segments, seg_begin, seg_end, replacement);
              sub_aligned.has_value() && sub_aligned->size() == sub_len) {
            std::vector<converter::Segments::LiveAlertSpanDiff> sub_diffs;
            if (AppendAlignedAlertDiffs(segments, seg_begin, sub_len,
                                        *sub_aligned, flagged_segments,
                                        hist_size, /*zenzai_priority=*/false,
                                        /*target_pos_for_gru_priority=*/1,
                                        &sub_diffs)) {
              any_flagged = true;
            }
            for (auto it = sub_diffs.rbegin(); it != sub_diffs.rend(); ++it) {
              reversed_span_diffs.push_back(std::move(*it));
            }
            processed_next_start = first_diff;
            continue;
          }
        }

        bool any_chunk_flagged = false;
        for (size_t o = first_diff; o <= last_diff; ++o) {
          if (HasUserSegmentHistory(segments->segment(cur_start + o))) {
            continue;
          }
          (*flagged_segments)[(cur_start - hist_size) + o] = true;
          any_flagged = true;
          any_chunk_flagged = true;
        }
        if (first_diff == last_diff &&
            !HasUserSegmentHistory(segments->segment(seg_begin))) {
          Segment* seg = segments->mutable_segment(seg_begin);
          const int32_t seg_cost =
              seg->candidates_size() > 0 ? ComputeSegmentMinCost(*seg) : 1000;
          bool dummy_mod = false;
          MoveOrInsertGeneratedPiece(seg, replacement, seg_cost, 1, &dummy_mod);
        }
        if (any_chunk_flagged && replacement != chunk_gru) {
          reversed_span_diffs.push_back(
              {std::move(chunk_reading), replacement, std::move(chunk_gru)});
        }
        processed_next_start = first_diff;
        continue;
      }

      // Zenzai priority on unaligned diff chunk:
      if (first_diff == last_diff) {
        Segment* seg = segments->mutable_segment(seg_begin);
        if (!HasUserSegmentHistory(*seg)) {
          const int32_t seg_cost =
              seg->candidates_size() > 0 ? ComputeSegmentMinCost(*seg) : 1000;
          bool dummy_mod = false;
          MoveOrInsertGeneratedPiece(seg, replacement, seg_cost, 0, &dummy_mod);
          (*flagged_segments)[(cur_start - hist_size) + first_diff] = true;
          any_flagged = true;
          if (replacement != chunk_gru) {
            reversed_span_diffs.push_back(
                {std::move(chunk_reading), replacement, std::move(chunk_gru)});
          }
        }
        processed_next_start = first_diff;
        continue;
      }
      {
        bool any_user_hist = false;
        for (size_t o = 0; o < sub_len; ++o) {
          if (HasUserSegmentHistory(segments->segment(seg_begin + o))) {
            any_user_hist = true;
            break;
          }
        }
        if (any_user_hist) {
          processed_next_start = first_diff;
          continue;
        }
      }

      // First try ProposeResizeDetailed so multi-segment diffs split cleanly on
      // Mozc dictionary sub-segments whenever possible, falling back to a
      // minimal single-segment merge only over [first_diff, last_diff].
      const std::optional<zenzai::ResizeProposal> proposal =
          zenzai::ProposeResizeDetailed(*segments, seg_begin, seg_end,
                                        replacement, immutable_converter_);
      if (proposal.has_value() && proposal->segment_char_sizes.size() >= 2 &&
          proposal->segment_values.size() ==
              proposal->segment_char_sizes.size()) {
        std::string combined_key;
        uint16_t first_lid = 0;
        uint16_t last_rid = 0;
        int32_t total_cost = 0;
        for (size_t o = 0; o < sub_len; ++o) {
          const Segment& s = segments->segment(seg_begin + o);
          combined_key.append(s.key());
          if (s.candidates_size() > 0) {
            if (o == 0) {
              first_lid = s.candidate(0).lid;
            }
            last_rid = s.candidate(0).rid;
            total_cost += s.candidate(0).cost;
          }
        }
        const size_t new_count = proposal->segment_char_sizes.size();
        const int32_t avg_cost =
            total_cost / static_cast<int32_t>(std::max<size_t>(1, new_count));

        std::vector<std::string> sub_keys;
        sub_keys.reserve(new_count);
        {
          size_t char_cursor = 0;
          for (size_t k = 0; k < new_count; ++k) {
            const size_t k_len = proposal->segment_char_sizes[k];
            sub_keys.emplace_back(
                Util::Utf8SubString(combined_key, char_cursor, k_len));
            char_cursor += k_len;
          }
        }

        // Expand resized segments via ImmutableConverter (FIXED_BOUNDARY) so
        // each resized segment retains full Mozc dictionary candidates beneath
        // Zenzai's Top-1 candidate rather than collapsing to a single synthetic
        // candidate.
        bool expanded_with_imm = false;
        Segments resized_segs;
        if (immutable_converter_ != nullptr) {
          for (size_t hi = 0; hi < seg_begin; ++hi) {
            const Segment& src_seg = segments->segment(hi);
            if (src_seg.key().empty()) {
              continue;
            }
            Segment* hcopy = resized_segs.add_segment();
            *hcopy = src_seg;
            hcopy->set_segment_type(Segment::HISTORY);
            if (hcopy->candidates_size() == 0) {
              Segment::Candidate* hc = hcopy->add_candidate();
              hc->key = hcopy->key();
              hc->value = hcopy->key();
              hc->content_key = hcopy->key();
              hc->content_value = hcopy->key();
            }
          }
          resized_segs.set_preceding_text(segments->preceding_text());
          for (size_t k = 0; k < new_count; ++k) {
            Segment* sub = resized_segs.add_segment();
            sub->set_key(sub_keys[k]);
            sub->set_segment_type(Segment::FIXED_BOUNDARY);
          }
          resized_segs.set_resized(true);
          ConversionOptions conv_opts;
          conv_opts.request_type = RequestType::CONVERSION;
          conv_opts.create_partial_candidates = false;
          conv_opts.max_conversion_candidates_size = 16;
          if (immutable_converter_->Convert(conv_opts, &resized_segs) &&
              resized_segs.conversion_segments_size() == new_count) {
            expanded_with_imm = true;
            for (size_t k = 0; k < new_count; ++k) {
              const Segment& rseg = resized_segs.conversion_segment(k);
              if (rseg.key() != sub_keys[k] || rseg.candidates_size() == 0) {
                expanded_with_imm = false;
                break;
              }
            }
          }
        }

        const size_t common = std::min(sub_len, new_count);
        for (size_t k = 0; k < new_count; ++k) {
          Segment* dst = (k < common)
                             ? segments->mutable_segment(seg_begin + k)
                             : segments->insert_segment(seg_begin + k);
          if (expanded_with_imm) {
            *dst = resized_segs.conversion_segment(k);
            dst->set_segment_type(Segment::FREE);
            const int32_t seg_cost = dst->candidates_size() > 0
                                         ? ComputeSegmentMinCost(*dst)
                                         : avg_cost;
            bool dummy_mod = false;
            MoveOrInsertGeneratedPiece(dst, proposal->segment_values[k],
                                       seg_cost, /*target_pos=*/0, &dummy_mod);
            if (dst->candidates_size() > 0) {
              dst->mutable_candidate(0)->attributes |=
                  converter::Attribute::CONTEXT_SENSITIVE;
            }
          } else {
            dst->set_key(sub_keys[k]);
            dst->set_segment_type(Segment::FREE);
            dst->clear_candidates();
            Segment::Candidate* c0 = dst->add_candidate();
            c0->key = sub_keys[k];
            c0->content_key = sub_keys[k];
            c0->value = proposal->segment_values[k];
            c0->content_value = proposal->segment_values[k];
            c0->cost = avg_cost;
            c0->wcost = avg_cost;
            c0->lid = first_lid;
            c0->rid = last_rid;
            c0->attributes = converter::Attribute::CONTEXT_SENSITIVE;
          }
        }
        if (new_count < sub_len) {
          segments->erase_segments(seg_begin + new_count, sub_len - new_count);
        }
        const size_t conv_first = seg_begin - hist_size;
        flagged_segments->erase(
            flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_first),
            flagged_segments->begin() +
                static_cast<std::ptrdiff_t>(conv_first + sub_len));
        flagged_segments->insert(
            flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_first),
            new_count, true);
        span_seg_delta +=
            static_cast<std::ptrdiff_t>(new_count) -
            static_cast<std::ptrdiff_t>(sub_len);
        any_flagged = true;
        if (replacement != chunk_gru) {
          reversed_span_diffs.push_back(
              {std::move(chunk_reading), replacement, std::move(chunk_gru)});
        }
        processed_next_start = first_diff;
        continue;
      }

      // Merge fallback for [first_diff, last_diff].
      std::string combined_key;
      std::string combined_orig;
      uint16_t first_lid = 0;
      uint16_t last_rid = 0;
      int32_t total_cost = 0;
      for (size_t o = 0; o < sub_len; ++o) {
        const Segment& s = segments->segment(seg_begin + o);
        combined_key.append(s.key());
        combined_orig.append(SegmentTopText(s));
        if (s.candidates_size() > 0) {
          if (o == 0) {
            first_lid = s.candidate(0).lid;
          }
          last_rid = s.candidate(0).rid;
          total_cost += s.candidate(0).cost;
        }
      }

      Segment* target = segments->mutable_segment(seg_begin);
      target->set_key(combined_key);
      target->clear_candidates();

      Segment::Candidate* cand0 = target->add_candidate();
      cand0->key = combined_key;
      cand0->content_key = combined_key;
      cand0->value = replacement;
      cand0->content_value = replacement;
      cand0->cost = total_cost;
      cand0->wcost = total_cost;
      cand0->lid = first_lid;
      cand0->rid = last_rid;
      cand0->attributes = converter::Attribute::CONTEXT_SENSITIVE;

      if (!combined_orig.empty() && combined_orig != replacement) {
        Segment::Candidate* cand1 = target->add_candidate();
        cand1->key = combined_key;
        cand1->content_key = combined_key;
        cand1->value = combined_orig;
        cand1->content_value = combined_orig;
        cand1->cost = total_cost + 100;
        cand1->wcost = total_cost + 100;
        cand1->lid = first_lid;
        cand1->rid = last_rid;
      }

      const size_t removed = sub_len - 1;
      segments->erase_segments(seg_begin + 1, removed);
      const size_t conv_first = seg_begin - hist_size;
      (*flagged_segments)[conv_first] = true;
      flagged_segments->erase(
          flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_first) + 1,
          flagged_segments->begin() + static_cast<std::ptrdiff_t>(conv_first) + 1 +
              static_cast<std::ptrdiff_t>(removed));
      span_seg_delta -= static_cast<std::ptrdiff_t>(removed);
      any_flagged = true;
      if (replacement != chunk_gru) {
        reversed_span_diffs.push_back(
            {std::move(chunk_reading), replacement, std::move(chunk_gru)});
      }
      processed_next_start = first_diff;
    }
    for (auto it = reversed_span_diffs.rbegin();
         it != reversed_span_diffs.rend(); ++it) {
      segments->mutable_live_alert_diffs()->push_back(std::move(*it));
    }
    idx_delta += span_seg_delta;
  }

  if (ReviewLiveAutoCommitEnglishFallback(
          request, review_start_index, right_context, zenzai_priority, snap,
          segments, flagged_segments, &used_zenzai_any, &any_timed_out)) {
    any_flagged = true;
  }

  if (used_zenzai_any) {
    absl::MutexLock l(mutex_);
    last_used_zenzai_ = true;
    last_speculative_hit_ = any_spec_hit && !any_flagged;
    last_timed_out_ = any_timed_out;
  }

  return any_flagged;
}

bool ZenzaiRewriter::Focus(Segments* segments, size_t segment_index,
                           int candidate_index) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) || segments == nullptr) {
    return false;
  }
  if (segment_index >= segments->segments_size()) {
    return false;
  }
  const Segment& focused_seg = segments->segment(segment_index);
  if (candidate_index < 0 ||
      candidate_index >= static_cast<int>(focused_seg.candidates_size())) {
    return false;
  }
  const size_t span_step = std::max<size_t>(
      1, focused_seg.candidate(candidate_index)
             .effective_converted_segment_count());
  const size_t next_seg_idx = segment_index + span_step;
  if (next_seg_idx >= segments->segments_size()) {
    return false;
  }

  RuntimeSnapshot snap;
  if (!PrepareRuntimeState(nullptr, /*ensure_engine_loaded=*/true, &snap)) {
    return false;
  }
  if (!snap.engine_loaded || snap.engine_mode == zenzai::EngineMode::kGru ||
      (snap.engine_mode == zenzai::EngineMode::kAuto &&
       router_.is_in_cooldown())) {
    return false;
  }

  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      *segments, next_seg_idx, /*only_free=*/false,
      /*allow_fixed_value=*/false);
  if (spans.empty()) {
    return false;
  }

  bool any_modified = false;
  for (const JapaneseSpan& span : spans) {
    const zenzai::PromptInput prompt =
        BuildSpanPromptInput(nullptr, *segments, span, snap.config,
                             segment_index, candidate_index);
    const SpanRerankOutcome res = RerankSpanWithZenzai(
        segments, span.start, span.end, prompt, snap,
        snap.config.zenzai_conversion_timeout_ms, /*is_live_conversion=*/false);
    any_modified |= res.modified;
  }
  return any_modified;
}

void ZenzaiRewriter::Finish(const ConversionRequest& request,
                            const Segments& segments) {
  router_.ResetLiveSession();
  {
    absl::MutexLock l(mutex_);
    last_live_key_.clear();
  }

  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter)) {
    return;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  // Execute inline engine-switch commands when committed outside
  // EngineConverter (e.g. direct Converter/Rewriter unit tests).
  if (!is_live_conversion) {
    for (size_t i = 0; i < segments.segments_size(); ++i) {
      const Segment& seg = segments.segment(i);
      if (seg.candidates_size() == 0 ||
          seg.segment_type() != Segment::FIXED_VALUE) {
        continue;
      }
      const std::string& val = seg.candidate(0).value;
      if (!absl::StartsWith(val, "Mozenz:")) {
        continue;
      }
      absl::MutexLock l(mutex_);
      if (config_file_path_.empty()) {
        config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
            absl::GetFlag(FLAGS_gru_config_path), /*allow_in_test=*/false);
      }
      GruPenaltyConfig root_cfg;
      const config::InlineCommandResult cmd_res =
          config::GruConfigManager::ExecuteInlineCommandCandidate(
              val, &request.context(), config_file_path_, &root_cfg);
      if (cmd_res.handled) {
        root_config_ = root_cfg;
        if (cmd_res.config_saved) {
          last_config_mtime_ =
              config::GruConfigManager::GetFileMtime(config_file_path_);
        }
        SwitchProfileLocked(cmd_res.active_profile, root_cfg,
                            /*force_refresh=*/true);
        return;
      }
    }
  }

  RuntimeSnapshot snap;
  bool used_zenzai = false;
  bool spec_hit = false;
  bool timed_out = false;
  {
    absl::MutexLock l(mutex_);
    if (!RefreshConfigAndProfileLocked(&request.context())) {
      return;
    }
    snap = MakeRuntimeSnapshotLocked();
    used_zenzai = last_used_zenzai_;
    spec_hit = last_speculative_hit_;
    timed_out = last_timed_out_;
    last_used_zenzai_ = false;
    last_speculative_hit_ = false;
    last_timed_out_ = false;
  }

  if (!request.incognito_mode() &&
      config::GruConfigManager::IsConversionStatsEnabled(true)) {
    const std::string stats_path =
        config::GruConfigManager::GetConversionStatsPath();
    config::ConversionStatsManager::RecordNeuralEngineUsage(
        used_zenzai, spec_hit, timed_out, stats_path);
  }

  if (request.incognito_mode() ||
      request.config().history_learning_level() !=
          config::Config::DEFAULT_HISTORY ||
      !snap.config.enable_zenzai_personalization) {
    return;
  }

  if (!engine_ || !engine_->IsLoaded()) {
    return;
  }

  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      segments, segments.history_segments_size(), /*only_free=*/false,
      /*allow_fixed_value=*/true);
  if (spans.empty()) {
    return;
  }

  zenzai::PersonalNgramModel::TrainConfig train_cfg;
  train_cfg.learning_rate = static_cast<float>(
      std::max(0.0, snap.config.zenzai_personalization_learning_rate));
  train_cfg.instant_mode = snap.config.enable_instant_mode;
  train_cfg.instant_boost = static_cast<float>(snap.config.zenzai_instant_boost);

  std::vector<zenzai::PersonalNgramModel::TrainSpan> train_spans;
  train_spans.reserve(spans.size());
  for (const JapaneseSpan& span : spans) {
    std::string output_text;
    bool skip_span = false;
    for (size_t i = span.start; i < span.end;) {
      const Segment& seg = segments.segment(i);
      if (seg.candidates_size() == 0) {
        skip_span = true;
        break;
      }
      const Segment::Candidate& cand = seg.candidate(0);
      const bool is_typo_corr =
          (cand.attributes & converter::Attribute::TYPING_CORRECTION) != 0;
      const bool is_english_fb =
          (cand.attributes & converter::Attribute::ENGLISH) != 0;
      if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0 ||
          (!is_typo_corr && !is_english_fb &&
           (cand.attributes & converter::Attribute::NO_HISTORY_LEARNING) != 0)) {
        skip_span = true;
        break;
      }
      output_text.append(cand.value);
      const size_t step =
          std::max<size_t>(1, cand.effective_converted_segment_count());
      i += std::min(step, span.end - i);
    }
    if (skip_span || output_text.empty()) {
      continue;
    }

    const zenzai::PromptInput prompt =
        BuildSpanPromptInput(&request, segments, span, snap.config);
    const std::string prompt_str = zenzai::BuildZenzaiPrompt(prompt);
    std::vector<int32_t> ctx_tokens =
        engine_->Tokenize(prompt_str, /*add_special=*/true,
                          /*parse_special=*/true);
    std::vector<int32_t> out_tokens =
        engine_->Tokenize(output_text, /*add_special=*/false,
                          /*parse_special=*/false);
    if (out_tokens.empty()) {
      continue;
    }

    const uint64_t rhash = zenzai::PersonalNgramModel::ComputeReadingHash(
        zenzai::ReadingToKatakana(prompt.reading_hiragana));
    train_spans.push_back(
        {std::move(ctx_tokens), std::move(out_tokens), rhash});
  }

  if (!train_spans.empty()) {
    EnsurePersonalNgramLoadedUnlocked();
    bool should_save = false;
    {
      absl::MutexLock l(mutex_);
      personal_ngram_.TrainOnSpans(train_spans, train_cfg);
      ngram_dirty_ = true;
      ++personal_ngram_epoch_;
      last_revert_id_ = segments.revert_id();
      ++unsaved_ngram_updates_;
      ClearCacheLocked();
      should_save =
          snap.config.enable_instant_mode ||
          (snap.config.online_learning_save_interval > 0 &&
           unsaved_ngram_updates_ >= snap.config.online_learning_save_interval);
    }
    if (should_save) {
      SavePersonalNgramIfDirtyUnlocked();
    }
  }
}

void ZenzaiRewriter::Revert(const Segments& segments) {
  absl::MutexLock l(mutex_);
  if (segments.revert_id() != 0 && segments.revert_id() != last_revert_id_) {
    return;
  }
  if (!personal_ngram_.has_revert_snapshot()) {
    return;
  }
  if (personal_ngram_.RevertLastTrainStep()) {
    ngram_dirty_ = true;
    if (unsaved_ngram_updates_ > 0) {
      --unsaved_ngram_updates_;
    }
    ++personal_ngram_epoch_;
    last_revert_id_ = 0;
    ClearCacheLocked();
  }
}

bool ZenzaiRewriter::Sync() { return SavePersonalNgramIfDirtyUnlocked(); }

bool ZenzaiRewriter::Reload() {
  router_.ResetLiveSession();
  SavePersonalNgramIfDirtyUnlocked();
  {
    absl::MutexLock l(mutex_);
    config_loaded_ = false;
    last_config_mtime_ = 0;
    last_config_check_time_ = absl::InfinitePast();
    cached_model_path_valid_ = false;
    cached_ngram_path_valid_ = false;
    last_live_key_.clear();
    ClearCacheLocked();
  }
  return PrepareRuntimeState(nullptr, /*ensure_engine_loaded=*/true, nullptr);
}

void ZenzaiRewriter::Clear() {
  router_.ResetLiveSession();
  absl::MutexLock io_lock(io_mutex_);
  std::string target_path;
  {
    absl::MutexLock l(mutex_);
    personal_ngram_.Reset();
    ngram_dirty_ = false;
    unsaved_ngram_updates_ = 0;
    loaded_has_ngram_file_ = false;
    last_ngram_exists_check_time_ = absl::InfinitePast();
    ++personal_ngram_epoch_;
    last_revert_id_ = 0;
    last_live_key_.clear();
    ClearCacheLocked();

    target_path = !user_ngram_path_.empty()
                      ? user_ngram_path_
                      : ResolveNgramPathCachedLocked();
  }
  if (!target_path.empty()) {
    std::error_code ec;
    if (std::filesystem::exists(target_path, ec)) {
      std::filesystem::remove(target_path, ec);
    }
  }
  if (engine_) {
    engine_->ResetKvCache();
  }
}

}  // namespace mozc
