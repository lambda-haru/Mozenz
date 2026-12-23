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

#ifndef MOZC_REWRITER_TYPO_CORRECTOR_H_
#define MOZC_REWRITER_TYPO_CORRECTOR_H_

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "composer/composer.h"
#include "composer/table.h"
#include "config/gru_config.h"
#include "converter/immutable_converter_interface.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "request/conversion_request.h"

namespace gruscorer {
class GruModel;
}
namespace charindex {
class CharIndex;
}

namespace mozc {

struct TypoCorrectionOptions {
  bool enable = true;
  bool enable_context_detection = true;
  bool live_mode = false;
  bool time_bounded = false;
  int32_t max_edit_distance = 2;
  double edit_cost_weight = 1500.0;
  int32_t trigger_viterbi_cost = 5000;
  double context_trigger_log_prob_per_char = -2.2;
  double suggest_margin = 200.0;
  double auto_fix_margin = 1800.0;
  double alert_margin = 600.0;
  int32_t budget_ms = 5;
  int32_t max_viterbi_candidates = 10;
  size_t max_romaji_beam = 64;
  double gru_score_weight = 800.0;
  double katakana_multiplier = 1.3;
  double hiragana_multiplier = 1.1;
  double hiragana_length_power = 1.0;
  double alphabet_multiplier = 2.0;
  double english_priority_bonus = 2500.0;
  std::string keyboard_layout = "qwerty";
  std::string custom_keyboard_rows = "";
  std::string custom_vowel_keys = "";
  std::string custom_yoon_keys = "";

  static TypoCorrectionOptions FromGruConfig(const GruPenaltyConfig& cfg,
                                            bool is_live_conversion,
                                            double effective_alpha);
};

struct RomajiEditCandidate {
  std::string hiragana;
  double edit_cost = 0.0;
  int edits_used = 0;
};

struct TypoSurfaceOption {
  std::string key;
  std::string value;
  std::string content_key;
  std::string content_value;
  uint16_t lid = 0;
  uint16_t rid = 0;
  int32_t cost = 0;
  int32_t wcost = 0;
  float gru_log_prob = 0.0f;
  double total_cost = 0.0;  // Viterbi + script-weighted GRU cost (without edit_cost)
  size_t segment_count = 1;
  converter::InnerSegmentBoundary inner_segment_boundary;
};

struct TypoCandidate {
  std::string reading;
  double edit_cost = 0.0;
  int edits_used = 0;
  double reading_total_cost = 0.0;  // surface total_cost + edit_cost_weight * edit_cost
  double margin_over_orig = 0.0;
  std::vector<TypoSurfaceOption> surface_options;
};

struct TypoCorrectSpanResult {
  bool triggered = false;
  bool stage1_triggered = false;
  bool stage2_triggered = false;
  bool has_structural_typo = false;
  bool promote_top1 = false;
  bool timed_out = false;
  size_t generated_readings = 0;
  size_t dict_filtered_readings = 0;
  size_t viterbi_evaluated_readings = 0;
  double orig_total_cost = 0.0;
  std::vector<TypoCandidate> candidates;
};

// Bounded LRU cache tracking user-rejected corrections within a session so
// false positives are not repeatedly suggested or auto-applied.
class TypoSuppressionCache {
 public:
  explicit TypoSuppressionCache(size_t max_entries = 256)
      : max_entries_(max_entries) {}

  void Suppress(absl::string_view orig_key, absl::string_view suggested_reading);
  bool IsSuppressed(absl::string_view orig_key,
                    absl::string_view suggested_reading) const;
  void Clear();
  size_t size() const;
  uint64_t epoch() const;

 private:
  static std::string MakeCacheKey(absl::string_view orig_key,
                                  absl::string_view suggested_reading);

  size_t max_entries_ = 256;
  mutable absl::Mutex mutex_;
  uint64_t epoch_ ABSL_GUARDED_BY(mutex_) = 0;
  std::list<std::string> lru_order_ ABSL_GUARDED_BY(mutex_);
  absl::flat_hash_map<std::string, std::list<std::string>::iterator> entries_
      ABSL_GUARDED_BY(mutex_);
};

// Core Romaji typing-mistake detector and corrector.
//
// Combines:
//  1) Two-stage anomaly detection (Stage 1: leftover ASCII / high Viterbi cost;
//     Stage 2: low GRU context probability),
//  2) QWERTY 2D-distance Trie-guided beam search over composer::Table,
//  3) DictionaryInterface DP pre-filtering + budget-bounded local Viterbi,
//  4) Unconditional character-level GRU reading comparison, and
//  5) Session suppression + Revert rollback tracking.
class TypoCorrector {
 public:
  TypoCorrector(const dictionary::DictionaryInterface* dictionary = nullptr,
                const ImmutableConverterInterface* immutable_converter = nullptr);

  void set_dictionary(const dictionary::DictionaryInterface* dictionary) {
    absl::MutexLock deps_lock(deps_mutex_);
    dictionary_ = dictionary;
    InvalidateCache();
  }

  void set_immutable_converter(
      const ImmutableConverterInterface* immutable_converter) {
    absl::MutexLock deps_lock(deps_mutex_);
    immutable_converter_ = immutable_converter;
    InvalidateCache();
  }

  // Returns physical Euclidean key distance on a standard staggered QWERTY
  // layout (keys normalized to lowercase). Returns a large value for non-keys.
  static double QwertyDistance(char a, char b);

  // Returns physical Euclidean key distance on the specified keyboard layout
  // ("qwerty", "dvorak", "colemak", "onishi", or "custom" with `custom_rows`).
  static double KeyDistance(char a, char b, absl::string_view keyboard_layout,
                            absl::string_view custom_keyboard_rows = "");

  // Generates valid Hiragana reading candidates from `raw_romaji` using a
  // physical-layout-weighted Trie-guided beam search over `table`.
  static std::vector<RomajiEditCandidate> GenerateRomajiCandidates(
      absl::string_view raw_romaji, const composer::Table& table,
      int max_edits, size_t max_beam, bool allow_leading_uppercase_fold = true,
      bool allow_vowel_subs = false,
      absl::string_view keyboard_layout = "qwerty",
      absl::string_view custom_keyboard_rows = "",
      absl::string_view custom_vowel_keys = "",
      absl::string_view custom_yoon_keys = "");

  // Returns true if `reading` contains unconverted ASCII / non-Japanese
  // placeholders or looks structurally broken, or false if ineligible (e.g.
  // URL/path/pure digits/too short).
  static bool IsEligibleInputText(absl::string_view key,
                                  absl::string_view raw_romaji);

  // Returns true iff `text` contains kana (hiragana/katakana) mixed with at
  // least one isolated lowercase Latin letter (1 char) or unconverted 2-letter
  // lowercase consonant cluster (no vowels), with no uppercase Latin letters
  // and no 3+ letter Latin runs. Only these obvious typos may promote to Top-1.
  static bool HasObviousIsolatedAlphabetTypo(
      absl::string_view text, const composer::Table& table,
      absl::string_view custom_vowel_keys = "",
      absl::string_view custom_yoon_keys = "");

  // Applies typo detection & candidate injection across `segments` during
  // normal conversion (CONVERSION). Returns true if `segments` was modified.
  bool ApplyNormalConversionCorrections(
      const ConversionRequest& request, const GruPenaltyConfig& config,
      double effective_alpha, absl::string_view active_profile,
      const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
      Segments* segments);

  // Applies budget-bounded typo detection & Auto-Fix candidate injection
  // across `segments` during Live Conversion (`PREDICTION_KEY`). Returns true
  // if `segments` was modified.
  bool ApplyLiveConversionCorrections(
      const ConversionRequest& request, const GruPenaltyConfig& config,
      double effective_alpha, absl::string_view active_profile,
      const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
      Segments* segments);

  // Evaluates a specific conversion segment span `[seg_start, seg_end)` (in
  // full `segments` index space) and returns ranked TypoCandidates.
  TypoCorrectSpanResult CorrectSegmentSpan(
      const ConversionRequest& request, const Segments& segments,
      size_t seg_start, size_t seg_end, const TypoCorrectionOptions& opts,
      absl::string_view active_profile, const gruscorer::GruModel* gru_model,
      const charindex::CharIndex* indexer,
      bool force_stage2_trigger = false) const;

  // Injects top TypoCandidates into `head_seg` (covering `span_count`
  // segments) ahead of existing candidates, preserving original candidates.
  static bool InjectCandidatesToSegment(const TypoCorrectSpanResult& result,
                                        size_t span_count, bool show_score,
                                        Segment* head_seg,
                                        bool is_live_conversion = false);

  // Records accepted corrections and user rejections upon commit (`Finish`).
  void OnFinish(const Segments& segments);

  // Rolls back the last accepted correction upon `Revert` and suppresses it
  // for the remainder of the session.
  void OnRevert(const Segments& segments);

  void ClearSessionState();
  void InvalidateCache();

  TypoSuppressionCache& suppression_cache() { return suppression_cache_; }
  const TypoSuppressionCache& suppression_cache() const {
    return suppression_cache_;
  }

 private:
  struct AcceptedCorrectionRecord {
    std::string orig_key;
    std::string corrected_reading;
  };

  TypoCorrectSpanResult CorrectSegmentSpanInternal(
      const ConversionRequest& request, const Segments& segments,
      size_t seg_start, size_t seg_end, const TypoCorrectionOptions& opts,
      absl::string_view active_profile, const gruscorer::GruModel* gru_model,
      const charindex::CharIndex* indexer, bool force_stage2_trigger,
      absl::Span<const composer::ChunkSpan> spans,
      const composer::Table& table, absl::Time deadline,
      bool skip_code_url_check) const;

  bool ApplyConversionCorrections(
      const ConversionRequest& request, const GruPenaltyConfig& config,
      double effective_alpha, absl::string_view active_profile,
      const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
      bool is_live_conversion, Segments* segments);

  mutable absl::Mutex deps_mutex_;
  const dictionary::DictionaryInterface* dictionary_
      ABSL_GUARDED_BY(deps_mutex_) = nullptr;
  const ImmutableConverterInterface* immutable_converter_
      ABSL_GUARDED_BY(deps_mutex_) = nullptr;

  TypoSuppressionCache suppression_cache_;

  mutable absl::Mutex span_cache_mutex_;
  mutable uint64_t span_cache_epoch_ ABSL_GUARDED_BY(span_cache_mutex_) = 0;
  mutable std::list<std::string> span_cache_lru_
      ABSL_GUARDED_BY(span_cache_mutex_);
  mutable absl::flat_hash_map<
      std::string,
      std::pair<TypoCorrectSpanResult, std::list<std::string>::iterator>>
      span_cache_map_ ABSL_GUARDED_BY(span_cache_mutex_);

  mutable absl::Mutex revert_mutex_;
  uint64_t last_revert_id_ ABSL_GUARDED_BY(revert_mutex_) = 0;
  std::vector<AcceptedCorrectionRecord> last_accepted_records_
      ABSL_GUARDED_BY(revert_mutex_);
  mutable absl::flat_hash_map<std::string, std::string> offered_orig_keys_
      ABSL_GUARDED_BY(revert_mutex_);
};

}  // namespace mozc

#endif  // MOZC_REWRITER_TYPO_CORRECTOR_H_
