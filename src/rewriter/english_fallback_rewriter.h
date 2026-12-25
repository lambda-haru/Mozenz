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

#ifndef MOZC_REWRITER_ENGLISH_FALLBACK_REWRITER_H_
#define MOZC_REWRITER_ENGLISH_FALLBACK_REWRITER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "composer/composer.h"
#include "config/gru_config.h"
#include "converter/immutable_converter_interface.h"
#include "converter/segments.h"
#include "dictionary/english_dictionary.h"
#include "dictionary/pos_matcher.h"
#include "request/conversion_request.h"
#include "rewriter/rewriter_interface.h"

namespace mozc {

// A rewriter that detects English words from raw input when abnormal high-cost
// segments occur during Romaji input (e.g. "めrげする" -> "mergesuru"), and
// merges them into a clean English candidate (e.g. "merge" + "する").
class EnglishFallbackRewriter : public RewriterInterface {
 public:
  explicit EnglishFallbackRewriter(
      const dictionary::PosMatcher& pos_matcher,
      const ImmutableConverterInterface* immutable_converter = nullptr);

  // Constructor for testing with an injected dictionary.
  EnglishFallbackRewriter(
      const dictionary::PosMatcher& pos_matcher,
      dictionary::EnglishDictionary dictionary,
      const ImmutableConverterInterface* immutable_converter = nullptr);

  ~EnglishFallbackRewriter() override = default;

  int capability(const ConversionRequest& request) const override;

  std::optional<ResizeSegmentsRequest> CheckResizeSegmentsRequest(
      const ConversionRequest& request,
      const Segments& segments) const override;

  std::optional<ResizeSegmentsRequest> CheckAdditionalResizeSegmentsRequest(
      const ConversionRequest& request,
      const Segments& segments) const override;

  bool Rewrite(const ConversionRequest& request,
               Segments* segments) const override;

  bool Reload() override;

  // Detects English words whose raw endings fall strictly inside Romaji
  // CharChunks overlapping high-cost FREE conversion segments and returns the
  // raw byte offsets where the Composer chunks should be separated.
  // `base_preedit_offset` is the composer preedit offset corresponding to the
  // start of `segments.conversion_segment(0)`.
  // When `respect_fixed_boundaries` is false (used right after initial
  // StartConversion before any manual user resize), automatic
  // FIXED_BOUNDARY segments created by rewriters may still be crossed, while
  // FIXED_VALUE segments remain protected.
  static std::vector<size_t> FindCrossBoundarySplitOffsets(
      const composer::ComposerData& composer, const Segments& segments,
      const ConversionRequest& request, size_t base_preedit_offset = 0,
      bool respect_fixed_boundaries = true);

  // Result of dictionary matching for Stage-2 score-based English fallback.
  struct ScoreFallbackMatch {
    std::string word;           // Raw matched ASCII word from composer spans.
    std::string original_word;  // Dictionary entry with original casing.
    size_t seg_start = 0;       // Full segment index in `segments`.
    size_t seg_end = 0;         // Exclusive full segment index in `segments`.
    size_t trailing_chars = 0;  // Trailing chars in `seg_end - 1` after word.
    size_t preedit_chars = 0;   // Preedit chars covered by the English word.
    bool is_user_word = false;  // True if matched in user English dictionary.
  };

  // Returns true if `key` contains unresolved Romaji ASCII letters other than
  // 'w'/'W' (e.g., "めrげ", "あっpぇ", "かcへ"). Such hard structural anomalies
  // stay strongly protected as English fallbacks, whereas pure-kana, 'w', or
  // custom-Romaji symbol keys are eligible for neural score verification.
  static bool IsHardAsciiAnomalyKey(absl::string_view key);

  // Returns true if `word` is registered in `user_english_words` or
  // `user_english_words.txt`.
  static bool IsUserEnglishWord(absl::string_view word,
                                const GruPenaltyConfig& config);

  // Computes the log-prob-equivalent English bias penalty derived from
  // `config.alphabet_multiplier` (`default` 2.0 -> 1.5, `coding` 1.0 -> 0.0).
  static double ComputeAlphabetAdvantagePenalty(const GruPenaltyConfig& config);

  // Resolves preferred display casing for a matched English word.
  static std::string SelectEnglishDisplayWord(absl::string_view raw_word,
                                              absl::string_view original_word);

  // Finds a dictionary English word starting at full segment index `seg_idx`
  // within `[seg_idx, max_seg_end)` for Stage-2 context-triggered rescue.
  // Base dictionary matches require at least `base_min_word_length` characters;
  // user dictionary matches use `config.english_fallback_min_word_length`.
  static std::optional<ScoreFallbackMatch> FindEnglishMatchForSpan(
      const ConversionRequest& request, const Segments& segments,
      size_t seg_idx, size_t max_seg_end, const GruPenaltyConfig& config,
      size_t base_min_word_length);

  // Extracts the Japanese text covered by `match` (excluding any trailing
  // suffix) and the trailing suffix key (if `match.trailing_chars > 0`).
  static void ExtractMatchJapaneseParts(const Segments& segments,
                                        const ScoreFallbackMatch& match,
                                        std::string* out_jp_core,
                                        std::string* out_trailing_key);

  // Applies a score-verified English fallback match to `segments`.
  // When `promote_top1` is true and `allow_boundary_change` is true, FREE
  // multi-segment or trailing-particle spans are merged/split cleanly;
  // otherwise a candidate (possibly multi-segment via converted_segment_count)
  // is inserted at index 0 (promote) or index 1 (suggest).
  // Returns the net change in `segments->segments_size()` (0, negative on
  // merge, +1 on single-segment split) and sets `*out_modified` when changed.
  static std::ptrdiff_t ApplyScoreFallbackMatch(
      const ConversionRequest& request, const ScoreFallbackMatch& match,
      const ImmutableConverterInterface* immutable_converter,
      bool promote_top1, bool allow_boundary_change,
      absl::string_view score_tag, Segments* segments, bool* out_modified);

 private:
  void InitBaseDictionary();
  void MaybeUpdateUserDictionary(const GruPenaltyConfig& config,
                                 bool force_check = false) const;

  bool ShouldTriggerFallback(
      const ConversionRequest& request, const Segments& segments,
      const GruPenaltyConfig& config,
      absl::Span<const composer::ChunkSpan> spans) const;

  std::optional<ResizeSegmentsRequest> CheckResizeSegmentsRequestInternal(
      const ConversionRequest& request, const Segments& segments,
      bool allow_when_resized) const;

  bool MatchWordAtOffset(absl::Span<const composer::ChunkSpan> spans,
                         size_t offset, size_t total_composed_len,
                         size_t min_word_length, std::string* matched_word,
                         std::string* matched_original_word,
                         size_t* matched_preedit_chars) const;

  bool MatchBestWordAtOffset(absl::Span<const composer::ChunkSpan> spans,
                             size_t offset, size_t total_composed_len,
                             size_t min_word_length, std::string* matched_word,
                             std::string* matched_original_word,
                             size_t* matched_preedit_chars) const;

  void AddEnglishCandidates(absl::string_view word,
                            absl::string_view original_word,
                            absl::string_view key,
                            Segment* segment) const;

  uint16_t unknown_id_ = 0;
  const ImmutableConverterInterface* immutable_converter_ = nullptr;
  bool is_injected_dictionary_ = false;

  mutable absl::Mutex mutex_;
  dictionary::EnglishDictionary base_dictionary_ ABSL_GUARDED_BY(mutex_);
  mutable dictionary::EnglishDictionary user_dictionary_ ABSL_GUARDED_BY(mutex_);
  mutable std::vector<std::string> loaded_user_words_ ABSL_GUARDED_BY(mutex_);
  mutable int64_t last_user_dict_file_mtime_ ABSL_GUARDED_BY(mutex_) = -1;
  mutable std::string user_dict_file_path_ ABSL_GUARDED_BY(mutex_);
  mutable absl::Time last_user_dict_check_time_ ABSL_GUARDED_BY(mutex_) =
      absl::InfinitePast();
};

}  // namespace mozc

#endif  // MOZC_REWRITER_ENGLISH_FALLBACK_REWRITER_H_
