// Copyright 2010-2021, Google Inc.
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

// A class handling the converter on the session layer.

#include "engine/engine_converter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "base/text_normalizer.h"
#include "base/util.h"
#include "base/vlog.h"
#include "composer/composer.h"
#include "config/config_handler.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/converter_interface.h"
#include "converter/segments.h"
#include "engine/candidate_list.h"
#include "engine/engine_converter_interface.h"
#include "engine/engine_output.h"
#include "protocol/candidate_window.pb.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "rewriter/english_fallback_rewriter.h"
#include "transliteration/transliteration.h"
#include "zenzai/segment_aligner.h"

ABSL_FLAG(bool, enable_live_conversion, false,
          "Enable live conversion during composition.");

namespace mozc {
namespace engine {
namespace {

using ::mozc::commands::Request;
using ::mozc::config::Config;

bool IsTemporaryHalfAsciiMode(const composer::Composer& composer) {
  return composer.GetInputMode() == transliteration::HALF_ASCII &&
         composer.GetComebackInputMode() == transliteration::HIRAGANA;
}

const composer::Composer* ApplyRawSplitOffsetsIfAny(
    const composer::Composer& composer,
    const std::vector<size_t>& split_offsets,
    std::optional<composer::Composer>* storage) {
  if (split_offsets.empty()) {
    return &composer;
  }
  storage->emplace(composer);
  (*storage)->SeparateChunksAtRawBoundaries(split_offsets);
  return &(**storage);
}

void AppendSortedUniqueOffsets(
    std::vector<size_t>* target, const std::vector<size_t>& additions,
    size_t max_inclusive_offset = std::numeric_limits<size_t>::max()) {
  for (size_t offset : additions) {
    if (offset > 0 && offset <= max_inclusive_offset) {
      target->push_back(offset);
    }
  }
  std::sort(target->begin(), target->end());
  target->erase(std::unique(target->begin(), target->end()), target->end());
}

absl::string_view GetCandidateShortcuts(
    config::Config::SelectionShortcut selection_shortcut) {
  // Keyboard shortcut for candidates.
  constexpr absl::string_view kShortcut123456789 = "123456789";
  constexpr absl::string_view kShortcutASDFGHJKL = "asdfghjkl";
  constexpr absl::string_view kNoShortcut = "";

  absl::string_view shortcut = kNoShortcut;
  switch (selection_shortcut) {
    case config::Config::SHORTCUT_123456789:
      shortcut = kShortcut123456789;
      break;
    case config::Config::SHORTCUT_ASDFGHJKL:
      shortcut = kShortcutASDFGHJKL;
      break;
    case config::Config::NO_SHORTCUT:
      break;
    default:
      LOG(WARNING) << "Unknown shortcuts type: " << selection_shortcut;
      break;
  }
  return shortcut;
}

// Calculate cursor offset for committed text.
int32_t CalculateCursorOffset(absl::string_view committed_text) {
  // If committed_text is a bracket pair, set the cursor in the middle.
  return Util::IsBracketPairText(committed_text) ? -1 : 0;
}
}  // namespace

EngineConverter::EngineConverter(
    std::shared_ptr<const ConverterInterface> converter)
    : EngineConverter(std::move(converter), composer::GetSharedDefaultRequest(),
                      config::ConfigHandler::GetSharedDefaultConfig()) {}

EngineConverter::EngineConverter(
    std::shared_ptr<const ConverterInterface> converter,
    std::shared_ptr<const commands::Request> request,
    std::shared_ptr<const Config> config)
    : EngineConverterInterface(),
      converter_(std::move(converter)),
      segments_(),
      incognito_segments_(),
      segment_index_(0),
      result_(),
      candidate_list_(true),
      request_(std::move(request)),
      state_(COMPOSITION),
      request_type_(ConversionRequest::CONVERSION),
      client_revision_(0),
      candidate_list_visible_(false) {
  DCHECK(request_);
  DCHECK(converter_);
  DCHECK(config);
  conversion_preferences_.use_history = true;
  conversion_preferences_.request_suggestion = true;
  candidate_list_.set_page_size(request_->candidate_page_size());
  SetConfig(std::move(config));
}

bool EngineConverter::CheckState(
    EngineConverterInterface::States states) const {
  return ((state_ & states) != NO_STATE);
}

bool EngineConverter::IsActive() const {
  return CheckState(SUGGESTION | PREDICTION | CONVERSION);
}

const ConversionPreferences& EngineConverter::conversion_preferences() const {
  return conversion_preferences_;
}

bool EngineConverter::Convert(const composer::Composer& composer,
                              const commands::Context& context,
                              const ConversionPreferences& preferences) {
  return ConvertInternal(composer, context, preferences,
                         /*allow_cross_boundary_fallback=*/true);
}

bool EngineConverter::ConvertInternal(
    const composer::Composer& composer, const commands::Context& context,
    const ConversionPreferences& preferences,
    const bool allow_cross_boundary_fallback) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION | CONVERSION));
  UpdateLastContext(context, /*preserve_preceding_text=*/true);
  const bool was_live_conversion = (live_conversion_active_ || live_conversion_presented_);
  if (was_live_conversion) {
    if (config::GruConfigManager::IsConversionStatsEnabled(true)) {
      const std::string stats_path =
          config::GruConfigManager::GetConversionStatsPath();
      config::ConversionStatsManager::RecordLiveConversionFallbackToSpace(
          Util::CharsLen(live_conversion_key_), live_conversion_key_, stats_path);
    }
  }
  live_conversion_presented_ = false;
  conversion_segment_resized_ = false;

  struct FlaggedSpanInfo {
    size_t char_offset = 0;
    size_t char_len = 0;
    std::string key;
    std::string top_value;
    std::vector<std::string> alt_values;
  };
  std::vector<FlaggedSpanInfo> flagged_spans;
  std::vector<Segment> saved_frozen_segments;
  std::vector<bool> saved_frozen_flagged;
  std::optional<size_t> first_typo_alert_offset;
  if (allow_cross_boundary_fallback && was_live_conversion) {
    // Track per-segment character start offsets across frozen segments so
    // multi-segment Zenzai alert diffs (e.g. GRU-priority unaligned boundary
    // mismatches) can be handed off cleanly as full-span FlaggedSpanInfo.
    const size_t frozen_count = live_conversion_frozen_segments_.size();
    std::vector<size_t> frozen_char_starts(frozen_count + 1, 0);
    for (size_t i = 0; i < frozen_count; ++i) {
      frozen_char_starts[i + 1] =
          frozen_char_starts[i] + live_conversion_frozen_segments_[i].key_len();
    }
    std::vector<bool> covered_by_alert_diff(frozen_count, false);
    size_t diff_search_cursor = 0;
    for (const auto& diff : live_conversion_frozen_alert_diffs_) {
      if (diff.reading.empty() || diff.zenzai_value.empty() ||
          diff.left_label == "補正") {
        continue;
      }
      for (size_t start_i = diff_search_cursor; start_i < frozen_count;
           ++start_i) {
        if (start_i >= live_conversion_frozen_flagged_.size() ||
            !live_conversion_frozen_flagged_[start_i] ||
            covered_by_alert_diff[start_i]) {
          continue;
        }
        std::string acc_key;
        std::string acc_top;
        std::string acc_c1;
        size_t end_i = start_i;
        bool matched = false;
        while (end_i < frozen_count &&
               end_i < live_conversion_frozen_flagged_.size() &&
               live_conversion_frozen_flagged_[end_i] &&
               !covered_by_alert_diff[end_i]) {
          const Segment& fseg = live_conversion_frozen_segments_[end_i];
          if (fseg.candidates_size() > 0 &&
              (fseg.candidate(0).attributes &
               converter::Attribute::TYPING_CORRECTION) != 0) {
            break;
          }
          acc_key.append(fseg.key());
          const absl::string_view c0_val =
              fseg.candidates_size() > 0
                  ? absl::string_view(fseg.candidate(0).value)
                  : absl::string_view(fseg.key());
          const absl::string_view c1_val =
              fseg.candidates_size() >= 2
                  ? absl::string_view(fseg.candidate(1).value)
                  : c0_val;
          acc_top.append(c0_val);
          acc_c1.append(c1_val);
          ++end_i;
          if (acc_key == diff.reading) {
            matched = true;
            break;
          }
          if (acc_key.size() >= diff.reading.size()) {
            break;
          }
        }
        // Only synthesize a combined FlaggedSpanInfo from `live_alert_diffs`
        // when `diff.zenzai_value` is NOT already represented by per-segment
        // candidate(0..1) (e.g. GRU-priority unaligned multi-segment diffs
        // where each segment kept its Mozc dictionary list without Zenzai's
        // cross-boundary text). Otherwise preserve exact per-segment spans.
        const bool already_represented_per_seg =
            (acc_top == diff.zenzai_value || acc_c1 == diff.zenzai_value);
        if (matched && !already_represented_per_seg) {
          for (size_t k = start_i; k < end_i; ++k) {
            covered_by_alert_diff[k] = true;
          }
          FlaggedSpanInfo info;
          info.char_offset = frozen_char_starts[start_i];
          info.char_len =
              frozen_char_starts[end_i] - frozen_char_starts[start_i];
          info.key = diff.reading;
          info.top_value = !acc_top.empty() ? acc_top : diff.gru_value;
          auto push_unique_alt = [&](const std::string& v) {
            if (v.empty()) return;
            if (std::find(info.alt_values.begin(), info.alt_values.end(), v) ==
                info.alt_values.end()) {
              info.alt_values.push_back(v);
            }
          };
          push_unique_alt(diff.zenzai_value);
          push_unique_alt(diff.gru_value);
          push_unique_alt(acc_top);
          if (!info.alt_values.empty()) {
            flagged_spans.push_back(std::move(info));
          }
          diff_search_cursor = end_i;
          break;
        }
      }
    }

    size_t cum_key_chars = 0;
    for (size_t i = 0; i < frozen_count;) {
      const Segment& fseg = live_conversion_frozen_segments_[i];
      const bool is_typo_corr =
          fseg.candidates_size() > 0 &&
          (fseg.candidate(0).attributes &
           converter::Attribute::TYPING_CORRECTION) != 0;
      const size_t span =
          fseg.candidates_size() > 0
              ? std::max<size_t>(
                    1, fseg.candidate(0).effective_converted_segment_count())
              : 1;
      const size_t span_end = std::min(i + span, frozen_count);
      size_t span_chars = 0;
      std::string span_key;
      bool any_span_flagged = false;
      bool all_covered = true;
      for (size_t k = i; k < span_end; ++k) {
        span_chars += live_conversion_frozen_segments_[k].key_len();
        span_key.append(live_conversion_frozen_segments_[k].key());
        if (k < live_conversion_frozen_flagged_.size() &&
            live_conversion_frozen_flagged_[k]) {
          any_span_flagged = true;
        }
        if (!covered_by_alert_diff[k]) {
          all_covered = false;
        }
      }
      if (any_span_flagged) {
        if (is_typo_corr) {
          if (!first_typo_alert_offset.has_value()) {
            first_typo_alert_offset = cum_key_chars;
          }
        } else if (!all_covered) {
          FlaggedSpanInfo info;
          info.char_offset = cum_key_chars;
          info.char_len = span_chars;
          info.key = std::move(span_key);
          const size_t limit = std::min<size_t>(fseg.candidates_size(), 2);
          for (size_t ci = 0; ci < limit; ++ci) {
            const std::string& val = fseg.candidate(ci).value;
            if (!val.empty()) {
              if (ci == 0) {
                info.top_value = val;
              }
              info.alt_values.push_back(val);
            }
          }
          if (!info.alt_values.empty()) {
            flagged_spans.push_back(std::move(info));
          }
        }
      }
      cum_key_chars += span_chars;
      i = span_end;
    }
    std::stable_sort(flagged_spans.begin(), flagged_spans.end(),
                     [](const FlaggedSpanInfo& a, const FlaggedSpanInfo& b) {
                       return a.char_offset < b.char_offset;
                     });
    if (!first_typo_alert_offset.has_value()) {
      for (size_t i = 0; i < segments_.conversion_segments_size();) {
        const Segment& aseg = segments_.conversion_segment(i);
        const size_t span =
            aseg.candidates_size() > 0
                ? std::max<size_t>(
                      1, aseg.candidate(0).effective_converted_segment_count())
                : 1;
        const size_t span_end =
            std::min(i + span, segments_.conversion_segments_size());
        if (aseg.candidates_size() > 0 &&
            (aseg.candidate(0).attributes &
             converter::Attribute::TYPING_CORRECTION) != 0) {
          first_typo_alert_offset = cum_key_chars;
          break;
        }
        for (size_t k = i; k < span_end; ++k) {
          cum_key_chars += segments_.conversion_segment(k).key_len();
        }
        i = span_end;
      }
    }
    saved_frozen_segments = live_conversion_frozen_segments_;
    saved_frozen_flagged = live_conversion_frozen_flagged_;
  }

  std::vector<size_t> saved_frozen_split_offsets =
      std::move(live_conversion_frozen_split_offsets_);

  live_conversion_active_ = false;
  live_conversion_key_.clear();
  live_conversion_tail_.clear();
  live_conversion_frozen_segments_.clear();
  live_conversion_frozen_flagged_.clear();
  live_conversion_frozen_alert_diffs_.clear();
  live_conversion_last_review_toggles_.clear();
  live_conversion_reviewed_count_ = 0;
  live_conversion_frozen_key_.clear();
  live_conversion_frozen_split_offsets_.clear();
  live_conversion_zenzai_alert_origin_chars_.reset();
  live_conversion_auto_commit_deferred_ = false;
  auto_commit_pending_ = false;
  pending_separated_raw_offsets_.clear();

  std::optional<composer::Composer> effective_composer_storage;
  const composer::Composer* effective_composer = ApplyRawSplitOffsetsIfAny(
      composer, saved_frozen_split_offsets, &effective_composer_storage);

  DCHECK(request_);
  DCHECK(config_);
  commands::Context effective_context_storage;
  const commands::Context& effective_context =
      ResolveContextWithPrecedingText(context, &effective_context_storage);
  ConversionRequest::Options options;
  options.enable_user_history_for_conversion = preferences.use_history;
  SetRequestType(ConversionRequest::CONVERSION, options);
  const ConversionRequest::Options base_options = options;
  const ConversionRequest conversion_request =
      ConversionRequestBuilder()
          .SetComposer(*effective_composer)
          .SetRequestView(*request_)
          .SetContextView(effective_context)
          .SetConfigView(*config_)
          .SetOptions(std::move(options))
          .Build();

  if (!converter_->StartConversion(conversion_request, &segments_)) {
    LOG(WARNING) << "StartConversion() failed";
    ResetState();
    return false;
  }

  if (allow_cross_boundary_fallback) {
    TryCrossBoundaryEnglishFallback(
        *effective_composer, effective_context, conversion_request,
        base_options, /*is_live=*/false, /*excluded_hiragana_chars=*/0,
        /*out_pred_key=*/nullptr, /*out_tail=*/nullptr,
        &pending_separated_raw_offsets_);
  }
  if (!saved_frozen_split_offsets.empty()) {
    AppendSortedUniqueOffsets(&pending_separated_raw_offsets_,
                              saved_frozen_split_offsets);
  }

  size_t initial_segment_index = 0;
  bool initial_index_set = false;
  if (!flagged_spans.empty() && segments_.conversion_segments_size() > 0) {
    auto inject_alt_into_seg = [](Segment* target_seg, absl::string_view alt,
                                  int insert_pos) {
      if (target_seg == nullptr || alt.empty() ||
          target_seg->candidates_size() == 0) {
        return;
      }
      for (size_t ci = 0; ci < target_seg->candidates_size(); ++ci) {
        if (target_seg->candidate(ci).value == alt) {
          return;
        }
      }
      const int idx = std::clamp<int>(
          insert_pos, 0, static_cast<int>(target_seg->candidates_size()));
      Segment::Candidate* ins = target_seg->insert_candidate(idx);
      if (ins != nullptr) {
        const Segment::Candidate& proto =
            (idx == 0) ? target_seg->candidate(1) : target_seg->candidate(0);
        *ins = proto;
        ins->key = std::string(target_seg->key());
        ins->content_key = ins->key;
        ins->value = std::string(alt);
        ins->content_value = std::string(alt);
        ins->display_value.clear();
        ins->prefix.clear();
        ins->suffix.clear();
        ins->description.clear();
        ins->usage_title.clear();
        ins->usage_description.clear();
        ins->usage_id = 0;
        ins->inner_segment_boundary.clear();
        ins->converted_segment_count = 1;
        ins->attributes &= ~(converter::Attribute::COMMAND_CANDIDATE |
                             converter::Attribute::TYPING_CORRECTION |
                             converter::Attribute::SPELLING_CORRECTION |
                             converter::Attribute::PARTIALLY_KEY_CONSUMED);
      }
    };

    const size_t hist_size = segments_.history_segments_size();
    for (const FlaggedSpanInfo& fspan : flagged_spans) {
      const size_t fspan_start = fspan.char_offset;
      const size_t fspan_end = fspan.char_offset + fspan.char_len;
      const size_t conv_count = segments_.conversion_segments_size();

      size_t match_begin = conv_count;
      size_t match_end = 0;
      size_t span_conv_start = 0;
      size_t span_conv_end = 0;
      size_t offset = 0;
      for (size_t i = 0; i < conv_count; ++i) {
        const size_t seg_chars = segments_.conversion_segment(i).key_len();
        const size_t s_end = offset + seg_chars;
        if (s_end > fspan_start && offset < fspan_end) {
          if (match_begin == conv_count) {
            match_begin = i;
            span_conv_start = offset;
          }
          match_end = i + 1;
          span_conv_end = s_end;
        }
        offset = s_end;
      }
      if (match_begin >= match_end || match_end > conv_count) {
        continue;
      }
      if (!initial_index_set) {
        initial_segment_index = match_begin;
        initial_index_set = true;
      }

      const size_t match_count = match_end - match_begin;
      if (match_count == 1 && span_conv_start == fspan_start &&
          span_conv_end == fspan_end) {
        Segment* target_seg =
            segments_.mutable_conversion_segment(match_begin);
        if (target_seg->key() == fspan.key &&
            target_seg->candidates_size() > 0) {
          for (const std::string& alt : fspan.alt_values) {
            inject_alt_into_seg(target_seg, alt, 1);
          }
        }
        continue;
      }

      if (match_count == 1 && span_conv_start <= fspan_start &&
          span_conv_end >= fspan_end && !saved_frozen_segments.empty()) {
        // StartConversion merged multiple frozen segments into one segment:
        // reconstruct combined top/alt strings over [span_conv_start, span_conv_end).
        Segment* target_seg =
            segments_.mutable_conversion_segment(match_begin);
        size_t f_off = 0;
        std::string combined_key;
        std::string combined_top;
        std::string combined_alt;
        for (size_t fi = 0; fi < saved_frozen_segments.size();) {
          const Segment& fseg = saved_frozen_segments[fi];
          const size_t fspan_segs =
              fseg.candidates_size() > 0
                  ? std::max<size_t>(
                        1, fseg.candidate(0).effective_converted_segment_count())
                  : 1;
          const size_t fspan_end_idx =
              std::min(fi + fspan_segs, saved_frozen_segments.size());
          size_t fchars = 0;
          std::string fkey;
          bool f_is_flagged = false;
          for (size_t k = fi; k < fspan_end_idx; ++k) {
            fchars += saved_frozen_segments[k].key_len();
            fkey.append(saved_frozen_segments[k].key());
            if (k < saved_frozen_flagged.size() && saved_frozen_flagged[k]) {
              f_is_flagged = true;
            }
          }
          const size_t f_end = f_off + fchars;
          if (f_off >= span_conv_start && f_end <= span_conv_end) {
            combined_key.append(fkey);
            const std::string t0 = fseg.candidates_size() > 0
                                       ? std::string(fseg.candidate(0).value)
                                       : fkey;
            combined_top.append(t0);
            const std::string t1 =
                (f_is_flagged && fseg.candidates_size() > 1 &&
                 !fseg.candidate(1).value.empty())
                    ? std::string(fseg.candidate(1).value)
                    : t0;
            combined_alt.append(t1);
          }
          f_off = f_end;
          fi = fspan_end_idx;
        }
        if (combined_key == target_seg->key()) {
          inject_alt_into_seg(target_seg, combined_top, 1);
          inject_alt_into_seg(target_seg, combined_alt, 1);
        }
        continue;
      }

      if (match_count >= 2 && span_conv_start == fspan_start &&
          span_conv_end == fspan_end) {
        std::string concat_top;
        for (size_t i = match_begin; i < match_end; ++i) {
          const Segment& s = segments_.conversion_segment(i);
          if (s.candidates_size() > 0) {
            concat_top.append(s.candidate(0).value);
          } else {
            concat_top.append(s.key());
          }
        }
        bool top_represented = (concat_top == fspan.top_value);
        for (const std::string& alt : fspan.alt_values) {
          auto aligned = zenzai::AlignToExistingSegments(
              segments_, hist_size + match_begin, hist_size + match_end, alt);
          if (aligned.has_value() && aligned->size() == match_count) {
            if (alt == fspan.top_value) {
              top_represented = true;
            }
            for (size_t o = 0; o < match_count; ++o) {
              inject_alt_into_seg(
                  segments_.mutable_conversion_segment(match_begin + o),
                  (*aligned)[o], 1);
            }
          }
        }
        // If StartConversion forced sub-segments that lose a Zenzai-merged
        // top candidate (e.g. OOV merge), merge [match_begin, match_end) so
        // both Zenzai and Mozc candidates remain cleanly selectable, unless
        // a multi-segment candidate overlaps this range.
        bool overlaps_multi_span = false;
        for (size_t i = 0; i < conv_count;) {
          const Segment& s = segments_.conversion_segment(i);
          const size_t span =
              s.candidates_size() > 0
                  ? std::max<size_t>(
                        1, s.candidate(0).effective_converted_segment_count())
                  : 1;
          const size_t span_end = std::min(i + span, conv_count);
          if (span > 1 && span_end > match_begin && i < match_end) {
            overlaps_multi_span = true;
            break;
          }
          i = span_end;
        }
        if (!overlaps_multi_span && !fspan.top_value.empty() &&
            !top_represented) {
          Segment* merged = segments_.mutable_conversion_segment(match_begin);
          uint16_t first_lid = 0;
          uint16_t last_rid = 0;
          int32_t total_cost = 0;
          for (size_t i = match_begin; i < match_end; ++i) {
            const Segment& s = segments_.conversion_segment(i);
            if (s.candidates_size() > 0) {
              if (i == match_begin) {
                first_lid = s.candidate(0).lid;
              }
              last_rid = s.candidate(0).rid;
              total_cost += s.candidate(0).cost;
            }
          }
          merged->set_key(fspan.key);
          merged->clear_candidates();
          merged->clear_meta_candidates();
          for (const Segment& fseg : saved_frozen_segments) {
            if (fseg.key() == fspan.key && fseg.meta_candidates_size() > 0) {
              merged->mutable_meta_candidates()->assign(
                  fseg.meta_candidates().begin(), fseg.meta_candidates().end());
              break;
            }
          }
          Segment::Candidate* c0 = merged->add_candidate();
          c0->key = fspan.key;
          c0->content_key = fspan.key;
          c0->value = fspan.top_value;
          c0->content_value = fspan.top_value;
          c0->cost = total_cost;
          c0->wcost = total_cost;
          c0->lid = first_lid;
          c0->rid = last_rid;
          c0->attributes = converter::Attribute::CONTEXT_SENSITIVE;
          for (const std::string& alt : fspan.alt_values) {
            inject_alt_into_seg(merged, alt, 1);
          }
          if (!concat_top.empty()) {
            inject_alt_into_seg(merged, concat_top, 1);
          }
          segments_.erase_segments(hist_size + match_begin + 1,
                                   match_count - 1);
        }
      }
    }
  }

  auto snap_to_span_head = [&](size_t target_idx) -> size_t {
    const size_t conv_count = segments_.conversion_segments_size();
    if (conv_count == 0) return 0;
    size_t head = 0;
    for (size_t i = 0; i < conv_count;) {
      const Segment& s = segments_.conversion_segment(i);
      const size_t span =
          s.candidates_size() > 0
              ? std::max<size_t>(
                    1, s.candidate(0).effective_converted_segment_count())
              : 1;
      const size_t span_end = std::min(i + span, conv_count);
      if (target_idx < span_end) {
        return i;
      }
      head = i;
      i = span_end;
    }
    return head;
  };

  if (!initial_index_set && first_typo_alert_offset.has_value() &&
      segments_.conversion_segments_size() > 0) {
    const size_t conv_count = segments_.conversion_segments_size();
    size_t offset = 0;
    for (size_t i = 0; i < conv_count;) {
      const Segment& s = segments_.conversion_segment(i);
      const size_t span =
          s.candidates_size() > 0
              ? std::max<size_t>(
                    1, s.candidate(0).effective_converted_segment_count())
              : 1;
      const size_t span_end = std::min(i + span, conv_count);
      size_t span_chars = 0;
      for (size_t k = i; k < span_end; ++k) {
        span_chars += Util::CharsLen(segments_.conversion_segment(k).key());
      }
      if (offset + span_chars > *first_typo_alert_offset) {
        initial_segment_index = i;
        initial_index_set = true;
        break;
      }
      offset += span_chars;
      i = span_end;
    }
  } else if (initial_index_set && segments_.conversion_segments_size() > 0) {
    initial_segment_index = snap_to_span_head(initial_segment_index);
  }

  segment_index_ = initial_segment_index;
  state_ = CONVERSION;
  // If TalkBack is enabled, the candidate list should be always visible to
  // propagate the candidate words to TalkBack. Otherwise, the candidate list
  // is not visible on the first conversion (unless transitioning from live
  // conversion, where the first candidate is already shown inline).
  candidate_list_visible_ =
      request_->is_a11y_talkback_enabled() || was_live_conversion;
  UpdateCandidateList();
  InitializeSelectedCandidateIndices();
  return true;
}

bool EngineConverter::GetReadingText(absl::string_view source_text,
                                     std::string* reading) {
  DCHECK(reading);
  reading->clear();
  Segments reverse_segments;
  // TODO(team): Replace with StartReverseConversionForRequest()
  // once it is implemented.
  if (!converter_->StartReverseConversion(&reverse_segments, source_text)) {
    return false;
  }
  if (reverse_segments.segments_size() == 0) {
    LOG(WARNING) << "no segments from reverse conversion";
    return false;
  }
  for (const Segment& segment : reverse_segments) {
    if (segment.candidates_size() == 0) {
      LOG(WARNING) << "got an empty segment from reverse conversion";
      return false;
    }
    reading->append(segment.candidate(0).value);
  }
  return true;
}

namespace {
Attributes GetT13nAttributes(const transliteration::TransliterationType type) {
  Attributes attributes = NO_ATTRIBUTES;
  switch (type) {
    case transliteration::HIRAGANA:  // "ひらがな"
      attributes = HIRAGANA;
      break;
    case transliteration::FULL_KATAKANA:  // "カタカナ"
      attributes = (FULL_WIDTH | KATAKANA);
      break;
    case transliteration::HALF_ASCII:  // "ascII"
      attributes = (HALF_WIDTH | ASCII | ASIS);
      break;
    case transliteration::HALF_ASCII_UPPER:  // "ASCII"
      attributes = (HALF_WIDTH | ASCII | UPPER);
      break;
    case transliteration::HALF_ASCII_LOWER:  // "ascii"
      attributes = (HALF_WIDTH | ASCII | LOWER);
      break;
    case transliteration::HALF_ASCII_CAPITALIZED:  // "Ascii"
      attributes = (HALF_WIDTH | ASCII | CAPITALIZED);
      break;
    case transliteration::FULL_ASCII:  // "ａｓｃＩＩ"
      attributes = (FULL_WIDTH | ASCII | ASIS);
      break;
    case transliteration::FULL_ASCII_UPPER:  // "ＡＳＣＩＩ"
      attributes = (FULL_WIDTH | ASCII | UPPER);
      break;
    case transliteration::FULL_ASCII_LOWER:  // "ａｓｃｉｉ"
      attributes = (FULL_WIDTH | ASCII | LOWER);
      break;
    case transliteration::FULL_ASCII_CAPITALIZED:  // "Ａｓｃｉｉ"
      attributes = (FULL_WIDTH | ASCII | CAPITALIZED);
      break;
    case transliteration::HALF_KATAKANA:  // "ｶﾀｶﾅ"
      attributes = (HALF_WIDTH | KATAKANA);
      break;
    default:
      LOG(ERROR) << "Unknown type: " << type;
      break;
  }
  return attributes;
}

// Cycles ASCII (= Alphanumeric) cases to ASIS → UPPER → LOWER → CAPITALIZED.
// example:
//   "moZc": moZc (ASIS) → MOZC (UPPER) → mozc (LOWER) → Mozc (CAPITALIZED) →
//           moZc (ASIS) → ...
//
// If UPPER, LOWER, or CAPITALIZED is the same as ASIS, skip it and cycle to the
// next case.
// example:
//   "mozc": mozc (ASIS | LOWER) → MOZC (UPPER) → Mozc (CAPITALIZED) →
//           mozc (ASIS | LOWER) →
//   "MOZC": MOZC (ASIS | UPPER) → mozc (LOWER) → Mozc (CAPITALIZED) →
//           MOZC (ASIS | UPPER) →
//   "m": m (ASIS | LOWER) → M (UPPER | CAPACALIZED) → m (ASIS | LOWER) →
//   "M": M (ASIS | UPPER | CAPACALIZED) → m (LOWER) →
//        M (ASIS | UPPER | CAPACALIZED) →
void CycleAlphaCase(Attributes query_attr, CandidateList& candidate_list) {
  Attributes current_attr =
      candidate_list.GetDeepestFocusedCandidate().attributes();

  // If the current case is same as the user typed, move to the next case.
  if (current_attr & ASIS) {
    // The next case is basically UPPER.
    // However, if the ASIS is also UPPER, skip it and move to the LOWER case.
    query_attr |= ((current_attr & UPPER) ? LOWER : UPPER);
    candidate_list.MoveNextAttributes(query_attr);
    return;
  }

  // Move to the next case. If the next case is also ASIS, skip it as it's
  // already cycled before.
  // Try up to 3 times as there are 4 cases and avoid infinite loop.
  const Attributes base_query_attr = query_attr;
  for (int i = 0; i < 3; ++i) {
    // Set query_attr to the next case and move it.
    if (current_attr & UPPER) {
      query_attr = base_query_attr | LOWER;
    } else if (current_attr & LOWER) {
      query_attr = base_query_attr | CAPITALIZED;
    } else if (current_attr & CAPITALIZED) {
      query_attr = base_query_attr | ASIS;
    } else {  // nothing.
      query_attr = base_query_attr | UPPER;
    }
    candidate_list.MoveNextAttributes(query_attr);

    // If the next case is intentional ASIS, no need to skip it.
    if (query_attr & ASIS) {
      break;
    }

    const Attributes new_attr =
        candidate_list.GetDeepestFocusedCandidate().attributes();

    // If the next case is not ASIS, no need to skip it.
    if (!(new_attr & ASIS)) {
      break;
    }

    // This checks an edge case. Even if the next case is also ASIS,
    // but the next case is only available case, we should not skip it.
    // If all possible attributes are covered by the current and next cases,
    // it means the next case is only available case.
    const Attributes sum_attr = new_attr | current_attr;
    if ((sum_attr & ASIS) && (sum_attr & UPPER) && (sum_attr & LOWER) &&
        (sum_attr & CAPITALIZED)) {
      break;
    }

    // The new case also contains ASIS, skip it and get the next case.
    current_attr = new_attr;
  }
}
}  // namespace

bool EngineConverter::ConvertToTransliteration(
    const composer::Composer& composer,
    const transliteration::TransliterationType type) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION | PREDICTION | CONVERSION));
  if (CheckState(PREDICTION)) {
    // TODO(komatsu): A better way is to transliterate the key of the
    // focused candidate.  However it takes a long time.
    Cancel();
    DCHECK(CheckState(COMPOSITION));
  }

  Attributes query_attr =
      (GetT13nAttributes(type) &
       (HALF_WIDTH | FULL_WIDTH | ASCII | HIRAGANA | KATAKANA));

  if (CheckState(COMPOSITION | SUGGESTION)) {
    if (!ConvertInternal(composer, last_context_, conversion_preferences_,
                         /*allow_cross_boundary_fallback=*/false)) {
      LOG(ERROR) << "Conversion failed";
      return false;
    }

    // TODO(komatsu): This is a workaround to transliterate the whole
    // preedit as a single segment.  We should modify
    // converter/converter.cc to enable to accept mozc::Segment::FIXED
    // from the session layer.
    if (segment_index_ + 1 != segments_.conversion_segments_size()) {
      size_t offset = 0;
      for (const Segment& segment :
           segments_.conversion_segments().drop(segment_index_ + 1)) {
        offset += segment.key_len();
      }
      ResizeSegmentWidth(composer, last_context_, offset,
                         /*is_step_resize=*/false);
    }

    DCHECK(CheckState(CONVERSION));

    // The initial transliteration to ASCII is always as-is case.
    // e.g. もZc → moZc
    if (query_attr & ASCII) {
      query_attr |= ASIS;
    }
    candidate_list_.MoveToAttributes(query_attr);
  } else {
    DCHECK(CheckState(CONVERSION));
    Attributes current_attr =
        candidate_list_.GetDeepestFocusedCandidate().attributes();
    const Attributes common_attr = current_attr & query_attr;

    // Transliterations among half-width and full-width will keep the case.
    // e.g. Mozc → Ｍｏｚｃ
    if ((common_attr & ASCII) &&
        ((((query_attr & HALF_WIDTH) && (current_attr & FULL_WIDTH))) ||
         (((query_attr & FULL_WIDTH) && (current_attr & HALF_WIDTH))))) {
      query_attr |= (current_attr & (UPPER | LOWER | CAPITALIZED | ASIS));
    }

    if ((common_attr & ASCII) &&
        ((common_attr & HALF_WIDTH) || (common_attr & FULL_WIDTH))) {
      CycleAlphaCase(query_attr, candidate_list_);
    } else {
      candidate_list_.MoveNextAttributes(query_attr);
    }
  }
  candidate_list_visible_ = false;
  // Treat as top conversion candidate on usage stats.
  selected_candidate_indices_[segment_index_] = 0;
  SegmentFocus();
  return true;
}

bool EngineConverter::ConvertToHalfWidth(const composer::Composer& composer) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION | PREDICTION | CONVERSION));
  if (CheckState(PREDICTION)) {
    // TODO(komatsu): A better way is to transliterate the key of the
    // focused candidate.  However it takes a long time.
    Cancel();
    DCHECK(CheckState(COMPOSITION));
  }

  std::string composition;
  if (CheckState(COMPOSITION | SUGGESTION)) {
    composition = composer.GetStringForPreedit();
  } else {
    composition = GetSelectedCandidate(segment_index_).value;
  }

  // TODO(komatsu): make a function to return a logical sum of ScriptType.
  // If composition_ is "あｂｃ", it should be treated as Katakana.
  if (Util::ContainsScriptType(composition, Util::KATAKANA) ||
      Util::ContainsScriptType(composition, Util::HIRAGANA) ||
      Util::ContainsScriptType(composition, Util::KANJI) ||
      Util::IsKanaSymbolContained(composition)) {
    return ConvertToTransliteration(composer, transliteration::HALF_KATAKANA);
  } else {
    return ConvertToTransliteration(composer, transliteration::HALF_ASCII);
  }
}

bool EngineConverter::SwitchKanaType(const composer::Composer& composer) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION | PREDICTION | CONVERSION));
  if (CheckState(PREDICTION)) {
    // TODO(komatsu): A better way is to transliterate the key of the
    // focused candidate.  However it takes a long time.
    Cancel();
    DCHECK(CheckState(COMPOSITION));
  }

  Attributes attributes = NO_ATTRIBUTES;
  if (CheckState(COMPOSITION | SUGGESTION)) {
    if (!ConvertInternal(composer, last_context_, conversion_preferences_,
                         /*allow_cross_boundary_fallback=*/false)) {
      LOG(ERROR) << "Conversion failed";
      return false;
    }

    // TODO(komatsu): This is a workaround to transliterate the whole
    // preedit as a single segment.  We should modify
    // converter/converter.cc to enable to accept mozc::Segment::FIXED
    // from the session layer.
    if (segments_.conversion_segments_size() != 1) {
      uint8_t offset = 0;
      for (size_t i = 0; i < segments_.conversion_segments_size(); ++i) {
        offset += segments_.conversion_segment(i).key_len();
      }
      DCHECK(request_);
      DCHECK(config_);
      commands::Context effective_context_storage;
      const commands::Context& effective_context =
          ResolveContextWithPrecedingText(last_context_,
                                          &effective_context_storage);
      const ConversionRequest conversion_request =
          ConversionRequestBuilder()
              .SetComposer(composer)
              .SetRequestView(*request_)
              .SetContextView(effective_context)
              .SetConfigView(*config_)
              .SetRequestType(ConversionRequest::CONVERSION)
              .Build();
      if (!converter_->ResizeSegments(&segments_, conversion_request, 0,
                                      {offset})) {
        LOG(WARNING) << "ResizeSegment failed for segments.";
        DLOG(WARNING) << segments_.DebugString();
      }
      UpdateCandidateList();
    }

    attributes = (FULL_WIDTH | KATAKANA);
  } else {
    const Attributes current_attributes =
        candidate_list_.GetDeepestFocusedCandidate().attributes();
    // "漢字" -> "かんじ" -> "カンジ" -> "ｶﾝｼﾞ" -> "かんじ" -> ...
    if (current_attributes & HIRAGANA) {
      attributes = (FULL_WIDTH | KATAKANA);
    } else if ((current_attributes & KATAKANA) &&
               (current_attributes & FULL_WIDTH)) {
      attributes = (HALF_WIDTH | KATAKANA);
    } else {
      attributes = HIRAGANA;
    }
  }

  DCHECK(CheckState(CONVERSION));
  candidate_list_.MoveNextAttributes(attributes);
  candidate_list_visible_ = false;
  // Treat as top conversion candidate on usage stats.
  selected_candidate_indices_[segment_index_] = 0;
  SegmentFocus();
  return true;
}

bool EngineConverter::Suggest(const composer::Composer& composer,
                              const commands::Context& context,
                              const ConversionPreferences& preferences) {
  DCHECK(CheckState(COMPOSITION | SUGGESTION));
  UpdateLastContext(context, /*preserve_preceding_text=*/true);
  candidate_list_visible_ = false;

  std::vector<Segment> saved_frozen_segments =
      std::move(live_conversion_frozen_segments_);
  std::vector<bool> saved_frozen_flagged =
      std::move(live_conversion_frozen_flagged_);
  std::vector<converter::Segments::LiveAlertSpanDiff> saved_alert_diffs =
      std::move(live_conversion_frozen_alert_diffs_);
  std::vector<LiveReviewToggleEntry> saved_review_toggles =
      std::move(live_conversion_last_review_toggles_);
  size_t saved_reviewed_count = live_conversion_reviewed_count_;
  std::string saved_frozen_key = std::move(live_conversion_frozen_key_);
  std::vector<size_t> saved_frozen_split_offsets =
      std::move(live_conversion_frozen_split_offsets_);
  std::optional<size_t> saved_zenzai_alert_origin_chars =
      live_conversion_zenzai_alert_origin_chars_;
  bool saved_auto_commit_deferred = live_conversion_auto_commit_deferred_;
  bool saved_auto_commit_pending = auto_commit_pending_;

  // Normalize the current state by resetting the previous state.
  ResetState();

  // If we are on a password field, suppress suggestion.
  if (!preferences.request_suggestion ||
      composer.GetInputFieldType() == commands::Context::PASSWORD) {
    return false;
  }

  // Live conversion: convert the confirmed kana portion inline while hiding
  // the candidate window during composition.
  const GruPenaltyConfig root_cfg =
      config::GruConfigManager::GetCachedRootConfig();
  if (absl::GetFlag(FLAGS_enable_live_conversion) &&
      root_cfg.enable_live_conversion) {
    const bool is_temp_half_ascii = IsTemporaryHalfAsciiMode(composer);
    if (composer.Empty() ||
        (composer.GetInputMode() != transliteration::HIRAGANA &&
         !is_temp_half_ascii) ||
        composer.GetOutputMode() != transliteration::HIRAGANA ||
        composer.GetCursor() != composer.GetLength()) {
      return false;
    }

    live_conversion_frozen_segments_ = std::move(saved_frozen_segments);
    live_conversion_frozen_flagged_ = std::move(saved_frozen_flagged);
    live_conversion_frozen_alert_diffs_ = std::move(saved_alert_diffs);
    live_conversion_last_review_toggles_ = std::move(saved_review_toggles);
    live_conversion_reviewed_count_ = saved_reviewed_count;
    live_conversion_frozen_key_ = std::move(saved_frozen_key);
    live_conversion_frozen_split_offsets_ =
        std::move(saved_frozen_split_offsets);
    live_conversion_zenzai_alert_origin_chars_ =
        saved_zenzai_alert_origin_chars;
    live_conversion_auto_commit_deferred_ = saved_auto_commit_deferred;
    auto_commit_pending_ = saved_auto_commit_pending;

    std::optional<composer::Composer> effective_composer_storage;
    const composer::Composer* effective_composer = ApplyRawSplitOffsetsIfAny(
        composer, live_conversion_frozen_split_offsets_,
        &effective_composer_storage);

    const int32_t excluded_hiragana_chars =
        root_cfg.live_conversion_excluded_hiragana_characters;
    std::string precomputed_pred_key;
    std::optional<absl::string_view> precomputed_pred_view;
    if (!live_conversion_frozen_segments_.empty()) {
      precomputed_pred_key = effective_composer->GetQueryForPrediction();
      if (!precomputed_pred_key.starts_with(live_conversion_frozen_key_)) {
        live_conversion_frozen_segments_.clear();
        live_conversion_frozen_flagged_.clear();
        live_conversion_frozen_alert_diffs_.clear();
        live_conversion_last_review_toggles_.clear();
        live_conversion_reviewed_count_ = 0;
        live_conversion_frozen_key_.clear();
        live_conversion_frozen_split_offsets_.clear();
        live_conversion_zenzai_alert_origin_chars_.reset();
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = false;
        effective_composer_storage.reset();
        effective_composer = &composer;
      } else {
        precomputed_pred_view = precomputed_pred_key;
      }
    }
    std::string pred_key;
    std::string active_key;
    std::string tail;
    if (!BuildLiveConversionKeyAndTail(
            *effective_composer, live_conversion_frozen_key_,
            excluded_hiragana_chars, is_temp_half_ascii, &pred_key, &active_key,
            &tail, precomputed_pred_view)) {
      if (pred_key.empty()) {
        ResetState();
        return false;
      }
      segments_.clear_conversion_segments();
      segment_index_ = 0;
      state_ = SUGGESTION;
      live_conversion_active_ = true;
      live_conversion_key_ = pred_key;
      live_conversion_tail_ = std::move(tail);
      candidate_list_.Clear();
      candidate_list_visible_ = false;
      InitializeSelectedCandidateIndices();
      return true;
    }

    ConversionRequest::Options live_options;
    live_options.enable_user_history_for_conversion = preferences.use_history;
    live_options.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    live_options.base_preedit_offset =
        Util::CharsLen(live_conversion_frozen_key_);
    SetRequestType(ConversionRequest::CONVERSION, live_options);
    const ConversionRequest::Options base_live_options = live_options;
    segments_.clear_conversion_segments();

    DCHECK(request_);
    DCHECK(config_);
    commands::Context effective_context_storage;
    const commands::Context& effective_context =
        ResolveContextWithPrecedingText(context, &effective_context_storage);
    const ConversionRequest live_request =
        ConversionRequestBuilder()
            .SetComposer(*effective_composer)
            .SetRequestView(*request_)
            .SetContextView(effective_context)
            .SetConfigView(*config_)
            .SetOptions(std::move(live_options))
            .SetKey(active_key)
            .Build();

    if (!converter_->StartConversion(live_request, &segments_) ||
        segments_.conversion_segments_size() == 0) {
      converter_->CancelConversion(&segments_);
      ResetState();
      return false;
    }

    std::vector<size_t> step_split_offsets;
    TryCrossBoundaryEnglishFallback(
        *effective_composer, effective_context, live_request, base_live_options,
        /*is_live=*/true, excluded_hiragana_chars, &pred_key, &tail,
        &step_split_offsets);

    const bool prefix_freezing_enabled =
        root_cfg.enable_live_conversion_prefix_freezing;
    const bool auto_commit_enabled =
        root_cfg.enable_live_conversion_auto_commit;
    const int32_t threshold = root_cfg.live_conversion_length_threshold;

    size_t active_conv_chars = 0;
    std::string active_conv_key;
    for (const Segment& seg : segments_.conversion_segments()) {
      active_conv_chars += seg.key_len();
      active_conv_key.append(seg.key());
    }
    bool froze_new_segments = false;
    bool froze_from_full_active = false;
    if ((prefix_freezing_enabled || auto_commit_enabled) &&
        active_conv_chars >= static_cast<size_t>(threshold) &&
        segments_.conversion_segments_size() >= 2) {
      std::optional<composer::Composer> post_step_storage;
      const composer::Composer* post_step_composer =
          step_split_offsets.empty()
              ? effective_composer
              : ApplyRawSplitOffsetsIfAny(*effective_composer,
                                          step_split_offsets,
                                          &post_step_storage);

      // Run full conversion (CONVERSION_KEY + skip_zenzai_rewriter=true, so
      // full Viterbi + boundary history + GruRewriter resegmentation run once
      // across the entire active span) BEFORE choosing the freeze split point.
      // This prevents freezing across a mis-segmented live boundary while
      // keeping the displayed back half untouched whenever boundaries align.
      Segments full_active_segments;
      for (const Segment& hseg : segments_.history_segments()) {
        Segment* copy = full_active_segments.add_segment();
        *copy = hseg;
      }
      for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
        const Segment& old_seg = live_conversion_frozen_segments_[i];
        const size_t span =
            old_seg.candidates_size() > 0
                ? std::max<size_t>(
                      1,
                      old_seg.candidate(0).effective_converted_segment_count())
                : 1;
        Segment* copy = full_active_segments.add_segment();
        *copy = old_seg;
        copy->set_segment_type(Segment::HISTORY);
        if (span > 1 && copy->candidates_size() > 0 &&
            !copy->candidate(0).key.empty()) {
          copy->set_key(copy->candidate(0).key);
          copy->mutable_candidate(0)->converted_segment_count = 1;
        }
        i += std::min(span, live_conversion_frozen_segments_.size() - i);
      }
      full_active_segments.set_preceding_text(segments_.preceding_text());

      ConversionRequest::Options full_active_opts;
      full_active_opts.enable_user_history_for_conversion =
          preferences.use_history;
      full_active_opts.composer_key_selection =
          ConversionRequest::CONVERSION_KEY;
      full_active_opts.request_type = ConversionRequest::CONVERSION;
      full_active_opts.base_preedit_offset =
          Util::CharsLen(live_conversion_frozen_key_);
      full_active_opts.skip_zenzai_rewriter = true;
      full_active_opts.force_live_typo_mode = true;
      const ConversionRequest full_active_request =
          ConversionRequestBuilder()
              .SetComposer(*post_step_composer)
              .SetRequestView(*request_)
              .SetContextView(effective_context)
              .SetConfigView(*config_)
              .SetOptions(std::move(full_active_opts))
              .SetKey(active_conv_key)
              .Build();

      const bool full_active_ok =
          !active_conv_key.empty() &&
          converter_->StartConversion(full_active_request,
                                      &full_active_segments) &&
          full_active_segments.conversion_segments_size() > 0;
      std::string full_active_key;
      if (full_active_ok) {
        for (const Segment& seg : full_active_segments.conversion_segments()) {
          full_active_key.append(seg.key());
        }
      }

      if (full_active_ok && full_active_key == active_conv_key &&
          full_active_segments.conversion_segments_size() >= 2) {
        const size_t k = CalculateFrontHalfSegmentsCount(full_active_segments);
        if (k > 0 && k < full_active_segments.conversion_segments_size()) {
          size_t newly_frozen_chars = 0;
          for (size_t i = 0; i < k; ++i) {
            Segment frozen_seg = full_active_segments.conversion_segment(i);
            newly_frozen_chars += frozen_seg.key_len();
            live_conversion_frozen_key_.append(frozen_seg.key());
            live_conversion_frozen_segments_.push_back(std::move(frozen_seg));
          }
          live_conversion_frozen_flagged_.resize(
              live_conversion_frozen_segments_.size(), false);

          // Keep the back-half live conversion display untouched whenever the
          // chosen freeze boundary aligns with an existing live segment edge.
          size_t live_prefix_segs = 0;
          size_t live_cum_chars = 0;
          bool aligns_with_live = false;
          for (size_t i = 0; i < segments_.conversion_segments_size(); ++i) {
            live_cum_chars += segments_.conversion_segment(i).key_len();
            if (live_cum_chars == newly_frozen_chars) {
              live_prefix_segs = i + 1;
              aligns_with_live = true;
              break;
            }
            if (live_cum_chars > newly_frozen_chars) {
              break;
            }
          }

          if (aligns_with_live &&
              live_prefix_segs < segments_.conversion_segments_size()) {
            segments_.erase_segments(segments_.history_segments_size(),
                                     live_prefix_segs);
          } else {
            // Freeze boundary repaired a mid-word split in live segments:
            // re-run lightweight live conversion on the remaining suffix so
            // back-half display stays consistent with the next live keystroke.
            std::string remaining_key;
            for (size_t i = k;
                 i < full_active_segments.conversion_segments_size(); ++i) {
              remaining_key.append(
                  full_active_segments.conversion_segment(i).key());
            }
            bool remaining_live_ok = false;
            Segments remaining_live_segments;
            if (!remaining_key.empty()) {
              for (const Segment& hseg : segments_.history_segments()) {
                Segment* copy = remaining_live_segments.add_segment();
                *copy = hseg;
              }
              remaining_live_segments.set_preceding_text(
                  segments_.preceding_text());
              ConversionRequest::Options rem_live_opts = base_live_options;
              rem_live_opts.base_preedit_offset =
                  Util::CharsLen(live_conversion_frozen_key_);
              const ConversionRequest rem_live_req =
                  ConversionRequestBuilder()
                      .SetComposer(*post_step_composer)
                      .SetRequestView(*request_)
                      .SetContextView(effective_context)
                      .SetConfigView(*config_)
                      .SetOptions(std::move(rem_live_opts))
                      .SetKey(remaining_key)
                      .Build();
              if (converter_->StartConversion(rem_live_req,
                                              &remaining_live_segments) &&
                  remaining_live_segments.conversion_segments_size() > 0) {
                std::string rem_actual_key;
                for (const Segment& s :
                     remaining_live_segments.conversion_segments()) {
                  rem_actual_key.append(s.key());
                }
                remaining_live_ok = (rem_actual_key == remaining_key);
              }
            }
            segments_.clear_conversion_segments();
            if (remaining_live_ok) {
              for (const Segment& s :
                   remaining_live_segments.conversion_segments()) {
                Segment* copy = segments_.add_segment();
                *copy = s;
              }
            } else {
              for (size_t i = k;
                   i < full_active_segments.conversion_segments_size(); ++i) {
                Segment* copy = segments_.add_segment();
                *copy = full_active_segments.conversion_segment(i);
              }
            }
          }
          froze_new_segments = true;
          froze_from_full_active = true;
        }
      } else {
        const size_t k = CalculateFrontHalfSegmentsCount(segments_);
        if (k > 0 && k < segments_.conversion_segments_size()) {
          std::string fallback_newly_frozen_key;
          for (size_t i = 0; i < k; ++i) {
            fallback_newly_frozen_key.append(
                segments_.conversion_segment(i).key());
          }
          if (full_active_ok && full_active_key == fallback_newly_frozen_key) {
            for (const Segment& seg :
                 full_active_segments.conversion_segments()) {
              live_conversion_frozen_key_.append(seg.key());
              live_conversion_frozen_segments_.push_back(seg);
            }
            froze_from_full_active = true;
          } else {
            for (size_t i = 0; i < k; ++i) {
              Segment frozen_seg = segments_.conversion_segment(i);
              live_conversion_frozen_key_.append(frozen_seg.key());
              live_conversion_frozen_segments_.push_back(std::move(frozen_seg));
            }
          }
          live_conversion_frozen_flagged_.resize(
              live_conversion_frozen_segments_.size(), false);
          segments_.erase_segments(segments_.history_segments_size(), k);
          froze_new_segments = true;
        }
      }

      if (froze_new_segments && !step_split_offsets.empty()) {
        const size_t frozen_preedit_chars =
            Util::CharsLen(live_conversion_frozen_key_);
        size_t frozen_raw_end = 0;
        for (const composer::ChunkSpan& span :
             post_step_composer->GetChunkSpans()) {
          if (span.preedit_len > 0 &&
              span.preedit_start + span.preedit_len <= frozen_preedit_chars) {
            frozen_raw_end =
                std::max(frozen_raw_end, span.raw_start + span.raw_len);
          }
        }
        AppendSortedUniqueOffsets(&live_conversion_frozen_split_offsets_,
                                  step_split_offsets, frozen_raw_end);
      }
    }

    segment_index_ = 0;
    state_ = SUGGESTION;
    live_conversion_active_ = true;
    live_conversion_presented_ = true;
    live_conversion_key_ = pred_key;
    live_conversion_tail_ = std::move(tail);
    UpdateCandidateList();
    candidate_list_visible_ = false;
    InitializeSelectedCandidateIndices();

    const size_t current_pred_chars = Util::CharsLen(live_conversion_key_);
    const size_t min_zenzai_confirm_chars =
        static_cast<size_t>((std::max(threshold, 0) + 1) / 2);

    // Immediately verify newly frozen segments with Zenzai (both when
    // auto-commit is disabled—to highlight/replace immediately upon prefix
    // freezing—and when auto-commit is enabled—to gate next-keystroke commit).
    if (froze_new_segments) {
      bool has_newly_zenzai_flagged = false;
      const bool has_newly_flagged = ReviewNewlyFrozenLiveSegments(
          *effective_composer, effective_context, &root_cfg,
          /*composer_already_split=*/step_split_offsets.empty(),
          /*already_full_converted=*/froze_from_full_active,
          &has_newly_zenzai_flagged);
      if (has_newly_zenzai_flagged) {
        live_conversion_zenzai_alert_origin_chars_ = current_pred_chars;
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = false;
      } else if (has_newly_flagged) {
        // Pure typo warning keeps the existing immediate pause behavior.
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = false;
      } else if (!auto_commit_enabled) {
        live_conversion_zenzai_alert_origin_chars_.reset();
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = false;
      } else if (live_conversion_zenzai_alert_origin_chars_.has_value() &&
                 current_pred_chars <
                     *live_conversion_zenzai_alert_origin_chars_ +
                         min_zenzai_confirm_chars) {
        live_conversion_auto_commit_deferred_ = true;
        auto_commit_pending_ = false;
      } else {
        live_conversion_zenzai_alert_origin_chars_.reset();
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = true;
      }
    } else if (live_conversion_auto_commit_deferred_) {
      if (!auto_commit_enabled) {
        live_conversion_zenzai_alert_origin_chars_.reset();
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = false;
      } else if (!live_conversion_zenzai_alert_origin_chars_.has_value() ||
                 current_pred_chars >=
                     *live_conversion_zenzai_alert_origin_chars_ +
                         min_zenzai_confirm_chars) {
        live_conversion_zenzai_alert_origin_chars_.reset();
        live_conversion_auto_commit_deferred_ = false;
        auto_commit_pending_ = true;
      }
    }
    return true;
  }

  // Initialize the conversion request and segments for suggestion.
  ConversionRequest::Options options;
  options.enable_user_history_for_conversion = preferences.use_history;
  segments_.clear_conversion_segments();

  const size_t cursor = composer.GetCursor();

  // We have four (2x2) conditions for
  // (use_prediction_candidate, use_partial_composition):
  // - (false, false): Original suggestion behavior on desktop.
  // - (false, true): Never happens.
  // - (true, false): Mobile suggestion with richer candidates through
  //                  prediction API.
  // - (true, true): Mobile suggestion with richer candidates through
  //                  prediction API, using partial composition text.
  const bool use_prediction_candidate = request_->mixed_conversion();
  const bool use_partial_composition =
      (cursor != composer.GetLength() && cursor != 0 &&
       request_->mixed_conversion());

  // Setup request based on the above two flags.
  options.use_actual_converter_for_realtime_conversion = true;
  if (use_partial_composition) {
    // Auto partial suggestion should be activated only when we use all the
    // composition.
    // Note: For now, use_partial_composition is only for mobile typing.
    SetRequestType(ConversionRequest::PARTIAL_PREDICTION, options);
  } else {
    options.create_partial_candidates = request_->auto_partial_suggestion();
    if (use_prediction_candidate) {
      SetRequestType(ConversionRequest::PREDICTION, options);
    } else {
      SetRequestType(ConversionRequest::SUGGESTION, options);
    }
  }

  DCHECK(config_);
  const ConversionRequest conversion_request =
      ConversionRequestBuilder()
          .SetComposer(composer)
          .SetRequestView(*request_)
          .SetContextView(context)
          .SetConfigView(*config_)
          .SetOptions(std::move(options))
          .Build();

  // Start actual suggestion/prediction.
  bool result = converter_->StartPrediction(conversion_request, &segments_);
  if (!result) {
    MOZC_VLOG(1)
        << "Start(Partial?)(Suggestion|Prediction)ForRequest() returns no "
           "suggestions.";
    // Clear segments and keep the context
    converter_->CancelConversion(&segments_);
    return false;
  }

  // Fill incognito candidates if required.
  // The candidates are always from suggestion API
  // as richer results are not needed.
  if (request_->fill_incognito_candidate_words()) {
    ConversionRequest::Options incognito_options = conversion_request.options();
    incognito_options.enable_user_history_for_conversion = false;
    incognito_options.request_type = use_partial_composition
                                         ? ConversionRequest::PARTIAL_SUGGESTION
                                         : ConversionRequest::SUGGESTION;
    incognito_options.incognito_mode = true;
    const ConversionRequest incognito_conversion_request =
        ConversionRequestBuilder()
            .SetConversionRequestView(conversion_request)
            .SetConfigView(*config_)
            .SetOptions(std::move(incognito_options))
            .Build();
    incognito_segments_.Clear();
    result = converter_->StartPrediction(incognito_conversion_request,
                                         &incognito_segments_);
    if (!result) {
      MOZC_VLOG(1)
          << "Start(Partial?)SuggestionForRequest() for incognito request "
             "returned no suggestions.";
      // TODO(noriyukit): Check if fall through here is ok.
    }
  }
  DCHECK_EQ(segments_.conversion_segments_size(), 1);

  // Copy current suggestions so that we can merge
  // prediction/suggestions later
  previous_suggestions_ = segments_.conversion_segment(0);

  // Overwrite the request type to SUGGESTION.
  // Without this logic, a candidate gets focused that is unexpected behavior.
  request_type_ = ConversionRequest::SUGGESTION;

  // TODO(komatsu): the next line can be deleted.
  segment_index_ = 0;
  state_ = SUGGESTION;
  UpdateCandidateList();
  candidate_list_visible_ = true;
  InitializeSelectedCandidateIndices();
  return true;
}

bool EngineConverter::IsEmptySegment(const Segment& segment) const {
  return ((segment.candidates_size() == 0) &&
          (segment.meta_candidates_size() == 0));
}

bool EngineConverter::Predict(const composer::Composer& composer,
                              const commands::Context& context,
                              const ConversionPreferences& preferences) {
  // TODO(komatsu): DCHECK should be
  // DCHECK(CheckState(COMPOSITION | SUGGESTION | PREDICTION));
  DCHECK(CheckState(COMPOSITION | SUGGESTION | CONVERSION | PREDICTION));
  UpdateLastContext(context, /*preserve_preceding_text=*/true);
  ResetResult();
  live_conversion_active_ = false;
  live_conversion_key_.clear();
  live_conversion_tail_.clear();
  live_conversion_frozen_segments_.clear();
  live_conversion_frozen_flagged_.clear();
  live_conversion_frozen_alert_diffs_.clear();
  live_conversion_last_review_toggles_.clear();
  live_conversion_reviewed_count_ = 0;
  live_conversion_frozen_key_.clear();
  live_conversion_frozen_split_offsets_.clear();
  live_conversion_zenzai_alert_origin_chars_.reset();
  live_conversion_auto_commit_deferred_ = false;
  auto_commit_pending_ = false;
  live_conversion_presented_ = false;
  conversion_segment_resized_ = false;
  pending_separated_raw_offsets_.clear();

  // Initialize the segments and conversion_request for prediction
  ConversionRequest::Options options;
  options.enable_user_history_for_conversion = preferences.use_history;
  DCHECK(request_);
  DCHECK(config_);
  SetRequestType(ConversionRequest::PREDICTION, options);
  options.use_actual_converter_for_realtime_conversion = true;
  const ConversionRequest conversion_request =
      ConversionRequestBuilder()
          .SetComposer(composer)
          .SetRequestView(*request_)
          .SetContextView(context)
          .SetConfigView(*config_)
          .SetOptions(std::move(options))
          .Build();

  const bool predict_first =
      !CheckState(PREDICTION) && IsEmptySegment(previous_suggestions_);

  const bool predict_expand =
      (CheckState(PREDICTION) && !IsEmptySegment(previous_suggestions_) &&
       candidate_list_.size() > 0 && candidate_list_.focused() &&
       candidate_list_.focused_index() == candidate_list_.last_index());

  segments_.clear_conversion_segments();

  if (predict_expand || predict_first) {
    const bool result = converter_->StartPredictionWithPreviousSuggestion(
        conversion_request, previous_suggestions_, &segments_);
    if (!result && predict_first) {
      // Returns false if we failed at the first prediction.
      // If predict_expand is true, it means we have prevous_suggestions_.
      // So we can use it as the result of this prediction.
      ResetState();
      return false;
    }
  } else {
    converter_->PrependCandidates(conversion_request, previous_suggestions_,
                                  &segments_);
  }

  segment_index_ = 0;
  state_ = PREDICTION;
  UpdateCandidateList();
  candidate_list_visible_ = true;
  InitializeSelectedCandidateIndices();
  return true;
}

void EngineConverter::MaybeExpandPrediction(
    const composer::Composer& composer) {
  DCHECK(CheckState(PREDICTION | CONVERSION));

  // Expand the current suggestions and fill with Prediction results.
  if (!CheckState(PREDICTION) || IsEmptySegment(previous_suggestions_) ||
      !candidate_list_.focused() ||
      candidate_list_.focused_index() != candidate_list_.last_index()) {
    return;
  }

  DCHECK(CheckState(PREDICTION));
  ResetResult();

  const size_t previous_index = candidate_list_.focused_index();
  if (!Predict(composer, last_context_, conversion_preferences_)) {
    return;
  }

  DCHECK_LT(previous_index, candidate_list_.size());
  candidate_list_.MoveToId(candidate_list_.candidate(previous_index).id());
  UpdateSelectedCandidateIndex();
}

void EngineConverter::Cancel() {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  ResetResult();

  // Clear segments and keep the context
  converter_->CancelConversion(&segments_);
  ResetState();
}

void EngineConverter::Reset() {
  DCHECK(CheckState(COMPOSITION | SUGGESTION | PREDICTION | CONVERSION));

  // Even if composition mode, call ResetConversion
  // in order to clear history segments.
  converter_->ResetConversion(&segments_);
  last_context_.Clear();
  live_session_preceding_text_.clear();

  if (CheckState(COMPOSITION)) {
    ResetState();
    return;
  }

  ResetResult();
  // Reset segments (and its internal context)
  ResetState();
}

void EngineConverter::Commit(const composer::Composer& composer,
                             const commands::Context& context) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  if (!UpdateResult(0, segments_.conversion_segments_size(), context, nullptr)) {
    Cancel();
    ResetState();
    return;
  }

  const bool stats_enabled =
      config::GruConfigManager::IsConversionStatsEnabled(true);
  size_t total_segs = 0;
  size_t top1_segs = 0;
  if (stats_enabled) {
    for (size_t i = 0; i < segments_.conversion_segments_size();
         i += GetSegmentSpan(i)) {
      total_segs += 1;
      const int cand_idx = GetCandidateIndexForConverter(i);
      const Segment& seg = segments_.conversion_segment(i);
      const bool is_reranked =
          seg.candidates_size() > 0 &&
          (seg.candidate(0).attributes & converter::Attribute::RERANKED) != 0;
      if (cand_idx == 0 && !is_reranked) {
        top1_segs += 1;
      }
    }
  }

  for (size_t i = 0; i < segments_.conversion_segments_size();
       i += GetSegmentSpan(i)) {
    const int cand_idx = GetCandidateIndexForConverter(i);
    if (!converter_->CommitSegmentValue(&segments_, i, cand_idx)) {
      LOG(WARNING) << "Failed to commit segment " << i;
    }
  }
  CommitSegmentsSize(state_, context);
  DCHECK(request_);
  DCHECK(config_);
  const ConversionRequest conversion_request = ConversionRequestBuilder()
                                                   .SetComposer(composer)
                                                   .SetRequestView(*request_)
                                                   .SetContextView(context)
                                                   .SetConfigView(*config_)
                                                   .Build();

  converter_->FinishConversion(conversion_request, &segments_);
  if (stats_enabled) {
    const bool is_top1_commit =
        (total_segs > 0 && top1_segs == total_segs &&
         !conversion_segment_resized_);
    const size_t total_chars = Util::CharsLen(result_.value());
    const std::string stats_path =
        config::GruConfigManager::GetConversionStatsPath();
    config::ConversionStatsManager::RecordSpaceConversionCommit(
        total_segs, top1_segs, is_top1_commit, conversion_segment_resized_,
        total_chars, result_.key(), result_.value(), stats_path);
  }
  conversion_segment_resized_ = false;
  live_conversion_presented_ = false;
  AppendToSessionPrecedingText(result_.value());
  ResetState();
}

void EngineConverter::CommitContext(const composer::Composer& composer,
                                    const commands::Context& context) {
  const ConversionRequest conversion_request = ConversionRequestBuilder()
                                                   .SetComposer(composer)
                                                   .SetRequestView(*request_)
                                                   .SetContextView(context)
                                                   .SetConfigView(*config_)
                                                   .Build();
  converter_->CommitContext(conversion_request);
}

bool EngineConverter::CommitSuggestionInternal(
    const composer::Composer& composer, const commands::Context& context,
    size_t* consumed_key_size) {
  DCHECK(consumed_key_size);
  DCHECK(CheckState(SUGGESTION));
  if (live_conversion_active_) {
    CommitPreedit(composer, context);
    *consumed_key_size = kConsumedAllCharacters;
    return true;
  }
  ResetResult();
  const std::string preedit = composer.GetStringForPreedit();

  if (!UpdateResult(0, segments_.conversion_segments_size(), context,
                    consumed_key_size)) {
    // Do not need to call Cancel like Commit because the current
    // state is SUGGESTION.
    ResetState();
    return false;
  }

  const size_t preedit_length = Util::CharsLen(preedit);

  // TODO(horo): When we will support hardware keyboard and introduce
  // shift+enter keymap in Android, this if condition may be insufficient.
  if (request_->zero_query_suggestion() &&
      *consumed_key_size < composer.GetLength()) {
    // A candidate was chosen from partial suggestion.
    if (!converter_->CommitPartialSuggestionSegmentValue(
            &segments_, 0, GetCandidateIndexForConverter(0),
            Util::Utf8SubString(preedit, 0, *consumed_key_size),
            Util::Utf8SubString(preedit, *consumed_key_size,
                                preedit_length - *consumed_key_size))) {
      LOG(WARNING) << "CommitPartialSuggestionSegmentValue failed";
      return false;
    }
    CommitSegmentsSize(EngineConverterInterface::SUGGESTION, context);
    InitializeSelectedCandidateIndices();
    // One or more segments must exist because new segment is inserted
    // just after the committed segment.
    DCHECK_GT(segments_.conversion_segments_size(), 0);
  } else {
    // Not partial suggestion so let's reset the state.
    if (!converter_->CommitSegmentValue(&segments_, 0,
                                        GetCandidateIndexForConverter(0))) {
      LOG(WARNING) << "CommitSegmentValue failed";
      return false;
    }
    CommitSegmentsSize(EngineConverterInterface::SUGGESTION, context);
    DCHECK(config_);
    const ConversionRequest conversion_request = ConversionRequestBuilder()
                                                     .SetComposer(composer)
                                                     .SetRequestView(*request_)
                                                     .SetContextView(context)
                                                     .SetConfigView(*config_)
                                                     .Build();
    converter_->FinishConversion(conversion_request, &segments_);
    DCHECK_EQ(0, segments_.conversion_segments_size());
    ResetState();
  }
  AppendToSessionPrecedingText(result_.value());
  return true;
}

bool EngineConverter::CommitSuggestionByIndex(
    const size_t index, const composer::Composer& composer,
    const commands::Context& context, size_t* consumed_key_size) {
  DCHECK(CheckState(SUGGESTION));
  if (index >= candidate_list_.size()) {
    LOG(ERROR) << "index is out of the range: " << index;
    return false;
  }
  candidate_list_.MoveToPageIndex(index);
  UpdateSelectedCandidateIndex();
  return CommitSuggestionInternal(composer, context, consumed_key_size);
}

bool EngineConverter::CommitSuggestionById(const int id,
                                           const composer::Composer& composer,
                                           const commands::Context& context,
                                           size_t* consumed_key_size) {
  DCHECK(CheckState(SUGGESTION));
  if (!candidate_list_.MoveToId(id)) {
    // Don't use CandidateMoveToId() method, which overwrites candidates.
    // This is harmful for EXPAND_SUGGESTION session command.
    LOG(ERROR) << "No id found";
    return false;
  }
  UpdateSelectedCandidateIndex();
  return CommitSuggestionInternal(composer, context, consumed_key_size);
}

void EngineConverter::CommitHeadToFocusedSegments(
    const composer::Composer& composer, const commands::Context& context,
    size_t* consumed_key_size) {
  CommitSegmentsInternal(composer, context,
                         segment_index_ + GetSegmentSpan(segment_index_),
                         consumed_key_size);
}

void EngineConverter::CommitFirstSegment(const composer::Composer& composer,
                                         const commands::Context& context,
                                         size_t* consumed_key_size) {
  CommitSegmentsInternal(composer, context, GetSegmentSpan(0),
                         consumed_key_size);
}

void EngineConverter::CommitSegmentsInternal(const composer::Composer& composer,
                                             const commands::Context& context,
                                             size_t segments_to_commit,
                                             size_t* consumed_key_size) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  DCHECK(segments_.conversion_segments_size() >= segments_to_commit);
  ResetResult();
  candidate_list_visible_ = false;
  *consumed_key_size = 0;

  // If the selected candidate on the first segment covers all conversion
  // segments (e.g. full-sentence candidate), commit the entire conversion
  // rather than partially committing only the first segment.
  if (IsFullSentenceCandidateSelected()) {
    Commit(composer, context);
    return;
  }

  // If commit all segments, just call Commit.
  if (segments_.conversion_segments_size() <= segments_to_commit) {
    Commit(composer, context);
    return;
  }

  // Store the first conversion segment to the result.
  if (!UpdateResult(0, segments_to_commit, context, nullptr)) {
    // If the selected candidate of the first segment has the command
    // attribute, Cancel is performed instead of Commit.
    Cancel();
    ResetState();
    return;
  }

  for (size_t i = 0; i < segments_to_commit; ++i) {
    // Accumulate the size of i-th segment's key.
    // The caller will remove corresponding characters from the composer.
    *consumed_key_size += segments_.conversion_segment(i).key_len();
  }

  std::vector<size_t> candidate_ids;
  for (size_t i = 0; i < segments_to_commit; i += GetSegmentSpan(i)) {
    // Collect candidate's id for each logical segment.
    candidate_ids.push_back(GetCandidateIndexForConverter(i));
  }
  if (!converter_->CommitSegments(&segments_, candidate_ids)) {
    LOG(WARNING) << "CommitSegments failed";
  }

  // Commit the [0, segments_to_commit - 1] conversion segment.
  CommitSegmentsSize(segments_to_commit);
  AppendToSessionPrecedingText(result_.value());

  // Adjust the segment_index, since the [0, segment_to_commit - 1] segments
  // disappeared.
  // Note that segment_index_ is unsigned.
  segment_index_ = segment_index_ > segments_to_commit
                       ? segment_index_ - segments_to_commit
                       : 0;
  UpdateCandidateList();
}

void EngineConverter::CommitPreedit(const composer::Composer& composer,
                                    const commands::Context& context) {
  if (live_conversion_active_) {
    std::optional<composer::Composer> effective_composer_storage;
    const composer::Composer* effective_composer = ApplyRawSplitOffsetsIfAny(
        composer, live_conversion_frozen_split_offsets_,
        &effective_composer_storage);
    const std::string conv_key = effective_composer->GetQueryForConversion();
    commands::Context effective_context_storage;
    const commands::Context& effective_context =
        ResolveContextWithPrecedingText(context, &effective_context_storage);
    // If a trailing 'n' was resolved to 'ん' by GetQueryForConversion()
    // (e.g. "kan" -> pred_key="か", conv_key="かん"), re-run conversion with
    // the full conversion key before committing.
    if (conv_key != live_conversion_key_ && conv_key.ends_with("ん")) {
      bool can_reconvert = true;
      std::string active_conv_key = conv_key;
      if (!live_conversion_frozen_key_.empty()) {
        if (conv_key.starts_with(live_conversion_frozen_key_)) {
          active_conv_key = conv_key.substr(live_conversion_frozen_key_.size());
        } else {
          can_reconvert = false;
        }
      }
      if (can_reconvert && !active_conv_key.empty()) {
        ConversionRequest::Options live_options;
        live_options.enable_user_history_for_conversion =
            conversion_preferences_.use_history;
        live_options.base_preedit_offset =
            Util::CharsLen(live_conversion_frozen_key_);
        live_options.force_live_typo_mode = true;
        SetRequestType(ConversionRequest::CONVERSION, live_options);
        const ConversionRequest::Options base_live_options = live_options;
        Segments tmp_segments;
        tmp_segments.set_max_history_segments_size(
            segments_.max_history_segments_size());
        for (const Segment& hseg : segments_.history_segments()) {
          *tmp_segments.add_segment() = hseg;
        }
        tmp_segments.set_preceding_text(segments_.preceding_text());
        const ConversionRequest live_request =
            ConversionRequestBuilder()
                .SetComposer(*effective_composer)
                .SetRequestView(*request_)
                .SetContextView(effective_context)
                .SetConfigView(*config_)
                .SetOptions(std::move(live_options))
                .SetKey(active_conv_key)
                .Build();
        if (converter_->StartConversion(live_request, &tmp_segments) &&
            tmp_segments.conversion_segments_size() > 0) {
          segments_ = std::move(tmp_segments);
          std::string sep_conv_key;
          if (TryCrossBoundaryEnglishFallback(
                  *effective_composer, effective_context, live_request,
                  base_live_options, /*is_live=*/false,
                  /*excluded_hiragana_chars=*/0, &sep_conv_key,
                  /*out_tail=*/nullptr, /*out_split_offsets=*/nullptr) &&
              !sep_conv_key.empty()) {
            live_conversion_key_ = std::move(sep_conv_key);
          } else {
            live_conversion_key_ = conv_key;
          }
          live_conversion_tail_.clear();
          segment_index_ = 0;
          UpdateCandidateList();
          InitializeSelectedCandidateIndices();
        }
      }
    }

    if (segments_.conversion_segments_size() > 0 ||
        !live_conversion_frozen_segments_.empty()) {
      const std::string tail =
          TextNormalizer::NormalizeText(live_conversion_tail_);
      state_ = CONVERSION;
      ResetResult();

      std::string frozen_key;
      std::string frozen_val;
      size_t logical_frozen_segs = 0;
      for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
        const Segment& seg = live_conversion_frozen_segments_[i];
        if (seg.candidates_size() > 0) {
          const converter::Candidate& cand = seg.candidate(0);
          const size_t span = std::max<size_t>(
              1, cand.effective_converted_segment_count());
          if (!cand.value.empty()) {
            frozen_key +=
                (span > 1 && !cand.key.empty()) ? cand.key : std::string(seg.key());
            frozen_val += cand.value;
          }
          ++logical_frozen_segs;
          i += std::min(span, live_conversion_frozen_segments_.size() - i);
        } else {
          ++i;
        }
      }

      if (segments_.conversion_segments_size() > 0) {
        if (!UpdateResult(0, segments_.conversion_segments_size(), context, nullptr)) {
          Cancel();
          ResetState();
          return;
        }
      }

      if (!frozen_val.empty()) {
        result_.set_type(commands::Result::STRING);
        result_.set_key(frozen_key + result_.key());
        result_.set_value(frozen_val + result_.value());
      }

      if (!tail.empty()) {
        if (!result_.has_type()) {
          result_.set_type(commands::Result::STRING);
        }
        result_.mutable_key()->append(tail);
        result_.mutable_value()->append(tail);
        commands::ResultToken* token = result_.add_tokens();
        token->set_key(tail);
        token->set_value(tail);
      }
      output::FillCursorOffsetResult(CalculateCursorOffset(result_.value()),
                                     &result_);

      Segments commit_frozen;
      if (logical_frozen_segs > 0) {
        for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
          const Segment& seg = live_conversion_frozen_segments_[i];
          if (seg.candidates_size() == 0) {
            ++i;
            continue;
          }
          const size_t span = std::max<size_t>(
              1, seg.candidate(0).effective_converted_segment_count());
          const size_t span_end =
              std::min(i + span, live_conversion_frozen_segments_.size());
          for (size_t k = i; k < span_end; ++k) {
            Segment* s = commit_frozen.add_segment();
            *s = live_conversion_frozen_segments_[k];
            if (s->segment_type() == Segment::HISTORY ||
                s->segment_type() == Segment::SUBMITTED) {
              s->set_segment_type(Segment::FIXED_VALUE);
            }
          }
          i = span_end;
        }
        std::vector<size_t> cand_ids(logical_frozen_segs, 0);
        converter_->CommitSegments(&commit_frozen, cand_ids);
      }

      size_t active_logical_segs = 0;
      for (size_t i = 0; i < segments_.conversion_segments_size();
           i += GetSegmentSpan(i)) {
        const int cand_idx = GetCandidateIndexForConverter(i);
        if (!converter_->CommitSegmentValue(&segments_, i, cand_idx)) {
          LOG(WARNING) << "Failed to commit segment " << i;
        }
        ++active_logical_segs;
      }
      CommitSegmentsSize(state_, context);
      if (commit_frozen.segments_size() > 0) {
        const size_t insert_at = segments_.history_segments_size();
        for (size_t i = 0; i < commit_frozen.segments_size(); ++i) {
          Segment* s = segments_.insert_segment(insert_at + i);
          *s = commit_frozen.segment(i);
        }
      }
      ConversionRequest::Options finish_options;
      if (!tail.empty()) {
        finish_options.composer_key_selection =
            ConversionRequest::PREDICTION_KEY;
      }
      SetRequestType(ConversionRequest::CONVERSION, finish_options);
      const ConversionRequest conversion_request =
          ConversionRequestBuilder()
              .SetComposer(*effective_composer)
              .SetRequestView(*request_)
              .SetContextView(effective_context)
              .SetConfigView(*config_)
              .SetOptions(std::move(finish_options))
              .Build();
      const size_t total_segs = active_logical_segs + logical_frozen_segs;
      converter_->FinishConversion(conversion_request, &segments_);
      if (config::GruConfigManager::IsConversionStatsEnabled(true)) {
        const size_t total_chars = Util::CharsLen(result_.value());
        const std::string stats_path =
            config::GruConfigManager::GetConversionStatsPath();
        config::ConversionStatsManager::RecordLiveConversionCommit(
            total_segs, total_chars, result_.key(), result_.value(),
            stats_path);
      }
      live_conversion_presented_ = false;
      AppendToSessionPrecedingText(result_.value());
      ResetState();
      return;
    }
  }

  const std::string key = composer.GetQueryForConversion();
  const std::string preedit = composer.GetStringForSubmission();
  std::string normalized_preedit = TextNormalizer::NormalizeText(preedit);
  output::FillPreeditResult(preedit, &result_);

  // Add ResultToken
  commands::ResultToken* token = result_.add_tokens();
  token->set_key(preedit);
  token->set_value(preedit);

  // Cursor offset needs to be calculated based on normalized text.
  output::FillCursorOffsetResult(CalculateCursorOffset(normalized_preedit),
                                 &result_);
  segments_.InitForCommit(key, normalized_preedit);
  CommitSegmentsSize(EngineConverterInterface::COMPOSITION, context);
  DCHECK(request_);
  DCHECK(config_);
  // the request mode is CONVERSION, as the user experience
  // is similar to conversion. UserHistoryPredictor distinguishes
  // CONVERSION from SUGGESTION now.
  ConversionRequest::Options options;
  SetRequestType(ConversionRequest::CONVERSION, options);
  const ConversionRequest conversion_request =
      ConversionRequestBuilder()
          .SetComposer(composer)
          .SetRequestView(*request_)
          .SetContextView(context)
          .SetConfigView(*config_)
          .SetOptions(std::move(options))
          .Build();
  converter_->FinishConversion(conversion_request, &segments_);
  live_conversion_presented_ = false;
  AppendToSessionPrecedingText(result_.value());
  ResetState();
}

void EngineConverter::CommitHead(size_t count,
                                 const composer::Composer& composer,
                                 size_t* consumed_key_size) {
  std::string preedit = composer.GetStringForSubmission();
  if (count > preedit.length()) {
    *consumed_key_size = preedit.length();
  } else {
    *consumed_key_size = count;
  }
  Util::Utf8SubString(preedit, 0, *consumed_key_size, &preedit);
  const std::string composition = TextNormalizer::NormalizeText(preedit);
  output::FillPreeditResult(composition, &result_);
  output::FillCursorOffsetResult(CalculateCursorOffset(composition), &result_);
}

void EngineConverter::Revert() {
  converter_->RevertConversion(&segments_);
  live_session_preceding_text_.clear();
  last_context_.clear_preceding_text();
}

bool EngineConverter::DeleteCandidateFromHistory(std::optional<int> id) {
  if (id == std::nullopt) {
    if (!candidate_list_.focused()) {
      return false;
    }
    const Candidate& cand = candidate_list_.focused_candidate();
    id = cand.id();
  } else {
    if (segment_index_ >= segments_.conversion_segments_size()) {
      return false;
    }
    const Segment& segment = segments_.conversion_segment(segment_index_);
    if (!segment.is_valid_index(*id)) {
      return false;
    }
  }
  DCHECK(id.has_value());
  return converter_->DeleteCandidateFromHistory(
      segments_, segments_.history_segments_size() + segment_index_, *id);
}

void EngineConverter::SegmentFocusInternal(size_t index) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  candidate_list_visible_ = false;
  if (CheckState(PREDICTION)) {
    return;  // Do nothing.
  }
  ResetResult();

  if (segment_index_ == index) {
    return;
  }

  SegmentFix();
  segment_index_ = index;
  UpdateCandidateList();
}

void EngineConverter::SegmentFocusRight() {
  DCHECK_LT(segment_index_, segments_.conversion_segments_size());
  const size_t span =
      GetSelectedCandidate(segment_index_).effective_converted_segment_count();
  if (segment_index_ + span >= segments_.conversion_segments_size()) {
    // If the next segment position reaches or exceeds the tail of the
    // segments, focus on the head.
    SegmentFocusLeftEdge();
  } else {
    SegmentFocusInternal(segment_index_ + span);
  }
}

void EngineConverter::SegmentFocusLast() {
  const size_t conv_count = segments_.conversion_segments_size();
  if (conv_count == 0) {
    return;
  }
  size_t last_head = 0;
  for (size_t i = 0; i < conv_count;) {
    last_head = i;
    const size_t step = std::max<size_t>(1, GetSegmentSpan(i));
    if (i + step >= conv_count) {
      break;
    }
    i += step;
  }
  SegmentFocusInternal(last_head);
}

void EngineConverter::SegmentFocusLeft() {
  if (segment_index_ <= 0) {
    // If |segment_index_| is at the head of the segments,
    // focus on the tail.
    SegmentFocusLast();
  } else {
    // With multi-segment candidates, the previous segment's start index is not
    // necessarily `segment_index_ - 1`. Traverse from the beginning using
    // segment spans to find the start index of the segment immediately
    // preceding `segment_index_`.
    size_t prev = 0;
    for (size_t i = 0; i < segment_index_; i += GetSegmentSpan(i)) {
      prev = i;
    }
    SegmentFocusInternal(prev);
  }
}

void EngineConverter::SegmentFocusLeftEdge() { SegmentFocusInternal(0); }

void EngineConverter::ResizeSegmentWidth(const composer::Composer& composer,
                                         const commands::Context& context,
                                         int delta, bool is_step_resize) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  candidate_list_visible_ = false;
  if (CheckState(PREDICTION)) {
    return;  // Do nothing.
  }
  ResetResult();

  DCHECK(request_);
  DCHECK(config_);
  commands::Context effective_context_storage;
  const commands::Context& effective_context =
      ResolveContextWithPrecedingText(context, &effective_context_storage);
  ConversionRequest::Options resize_options;
  SetRequestType(ConversionRequest::CONVERSION, resize_options);
  resize_options.is_manual_segment_resize = true;
  const ConversionRequest conversion_request =
      ConversionRequestBuilder()
          .SetComposer(composer)
          .SetRequestView(*request_)
          .SetContextView(effective_context)
          .SetConfigView(*config_)
          .SetOptions(std::move(resize_options))
          .Build();
  const Segment& segment = segments_.conversion_segment(segment_index_);
  const converter::Candidate& candidate = GetSelectedCandidate(segment_index_);

  // For multi-segment candidates with step resize (+/-1), resize based on the
  // sum of original segment key lengths covered by the selected span rather
  // than `candidate.key` (whose length can differ from the original raw/kana
  // key when TYPING_CORRECTION altered character counts, e.g. "tw|ん|き" 4ch ->
  // "たんき" 3ch).
  size_t current_len = segment.key_len();
  if (is_step_resize && candidate.effective_converted_segment_count() > 1) {
    const size_t span_end = std::min(
        segment_index_ + candidate.effective_converted_segment_count(),
        segments_.conversion_segments_size());
    size_t span_key_len = 0;
    for (size_t k = segment_index_; k < span_end; ++k) {
      span_key_len += segments_.conversion_segment(k).key_len();
    }
    if (span_key_len > 0) {
      current_len = span_key_len;
    }
  }

  // target_len: The desired absolute key length after resizing (+/- delta).
  const int target_len = static_cast<int>(current_len) + delta;
  // offset_length: The relative offset from segment.key_len() passed to
  // ResizeSegment.
  const int offset_length = target_len - static_cast<int>(segment.key_len());

  if (target_len <= 0 || target_len > std::numeric_limits<uint8_t>::max() ||
      (offset_length == 0 && target_len == static_cast<int>(current_len))) {
    return;
  }

  // Snapshot and lock all segments preceding `segment_index_` so that
  // re-conversion triggered by ResizeSegment cannot re-segment or alter them.
  std::vector<Segment> saved_prefix_segments;
  std::vector<Segment::SegmentType> saved_prefix_types;
  if (segment_index_ > 0 &&
      segment_index_ <= segments_.conversion_segments_size()) {
    saved_prefix_segments.reserve(segment_index_);
    saved_prefix_types.reserve(segment_index_);
    for (size_t i = 0; i < segment_index_; ++i) {
      Segment* prev_seg = segments_.mutable_conversion_segment(i);
      saved_prefix_segments.push_back(*prev_seg);
      saved_prefix_types.push_back(prev_seg->segment_type());
      if (prev_seg->segment_type() == Segment::FREE ||
          prev_seg->segment_type() == Segment::FIXED_BOUNDARY) {
        prev_seg->set_segment_type(prev_seg->candidates_size() > 0
                                       ? Segment::FIXED_VALUE
                                       : Segment::FIXED_BOUNDARY);
      }
    }
  }

  const bool resized =
      (offset_length != 0)
          ? converter_->ResizeSegment(&segments_, conversion_request,
                                      segment_index_, offset_length)
          : converter_->ResizeSegments(&segments_, conversion_request,
                                       segment_index_,
                                       {static_cast<uint8_t>(target_len)});
  if (!resized) {
    for (size_t i = 0; i < saved_prefix_types.size(); ++i) {
      segments_.mutable_conversion_segment(i)->set_segment_type(
          saved_prefix_types[i]);
    }
    return;
  }
  if (is_step_resize) {
    conversion_segment_resized_ = true;
  }

  if (!saved_prefix_segments.empty() &&
      segments_.conversion_segments_size() > saved_prefix_segments.size()) {
    bool prefix_keys_match = true;
    for (size_t i = 0; i < saved_prefix_segments.size(); ++i) {
      if (segments_.conversion_segment(i).key() !=
          saved_prefix_segments[i].key()) {
        prefix_keys_match = false;
        break;
      }
    }
    if (prefix_keys_match) {
      for (size_t i = 0; i < saved_prefix_segments.size(); ++i) {
        const Segment::SegmentType locked_type =
            saved_prefix_segments[i].candidates_size() > 0
                ? Segment::FIXED_VALUE
                : Segment::FIXED_BOUNDARY;
        Segment* cur_seg = segments_.mutable_conversion_segment(i);
        *cur_seg = std::move(saved_prefix_segments[i]);
        cur_seg->set_segment_type(locked_type);
      }
    }
  }

  UpdateCandidateList();
  // Clears selected index of a focused segment and trailing segments.
  // TODO(hsumita): Keep the indices if the segment type is FIXED_VALUE.
  selected_candidate_indices_.resize(segments_.conversion_segments_size());
  std::fill(selected_candidate_indices_.begin() + segment_index_ + 1,
            selected_candidate_indices_.end(), 0);
  UpdateSelectedCandidateIndex();
}

void EngineConverter::SegmentWidthExpand(const composer::Composer& composer,
                                         const commands::Context& context) {
  UpdateLastContext(context, /*preserve_preceding_text=*/true);
  ResizeSegmentWidth(composer, last_context_, 1, /*is_step_resize=*/true);
}

void EngineConverter::SegmentWidthExpand(const composer::Composer& composer) {
  ResizeSegmentWidth(composer, last_context_, 1, /*is_step_resize=*/true);
}

void EngineConverter::SegmentWidthShrink(const composer::Composer& composer,
                                         const commands::Context& context) {
  UpdateLastContext(context, /*preserve_preceding_text=*/true);
  ResizeSegmentWidth(composer, last_context_, -1, /*is_step_resize=*/true);
}

void EngineConverter::SegmentWidthShrink(const composer::Composer& composer) {
  ResizeSegmentWidth(composer, last_context_, -1, /*is_step_resize=*/true);
}

void EngineConverter::CandidateNext(const composer::Composer& composer) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  MaybeExpandPrediction(composer);
  candidate_list_.MoveNext();
  candidate_list_visible_ = true;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

void EngineConverter::CandidateNextPage() {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  candidate_list_.MoveNextPage();
  candidate_list_visible_ = true;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

void EngineConverter::CandidatePrev() {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  candidate_list_.MovePrev();
  candidate_list_visible_ = true;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

void EngineConverter::CandidatePrevPage() {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  candidate_list_.MovePrevPage();
  candidate_list_visible_ = true;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

void EngineConverter::CandidateMoveToId(const int id,
                                        const composer::Composer& composer) {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  ResetResult();

  if (CheckState(SUGGESTION)) {
    // This method makes a candidate focused but SUGGESTION state cannot
    // have focused candidate.
    // To solve this conflict we call Predict() method to transit to
    // PREDICTION state, on which existence of focused candidate is acceptable.
    Predict(composer);
  }
  DCHECK(CheckState(PREDICTION | CONVERSION));

  candidate_list_.MoveToId(id);
  candidate_list_visible_ = false;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

void EngineConverter::CandidateMoveToPageIndex(const size_t index) {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  ResetResult();

  candidate_list_.MoveToPageIndex(index);
  candidate_list_visible_ = false;
  UpdateSelectedCandidateIndex();
  SegmentFocus();
}

bool EngineConverter::CandidateMoveToShortcut(const char shortcut) {
  DCHECK(CheckState(PREDICTION | CONVERSION));

  if (!candidate_list_visible_) {
    MOZC_VLOG(1) << "Candidate list is not displayed.";
    return false;
  }

  const absl::string_view shortcuts(GetCandidateShortcuts(selection_shortcut_));
  if (shortcuts.empty()) {
    MOZC_VLOG(1) << "No shortcuts";
    return false;
  }

  // Check if the input character is in the shortcut.
  // TODO(komatsu): Support non ASCII characters such as Unicode and
  // special keys.
  const absl::string_view::size_type index = shortcuts.find(shortcut);
  if (index == absl::string_view::npos) {
    MOZC_VLOG(1) << "shortcut is not a member of shortcuts.";
    return false;
  }

  if (!candidate_list_.MoveToPageIndex(index)) {
    MOZC_VLOG(1) << "shortcut is out of the range.";
    return false;
  }
  UpdateSelectedCandidateIndex();
  ResetResult();
  SegmentFocus();
  return true;
}

void EngineConverter::SetCandidateListVisible(bool visible) {
  candidate_list_visible_ = visible;
}

void EngineConverter::PopOutput(const composer::Composer& composer,
                                commands::Output* output) {
  FillOutput(composer, output);
  updated_command_ = converter::Candidate::DEFAULT_COMMAND;
  ResetResult();
}

namespace {
void MaybeFillConfig(converter::Candidate::Command command,
                     const config::Config& base_config,
                     commands::Output* output) {
  if (command == converter::Candidate::DEFAULT_COMMAND) {
    return;
  }

  *output->mutable_config() = base_config;
  switch (command) {
    case converter::Candidate::ENABLE_INCOGNITO_MODE:
      output->mutable_config()->set_incognito_mode(true);
      break;
    case converter::Candidate::DISABLE_INCOGNITO_MODE:
      output->mutable_config()->set_incognito_mode(false);
      break;
    case converter::Candidate::ENABLE_PRESENTATION_MODE:
      output->mutable_config()->set_presentation_mode(true);
      break;
    case converter::Candidate::DISABLE_PRESENTATION_MODE:
      output->mutable_config()->set_presentation_mode(false);
      break;
    default:
      LOG(WARNING) << "Unknown command: " << command;
      break;
  }
}
}  // namespace

void EngineConverter::FillPreedit(const composer::Composer& composer,
                                  commands::Preedit* preedit) const {
  output::FillPreedit(composer, preedit);
}

void EngineConverter::FillOutput(const composer::Composer& composer,
                                 commands::Output* output) const {
  if (!output) {
    LOG(ERROR) << "output is nullptr.";
    return;
  }
  if (result_.has_value()) {
    FillResult(output->mutable_result());
  }
  if (CheckState(COMPOSITION)) {
    if (!composer.Empty()) {
      output::FillPreedit(composer, output->mutable_preedit());
    }
  }

  MaybeFillConfig(updated_command_, *config_, output);

  if (!IsActive()) {
    return;
  }

  // Composition on Suggestion
  if (CheckState(SUGGESTION)) {
    // When the suggestion comes from zero query suggestion, the
    // composer is empty.  In that case, preedit is not rendered.
    if (!composer.Empty()) {
      if (live_conversion_active_) {
        FillLiveConversionPreedit(composer, output->mutable_preedit());
      } else {
        output::FillPreedit(composer, output->mutable_preedit());
      }
    }
  } else if (CheckState(PREDICTION | CONVERSION)) {
    // Conversion on Prediction or Conversion
    FillConversion(output->mutable_preedit());
  }
  // Candidate list
  if (CheckState(SUGGESTION | PREDICTION | CONVERSION) &&
      candidate_list_visible_) {
    FillCandidateWindow(output->mutable_candidate_window());
  }

  // All candidate words (suppressed during live conversion, which hides the
  // candidate list and holds multi-segment + frozen segments in SUGGESTION).
  const bool suppress_live_candidates =
      CheckState(SUGGESTION) && live_conversion_active_;
  if (!suppress_live_candidates &&
      CheckState(SUGGESTION | PREDICTION | CONVERSION) &&
      segment_index_ < segments_.conversion_segments_size()) {
    FillAllCandidateWords(output->mutable_all_candidate_words());
    // The bounds check must happen before mutable_incognito_candidate_words()
    // so that the field is not materialized (and hence
    // has_incognito_candidate_words() stays false) when the incognito
    // prediction produced no segments.
    if (request_->fill_incognito_candidate_words() &&
        segment_index_ < incognito_segments_.conversion_segments_size()) {
      FillIncognitoCandidateWords(output->mutable_incognito_candidate_words());
    }
  }

  // For debug. Removed candidate words through the conversion process.
  if (!suppress_live_candidates &&
      CheckState(SUGGESTION | PREDICTION | CONVERSION) &&
      segment_index_ < segments_.conversion_segments_size()) {
    output::FillRemovedCandidates(
        segments_.conversion_segment(segment_index_),
        output->mutable_removed_candidate_words_for_debug());
  }
}

EngineConverter* EngineConverter::Clone() const {
  EngineConverter* engine_converter =
      new EngineConverter(converter_, request_, config_);
  *engine_converter = *this;

  if (engine_converter->CheckState(SUGGESTION | PREDICTION | CONVERSION)) {
    // UpdateCandidateList() is not simple setter and it uses some members.
    engine_converter->UpdateCandidateList();
    engine_converter->candidate_list_.MoveToId(candidate_list_.focused_id());
    engine_converter->SetCandidateListVisible(candidate_list_visible_);
  }

  return engine_converter;
}

void EngineConverter::ResetResult() { result_.Clear(); }

void EngineConverter::ResetState() {
  state_ = COMPOSITION;
  segment_index_ = 0;
  previous_suggestions_.clear();
  candidate_list_visible_ = false;
  candidate_list_.Clear();
  selected_candidate_indices_.clear();
  incognito_segments_.Clear();
  live_conversion_active_ = false;
  live_conversion_key_.clear();
  live_conversion_tail_.clear();
  live_conversion_frozen_segments_.clear();
  live_conversion_frozen_flagged_.clear();
  live_conversion_frozen_alert_diffs_.clear();
  live_conversion_last_review_toggles_.clear();
  live_conversion_reviewed_count_ = 0;
  live_conversion_frozen_key_.clear();
  live_conversion_frozen_split_offsets_.clear();
  live_conversion_zenzai_alert_origin_chars_.reset();
  live_conversion_auto_commit_deferred_ = false;
  auto_commit_pending_ = false;
  live_conversion_presented_ = false;
  conversion_segment_resized_ = false;
  pending_separated_raw_offsets_.clear();
}

void EngineConverter::SyncComposerAfterConversion(
    composer::Composer* composer) {
  if (composer == nullptr || pending_separated_raw_offsets_.empty()) {
    return;
  }
  composer->SeparateChunksAtRawBoundaries(pending_separated_raw_offsets_);
  pending_separated_raw_offsets_.clear();
}

bool EngineConverter::BuildLiveConversionKeyAndTail(
    const composer::Composer& composer, absl::string_view frozen_key,
    int32_t excluded_hiragana_chars, bool is_temp_half_ascii,
    std::string* out_pred_key, std::string* out_active_key,
    std::string* out_tail,
    std::optional<absl::string_view> precomputed_pred_key) {
  std::string owned_pred_key;
  absl::string_view pred_key;
  if (precomputed_pred_key.has_value()) {
    pred_key = *precomputed_pred_key;
  } else {
    owned_pred_key = composer.GetQueryForPrediction();
    pred_key = owned_pred_key;
  }
  if (pred_key.empty() ||
      (!Util::ContainsScriptType(pred_key, Util::HIRAGANA) &&
       frozen_key.empty())) {
    out_pred_key->clear();
    out_active_key->clear();
    out_tail->clear();
    return false;
  }

  const std::string preedit = composer.GetStringForPreedit();
  const size_t pred_chars = Util::CharsLen(pred_key);
  const size_t preedit_chars = Util::CharsLen(preedit);
  std::string tail;
  if (preedit_chars > pred_chars) {
    tail = std::string(
        Util::Utf8SubString(preedit, pred_chars, preedit_chars - pred_chars));
  }

  std::string active_key(pred_key);
  if (!frozen_key.empty() && pred_key.starts_with(frozen_key)) {
    active_key.assign(pred_key.substr(frozen_key.size()));
  }

  if (is_temp_half_ascii && !active_key.empty()) {
    size_t ascii_start = active_key.size();
    while (ascii_start > 0 &&
           static_cast<unsigned char>(active_key[ascii_start - 1]) < 0x80) {
      --ascii_start;
    }
    if (ascii_start < active_key.size()) {
      tail = absl::StrCat(active_key.substr(ascii_start), tail);
      active_key.resize(ascii_start);
    }
  }

  if (excluded_hiragana_chars > 0 && !active_key.empty()) {
    size_t cut_pos = active_key.size();
    size_t trailing_hiragana_count = 0;
    while (trailing_hiragana_count <
               static_cast<size_t>(excluded_hiragana_chars) &&
           cut_pos > 0) {
      size_t char_start = cut_pos - 1;
      while (char_start > 0 &&
             (static_cast<unsigned char>(active_key[char_start]) & 0xC0) ==
                 0x80) {
        --char_start;
      }
      const absl::string_view ch(active_key.data() + char_start,
                                 cut_pos - char_start);
      size_t mblen = 0;
      const char32_t cp = Util::Utf8ToCodepoint(ch, &mblen);
      if (mblen == 0 || Util::GetScriptType(cp) != Util::HIRAGANA) {
        break;
      }
      cut_pos = char_start;
      ++trailing_hiragana_count;
    }
    if (trailing_hiragana_count > 0) {
      tail = absl::StrCat(absl::string_view(active_key).substr(cut_pos), tail);
      active_key.resize(cut_pos);
    }
  }

  *out_pred_key = std::string(pred_key);
  *out_active_key = std::move(active_key);
  *out_tail = std::move(tail);
  return !out_active_key->empty();
}

bool EngineConverter::TryCrossBoundaryEnglishFallback(
    const composer::Composer& composer, const commands::Context& context,
    const ConversionRequest& original_request,
    const ConversionRequest::Options& base_options,
    bool is_live, int32_t excluded_hiragana_chars,
    std::string* out_pred_key, std::string* out_tail,
    std::vector<size_t>* out_split_offsets) {
  const size_t base_preedit_offset =
      !live_conversion_frozen_key_.empty()
          ? Util::CharsLen(live_conversion_frozen_key_)
          : original_request.options().base_preedit_offset;
  std::vector<size_t> split_offsets =
      EnglishFallbackRewriter::FindCrossBoundarySplitOffsets(
          original_request.composer(), segments_, original_request,
          base_preedit_offset, /*respect_fixed_boundaries=*/false);
  if (split_offsets.empty()) {
    return false;
  }

  composer::Composer separated_composer = composer;
  if (!separated_composer.SeparateChunksAtRawBoundaries(split_offsets)) {
    return false;
  }

  ConversionRequest::Options sep_options = base_options;
  sep_options.base_preedit_offset = base_preedit_offset;
  ConversionRequestBuilder builder;
  builder.SetComposer(separated_composer)
      .SetRequestView(*request_)
      .SetContextView(context)
      .SetConfigView(*config_);

  std::string sep_pred_key;
  std::string sep_active_key;
  std::string sep_tail;
  if (is_live) {
    if (!BuildLiveConversionKeyAndTail(
            separated_composer, live_conversion_frozen_key_,
            excluded_hiragana_chars,
            IsTemporaryHalfAsciiMode(separated_composer), &sep_pred_key,
            &sep_active_key, &sep_tail)) {
      return false;
    }
    builder.SetOptions(std::move(sep_options));
    builder.SetKey(sep_active_key);
  } else if (!live_conversion_frozen_key_.empty()) {
    const std::string conv_key = separated_composer.GetQueryForConversion();
    if (!conv_key.starts_with(live_conversion_frozen_key_)) {
      return false;
    }
    const std::string active_conv_key =
        conv_key.substr(live_conversion_frozen_key_.size());
    if (active_conv_key.empty()) {
      return false;
    }
    sep_pred_key = conv_key;
    builder.SetOptions(std::move(sep_options));
    builder.SetKey(active_conv_key);
  } else {
    if (out_pred_key != nullptr) {
      sep_pred_key = separated_composer.GetQueryForConversion();
    }
    builder.SetOptions(std::move(sep_options));
  }

  const ConversionRequest sep_request = builder.Build();

  Segments sep_segments = segments_;
  sep_segments.clear_conversion_segments();
  if (!converter_->StartConversion(sep_request, &sep_segments) ||
      sep_segments.conversion_segments_size() == 0) {
    return false;
  }

  segments_ = std::move(sep_segments);
  if (out_pred_key != nullptr) {
    *out_pred_key = std::move(sep_pred_key);
  }
  if (out_tail != nullptr) {
    *out_tail = std::move(sep_tail);
  }
  if (out_split_offsets != nullptr) {
    *out_split_offsets = std::move(split_offsets);
  }
  return true;
}

void EngineConverter::SegmentFocus() {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  if (!converter_->FocusSegmentValue(
          &segments_, segment_index_,
          GetCandidateIndexForConverter(segment_index_))) {
    LOG(ERROR) << "FocusSegmentValue failed";
  }
}

void EngineConverter::SegmentFix() {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  if (!converter_->CommitSegmentValue(
          &segments_, segment_index_,
          GetCandidateIndexForConverter(segment_index_))) {
    LOG(WARNING) << "CommitSegmentValue failed";
    return;
  }
  // CommitSegmentValue moves the selected candidate to candidate(0),
  // so reset the selected index for this segment to 0.
  if (segment_index_ < selected_candidate_indices_.size()) {
    selected_candidate_indices_[segment_index_] = 0;
  }
}

void EngineConverter::GetPreedit(const size_t index, const size_t size,
                                 std::string* preedit) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  DCHECK(index + size <= segments_.conversion_segments_size());
  DCHECK(preedit);

  preedit->clear();
  if (CheckState(CONVERSION)) {
    const size_t end = index + size;
    for (size_t i = index; i < end; i += GetSegmentSpan(i)) {
      const Segment& segment = segments_.conversion_segment(i);
      const converter::Candidate& candidate = GetSelectedCandidate(i);
      if (candidate.effective_converted_segment_count() > 1 &&
          !candidate.key.empty()) {
        preedit->append(candidate.key);
      } else {
        preedit->append(segment.key());
      }
    }
  } else {
    DCHECK(CheckState(SUGGESTION | PREDICTION));
    // In suggestion or prediction modes, each key may have
    // different keys, so content_key is used although it is
    // possibly dropped the conjugational word (ex. the content_key
    // of "はしる" is "はし").
    for (size_t i = index; i < size; ++i) {
      preedit->append(GetSelectedCandidate(i).content_key);
    }
  }
}

void EngineConverter::GetConversion(const size_t index, const size_t size,
                                    std::string* conversion) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  DCHECK(index + size <= segments_.conversion_segments_size());
  DCHECK(conversion);

  conversion->clear();
  const size_t end = index + size;
  for (size_t i = index; i < end; i += GetSegmentSpan(i)) {
    conversion->append(GetSelectedCandidateValue(i));
  }
}

void EngineConverter::UpdateResultTokens(const size_t index,
                                         const size_t size) {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  DCHECK(index + size <= segments_.conversion_segments_size());

  auto add_tokens = [this](absl::string_view content_key,
                           absl::string_view content_value,
                           absl::string_view functional_key,
                           absl::string_view functional_value) {
    commands::ResultToken* token1 = result_.add_tokens();
    token1->set_key(content_key);
    token1->set_value(content_value);
    if (!functional_key.empty() || !functional_value.empty()) {
      commands::ResultToken* token2 = result_.add_tokens();
      token2->set_key(functional_key);
      token2->set_value(functional_value);
    }
  };

  const size_t end = index + size;
  for (size_t i = index; i < end; i += GetSegmentSpan(i)) {
    const int cand_idx = GetCandidateIndexForConverter(i);
    const converter::Candidate& candidate =
        segments_.conversion_segment(i).candidate(cand_idx);
    const int first_token_idx = result_.tokens_size();

    for (const auto& it : candidate.inner_segments()) {
      add_tokens(it.GetContentKey(), it.GetContentValue(),
                 it.GetFunctionalKey(), it.GetFunctionalValue());
    }
    // Set lid and rid to the first and last tokens respectively.
    // Other lids and rids are filled with the default POS (i.e. -1 as unknown).
    const int last_token_idx = result_.tokens_size() - 1;
    DCHECK_GE(last_token_idx, first_token_idx);
    result_.mutable_tokens(first_token_idx)->set_lid(candidate.lid);
    result_.mutable_tokens(last_token_idx)->set_rid(candidate.rid);
  }
}

size_t EngineConverter::GetConsumedPreeditSize(const size_t index,
                                               const size_t size) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  DCHECK(index + size <= segments_.conversion_segments_size());

  if (CheckState(SUGGESTION | PREDICTION)) {
    DCHECK_EQ(1, size);
    const Segment& segment = segments_.conversion_segment(0);
    const int id = GetCandidateIndexForConverter(0);
    const converter::Candidate& candidate = segment.candidate(id);
    return (candidate.attributes & converter::Attribute::PARTIALLY_KEY_CONSUMED)
               ? candidate.consumed_key_size
               : kConsumedAllCharacters;
  }

  DCHECK(CheckState(CONVERSION));
  // If the selected candidate on the first segment covers all conversion
  // segments, all characters are considered consumed.
  if (IsFullSentenceCandidateSelected()) {
    return kConsumedAllCharacters;
  }
  size_t result = 0;
  const size_t end = index + size;
  for (size_t i = index; i < end; ++i) {
    const int id = GetCandidateIndexForConverter(i);
    const converter::Candidate& candidate =
        segments_.conversion_segment(i).candidate(id);
    DCHECK(
        !(candidate.attributes & converter::Attribute::PARTIALLY_KEY_CONSUMED));
    result += segments_.conversion_segment(i).key_len();
  }
  return result;
}

bool EngineConverter::MaybePerformCommandCandidate(
    const size_t index, const size_t size, const commands::Context& context) {
  // If a candidate has the command attribute, Cancel is performed
  // instead of Commit after executing the specified action.
  const size_t end = index + size;
  for (size_t i = index; i < end; i += GetSegmentSpan(i)) {
    const int id = GetCandidateIndexForConverter(i);
    const converter::Candidate& candidate =
        segments_.conversion_segment(i).candidate(id);
    if (candidate.attributes & converter::Attribute::COMMAND_CANDIDATE) {
      const commands::Context* cmd_ctx =
          (context.ByteSizeLong() == 0 && last_context_.ByteSizeLong() > 0)
              ? &last_context_
              : &context;
      const config::InlineCommandResult cmd_res =
          config::GruConfigManager::ExecuteInlineCommandCandidate(
              candidate.value, cmd_ctx);
      if (cmd_res.handled) {
        if (cmd_res.config_saved && converter_) {
          const_cast<ConverterInterface*>(converter_.get())->Reload();
        }
        LOG(INFO) << "EngineConverter: Executed Mozenz inline command '"
                  << candidate.value
                  << "', active_profile=" << cmd_res.active_profile;
        return true;
      }

      switch (candidate.command) {
        case converter::Candidate::DEFAULT_COMMAND:
          // Do nothing
          break;
        case converter::Candidate::ENABLE_INCOGNITO_MODE:
        case converter::Candidate::DISABLE_INCOGNITO_MODE:
        case converter::Candidate::ENABLE_PRESENTATION_MODE:
        case converter::Candidate::DISABLE_PRESENTATION_MODE:
          updated_command_ = candidate.command;
          break;
        default:
          LOG(WARNING) << "Unknown command: " << candidate.command;
          break;
      }
      return true;
    }
  }
  return false;
}

bool EngineConverter::UpdateResult(size_t index, size_t size,
                                   const commands::Context& context,
                                   size_t* consumed_key_size) {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));

  // If command candidate is performed, result is not updated and
  // returns false.
  if (MaybePerformCommandCandidate(index, size, context)) {
    return false;
  }

  std::string preedit, conversion;
  GetPreedit(index, size, &preedit);
  GetConversion(index, size, &conversion);
  if (consumed_key_size) {
    *consumed_key_size = GetConsumedPreeditSize(index, size);
  }
  output::FillConversionResult(preedit, conversion, &result_);
  output::FillCursorOffsetResult(CalculateCursorOffset(conversion), &result_);
  UpdateResultTokens(index, size);
  return true;
}

namespace {
// Convert transliteration::TransliterationType to id used in the
// converter.  The id number are negative values, and 0 of
// transliteration::TransliterationType is bound for -1 of the id.
int GetT13nId(const transliteration::TransliterationType type) {
  return -(type + 1);
}
}  // namespace

void EngineConverter::AppendCandidateList() {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));

  // Meta candidates are added iff |candidate_list_| is empty.
  // This is because if |candidate_list_| is not empty we cannot decide
  // where to add meta candidates, especially use_cascading_window flag
  // is true (If there are two or more sub candidate lists, and existent
  // meta candidates are not located in the same list (distributed over
  // some lists), the most appropriate location to be added new meta candidates
  // cannot be decided).
  const bool add_meta_candidates = (candidate_list_.size() == 0);

  DCHECK_LT(segment_index_, segments_.conversion_segments_size());
  const Segment& segment = segments_.conversion_segment(segment_index_);

  auto get_candidate_dedup_key =
      [](const converter::Candidate& c) -> absl::string_view {
    return c.value;
  };

  for (size_t i = candidate_list_.next_available_id();
       i < segment.candidates_size(); ++i) {
    const converter::Candidate& c = segment.candidate(i);
    candidate_list_.AddCandidate(i, get_candidate_dedup_key(c));
    // if candidate has spelling correction attribute,
    // always display the candidate to let user know the
    // miss spelled candidate.
    if (i < 10 && (segment.candidate(i).attributes &
                   converter::Attribute::SPELLING_CORRECTION)) {
      candidate_list_visible_ = true;
    }
  }

  const bool focused =
      (request_type_ != ConversionRequest::SUGGESTION &&
       request_type_ != ConversionRequest::PARTIAL_SUGGESTION &&
       request_type_ != ConversionRequest::PARTIAL_PREDICTION);
  candidate_list_.set_focused(focused);

  if (segment.meta_candidates_size() == 0) {
    // For suggestion mode, it is natural that T13N is not initialized.
    if (CheckState(SUGGESTION)) {
      return;
    }
    // For other modes, records |segment| just in case.
    MOZC_VLOG(1) << "T13N is not initialized: " << segment.key();
    return;
  }

  if (!add_meta_candidates) {
    return;
  }

  // Set transliteration candidates
  CandidateList* transliterations;
  if (use_cascading_window_) {
    transliterations = candidate_list_.AddSubCandidateList();
    transliterations->set_rotate(false);
    transliterations->set_focused(true);

    constexpr char kT13nLabel[] = "そのほかの文字種";
    transliterations->set_name(kT13nLabel);
  } else {
    transliterations = &candidate_list_;
  }

  // Add transliterations.
  for (size_t i = 0; i < transliteration::NUM_T13N_TYPES; ++i) {
    const transliteration::TransliterationType type =
        transliteration::TransliterationTypeArray[i];
    transliterations->AddCandidateWithAttributes(
        GetT13nId(type), get_candidate_dedup_key(segment.meta_candidate(i)),
        GetT13nAttributes(type));
  }
}

void EngineConverter::UpdateCandidateList() {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  candidate_list_.Clear();
  AppendCandidateList();
}

int EngineConverter::GetCandidateIndexForConverter(
    const size_t segment_index) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  // If segment_index does not point to the focused segment, the value
  // should be always zero.
  if (segment_index != segment_index_) {
    return 0;
  }
  return candidate_list_.focused_id();
}

std::string EngineConverter::GetSelectedCandidateValue(
    const size_t segment_index) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  const int id = GetCandidateIndexForConverter(segment_index);
  const converter::Candidate& candidate =
      segments_.conversion_segment(segment_index).candidate(id);
  if (candidate.attributes & converter::Attribute::COMMAND_CANDIDATE) {
    // Return an empty string, however this path should not be reached.
    return "";
  }
  return candidate.value;
}

const converter::Candidate& EngineConverter::GetSelectedCandidate(
    const size_t segment_index) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  const int id = GetCandidateIndexForConverter(segment_index);
  return segments_.conversion_segment(segment_index).candidate(id);
}

size_t EngineConverter::GetSegmentSpan(const size_t segment_index) const {
  const size_t conv_count = segments_.conversion_segments_size();
  if (segment_index >= conv_count) {
    return 1;
  }
  const Segment& segment = segments_.conversion_segment(segment_index);
  const int id = GetCandidateIndexForConverter(segment_index);
  if (!segment.is_valid_index(id)) {
    return 1;
  }
  const size_t max_remaining = conv_count - segment_index;
  const converter::Candidate& candidate = segment.candidate(id);
  const size_t count = std::min<size_t>(
      std::max<size_t>(1, candidate.effective_converted_segment_count()),
      max_remaining);
  if (segment_index < segment_index_ &&
      segment_index + count > segment_index_) {
    return segment_index_ - segment_index;
  }
  return count;
}

bool EngineConverter::IsFullSentenceCandidateSelected() const {
  if (segment_index_ != 0 || segments_.conversion_segments_size() == 0) {
    return false;
  }
  return GetSelectedCandidate(0).effective_converted_segment_count() >=
         segments_.conversion_segments_size();
}

void EngineConverter::FillConversion(commands::Preedit* preedit) const {
  DCHECK(CheckState(PREDICTION | CONVERSION));
  const bool show_sep =
      config::GruConfigManager::GetCachedRootConfig()
          .show_segment_separator_in_conversion;
  output::FillConversion(segments_, segment_index_,
                         candidate_list_.focused_id(), show_sep, preedit);
}

void EngineConverter::FillLiveConversionPreedit(
    const composer::Composer& composer, commands::Preedit* preedit) const {
  DCHECK(CheckState(SUGGESTION));
  const GruPenaltyConfig root_cfg =
      config::GruConfigManager::GetCachedRootConfig();
  const bool show_sep = root_cfg.show_segment_separator_in_live_conversion;
  const bool typo_alert_enabled = root_cfg.enable_typo_live_alert;
  size_t cursor = 0;
  bool first_segment = true;
  bool any_flagged = false;
  std::vector<converter::Segments::LiveAlertSpanDiff> active_typo_diffs;

  // 1. Render frozen segments
  for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
    const Segment& segment = live_conversion_frozen_segments_[i];
    if (segment.candidates_size() == 0) {
      ++i;
      continue;
    }
    const converter::Candidate& candidate = segment.candidate(0);
    const size_t span = std::max<size_t>(
        1, candidate.effective_converted_segment_count());
    const size_t span_end =
        std::min(i + span, live_conversion_frozen_segments_.size());
    std::string normalized_key = TextNormalizer::NormalizeText(
        (span > 1 && !candidate.key.empty()) ? candidate.key : segment.key());
    if (candidate.value.empty()) {
      i = span_end;
      continue;
    }
    if (show_sep && !first_segment) {
      commands::Preedit::Segment* sep = preedit->add_segment();
      sep->set_key("/");
      sep->set_value("/");
      sep->set_value_length(1);
      sep->set_annotation(commands::Preedit::Segment::NONE);
      cursor += 1;
    }
    first_segment = false;
    commands::Preedit::Segment* seg = preedit->add_segment();
    seg->set_key(std::move(normalized_key));
    seg->set_value_length(Util::CharsLen(candidate.value));
    seg->set_value(candidate.value);
    bool is_flagged = false;
    for (size_t j = i; j < span_end; ++j) {
      if (j < live_conversion_frozen_flagged_.size() &&
          live_conversion_frozen_flagged_[j]) {
        is_flagged = true;
        break;
      }
    }
    any_flagged |= is_flagged;
    seg->set_annotation(is_flagged ? commands::Preedit::Segment::HIGHLIGHT
                                   : commands::Preedit::Segment::UNDERLINE);
    cursor += seg->value_length();
    i = span_end;
  }

  bool at_frozen_boundary = !live_conversion_frozen_segments_.empty();

  // 2. Render active conversion segments
  for (size_t i = 0; i < segments_.conversion_segments_size();
       i += GetSegmentSpan(i)) {
    const Segment& segment = segments_.conversion_segment(i);
    if (segment.candidates_size() == 0) {
      continue;
    }
    const converter::Candidate& candidate = GetSelectedCandidate(i);
    const size_t span = std::max<size_t>(1, GetSegmentSpan(i));
    std::string normalized_key = TextNormalizer::NormalizeText(
        (candidate.effective_converted_segment_count() > 1 &&
         !candidate.key.empty())
            ? candidate.key
            : segment.key());
    if (candidate.value.empty()) {
      continue;
    }
    if (show_sep && !first_segment) {
      commands::Preedit::Segment* sep = preedit->add_segment();
      if (at_frozen_boundary) {
        sep->set_key("／");
        sep->set_value("／");
        at_frozen_boundary = false;
      } else {
        sep->set_key("/");
        sep->set_value("/");
      }
      sep->set_value_length(1);
      sep->set_annotation(commands::Preedit::Segment::NONE);
      cursor += 1;
    }
    first_segment = false;
    commands::Preedit::Segment* seg = preedit->add_segment();
    const bool is_typo_flagged =
        typo_alert_enabled &&
        (candidate.attributes & converter::Attribute::TYPING_CORRECTION) != 0;
    if (is_typo_flagged) {
      std::string orig_span_key;
      const size_t end_i =
          std::min(i + span, segments_.conversion_segments_size());
      for (size_t k = i; k < end_i; ++k) {
        orig_span_key.append(
            TextNormalizer::NormalizeText(segments_.conversion_segment(k).key()));
      }
      if (!orig_span_key.empty() && candidate.value != orig_span_key) {
        active_typo_diffs.push_back(
            {normalized_key, candidate.value, std::move(orig_span_key), "補正",
             "原文"});
      }
      any_flagged = true;
    }
    seg->set_key(std::move(normalized_key));
    seg->set_value_length(Util::CharsLen(candidate.value));
    seg->set_value(candidate.value);
    seg->set_annotation(is_typo_flagged ? commands::Preedit::Segment::HIGHLIGHT
                                        : commands::Preedit::Segment::UNDERLINE);
    cursor += seg->value_length();
  }
  if (any_flagged) {
    preedit->set_is_live_alert(true);
    auto append_diff = [&](const converter::Segments::LiveAlertSpanDiff& diff) {
      if (diff.zenzai_value == diff.gru_value) {
        return;
      }
      commands::Preedit::LiveAlertDiff* out_diff =
          preedit->add_live_alert_diffs();
      if (!diff.reading.empty()) {
        out_diff->set_reading(diff.reading);
      }
      out_diff->set_zenzai_value(diff.zenzai_value);
      out_diff->set_gru_value(diff.gru_value);
      if (!diff.left_label.empty()) {
        out_diff->set_left_label(diff.left_label);
      }
      if (!diff.right_label.empty()) {
        out_diff->set_right_label(diff.right_label);
      }
      if (diff.active_side != 0) {
        out_diff->set_active_side(diff.active_side);
      }
    };
    for (const auto& diff : live_conversion_frozen_alert_diffs_) {
      append_diff(diff);
    }
    for (const auto& diff : active_typo_diffs) {
      append_diff(diff);
    }
  }
  if (!live_conversion_tail_.empty()) {
    std::string normalized_tail =
        TextNormalizer::NormalizeText(live_conversion_tail_);
    if (!normalized_tail.empty()) {
      if (show_sep && !first_segment) {
        commands::Preedit::Segment* sep = preedit->add_segment();
        if (at_frozen_boundary) {
          sep->set_key("／");
          sep->set_value("／");
          at_frozen_boundary = false;
        } else {
          sep->set_key("/");
          sep->set_value("/");
        }
        sep->set_value_length(1);
        sep->set_annotation(commands::Preedit::Segment::NONE);
        cursor += 1;
      }
      commands::Preedit::Segment* tail_seg = preedit->add_segment();
      tail_seg->set_key(normalized_tail);
      tail_seg->set_value_length(Util::CharsLen(normalized_tail));
      tail_seg->set_value(std::move(normalized_tail));
      tail_seg->set_annotation(commands::Preedit::Segment::UNDERLINE);
      cursor += tail_seg->value_length();
    }
  }
  preedit->set_cursor(static_cast<uint32_t>(cursor));
  preedit->set_is_toggleable(composer.IsToggleable());
}

void EngineConverter::FillResult(commands::Result* result) const {
  *result = result_;
}

void EngineConverter::FillCandidateWindow(
    commands::CandidateWindow* candidate_window) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  if (!candidate_list_visible_) {
    return;
  }

  // The position to display the candidate window.
  const bool show_sep =
      CheckState(CONVERSION) &&
      config::GruConfigManager::GetCachedRootConfig()
          .show_segment_separator_in_conversion;
  size_t position = 0;
  bool first_segment = true;
  for (size_t i = 0; i < segment_index_; i += GetSegmentSpan(i)) {
    const std::string& val = GetSelectedCandidate(i).value;
    if (!val.empty()) {
      if (show_sep && !first_segment) {
        position += 1;
      }
      first_segment = false;
      position += Util::CharsLen(val);
    }
  }
  if (show_sep && !first_segment &&
      segment_index_ < segments_.conversion_segments_size() &&
      !GetSelectedCandidate(segment_index_).value.empty()) {
    position += 1;
  }

  // Temporarily added to see if this condition is really satisfied in the
  // real world or not.
#ifdef CHANNEL_DEV
  CHECK_LT(0, segments_.conversion_segments_size());
#endif  // CHANNEL_DEV
  if (segment_index_ >= segments_.conversion_segments_size()) {
    LOG(WARNING) << "Invalid segment_index_: " << segment_index_
                 << ", segments_size: " << segments_.conversion_segments_size();
    return;
  }

  const Segment& segment = segments_.conversion_segment(segment_index_);
  output::FillCandidateWindow(segment, candidate_list_, position,
                              candidate_window);

  // Shortcut keys
  if (CheckState(PREDICTION | CONVERSION)) {
    output::FillShortcuts(GetCandidateShortcuts(selection_shortcut_),
                          candidate_window);
  }

  // Store category
  switch (request_type_) {
    case ConversionRequest::CONVERSION:
      candidate_window->set_category(commands::CONVERSION);
      break;
    case ConversionRequest::PREDICTION:
      candidate_window->set_category(commands::PREDICTION);
      break;
    case ConversionRequest::SUGGESTION:
      candidate_window->set_category(commands::SUGGESTION);
      break;
    case ConversionRequest::PARTIAL_PREDICTION:
      // Not PREDICTION because we do not want to get focused candidate.
      candidate_window->set_category(commands::SUGGESTION);
      break;
    case ConversionRequest::PARTIAL_SUGGESTION:
      candidate_window->set_category(commands::SUGGESTION);
      break;
    default:
      LOG(WARNING) << "Unknown request type: " << request_type_;
      candidate_window->set_category(commands::CONVERSION);
      break;
  }

  if (candidate_window->has_usages()) {
    candidate_window->mutable_usages()->set_category(commands::USAGE);
  }
  if (candidate_window->has_sub_candidate_window()) {
    // TODO(komatsu): Subcandidate is not always for transliterations.
    // The category of the sub candidate window should be checked.
    candidate_window->mutable_sub_candidate_window()->set_category(
        commands::TRANSLITERATION);
  }

  // Store display type
  candidate_window->set_display_type(commands::MAIN);
  if (candidate_window->has_usages()) {
    candidate_window->mutable_usages()->set_display_type(commands::CASCADE);
  }
  if (candidate_window->has_sub_candidate_window()) {
    // TODO(komatsu): Sub candidate window is not always for transliterations.
    // The category of the sub candidate window should be checked.
    candidate_window->mutable_sub_candidate_window()->set_display_type(
        commands::CASCADE);
  }

  // Store footer.
  output::FillFooter(candidate_window->category(), candidate_window);
}

void EngineConverter::FillAllCandidateWords(
    commands::CandidateList* candidates) const {
  DCHECK(CheckState(SUGGESTION | PREDICTION | CONVERSION));
  commands::Category category;
  switch (request_type_) {
    case ConversionRequest::CONVERSION:
      category = commands::CONVERSION;
      break;
    case ConversionRequest::PREDICTION:
      category = commands::PREDICTION;
      break;
    case ConversionRequest::SUGGESTION:
      category = commands::SUGGESTION;
      break;
    case ConversionRequest::PARTIAL_PREDICTION:
      // Not PREDICTION because we do not want to get focused candidate.
      category = commands::SUGGESTION;
      break;
    case ConversionRequest::PARTIAL_SUGGESTION:
      category = commands::SUGGESTION;
      break;
    default:
      LOG(WARNING) << "Unknown request type: " << request_type_;
      category = commands::CONVERSION;
      break;
  }

  if (segment_index_ >= segments_.conversion_segments_size()) {
    LOG(WARNING) << "Invalid segment_index_: " << segment_index_
                 << ", segments_size: " << segments_.conversion_segments_size();
    return;
  }
  const Segment& segment = segments_.conversion_segment(segment_index_);
  output::FillAllCandidateWords(segment, candidate_list_, category, candidates);
}

void EngineConverter::FillIncognitoCandidateWords(
    commands::CandidateList* candidates) const {
  // |incognito_segments_| can be empty when the incognito prediction failed
  // to produce suggestions (e.g. no user history in incognito mode).  The
  // caller (FillOutput) checks the size before materializing the output field,
  // so this precondition is guaranteed to hold here.
  DCHECK_LT(segment_index_, incognito_segments_.conversion_segments_size());
  const Segment& segment =
      incognito_segments_.conversion_segment(segment_index_);
  for (size_t i = 0; i < segment.candidates_size(); ++i) {
    commands::CandidateWord* candidate_word_proto =
        candidates->add_candidates();
    const converter::Candidate cand = segment.candidate(i);

    candidate_word_proto->set_id(i);
    candidate_word_proto->set_index(i);
    candidate_word_proto->set_key(cand.key);
    candidate_word_proto->set_value(cand.value);
  }
}

void EngineConverter::SetRequest(
    std::shared_ptr<const commands::Request> request) {
  DCHECK(request);
  request_ = std::move(request);
  candidate_list_.set_page_size(request_->candidate_page_size());
}

void EngineConverter::SetConfig(std::shared_ptr<const config::Config> config) {
  DCHECK(config);
  config_ = std::move(config);
  updated_command_ = converter::Candidate::DEFAULT_COMMAND;
  selection_shortcut_ = config_->selection_shortcut();
  use_cascading_window_ = config_->use_cascading_window();
}

void EngineConverter::OnStartComposition(const commands::Context& context) {
  UpdateLastContext(context, /*preserve_preceding_text=*/false);
  bool revision_changed = false;
  if (context.has_revision()) {
    revision_changed = (context.revision() != client_revision_);
    client_revision_ = context.revision();
  }
  if (!context.has_preceding_text()) {
    // In this case, reset history segments when the revision is mismatched.
    if (revision_changed) {
      converter_->ResetConversion(&segments_);
      live_session_preceding_text_.clear();
    }
    return;
  }

  absl::string_view preceding_text = context.preceding_text();
  // If preceding text is empty, it is OK to reset the history segments by
  // calling ResetConversion.
  if (preceding_text.empty()) {
    converter_->ResetConversion(&segments_);
    live_session_preceding_text_.clear();
    return;
  }

  // Hereafter, we keep the existing history segments as long as it is
  // consistent with the preceding text even when revision_changed is true.
  std::string history_text;
  for (const Segment& segment : segments_) {
    if (segment.segment_type() != Segment::HISTORY) {
      break;
    }
    if (segment.candidates_size() == 0) {
      break;
    }
    history_text.append(segment.candidate(0).value);
  }

  if (!history_text.empty()) {
    // Compare |preceding_text| with |history_text| to check if the history
    // segments are still valid or not.
    DCHECK(!preceding_text.empty());
    DCHECK(!history_text.empty());
    if (preceding_text.size() > history_text.size()) {
      if (preceding_text.ends_with(history_text)) {
        // History segments seem to be consistent with preceding text.
        return;
      }
    } else {
      if (history_text.ends_with(preceding_text)) {
        // History segments seem to be consistent with preceding text.
        return;
      }
    }
  }

  // Here we reconstruct history segments from |preceding_text| regardless
  // of revision mismatch. If it fails the history segments is cleared anyway.
  if (!converter_->ReconstructHistory(&segments_, preceding_text)) {
    LOG(WARNING) << "ReconstructHistory failed.";
    DLOG(WARNING) << "preceding_text: " << preceding_text
                  << ", segments: " << segments_.DebugString();
  }
}

void EngineConverter::UpdateSelectedCandidateIndex() {
  int index;
  const Candidate& focused_candidate = candidate_list_.focused_candidate();
  if (focused_candidate.HasSubcandidateList()) {
    const int t13n_index =
        focused_candidate.subcandidate_list().focused_index();
    index = -1 - t13n_index;
  } else {
    // TODO(hsumita): Use id instead of focused index.
    index = candidate_list_.focused_index();
  }
  selected_candidate_indices_[segment_index_] = index;
}

void EngineConverter::InitializeSelectedCandidateIndices() {
  selected_candidate_indices_.clear();
  selected_candidate_indices_.resize(segments_.conversion_segments_size());
}

void EngineConverter::UpdateCandidateStats(absl::string_view base_name,
                                           int32_t index) {
  std::string name;
  if (index < 0) {
    name = "TransliterationCandidates";
    index = -1 - index;
  } else {
    absl::StrAppend(&name, base_name, "Candidates");
  }

  if (index <= 9) {
    absl::StrAppend(&name, index);
  } else {
    name += "GE10";
  }
}

void EngineConverter::CommitSegmentsSize(
    EngineConverterInterface::State commit_state,
    const commands::Context& context) {
  size_t commit_segment_size = 0;
  switch (commit_state) {
    case COMPOSITION:
      commit_segment_size = 0;
      break;
    case SUGGESTION:
    case PREDICTION:
      commit_segment_size = 1;
      break;
    case CONVERSION:
      commit_segment_size = segments_.conversion_segments_size();
      break;
    default:
      LOG(DFATAL) << "Unexpected state: " << commit_state;
  }
  CommitSegmentsSize(commit_segment_size);
}

void EngineConverter::CommitSegmentsSize(size_t commit_segments_size) {
  CHECK_LE(commit_segments_size, selected_candidate_indices_.size());
  const auto it = selected_candidate_indices_.begin();
  selected_candidate_indices_.erase(it, it + commit_segments_size);
}

size_t EngineConverter::CalculateFrontHalfSegmentsCount(
    const Segments& segments) const {
  const size_t m = segments.conversion_segments_size();
  if (m < 2) return 0;

  size_t total_chars = 0;
  for (size_t i = 0; i < m; ++i) {
    total_chars += segments.conversion_segment(i).key_len();
  }

  auto ends_with_punct = [](absl::string_view s) {
    static constexpr absl::string_view kPuncts[] = {
        "、", "。", "，", "．", "？", "！", ",", ".", "?", "!"};
    for (absl::string_view p : kPuncts) {
      if (absl::EndsWith(s, p)) {
        return true;
      }
    }
    return false;
  };
  auto ends_with_particle = [](absl::string_view key, absl::string_view val) {
    static constexpr absl::string_view kParticles[] = {
        "から", "まで", "より", "ので", "のに", "けど", "けれど", "ながら",
        "って", "たら", "なら", "には", "では", "とは", "へは", "にも",
        "でも", "とも", "だけ", "しか", "ほど", "など", "は",   "が",
        "を",   "に",   "で",   "と",   "の",   "へ",   "も",   "や",
        "て",   "ば",   "か",   "ね",   "よ"};
    for (absl::string_view p : kParticles) {
      if (absl::EndsWith(key, p) && absl::EndsWith(val, p)) {
        return true;
      }
    }
    return false;
  };

  const double half_chars = static_cast<double>(total_chars) / 2.0;
  const double min_preferred = static_cast<double>(total_chars) * 0.25;
  const double max_preferred = static_cast<double>(total_chars) * 0.75;

  size_t best_punct_k = 0;
  double best_punct_diff = 1e9;
  size_t best_particle_k = 0;
  double best_particle_diff = 1e9;
  size_t best_any_k = 0;
  double best_any_diff = 1e9;

  size_t cum_chars = 0;
  for (size_t i = 0; i < m;) {
    const Segment& seg = segments.conversion_segment(i);
    const size_t span =
        seg.candidates_size() > 0
            ? std::max<size_t>(
                  1, seg.candidate(0).effective_converted_segment_count())
            : 1;
    const size_t next_i = std::min(i + span, m);
    if (next_i >= m) {
      break;
    }
    for (size_t j = i; j < next_i; ++j) {
      cum_chars += Util::CharsLen(segments.conversion_segment(j).key());
    }
    const double cur = static_cast<double>(cum_chars);
    const double diff = std::abs(cur - half_chars);
    if (diff < best_any_diff) {
      best_any_diff = diff;
      best_any_k = next_i;
    }
    if (cur >= min_preferred && cur <= max_preferred) {
      const Segment& tail_seg = segments.conversion_segment(next_i - 1);
      const absl::string_view tail_key =
          (span > 1 && seg.candidates_size() > 0 && !seg.candidate(0).key.empty())
              ? absl::string_view(seg.candidate(0).key)
              : absl::string_view(tail_seg.key());
      const absl::string_view tail_val =
          (span > 1 && seg.candidates_size() > 0)
              ? absl::string_view(seg.candidate(0).value)
              : (tail_seg.candidates_size() > 0
                     ? absl::string_view(tail_seg.candidate(0).value)
                     : absl::string_view(tail_seg.key()));
      if (ends_with_punct(tail_key) || ends_with_punct(tail_val)) {
        if (diff < best_punct_diff) {
          best_punct_diff = diff;
          best_punct_k = next_i;
        }
      } else if (ends_with_particle(tail_key, tail_val)) {
        if (diff < best_particle_diff) {
          best_particle_diff = diff;
          best_particle_k = next_i;
        }
      }
    }
    i = next_i;
  }
  if (best_punct_k > 0) {
    return best_punct_k;
  }
  if (best_particle_k > 0) {
    return best_particle_k;
  }
  return best_any_k;
}

bool EngineConverter::ReviewNewlyFrozenLiveSegments(
    const composer::Composer& composer, const commands::Context& context,
    const GruPenaltyConfig* root_cfg, bool composer_already_split,
    bool already_full_converted, bool* out_any_zenzai_flagged) {
  if (out_any_zenzai_flagged) {
    *out_any_zenzai_flagged = false;
  }
  if (live_conversion_reviewed_count_ >=
      live_conversion_frozen_segments_.size()) {
    return false;
  }

  std::optional<GruPenaltyConfig> local_cfg;
  const GruPenaltyConfig& cfg =
      root_cfg != nullptr ? *root_cfg
                          : local_cfg.emplace(
                                config::GruConfigManager::GetCachedRootConfig());

  const size_t old_reviewed = live_conversion_reviewed_count_;
  const size_t total_frozen = live_conversion_frozen_segments_.size();
  std::string already_reviewed_key;
  std::string newly_frozen_key;
  for (size_t i = 0; i < total_frozen; ++i) {
    const absl::string_view k = live_conversion_frozen_segments_[i].key();
    if (i < old_reviewed) {
      already_reviewed_key.append(k.data(), k.size());
    } else {
      newly_frozen_key.append(k.data(), k.size());
    }
  }

  commands::Context effective_ctx_storage;
  const commands::Context& effective_ctx =
      ResolveContextWithPrecedingText(context, &effective_ctx_storage);

  std::optional<composer::Composer> split_composer_storage;
  const composer::Composer* effective_composer =
      composer_already_split
          ? &composer
          : ApplyRawSplitOffsetsIfAny(composer,
                                      live_conversion_frozen_split_offsets_,
                                      &split_composer_storage);

  Segments review_segments;
  for (const Segment& hseg : segments_.history_segments()) {
    Segment* copy = review_segments.add_segment();
    *copy = hseg;
  }
  review_segments.set_preceding_text(segments_.preceding_text());

  // Re-convert the newly frozen prefix using a full CONVERSION_KEY request
  // (excluding ZenzaiRewriter so ReviewLiveAutoCommit still runs Zenzai once)
  // before running Zenzai verification, unless the caller already ran full
  // conversion across the active span before slicing the frozen prefix.
  bool full_conv_applied = already_full_converted;
  if (!already_full_converted && !newly_frozen_key.empty()) {
    Segments full_conv_segments;
    for (const Segment& hseg : segments_.history_segments()) {
      Segment* copy = full_conv_segments.add_segment();
      *copy = hseg;
    }
    for (size_t i = 0; i < old_reviewed;) {
      const Segment& old_seg = live_conversion_frozen_segments_[i];
      const size_t span =
          old_seg.candidates_size() > 0
              ? std::max<size_t>(
                    1, old_seg.candidate(0).effective_converted_segment_count())
              : 1;
      Segment* copy = full_conv_segments.add_segment();
      *copy = old_seg;
      copy->set_segment_type(Segment::HISTORY);
      if (span > 1 && copy->candidates_size() > 0 &&
          !copy->candidate(0).key.empty()) {
        copy->set_key(copy->candidate(0).key);
        copy->mutable_candidate(0)->converted_segment_count = 1;
      }
      i += std::min(span, old_reviewed - i);
    }
    full_conv_segments.set_preceding_text(segments_.preceding_text());

    ConversionRequest::Options full_options;
    full_options.enable_user_history_for_conversion =
        conversion_preferences_.use_history;
    full_options.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    full_options.request_type = ConversionRequest::CONVERSION;
    full_options.base_preedit_offset = Util::CharsLen(already_reviewed_key);
    full_options.skip_zenzai_rewriter = true;
    full_options.force_live_typo_mode = true;
    const ConversionRequest full_request =
        ConversionRequestBuilder()
            .SetComposer(*effective_composer)
            .SetRequestView(*request_)
            .SetContextView(effective_ctx)
            .SetConfigView(*config_)
            .SetOptions(std::move(full_options))
            .SetKey(newly_frozen_key)
            .Build();

    if (converter_->StartConversion(full_request, &full_conv_segments) &&
        full_conv_segments.conversion_segments_size() > 0) {
      for (size_t i = 0; i < old_reviewed; ++i) {
        Segment* copy = review_segments.add_segment();
        *copy = live_conversion_frozen_segments_[i];
      }
      for (const Segment& conv_seg : full_conv_segments.conversion_segments()) {
        Segment* copy = review_segments.add_segment();
        *copy = conv_seg;
      }
      full_conv_applied = true;
    }
  }
  if (already_full_converted || !full_conv_applied) {
    for (const Segment& fseg : live_conversion_frozen_segments_) {
      Segment* copy = review_segments.add_segment();
      *copy = fseg;
    }
  }

  std::string active_right_context;
  for (size_t i = 0; i < segments_.conversion_segments_size();
       i += GetSegmentSpan(i)) {
    if (segments_.conversion_segment(i).candidates_size() > 0) {
      active_right_context.append(GetSelectedCandidateValue(i));
    } else {
      active_right_context.append(segments_.conversion_segment(i).key());
    }
  }
  if (!live_conversion_tail_.empty()) {
    active_right_context.append(
        TextNormalizer::NormalizeText(live_conversion_tail_));
  }

  std::string review_key;
  for (const Segment& conv_seg : review_segments.conversion_segments()) {
    review_key.append(conv_seg.key());
  }
  ConversionRequest::Options review_options;
  review_options.enable_user_history_for_conversion =
      conversion_preferences_.use_history;
  review_options.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  review_options.request_type = ConversionRequest::CONVERSION;
  review_options.force_live_typo_mode = true;
  const ConversionRequest review_request =
      ConversionRequestBuilder()
          .SetComposer(*effective_composer)
          .SetRequestView(*request_)
          .SetContextView(effective_ctx)
          .SetConfigView(*config_)
          .SetOptions(std::move(review_options))
          .SetKey(review_key)
          .Build();

  std::vector<bool> new_flagged;
  const bool any_new_flagged = converter_->ReviewLiveAutoCommit(
      review_request, old_reviewed, active_right_context,
      &review_segments, &new_flagged);
  if (out_any_zenzai_flagged) {
    *out_any_zenzai_flagged = any_new_flagged;
  }
  const bool typo_alert_enabled = cfg.enable_typo_live_alert;
  bool any_typo_flagged = false;
  std::vector<converter::Segments::LiveAlertSpanDiff> typo_alert_diffs;
  if (typo_alert_enabled) {
    if (new_flagged.size() < review_segments.conversion_segments_size()) {
      new_flagged.resize(review_segments.conversion_segments_size(), false);
    }
    for (size_t i = old_reviewed;
         i < review_segments.conversion_segments_size();) {
      const Segment& conv_seg = review_segments.conversion_segment(i);
      if (conv_seg.candidates_size() == 0) {
        ++i;
        continue;
      }
      const converter::Candidate& cand0 = conv_seg.candidate(0);
      const size_t span =
          std::max<size_t>(1, cand0.effective_converted_segment_count());
      const size_t span_end =
          std::min(i + span, review_segments.conversion_segments_size());
      if ((cand0.attributes & converter::Attribute::TYPING_CORRECTION) != 0) {
        std::string orig_span_key;
        for (size_t k = i; k < span_end; ++k) {
          orig_span_key.append(TextNormalizer::NormalizeText(
              review_segments.conversion_segment(k).key()));
          new_flagged[k] = true;
        }
        const std::string reading = TextNormalizer::NormalizeText(
            (span > 1 && !cand0.key.empty()) ? cand0.key : conv_seg.key());
        if (!cand0.value.empty() && !orig_span_key.empty() &&
            cand0.value != orig_span_key) {
          typo_alert_diffs.push_back(
              {reading, cand0.value, std::move(orig_span_key), "補正", "原文"});
        }
        any_typo_flagged = true;
      }
      i = span_end;
    }
  }
  const bool combined_new_flagged = any_new_flagged || any_typo_flagged;
  if (full_conv_applied || combined_new_flagged) {
    std::vector<bool> old_flagged = std::move(live_conversion_frozen_flagged_);
    live_conversion_frozen_segments_.clear();
    live_conversion_frozen_flagged_.clear();
    live_conversion_frozen_key_.clear();
    live_conversion_frozen_segments_.reserve(
        review_segments.conversion_segments_size());
    live_conversion_frozen_flagged_.reserve(
        review_segments.conversion_segments_size());
    for (size_t i = 0; i < review_segments.conversion_segments_size(); ++i) {
      const Segment& conv_seg = review_segments.conversion_segment(i);
      live_conversion_frozen_key_.append(conv_seg.key());
      live_conversion_frozen_segments_.push_back(conv_seg);
      const bool was_flagged =
          (i < old_reviewed && i < old_flagged.size() && old_flagged[i]);
      const bool is_flagged =
          (combined_new_flagged && i < new_flagged.size() && new_flagged[i]);
      live_conversion_frozen_flagged_.push_back(was_flagged || is_flagged);
    }

    if (!live_conversion_frozen_split_offsets_.empty()) {
      std::vector<size_t> seg_char_ends;
      seg_char_ends.reserve(live_conversion_frozen_segments_.size());
      size_t cum_chars = 0;
      for (const Segment& seg : live_conversion_frozen_segments_) {
        cum_chars += seg.key_len();
        seg_char_ends.push_back(cum_chars);
      }
      std::vector<size_t> filtered_raw_splits;
      for (const composer::ChunkSpan& span :
           effective_composer->GetChunkSpans()) {
        const size_t end_char = span.preedit_start + span.preedit_len;
        if (std::binary_search(seg_char_ends.begin(), seg_char_ends.end(),
                               end_char)) {
          const size_t raw_end = span.raw_start + span.raw_len;
          if (std::binary_search(live_conversion_frozen_split_offsets_.begin(),
                                 live_conversion_frozen_split_offsets_.end(),
                                 raw_end)) {
            filtered_raw_splits.push_back(raw_end);
          }
        }
      }
      live_conversion_frozen_split_offsets_ = std::move(filtered_raw_splits);
    }
    live_conversion_last_review_toggles_.clear();
    const size_t diff_start_idx = live_conversion_frozen_alert_diffs_.size();
    if (!review_segments.live_alert_diffs().empty()) {
      for (const auto& diff : review_segments.live_alert_diffs()) {
        live_conversion_frozen_alert_diffs_.push_back(diff);
      }
    } else if (any_new_flagged) {
      const std::string& priority = cfg.live_conversion_auto_commit_priority;
      const bool zenzai_priority =
          (priority == "zenzai" || priority == "zenz");
      converter::Segments::LiveAlertSpanDiff cur;
      bool in_run = false;
      auto flush = [&]() {
        if (in_run && cur.zenzai_value != cur.gru_value) {
          live_conversion_frozen_alert_diffs_.push_back(std::move(cur));
        }
        cur = {};
        in_run = false;
      };
      for (size_t i = old_reviewed;
           i < review_segments.conversion_segments_size(); ++i) {
        const Segment& conv_seg = review_segments.conversion_segment(i);
        const bool is_flagged =
            (i < new_flagged.size() && new_flagged[i]);
        if (!is_flagged || conv_seg.candidates_size() < 2 ||
            (conv_seg.candidate(0).attributes &
             converter::Attribute::TYPING_CORRECTION) != 0) {
          flush();
          continue;
        }
        const std::string& c0 = conv_seg.candidate(0).value;
        const std::string& c1 = conv_seg.candidate(1).value;
        if (c0.empty() || c1.empty() || c0 == c1) {
          flush();
          continue;
        }
        cur.reading.append(conv_seg.key());
        cur.zenzai_value.append(zenzai_priority ? c0 : c1);
        cur.gru_value.append(zenzai_priority ? c1 : c0);
        in_run = true;
      }
      flush();
    }
    const size_t diff_end_idx = live_conversion_frozen_alert_diffs_.size();
    const size_t frozen_count = live_conversion_frozen_segments_.size();
    size_t search_cursor = old_reviewed;
    for (size_t di = diff_start_idx; di < diff_end_idx; ++di) {
      auto& diff = live_conversion_frozen_alert_diffs_[di];
      if (diff.left_label == "補正" || diff.reading.empty() ||
          diff.zenzai_value.empty() || diff.gru_value.empty() ||
          diff.zenzai_value == diff.gru_value) {
        continue;
      }
      for (size_t start_i = search_cursor; start_i < frozen_count;) {
        const Segment& start_seg = live_conversion_frozen_segments_[start_i];
        const size_t start_span =
            start_seg.candidates_size() > 0
                ? std::max<size_t>(
                      1, start_seg.candidate(0).effective_converted_segment_count())
                : 1;
        if (start_i >= live_conversion_frozen_flagged_.size() ||
            !live_conversion_frozen_flagged_[start_i] ||
            (start_seg.candidates_size() > 0 &&
             (start_seg.candidate(0).attributes &
              converter::Attribute::TYPING_CORRECTION) != 0)) {
          start_i += std::min(start_span, frozen_count - start_i);
          continue;
        }
        std::string acc_key;
        std::string acc_top;
        std::string acc_c1;
        size_t end_i = start_i;
        bool matched = false;
        while (end_i < frozen_count &&
               end_i < live_conversion_frozen_flagged_.size() &&
               live_conversion_frozen_flagged_[end_i]) {
          const Segment& fseg = live_conversion_frozen_segments_[end_i];
          if (fseg.candidates_size() > 0 &&
              (fseg.candidate(0).attributes &
               converter::Attribute::TYPING_CORRECTION) != 0) {
            break;
          }
          const size_t seg_span =
              fseg.candidates_size() > 0
                  ? std::max<size_t>(
                        1, fseg.candidate(0).effective_converted_segment_count())
                  : 1;
          const size_t next_end = std::min(end_i + seg_span, frozen_count);
          if (seg_span > 1 && fseg.candidates_size() > 0 &&
              !fseg.candidate(0).key.empty()) {
            acc_key.append(fseg.candidate(0).key);
          } else {
            acc_key.append(fseg.key());
          }
          const absl::string_view c0_val =
              fseg.candidates_size() > 0
                  ? absl::string_view(fseg.candidate(0).value)
                  : absl::string_view(fseg.key());
          const absl::string_view c1_val =
              fseg.candidates_size() >= 2
                  ? absl::string_view(fseg.candidate(1).value)
                  : c0_val;
          acc_top.append(c0_val);
          acc_c1.append(c1_val);
          end_i = next_end;
          if (acc_key == diff.reading) {
            matched = true;
            break;
          }
          if (acc_key.size() >= diff.reading.size()) {
            break;
          }
        }
        if (matched) {
          LiveReviewToggleEntry entry;
          entry.seg_start = start_i;
          entry.seg_end = end_i;
          entry.diff_index = di;
          entry.initial_zenzai_active = (acc_top == diff.zenzai_value);
          entry.original_segments.assign(
              live_conversion_frozen_segments_.begin() + start_i,
              live_conversion_frozen_segments_.begin() + end_i);
          entry.alternate_segments = entry.original_segments;

          const bool aligned_swappable =
              (acc_top == diff.zenzai_value && acc_c1 == diff.gru_value) ||
              (acc_top == diff.gru_value && acc_c1 == diff.zenzai_value);
          if (aligned_swappable) {
            for (Segment& alt_seg : entry.alternate_segments) {
              if (alt_seg.candidates_size() >= 2) {
                std::swap(*alt_seg.mutable_candidate(0),
                          *alt_seg.mutable_candidate(1));
              }
            }
          } else {
            // Unaligned multi-segment diff (e.g. GRU-priority cross-boundary
            // Zenzai suggestion): synthesize a single multi-slot candidate
            // covering [start_i, end_i) so indices stay aligned.
            Segment& alt_head = entry.alternate_segments[0];
            uint16_t lid = 0;
            uint16_t rid = 0;
            int32_t cost = 0;
            int32_t wcost = 0;
            int32_t structure_cost = 0;
            if (entry.original_segments[0].candidates_size() > 0) {
              const auto& c0 = entry.original_segments[0].candidate(0);
              lid = c0.lid;
              cost = c0.cost;
              wcost = c0.wcost;
              structure_cost = c0.structure_cost;
            }
            if (entry.original_segments.back().candidates_size() > 0) {
              rid = entry.original_segments.back().candidate(0).rid;
            }
            const std::string alt_val = entry.initial_zenzai_active
                                            ? diff.gru_value
                                            : diff.zenzai_value;
            alt_head.clear_candidates();
            converter::Candidate* cand = alt_head.add_candidate();
            cand->key = diff.reading;
            cand->content_key = diff.reading;
            cand->value = alt_val;
            cand->content_value = alt_val;
            cand->lid = lid;
            cand->rid = rid;
            cand->cost = cost;
            cand->wcost = wcost;
            cand->structure_cost = structure_cost;
            cand->converted_segment_count =
                static_cast<uint32_t>(end_i - start_i);
          }

          diff.left_label = "Zenz";
          diff.right_label = "GRU";
          diff.active_side = entry.initial_zenzai_active ? 1 : 2;
          live_conversion_last_review_toggles_.push_back(std::move(entry));
          search_cursor = end_i;
          break;
        }
        start_i += std::min(start_span, frozen_count - start_i);
      }
    }
    for (auto& td : typo_alert_diffs) {
      live_conversion_frozen_alert_diffs_.push_back(std::move(td));
    }
  }
  live_conversion_reviewed_count_ = live_conversion_frozen_segments_.size();
  return combined_new_flagged;
}

bool EngineConverter::PopPendingAutoCommit(
    const composer::Composer& composer,
    const commands::Context& context,
    size_t* consumed_key_chars,
    std::vector<size_t>* out_split_raw_offsets) {
  if (consumed_key_chars) {
    *consumed_key_chars = 0;
  }
  if (out_split_raw_offsets) {
    out_split_raw_offsets->clear();
  }
  if (!auto_commit_pending_ || live_conversion_frozen_segments_.empty()) {
    return false;
  }
  const GruPenaltyConfig root_cfg =
      config::GruConfigManager::GetCachedRootConfig();
  if (!root_cfg.enable_live_conversion_auto_commit) {
    auto_commit_pending_ = false;
    return false;
  }

  auto clear_frozen_and_cancel = [&]() {
    live_conversion_frozen_segments_.clear();
    live_conversion_frozen_flagged_.clear();
    live_conversion_frozen_alert_diffs_.clear();
    live_conversion_last_review_toggles_.clear();
    live_conversion_reviewed_count_ = 0;
    live_conversion_frozen_key_.clear();
    live_conversion_frozen_split_offsets_.clear();
    live_conversion_zenzai_alert_origin_chars_.reset();
    live_conversion_auto_commit_deferred_ = false;
    auto_commit_pending_ = false;
  };

  if (!live_conversion_active_ ||
      composer.GetCursor() != composer.GetLength()) {
    clear_frozen_and_cancel();
    return false;
  }

  std::optional<composer::Composer> effective_composer_storage;
  const composer::Composer* effective_composer = ApplyRawSplitOffsetsIfAny(
      composer, live_conversion_frozen_split_offsets_,
      &effective_composer_storage);

  if (!effective_composer->GetQueryForPrediction().starts_with(
          live_conversion_frozen_key_)) {
    clear_frozen_and_cancel();
    return false;
  }

  // Fallback review guard in case segments were not reviewed at freeze time.
  if (live_conversion_reviewed_count_ <
      live_conversion_frozen_segments_.size()) {
    if (ReviewNewlyFrozenLiveSegments(*effective_composer, context, &root_cfg,
                                      /*composer_already_split=*/true)) {
      auto_commit_pending_ = false;
      return false;
    }
  }

  std::string committed_value;
  std::string committed_key;
  size_t logical_frozen_segs = 0;
  for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
    const Segment& seg = live_conversion_frozen_segments_[i];
    if (seg.candidates_size() > 0) {
      const converter::Candidate& cand = seg.candidate(0);
      const size_t span =
          std::max<size_t>(1, cand.effective_converted_segment_count());
      if (!cand.value.empty()) {
        committed_value += cand.value;
        committed_key +=
            (span > 1 && !cand.key.empty()) ? cand.key : std::string(seg.key());
      }
      ++logical_frozen_segs;
      i += std::min(span, live_conversion_frozen_segments_.size() - i);
    } else {
      ++i;
    }
  }

  if (committed_value.empty()) {
    auto_commit_pending_ = false;
    return false;
  }

  ResetResult();
  result_.set_type(commands::Result::STRING);
  result_.set_value(committed_value);
  result_.set_key(committed_key);

  if (consumed_key_chars) {
    *consumed_key_chars = Util::CharsLen(live_conversion_frozen_key_);
  }

  // Submit to converter_ for user history and online learning
  Segments commit_segments;
  commit_segments.set_max_history_segments_size(
      std::max<size_t>(4, segments_.max_history_segments_size()));
  for (const Segment& hseg : segments_.history_segments()) {
    Segment* s = commit_segments.add_segment();
    *s = hseg;
  }
  commit_segments.set_preceding_text(segments_.preceding_text());
  for (size_t i = 0; i < live_conversion_frozen_segments_.size();) {
    const Segment& seg = live_conversion_frozen_segments_[i];
    if (seg.candidates_size() == 0) {
      ++i;
      continue;
    }
    const size_t span = std::max<size_t>(
        1, seg.candidate(0).effective_converted_segment_count());
    const size_t span_end =
        std::min(i + span, live_conversion_frozen_segments_.size());
    for (size_t k = i; k < span_end; ++k) {
      Segment* s = commit_segments.add_segment();
      *s = live_conversion_frozen_segments_[k];
      if (s->segment_type() == Segment::HISTORY ||
          s->segment_type() == Segment::SUBMITTED) {
        s->set_segment_type(Segment::FIXED_VALUE);
      }
      if (s->candidates_size() > 0) {
        s->mutable_candidate(0)->attributes |=
            (converter::Attribute::NO_HISTORY_LEARNING |
             converter::Attribute::NO_SUGGEST_LEARNING);
      }
    }
    i = span_end;
  }
  std::vector<size_t> cand_indices(logical_frozen_segs, 0);
  converter_->CommitSegments(&commit_segments, cand_indices);
  // Keep in-session Segment::HISTORY context via FinishConversion while
  // blocking persistent model/history updates from unconfirmed auto-commits.
  for (Segment& seg : commit_segments.conversion_segments()) {
    if (seg.candidates_size() > 0) {
      seg.mutable_candidate(0)->attributes |=
          (converter::Attribute::NO_HISTORY_LEARNING |
           converter::Attribute::NO_SUGGEST_LEARNING);
    }
  }

  commands::Context effective_ctx_storage;
  const commands::Context& effective_ctx =
      ResolveContextWithPrecedingText(context, &effective_ctx_storage);
  ConversionRequest::Options finish_options;
  finish_options.enable_user_history_for_conversion =
      conversion_preferences_.use_history;
  ConversionRequest finish_request =
      ConversionRequestBuilder()
          .SetRequestView(*request_)
          .SetContextView(effective_ctx)
          .SetConfigView(*config_)
          .SetOptions(std::move(finish_options))
          .Build();
  const size_t total_segs = logical_frozen_segs;
  converter_->FinishConversion(finish_request, &commit_segments);
  if (commit_segments.conversion_segments_size() == 0 &&
      commit_segments.history_segments_size() > 0) {
    bool all_history_type = true;
    for (size_t i = 0; i < commit_segments.history_segments_size(); ++i) {
      if (commit_segments.history_segment(i).segment_type() !=
          Segment::HISTORY) {
        all_history_type = false;
        break;
      }
    }
    if (all_history_type) {
      segments_.clear_history_segments();
      for (size_t i = 0; i < commit_segments.history_segments_size(); ++i) {
        Segment* s = segments_.insert_segment(i);
        *s = commit_segments.history_segment(i);
      }
    }
  }

  if (root_cfg.enable_conversion_stats) {
    const size_t total_chars = Util::CharsLen(committed_value);
    const std::string stats_path =
        config::GruConfigManager::GetConversionStatsPath();
    config::ConversionStatsManager::RecordLiveConversionCommit(
        total_segs, total_chars, committed_key, committed_value, stats_path);
  }

  if (out_split_raw_offsets) {
    *out_split_raw_offsets = std::move(live_conversion_frozen_split_offsets_);
  }
  AppendToSessionPrecedingText(committed_value);
  live_conversion_active_ = false;
  live_conversion_key_.clear();
  live_conversion_tail_.clear();
  segments_.clear_conversion_segments();
  candidate_list_.Clear();
  candidate_list_visible_ = false;
  state_ = COMPOSITION;
  live_conversion_frozen_segments_.clear();
  live_conversion_frozen_flagged_.clear();
  live_conversion_frozen_alert_diffs_.clear();
  live_conversion_last_review_toggles_.clear();
  live_conversion_reviewed_count_ = 0;
  live_conversion_frozen_key_.clear();
  live_conversion_frozen_split_offsets_.clear();
  live_conversion_zenzai_alert_origin_chars_.reset();
  live_conversion_auto_commit_deferred_ = false;
  auto_commit_pending_ = false;

  return true;
}

bool EngineConverter::ToggleLiveReviewCandidates() {
  if (!live_conversion_active_ || state_ != SUGGESTION ||
      live_conversion_last_review_toggles_.empty()) {
    return false;
  }
  bool toggled_any = false;
  for (auto& entry : live_conversion_last_review_toggles_) {
    const size_t expected_len = entry.seg_end - entry.seg_start;
    if (entry.seg_end > live_conversion_frozen_segments_.size() ||
        entry.original_segments.size() != expected_len ||
        entry.alternate_segments.size() != expected_len ||
        entry.diff_index >= live_conversion_frozen_alert_diffs_.size()) {
      continue;
    }
    entry.using_alternate = !entry.using_alternate;
    const auto& src = entry.using_alternate ? entry.alternate_segments
                                            : entry.original_segments;
    for (size_t k = 0; k < expected_len; ++k) {
      live_conversion_frozen_segments_[entry.seg_start + k] = src[k];
    }
    const bool zenzai_active = entry.using_alternate
                                   ? !entry.initial_zenzai_active
                                   : entry.initial_zenzai_active;
    auto& diff = live_conversion_frozen_alert_diffs_[entry.diff_index];
    diff.left_label = "Zenz";
    diff.right_label = "GRU";
    diff.active_side = zenzai_active ? 1 : 2;
    toggled_any = true;
  }
  if (!toggled_any) {
    return false;
  }
  if (config::GruConfigManager::GetCachedRootConfig()
          .enable_live_conversion_auto_commit) {
    live_conversion_zenzai_alert_origin_chars_.reset();
    live_conversion_auto_commit_deferred_ = false;
    auto_commit_pending_ = true;
  }
  return true;
}

void EngineConverter::UpdateLastContext(const commands::Context& context,
                                          bool preserve_preceding_text) {
  if (context.has_preceding_text()) {
    if (context.preceding_text().empty()) {
      live_session_preceding_text_.clear();
    } else {
      live_session_preceding_text_.assign(context.preceding_text().data(),
                                          context.preceding_text().size());
      TrimSessionPrecedingText();
    }
  }
  if (&context == &last_context_) {
    return;
  }
  if (preserve_preceding_text && !context.has_preceding_text() &&
      last_context_.has_preceding_text()) {
    if (context.ByteSizeLong() == 0) {
      return;
    }
    const std::string saved_preceding = last_context_.preceding_text();
    last_context_ = context;
    last_context_.set_preceding_text(saved_preceding);
    return;
  }
  if (context.ByteSizeLong() > 0 || !preserve_preceding_text) {
    last_context_ = context;
  }
}

void EngineConverter::TrimSessionPrecedingText() {
  constexpr size_t kMaxSessionPrecedingChars = 128;
  const size_t char_len = Util::CharsLen(live_session_preceding_text_);
  if (char_len > kMaxSessionPrecedingChars) {
    live_session_preceding_text_ = std::string(Util::Utf8SubString(
        live_session_preceding_text_, char_len - kMaxSessionPrecedingChars,
        kMaxSessionPrecedingChars));
  }
}

void EngineConverter::AppendToSessionPrecedingText(absl::string_view text) {
  if (text.empty()) {
    return;
  }
  live_session_preceding_text_.append(text.data(), text.size());
  TrimSessionPrecedingText();
  if (last_context_.has_preceding_text()) {
    last_context_.set_preceding_text(live_session_preceding_text_);
  }
}

const commands::Context& EngineConverter::ResolveContextWithPrecedingText(
    const commands::Context& context, commands::Context* storage) const {
  if (context.has_preceding_text() || storage == nullptr) {
    return context;
  }
  if (last_context_.has_preceding_text()) {
    *storage = context;
    storage->set_preceding_text(last_context_.preceding_text());
    return *storage;
  }
  if (!live_session_preceding_text_.empty()) {
    *storage = context;
    storage->set_preceding_text(live_session_preceding_text_);
    return *storage;
  }
  return context;
}

// Sets request type and update the engine_converter's state
void EngineConverter::SetRequestType(
    ConversionRequest::RequestType request_type,
    ConversionRequest::Options& options) {
  request_type_ = request_type;
  options.request_type = request_type;
}

}  // namespace engine
}  // namespace mozc
