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

#include "zenzai/segment_aligner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "base/strings/japanese.h"
#include "base/util.h"
#include "converter/converter_util.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "request/conversion_request.h"

namespace mozc {
namespace zenzai {
namespace {

constexpr size_t kMaxCandidatesPerSegmentForDp = 16;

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

std::optional<std::vector<std::string>> AlignByCandidateDp(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text) {
  const size_t num_segs = span_end - span_start;
  struct DpState {
    size_t score = std::numeric_limits<size_t>::max();
    std::vector<std::string> values;
  };

  absl::flat_hash_map<size_t, DpState> dp;
  dp[0] = DpState{0, {}};

  for (size_t i = 0; i < num_segs; ++i) {
    const Segment& seg = segments.segment(span_start + i);
    const size_t n_cand =
        std::min(seg.candidates_size(), kMaxCandidatesPerSegmentForDp);
    absl::flat_hash_map<size_t, DpState> next_dp;

    for (const auto& [pos, state] : dp) {
      for (size_t j = 0; j < n_cand; ++j) {
        const absl::string_view val = seg.candidate(j).value;
        if (val.empty()) {
          continue;
        }
        if (pos + val.size() > output_text.size()) {
          continue;
        }
        if (output_text.substr(pos, val.size()) != val) {
          continue;
        }
        const size_t next_pos = pos + val.size();
        const size_t next_score = state.score + j;
        auto it = next_dp.find(next_pos);
        if (it == next_dp.end() || next_score < it->second.score) {
          DpState next_state;
          next_state.score = next_score;
          next_state.values = state.values;
          next_state.values.emplace_back(val);
          next_dp[next_pos] = std::move(next_state);
        }
      }
    }

    if (next_dp.empty()) {
      return std::nullopt;
    }
    dp = std::move(next_dp);
  }

  auto final_it = dp.find(output_text.size());
  if (final_it == dp.end() || final_it->second.values.size() != num_segs) {
    return std::nullopt;
  }
  return std::move(final_it->second.values);
}

// Finds a deterministic anchor-based split using pure-kana segment keys or
// trailing hiragana particles/okurigana shared with segment keys.
std::optional<std::vector<std::string>> AlignByKanaAnchors(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text) {
  const size_t num_segs = span_end - span_start;
  std::vector<std::string> out_chars;
  for (ConstChar32Iterator iter(output_text); !iter.Done(); iter.Next()) {
    std::string ch;
    Util::CodepointToUtf8Append(iter.Get(), &ch);
    out_chars.push_back(std::move(ch));
  }
  if (out_chars.size() < num_segs) {
    return std::nullopt;
  }

  std::vector<std::string> norm_out_chars;
  norm_out_chars.reserve(out_chars.size());
  for (const auto& ch : out_chars) {
    norm_out_chars.push_back(japanese::KatakanaToHiragana(ch));
  }

  auto split_chars = [](absl::string_view text) {
    std::vector<std::string> chars;
    for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
      std::string ch;
      Util::CodepointToUtf8Append(iter.Get(), &ch);
      chars.push_back(std::move(ch));
    }
    return chars;
  };

  std::vector<std::vector<std::string>> seg_key_chars(num_segs);
  for (size_t i = 0; i < num_segs; ++i) {
    seg_key_chars[i] = split_chars(segments.segment(span_start + i).key());
    if (seg_key_chars[i].empty()) {
      return std::nullopt;
    }
  }

  // Greedily locate unambiguous boundary positions using trailing kana suffixes
  // of segment i-1 (e.g. particles/okurigana) or full-kana segment keys.
  std::vector<size_t> boundaries;
  boundaries.reserve(num_segs + 1);
  boundaries.push_back(0);

  size_t cursor = 0;
  for (size_t i = 0; i + 1 < num_segs; ++i) {
    const auto& key_chars = seg_key_chars[i];
    const size_t remaining_segs = num_segs - (i + 1);
    const size_t min_end = cursor + 1;
    const size_t max_end = out_chars.size() - remaining_segs;
    if (min_end > max_end) {
      return std::nullopt;
    }

    // Check if the current segment's full reading appears as literal kana at
    // cursor (e.g. a hiragana/katakana function segment).
    bool found = false;
    size_t chosen_end = 0;
    if (cursor + key_chars.size() <= max_end) {
      bool exact_kana_here = true;
      for (size_t k = 0; k < key_chars.size(); ++k) {
        if (norm_out_chars[cursor + k] !=
            japanese::KatakanaToHiragana(key_chars[k])) {
          exact_kana_here = false;
          break;
        }
      }
      if (exact_kana_here) {
        chosen_end = cursor + key_chars.size();
        found = true;
      }
    }

    // Otherwise look for a trailing kana anchor from key_chars[last] (must be
    // hiragana and match a unique or earliest plausible end position).
    if (!found) {
      const std::string& last_k = key_chars.back();
      if (Util::IsScriptType(last_k, Util::HIRAGANA)) {
        // Count how many candidate positions in [min_end, max_end] end with
        // last_k (preferring trailing 2-char suffix if available, else 1-char).
        std::vector<size_t> matches;
        const size_t expected_end =
            std::min(max_end, std::max(min_end, cursor + key_chars.size()));
        for (size_t cand_end = min_end; cand_end <= max_end; ++cand_end) {
          if (norm_out_chars[cand_end - 1] == last_k) {
            // Also check trailing 2 chars if segment has >= 2 hiragana at end.
            if (key_chars.size() >= 2 && cand_end - cursor >= 2 &&
                Util::IsScriptType(key_chars[key_chars.size() - 2],
                                   Util::HIRAGANA)) {
              if (norm_out_chars[cand_end - 2] !=
                  key_chars[key_chars.size() - 2]) {
                continue;
              }
            }
            matches.push_back(cand_end);
          }
        }
        if (matches.size() == 1) {
          chosen_end = matches[0];
          found = true;
        } else if (matches.size() > 1) {
          // Only accept if one match sits cleanly near expected_end and
          // strictly dominates others by distance, or if next segment starts
          // with a matching kana anchor.
          const std::string& next_first_k = seg_key_chars[i + 1].front();
          std::vector<size_t> filtered;
          for (size_t m : matches) {
            if (m < out_chars.size() &&
                norm_out_chars[m] ==
                    japanese::KatakanaToHiragana(next_first_k)) {
              filtered.push_back(m);
            }
          }
          if (filtered.size() == 1) {
            chosen_end = filtered[0];
            found = true;
          } else {
            (void)expected_end;
          }
        }
      }
    }

    if (!found) {
      return std::nullopt;
    }
    boundaries.push_back(chosen_end);
    cursor = chosen_end;
  }
  boundaries.push_back(out_chars.size());

  std::vector<std::string> result;
  result.reserve(num_segs);
  for (size_t i = 0; i < num_segs; ++i) {
    std::string piece;
    for (size_t pos = boundaries[i]; pos < boundaries[i + 1]; ++pos) {
      piece.append(out_chars[pos]);
    }
    if (piece.empty()) {
      return std::nullopt;
    }
    result.push_back(std::move(piece));
  }
  return result;
}

}  // namespace

std::optional<std::vector<std::string>> AlignToExistingSegments(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text) {
  if (span_start >= span_end || span_end > segments.segments_size() ||
      output_text.empty()) {
    return std::nullopt;
  }

  const size_t num_segs = span_end - span_start;
  if (num_segs == 1) {
    return std::vector<std::string>{std::string(output_text)};
  }

  // 1. Fast path: check current top-1 concatenation.
  std::string top1_concat;
  std::vector<std::string> top1_values;
  top1_values.reserve(num_segs);
  bool all_have_top1 = true;
  for (size_t i = span_start; i < span_end; ++i) {
    const Segment& seg = segments.segment(i);
    if (seg.candidates_size() == 0) {
      all_have_top1 = false;
      break;
    }
    top1_concat.append(seg.candidate(0).value);
    top1_values.push_back(seg.candidate(0).value);
  }
  if (all_have_top1 && top1_concat == output_text) {
    return top1_values;
  }

  // 2. DP over existing Mozc candidates per segment.
  if (auto dp_aligned =
          AlignByCandidateDp(segments, span_start, span_end, output_text);
      dp_aligned.has_value()) {
    return dp_aligned;
  }

  // 3. Deterministic kana-anchor boundary alignment.
  return AlignByKanaAnchors(segments, span_start, span_end, output_text);
}

std::optional<std::vector<uint8_t>> ProposeResizeForOutput(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text,
    const ImmutableConverterInterface* immutable_converter) {
  if (span_start >= span_end || span_end > segments.segments_size() ||
      output_text.empty()) {
    return std::nullopt;
  }
  const size_t num_segs = span_end - span_start;
  if (num_segs <= 1) {
    return std::nullopt;
  }

  std::string total_key;
  std::vector<uint8_t> default_sizes;
  default_sizes.reserve(num_segs);
  size_t total_char_len = 0;

  for (size_t i = span_start; i < span_end; ++i) {
    const Segment& seg = segments.segment(i);
    const size_t seg_chars = Util::CharsLen(seg.key());
    if (seg_chars == 0 || seg_chars > 255) {
      return std::nullopt;
    }
    total_key.append(seg.key());
    default_sizes.push_back(static_cast<uint8_t>(seg_chars));
    total_char_len += seg_chars;
  }

  if (total_char_len == 0 || total_char_len > 255) {
    return std::nullopt;
  }

  size_t conv_char_offset = 0;
  for (size_t i = segments.history_segments_size(); i < span_start; ++i) {
    conv_char_offset += Util::CharsLen(segments.segment(i).key());
  }
  const std::vector<std::pair<size_t, size_t>> target_atomic_spans =
      converter::SliceAtomicRomajiSpans(segments.atomic_romaji_spans(),
                                        conv_char_offset, total_char_len);

  // First try to discover matching inner_segments from ImmutableConverter so we
  // preserve fine-grained segment boundaries whenever Mozc knows them.
  if (immutable_converter != nullptr && total_char_len <= 60) {
    Segments tmp_segments;
    for (size_t i = 0; i < span_start; ++i) {
      Segment* copy_seg = tmp_segments.add_segment();
      *copy_seg = segments.segment(i);
      copy_seg->set_segment_type(Segment::FIXED_VALUE);
    }
    Segment* target_seg = tmp_segments.add_segment();
    target_seg->set_key(total_key);
    target_seg->set_segment_type(Segment::FREE);
    tmp_segments.set_atomic_romaji_spans(converter::SliceAtomicRomajiSpans(
        segments.atomic_romaji_spans(), 0,
        conv_char_offset + total_char_len));

    ConversionOptions options;
    options.request_type = RequestType::PREDICTION;
    options.create_partial_candidates = false;
    options.max_conversion_candidates_size = 12;

    if (immutable_converter->Convert(options, &tmp_segments) &&
        tmp_segments.segments_size() > span_start) {
      const Segment& sim_seg = tmp_segments.segment(span_start);
      for (int i = 0; i < sim_seg.candidates_size(); ++i) {
        const Segment::Candidate& cand = sim_seg.candidate(i);
        if (cand.value != output_text) {
          continue;
        }
        std::vector<uint8_t> cand_sizes;
        size_t sum = 0;
        for (const auto& inner : cand.inner_segments()) {
          const size_t len = Util::CharsLen(inner.GetKey());
          if (len == 0 || len > 255) {
            cand_sizes.clear();
            break;
          }
          cand_sizes.push_back(static_cast<uint8_t>(len));
          sum += len;
        }
        if (!cand_sizes.empty() && sum == total_char_len &&
            cand_sizes.size() <= 8 && cand_sizes != default_sizes &&
            !SplitsAtomicSpan(cand_sizes, target_atomic_spans)) {
          return cand_sizes;
        }
      }
    }
  }

  // Fallback: merge the unaligned span into 1 segment so Zenzai's exact text
  // can be cleanly surfaced as the top-1 candidate without key/value mismatch.
  return std::vector<uint8_t>{static_cast<uint8_t>(total_char_len)};
}

}  // namespace zenzai
}  // namespace mozc
