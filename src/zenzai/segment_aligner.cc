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
#include "absl/types/span.h"
#include "base/strings/japanese.h"
#include "base/strings/unicode.h"
#include "base/util.h"
#include "converter/converter_util.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "request/conversion_request.h"

namespace mozc {
namespace zenzai {
namespace {

constexpr size_t kMaxCandidatesPerSegmentForDp = 64;

void SplitUtf8Codepoints(absl::string_view text, std::vector<char32_t>* cps,
                         std::vector<size_t>* byte_offsets) {
  cps->clear();
  if (byte_offsets != nullptr) {
    byte_offsets->clear();
    byte_offsets->push_back(0);
  }
  size_t byte_pos = 0;
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    cps->push_back(iter.Get());
    if (byte_offsets != nullptr) {
      const size_t char_len =
          byte_pos < text.size()
              ? std::min<size_t>(strings::OneCharLen(text[byte_pos]),
                                 text.size() - byte_pos)
              : 0;
      byte_pos += char_len;
      byte_offsets->push_back(byte_pos);
    }
  }
}

inline char32_t NormalizeKanaCodepoint(char32_t cp) {
  if ((cp >= 0x30A1 && cp <= 0x30F6) || cp == 0x30FD || cp == 0x30FE) {
    return cp - 0x60;
  }
  return cp;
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

std::optional<std::vector<std::string>> AlignByCandidateDp(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text) {
  const size_t num_segs = span_end - span_start;
  struct DpState {
    size_t score = std::numeric_limits<size_t>::max();
    size_t prev_pos = 0;
    size_t piece_start = 0;
    size_t piece_len = 0;
  };

  std::vector<absl::flat_hash_map<size_t, DpState>> layers(num_segs + 1);
  layers[0][0] = DpState{0, 0, 0, 0};

  for (size_t i = 0; i < num_segs; ++i) {
    const Segment& seg = segments.segment(span_start + i);
    const size_t n_cand =
        std::min(seg.candidates_size(), kMaxCandidatesPerSegmentForDp);
    auto& next_dp = layers[i + 1];

    for (const auto& [pos, state] : layers[i]) {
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
          next_dp[next_pos] = DpState{next_score, pos, pos, val.size()};
        }
      }
    }

    if (next_dp.empty()) {
      return std::nullopt;
    }
  }

  auto final_it = layers[num_segs].find(output_text.size());
  if (final_it == layers[num_segs].end()) {
    return std::nullopt;
  }

  std::vector<std::string> values(num_segs);
  size_t cur_pos = output_text.size();
  for (size_t i = num_segs; i > 0; --i) {
    const DpState& st = layers[i].at(cur_pos);
    values[i - 1].assign(output_text.substr(st.piece_start, st.piece_len));
    cur_pos = st.prev_pos;
  }
  return values;
}

// Finds an alignment combining Mozc candidates, exact kana reading matches,
// trailing/leading hiragana boundary anchors, and a bounded unanchored bridge
// strictly between strongly anchored segments. Avoids false-positive alignments
// on completely unanchored kanji compounds or mid-Katakana splits.
std::optional<std::vector<std::string>> AlignByHybridAnchorDp(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text) {
  const size_t num_segs = span_end - span_start;
  std::vector<char32_t> out_chars;
  std::vector<size_t> out_byte_offsets;
  SplitUtf8Codepoints(output_text, &out_chars, &out_byte_offsets);
  const size_t out_len = out_chars.size();
  if (out_len < num_segs) {
    return std::nullopt;
  }

  std::vector<char32_t> norm_out_chars(out_len);
  std::vector<uint8_t> out_is_katakana(out_len, 0);
  for (size_t i = 0; i < out_len; ++i) {
    norm_out_chars[i] = NormalizeKanaCodepoint(out_chars[i]);
    out_is_katakana[i] =
        (Util::GetScriptType(out_chars[i]) == Util::KATAKANA) ? 1 : 0;
  }

  std::vector<std::vector<char32_t>> seg_key_chars(num_segs);
  std::vector<std::vector<char32_t>> seg_norm_key_chars(num_segs);
  for (size_t i = 0; i < num_segs; ++i) {
    SplitUtf8Codepoints(segments.segment(span_start + i).key(),
                        &seg_key_chars[i], nullptr);
    if (seg_key_chars[i].empty()) {
      return std::nullopt;
    }
    seg_norm_key_chars[i].reserve(seg_key_chars[i].size());
    for (char32_t cp : seg_key_chars[i]) {
      seg_norm_key_chars[i].push_back(NormalizeKanaCodepoint(cp));
    }
  }

  auto encode_key = [](size_t pos, bool prev_weak, bool prev_strong) -> size_t {
    return (pos << 2) | (prev_weak ? 2 : 0) | (prev_strong ? 1 : 0);
  };
  auto key_pos = [](size_t k) -> size_t { return k >> 2; };
  auto key_prev_weak = [](size_t k) -> bool { return (k & 2) != 0; };
  auto key_prev_strong = [](size_t k) -> bool { return (k & 1) != 0; };

  struct DpVal {
    size_t cost = std::numeric_limits<size_t>::max();
    size_t strong_count = 0;
    size_t anchored_count = 0;
    size_t prev_key = 0;
    size_t piece_start = 0;
    size_t piece_len = 0;
  };

  auto boundary_splits_katakana = [&](size_t b) {
    return b > 0 && b < out_len && out_is_katakana[b - 1] && out_is_katakana[b];
  };

  std::vector<absl::flat_hash_map<size_t, DpVal>> layers(num_segs + 1);
  layers[0][encode_key(0, false, false)] = DpVal{0, 0, 0, 0, 0, 0};

  for (size_t i = 0; i < num_segs; ++i) {
    const Segment& seg = segments.segment(span_start + i);
    const auto& key_chars = seg_key_chars[i];
    const auto& norm_key = seg_norm_key_chars[i];
    const size_t remaining_segs = num_segs - (i + 1);
    const size_t n_cand =
        std::min(seg.candidates_size(), kMaxCandidatesPerSegmentForDp);

    auto& next_dp = layers[i + 1];
    auto update_state = [&](size_t next_key, size_t cost, size_t strong_count,
                            size_t anchored_count, size_t prev_key,
                            size_t piece_start, size_t piece_len) {
      auto it = next_dp.find(next_key);
      if (it == next_dp.end() || cost < it->second.cost) {
        next_dp[next_key] = DpVal{cost, strong_count, anchored_count, prev_key,
                                  piece_start, piece_len};
      }
    };

    for (const auto& [state_key, state_val] : layers[i]) {
      const size_t pos = key_pos(state_key);
      const bool prev_weak = key_prev_weak(state_key);
      const bool prev_strong = key_prev_strong(state_key);
      const size_t min_end = pos + 1;
      const size_t max_end = out_len - remaining_segs;
      if (min_end > max_end) {
        continue;
      }

      // Check every plausible end char position [min_end, max_end].
      // Track best candidate index at each candidate byte end first.
      const size_t start_byte = out_byte_offsets[pos];
      absl::flat_hash_map<size_t, size_t> best_cand_rank_for_end;
      for (size_t j = 0; j < n_cand; ++j) {
        const absl::string_view val = seg.candidate(j).value;
        if (val.empty() || start_byte + val.size() > output_text.size()) {
          continue;
        }
        if (output_text.substr(start_byte, val.size()) != val) {
          continue;
        }
        const size_t target_byte = start_byte + val.size();
        // Locate character end matching target_byte.
        auto it = std::lower_bound(out_byte_offsets.begin() + min_end,
                                   out_byte_offsets.begin() + max_end + 1,
                                   target_byte);
        if (it != out_byte_offsets.begin() + max_end + 1 &&
            *it == target_byte) {
          const size_t char_end =
              static_cast<size_t>(it - out_byte_offsets.begin());
          if (i + 1 == num_segs && char_end != out_len) {
            continue;
          }
          best_cand_rank_for_end.try_emplace(char_end, j);
        }
      }

      for (size_t cand_end = (i + 1 == num_segs ? out_len : min_end);
           cand_end <= max_end; ++cand_end) {
        const size_t piece_chars = cand_end - pos;
        const size_t piece_len = out_byte_offsets[cand_end] - start_byte;
        const absl::string_view piece =
            output_text.substr(start_byte, piece_len);

        // Mode A: Mozc candidate match (can follow any state, even kWeakBridge).
        if (auto cand_it = best_cand_rank_for_end.find(cand_end);
            cand_it != best_cand_rank_for_end.end()) {
          update_state(encode_key(cand_end, false, true),
                       state_val.cost + cand_it->second,
                       state_val.strong_count + 1,
                       state_val.anchored_count + 1, state_key, start_byte,
                       piece_len);
          continue;
        }

        // Non-candidate modes cannot split inside contiguous Katakana.
        const bool cuts_katakana =
            (i + 1 < num_segs && boundary_splits_katakana(cand_end));

        // Mode B: Exact normalized full kana key match (works for pure kana/
        // katakana/function segments). Never splits contiguous Katakana.
        if (!cuts_katakana && piece_chars == norm_key.size()) {
          bool exact_kana = true;
          for (size_t k = 0; k < norm_key.size(); ++k) {
            if (norm_out_chars[pos + k] != norm_key[k]) {
              exact_kana = false;
              break;
            }
          }
          if (exact_kana) {
            update_state(encode_key(cand_end, false, true),
                         state_val.cost + 20, state_val.strong_count + 1,
                         state_val.anchored_count + 1, state_key, start_byte,
                         piece_len);
            continue;
          }
        }

        // If the previous segment split contiguous Katakana, require the
        // current segment to anchor via Mode A or Mode B rather than letting
        // weak heuristics bisect a Katakana word (e.g. "バイ" + "タ公式とは").
        const bool prev_splits_katakana =
            (i > 0 && boundary_splits_katakana(pos));

        // If the previous segment was an unanchored weak bridge, this segment
        // MUST be strongly anchored via Mode A or Mode B.
        if (prev_splits_katakana || prev_weak) {
          continue;
        }

        // Mode C: Hiragana suffix / next-leading kana boundary anchor.
        size_t trailing_hiragana_match_len = 0;
        const bool trailing_hiragana_ok = [&]() {
          if (cuts_katakana) {
            return false;
          }
          const char32_t last_k = key_chars.back();
          if (Util::GetScriptType(last_k) != Util::HIRAGANA) {
            return false;
          }
          if (norm_out_chars[cand_end - 1] != last_k) {
            return false;
          }
          trailing_hiragana_match_len = 1;
          if (key_chars.size() >= 2 && piece_chars >= 2 &&
              Util::GetScriptType(key_chars[key_chars.size() - 2]) ==
                  Util::HIRAGANA &&
              norm_out_chars[cand_end - 2] ==
                  key_chars[key_chars.size() - 2]) {
            trailing_hiragana_match_len = 2;
          }
          // Bound surface length expansion relative to reading length.
          return piece_chars <= std::max<size_t>(2, key_chars.size() * 2 + 2);
        }();

        const bool next_leading_hiragana_ok = [&]() {
          if (cuts_katakana || i + 1 >= num_segs) {
            return false;
          }
          const char32_t next_first = seg_key_chars[i + 1].front();
          return Util::GetScriptType(next_first) == Util::HIRAGANA &&
                 cand_end < out_len &&
                 norm_out_chars[cand_end] == seg_norm_key_chars[i + 1].front();
        }();

        const bool self_leading_hiragana_ok = [&]() {
          const char32_t first_k = key_chars.front();
          return Util::GetScriptType(first_k) == Util::HIRAGANA &&
                 norm_out_chars[pos] == norm_key.front();
        }();

        if (trailing_hiragana_ok &&
            (i + 1 == num_segs || next_leading_hiragana_ok || prev_strong ||
             self_leading_hiragana_ok || trailing_hiragana_match_len >= 2 ||
             i == 0)) {
          const size_t len_diff =
              piece_chars > key_chars.size() ? piece_chars - key_chars.size()
                                             : key_chars.size() - piece_chars;
          const size_t next_bonus = next_leading_hiragana_ok ? 0 : 12;
          const size_t two_char_bonus =
              trailing_hiragana_match_len >= 2 ? 0 : 12;
          update_state(encode_key(cand_end, false, false),
                       state_val.cost + 80 + next_bonus + two_char_bonus +
                           len_diff * 4,
                       state_val.strong_count,
                       state_val.anchored_count + (i + 1 < num_segs ? 1 : 0),
                       state_key, start_byte, piece_len);
          continue;
        }

        // Last segment whose left boundary was already anchored by the previous
        // segment: allow non-particle/bounded surface remainder.
        if (i + 1 == num_segs && state_val.anchored_count >= num_segs - 1 &&
            piece_chars <= std::max<size_t>(2, key_chars.size() * 2 + 2) &&
            !(key_chars.size() == 1 &&
              Util::GetScriptType(key_chars.front()) == Util::HIRAGANA &&
              Util::IsScriptType(piece, Util::KANJI))) {
          const size_t len_diff =
              piece_chars > key_chars.size() ? piece_chars - key_chars.size()
                                             : key_chars.size() - piece_chars;
          update_state(encode_key(cand_end, false, false),
                       state_val.cost + 140 + len_diff * 4,
                       state_val.strong_count, state_val.anchored_count,
                       state_key, start_byte, piece_len);
          continue;
        }

        if (prev_strong && next_leading_hiragana_ok &&
            piece_chars <= std::max<size_t>(2, key_chars.size() * 2)) {
          const size_t len_diff =
              piece_chars > key_chars.size() ? piece_chars - key_chars.size()
                                             : key_chars.size() - piece_chars;
          update_state(encode_key(cand_end, false, false),
                       state_val.cost + 110 + len_diff * 4,
                       state_val.strong_count,
                       state_val.anchored_count + (i + 1 < num_segs ? 1 : 0),
                       state_key, start_byte, piece_len);
          continue;
        }

        // Mode D: Single unanchored intermediate bridge strictly sandwiched
        // between two strongly anchored segments. When the reading ends in
        // hiragana (okurigana/particle), only allow single-character stem
        // bridges (e.g. "おいしい" -> "旨"), blocking multi-kanji splits that
        // swallow adjacent morphemes (e.g. "ばいた" -> "陪多").
        const bool allows_weak_bridge =
            Util::GetScriptType(key_chars.back()) != Util::HIRAGANA ||
            piece_chars == 1;
        if (i > 0 && i + 1 < num_segs && prev_strong && allows_weak_bridge &&
            piece_chars <= std::max<size_t>(3, key_chars.size() * 2)) {
          const size_t len_diff =
              piece_chars > key_chars.size() ? piece_chars - key_chars.size()
                                             : key_chars.size() - piece_chars;
          update_state(encode_key(cand_end, true, false),
                       state_val.cost + 500 + len_diff * 8,
                       state_val.strong_count, state_val.anchored_count,
                       state_key, start_byte, piece_len);
        }
      }
    }

    if (next_dp.empty()) {
      return std::nullopt;
    }
  }

  size_t best_key = 0;
  const DpVal* best = nullptr;
  for (const auto& [key, val] : layers[num_segs]) {
    if (key_pos(key) != out_len || key_prev_weak(key)) {
      continue;
    }
    if (val.strong_count == 0 && val.anchored_count < num_segs - 1) {
      continue;
    }
    if (best == nullptr || val.cost < best->cost) {
      best = &val;
      best_key = key;
    }
  }
  if (best == nullptr) {
    return std::nullopt;
  }

  std::vector<std::string> values(num_segs);
  size_t cur_key = best_key;
  for (size_t i = num_segs; i > 0; --i) {
    const DpVal& st = layers[i].at(cur_key);
    values[i - 1].assign(output_text.substr(st.piece_start, st.piece_len));
    cur_key = st.prev_key;
  }
  return values;
}

}  // namespace

std::vector<AlignedDiffChunk> ComputeSegmentDiffChunks(
    absl::Span<const std::string> seg_draft_texts,
    absl::string_view output_text) {
  const size_t num_segs = seg_draft_texts.size();
  if (num_segs == 0) {
    return {};
  }

  std::vector<char32_t> draft_chars;
  std::vector<size_t> draft_char_seg;

  for (size_t s = 0; s < num_segs; ++s) {
    for (ConstChar32Iterator iter(seg_draft_texts[s]); !iter.Done();
         iter.Next()) {
      draft_chars.push_back(iter.Get());
      draft_char_seg.push_back(s);
    }
  }

  std::vector<char32_t> out_chars;
  std::vector<size_t> out_byte_offsets;
  SplitUtf8Codepoints(output_text, &out_chars, &out_byte_offsets);

  const size_t nd = draft_chars.size();
  const size_t no = out_chars.size();
  if (nd == 0 || no == 0 || nd * no > 50000) {
    std::string combined_draft;
    for (const auto& t : seg_draft_texts) {
      combined_draft.append(t);
    }
    if (combined_draft == output_text) {
      return {};
    }
    return {AlignedDiffChunk{0, num_segs - 1, std::string(output_text)}};
  }

  // Edit-distance DP (match=0, substitute/delete/insert=2) to localize diffs
  // between unchanged prefix, middle, and suffix anchor segments.
  enum class Op : uint8_t { kMatch, kSub, kDel, kIns };
  const size_t cols = no + 1;
  std::vector<uint32_t> cost((nd + 1) * cols, 0);
  std::vector<Op> op((nd + 1) * cols, Op::kMatch);

  for (size_t i = 1; i <= nd; ++i) {
    cost[i * cols] = static_cast<uint32_t>(i * 2);
    op[i * cols] = Op::kDel;
  }
  for (size_t j = 1; j <= no; ++j) {
    cost[j] = static_cast<uint32_t>(j * 2);
    op[j] = Op::kIns;
  }

  for (size_t i = 1; i <= nd; ++i) {
    for (size_t j = 1; j <= no; ++j) {
      const bool eq = (draft_chars[i - 1] == out_chars[j - 1]);
      const uint32_t diag = cost[(i - 1) * cols + (j - 1)] + (eq ? 0 : 2);
      const uint32_t del = cost[(i - 1) * cols + j] + 2;
      const uint32_t ins = cost[i * cols + (j - 1)] + 2;

      uint32_t best = diag;
      Op best_op = eq ? Op::kMatch : Op::kSub;
      if (del < best) {
        best = del;
        best_op = Op::kDel;
      }
      if (ins < best) {
        best = ins;
        best_op = Op::kIns;
      }
      cost[i * cols + j] = best;
      op[i * cols + j] = best_op;
    }
  }

  struct Step {
    Op type;
    size_t i;  // Draft char index before step.
    size_t j;  // Output char index before step.
  };
  std::vector<Step> steps;
  steps.reserve(nd + no);
  size_t ci = nd;
  size_t cj = no;
  while (ci > 0 || cj > 0) {
    const Op step_op = op[ci * cols + cj];
    switch (step_op) {
      case Op::kMatch:
      case Op::kSub:
        --ci;
        --cj;
        steps.push_back(Step{step_op, ci, cj});
        break;
      case Op::kDel:
        --ci;
        steps.push_back(Step{step_op, ci, cj});
        break;
      case Op::kIns:
        --cj;
        steps.push_back(Step{step_op, ci, cj});
        break;
    }
  }
  std::reverse(steps.begin(), steps.end());

  // Partition DP operations cleanly across segments [0..num_segs-1].
  // Insertions at segment boundaries are attached to an adjacent dirty segment
  // when available (otherwise to the preceding segment, or seg 0 at start).
  std::vector<bool> seg_dirty(num_segs, false);
  for (const Step& st : steps) {
    if (st.type == Op::kSub || st.type == Op::kDel) {
      seg_dirty[draft_char_seg[st.i]] = true;
    }
  }

  std::vector<size_t> seg_out_start(num_segs, no);
  std::vector<size_t> seg_out_end(num_segs, 0);
  auto assign_out_char = [&](size_t s, size_t out_pos) {
    seg_out_start[s] = std::min(seg_out_start[s], out_pos);
    seg_out_end[s] = std::max(seg_out_end[s], out_pos + 1);
  };
  auto mark_out_cursor = [&](size_t s, size_t out_pos) {
    seg_out_start[s] = std::min(seg_out_start[s], out_pos);
    seg_out_end[s] = std::max(seg_out_end[s], out_pos);
  };

  for (const Step& st : steps) {
    if (st.type == Op::kMatch || st.type == Op::kSub) {
      assign_out_char(draft_char_seg[st.i], st.j);
    } else if (st.type == Op::kDel) {
      mark_out_cursor(draft_char_seg[st.i], st.j);
    } else {
      // Op::kIns at draft position st.i.
      size_t owner = 0;
      if (st.i == 0) {
        owner = 0;
      } else if (st.i >= nd) {
        owner = num_segs - 1;
      } else {
        const size_t left = draft_char_seg[st.i - 1];
        const size_t right = draft_char_seg[st.i];
        if (left == right) {
          owner = left;
        } else if (seg_dirty[right] && !seg_dirty[left]) {
          owner = right;
        } else {
          owner = left;
        }
      }
      seg_dirty[owner] = true;
      assign_out_char(owner, st.j);
    }
  }

  // Group maximal contiguous runs of dirty segments into chunks.
  std::vector<AlignedDiffChunk> chunks;
  size_t s = 0;
  while (s < num_segs) {
    if (!seg_dirty[s]) {
      ++s;
      continue;
    }
    const size_t first = s;
    size_t last = s;
    size_t min_out = seg_out_start[s];
    size_t max_out = seg_out_end[s];
    while (last + 1 < num_segs && seg_dirty[last + 1]) {
      ++last;
      if (seg_out_start[last] < min_out) {
        min_out = seg_out_start[last];
      }
      if (seg_out_end[last] > max_out) {
        max_out = seg_out_end[last];
      }
    }
    std::string chunk_text;
    if (min_out < max_out && max_out <= no) {
      const size_t b_start = out_byte_offsets[min_out];
      const size_t b_end = out_byte_offsets[max_out];
      chunk_text.assign(output_text.substr(b_start, b_end - b_start));
    }
    chunks.push_back(AlignedDiffChunk{first, last, std::move(chunk_text)});
    s = last + 1;
  }
  return chunks;
}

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

  // 3. Hybrid candidate + kana-anchor DP alignment.
  return AlignByHybridAnchorDp(segments, span_start, span_end, output_text);
}

std::optional<ResizeProposal> ProposeResizeDetailed(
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

    if (immutable_converter->Convert(options, &tmp_segments) &&
        tmp_segments.conversion_segments_size() > 0) {
      const Segment& sim_seg = tmp_segments.conversion_segment(0);
      for (int i = 0; i < sim_seg.candidates_size(); ++i) {
        const Segment::Candidate& cand = sim_seg.candidate(i);
        if (cand.value != output_text) {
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
        if (!cand_sizes.empty() && sum == total_char_len &&
            cand_sizes.size() <= 8 && cand_sizes != default_sizes &&
            !SplitsAtomicSpan(cand_sizes, target_atomic_spans)) {
          return ResizeProposal{std::move(cand_sizes), std::move(cand_values)};
        }
      }
    }
  }

  // Fallback: merge the unaligned span into 1 segment so Zenzai's exact text
  // can be cleanly surfaced as the top-1 candidate without key/value mismatch.
  return ResizeProposal{
      std::vector<uint8_t>{static_cast<uint8_t>(total_char_len)},
      std::vector<std::string>{std::string(output_text)}};
}

std::optional<std::vector<uint8_t>> ProposeResizeForOutput(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text,
    const ImmutableConverterInterface* immutable_converter) {
  auto detailed = ProposeResizeDetailed(segments, span_start, span_end,
                                        output_text, immutable_converter);
  if (!detailed.has_value()) {
    return std::nullopt;
  }
  return std::move(detailed->segment_char_sizes);
}

}  // namespace zenzai
}  // namespace mozc
