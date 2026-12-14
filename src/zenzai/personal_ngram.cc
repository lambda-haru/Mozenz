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

#include "zenzai/personal_ngram.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "base/file_util.h"

namespace mozc {
namespace zenzai {
namespace {

constexpr char kMagic[4] = {'M', 'Z', 'N', 'G'};
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kMaxTokensPerContext = 16;
constexpr size_t kMaxTotalEntries = 50000;
constexpr float kMinKeepWeight = 1e-3f;

constexpr float kBigramScale = 0.35f;
constexpr float kTrigramScale = 1.25f;
constexpr float kReadingBigramScale = 1.0f;

template <typename T>
bool WritePod(std::ostream& os, const T& val) {
  os.write(reinterpret_cast<const char*>(&val), sizeof(T));
  return os.good();
}

template <typename T>
bool ReadPod(std::istream& is, T* val) {
  is.read(reinterpret_cast<char*>(val), sizeof(T));
  return is.good();
}

void RemoveSmallestEntry(std::vector<std::pair<int32_t, float>>& vec) {
  if (vec.empty()) return;
  auto min_it = std::min_element(
      vec.begin(), vec.end(),
      [](const auto& a, const auto& b) { return a.second < b.second; });
  vec.erase(min_it);
}

void RestoreBucketEntry(std::vector<std::pair<int32_t, float>>& vec,
                        int32_t token, bool had_prev, float prev_weight) {
  for (size_t i = 0; i < vec.size(); ++i) {
    if (vec[i].first == token) {
      if (had_prev) {
        vec[i].second = prev_weight;
      } else {
        vec.erase(vec.begin() + static_cast<ptrdiff_t>(i));
      }
      return;
    }
  }
  if (had_prev) {
    vec.emplace_back(token, prev_weight);
  }
}

}  // namespace

uint64_t PersonalNgramModel::ComputeReadingHash(
    absl::string_view katakana_reading) {
  // 64-bit FNV-1a
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : katakana_reading) {
    hash ^= static_cast<uint64_t>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

void PersonalNgramModel::ApplyLogitBias(int32_t prev2, int32_t prev1,
                                        uint64_t reading_hash, float* logits,
                                        int32_t vocab_size, float scale,
                                        bool reading_only) const {
  if (logits == nullptr || vocab_size <= 0 || scale <= 0.0f) {
    return;
  }

  absl::MutexLock l(mutex_);
  auto apply_vec = [&](const TokenWeights& vec, float table_weight) {
    const float factor = scale * table_weight;
    for (const auto& [tok, w] : vec) {
      if (tok >= 0 && tok < vocab_size && w > 0.0f) {
        logits[tok] += factor * w;
      }
    }
  };

  if (prev1 >= 0) {
    if (!reading_only) {
      if (auto it = bigram_.find(prev1); it != bigram_.end()) {
        apply_vec(it->second, kBigramScale);
      }
      if (prev2 >= 0) {
        const PairKey tri_key{
            static_cast<uint64_t>(static_cast<uint32_t>(prev2)),
            static_cast<uint64_t>(static_cast<uint32_t>(prev1))};
        if (auto it = trigram_.find(tri_key); it != trigram_.end()) {
          apply_vec(it->second, kTrigramScale);
        }
      }
    }
    if (reading_hash != 0) {
      const PairKey read_key{
          reading_hash, static_cast<uint64_t>(static_cast<uint32_t>(prev1))};
      if (auto it = reading_bigram_.find(read_key);
          it != reading_bigram_.end()) {
        apply_vec(it->second, kReadingBigramScale);
      }
    }
  }
}

template <typename MapType, typename KeyType>
void PersonalNgramModel::UpdateBucketLocked(MapType& map, TableKind kind,
                                            const KeyType& key, uint64_t key_a,
                                            uint64_t key_b,
                                            int32_t target_token, float delta,
                                            float max_w, float decay) {
  auto& vec = map[key];

  // Record snapshot & apply decay to existing tokens in this bucket.
  bool target_existed = false;
  for (auto& kv : vec) {
    snapshot_.push_back(
        {kind, key_a, key_b, kv.first, /*had_prev=*/true, kv.second});
    if (kv.first == target_token) {
      target_existed = true;
      kv.second = std::min(max_w, kv.second * decay + delta);
    } else {
      kv.second *= decay;
    }
  }

  // Drop negligible competing entries while keeping snapshot consistent.
  vec.erase(std::remove_if(vec.begin(), vec.end(),
                           [](const auto& kv) {
                             return kv.second < kMinKeepWeight;
                           }),
            vec.end());

  if (!target_existed && delta > 0.0f) {
    if (vec.size() >= kMaxTokensPerContext) {
      RemoveSmallestEntry(vec);
    }
    snapshot_.push_back(
        {kind, key_a, key_b, target_token, /*had_prev=*/false, 0.0f});
    vec.emplace_back(target_token, std::min(max_w, delta));
  }
}

void PersonalNgramModel::TrainOnTokens(const std::vector<int32_t>& context_tokens,
                                       const std::vector<int32_t>& output_tokens,
                                       uint64_t reading_hash,
                                       const TrainConfig& cfg) {
  if (output_tokens.empty()) {
    return;
  }

  const float delta =
      cfg.instant_mode ? cfg.instant_boost : cfg.learning_rate;
  if (delta <= 0.0f) {
    return;
  }
  const float max_w =
      cfg.instant_mode ? std::max(cfg.max_weight, cfg.instant_boost)
                       : cfg.max_weight;
  const float decay = cfg.instant_mode ? std::min(cfg.decay, 0.85f) : cfg.decay;

  absl::MutexLock l(mutex_);
  snapshot_.clear();
  has_snapshot_ = false;

  int32_t prev2 = -1;
  int32_t prev1 = -1;
  if (!context_tokens.empty()) {
    prev1 = context_tokens.back();
    if (context_tokens.size() >= 2) {
      prev2 = context_tokens[context_tokens.size() - 2];
    }
  }

  for (int32_t tok : output_tokens) {
    if (tok < 0) {
      continue;
    }
    if (prev1 >= 0) {
      UpdateBucketLocked(bigram_, TableKind::kBigram, prev1,
                         static_cast<uint64_t>(static_cast<uint32_t>(prev1)), 0,
                         tok, delta, max_w, decay);
      if (prev2 >= 0) {
        const uint64_t u2 = static_cast<uint32_t>(prev2);
        const uint64_t u1 = static_cast<uint32_t>(prev1);
        UpdateBucketLocked(trigram_, TableKind::kTrigram, PairKey{u2, u1}, u2,
                           u1, tok, delta, max_w, decay);
      }
      if (reading_hash != 0) {
        const uint64_t u1 = static_cast<uint32_t>(prev1);
        UpdateBucketLocked(reading_bigram_, TableKind::kReadingBigram,
                           PairKey{reading_hash, u1}, reading_hash, u1, tok,
                           delta, max_w, decay);
      }
    }
    prev2 = prev1;
    prev1 = tok;
  }

  has_snapshot_ = !snapshot_.empty();
  PruneIfNeededLocked();
}

bool PersonalNgramModel::RevertLastTrainStep() {
  absl::MutexLock l(mutex_);
  if (!has_snapshot_) {
    return false;
  }

  // Undo deltas in reverse order so repeated contexts inside the same step
  // unwind back to their initial state cleanly.
  for (auto it = snapshot_.rbegin(); it != snapshot_.rend(); ++it) {
    const EntryDelta& d = *it;
    switch (d.table) {
      case TableKind::kBigram: {
        const int32_t key = static_cast<int32_t>(static_cast<uint32_t>(d.key_a));
        auto map_it = bigram_.find(key);
        if (map_it == bigram_.end() && d.had_prev) {
          map_it = bigram_.emplace(key, TokenWeights{}).first;
        }
        if (map_it != bigram_.end()) {
          RestoreBucketEntry(map_it->second, d.token, d.had_prev, d.prev_weight);
          if (map_it->second.empty()) {
            bigram_.erase(map_it);
          }
        }
        break;
      }
      case TableKind::kTrigram: {
        const PairKey key{d.key_a, d.key_b};
        auto map_it = trigram_.find(key);
        if (map_it == trigram_.end() && d.had_prev) {
          map_it = trigram_.emplace(key, TokenWeights{}).first;
        }
        if (map_it != trigram_.end()) {
          RestoreBucketEntry(map_it->second, d.token, d.had_prev, d.prev_weight);
          if (map_it->second.empty()) {
            trigram_.erase(map_it);
          }
        }
        break;
      }
      case TableKind::kReadingBigram: {
        const PairKey key{d.key_a, d.key_b};
        auto map_it = reading_bigram_.find(key);
        if (map_it == reading_bigram_.end() && d.had_prev) {
          map_it = reading_bigram_.emplace(key, TokenWeights{}).first;
        }
        if (map_it != reading_bigram_.end()) {
          RestoreBucketEntry(map_it->second, d.token, d.had_prev, d.prev_weight);
          if (map_it->second.empty()) {
            reading_bigram_.erase(map_it);
          }
        }
        break;
      }
    }
  }

  snapshot_.clear();
  has_snapshot_ = false;
  return true;
}

void PersonalNgramModel::PruneIfNeededLocked() {
  size_t total = 0;
  for (const auto& [k, v] : bigram_) total += v.size();
  for (const auto& [k, v] : trigram_) total += v.size();
  for (const auto& [k, v] : reading_bigram_) total += v.size();
  if (total <= kMaxTotalEntries) {
    return;
  }

  // Prune low-weight entries across tables to stay comfortably under budget.
  auto prune_map = [](auto& map) {
    for (auto it = map.begin(); it != map.end();) {
      auto& vec = it->second;
      for (auto& kv : vec) {
        kv.second *= 0.8f;
      }
      vec.erase(std::remove_if(vec.begin(), vec.end(),
                               [](const auto& kv) { return kv.second < 0.05f; }),
                vec.end());
      if (vec.empty()) {
        map.erase(it++);
      } else {
        ++it;
      }
    }
  };
  prune_map(bigram_);
  prune_map(trigram_);
  prune_map(reading_bigram_);
}

size_t PersonalNgramModel::EntryCount() const {
  absl::MutexLock l(mutex_);
  size_t total = 0;
  for (const auto& [k, v] : bigram_) total += v.size();
  for (const auto& [k, v] : trigram_) total += v.size();
  for (const auto& [k, v] : reading_bigram_) total += v.size();
  return total;
}

void PersonalNgramModel::Reset() {
  absl::MutexLock l(mutex_);
  bigram_.clear();
  trigram_.clear();
  reading_bigram_.clear();
  snapshot_.clear();
  has_snapshot_ = false;
}

bool PersonalNgramModel::Save(absl::string_view path) const {
  if (path.empty()) {
    return false;
  }
  const std::filesystem::path target_path{
      std::string(path.data(), path.size())};
  std::error_code ec;
  if (target_path.has_parent_path()) {
    std::filesystem::create_directories(target_path.parent_path(), ec);
  }
  const std::string tmp_path = absl::StrCat(path, ".tmp");

  {
    absl::MutexLock l(mutex_);
    std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
    if (!os.is_open()) {
      return false;
    }

    os.write(kMagic, sizeof(kMagic));
    if (!WritePod(os, kFormatVersion) ||
        !WritePod(os, vocab_fingerprint_)) {
      return false;
    }

    const uint32_t bigram_count = static_cast<uint32_t>(bigram_.size());
    if (!WritePod(os, bigram_count)) return false;
    for (const auto& [k, vec] : bigram_) {
      const uint32_t n = static_cast<uint32_t>(vec.size());
      if (!WritePod(os, k) || !WritePod(os, n)) return false;
      for (const auto& [tok, w] : vec) {
        if (!WritePod(os, tok) || !WritePod(os, w)) return false;
      }
    }

    auto write_pair_map = [&](const auto& map) -> bool {
      const uint32_t count = static_cast<uint32_t>(map.size());
      if (!WritePod(os, count)) return false;
      for (const auto& [k, vec] : map) {
        const uint32_t n = static_cast<uint32_t>(vec.size());
        if (!WritePod(os, k.a) || !WritePod(os, k.b) || !WritePod(os, n)) {
          return false;
        }
        for (const auto& [tok, w] : vec) {
          if (!WritePod(os, tok) || !WritePod(os, w)) return false;
        }
      }
      return true;
    };

    if (!write_pair_map(trigram_) || !write_pair_map(reading_bigram_)) {
      return false;
    }
    os.flush();
    if (!os.good()) {
      return false;
    }
  }

  if (auto st = FileUtil::AtomicRename(tmp_path, path); !st.ok()) {
    std::filesystem::remove(tmp_path, ec);
    LOG(WARNING) << "PersonalNgramModel::Save AtomicRename failed: " << st;
    return false;
  }
  return true;
}

bool PersonalNgramModel::Load(absl::string_view path,
                              uint64_t expected_vocab_fingerprint) {
  if (path.empty()) {
    return false;
  }
  std::ifstream is(std::string(path), std::ios::binary);
  if (!is.is_open()) {
    return false;
  }

  char magic[4] = {};
  is.read(magic, sizeof(magic));
  if (!is.good() || std::string_view(magic, 4) != std::string_view(kMagic, 4)) {
    return false;
  }
  uint32_t version = 0;
  uint64_t fp = 0;
  if (!ReadPod(is, &version) || version != kFormatVersion ||
      !ReadPod(is, &fp)) {
    return false;
  }
  if (expected_vocab_fingerprint != 0 && fp != 0 &&
      fp != expected_vocab_fingerprint) {
    LOG(WARNING) << "PersonalNgramModel vocab fingerprint mismatch (" << fp
                 << " vs " << expected_vocab_fingerprint
                 << "); ignoring incompatible user n-gram file.";
    return false;
  }

  absl::flat_hash_map<int32_t, TokenWeights> new_bigram;
  absl::flat_hash_map<PairKey, TokenWeights> new_trigram;
  absl::flat_hash_map<PairKey, TokenWeights> new_reading_bigram;

  uint32_t bigram_count = 0;
  if (!ReadPod(is, &bigram_count) || bigram_count > 1000000) return false;
  for (uint32_t i = 0; i < bigram_count; ++i) {
    int32_t key = 0;
    uint32_t n = 0;
    if (!ReadPod(is, &key) || !ReadPod(is, &n) || n > 1024) return false;
    TokenWeights vec;
    vec.reserve(n);
    for (uint32_t j = 0; j < n; ++j) {
      int32_t tok = 0;
      float w = 0.0f;
      if (!ReadPod(is, &tok) || !ReadPod(is, &w)) return false;
      vec.emplace_back(tok, w);
    }
    new_bigram.emplace(key, std::move(vec));
  }

  auto read_pair_map = [&](auto& map) -> bool {
    uint32_t count = 0;
    if (!ReadPod(is, &count) || count > 1000000) return false;
    for (uint32_t i = 0; i < count; ++i) {
      uint64_t a = 0;
      uint64_t b = 0;
      uint32_t n = 0;
      if (!ReadPod(is, &a) || !ReadPod(is, &b) || !ReadPod(is, &n) ||
          n > 1024) {
        return false;
      }
      TokenWeights vec;
      vec.reserve(n);
      for (uint32_t j = 0; j < n; ++j) {
        int32_t tok = 0;
        float w = 0.0f;
        if (!ReadPod(is, &tok) || !ReadPod(is, &w)) return false;
        vec.emplace_back(tok, w);
      }
      map.emplace(PairKey{a, b}, std::move(vec));
    }
    return true;
  };

  if (!read_pair_map(new_trigram) || !read_pair_map(new_reading_bigram)) {
    return false;
  }

  absl::MutexLock l(mutex_);
  vocab_fingerprint_ =
      expected_vocab_fingerprint != 0 ? expected_vocab_fingerprint : fp;
  bigram_ = std::move(new_bigram);
  trigram_ = std::move(new_trigram);
  reading_bigram_ = std::move(new_reading_bigram);
  snapshot_.clear();
  has_snapshot_ = false;
  return true;
}

}  // namespace zenzai
}  // namespace mozc
