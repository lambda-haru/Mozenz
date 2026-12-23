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

#ifndef MOZC_ZENZAI_PERSONAL_NGRAM_H_
#define MOZC_ZENZAI_PERSONAL_NGRAM_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"

namespace mozc {
namespace zenzai {

// Token-ID level personal N-gram model providing O(1) logit biasing during
// Zenzai decoding, online learning on commit, Instant Mode boosting, and
// exact 1-step Revert() rollback.
class PersonalNgramModel {
 public:
  struct TrainConfig {
    float learning_rate = 1.0f;
    float max_weight = 6.0f;
    float decay = 0.99f;
    bool instant_mode = false;
    float instant_boost = 4.0f;
  };

  PersonalNgramModel() = default;
  ~PersonalNgramModel() = default;

  PersonalNgramModel(const PersonalNgramModel&) = delete;
  PersonalNgramModel& operator=(const PersonalNgramModel&) = delete;

  // Computes a stable 64-bit FNV-1a hash of the reading string.
  static uint64_t ComputeReadingHash(absl::string_view katakana_reading);

  // Applies personal N-gram logit bias to |logits[0..vocab_size-1]|.
  // |prev2| and |prev1| are preceding token IDs (-1 if unavailable).
  // When |reading_only| is true, only reading-scoped entries matching
  // |reading_hash| are applied (safe for unconstrained generation).
  void ApplyLogitBias(int32_t prev2, int32_t prev1, uint64_t reading_hash,
                      float* logits, int32_t vocab_size, float scale,
                      bool reading_only = false) const;

  // Collects deduplicated (token_id, total_bias) pairs for the given context
  // into |out| without copying the full logits vector.
  void CollectLogitBiases(int32_t prev2, int32_t prev1, uint64_t reading_hash,
                          int32_t vocab_size, float scale, bool reading_only,
                          std::vector<std::pair<int32_t, float>>* out) const;

  struct TrainSpan {
    std::vector<int32_t> context_tokens;
    std::vector<int32_t> output_tokens;
    uint64_t reading_hash = 0;
  };

  // Updates personal N-gram weights from |output_tokens| preceded by
  // |context_tokens| under |reading_hash|, recording an exact 1-step snapshot.
  void TrainOnTokens(const std::vector<int32_t>& context_tokens,
                     const std::vector<int32_t>& output_tokens,
                     uint64_t reading_hash, const TrainConfig& cfg);

  // Updates personal N-gram weights across multiple spans as a single atomic
  // training step so RevertLastTrainStep() rolls back all spans together.
  void TrainOnSpans(const std::vector<TrainSpan>& spans,
                    const TrainConfig& cfg);

  // Reverts the most recent TrainOnTokens() call exactly.
  bool RevertLastTrainStep();

  bool has_revert_snapshot() const {
    absl::MutexLock l(mutex_);
    return has_snapshot_;
  }

  size_t EntryCount() const;
  uint64_t vocab_fingerprint() const {
    absl::MutexLock l(mutex_);
    return vocab_fingerprint_;
  }
  void set_vocab_fingerprint(uint64_t fingerprint) {
    absl::MutexLock l(mutex_);
    vocab_fingerprint_ = fingerprint;
  }

  void Reset();

  bool Save(absl::string_view path) const;
  bool Load(absl::string_view path, uint64_t expected_vocab_fingerprint);

 private:
  enum class TableKind : uint8_t {
    kBigram = 0,
    kTrigram = 1,
    kReadingBigram = 2,
  };

  struct PairKey {
    uint64_t a = 0;
    uint64_t b = 0;

    bool operator==(const PairKey& other) const {
      return a == other.a && b == other.b;
    }
    template <typename H>
    friend H AbslHashValue(H h, const PairKey& k) {
      return H::combine(std::move(h), k.a, k.b);
    }
  };

  using TokenWeights = std::vector<std::pair<int32_t, float>>;

  struct EntryDelta {
    TableKind table = TableKind::kBigram;
    uint64_t key_a = 0;
    uint64_t key_b = 0;
    int32_t token = -1;
    bool had_prev = false;
    float prev_weight = 0.0f;
  };

  template <typename MapType, typename KeyType>
  void UpdateBucketLocked(MapType& map, TableKind kind, const KeyType& key,
                          uint64_t key_a, uint64_t key_b, int32_t target_token,
                          float delta, float max_w, float decay);

  void PruneIfNeededLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  mutable absl::Mutex mutex_;
  uint64_t vocab_fingerprint_ ABSL_GUARDED_BY(mutex_) = 0;
  absl::flat_hash_map<int32_t, TokenWeights> bigram_ ABSL_GUARDED_BY(mutex_);
  absl::flat_hash_map<PairKey, TokenWeights> trigram_ ABSL_GUARDED_BY(mutex_);
  absl::flat_hash_map<PairKey, TokenWeights> reading_bigram_
      ABSL_GUARDED_BY(mutex_);

  bool has_snapshot_ ABSL_GUARDED_BY(mutex_) = false;
  std::vector<EntryDelta> snapshot_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace zenzai
}  // namespace mozc

#endif  // MOZC_ZENZAI_PERSONAL_NGRAM_H_
