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

#ifndef MOZC_ZENZAI_ZENZAI_ENGINE_H_
#define MOZC_ZENZAI_ZENZAI_ENGINE_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"

struct llama_batch_ext;
struct llama_context;
struct llama_model;
struct llama_vocab;

namespace mozc {
namespace zenzai {

struct ZenzaiModelOptions {
  int32_t n_ctx = 512;
  int32_t n_threads = 0;      // 0 = auto
  int32_t n_gpu_layers = -1;  // -1 = auto (99 on macOS, 0 elsewhere)
};

struct ZenzaiRequest {
  PromptInput prompt;
  std::string draft_text;
  const PersonalNgramModel* personal_ngram = nullptr;
  float personalization_scale = 2.0f;
  int32_t timeout_ms = 500;
  int32_t max_new_tokens = 96;
};

struct ZenzaiResult {
  bool ok = false;
  std::string output_text;
  float avg_log_prob = 0.0f;
  float sum_log_prob = 0.0f;
  bool speculative_hit = false;
  bool timed_out = false;
  double elapsed_ms = 0.0;
};

struct ZenzaiScoreRequest {
  PromptInput prompt;
  std::vector<std::string> candidates;
  const PersonalNgramModel* personal_ngram = nullptr;
  float personalization_scale = 2.0f;
  int32_t timeout_ms = 500;
  // Optional raw prompt string bypassing BuildZenzaiPrompt(prompt) (e.g., for
  // reading-independent context LM scoring).
  std::optional<std::string> raw_prompt_override;
  // Whether to include EOS token probability at the end of each candidate.
  bool include_eos = true;
};

struct ZenzaiScoreResult {
  bool ok = false;
  bool timed_out = false;
  size_t scored_count = 0;
  std::vector<std::optional<float>> log_probs;
  double elapsed_ms = 0.0;
};

class ZenzaiEngineInterface {
 public:
  virtual ~ZenzaiEngineInterface() = default;

  virtual bool IsLoaded() const = 0;
  virtual bool LoadModel(absl::string_view model_path,
                         const ZenzaiModelOptions& options) = 0;
  virtual ZenzaiResult Convert(const ZenzaiRequest& req) = 0;
  virtual ZenzaiScoreResult ScoreCandidates(const ZenzaiScoreRequest& req) = 0;
  virtual std::vector<int32_t> Tokenize(absl::string_view text,
                                        bool add_special,
                                        bool parse_special) const = 0;
  virtual uint64_t VocabFingerprint() const = 0;
  virtual std::string LoadedModelPath() const = 0;
  virtual void ResetKvCache() = 0;
};

// Thread-safe llama.cpp-backed Zenzai neural conversion engine supporting
// KV-cache prefix reuse, Speculative Verification over draft candidates,
// batch candidate log-prob scoring, and token-level Personal N-gram biasing.
class LlamaZenzaiEngine final : public ZenzaiEngineInterface {
 public:
  LlamaZenzaiEngine() = default;
  ~LlamaZenzaiEngine() override;

  LlamaZenzaiEngine(const LlamaZenzaiEngine&) = delete;
  LlamaZenzaiEngine& operator=(const LlamaZenzaiEngine&) = delete;

  bool IsLoaded() const override;
  bool LoadModel(absl::string_view model_path,
                 const ZenzaiModelOptions& options) override;
  ZenzaiResult Convert(const ZenzaiRequest& req) override;
  ZenzaiScoreResult ScoreCandidates(const ZenzaiScoreRequest& req) override;
  std::vector<int32_t> Tokenize(absl::string_view text, bool add_special,
                                bool parse_special) const override;
  uint64_t VocabFingerprint() const override;
  std::string LoadedModelPath() const override;
  void ResetKvCache() override;

 private:
  void UnloadLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  std::vector<int32_t> TokenizeLocked(absl::string_view text, bool add_special,
                                      bool parse_special) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  std::string DetokenizeLocked(const std::vector<int32_t>& tokens) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  bool IsStopTokenLocked(int32_t token) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  const float* PrepareEvaluatedLogitsLocked(
      const float* raw_logits, int32_t prev2, int32_t prev1,
      uint64_t reading_hash, const PersonalNgramModel* personal_ngram,
      float personalization_scale, bool reading_only = false)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  int32_t SelectBestTokenLocked(const float* raw_logits, int32_t prev2,
                                int32_t prev1, uint64_t reading_hash,
                                const PersonalNgramModel* personal_ngram,
                                float personalization_scale,
                                float* out_log_prob,
                                float* out_raw_log_denom = nullptr)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  float ComputeTokenLogProbLocked(const float* raw_logits, int32_t target_token,
                                  int32_t prev2, int32_t prev1,
                                  uint64_t reading_hash,
                                  const PersonalNgramModel* personal_ngram,
                                  float personalization_scale,
                                  bool apply_personal_bias,
                                  bool reading_only = false)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  float ComputeTokensLogSumProbLocked(
      const float* raw_logits, const std::vector<int32_t>& target_tokens,
      std::optional<float> precomputed_log_denom = std::nullopt)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  mutable absl::Mutex mutex_;
  llama_model* model_ ABSL_GUARDED_BY(mutex_) = nullptr;
  const llama_vocab* vocab_ ABSL_GUARDED_BY(mutex_) = nullptr;
  llama_context* ctx_ ABSL_GUARDED_BY(mutex_) = nullptr;
  llama_batch_ext* batch_ ABSL_GUARDED_BY(mutex_) = nullptr;
  int32_t n_ctx_ ABSL_GUARDED_BY(mutex_) = 512;
  int32_t n_batch_ ABSL_GUARDED_BY(mutex_) = 512;
  int32_t n_vocab_ ABSL_GUARDED_BY(mutex_) = 0;
  uint64_t vocab_fingerprint_ ABSL_GUARDED_BY(mutex_) = 0;
  std::vector<int32_t> eog_tokens_ ABSL_GUARDED_BY(mutex_);
  std::vector<uint8_t> stop_token_flags_ ABSL_GUARDED_BY(mutex_);
  std::string loaded_path_ ABSL_GUARDED_BY(mutex_);
  std::vector<int32_t> cached_tokens_ ABSL_GUARDED_BY(mutex_);
  std::vector<std::pair<int32_t, float>> bias_scratch_ ABSL_GUARDED_BY(mutex_);
  std::vector<float> logits_scratch_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace zenzai
}  // namespace mozc

#endif  // MOZC_ZENZAI_ZENZAI_ENGINE_H_
