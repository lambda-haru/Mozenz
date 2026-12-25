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

#include "zenzai/zenzai_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "base/strings/unicode.h"
#include "base/util.h"
#include "base/vlog.h"
#include "include/llama.h"

namespace mozc {
namespace zenzai {
namespace {

void LlamaLogCallback(enum ggml_log_level level, const char* text,
                      void* /*user_data*/) {
  if (text == nullptr) {
    return;
  }
  if (level == GGML_LOG_LEVEL_ERROR) {
    LOG(ERROR) << "[llama.cpp] " << text;
  } else {
    MOZC_VLOG(2) << "[llama.cpp] " << text;
  }
}

void EnsureLlamaBackendInitialized() {
  static std::once_flag once;
  std::call_once(once, []() {
    llama_log_set(LlamaLogCallback, nullptr);
    llama_backend_init();
  });
}

bool HasRepetitionLoop(const std::vector<int32_t>& tokens) {
  const size_t n = tokens.size();
  if (n >= 6) {
    bool same = true;
    for (size_t i = n - 6; i < n - 1; ++i) {
      if (tokens[i] != tokens[n - 1]) {
        same = false;
        break;
      }
    }
    if (same) {
      return true;
    }
  }
  if (n >= 6 && tokens[n - 1] == tokens[n - 3] &&
      tokens[n - 3] == tokens[n - 5] && tokens[n - 2] == tokens[n - 4] &&
      tokens[n - 4] == tokens[n - 6]) {
    return true;
  }
  if (n >= 9 && tokens[n - 1] == tokens[n - 4] &&
      tokens[n - 4] == tokens[n - 7] && tokens[n - 2] == tokens[n - 5] &&
      tokens[n - 5] == tokens[n - 8] && tokens[n - 3] == tokens[n - 6] &&
      tokens[n - 6] == tokens[n - 9]) {
    return true;
  }
  return false;
}

uint64_t ComputeVocabFingerprint(const llama_vocab* vocab) {
  if (vocab == nullptr) {
    return 0;
  }
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  uint64_t hash = 14695981039346656037ULL;
  auto mix_bytes = [&hash](const void* data, size_t len) {
    const auto* ptr = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) {
      hash ^= ptr[i];
      hash *= 1099511628211ULL;
    }
  };
  mix_bytes(&n_vocab, sizeof(n_vocab));
  const int32_t bos = llama_vocab_bos(vocab);
  const int32_t eos = llama_vocab_eos(vocab);
  mix_bytes(&bos, sizeof(bos));
  mix_bytes(&eos, sizeof(eos));
  const int32_t step = std::max<int32_t>(1, n_vocab / 256);
  for (int32_t t = 0; t < n_vocab; t += step) {
    const char* txt = llama_vocab_get_text(vocab, t);
    if (txt != nullptr) {
      mix_bytes(txt, std::strlen(txt) + 1);
    }
  }
  return hash;
}

}  // namespace

LlamaZenzaiEngine::~LlamaZenzaiEngine() {
  absl::MutexLock l(mutex_);
  UnloadLocked();
}

void LlamaZenzaiEngine::UnloadLocked() {
  if (batch_ != nullptr) {
    llama_batch_ext_free(batch_);
    batch_ = nullptr;
  }
  if (ctx_ != nullptr) {
    llama_free(ctx_);
    ctx_ = nullptr;
  }
  if (model_ != nullptr) {
    llama_model_free(model_);
    model_ = nullptr;
  }
  vocab_ = nullptr;
  n_vocab_ = 0;
  vocab_fingerprint_ = 0;
  eog_tokens_.clear();
  stop_token_flags_.clear();
  loaded_path_.clear();
  cached_tokens_.clear();
  bias_scratch_.clear();
  logits_scratch_.clear();
}

bool LlamaZenzaiEngine::IsLoaded() const {
  absl::MutexLock l(mutex_);
  return model_ != nullptr && ctx_ != nullptr && vocab_ != nullptr &&
         batch_ != nullptr;
}

uint64_t LlamaZenzaiEngine::VocabFingerprint() const {
  absl::MutexLock l(mutex_);
  return vocab_fingerprint_;
}

std::string LlamaZenzaiEngine::LoadedModelPath() const {
  absl::MutexLock l(mutex_);
  return loaded_path_;
}

void LlamaZenzaiEngine::ResetKvCache() {
  absl::MutexLock l(mutex_);
  cached_tokens_.clear();
  if (ctx_ != nullptr) {
    llama_memory_clear(llama_get_memory(ctx_), false);
  }
}

bool LlamaZenzaiEngine::LoadModel(absl::string_view model_path,
                                  const ZenzaiModelOptions& options) {
  if (model_path.empty()) {
    return false;
  }
  EnsureLlamaBackendInitialized();

  absl::MutexLock l(mutex_);
  UnloadLocked();

  const std::string path_str(model_path);
  llama_model_params mparams = llama_model_default_params();
  if (options.n_gpu_layers < 0) {
#ifdef __APPLE__
    mparams.n_gpu_layers = 99;
#else
    mparams.n_gpu_layers = 0;
#endif
  } else {
    mparams.n_gpu_layers = options.n_gpu_layers;
  }

  llama_model* new_model = llama_model_load_from_file(path_str.c_str(), mparams);
  if (new_model == nullptr) {
    LOG(WARNING) << "LlamaZenzaiEngine failed to load model: " << path_str;
    return false;
  }

  const llama_vocab* new_vocab = llama_model_get_vocab(new_model);
  if (new_vocab == nullptr) {
    llama_model_free(new_model);
    return false;
  }

  const int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
  const int32_t default_threads =
      std::clamp(hw > 0 ? hw / 2 : 2, 1, 4);
  const int32_t default_batch_threads =
      std::clamp(hw > 0 ? hw : 4, 1, 8);

  const int32_t target_ctx = std::max<int32_t>(128, options.n_ctx);
  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = static_cast<uint32_t>(target_ctx);
  cparams.n_batch = static_cast<uint32_t>(target_ctx);
  cparams.n_ubatch = static_cast<uint32_t>(target_ctx);
  cparams.n_seq_max = 1;
  cparams.n_threads =
      options.n_threads > 0 ? options.n_threads : default_threads;
  cparams.n_threads_batch =
      options.n_threads > 0 ? options.n_threads : default_batch_threads;
  cparams.no_perf = true;

  llama_context* new_ctx = llama_init_from_model(new_model, cparams);
  if (new_ctx == nullptr) {
    llama_model_free(new_model);
    return false;
  }

  llama_batch_ext* new_batch = llama_batch_ext_init(new_ctx);
  if (new_batch == nullptr) {
    llama_free(new_ctx);
    llama_model_free(new_model);
    return false;
  }

  model_ = new_model;
  vocab_ = new_vocab;
  ctx_ = new_ctx;
  batch_ = new_batch;
  n_ctx_ = static_cast<int32_t>(llama_n_ctx(new_ctx));
  n_batch_ = static_cast<int32_t>(llama_n_batch(new_ctx));
  n_vocab_ = llama_vocab_n_tokens(new_vocab);
  vocab_fingerprint_ = ComputeVocabFingerprint(new_vocab);
  eog_tokens_.clear();
  stop_token_flags_.assign(static_cast<size_t>(std::max(0, n_vocab_)), 0);
  char piece_buf[64];
  for (int32_t t = 0; t < n_vocab_; ++t) {
    const bool is_eog = llama_vocab_is_eog(new_vocab, t);
    if (is_eog) {
      eog_tokens_.push_back(t);
    }
    if (is_eog || llama_vocab_is_control(new_vocab, t)) {
      stop_token_flags_[t] = 1;
      continue;
    }
    const int32_t len = llama_token_to_piece(new_vocab, t, piece_buf,
                                             sizeof(piece_buf), 0, false);
    if (len > 0 && len <= static_cast<int32_t>(sizeof(piece_buf))) {
      const absl::string_view piece(piece_buf, len);
      if (ContainsZenzaiControlToken(piece) ||
          piece.find('\n') != absl::string_view::npos ||
          piece.find('\r') != absl::string_view::npos) {
        stop_token_flags_[t] = 1;
      }
    }
  }
  if (eog_tokens_.empty()) {
    const int32_t eos = llama_vocab_eos(new_vocab);
    if (eos >= 0 && eos < n_vocab_) {
      eog_tokens_.push_back(eos);
      stop_token_flags_[eos] = 1;
    }
  }
  loaded_path_ = path_str;
  cached_tokens_.clear();
  bias_scratch_.reserve(64);
  logits_scratch_.clear();
  return true;
}

std::vector<int32_t> LlamaZenzaiEngine::Tokenize(absl::string_view text,
                                                 bool add_special,
                                                 bool parse_special) const {
  absl::MutexLock l(mutex_);
  return TokenizeLocked(text, add_special, parse_special);
}

std::vector<int32_t> LlamaZenzaiEngine::TokenizeLocked(
    absl::string_view text, bool add_special, bool parse_special) const {
  if (vocab_ == nullptr) {
    return {};
  }
  if (text.empty() && !add_special) {
    return {};
  }
  int32_t cap = std::max<int32_t>(16, static_cast<int32_t>(text.size()) + 8);
  std::vector<llama_token> tokens(cap);
  int32_t n = llama_tokenize(vocab_, text.data(),
                             static_cast<int32_t>(text.size()), tokens.data(),
                             cap, add_special, parse_special);
  if (n < 0) {
    cap = -n + 4;
    tokens.resize(cap);
    n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                       tokens.data(), cap, add_special, parse_special);
  }
  if (n <= 0) {
    return {};
  }
  tokens.resize(n);
  return tokens;
}

std::string LlamaZenzaiEngine::DetokenizeLocked(
    const std::vector<int32_t>& tokens) const {
  if (vocab_ == nullptr || tokens.empty()) {
    return "";
  }
  int32_t cap = static_cast<int32_t>(tokens.size()) * 8 + 32;
  std::string out(cap, '\0');
  int32_t n = llama_detokenize(vocab_, tokens.data(),
                               static_cast<int32_t>(tokens.size()), out.data(),
                               cap, /*remove_special=*/true,
                               /*unparse_special=*/false);
  if (n < 0) {
    cap = -n + 8;
    out.resize(cap);
    n = llama_detokenize(vocab_, tokens.data(),
                         static_cast<int32_t>(tokens.size()), out.data(), cap,
                         /*remove_special=*/true, /*unparse_special=*/false);
  }
  if (n <= 0) {
    return "";
  }
  out.resize(n);
  return out;
}

bool LlamaZenzaiEngine::IsStopTokenLocked(int32_t token) const {
  if (vocab_ == nullptr || token < 0 ||
      token >= static_cast<int32_t>(stop_token_flags_.size())) {
    return true;
  }
  return stop_token_flags_[token] != 0;
}

const float* LlamaZenzaiEngine::PrepareEvaluatedLogitsLocked(
    const float* raw_logits, int32_t prev2, int32_t prev1,
    uint64_t reading_hash, const PersonalNgramModel* personal_ngram,
    float personalization_scale, bool reading_only) {
  if (personal_ngram != nullptr && personalization_scale > 0.0f) {
    personal_ngram->CollectLogitBiases(prev2, prev1, reading_hash, n_vocab_,
                                       personalization_scale, reading_only,
                                       &bias_scratch_);
    if (!bias_scratch_.empty()) {
      if (static_cast<int32_t>(logits_scratch_.size()) != n_vocab_) {
        logits_scratch_.resize(n_vocab_);
      }
      std::memcpy(logits_scratch_.data(), raw_logits,
                  static_cast<size_t>(n_vocab_) * sizeof(float));
      for (const auto& [tok, delta] : bias_scratch_) {
        logits_scratch_[tok] += delta;
      }
      return logits_scratch_.data();
    }
  }
  return raw_logits;
}

int32_t LlamaZenzaiEngine::SelectBestTokenLocked(
    const float* raw_logits, int32_t prev2, int32_t prev1,
    uint64_t reading_hash, const PersonalNgramModel* personal_ngram,
    float personalization_scale, float* out_log_prob,
    float* out_raw_log_denom) {
  if (raw_logits == nullptr || n_vocab_ <= 0) {
    return LLAMA_TOKEN_NULL;
  }

  // Unconstrained generation in Convert() only uses reading-scoped N-gram
  // entries so unrelated readings never get hijacked by un-scoped bigrams.
  bias_scratch_.clear();
  if (personal_ngram != nullptr && personalization_scale > 0.0f) {
    personal_ngram->CollectLogitBiases(prev2, prev1, reading_hash, n_vocab_,
                                       personalization_scale,
                                       /*reading_only=*/true, &bias_scratch_);
  }

  int32_t best_tok = 0;
  float best_val = raw_logits[0];
  for (int32_t t = 1; t < n_vocab_; ++t) {
    if (raw_logits[t] > best_val) {
      best_val = raw_logits[t];
      best_tok = t;
    }
  }

  if (!bias_scratch_.empty()) {
    for (const auto& [tok, delta] : bias_scratch_) {
      const float biased = raw_logits[tok] + delta;
      if (biased > best_val) {
        best_val = biased;
        best_tok = tok;
      }
    }
  }

  if (out_log_prob != nullptr || out_raw_log_denom != nullptr) {
    double sum_exp = 0.0;
    for (int32_t t = 0; t < n_vocab_; ++t) {
      const float diff = raw_logits[t] - best_val;
      if (diff > -30.0f) {
        sum_exp += std::exp(static_cast<double>(diff));
      }
    }
    if (out_raw_log_denom != nullptr && bias_scratch_.empty()) {
      *out_raw_log_denom =
          sum_exp > 0.0 ? best_val + static_cast<float>(std::log(sum_exp))
                        : best_val;
    }
    if (!bias_scratch_.empty()) {
      for (const auto& [tok, delta] : bias_scratch_) {
        const float raw_diff = raw_logits[tok] - best_val;
        if (raw_diff > -30.0f) {
          sum_exp -= std::exp(static_cast<double>(raw_diff));
        }
        const float biased_diff = (raw_logits[tok] + delta) - best_val;
        if (biased_diff > -30.0f) {
          sum_exp += std::exp(static_cast<double>(biased_diff));
        }
      }
    }
    if (out_log_prob != nullptr) {
      *out_log_prob =
          sum_exp > 0.0 ? -static_cast<float>(std::log(sum_exp)) : 0.0f;
    }
  }
  return best_tok;
}

float LlamaZenzaiEngine::ComputeTokenLogProbLocked(
    const float* raw_logits, int32_t target_token, int32_t prev2,
    int32_t prev1, uint64_t reading_hash,
    const PersonalNgramModel* personal_ngram, float personalization_scale,
    bool apply_personal_bias, bool reading_only) {
  if (raw_logits == nullptr || n_vocab_ <= 0 || target_token < 0 ||
      target_token >= n_vocab_) {
    return -30.0f;
  }

  bias_scratch_.clear();
  if (apply_personal_bias && personal_ngram != nullptr &&
      personalization_scale > 0.0f) {
    personal_ngram->CollectLogitBiases(prev2, prev1, reading_hash, n_vocab_,
                                       personalization_scale, reading_only,
                                       &bias_scratch_);
  }

  float max_val = raw_logits[0];
  for (int32_t t = 1; t < n_vocab_; ++t) {
    if (raw_logits[t] > max_val) {
      max_val = raw_logits[t];
    }
  }

  float target_val = raw_logits[target_token];
  if (!bias_scratch_.empty()) {
    for (const auto& [tok, delta] : bias_scratch_) {
      const float biased = raw_logits[tok] + delta;
      if (biased > max_val) {
        max_val = biased;
      }
      if (tok == target_token) {
        target_val = biased;
      }
    }
  }

  double sum_exp = 0.0;
  for (int32_t t = 0; t < n_vocab_; ++t) {
    const float diff = raw_logits[t] - max_val;
    if (diff > -30.0f) {
      sum_exp += std::exp(static_cast<double>(diff));
    }
  }
  if (!bias_scratch_.empty()) {
    for (const auto& [tok, delta] : bias_scratch_) {
      const float raw_diff = raw_logits[tok] - max_val;
      if (raw_diff > -30.0f) {
        sum_exp -= std::exp(static_cast<double>(raw_diff));
      }
      const float biased_diff = (raw_logits[tok] + delta) - max_val;
      if (biased_diff > -30.0f) {
        sum_exp += std::exp(static_cast<double>(biased_diff));
      }
    }
  }
  if (sum_exp <= 0.0) {
    return 0.0f;
  }
  return (target_val - max_val) - static_cast<float>(std::log(sum_exp));
}

float LlamaZenzaiEngine::ComputeTokensLogSumProbLocked(
    const float* raw_logits, const std::vector<int32_t>& target_tokens,
    std::optional<float> precomputed_log_denom) {
  if (raw_logits == nullptr || n_vocab_ <= 0 || target_tokens.empty()) {
    return 0.0f;
  }
  if (target_tokens.size() == 1 && !precomputed_log_denom.has_value()) {
    return ComputeTokenLogProbLocked(raw_logits, target_tokens[0], -1, -1, 0,
                                     nullptr, 0.0f,
                                     /*apply_personal_bias=*/false);
  }

  float log_denom = 0.0f;
  if (precomputed_log_denom.has_value()) {
    log_denom = *precomputed_log_denom;
  } else {
    float max_val = raw_logits[0];
    for (int32_t t = 1; t < n_vocab_; ++t) {
      if (raw_logits[t] > max_val) {
        max_val = raw_logits[t];
      }
    }

    double sum_exp = 0.0;
    for (int32_t t = 0; t < n_vocab_; ++t) {
      const float diff = raw_logits[t] - max_val;
      if (diff > -30.0f) {
        sum_exp += std::exp(static_cast<double>(diff));
      }
    }
    if (sum_exp <= 0.0) {
      return 0.0f;
    }
    log_denom = max_val + static_cast<float>(std::log(sum_exp));
  }

  if (target_tokens.size() == 1) {
    const int32_t tok = target_tokens[0];
    if (tok < 0 || tok >= n_vocab_) {
      return -30.0f;
    }
    return raw_logits[tok] - log_denom;
  }

  double target_sum_exp = 0.0;
  float max_target = -std::numeric_limits<float>::infinity();
  for (int32_t tok : target_tokens) {
    if (tok >= 0 && tok < n_vocab_ && raw_logits[tok] > max_target) {
      max_target = raw_logits[tok];
    }
  }
  if (!std::isfinite(max_target)) {
    return -30.0f;
  }
  for (int32_t tok : target_tokens) {
    if (tok >= 0 && tok < n_vocab_) {
      const float diff = raw_logits[tok] - max_target;
      if (diff > -30.0f) {
        target_sum_exp += std::exp(static_cast<double>(diff));
      }
    }
  }
  if (target_sum_exp <= 0.0) {
    return -30.0f;
  }
  const float target_log_num =
      max_target + static_cast<float>(std::log(target_sum_exp));
  return target_log_num - log_denom;
}

ZenzaiResult LlamaZenzaiEngine::Convert(const ZenzaiRequest& req) {
  using Clock = std::chrono::steady_clock;
  const auto start_tp = Clock::now();

  ZenzaiResult result;
  if (req.prompt.reading_hiragana.empty()) {
    return result;
  }

  absl::MutexLock l(mutex_);
  if (model_ == nullptr || ctx_ == nullptr || vocab_ == nullptr ||
      batch_ == nullptr) {
    return result;
  }

  const std::string prompt_str = BuildZenzaiPrompt(req.prompt);
  std::vector<int32_t> prompt_tokens =
      TokenizeLocked(prompt_str, /*add_special=*/true, /*parse_special=*/true);
  if (prompt_tokens.empty()) {
    return result;
  }

  const size_t max_prompt_tokens =
      static_cast<size_t>(std::max<int32_t>(32, n_ctx_ - 64));
  if (prompt_tokens.size() > max_prompt_tokens) {
    // Rebuild without left/right context if prompt is unusually long.
    PromptInput trimmed = req.prompt;
    trimmed.left_context.clear();
    trimmed.right_context.clear();
    prompt_tokens = TokenizeLocked(BuildZenzaiPrompt(trimmed), true, true);
    if (prompt_tokens.empty() ||
        prompt_tokens.size() >= static_cast<size_t>(n_ctx_ - 8)) {
      return result;
    }
  }

  const std::string katakana_reading =
      ReadingToKatakana(req.prompt.reading_hiragana);
  const uint64_t reading_hash =
      PersonalNgramModel::ComputeReadingHash(katakana_reading);

  // Compute longest common prefix with KV cache, leaving at least the last
  // prompt token to evaluate so its logits are available.
  size_t lcp = 0;
  const size_t max_lcp =
      std::min(cached_tokens_.size(), prompt_tokens.size() - 1);
  while (lcp < max_lcp && cached_tokens_[lcp] == prompt_tokens[lcp]) {
    ++lcp;
  }

  llama_memory_t mem = llama_get_memory(ctx_);
  if (lcp == 0) {
    llama_memory_clear(mem, false);
  } else if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(lcp), -1)) {
    llama_memory_clear(mem, false);
    lcp = 0;
  }

  const auto deadline =
      req.timeout_ms > 0
          ? start_tp + std::chrono::milliseconds(req.timeout_ms)
          : Clock::time_point::max();

  std::vector<int32_t> draft_tokens;
  if (!req.draft_text.empty()) {
    draft_tokens = TokenizeLocked(req.draft_text, /*add_special=*/false,
                                  /*parse_special=*/false);
  }

  const size_t prompt_len = prompt_tokens.size();
  const size_t prompt_suffix_len = prompt_len - lcp;
  const bool use_speculative =
      !draft_tokens.empty() &&
      prompt_suffix_len + draft_tokens.size() <= static_cast<size_t>(n_batch_) &&
      prompt_len + draft_tokens.size() + 4 < static_cast<size_t>(n_ctx_);

  std::vector<int32_t> generated_tokens;
  double total_log_prob = 0.0;
  int32_t log_prob_count = 0;
  size_t cur_pos = prompt_len;
  int32_t pending_tok = LLAMA_TOKEN_NULL;
  bool finished = false;

  if (use_speculative) {
    llama_batch_ext_clear(batch_);
    int32_t last_prompt_batch_idx = -1;
    for (size_t i = lcp; i < prompt_len; ++i) {
      const int32_t idx =
          llama_batch_ext_add_token(batch_, 0, prompt_tokens[i]);
      if (idx < 0) {
        llama_memory_clear(mem, false);
        cached_tokens_.clear();
        return result;
      }
      const llama_pos p = static_cast<llama_pos>(i);
      llama_batch_ext_set_pos(batch_, idx, &p);
      const bool is_last_prompt = (i + 1 == prompt_len);
      llama_batch_ext_set_output_logits(batch_, idx, is_last_prompt);
      if (is_last_prompt) {
        last_prompt_batch_idx = idx;
      }
    }

    std::vector<int32_t> draft_batch_indices;
    draft_batch_indices.reserve(draft_tokens.size());
    for (size_t i = 0; i < draft_tokens.size(); ++i) {
      const int32_t idx = llama_batch_ext_add_token(batch_, 0, draft_tokens[i]);
      if (idx < 0) {
        llama_memory_clear(mem, false);
        cached_tokens_.clear();
        return result;
      }
      const llama_pos p = static_cast<llama_pos>(prompt_len + i);
      llama_batch_ext_set_pos(batch_, idx, &p);
      llama_batch_ext_set_output_logits(batch_, idx, true);
      draft_batch_indices.push_back(idx);
    }

    if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
      llama_memory_clear(mem, false);
      cached_tokens_.clear();
      return result;
    }

    bool all_accepted = true;
    for (size_t i = 0; i <= draft_tokens.size(); ++i) {
      const int32_t batch_idx =
          (i == 0) ? last_prompt_batch_idx : draft_batch_indices[i - 1];
      const float* raw_logits = llama_get_logits_ith(ctx_, batch_idx);

      int32_t prev2 = -1;
      int32_t prev1 = -1;
      if (i == 0) {
        prev1 = prompt_tokens.back();
        if (prompt_tokens.size() >= 2) {
          prev2 = prompt_tokens[prompt_tokens.size() - 2];
        }
      } else if (i == 1) {
        prev2 = prompt_tokens.back();
        prev1 = draft_tokens[0];
      } else {
        prev2 = draft_tokens[i - 2];
        prev1 = draft_tokens[i - 1];
      }

      float lp = 0.0f;
      float raw_log_denom = std::numeric_limits<float>::quiet_NaN();
      const int32_t best_tok = SelectBestTokenLocked(
          raw_logits, prev2, prev1, reading_hash, req.personal_ngram,
          req.personalization_scale, &lp, &raw_log_denom);
      const std::optional<float> cached_denom =
          std::isfinite(raw_log_denom) ? std::optional<float>(raw_log_denom)
                                       : std::nullopt;

      if (i < draft_tokens.size()) {
        if (best_tok == draft_tokens[i] && !IsStopTokenLocked(best_tok)) {
          generated_tokens.push_back(best_tok);
          total_log_prob += lp;
          ++log_prob_count;
          continue;
        }
        // Mismatch (or stop token) at draft_tokens[i]: discard KV states from
        // prompt_len + i.
        all_accepted = false;
        const size_t keep_pos = prompt_len + i;
        if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(keep_pos),
                                 -1)) {
          llama_memory_clear(mem, false);
          cached_tokens_.clear();
          return result;
        }
        cur_pos = keep_pos;
        if (IsStopTokenLocked(best_tok)) {
          if (!generated_tokens.empty()) {
            const float eog_lp =
                !eog_tokens_.empty()
                    ? ComputeTokensLogSumProbLocked(raw_logits, eog_tokens_,
                                                    cached_denom)
                    : lp;
            total_log_prob += eog_lp;
            ++log_prob_count;
          }
          finished = true;
        } else {
          generated_tokens.push_back(best_tok);
          total_log_prob += lp;
          ++log_prob_count;
          pending_tok = best_tok;
        }
        break;
      } else {
        // Verified all D draft tokens; check whether EOS follows.
        if (IsStopTokenLocked(best_tok)) {
          const float eog_lp =
              !eog_tokens_.empty()
                  ? ComputeTokensLogSumProbLocked(raw_logits, eog_tokens_,
                                                  cached_denom)
                  : lp;
          total_log_prob += eog_lp;
          ++log_prob_count;
          finished = true;
        } else {
          all_accepted = false;
          cur_pos = prompt_len + draft_tokens.size();
          generated_tokens.push_back(best_tok);
          total_log_prob += lp;
          ++log_prob_count;
          pending_tok = best_tok;
        }
      }
    }

    if (all_accepted && finished) {
      cached_tokens_ = prompt_tokens;
      cached_tokens_.insert(cached_tokens_.end(), draft_tokens.begin(),
                            draft_tokens.end());

      const auto end_tp = Clock::now();
      result.elapsed_ms =
          std::chrono::duration<double, std::milli>(end_tp - start_tp).count();
      const size_t reading_chars = Util::CharsLen(req.prompt.reading_hiragana);
      const size_t out_chars = Util::CharsLen(req.draft_text);
      if (req.draft_text.empty() || !strings::IsValidUtf8(req.draft_text) ||
          ContainsZenzaiControlToken(req.draft_text) ||
          out_chars > std::max<size_t>(reading_chars * 2 + 8, 16)) {
        return result;
      }
      result.ok = true;
      result.speculative_hit = true;
      result.output_text = req.draft_text;
      result.avg_log_prob =
          log_prob_count > 0
              ? static_cast<float>(total_log_prob / log_prob_count)
              : 0.0f;
      result.sum_log_prob = static_cast<float>(total_log_prob);
      return result;
    }
  } else {
    // Evaluate prompt suffix directly in chunks up to n_batch_.
    for (size_t offset = lcp; offset < prompt_len;) {
      if (Clock::now() >= deadline) {
        llama_memory_clear(mem, false);
        cached_tokens_.clear();
        result.timed_out = true;
        result.elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start_tp)
                .count();
        return result;
      }
      const size_t chunk_end =
          std::min(prompt_len, offset + static_cast<size_t>(n_batch_));
      llama_batch_ext_clear(batch_);
      int32_t last_idx = -1;
      for (size_t i = offset; i < chunk_end; ++i) {
        const int32_t idx =
            llama_batch_ext_add_token(batch_, 0, prompt_tokens[i]);
        if (idx < 0) {
          llama_memory_clear(mem, false);
          cached_tokens_.clear();
          return result;
        }
        const llama_pos p = static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch_, idx, &p);
        const bool is_last = (i + 1 == prompt_len);
        llama_batch_ext_set_output_logits(batch_, idx, is_last);
        if (is_last) {
          last_idx = idx;
        }
      }
      if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
        llama_memory_clear(mem, false);
        cached_tokens_.clear();
        return result;
      }
      if (chunk_end == prompt_len) {
        const float* raw_logits = llama_get_logits_ith(ctx_, last_idx);
        const int32_t prev1 = prompt_tokens.back();
        const int32_t prev2 =
            prompt_tokens.size() >= 2 ? prompt_tokens[prompt_tokens.size() - 2]
                                      : -1;
        float lp = 0.0f;
        const int32_t first_tok = SelectBestTokenLocked(
            raw_logits, prev2, prev1, reading_hash, req.personal_ngram,
            req.personalization_scale, &lp);
        if (IsStopTokenLocked(first_tok)) {
          finished = true;
        } else {
          generated_tokens.push_back(first_tok);
          total_log_prob += lp;
          ++log_prob_count;
          pending_tok = first_tok;
        }
      }
      offset = chunk_end;
    }
    cur_pos = prompt_len;
  }

  // Autoregressive decoding loop for any remaining tokens.
  const int32_t max_tokens = std::max<int32_t>(1, req.max_new_tokens);
  bool looped = false;
  bool decode_failed = false;
  while (!finished && pending_tok != LLAMA_TOKEN_NULL &&
         static_cast<int32_t>(generated_tokens.size()) < max_tokens &&
         cur_pos + 1 < static_cast<size_t>(n_ctx_)) {
    if (Clock::now() >= deadline) {
      result.timed_out = true;
      break;
    }
    if (HasRepetitionLoop(generated_tokens)) {
      looped = true;
      break;
    }

    llama_batch_ext_clear(batch_);
    const int32_t idx = llama_batch_ext_add_token(batch_, 0, pending_tok);
    if (idx < 0) {
      decode_failed = true;
      break;
    }
    const llama_pos p = static_cast<llama_pos>(cur_pos);
    llama_batch_ext_set_pos(batch_, idx, &p);
    llama_batch_ext_set_output_logits(batch_, idx, true);

    if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
      llama_memory_clear(mem, false);
      cached_tokens_.clear();
      return result;
    }
    ++cur_pos;

    const int32_t prev1 = generated_tokens.back();
    const int32_t prev2 = generated_tokens.size() >= 2
                              ? generated_tokens[generated_tokens.size() - 2]
                              : prompt_tokens.back();
    const float* raw_logits = llama_get_logits_ith(ctx_, idx);
    float lp = 0.0f;
    float raw_log_denom = std::numeric_limits<float>::quiet_NaN();
    const int32_t next_tok = SelectBestTokenLocked(
        raw_logits, prev2, prev1, reading_hash, req.personal_ngram,
        req.personalization_scale, &lp, &raw_log_denom);
    if (IsStopTokenLocked(next_tok)) {
      const std::optional<float> cached_denom =
          std::isfinite(raw_log_denom) ? std::optional<float>(raw_log_denom)
                                       : std::nullopt;
      const float eog_lp =
          !eog_tokens_.empty()
              ? ComputeTokensLogSumProbLocked(raw_logits, eog_tokens_,
                                              cached_denom)
              : lp;
      total_log_prob += eog_lp;
      ++log_prob_count;
      finished = true;
      break;
    }
    generated_tokens.push_back(next_tok);
    total_log_prob += lp;
    ++log_prob_count;
    pending_tok = next_tok;
  }

  // Update cached_tokens_ to accurately reflect KV cache positions [0..cur_pos).
  cached_tokens_ = prompt_tokens;
  if (cur_pos > prompt_len) {
    const size_t extra = std::min(cur_pos - prompt_len, generated_tokens.size());
    cached_tokens_.insert(cached_tokens_.end(), generated_tokens.begin(),
                          generated_tokens.begin() + extra);
  }

  result.elapsed_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start_tp)
          .count();
  if (!finished || decode_failed || result.timed_out || looped ||
      generated_tokens.empty()) {
    return result;
  }

  std::string output = DetokenizeLocked(generated_tokens);
  // Truncate at first Zenzai control token (U+EE00..U+EE07 UTF-8: EE B8 80..87)
  // in case the model emits a PUA delimiter instead of EOS.
  for (size_t i = 0; i + 2 < output.size(); ++i) {
    const auto b0 = static_cast<unsigned char>(output[i]);
    const auto b1 = static_cast<unsigned char>(output[i + 1]);
    const auto b2 = static_cast<unsigned char>(output[i + 2]);
    if (b0 == 0xEE && b1 == 0xB8 && b2 >= 0x80 && b2 <= 0x87) {
      output.resize(i);
      break;
    }
  }
  if (output.empty() || !strings::IsValidUtf8(output) ||
      ContainsZenzaiControlToken(output)) {
    return result;
  }

  const size_t reading_chars = Util::CharsLen(req.prompt.reading_hiragana);
  const size_t out_chars = Util::CharsLen(output);
  if (out_chars > std::max<size_t>(reading_chars * 2 + 8, 16)) {
    return result;
  }

  result.ok = true;
  result.output_text = std::move(output);
  result.avg_log_prob =
      log_prob_count > 0 ? static_cast<float>(total_log_prob / log_prob_count)
                         : 0.0f;
  result.sum_log_prob = static_cast<float>(total_log_prob);
  return result;
}

ZenzaiScoreResult LlamaZenzaiEngine::ScoreCandidates(
    const ZenzaiScoreRequest& req) {
  using Clock = std::chrono::steady_clock;
  const auto start_tp = Clock::now();

  ZenzaiScoreResult result;
  result.log_probs.assign(req.candidates.size(), std::nullopt);
  if ((!req.raw_prompt_override.has_value() &&
       req.prompt.reading_hiragana.empty()) ||
      req.candidates.empty()) {
    return result;
  }

  absl::MutexLock l(mutex_);
  if (model_ == nullptr || ctx_ == nullptr || vocab_ == nullptr ||
      batch_ == nullptr) {
    return result;
  }

  const std::string prompt_str = req.raw_prompt_override.has_value()
                                     ? *req.raw_prompt_override
                                     : BuildZenzaiPrompt(req.prompt);
  std::vector<int32_t> prompt_tokens =
      TokenizeLocked(prompt_str, /*add_special=*/true, /*parse_special=*/true);
  if (prompt_tokens.empty()) {
    return result;
  }

  const size_t max_prompt_tokens =
      static_cast<size_t>(std::max<int32_t>(32, n_ctx_ - 64));
  if (prompt_tokens.size() > max_prompt_tokens) {
    if (req.raw_prompt_override.has_value()) {
      prompt_tokens.erase(
          prompt_tokens.begin() + 1,
          prompt_tokens.end() - static_cast<std::ptrdiff_t>(max_prompt_tokens - 1));
    } else {
      PromptInput trimmed = req.prompt;
      trimmed.left_context.clear();
      trimmed.right_context.clear();
      prompt_tokens = TokenizeLocked(BuildZenzaiPrompt(trimmed), true, true);
    }
    if (prompt_tokens.empty() ||
        prompt_tokens.size() >= static_cast<size_t>(n_ctx_ - 8)) {
      return result;
    }
  }

  const size_t prompt_len = prompt_tokens.size();
  const uint64_t reading_hash = PersonalNgramModel::ComputeReadingHash(
      ReadingToKatakana(req.prompt.reading_hiragana));

  std::vector<std::vector<int32_t>> cand_tokens(req.candidates.size());
  for (size_t k = 0; k < req.candidates.size(); ++k) {
    if (!req.candidates[k].empty()) {
      cand_tokens[k] = TokenizeLocked(req.candidates[k], /*add_special=*/false,
                                      /*parse_special=*/false);
    }
  }

  // Always evaluate index 0 (current Top-1) first, then sort remaining indices
  // lexicographically by token sequence to maximize KV cache prefix sharing.
  std::vector<size_t> order(req.candidates.size());
  std::iota(order.begin(), order.end(), 0);
  if (order.size() > 2) {
    std::sort(order.begin() + 1, order.end(), [&](size_t a, size_t b) {
      return cand_tokens[a] < cand_tokens[b];
    });
  }

  const bool has_eog = req.include_eos && !eog_tokens_.empty();
  const auto deadline =
      req.timeout_ms > 0
          ? start_tp + std::chrono::milliseconds(req.timeout_ms)
          : Clock::time_point::max();

  llama_memory_t mem = llama_get_memory(ctx_);
  bool has_prev = false;
  std::vector<int32_t> prev_cand_tokens;
  std::vector<float> prev_cand_step_lps;
  std::vector<size_t> scored_indices;
  scored_indices.reserve(req.candidates.size());

  for (size_t k : order) {
    if (result.scored_count > 0 && Clock::now() >= deadline) {
      result.timed_out = true;
      break;
    }

    const std::vector<int32_t>& ctoks = cand_tokens[k];
    const size_t D = ctoks.size();
    if (D == 0 || prompt_len + D + 2 >= static_cast<size_t>(n_ctx_)) {
      continue;
    }

    // Check if an identical token sequence was already scored in this call.
    std::optional<float> dup_lp;
    for (size_t prev_k : scored_indices) {
      if (cand_tokens[prev_k] == ctoks) {
        dup_lp = result.log_probs[prev_k];
        break;
      }
    }
    if (dup_lp.has_value()) {
      result.log_probs[k] = *dup_lp;
      ++result.scored_count;
      scored_indices.push_back(k);
      continue;
    }

    size_t shared_prefix = 0;
    if (has_prev && cached_tokens_.size() >= prompt_len) {
      const size_t max_shared = std::min(prev_cand_tokens.size(), D);
      while (shared_prefix < max_shared &&
             prev_cand_tokens[shared_prefix] == ctoks[shared_prefix]) {
        ++shared_prefix;
      }
    }

    std::vector<int32_t> seq;
    seq.reserve(prompt_len + D);
    seq.insert(seq.end(), prompt_tokens.begin(), prompt_tokens.end());
    seq.insert(seq.end(), ctoks.begin(), ctoks.end());
    const size_t seq_len = seq.size();

    size_t lcp = 0;
    const size_t max_lcp = std::min(cached_tokens_.size(), seq_len - 1);
    while (lcp < max_lcp && cached_tokens_[lcp] == seq[lcp]) {
      ++lcp;
    }

    // Logit at position (prompt_len + shared_prefix - 1) predicts token at
    // index |shared_prefix| (or EOS if shared_prefix == D). Recompute KV state
    // from at least that position so logits are present after llama_process().
    const size_t needed_logit_start = prompt_len + shared_prefix - 1;
    size_t eval_start = std::min(lcp, needed_logit_start);

    if (eval_start == 0) {
      llama_memory_clear(mem, false);
    } else if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(eval_start),
                                    -1)) {
      llama_memory_clear(mem, false);
      eval_start = 0;
    }

    std::vector<float> cur_step_lps(D, 0.0f);
    for (size_t j = 0; j < shared_prefix; ++j) {
      cur_step_lps[j] = prev_cand_step_lps[j];
    }
    float eos_lp = 0.0f;
    bool cand_failed = false;

    for (size_t chunk_start = eval_start; chunk_start < seq_len;) {
      const size_t chunk_end =
          std::min(seq_len, chunk_start + static_cast<size_t>(n_batch_));
      llama_batch_ext_clear(batch_);
      std::vector<int32_t> chunk_batch_indices;
      chunk_batch_indices.reserve(chunk_end - chunk_start);

      for (size_t pos = chunk_start; pos < chunk_end; ++pos) {
        const int32_t idx = llama_batch_ext_add_token(batch_, 0, seq[pos]);
        if (idx < 0) {
          cand_failed = true;
          break;
        }
        const llama_pos lp_pos = static_cast<llama_pos>(pos);
        llama_batch_ext_set_pos(batch_, idx, &lp_pos);
        llama_batch_ext_set_output_logits(batch_, idx,
                                          pos >= needed_logit_start);
        chunk_batch_indices.push_back(idx);
      }
      if (cand_failed ||
          llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
        cand_failed = true;
        break;
      }

      const size_t read_begin = std::max(chunk_start, needed_logit_start);
      for (size_t pos = read_begin; pos < chunk_end; ++pos) {
        const int32_t b_idx = chunk_batch_indices[pos - chunk_start];
        const float* raw_logits = llama_get_logits_ith(ctx_, b_idx);
        const int32_t prev1 = seq[pos];
        const int32_t prev2 = pos >= 1 ? seq[pos - 1] : -1;
        const size_t j = (pos + 1) - prompt_len;
        if (j < D) {
          cur_step_lps[j] = ComputeTokenLogProbLocked(
              raw_logits, ctoks[j], prev2, prev1, reading_hash,
              req.personal_ngram, req.personalization_scale,
              /*apply_personal_bias=*/true, /*reading_only=*/(j == 0));
        } else if (j == D && has_eog) {
          eos_lp = ComputeTokensLogSumProbLocked(raw_logits, eog_tokens_);
        }
      }
      chunk_start = chunk_end;
    }

    if (cand_failed) {
      llama_memory_clear(mem, false);
      cached_tokens_.clear();
      has_prev = false;
      continue;
    }

    double total_lp = eos_lp;
    for (float lp : cur_step_lps) {
      total_lp += lp;
    }

    cached_tokens_ = std::move(seq);
    prev_cand_tokens = ctoks;
    prev_cand_step_lps = std::move(cur_step_lps);
    has_prev = true;

    result.log_probs[k] = static_cast<float>(total_lp);
    ++result.scored_count;
    scored_indices.push_back(k);
  }

  result.ok = (result.scored_count > 0);
  result.elapsed_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start_tp)
          .count();
  return result;
}

}  // namespace zenzai
}  // namespace mozc
