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

#ifndef MOZC_REWRITER_ZENZAI_REWRITER_H_
#define MOZC_REWRITER_ZENZAI_REWRITER_H_

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>

#include "absl/base/thread_annotations.h"
#include "absl/flags/declare.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "config/gru_config.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "rewriter/rewriter_interface.h"
#include "zenzai/adaptive_router.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"
#include "zenzai/zenzai_engine.h"

ABSL_DECLARE_FLAG(bool, enable_zenzai_rewriter);
ABSL_DECLARE_FLAG(std::string, zenzai_model_path);
ABSL_DECLARE_FLAG(std::string, zenzai_engine_mode);

namespace mozc {

class GruRewriter;
class ImmutableConverterInterface;

// Hybrid neural kana-kanji rewriter combining Zenzai (llama.cpp GGUF) with
// GruRewriter via Policy 1 adaptive routing, Speculative Verification over
// GRU's top-1 draft, EnglishFallbackRewriter context preservation, and
// per-profile Personal N-gram online adaptation.
class ZenzaiRewriter : public RewriterInterface {
 public:
  explicit ZenzaiRewriter(
      const ImmutableConverterInterface* immutable_converter = nullptr,
      const GruRewriter* gru_rewriter = nullptr);

  // Dependency-injection constructor for unit tests.
  ZenzaiRewriter(const ImmutableConverterInterface* immutable_converter,
                 const GruRewriter* gru_rewriter,
                 std::unique_ptr<zenzai::ZenzaiEngineInterface> engine);

  ~ZenzaiRewriter() override;

  int capability(const ConversionRequest& request) const override {
    return CONVERSION | PREDICTION;
  }

  bool Rewrite(const ConversionRequest& request,
               Segments* segments) const override;

  bool Focus(Segments* segments, size_t segment_index,
             int candidate_index) const override;

  std::optional<ResizeSegmentsRequest> CheckResizeSegmentsRequest(
      const ConversionRequest& request,
      const Segments& segments) const override;

  std::optional<ResizeSegmentsRequest> CheckAdditionalResizeSegmentsRequest(
      const ConversionRequest& request,
      const Segments& segments) const override;

  void Finish(const ConversionRequest& request,
              const Segments& segments) override;

  void Revert(const Segments& segments) override;

  bool Sync() override;

  bool Reload() override;

  void Clear() override;

  // Lightweight check used by GruRewriter to yield resegmentation / Focus when
  // Zenzai is active for the current request and segments.
  bool ShouldHandle(const ConversionRequest& request,
                    const Segments& segments) const;

  std::string active_profile() const {
    absl::MutexLock l(mutex_);
    return active_profile_;
  }

  bool last_used_zenzai() const {
    absl::MutexLock l(mutex_);
    return last_used_zenzai_;
  }

  bool last_speculative_hit() const {
    absl::MutexLock l(mutex_);
    return last_speculative_hit_;
  }

  const zenzai::AdaptiveRouter& router() const { return router_; }
  const zenzai::PersonalNgramModel& personal_ngram() const {
    return personal_ngram_;
  }

 private:
  struct CacheEntry {
    std::string prompt;
    uint64_t ngram_epoch = 0;
    zenzai::ZenzaiResult result;
  };

  struct RuntimeSnapshot {
    GruPenaltyConfig config;
    zenzai::RouterConfig router_config;
    zenzai::EngineMode engine_mode = zenzai::EngineMode::kAuto;
    std::string resolved_model_path;
    bool engine_loaded = false;
    uint64_t ngram_epoch = 0;
  };

  bool RefreshRuntimeStateLocked(const commands::Context* context,
                                 bool ensure_engine_loaded) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void SwitchProfileLocked(const std::string& target_profile,
                           const GruPenaltyConfig& root_config) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void EnsurePersonalNgramLoadedLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  bool SavePersonalNgramIfDirtyLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  RuntimeSnapshot MakeRuntimeSnapshotLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  std::optional<zenzai::ZenzaiResult> LookupCacheLocked(
      absl::string_view prompt, uint64_t epoch) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void StoreCacheLocked(std::string prompt, uint64_t epoch,
                        const zenzai::ZenzaiResult& result) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void ClearCacheLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  zenzai::ZenzaiResult ConvertSpan(const zenzai::PromptInput& prompt,
                                   absl::string_view draft_text,
                                   const RuntimeSnapshot& snap,
                                   int32_t timeout_ms,
                                   bool record_router_outcome) const;

  std::optional<ResizeSegmentsRequest> CheckResizeInternal(
      const ConversionRequest& request, const Segments& segments,
      bool allow_when_resized) const;

  const ImmutableConverterInterface* immutable_converter_ = nullptr;
  const GruRewriter* gru_rewriter_ = nullptr;
  std::unique_ptr<zenzai::ZenzaiEngineInterface> engine_;

  mutable zenzai::AdaptiveRouter router_;
  zenzai::PersonalNgramModel personal_ngram_;

  mutable absl::Mutex mutex_;
  mutable std::string config_file_path_ ABSL_GUARDED_BY(mutex_);
  mutable int64_t last_config_mtime_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable absl::Time last_config_check_time_ ABSL_GUARDED_BY(mutex_) =
      absl::InfinitePast();
  mutable GruPenaltyConfig root_config_ ABSL_GUARDED_BY(mutex_);
  mutable GruPenaltyConfig effective_config_ ABSL_GUARDED_BY(mutex_);
  mutable std::string active_profile_ ABSL_GUARDED_BY(mutex_) = "default";

  mutable std::string loaded_model_path_ ABSL_GUARDED_BY(mutex_);
  mutable int32_t loaded_threads_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable int32_t loaded_gpu_layers_ ABSL_GUARDED_BY(mutex_) = -1;
  mutable std::string user_ngram_path_ ABSL_GUARDED_BY(mutex_);
  mutable uint64_t loaded_vocab_fp_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable bool ngram_loaded_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool ngram_dirty_ ABSL_GUARDED_BY(mutex_) = false;
  mutable uint64_t personal_ngram_epoch_ ABSL_GUARDED_BY(mutex_) = 1;
  mutable uint64_t last_revert_id_ ABSL_GUARDED_BY(mutex_) = 0;

  mutable std::list<CacheEntry> inference_cache_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_live_key_ ABSL_GUARDED_BY(mutex_);
  mutable bool last_used_zenzai_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool last_speculative_hit_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool last_timed_out_ ABSL_GUARDED_BY(mutex_) = false;
};

}  // namespace mozc

#endif  // MOZC_REWRITER_ZENZAI_REWRITER_H_
