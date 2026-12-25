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
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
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

// Hybrid neural kana-kanji rewriter combining Mozc dictionary/GRU candidates
// with Zenzai (llama.cpp GGUF) batch log-probability scoring, GRU learning
// delta (Δ_GRU) fusion, Policy 1 adaptive routing, and per-profile Personal
// N-gram online adaptation.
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

  bool ReviewLiveAutoCommit(
      const ConversionRequest& request, size_t review_start_index,
      absl::string_view right_context, Segments* segments,
      std::vector<bool>* flagged_segments) const override;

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

  using UserBoundaryHistoryCallback =
      std::function<bool(const ConversionRequest&, const Segments&)>;

  void set_user_boundary_history_callback(UserBoundaryHistoryCallback callback) {
    absl::MutexLock l(callback_mutex_);
    user_boundary_history_callback_ = std::move(callback);
  }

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
  struct ScoreCacheEntry {
    std::string prompt;
    std::string candidate;
    uint64_t ngram_epoch = 0;
    float log_prob = 0.0f;
  };

  struct GenCacheEntry {
    std::string prompt;
    uint64_t ngram_epoch = 0;
    bool ok = false;
    std::string output_text;
    float sum_log_prob = 0.0f;
  };

  struct SpanRerankOutcome {
    bool modified = false;
    bool used_zenzai = false;
    bool speculative_hit = false;
    bool timed_out = false;
    std::optional<float> best_zenzai_lp_per_char;
  };

  struct RuntimeSnapshot {
    GruPenaltyConfig config;
    zenzai::RouterConfig router_config;
    zenzai::EngineMode engine_mode = zenzai::EngineMode::kAuto;
    std::string resolved_model_path;
    bool engine_loaded = false;
    uint64_t ngram_epoch = 0;
  };

  bool PrepareRuntimeState(const commands::Context* context,
                           bool ensure_engine_loaded,
                           RuntimeSnapshot* out_snap,
                           bool skip_live_non_zenzai = false) const
      ABSL_LOCKS_EXCLUDED(io_mutex_, mutex_);
  bool RefreshConfigAndProfileLocked(const commands::Context* context) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void SwitchProfileLocked(const std::string& target_profile,
                           const GruPenaltyConfig& root_config,
                           bool force_refresh) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  std::string ResolveModelPathCachedLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  std::string ResolveNgramPathCachedLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void EnsurePersonalNgramLoadedUnlocked() const
      ABSL_LOCKS_EXCLUDED(io_mutex_, mutex_);
  bool SavePersonalNgramIfDirtyUnlocked() const
      ABSL_LOCKS_EXCLUDED(io_mutex_, mutex_);
  RuntimeSnapshot MakeRuntimeSnapshotLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  std::optional<float> LookupScoreCacheLocked(absl::string_view prompt,
                                              absl::string_view candidate,
                                              uint64_t epoch) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void StoreScoreCacheLocked(std::string prompt, std::string candidate,
                             uint64_t epoch, float log_prob) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  const GenCacheEntry* LookupGenCacheLocked(absl::string_view prompt,
                                            uint64_t epoch) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void StoreGenCacheLocked(std::string prompt, uint64_t epoch, bool ok,
                           std::string output_text, float sum_log_prob) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void ClearCacheLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  zenzai::ZenzaiScoreResult ScoreSpanCandidates(
      const zenzai::PromptInput& prompt,
      const std::vector<std::string>& candidates, const RuntimeSnapshot& snap,
      int32_t timeout_ms, bool record_router_outcome,
      bool update_latency_ema = false) const;

  std::optional<std::pair<std::string, float>> GenerateSpanCandidate(
      const zenzai::PromptInput& prompt, const RuntimeSnapshot& snap,
      int32_t remaining_ms, bool is_live_conversion) const;

  SpanRerankOutcome RerankSpanWithZenzai(
      Segments* segments, size_t span_start, size_t span_end,
      const zenzai::PromptInput& prompt, const RuntimeSnapshot& snap,
      int32_t timeout_ms, bool is_live_conversion) const;

  SpanRerankOutcome RefineTypoSpanWithZenzai(
      const ConversionRequest& request, Segments* segments, size_t seg_idx,
      size_t span_count, const RuntimeSnapshot& snap) const;

  zenzai::ZenzaiScoreResult ScoreReadingFreeCandidates(
      const zenzai::PromptInput& prompt,
      const std::vector<std::string>& candidates, const RuntimeSnapshot& snap,
      int32_t timeout_ms, bool record_router_outcome,
      bool update_latency_ema = false) const;

  std::optional<double> EvaluateEnglishFallbackAdvantage(
      const zenzai::PromptInput& prompt, absl::string_view jp_text,
      absl::string_view eng_text, absl::string_view gru_right_tail,
      bool is_user_word, const RuntimeSnapshot& snap, int32_t timeout_ms,
      bool update_latency_ema, bool* out_used_zenzai,
      bool* out_timed_out) const;

  bool ApplyZenzaiEnglishFallbackScoring(
      const ConversionRequest& request,
      const std::vector<std::optional<float>>& seg_zenzai_lp_per_char,
      const RuntimeSnapshot& snap, int32_t timeout_ms, bool is_live_conversion,
      Segments* segments, bool* out_used_zenzai, bool* out_timed_out) const;

  bool ReviewLiveAutoCommitEnglishFallback(
      const ConversionRequest& request, size_t review_start_index,
      absl::string_view right_context, bool zenzai_priority,
      const RuntimeSnapshot& snap, Segments* segments,
      std::vector<bool>* flagged_segments, bool* out_used_zenzai,
      bool* out_timed_out) const;

  std::optional<ResizeSegmentsRequest> CheckResizeInternal(
      const ConversionRequest& request, const Segments& segments,
      bool allow_when_resized) const;
  bool HasUserBoundaryHistory(const ConversionRequest& request,
                              const Segments& segments) const;

  const ImmutableConverterInterface* immutable_converter_ = nullptr;
  const GruRewriter* gru_rewriter_ = nullptr;
  std::unique_ptr<zenzai::ZenzaiEngineInterface> engine_;

  mutable zenzai::AdaptiveRouter router_;
  zenzai::PersonalNgramModel personal_ngram_;

  // Serializes slow model load and personal n-gram disk I/O outside `mutex_`.
  // Lock order: io_mutex_ must always be acquired before mutex_.
  mutable absl::Mutex io_mutex_;
  mutable absl::Mutex mutex_;
  mutable std::string config_file_path_ ABSL_GUARDED_BY(mutex_);
  mutable bool config_loaded_ ABSL_GUARDED_BY(mutex_) = false;
  mutable int64_t last_config_mtime_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable absl::Time last_config_check_time_ ABSL_GUARDED_BY(mutex_) =
      absl::InfinitePast();
  mutable GruPenaltyConfig root_config_ ABSL_GUARDED_BY(mutex_);
  mutable GruPenaltyConfig effective_config_ ABSL_GUARDED_BY(mutex_);
  mutable std::string active_profile_ ABSL_GUARDED_BY(mutex_) = "default";
  mutable bool personalization_state_initialized_ ABSL_GUARDED_BY(mutex_) =
      false;
  mutable bool last_personalization_enabled_ ABSL_GUARDED_BY(mutex_) = false;
  mutable double last_personalization_scale_ ABSL_GUARDED_BY(mutex_) = 0.0;

  mutable bool cached_model_path_valid_ ABSL_GUARDED_BY(mutex_) = false;
  mutable std::string cached_configured_model_path_ ABSL_GUARDED_BY(mutex_);
  mutable std::string cached_resolved_model_path_ ABSL_GUARDED_BY(mutex_);

  mutable bool cached_ngram_path_valid_ ABSL_GUARDED_BY(mutex_) = false;
  mutable std::string cached_ngram_profile_ ABSL_GUARDED_BY(mutex_);
  mutable std::string cached_configured_ngram_path_ ABSL_GUARDED_BY(mutex_);
  mutable std::string cached_resolved_ngram_path_ ABSL_GUARDED_BY(mutex_);

  mutable std::string loaded_model_path_ ABSL_GUARDED_BY(mutex_);
  mutable int32_t loaded_threads_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable int32_t loaded_gpu_layers_ ABSL_GUARDED_BY(mutex_) = -1;
  mutable std::string user_ngram_path_ ABSL_GUARDED_BY(mutex_);
  mutable uint64_t loaded_vocab_fp_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable bool ngram_loaded_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool ngram_dirty_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool loaded_has_ngram_file_ ABSL_GUARDED_BY(mutex_) = false;
  mutable absl::Time last_ngram_exists_check_time_ ABSL_GUARDED_BY(mutex_) =
      absl::InfinitePast();
  mutable int32_t unsaved_ngram_updates_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable uint64_t personal_ngram_epoch_ ABSL_GUARDED_BY(mutex_) = 1;
  mutable uint64_t last_revert_id_ ABSL_GUARDED_BY(mutex_) = 0;

  mutable absl::Mutex callback_mutex_;
  UserBoundaryHistoryCallback user_boundary_history_callback_
      ABSL_GUARDED_BY(callback_mutex_);

  // Note: *_cache_ lists must be declared before *_cache_index_ maps so the
  // maps (which hold string_views into list nodes) are destroyed first.
  mutable std::list<ScoreCacheEntry> score_cache_ ABSL_GUARDED_BY(mutex_);
  mutable absl::flat_hash_map<std::pair<absl::string_view, absl::string_view>,
                              std::list<ScoreCacheEntry>::iterator>
      score_cache_index_ ABSL_GUARDED_BY(mutex_);
  mutable std::list<GenCacheEntry> gen_cache_ ABSL_GUARDED_BY(mutex_);
  mutable absl::flat_hash_map<absl::string_view,
                              std::list<GenCacheEntry>::iterator>
      gen_cache_index_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_live_key_ ABSL_GUARDED_BY(mutex_);
  mutable bool last_used_zenzai_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool last_speculative_hit_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool last_timed_out_ ABSL_GUARDED_BY(mutex_) = false;
};

}  // namespace mozc

#endif  // MOZC_REWRITER_ZENZAI_REWRITER_H_
