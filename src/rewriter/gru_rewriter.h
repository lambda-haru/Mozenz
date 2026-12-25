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

#ifndef MOZC_REWRITER_GRU_REWRITER_H_
#define MOZC_REWRITER_GRU_REWRITER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/flags/declare.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "config/gru_config.h"
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "request/conversion_request.h"
#include "rewriter/rewriter_interface.h"
#include "rewriter/typo_corrector.h"

ABSL_DECLARE_FLAG(bool, enable_gru_rewriter);
ABSL_DECLARE_FLAG(bool, enable_gru_resegmentation);
ABSL_DECLARE_FLAG(bool, enable_gru_online_learning);
ABSL_DECLARE_FLAG(int32_t, gru_resegment_cost_threshold);
ABSL_DECLARE_FLAG(bool, show_gru_score);
ABSL_DECLARE_FLAG(double, gru_score_weight);
ABSL_DECLARE_FLAG(bool, enable_gru_auto_alpha);
ABSL_DECLARE_FLAG(double, gru_katakana_multiplier);
ABSL_DECLARE_FLAG(double, gru_hiragana_multiplier);
ABSL_DECLARE_FLAG(double, gru_hiragana_length_power);
ABSL_DECLARE_FLAG(std::string, gru_model_path);
ABSL_DECLARE_FLAG(std::string, gru_user_model_path);
ABSL_DECLARE_FLAG(std::string, gru_chardata_path);
ABSL_DECLARE_FLAG(std::string, gru_config_path);

namespace gruscorer {
class GruModel;
}
namespace charindex {
class CharIndex;
}

namespace mozc {

class ImmutableConverterInterface;

class GruRewriter : public RewriterInterface {
 public:
  struct BeamPathSnapshot {
    std::vector<std::string> segment_values;
    std::string text;
    int32_t total_viterbi_cost = 0;
    double total_penalty = 0.0;
  };

  explicit GruRewriter(const ImmutableConverterInterface* immutable_converter = nullptr);
  ~GruRewriter() override;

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

  // Explicitly initialize or reload models and configurations.
  bool Reload() override;

  void Clear() override;

  std::string active_profile() const {
    absl::MutexLock l(mutex_);
    return active_profile_;
  }

  GruPenaltyConfig penalty_config() const {
    absl::MutexLock l(mutex_);
    return penalty_config_;
  }

  double alpha_base() const {
    absl::MutexLock l(mutex_);
    return alpha_base_;
  }

  uint64_t alpha_update_count() const {
    absl::MutexLock l(mutex_);
    return alpha_update_count_;
  }

  using ZenzaiActiveCallback =
      std::function<bool(const ConversionRequest&, const Segments&)>;
  using UserBoundaryHistoryCallback =
      std::function<bool(const ConversionRequest&, const Segments&)>;

  void set_zenzai_active_callback(ZenzaiActiveCallback callback) {
    absl::MutexLock l(callback_mutex_);
    zenzai_active_callback_ = std::move(callback);
  }

  void set_user_boundary_history_callback(UserBoundaryHistoryCallback callback) {
    absl::MutexLock l(callback_mutex_);
    user_boundary_history_callback_ = std::move(callback);
  }

  void set_dictionary(const dictionary::DictionaryInterface* dictionary) {
    if (typo_corrector_) {
      typo_corrector_->set_dictionary(dictionary);
    }
  }

  TypoCorrectSpanResult EvaluateTypoCorrectionForSpan(
      const ConversionRequest& request, const Segments& segments,
      size_t seg_start, size_t seg_end, bool force_stage2_trigger) const;

  TypoCorrector* mutable_typo_corrector() const {
    return typo_corrector_.get();
  }

  float last_confidence_margin() const {
    absl::MutexLock l(margin_mutex_);
    return last_confidence_margin_;
  }

  uint64_t weights_epoch() const {
    absl::MutexLock l(mutex_);
    return weights_epoch_;
  }

  bool HasUserWeightsDelta() const;

  std::vector<float> ScoreCandidateDeltas(
      absl::string_view prefix_context,
      const std::vector<std::string>& candidates) const;

  // Scores `text` with normalized per-character GRU log-probability conditioned
  // on `prefix_context`. Returns std::nullopt if the GRU model is not loaded.
  std::optional<float> ScoreTextWithContext(absl::string_view prefix_context,
                                            absl::string_view text) const;

  double ComputeCandidatePenalty(const Segment::Candidate& cand) const;
  static double ComputeCandidatePenalty(const Segment::Candidate& cand,
                                        const GruPenaltyConfig& config);

  double ComputeCandidateScriptMultiplier(const Segment::Candidate& cand) const;

  double ComputeTextScriptMultiplier(absl::string_view text) const;
  static double ComputeTextScriptMultiplier(absl::string_view text,
                                            const GruPenaltyConfig& config);

  std::vector<BeamPathSnapshot> GetLastBeamPathsForSpan(
      const Segments& segments, size_t span_start, size_t span_end) const;

 private:
  struct ResegmentResult {
    std::vector<uint8_t> new_sizes;
    double score_diff = 0.0;
  };

  bool EnsureInitialized() const;
  bool EnsureInitializedLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void RefreshConfigLocked(const commands::Context* context) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  GruPenaltyConfig GetPenaltyConfig() const;
  bool PrepareRuntimeTuning(const commands::Context* context,
                            GruPenaltyConfig* out_config,
                            double* out_alpha_base,
                            bool* out_enable_auto_alpha) const;
  double GetEffectiveBaseAlphaLocked(const GruPenaltyConfig& config) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void SyncAlphaStateOnProfileLocked(bool profile_or_path_changed) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void CheckAlphaStateFileExternalChangeLocked() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  bool UpdateAlphaOnFinishLocked(const Segments& segments,
                                 const std::string& hist_prefix,
                                 const GruPenaltyConfig& penalty_config) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void CheckAndApplyAppProfileLocked(const commands::Context* context) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  bool SwitchProfileLocked(
      const std::string& new_profile,
      const GruPenaltyConfig& root_config) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  bool CanCheckConversionResegmentation(const ConversionRequest& request,
                                        const Segments& segments,
                                        bool allow_when_resized) const;
  std::optional<GruPenaltyConfig> PrepareResegmentationConfig(
      const commands::Context* context,
      double* out_alpha_base = nullptr,
      bool* out_enable_auto_alpha = nullptr) const;

  std::optional<ResegmentResult> EvaluateResegmentation(
      const Segments& segments,
      size_t start_seg_idx,
      const std::string& prefix_context,
      const GruPenaltyConfig& penalty_config,
      double alpha,
      bool enable_auto_alpha,
      size_t focused_seg_idx = static_cast<size_t>(-1),
      int focused_cand_idx = 0,
      size_t end_seg_idx = static_cast<size_t>(-1)) const;

  bool ApplyGruEnglishFallbackScoring(const ConversionRequest& request,
                                      const GruPenaltyConfig& penalty_config,
                                      bool is_live_conversion,
                                      const std::string& hist_prefix,
                                      const std::string& active_profile,
                                      Segments* segments) const;

  bool RerankSegmentsWithBeamSearch(
      Segments* segments,
      size_t start_seg_idx,
      const std::string& prefix_context,
      const GruPenaltyConfig& penalty_config,
      double alpha_base,
      bool enable_auto_alpha,
      bool show_score) const;

  bool ShouldYieldToZenzai(const ConversionRequest& request,
                           const Segments& segments) const;
  bool HasUserBoundaryHistory(const ConversionRequest& request,
                              const Segments& segments) const;
  void SetLastConfidenceMargin(float margin) const;

  mutable absl::Mutex mutex_;
  mutable std::unique_ptr<gruscorer::GruModel> model_ ABSL_GUARDED_BY(mutex_);
  mutable std::unique_ptr<charindex::CharIndex> indexer_ ABSL_GUARDED_BY(mutex_);
  mutable std::string loaded_model_path_ ABSL_GUARDED_BY(mutex_);
  mutable std::string loaded_chardata_path_ ABSL_GUARDED_BY(mutex_);
  mutable std::string user_model_path_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_cfg_chardata_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_cfg_model_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_cfg_user_model_ ABSL_GUARDED_BY(mutex_);
  mutable std::string last_cfg_profile_ ABSL_GUARDED_BY(mutex_);
  mutable bool init_failed_ ABSL_GUARDED_BY(mutex_) = false;
  mutable std::string active_profile_ ABSL_GUARDED_BY(mutex_) = "default";
  mutable std::string last_root_default_profile_ ABSL_GUARDED_BY(mutex_) =
      "default";
  mutable std::string config_file_path_ ABSL_GUARDED_BY(mutex_);
  mutable GruPenaltyConfig root_penalty_config_ ABSL_GUARDED_BY(mutex_);
  mutable GruPenaltyConfig penalty_config_ ABSL_GUARDED_BY(mutex_);
  mutable bool config_loaded_ ABSL_GUARDED_BY(mutex_) = false;
  mutable int64_t last_config_mtime_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable absl::Time last_config_check_time_ ABSL_GUARDED_BY(mutex_) = absl::InfinitePast();
  mutable uint64_t last_weight_revert_id_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable uint64_t last_alpha_revert_id_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable bool last_commit_trained_weights_ ABSL_GUARDED_BY(mutex_) = false;
  mutable int32_t unsaved_updates_count_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable bool loaded_has_user_model_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool is_initialized_ ABSL_GUARDED_BY(mutex_) = false;
  mutable uint64_t weights_epoch_ ABSL_GUARDED_BY(mutex_) = 0;

  mutable absl::Mutex beam_mutex_;
  mutable std::vector<std::string> last_beam_keys_ ABSL_GUARDED_BY(beam_mutex_);
  mutable size_t last_beam_start_seg_idx_ ABSL_GUARDED_BY(beam_mutex_) = 0;
  struct StoredBeamPath {
    std::vector<std::string> segment_values;
    std::vector<double> segment_penalties;
  };
  mutable std::vector<StoredBeamPath> last_beam_paths_
      ABSL_GUARDED_BY(beam_mutex_);

  mutable double alpha_base_ ABSL_GUARDED_BY(mutex_) = 800.0;
  mutable double alpha_anchor_ ABSL_GUARDED_BY(mutex_) = 800.0;
  mutable uint64_t alpha_update_count_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable std::string alpha_state_path_ ABSL_GUARDED_BY(mutex_);
  mutable int64_t last_alpha_mtime_ ABSL_GUARDED_BY(mutex_) = 0;
  mutable bool loaded_has_alpha_state_ ABSL_GUARDED_BY(mutex_) = false;
  mutable bool has_alpha_revert_snapshot_ ABSL_GUARDED_BY(mutex_) = false;
  mutable double prev_alpha_base_ ABSL_GUARDED_BY(mutex_) = 800.0;
  mutable uint64_t prev_alpha_update_count_ ABSL_GUARDED_BY(mutex_) = 0;

  mutable absl::Mutex margin_mutex_;
  mutable float last_confidence_margin_ ABSL_GUARDED_BY(margin_mutex_) = 0.0f;

  mutable absl::Mutex callback_mutex_;
  ZenzaiActiveCallback zenzai_active_callback_ ABSL_GUARDED_BY(callback_mutex_);
  UserBoundaryHistoryCallback user_boundary_history_callback_
      ABSL_GUARDED_BY(callback_mutex_);

  const ImmutableConverterInterface* immutable_converter_ = nullptr;
  std::unique_ptr<TypoCorrector> typo_corrector_;
};

}  // namespace mozc

#endif  // MOZC_REWRITER_GRU_REWRITER_H_
