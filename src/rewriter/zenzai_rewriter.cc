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

#include "rewriter/zenzai_rewriter.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/vlog.h"
#include "base/util.h"
#include "composer/composer.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "converter/attribute.h"
#include "converter/immutable_converter_interface.h"
#include "converter/segments.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "rewriter/gru_rewriter.h"
#include "zenzai/adaptive_router.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"
#include "zenzai/segment_aligner.h"
#include "zenzai/zenzai_engine.h"

ABSL_FLAG(bool, enable_zenzai_rewriter, false,
          "Enable Zenzai neural kana-kanji rewriter.");
ABSL_FLAG(std::string, zenzai_model_path, "",
          "Path to Zenzai GGUF model file. Empty uses configured/default path.");
ABSL_FLAG(std::string, zenzai_engine_mode, "",
          "Override neural engine routing mode ('auto', 'zenzai', 'gru').");

namespace mozc {
namespace {

constexpr size_t kMaxLruCacheEntries = 16;

struct JapaneseSpan {
  size_t start = 0;
  size_t end = 0;
};

bool IsBypassedSegment(const Segment& seg, bool allow_fixed_value) {
  if (!allow_fixed_value && seg.segment_type() == Segment::FIXED_VALUE) {
    return true;
  }
  if (!Util::ContainsScriptType(seg.key(), Util::HIRAGANA)) {
    return true;
  }
  if (seg.candidates_size() > 0) {
    const uint32_t attrs = seg.candidate(0).attributes;
    if ((attrs & converter::Attribute::DISABLE_RESCORING) != 0 ||
        (attrs & converter::Attribute::COMMAND_CANDIDATE) != 0) {
      return true;
    }
  }
  return false;
}

std::string SegmentTopText(const Segment& seg) {
  if (seg.candidates_size() > 0) {
    return seg.candidate(0).value;
  }
  return std::string(seg.key());
}

std::vector<JapaneseSpan> ExtractJapaneseSpans(const Segments& segments,
                                               size_t start_seg_idx,
                                               bool only_free,
                                               bool allow_fixed_value) {
  std::vector<JapaneseSpan> spans;
  const size_t total = segments.segments_size();
  for (size_t i = start_seg_idx; i < total;) {
    const Segment& seg = segments.segment(i);
    const bool eligible = (!only_free || seg.segment_type() == Segment::FREE) &&
                          (!allow_fixed_value ||
                           seg.segment_type() == Segment::FIXED_VALUE) &&
                          !IsBypassedSegment(seg, allow_fixed_value);
    if (!eligible) {
      ++i;
      continue;
    }
    const size_t span_start = i;
    while (i < total) {
      const Segment& cur = segments.segment(i);
      const bool cur_ok = (!only_free || cur.segment_type() == Segment::FREE) &&
                          (!allow_fixed_value ||
                           cur.segment_type() == Segment::FIXED_VALUE) &&
                          !IsBypassedSegment(cur, allow_fixed_value);
      if (!cur_ok) {
        break;
      }
      ++i;
    }
    spans.push_back({span_start, i});
  }
  return spans;
}

std::string BuildInitialLeftContext(const ConversionRequest* request,
                                    const Segments& segments) {
  if (segments.history_segments_size() > 0) {
    return segments.history_value();
  }
  if (request != nullptr && request->context().has_preceding_text()) {
    return request->GetSurroundingContext().first;
  }
  if (!segments.preceding_text().empty()) {
    return std::string(segments.preceding_text());
  }
  return "";
}

std::string BuildSpanLeftContext(const ConversionRequest* request,
                                 const Segments& segments, size_t span_start,
                                 size_t override_seg_idx = static_cast<size_t>(-1),
                                 int override_cand_idx = 0) {
  std::string left = BuildInitialLeftContext(request, segments);
  const size_t hist_size = segments.history_segments_size();
  for (size_t i = hist_size; i < span_start; ++i) {
    const Segment& seg = segments.segment(i);
    if (i == override_seg_idx && override_cand_idx >= 0 &&
        override_cand_idx < static_cast<int>(seg.candidates_size())) {
      left.append(seg.candidate(override_cand_idx).value);
    } else {
      left.append(SegmentTopText(seg));
    }
  }
  return left;
}

std::string BuildSpanRightContext(const ConversionRequest* request,
                                  const Segments& segments, size_t span_end) {
  std::string right;
  for (size_t i = span_end; i < segments.segments_size(); ++i) {
    right.append(SegmentTopText(segments.segment(i)));
  }
  if (request != nullptr && request->context().has_following_text()) {
    right.append(request->GetSurroundingContext().second);
  }
  return right;
}

zenzai::PromptInput BuildSpanPromptInput(
    const ConversionRequest* request, const Segments& segments,
    const JapaneseSpan& span, const GruPenaltyConfig& cfg,
    size_t override_seg_idx = static_cast<size_t>(-1),
    int override_cand_idx = 0, std::string* out_draft_text = nullptr) {
  zenzai::PromptInput prompt;
  std::string draft;
  bool all_have_cands = true;

  for (size_t i = span.start; i < span.end; ++i) {
    const Segment& seg = segments.segment(i);
    prompt.reading_hiragana.append(seg.key().data(), seg.key().size());
    if (out_draft_text != nullptr) {
      if (seg.candidates_size() > 0) {
        draft.append(seg.candidate(0).value);
      } else {
        all_have_cands = false;
      }
    }
  }
  if (out_draft_text != nullptr) {
    *out_draft_text = all_have_cands ? std::move(draft) : std::string();
  }

  prompt.left_context = BuildSpanLeftContext(
      request, segments, span.start, override_seg_idx, override_cand_idx);
  prompt.right_context = BuildSpanRightContext(request, segments, span.end);
  prompt.profile = cfg.zenzai_profile;
  prompt.topic = cfg.zenzai_topic;
  prompt.style = cfg.zenzai_style;
  prompt.preference = cfg.zenzai_preference;
  prompt.version = zenzai::ParsePromptVersion(cfg.zenzai_prompt_version);
  prompt.max_left_context_chars =
      static_cast<size_t>(std::max<int32_t>(0, cfg.zenzai_max_left_context_chars));
  prompt.max_right_context_chars =
      static_cast<size_t>(std::max<int32_t>(0, cfg.zenzai_max_right_context_chars));
  return prompt;
}

bool ApplyAlignedOutputToSpan(Segments* segments, const JapaneseSpan& span,
                              absl::string_view output_text) {
  if (segments == nullptr || output_text.empty() || span.start >= span.end) {
    return false;
  }
  const std::optional<std::vector<std::string>> aligned =
      zenzai::AlignToExistingSegments(*segments, span.start, span.end,
                                      output_text);
  if (!aligned.has_value() || aligned->size() != (span.end - span.start)) {
    return false;
  }

  bool modified = false;
  for (size_t offset = 0; offset < aligned->size(); ++offset) {
    const std::string& target = (*aligned)[offset];
    if (target.empty()) {
      continue;
    }
    Segment* seg = segments->mutable_segment(span.start + offset);
    if (seg->candidates_size() > 0 && seg->candidate(0).value == target) {
      continue;
    }

    int match_idx = -1;
    for (int ci = 1; ci < static_cast<int>(seg->candidates_size()); ++ci) {
      const auto& cand = seg->candidate(ci);
      if ((cand.attributes & converter::Attribute::COMMAND_CANDIDATE) != 0) {
        continue;
      }
      if (cand.value == target) {
        match_idx = ci;
        break;
      }
    }

    if (match_idx >= 0) {
      seg->move_candidate(match_idx, 0);
      modified = true;
      continue;
    }

    auto cand = std::make_unique<Segment::Candidate>();
    if (seg->candidates_size() > 0) {
      const Segment::Candidate& ref = seg->candidate(0);
      cand->key = ref.key;
      cand->content_key = ref.content_key;
      cand->lid = ref.lid;
      cand->rid = ref.rid;
      cand->cost = std::max<int32_t>(0, ref.cost - 10);
      cand->wcost = ref.wcost;
      cand->structure_cost = ref.structure_cost;
    } else {
      cand->key = std::string(seg->key());
      cand->content_key = cand->key;
    }
    cand->value = target;
    cand->content_value = target;
    cand->attributes |= converter::Attribute::RERANKED;
    seg->insert_candidate(0, std::move(cand));
    modified = true;
  }
  return modified;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
BuildResizeSegmentsRequest(size_t conv_seg_index,
                           const std::vector<uint8_t>& new_sizes) {
  RewriterInterface::ResizeSegmentsRequest req;
  if (new_sizes.empty() || new_sizes.size() > req.segment_sizes.size()) {
    return std::nullopt;
  }
  req.segment_index = conv_seg_index;
  for (size_t i = 0; i < new_sizes.size(); ++i) {
    req.segment_sizes[i] = new_sizes[i];
  }
  return req;
}

bool MatchesEngineCommand(const ConversionRequest& request,
                          const Segment& seg) {
  const absl::string_view key = seg.key();
  if (key == "えんじん" || key == "エンジン" || key == "engine" ||
      key == "ぜんざい" || key == "ゼンザイ" || key == "zenzai" ||
      key == "えんぎね") {
    return true;
  }
  if (request.composer().GetLength() > 0) {
    const std::string raw = request.composer().GetRawString();
    if (raw == "engine" || raw == "zenzai") {
      return true;
    }
  }
  for (size_t i = 0; i < seg.candidates_size(); ++i) {
    const absl::string_view val = seg.candidate(i).value;
    if (val == "エンジン" || val == "えんじん" || val == "engine" ||
        val == "ゼンザイ" || val == "ぜんざい" || val == "zenzai") {
      return true;
    }
  }
  return false;
}

bool MaybeInjectEngineSwitchCommands(const ConversionRequest& request,
                                     Segments* segments,
                                     zenzai::EngineMode active_mode) {
  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  if (is_live_conversion || request.options().skip_slow_rewriters ||
      segments == nullptr || segments->conversion_segments_size() != 1) {
    return false;
  }

  Segment* seg = segments->mutable_conversion_segment(0);
  if (!MatchesEngineCommand(request, *seg)) {
    return false;
  }

  constexpr absl::string_view kAutoCmd = "Mozenz: エンジン切替 [auto]";
  constexpr absl::string_view kZenzaiCmd = "Mozenz: エンジン切替 [zenzai]";
  constexpr absl::string_view kGruCmd = "Mozenz: エンジン切替 [gru]";

  for (size_t i = 0; i < seg->candidates_size(); ++i) {
    if (seg->candidate(i).value == kAutoCmd) {
      return false;
    }
  }

  const absl::string_view key = seg->key();
  auto add_cmd = [&](absl::string_view val, const std::string& desc) {
    Segment::Candidate* cand = seg->add_candidate();
    cand->value = std::string(val);
    cand->content_value = std::string(val);
    cand->key = std::string(key);
    cand->content_key = std::string(key);
    cand->description = desc;
    cand->cost = 100000;
    cand->attributes |= (converter::Attribute::NO_LEARNING |
                         converter::Attribute::COMMAND_CANDIDATE |
                         converter::Attribute::NO_VARIANTS_EXPANSION);
  };

  auto tag = [&](zenzai::EngineMode m, absl::string_view base_desc) {
    if (m == active_mode) {
      return absl::StrFormat("%s (現在有効)", base_desc);
    }
    return std::string(base_desc);
  };

  add_cmd(kAutoCmd,
          tag(zenzai::EngineMode::kAuto,
              "自動切替 (Live: GRU+Zenzai / 通常変換: Zenzai+投機検証)"));
  add_cmd(kZenzaiCmd,
          tag(zenzai::EngineMode::kZenzai, "常に Zenzai ニューラル変換を使用"));
  add_cmd(kGruCmd,
          tag(zenzai::EngineMode::kGru, "高速な GRU スコアラーのみを使用"));
  return true;
}

std::string FirstUtf8Char(absl::string_view text) {
  if (text.empty()) {
    return "";
  }
  return std::string(Util::Utf8SubString(text, 0, 1));
}

}  // namespace

ZenzaiRewriter::ZenzaiRewriter(
    const ImmutableConverterInterface* immutable_converter,
    const GruRewriter* gru_rewriter)
    : immutable_converter_(immutable_converter),
      gru_rewriter_(gru_rewriter),
      engine_(std::make_unique<zenzai::LlamaZenzaiEngine>()) {}

ZenzaiRewriter::ZenzaiRewriter(
    const ImmutableConverterInterface* immutable_converter,
    const GruRewriter* gru_rewriter,
    std::unique_ptr<zenzai::ZenzaiEngineInterface> engine)
    : immutable_converter_(immutable_converter),
      gru_rewriter_(gru_rewriter),
      engine_(std::move(engine)) {}

ZenzaiRewriter::~ZenzaiRewriter() {
  absl::MutexLock l(mutex_);
  SavePersonalNgramIfDirtyLocked();
}

void ZenzaiRewriter::ClearCacheLocked() const {
  inference_cache_.clear();
}

std::optional<zenzai::ZenzaiResult> ZenzaiRewriter::LookupCacheLocked(
    absl::string_view prompt, uint64_t epoch) const {
  for (auto it = inference_cache_.begin(); it != inference_cache_.end(); ++it) {
    if (it->ngram_epoch == epoch && it->prompt == prompt) {
      const zenzai::ZenzaiResult res = it->result;
      inference_cache_.splice(inference_cache_.begin(), inference_cache_, it);
      return res;
    }
  }
  return std::nullopt;
}

void ZenzaiRewriter::StoreCacheLocked(std::string prompt, uint64_t epoch,
                                      const zenzai::ZenzaiResult& result) const {
  if (!result.ok) {
    return;
  }
  for (auto it = inference_cache_.begin(); it != inference_cache_.end(); ++it) {
    if (it->prompt == prompt) {
      it->ngram_epoch = epoch;
      it->result = result;
      inference_cache_.splice(inference_cache_.begin(), inference_cache_, it);
      return;
    }
  }
  inference_cache_.push_front({std::move(prompt), epoch, result});
  while (inference_cache_.size() > kMaxLruCacheEntries) {
    inference_cache_.pop_back();
  }
}

bool ZenzaiRewriter::SavePersonalNgramIfDirtyLocked() const {
  if (!ngram_dirty_ || user_ngram_path_.empty() || !ngram_loaded_) {
    return true;
  }
  if (personal_ngram_.Save(user_ngram_path_)) {
    ngram_dirty_ = false;
    return true;
  }
  return false;
}

void ZenzaiRewriter::EnsurePersonalNgramLoadedLocked() const {
  const uint64_t vocab_fp = engine_ ? engine_->VocabFingerprint() : 0;
  const std::string target_ngram_path =
      !effective_config_.zenzai_user_ngram_path.empty()
          ? effective_config_.zenzai_user_ngram_path
          : config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
                active_profile_);

  if (ngram_loaded_ && user_ngram_path_ == target_ngram_path &&
      loaded_vocab_fp_ == vocab_fp) {
    return;
  }

  SavePersonalNgramIfDirtyLocked();

  user_ngram_path_ = target_ngram_path;
  loaded_vocab_fp_ = vocab_fp;
  const_cast<zenzai::PersonalNgramModel&>(personal_ngram_).Reset();
  if (!user_ngram_path_.empty() && std::filesystem::exists(user_ngram_path_)) {
    if (!const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
             .Load(user_ngram_path_, vocab_fp)) {
      const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
          .set_vocab_fingerprint(vocab_fp);
    }
  } else {
    const_cast<zenzai::PersonalNgramModel&>(personal_ngram_)
        .set_vocab_fingerprint(vocab_fp);
  }
  ngram_loaded_ = true;
  ngram_dirty_ = false;
  ++personal_ngram_epoch_;
  last_revert_id_ = 0;
  ClearCacheLocked();
}

void ZenzaiRewriter::SwitchProfileLocked(
    const std::string& target_profile,
    const GruPenaltyConfig& root_config) const {
  const std::string effective =
      target_profile.empty() ? "default" : target_profile;
  effective_config_ = config::GruConfigManager::GetEffectiveProfileConfig(
      root_config, effective);
  if (active_profile_ != effective) {
    SavePersonalNgramIfDirtyLocked();
    active_profile_ = effective;
    ngram_loaded_ = false;
  }
}

bool ZenzaiRewriter::RefreshRuntimeStateLocked(const commands::Context* context,
                                               bool ensure_engine_loaded) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter)) {
    return false;
  }

  const absl::Time now = absl::Now();
  const bool should_check_config =
      (last_config_mtime_ == 0 ||
       (now - last_config_check_time_) >= absl::Seconds(1));

  if (should_check_config) {
    last_config_check_time_ = now;
    if (config_file_path_.empty()) {
      config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
          absl::GetFlag(FLAGS_gru_config_path), /*allow_in_test=*/false);
    }

    const int64_t current_mtime =
        config::GruConfigManager::GetFileMtime(config_file_path_);
    if (current_mtime != last_config_mtime_ || last_config_mtime_ == 0) {
      last_config_mtime_ = current_mtime;
      GruPenaltyConfig base;
      base.enable_zenzai_rewriter = absl::GetFlag(FLAGS_enable_zenzai_rewriter);
      base.zenzai_model_path = absl::GetFlag(FLAGS_zenzai_model_path);
      if (!absl::GetFlag(FLAGS_zenzai_engine_mode).empty()) {
        base.neural_engine_mode = absl::GetFlag(FLAGS_zenzai_engine_mode);
      }

      GruPenaltyConfig root_cfg;
      if (!config_file_path_.empty() &&
          std::filesystem::exists(config_file_path_)) {
        root_cfg =
            config::GruConfigManager::ParseConfigFile(config_file_path_, base);
      } else {
        root_cfg = base;
      }
      config::GruConfigManager::ApplyEnvOverrides(&root_cfg);
      root_config_ = root_cfg;

      const std::string target_profile =
          config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                   context);
      SwitchProfileLocked(target_profile, root_config_);
    } else if (context != nullptr) {
      const std::string target_profile =
          config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                   context);
      SwitchProfileLocked(target_profile, root_config_);
    }
  } else if (context != nullptr) {
    const std::string target_profile =
        config::GruConfigManager::ResolveActiveProfileForContext(root_config_,
                                                                 context);
    SwitchProfileLocked(target_profile, root_config_);
  }

  if (!effective_config_.enable_zenzai_rewriter) {
    return false;
  }

  const std::string configured_model_path =
      !effective_config_.zenzai_model_path.empty()
          ? effective_config_.zenzai_model_path
          : absl::GetFlag(FLAGS_zenzai_model_path);
  const std::string resolved_model_path =
      config::GruConfigManager::ResolveZenzaiModelFilePath(
          configured_model_path);

  if (ensure_engine_loaded && engine_ && !resolved_model_path.empty()) {
    const bool need_load =
        !engine_->IsLoaded() || loaded_model_path_ != resolved_model_path ||
        loaded_threads_ != effective_config_.zenzai_threads ||
        loaded_gpu_layers_ != effective_config_.zenzai_gpu_layers;
    if (need_load) {
      zenzai::ZenzaiModelOptions opts;
      opts.n_threads = effective_config_.zenzai_threads;
      opts.n_gpu_layers = effective_config_.zenzai_gpu_layers;
      if (engine_->LoadModel(resolved_model_path, opts)) {
        loaded_model_path_ = resolved_model_path;
        loaded_threads_ = effective_config_.zenzai_threads;
        loaded_gpu_layers_ = effective_config_.zenzai_gpu_layers;
        ClearCacheLocked();
      } else {
        LOG(WARNING) << "ZenzaiRewriter: Failed to load GGUF model from "
                     << resolved_model_path;
      }
    }
  }

  if (ensure_engine_loaded) {
    EnsurePersonalNgramLoadedLocked();
  }
  return true;
}

ZenzaiRewriter::RuntimeSnapshot ZenzaiRewriter::MakeRuntimeSnapshotLocked()
    const {
  RuntimeSnapshot snap;
  snap.config = effective_config_;
  const std::string mode_override = absl::GetFlag(FLAGS_zenzai_engine_mode);
  snap.engine_mode = zenzai::ParseEngineMode(
      !mode_override.empty() ? mode_override
                             : effective_config_.neural_engine_mode);
  snap.router_config.live_latency_budget_ms = static_cast<double>(
      std::max<int32_t>(1, effective_config_.zenzai_live_latency_budget_ms));
  snap.router_config.live_escalation_min_chars = static_cast<size_t>(
      std::max<int32_t>(1, effective_config_.zenzai_live_escalation_min_chars));
  snap.router_config.live_low_confidence_margin =
      effective_config_.zenzai_live_low_confidence_margin;

  const std::string configured_model_path =
      !effective_config_.zenzai_model_path.empty()
          ? effective_config_.zenzai_model_path
          : absl::GetFlag(FLAGS_zenzai_model_path);
  snap.resolved_model_path =
      config::GruConfigManager::ResolveZenzaiModelFilePath(
          configured_model_path);
  snap.engine_loaded = engine_ && engine_->IsLoaded();
  snap.ngram_epoch = personal_ngram_epoch_;
  return snap;
}

bool ZenzaiRewriter::ShouldHandle(const ConversionRequest& request,
                                  const Segments& segments) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters) {
    return false;
  }

  absl::MutexLock l(mutex_);
  if (!RefreshRuntimeStateLocked(&request.context(),
                                 /*ensure_engine_loaded=*/false)) {
    return false;
  }
  const RuntimeSnapshot snap = MakeRuntimeSnapshotLocked();
  const bool zenzai_available =
      snap.engine_loaded || !snap.resolved_model_path.empty();
  if (!zenzai_available || snap.engine_mode == zenzai::EngineMode::kGru) {
    return false;
  }
  if (snap.engine_mode == zenzai::EngineMode::kZenzai) {
    return true;
  }
  if (router_.is_in_cooldown()) {
    return false;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  if (!is_live_conversion) {
    return true;
  }

  if (router_.has_latency_sample() &&
      router_.latency_ema_ms() > snap.router_config.live_latency_budget_ms) {
    return false;
  }
  if (router_.is_live_session_escalated()) {
    return true;
  }

  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      segments, segments.history_segments_size(), /*only_free=*/false,
      /*allow_fixed_value=*/false);
  for (const JapaneseSpan& span : spans) {
    size_t span_chars = 0;
    for (size_t i = span.start; i < span.end; ++i) {
      span_chars += Util::CharsLen(segments.segment(i).key());
    }
    const bool has_left = !BuildSpanLeftContext(&request, segments, span.start)
                               .empty();
    if (span_chars >= snap.router_config.live_escalation_min_chars ||
        (span.end - span.start) >= 2 || (has_left && span_chars >= 2)) {
      return true;
    }
  }
  return false;
}

zenzai::ZenzaiResult ZenzaiRewriter::ConvertSpan(
    const zenzai::PromptInput& prompt, absl::string_view draft_text,
    const RuntimeSnapshot& snap, int32_t timeout_ms,
    bool record_router_outcome) const {
  const std::string prompt_key = zenzai::BuildZenzaiPrompt(prompt);
  {
    absl::MutexLock l(mutex_);
    if (auto cached = LookupCacheLocked(prompt_key, snap.ngram_epoch);
        cached.has_value()) {
      return *cached;
    }
  }

  zenzai::ZenzaiRequest zreq;
  zreq.prompt = prompt;
  zreq.draft_text = std::string(draft_text);
  zreq.timeout_ms = timeout_ms;
  if (snap.config.enable_zenzai_personalization) {
    zreq.personal_ngram = &personal_ngram_;
    zreq.personalization_scale =
        static_cast<float>(snap.config.zenzai_personalization_scale);
  }

  zenzai::ZenzaiResult res = engine_->Convert(zreq);
  if (record_router_outcome) {
    router_.RecordZenzaiOutcome(res.elapsed_ms, res.timed_out,
                                snap.router_config);
  }

  if (res.ok) {
    absl::MutexLock l(mutex_);
    if (personal_ngram_epoch_ == snap.ngram_epoch) {
      StoreCacheLocked(prompt_key, snap.ngram_epoch, res);
    }
  }
  return res;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckResizeInternal(const ConversionRequest& request,
                                    const Segments& segments,
                                    bool allow_when_resized) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters || immutable_converter_ == nullptr) {
    return std::nullopt;
  }
  if (!allow_when_resized && segments.resized()) {
    return std::nullopt;
  }
  if (segments.conversion_segments_size() == 0 ||
      request.request_type() != ConversionRequest::CONVERSION) {
    return std::nullopt;
  }

  RuntimeSnapshot snap;
  {
    absl::MutexLock l(mutex_);
    if (!RefreshRuntimeStateLocked(&request.context(),
                                   /*ensure_engine_loaded=*/true)) {
      return std::nullopt;
    }
    snap = MakeRuntimeSnapshotLocked();
  }
  if (!snap.engine_loaded) {
    return std::nullopt;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);
  const size_t history_size = segments.history_segments_size();
  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      segments, history_size, /*only_free=*/allow_when_resized,
      /*allow_fixed_value=*/false);

  for (const JapaneseSpan& span : spans) {
    std::string draft_text;
    const zenzai::PromptInput prompt = BuildSpanPromptInput(
        &request, segments, span, snap.config, static_cast<size_t>(-1), 0,
        &draft_text);

    zenzai::RouteInput rinput;
    rinput.mode = snap.engine_mode;
    rinput.zenzai_available = true;
    rinput.is_live_conversion = is_live_conversion;
    rinput.span_char_len = Util::CharsLen(prompt.reading_hiragana);
    rinput.num_segments = span.end - span.start;
    rinput.has_left_context = !prompt.left_context.empty();
    if (gru_rewriter_ != nullptr) {
      rinput.gru_confidence_margin =
          static_cast<double>(gru_rewriter_->last_confidence_margin());
    }

    if (router_.SelectEngine(rinput, snap.router_config) !=
        zenzai::SelectedEngine::kZenzai) {
      continue;
    }

    const int32_t timeout_ms =
        is_live_conversion ? snap.config.zenzai_live_timeout_ms
                           : snap.config.zenzai_conversion_timeout_ms;
    const zenzai::ZenzaiResult res = ConvertSpan(
        prompt, draft_text, snap, timeout_ms, /*record_router_outcome=*/true);
    if (!res.ok || res.output_text.empty()) {
      continue;
    }

    const std::optional<std::vector<uint8_t>> new_sizes =
        zenzai::ProposeResizeForOutput(segments, span.start, span.end,
                                       res.output_text, immutable_converter_);
    if (new_sizes.has_value()) {
      if (auto req = BuildResizeSegmentsRequest(span.start - history_size,
                                                *new_sizes);
          req.has_value()) {
        return req;
      }
    }
  }
  return std::nullopt;
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckResizeSegmentsRequest(const ConversionRequest& request,
                                           const Segments& segments) const {
  return CheckResizeInternal(request, segments, /*allow_when_resized=*/false);
}

std::optional<RewriterInterface::ResizeSegmentsRequest>
ZenzaiRewriter::CheckAdditionalResizeSegmentsRequest(
    const ConversionRequest& request, const Segments& segments) const {
  return CheckResizeInternal(request, segments, /*allow_when_resized=*/true);
}

bool ZenzaiRewriter::Rewrite(const ConversionRequest& request,
                             Segments* segments) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) ||
      request.options().skip_slow_rewriters || segments == nullptr ||
      segments->conversion_segments_size() == 0) {
    return false;
  }

  RuntimeSnapshot snap;
  {
    absl::MutexLock l(mutex_);
    if (!RefreshRuntimeStateLocked(&request.context(),
                                   /*ensure_engine_loaded=*/true)) {
      return false;
    }
    snap = MakeRuntimeSnapshotLocked();
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  // Detect fresh composition session after Esc/Cancel so live hysteresis does
  // not bleed across unrelated inputs.
  if (is_live_conversion) {
    std::string cur_key;
    for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
      const absl::string_view k = segments->conversion_segment(i).key();
      cur_key.append(k.data(), k.size());
    }
    absl::MutexLock l(mutex_);
    if (!cur_key.empty() && !last_live_key_.empty() &&
        FirstUtf8Char(cur_key) != FirstUtf8Char(last_live_key_)) {
      router_.ResetLiveSession();
    }
    last_live_key_ = std::move(cur_key);
  }

  bool any_modified = false;
  bool used_zenzai_any = false;
  bool any_spec_hit = false;
  bool any_timed_out = false;

  if (snap.engine_loaded && snap.engine_mode != zenzai::EngineMode::kGru) {
    const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
        *segments, segments->history_segments_size(), /*only_free=*/false,
        /*allow_fixed_value=*/false);

    for (const JapaneseSpan& span : spans) {
      std::string draft_text;
      const zenzai::PromptInput prompt = BuildSpanPromptInput(
          &request, *segments, span, snap.config, static_cast<size_t>(-1), 0,
          &draft_text);

      zenzai::RouteInput rinput;
      rinput.mode = snap.engine_mode;
      rinput.zenzai_available = true;
      rinput.is_live_conversion = is_live_conversion;
      rinput.span_char_len = Util::CharsLen(prompt.reading_hiragana);
      rinput.num_segments = span.end - span.start;
      rinput.has_left_context = !prompt.left_context.empty();
      if (gru_rewriter_ != nullptr) {
        rinput.gru_confidence_margin =
            static_cast<double>(gru_rewriter_->last_confidence_margin());
      }

      if (router_.SelectEngine(rinput, snap.router_config) !=
          zenzai::SelectedEngine::kZenzai) {
        continue;
      }

      const int32_t timeout_ms =
          is_live_conversion ? snap.config.zenzai_live_timeout_ms
                             : snap.config.zenzai_conversion_timeout_ms;
      const zenzai::ZenzaiResult res = ConvertSpan(
          prompt, draft_text, snap, timeout_ms, /*record_router_outcome=*/true);
      if (res.timed_out) {
        any_timed_out = true;
      }
      if (!res.ok || res.output_text.empty()) {
        continue;
      }

      used_zenzai_any = true;
      any_spec_hit |= res.speculative_hit;
      if (ApplyAlignedOutputToSpan(segments, span, res.output_text)) {
        any_modified = true;
      }
    }
  }

  {
    absl::MutexLock l(mutex_);
    last_used_zenzai_ = used_zenzai_any;
    last_speculative_hit_ = any_spec_hit;
    last_timed_out_ = any_timed_out;
  }

  // Always allow switching neural engine mode via inline commands in non-live
  // mode (added AFTER scoring so they never appear as Top-1).
  if (MaybeInjectEngineSwitchCommands(request, segments, snap.engine_mode)) {
    any_modified = true;
  }

  return any_modified;
}

bool ZenzaiRewriter::Focus(Segments* segments, size_t segment_index,
                           int candidate_index) const {
  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter) || segments == nullptr) {
    return false;
  }
  if (segment_index >= segments->segments_size() ||
      segment_index + 1 >= segments->segments_size()) {
    return false;
  }
  const Segment& focused_seg = segments->segment(segment_index);
  if (candidate_index < 0 ||
      candidate_index >= static_cast<int>(focused_seg.candidates_size())) {
    return false;
  }

  RuntimeSnapshot snap;
  {
    absl::MutexLock l(mutex_);
    if (!RefreshRuntimeStateLocked(nullptr, /*ensure_engine_loaded=*/true)) {
      return false;
    }
    snap = MakeRuntimeSnapshotLocked();
  }
  if (!snap.engine_loaded || snap.engine_mode == zenzai::EngineMode::kGru ||
      (snap.engine_mode == zenzai::EngineMode::kAuto &&
       router_.is_in_cooldown())) {
    return false;
  }

  const size_t next_seg_idx = segment_index + 1;
  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      *segments, next_seg_idx, /*only_free=*/false,
      /*allow_fixed_value=*/false);
  if (spans.empty()) {
    return false;
  }

  bool any_modified = false;
  const JapaneseSpan& first_span = spans.front();
  std::string draft_text;
  const zenzai::PromptInput first_prompt = BuildSpanPromptInput(
      nullptr, *segments, first_span, snap.config, segment_index,
      candidate_index, &draft_text);
  const zenzai::ZenzaiResult first_res = ConvertSpan(
      first_prompt, draft_text, snap, snap.config.zenzai_conversion_timeout_ms,
      /*record_router_outcome=*/true);
  if (!first_res.ok || first_res.output_text.empty()) {
    return false;
  }

  if (immutable_converter_ != nullptr) {
    const std::optional<std::vector<uint8_t>> new_sizes =
        zenzai::ProposeResizeForOutput(*segments, first_span.start,
                                       first_span.end, first_res.output_text,
                                       immutable_converter_);
    if (new_sizes.has_value() && new_sizes->size() <= 8) {
      Segment saved_focused_seg = focused_seg;
      if (segments->Resize(first_span.start, *new_sizes)) {
        for (size_t i = 0; i <= segment_index; ++i) {
          segments->mutable_segment(i)->set_segment_type(Segment::FIXED_VALUE);
        }
        ConversionOptions conv_options;
        conv_options.request_type = RequestType::CONVERSION;
        immutable_converter_->Convert(conv_options, segments);
        *segments->mutable_segment(segment_index) = std::move(saved_focused_seg);
        segments->mutable_segment(segment_index)
            ->move_candidate(candidate_index, 0);
        any_modified = true;
      }
    }
  }

  const std::vector<JapaneseSpan> updated_spans = ExtractJapaneseSpans(
      *segments, next_seg_idx, /*only_free=*/false,
      /*allow_fixed_value=*/false);
  for (size_t idx = 0; idx < updated_spans.size(); ++idx) {
    const JapaneseSpan& span = updated_spans[idx];
    std::string span_draft;
    const zenzai::PromptInput prompt = BuildSpanPromptInput(
        nullptr, *segments, span, snap.config, segment_index, candidate_index,
        &span_draft);
    const zenzai::ZenzaiResult res =
        (idx == 0 && span.start == first_span.start)
            ? first_res
            : ConvertSpan(prompt, span_draft, snap,
                          snap.config.zenzai_conversion_timeout_ms,
                          /*record_router_outcome=*/true);
    if (res.ok && !res.output_text.empty()) {
      any_modified |= ApplyAlignedOutputToSpan(segments, span, res.output_text);
    }
  }
  return any_modified;
}

void ZenzaiRewriter::Finish(const ConversionRequest& request,
                            const Segments& segments) {
  router_.ResetLiveSession();
  {
    absl::MutexLock l(mutex_);
    last_live_key_.clear();
  }

  if (!absl::GetFlag(FLAGS_enable_zenzai_rewriter)) {
    return;
  }

  const bool is_live_conversion =
      (request.options().composer_key_selection ==
       ConversionRequest::PREDICTION_KEY);

  // Execute inline engine-switch commands when committed outside
  // EngineConverter (e.g. direct Converter/Rewriter unit tests).
  if (!is_live_conversion) {
    for (size_t i = 0; i < segments.segments_size(); ++i) {
      const Segment& seg = segments.segment(i);
      if (seg.candidates_size() == 0 ||
          seg.segment_type() != Segment::FIXED_VALUE) {
        continue;
      }
      const std::string& val = seg.candidate(0).value;
      if (!absl::StartsWith(val, "Mozenz:") &&
          !absl::StartsWith(val, "MoGRU:")) {
        continue;
      }
      absl::MutexLock l(mutex_);
      if (config_file_path_.empty()) {
        config_file_path_ = config::GruConfigManager::ResolveConfigFilePath(
            absl::GetFlag(FLAGS_gru_config_path), /*allow_in_test=*/false);
      }
      GruPenaltyConfig root_cfg;
      const config::InlineCommandResult cmd_res =
          config::GruConfigManager::ExecuteInlineCommandCandidate(
              val, &request.context(), config_file_path_, &root_cfg);
      if (cmd_res.handled) {
        root_config_ = root_cfg;
        if (cmd_res.config_saved) {
          last_config_mtime_ =
              config::GruConfigManager::GetFileMtime(config_file_path_);
        }
        SwitchProfileLocked(cmd_res.active_profile, root_cfg);
        return;
      }
    }
  }

  RuntimeSnapshot snap;
  bool used_zenzai = false;
  bool spec_hit = false;
  bool timed_out = false;
  {
    absl::MutexLock l(mutex_);
    if (!RefreshRuntimeStateLocked(&request.context(),
                                   /*ensure_engine_loaded=*/false)) {
      return;
    }
    snap = MakeRuntimeSnapshotLocked();
    used_zenzai = last_used_zenzai_;
    spec_hit = last_speculative_hit_;
    timed_out = last_timed_out_;
    last_used_zenzai_ = false;
    last_speculative_hit_ = false;
    last_timed_out_ = false;
  }

  if (!request.incognito_mode() &&
      config::GruConfigManager::IsConversionStatsEnabled(true)) {
    const std::string stats_path =
        config::GruConfigManager::GetConversionStatsPath();
    config::ConversionStatsManager::RecordNeuralEngineUsage(
        used_zenzai, spec_hit, timed_out, stats_path);
  }

  if (request.incognito_mode() ||
      request.config().history_learning_level() !=
          config::Config::DEFAULT_HISTORY ||
      !snap.config.enable_zenzai_personalization) {
    return;
  }

  if (!engine_ || !engine_->IsLoaded()) {
    return;
  }

  const std::vector<JapaneseSpan> spans = ExtractJapaneseSpans(
      segments, segments.history_segments_size(), /*only_free=*/false,
      /*allow_fixed_value=*/true);
  if (spans.empty()) {
    return;
  }

  zenzai::PersonalNgramModel::TrainConfig train_cfg;
  train_cfg.instant_mode = snap.config.enable_instant_mode;
  train_cfg.instant_boost = static_cast<float>(snap.config.zenzai_instant_boost);

  bool trained_any = false;
  for (const JapaneseSpan& span : spans) {
    std::string output_text;
    bool skip_span = false;
    for (size_t i = span.start; i < span.end; ++i) {
      const Segment& seg = segments.segment(i);
      const Segment::Candidate& cand = seg.candidate(0);
      if ((cand.attributes & (converter::Attribute::NO_HISTORY_LEARNING |
                              converter::Attribute::COMMAND_CANDIDATE)) != 0) {
        skip_span = true;
        break;
      }
      output_text.append(cand.value);
    }
    if (skip_span || output_text.empty()) {
      continue;
    }

    const zenzai::PromptInput prompt =
        BuildSpanPromptInput(&request, segments, span, snap.config);
    const std::string prompt_str = zenzai::BuildZenzaiPrompt(prompt);
    const std::vector<int32_t> ctx_tokens =
        engine_->Tokenize(prompt_str, /*add_special=*/true,
                          /*parse_special=*/true);
    const std::vector<int32_t> out_tokens =
        engine_->Tokenize(output_text, /*add_special=*/false,
                          /*parse_special=*/false);
    if (out_tokens.empty()) {
      continue;
    }

    const uint64_t rhash = zenzai::PersonalNgramModel::ComputeReadingHash(
        zenzai::ReadingToKatakana(prompt.reading_hiragana));

    absl::MutexLock l(mutex_);
    EnsurePersonalNgramLoadedLocked();
    personal_ngram_.TrainOnTokens(ctx_tokens, out_tokens, rhash, train_cfg);
    ngram_dirty_ = true;
    ++personal_ngram_epoch_;
    trained_any = true;
  }

  if (trained_any) {
    absl::MutexLock l(mutex_);
    last_revert_id_ = segments.revert_id();
    ClearCacheLocked();
    if (snap.config.enable_instant_mode) {
      SavePersonalNgramIfDirtyLocked();
    }
  }
}

void ZenzaiRewriter::Revert(const Segments& segments) {
  absl::MutexLock l(mutex_);
  if (segments.revert_id() != 0 && segments.revert_id() != last_revert_id_) {
    return;
  }
  if (!personal_ngram_.has_revert_snapshot()) {
    return;
  }
  if (personal_ngram_.RevertLastTrainStep()) {
    ngram_dirty_ = true;
    ++personal_ngram_epoch_;
    last_revert_id_ = 0;
    ClearCacheLocked();
  }
}

bool ZenzaiRewriter::Sync() {
  absl::MutexLock l(mutex_);
  return SavePersonalNgramIfDirtyLocked();
}

bool ZenzaiRewriter::Reload() {
  router_.ResetLiveSession();
  absl::MutexLock l(mutex_);
  SavePersonalNgramIfDirtyLocked();
  last_config_mtime_ = 0;
  last_config_check_time_ = absl::InfinitePast();
  last_live_key_.clear();
  ClearCacheLocked();
  return RefreshRuntimeStateLocked(nullptr, /*ensure_engine_loaded=*/true);
}

void ZenzaiRewriter::Clear() {
  router_.ResetLiveSession();
  absl::MutexLock l(mutex_);
  personal_ngram_.Reset();
  ngram_dirty_ = false;
  ++personal_ngram_epoch_;
  last_revert_id_ = 0;
  last_live_key_.clear();
  ClearCacheLocked();

  const std::string target_path =
      !user_ngram_path_.empty()
          ? user_ngram_path_
          : config::GruConfigManager::ResolveProfileZenzaiNgramFilePath(
                active_profile_);
  if (!target_path.empty() && std::filesystem::exists(target_path)) {
    std::error_code ec;
    std::filesystem::remove(target_path, ec);
  }
  if (engine_) {
    engine_->ResetKvCache();
  }
}

}  // namespace mozc
