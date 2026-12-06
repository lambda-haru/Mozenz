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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "config/gru_config.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/immutable_converter_interface.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "rewriter/gru_rewriter.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/zenzai_engine.h"

namespace mozc {
namespace {

class MockZenzaiEngine : public zenzai::ZenzaiEngineInterface {
 public:
  bool IsLoaded() const override { return loaded_; }

  bool LoadModel(absl::string_view model_path,
                 const zenzai::ZenzaiModelOptions& /*options*/) override {
    loaded_path_ = std::string(model_path);
    loaded_ = true;
    return true;
  }

  zenzai::ZenzaiResult Convert(const zenzai::ZenzaiRequest& req) override {
    ++convert_calls_;
    last_request_ = req;
    requests_.push_back(req);

    zenzai::ZenzaiResult res;
    res.elapsed_ms = fixed_elapsed_ms_;
    if (force_timeout_) {
      res.ok = false;
      res.timed_out = true;
      return res;
    }
    res.elapsed_ms = 12.0;

    auto it = outputs_.find(req.prompt.reading_hiragana);
    if (it == outputs_.end()) {
      res.ok = false;
      return res;
    }
    res.ok = true;
    res.output_text = it->second.first;
    res.sum_log_prob = it->second.second;
    res.speculative_hit =
        (!req.draft_text.empty() && req.draft_text == res.output_text);
    return res;
  }

  zenzai::ZenzaiScoreResult ScoreCandidates(
      const zenzai::ZenzaiScoreRequest& req) override {
    ++score_calls_;
    last_score_request_ = req;
    score_requests_.push_back(req);

    zenzai::ZenzaiScoreResult res;
    res.log_probs.assign(req.candidates.size(), std::nullopt);
    res.elapsed_ms = fixed_elapsed_ms_;
    if (force_timeout_) {
      res.ok = false;
      res.timed_out = true;
      return res;
    }
    res.elapsed_ms = 12.0;

    size_t limit = req.candidates.size();
    if (partial_timeout_after_ > 0 && req.candidates.size() > partial_timeout_after_) {
      limit = partial_timeout_after_;
      res.timed_out = true;
    }

    for (size_t i = 0; i < limit; ++i) {
      const std::string& cand = req.candidates[i];
      auto ctx_it = contextual_scores_.find(
          {req.prompt.left_context, req.prompt.reading_hiragana, cand});
      if (ctx_it != contextual_scores_.end()) {
        res.log_probs[i] = ctx_it->second;
      } else {
        auto it = scores_.find({req.prompt.reading_hiragana, cand});
        res.log_probs[i] = (it != scores_.end()) ? it->second : -15.0f;
      }
      ++res.scored_count;
    }
    res.ok = (res.scored_count > 0);
    return res;
  }

  std::vector<int32_t> Tokenize(absl::string_view text, bool /*add_special*/,
                                bool /*parse_special*/) const override {
    std::vector<int32_t> toks;
    for (unsigned char c : text) {
      toks.push_back(static_cast<int32_t>(c) + 10);
    }
    return toks;
  }

  uint64_t VocabFingerprint() const override { return vocab_fingerprint_; }
  std::string LoadedModelPath() const override { return loaded_path_; }
  void ResetKvCache() override { ++reset_kv_calls_; }

  void SetOutput(absl::string_view reading, absl::string_view output,
                 float sum_log_prob = -0.5f) {
    outputs_[std::string(reading)] = {std::string(output), sum_log_prob};
  }
  void SetScore(absl::string_view reading, absl::string_view candidate,
                float log_prob) {
    scores_[{std::string(reading), std::string(candidate)}] = log_prob;
  }
  void SetContextualScore(absl::string_view left_context,
                          absl::string_view reading, absl::string_view candidate,
                          float log_prob) {
    contextual_scores_[{std::string(left_context), std::string(reading),
                        std::string(candidate)}] = log_prob;
  }
  void set_force_timeout(bool timeout) { force_timeout_ = timeout; }
  void set_partial_timeout_after(size_t count) {
    partial_timeout_after_ = count;
  }
  void set_fixed_elapsed_ms(double ms) { fixed_elapsed_ms_ = ms; }

  int convert_calls() const { return convert_calls_; }
  int score_calls() const { return score_calls_; }
  int reset_kv_calls() const { return reset_kv_calls_; }
  const zenzai::ZenzaiRequest& last_request() const { return last_request_; }
  const zenzai::ZenzaiScoreRequest& last_score_request() const {
    return last_score_request_;
  }
  const std::vector<zenzai::ZenzaiRequest>& requests() const {
    return requests_;
  }
  const std::vector<zenzai::ZenzaiScoreRequest>& score_requests() const {
    return score_requests_;
  }
  void ClearHistory() {
    convert_calls_ = 0;
    score_calls_ = 0;
    requests_.clear();
    score_requests_.clear();
  }

 private:
  bool loaded_ = true;
  uint64_t vocab_fingerprint_ = 987654321ULL;
  std::string loaded_path_ = "mock_zenz.gguf";
  bool force_timeout_ = false;
  size_t partial_timeout_after_ = 0;
  double fixed_elapsed_ms_ = 90.0;
  int convert_calls_ = 0;
  int score_calls_ = 0;
  int reset_kv_calls_ = 0;
  std::map<std::string, std::pair<std::string, float>> outputs_;
  std::map<std::pair<std::string, std::string>, float> scores_;
  std::map<std::tuple<std::string, std::string, std::string>, float>
      contextual_scores_;
  zenzai::ZenzaiRequest last_request_;
  zenzai::ZenzaiScoreRequest last_score_request_;
  std::vector<zenzai::ZenzaiRequest> requests_;
  std::vector<zenzai::ZenzaiScoreRequest> score_requests_;
};

class StubImmutableConverter : public ImmutableConverterInterface {
 public:
  bool Convert(const ConversionOptions& /*options*/,
               Segments* segments) const override {
    if (segments == nullptr || segments->segments_size() == 0) {
      return false;
    }
    Segment* seg = segments->mutable_segment(segments->segments_size() - 1);
    if (seg->key() != "きょうきょういく") {
      return false;
    }
    auto* cand = seg->add_candidate();
    cand->key = std::string(seg->key());
    cand->value = "今日教育";
    cand->content_key = cand->key;
    cand->content_value = cand->value;
    cand->inner_segment_boundary = {
        converter::EncodeLengths(9, 6, 9, 6).value(),
        converter::EncodeLengths(15, 6, 15, 6).value(),
    };
    return true;
  }
};

void AddCandidate(Segment* seg, absl::string_view key, absl::string_view value,
                  int32_t cost = 1000, uint32_t attrs = 0) {
  auto* cand = seg->add_candidate();
  cand->key = std::string(key);
  cand->content_key = std::string(key);
  cand->value = std::string(value);
  cand->content_value = std::string(value);
  cand->cost = cost;
  cand->wcost = cost;
  cand->attributes = attrs;
}

Segment* AddSegment(Segments* segments, absl::string_view key,
                    const std::vector<std::string>& values,
                    uint32_t first_attrs = 0,
                    Segment::SegmentType type = Segment::FREE) {
  Segment* seg = segments->add_segment();
  seg->set_key(key);
  seg->set_segment_type(type);
  for (size_t i = 0; i < values.size(); ++i) {
    AddCandidate(seg, key, values[i], 1000 + static_cast<int32_t>(i) * 100,
                 i == 0 ? first_attrs : 0);
  }
  return seg;
}

ConversionRequest MakeRequest(bool live_conversion = false,
                              bool incognito = false,
                              config::Config::HistoryLearningLevel level =
                                  config::Config::DEFAULT_HISTORY) {
  ConversionRequest::Options opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = live_conversion
                                    ? ConversionRequest::PREDICTION_KEY
                                    : ConversionRequest::CONVERSION_KEY;
  opts.incognito_mode = incognito;

  auto* cfg = new config::Config();
  cfg->set_history_learning_level(level);
  static auto* owned_configs = new std::vector<std::unique_ptr<config::Config>>();
  owned_configs->emplace_back(cfg);

  return ConversionRequestBuilder()
      .SetOptions(std::move(opts))
      .SetConfigView(*cfg)
      .Build();
}

class ZenzaiRewriterTest : public mozc::testing::TestWithTempUserProfile {
 protected:
  void SetUp() override {
    TestWithTempUserProfile::SetUp();
    flag_saver_ = std::make_unique<absl::FlagSaver>();

    temp_config_file_.emplace(testing::MakeTempFileOrDie());
    temp_config_path_ = temp_config_file_->path();
    WriteConfig(config::GruConfigManager::FormatConfigIni(GruPenaltyConfig()));

    absl::SetFlag(&FLAGS_gru_config_path, temp_config_path_);
    absl::SetFlag(&FLAGS_enable_zenzai_rewriter, true);
    absl::SetFlag(&FLAGS_zenzai_engine_mode, "");
    config::GruConfigManager::InvalidateConfigCache();
    config::GruConfigManager::ClearAllWindowProfileOverrides();

    auto engine = std::make_unique<MockZenzaiEngine>();
    mock_engine_ = engine.get();
    rewriter_ = std::make_unique<ZenzaiRewriter>(
        &stub_immutable_converter_, /*gru_rewriter=*/nullptr,
        std::move(engine));
  }

  void WriteConfig(absl::string_view ini_content) {
    std::ofstream out(temp_config_path_, std::ios::trunc);
    out << ini_content;
    out.flush();
    config::GruConfigManager::InvalidateConfigCache();
    rewriter_ ? static_cast<void>(rewriter_->Reload()) : void();
  }

  std::unique_ptr<absl::FlagSaver> flag_saver_;
  std::optional<TempFile> temp_config_file_;
  std::string temp_config_path_;
  StubImmutableConverter stub_immutable_converter_;
  MockZenzaiEngine* mock_engine_ = nullptr;
  std::unique_ptr<ZenzaiRewriter> rewriter_;
};

TEST_F(ZenzaiRewriterTest, SingleSegmentRerankingTop1AndTop2Plus) {
  mock_engine_->SetScore("はし", "端", -10.0f);
  mock_engine_->SetScore("はし", "橋", -1.5f);
  mock_engine_->SetScore("はし", "箸", -0.5f);

  Segments segments;
  Segment* seg = AddSegment(&segments, "はし", {"端", "橋", "箸"});
  // Out-of-cost-diff candidate (> min_cost + 4000) must be excluded.
  AddCandidate(seg, "はし", "嘴", 6000);
  seg->mutable_candidate(0)->description = "GRU:-2.00[E:1000][α:800]";

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segments));
  EXPECT_EQ(mock_engine_->score_calls(), 1);
  EXPECT_EQ(mock_engine_->last_score_request().candidates.size(), 3);
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "箸");
  EXPECT_EQ(segments.conversion_segment(0).candidate(1).value, "橋");
  EXPECT_EQ(segments.conversion_segment(0).candidate(2).value, "端");
  EXPECT_EQ(segments.conversion_segment(0).candidate(3).value, "嘴");
  EXPECT_TRUE(rewriter_->last_used_zenzai());
  EXPECT_FALSE(rewriter_->last_speculative_hit());

  // show_gru_score ON keeps GRU tag and attaches ZENZ tag without Δ when 0.
  EXPECT_TRUE(absl::StrContains(
      segments.conversion_segment(0).candidate(2).description, "GRU:-2.00"));
  EXPECT_TRUE(absl::StrContains(
      segments.conversion_segment(0).candidate(0).description, "ZENZ:-0.50"));

  // When top-1 already matches Zenzai preference, speculative_hit is true.
  mock_engine_->SetScore("かわ", "川", -0.5f);
  mock_engine_->SetScore("かわ", "皮", -8.0f);
  Segments match_segs;
  AddSegment(&match_segs, "かわ", {"川", "皮"});
  EXPECT_FALSE(rewriter_->Rewrite(req, &match_segs));
  EXPECT_EQ(mock_engine_->score_calls(), 2);
  EXPECT_TRUE(rewriter_->last_used_zenzai());
  EXPECT_TRUE(rewriter_->last_speculative_hit());
}

TEST_F(ZenzaiRewriterTest, MultiSegmentBeamRerankingPreservesBoundaries) {
  mock_engine_->SetScore("はしをわたる", "端を亘る", -10.0f);
  mock_engine_->SetScore("はしをわたる", "橋を渡る", -1.0f);

  Segments segments;
  AddSegment(&segments, "はしを", {"端を", "橋を"});
  AddSegment(&segments, "わたる", {"亘る", "渡る"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segments));
  EXPECT_EQ(segments.conversion_segments_size(), 2);
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "橋を");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "渡る");
  EXPECT_TRUE(rewriter_->last_used_zenzai());
  EXPECT_FALSE(rewriter_->last_speculative_hit());
}

TEST_F(ZenzaiRewriterTest, AdaptiveRouterLiveHysteresisAndReset) {
  mock_engine_->SetScore("き", "木", -0.5f);
  mock_engine_->SetScore("き", "気", -6.0f);
  mock_engine_->SetScore("きょう", "今日", -0.5f);
  mock_engine_->SetScore("きょう", "京", -6.0f);
  mock_engine_->SetScore("きょうは", "今日は", -0.5f);
  mock_engine_->SetScore("きょうは", "今日ハ", -8.0f);
  mock_engine_->SetScore("あ", "あ", -0.5f);
  mock_engine_->SetScore("あ", "亜", -6.0f);

  // 1. Short 3-char live conversion with no context uses fast GRU.
  {
    Segments segs;
    AddSegment(&segs, "きょう", {"京", "今日"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_FALSE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 0);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "京");
    EXPECT_FALSE(rewriter_->router().is_live_session_escalated());
  }

  // 2. Reaching 4+ chars escalates to Zenzai and latches hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日ハ", "今日は"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_TRUE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 1);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
    EXPECT_TRUE(rewriter_->router().is_live_session_escalated());
  }

  // 3. Backspacing within same composition keeps Zenzai due to hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "き", {"気", "木"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_TRUE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 2);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "木");
  }

  // 4. Starting an unrelated live composition without Finish resets hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "あ", {"亜", "あ"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_FALSE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 2);
    EXPECT_FALSE(rewriter_->router().is_live_session_escalated());
  }
}

TEST_F(ZenzaiRewriterTest, EngineModesPartialTimeoutAndCooldownFallback) {
  mock_engine_->SetScore("き", "木", -0.5f);
  mock_engine_->SetScore("き", "気", -6.0f);
  mock_engine_->SetScore("てすと", "テスト", -0.5f);
  mock_engine_->SetScore("てすと", "てすと", -5.0f);

  // "gru" mode bypasses Zenzai even for normal conversion.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "gru");
  {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと", "テスト"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 0);
  }

  // "zenzai" mode forces Zenzai even for short live input.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "zenzai");
  {
    Segments segs;
    AddSegment(&segs, "き", {"気", "木"});
    EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(true), &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 1);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "木");
  }

  // Partial timeout retains already-scored top candidates instead of crashing.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "auto");
  mock_engine_->set_partial_timeout_after(2);
  {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと", "テスト", "手スト"});
    EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(false), &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "テスト");
    EXPECT_TRUE(rewriter_->last_used_zenzai());
  }
  mock_engine_->set_partial_timeout_after(0);

  // Reset router cooldown state cleanly, then force consecutive timeouts.
  rewriter_->Reload();
  mock_engine_->ClearHistory();
  mock_engine_->set_force_timeout(true);
  for (int i = 0; i < 2; ++i) {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと", "テスト"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
  }
  EXPECT_TRUE(rewriter_->router().is_in_cooldown());

  mock_engine_->set_force_timeout(false);
  mock_engine_->ClearHistory();
  {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと", "テスト"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 0);
  }
}

TEST_F(ZenzaiRewriterTest, PunctuationBridgingEnglishAndRightContext) {
  mock_engine_->SetScore("きのう、けんさく", "昨日、研削", -10.0f);
  mock_engine_->SetScore("きのう、けんさく", "昨日、検索", -1.0f);

  Segments segments;
  AddSegment(&segments, "AI", {"AI"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::DISABLE_RESCORING);
  AddSegment(&segments, "きのう", {"昨日"});
  AddSegment(&segments, "、", {"、"});
  AddSegment(&segments, "けんさく", {"研削", "検索"});
  AddSegment(&segments, "Google", {"Google"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::DISABLE_RESCORING);

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segments));

  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "AI");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "昨日");
  EXPECT_EQ(segments.conversion_segment(2).candidate(0).value, "、");
  EXPECT_EQ(segments.conversion_segment(3).candidate(0).value, "検索");
  EXPECT_EQ(segments.conversion_segment(4).candidate(0).value, "Google");

  EXPECT_EQ(mock_engine_->score_calls(), 1);
  EXPECT_EQ(mock_engine_->last_score_request().prompt.reading_hiragana,
            "きのう、けんさく");
  EXPECT_EQ(mock_engine_->last_score_request().prompt.left_context, "AI");
  EXPECT_EQ(mock_engine_->last_score_request().prompt.right_context, "Google");

  // Tentative FREE Japanese segment after an ASCII separator must NOT leak
  // into right_context.
  mock_engine_->ClearHistory();
  mock_engine_->SetScore("けんさく", "研削", -8.0f);
  mock_engine_->SetScore("けんさく", "検索", -1.0f);
  Segments sep_segs;
  AddSegment(&sep_segs, "けんさく", {"研削", "検索"});
  AddSegment(&sep_segs, "1", {"1"});
  AddSegment(&sep_segs, "する", {"刷る", "する"});
  rewriter_->Rewrite(req, &sep_segs);
  ASSERT_EQ(mock_engine_->score_requests().size(), 2);
  EXPECT_EQ(mock_engine_->score_requests()[0].prompt.right_context, "");
}

TEST_F(ZenzaiRewriterTest,
       LiveYieldsResizeAndSpaceResegmentUsesMozcInnerSegmentsAndCache) {
  mock_engine_->SetScore("きょうきょういく", "狂気養育", -10.0f);
  mock_engine_->SetScore("きょうきょういく", "今日教育", -1.0f);

  Segments segments;
  AddSegment(&segments, "きょうき", {"狂気"});
  AddSegment(&segments, "ょういく", {"養育"});

  // Live conversion must yield resegmentation to GruRewriter with 0 Zenzai calls
  // and ShouldHandle() must return false.
  const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
  EXPECT_FALSE(rewriter_->ShouldHandle(live_req, segments));
  EXPECT_FALSE(rewriter_->CheckResizeSegmentsRequest(live_req, segments).has_value());
  EXPECT_EQ(mock_engine_->score_calls(), 0);

  // Normal Space conversion uses Mozc inner_segments simulation + ScoreCandidates.
  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->ShouldHandle(req, segments));
  const std::optional<RewriterInterface::ResizeSegmentsRequest> resize_req =
      rewriter_->CheckResizeSegmentsRequest(req, segments);
  ASSERT_TRUE(resize_req.has_value());
  EXPECT_EQ(resize_req->segment_index, 0);
  EXPECT_EQ(resize_req->segment_sizes[0], 3);
  EXPECT_EQ(resize_req->segment_sizes[1], 5);
  EXPECT_EQ(mock_engine_->score_calls(), 1);

  // Resized segments share identical span reading and context; "今日教育"
  // is already in score_cache_, so only the uncached beam alternatives are
  // scored on Rewrite (zero redundant scoring for "今日教育").
  Segments resized;
  AddSegment(&resized, "きょう", {"京", "今日"});
  AddSegment(&resized, "きょういく", {"脅威苦", "教育"});
  EXPECT_TRUE(rewriter_->Rewrite(req, &resized));
  EXPECT_EQ(resized.conversion_segments_size(), 2);
  EXPECT_EQ(resized.conversion_segment(0).candidate(0).value, "今日");
  EXPECT_EQ(resized.conversion_segment(1).candidate(0).value, "教育");
  EXPECT_EQ(mock_engine_->score_calls(), 2);
  EXPECT_EQ(mock_engine_->last_score_request().candidates.size(), 3);
  for (const auto& c : mock_engine_->last_score_request().candidates) {
    EXPECT_NE(c, "今日教育");
  }

  // When Mozc returns no matching inner_segments, never force 1-seg merge.
  Segments unaligned;
  AddSegment(&unaligned, "あい", {"愛"});
  AddSegment(&unaligned, "うえお", {"上尾"});
  EXPECT_FALSE(rewriter_->CheckResizeSegmentsRequest(req, unaligned).has_value());
}

TEST_F(ZenzaiRewriterTest, FocusReranksTrailingSegmentsWithoutMerging) {
  mock_engine_->SetContextualScore("橋を", "わたるひと", "亘る人", -9.0f);
  mock_engine_->SetContextualScore("橋を", "わたるひと", "渡る人", -1.0f);

  Segments segments;
  AddSegment(&segments, "はしを", {"端を", "橋を"});
  AddSegment(&segments, "わたる", {"亘る", "渡る"});
  AddSegment(&segments, "ひと", {"人"});

  EXPECT_TRUE(rewriter_->Focus(&segments, 0, 1));
  EXPECT_EQ(segments.conversion_segments_size(), 3);
  EXPECT_EQ(mock_engine_->score_calls(), 1);
  EXPECT_EQ(mock_engine_->last_score_request().prompt.left_context, "橋を");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "渡る");
  EXPECT_EQ(segments.conversion_segment(2).candidate(0).value, "人");
}

TEST_F(ZenzaiRewriterTest,
       EndToEndGruDeltaFlipsZenzaiRankingAndRevertRestores) {
  const std::string model_path =
      testing::GetSourceFileOrDie({"gru_scorer", "dummy_model.bin"});
  const std::string chardata_path =
      testing::GetSourceFileOrDie({"gru_scorer", "chardata.bin"});

  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_enable_gru_online_learning, true);
  absl::SetFlag(&FLAGS_gru_model_path, model_path);
  absl::SetFlag(&FLAGS_gru_chardata_path, chardata_path);

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.show_gru_score = true;
  cfg.enable_online_learning = true;
  cfg.enable_instant_mode = true;
  cfg.instant_learning_rate = 0.80;
  cfg.instant_max_weight_delta = 2.0;
  cfg.gru_score_weight = 0.0;  // Keep initial GRU candidate ordering unchanged.
  cfg.zenzai_score_weight = 600.0;
  cfg.enable_zenzai_gru_delta = true;
  cfg.zenzai_gru_delta_weight = 1200.0;
  cfg.gru_model_path = model_path;
  cfg.gru_chardata_path = chardata_path;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  auto gru = std::make_unique<GruRewriter>(&stub_immutable_converter_);
  auto zenzai_eng = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* mock_z = zenzai_eng.get();
  ZenzaiRewriter hybrid(&stub_immutable_converter_, gru.get(),
                        std::move(zenzai_eng));

  // Give "日本" a slight Zenzai lead (-1.0 vs -1.4 = 240 cost diff).
  mock_z->SetScore("にほん", "日本", -1.0f);
  mock_z->SetScore("にほん", "二本", -1.4f);

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  {
    Segments segs;
    AddSegment(&segs, "にほん", {"二本", "日本"});
    gru->Rewrite(req, &segs);
    EXPECT_FALSE(gru->HasUserWeightsDelta());
    EXPECT_TRUE(hybrid.Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "日本");
    EXPECT_FALSE(
        absl::StrContains(segs.conversion_segment(0).candidate(0).description,
                          "[Δ:"));
  }

  // Train GRU on "二本" via Finish().
  Segments commit;
  commit.set_revert_id(77);
  AddSegment(&commit, "にほん", {"二本"}, 0, Segment::FIXED_VALUE);
  gru->Finish(req, commit);
  ASSERT_TRUE(gru->HasUserWeightsDelta());

  const std::vector<float> deltas =
      gru->ScoreCandidateDeltas("", {"日本", "二本"});
  ASSERT_EQ(deltas.size(), 2);
  EXPECT_GT(deltas[1], deltas[0]);

  // Now Δ_GRU should flip Zenzai's ranking from "日本" to "二本" and print Δ.
  {
    Segments segs;
    AddSegment(&segs, "にほん", {"日本", "二本"});
    gru->Rewrite(req, &segs);
    EXPECT_TRUE(hybrid.Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "二本");
    const std::string& desc =
        segs.conversion_segment(0).candidate(0).description;
    EXPECT_TRUE(absl::StrContains(desc, "GRU:"));
    EXPECT_TRUE(absl::StrContains(desc, "ZENZ:"));
    EXPECT_TRUE(absl::StrContains(desc, "[Δ:"));
  }

  // Revert() restores baseline GRU weights and restores "日本" to Top-1.
  gru->Revert(commit);
  EXPECT_FALSE(gru->HasUserWeightsDelta());
  {
    Segments segs;
    AddSegment(&segs, "にほん", {"二本", "日本"});
    gru->Rewrite(req, &segs);
    EXPECT_TRUE(hybrid.Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "日本");
  }
}

TEST_F(ZenzaiRewriterTest, FinishRevertIncognitoInstantAndProfileIsolation) {
  auto make_committed = [](absl::string_view key, absl::string_view val,
                           uint64_t revert_id, uint32_t attrs = 0) {
    Segments segs;
    segs.set_revert_id(revert_id);
    Segment* seg = AddSegment(&segs, key, {std::string(val)}, attrs,
                              Segment::FIXED_VALUE);
    seg->mutable_candidate(0)->value = std::string(val);
    return segs;
  };

  // Incognito must never train PersonalNgramModel.
  {
    Segments segs = make_committed("きかい", "奇怪", 1);
    rewriter_->Finish(MakeRequest(/*live=*/false, /*incognito=*/true), segs);
    EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);
  }

  // NO_HISTORY_LEARNING attribute must never train PersonalNgramModel.
  {
    Segments segs = make_committed("きかい", "奇怪", 2,
                                   converter::Attribute::NO_HISTORY_LEARNING);
    rewriter_->Finish(MakeRequest(/*live=*/false, /*incognito=*/false), segs);
    EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);
  }

  // Normal commit trains personal N-gram and Revert undoes it cleanly.
  {
    Segments segs = make_committed("きかい", "奇怪", 3);
    rewriter_->Finish(MakeRequest(/*live=*/false, /*incognito=*/false), segs);
    EXPECT_GT(rewriter_->personal_ngram().EntryCount(), 0);
    EXPECT_TRUE(rewriter_->personal_ngram().has_revert_snapshot());

    rewriter_->Revert(segs);
    EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);
  }

  // Switch profile -> train in "coding" -> switch to "casual" (isolated empty)
  // -> switch back to "coding" (restored from profile disk file).
  {
    GruPenaltyConfig cfg;
    cfg.current_profile = "coding";
    cfg.enable_instant_mode = true;
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
    EXPECT_EQ(rewriter_->active_profile(), "coding");

    Segments segs = make_committed("こうど", "高度", 4);
    rewriter_->Finish(MakeRequest(/*live=*/false, /*incognito=*/false), segs);
    const size_t coding_entries = rewriter_->personal_ngram().EntryCount();
    EXPECT_GT(coding_entries, 0);

    cfg.current_profile = "casual";
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
    EXPECT_EQ(rewriter_->active_profile(), "casual");
    EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);

    cfg.current_profile = "coding";
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
    EXPECT_EQ(rewriter_->active_profile(), "coding");
    EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), coding_entries);
  }
}

TEST_F(ZenzaiRewriterTest, InlineEngineSwitchCommandInjectedAndExecuted) {
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "gru");

  // Non-live conversion on "えんじん" injects engine switch commands even when
  // current mode is "gru".
  Segments segs;
  AddSegment(&segs, "えんじん", {"エンジン"});
  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segs));

  bool found_auto = false;
  bool found_zenzai = false;
  bool found_gru = false;
  for (size_t i = 0; i < segs.conversion_segment(0).candidates_size(); ++i) {
    const auto& cand = segs.conversion_segment(0).candidate(i);
    if (cand.value == "Mozenz: エンジン切替 [auto]") found_auto = true;
    if (cand.value == "Mozenz: エンジン切替 [zenzai]") found_zenzai = true;
    if (cand.value == "Mozenz: エンジン切替 [gru]") found_gru = true;
  }
  EXPECT_TRUE(found_auto);
  EXPECT_TRUE(found_zenzai);
  EXPECT_TRUE(found_gru);

  // Live conversion must NEVER inject inline commands.
  Segments live_segs;
  AddSegment(&live_segs, "えんじん", {"エンジン"});
  EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/true),
                                  &live_segs));

  // Committing "Mozenz: エンジン切替 [zenzai]" updates gru_config.ini.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "");
  Segments commit_segs;
  Segment* cseg = commit_segs.add_segment();
  cseg->set_key("えんじん");
  cseg->set_segment_type(Segment::FIXED_VALUE);
  AddCandidate(cseg, "えんじん", "Mozenz: エンジン切替 [zenzai]", 1000,
               converter::Attribute::COMMAND_CANDIDATE |
                   converter::Attribute::NO_LEARNING);
  rewriter_->Finish(req, commit_segs);

  const GruPenaltyConfig updated =
      config::GruConfigManager::LoadConfig(temp_config_path_);
  EXPECT_EQ(updated.neural_engine_mode, "zenzai");
}

TEST_F(ZenzaiRewriterTest, DisableResegmentationSuppressesZenzaiResize) {
  mock_engine_->SetScore("きょうきょういく", "狂気養育", -10.0f);
  mock_engine_->SetScore("きょうきょういく", "今日教育", -1.0f);

  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_resegmentation = false;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments segments;
  AddSegment(&segments, "きょうき", {"狂気"});
  AddSegment(&segments, "ょういく", {"養育"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_FALSE(rewriter_->CheckResizeSegmentsRequest(req, segments).has_value());
  EXPECT_EQ(mock_engine_->score_calls(), 0);
}

TEST_F(ZenzaiRewriterTest, AlwaysZenzaiModeYieldsLiveShouldHandleOnly) {
  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments segments;
  AddSegment(&segments, "はし", {"端", "橋"});

  EXPECT_FALSE(
      rewriter_->ShouldHandle(MakeRequest(/*live_conversion=*/true), segments));
  EXPECT_TRUE(
      rewriter_->ShouldHandle(MakeRequest(/*live_conversion=*/false), segments));
}

TEST_F(ZenzaiRewriterTest, ExternalNgramDeletionResetsInMemoryNgramAndSync) {
  const std::string ngram_path =
      config::GruConfigManager::ResolveProfileZenzaiNgramFilePath("default");
  ASSERT_FALSE(ngram_path.empty());

  Segments commit;
  commit.set_revert_id(55);
  AddSegment(&commit, "きかい", {"奇怪"}, 0, Segment::FIXED_VALUE);
  rewriter_->Finish(MakeRequest(/*live_conversion=*/false), commit);
  ASSERT_GT(rewriter_->personal_ngram().EntryCount(), 0);
  ASSERT_TRUE(rewriter_->Sync());
  ASSERT_TRUE(std::filesystem::exists(ngram_path));

  // Simulate user clicking "Reset Zenzai Personal N-gram" in GUI.
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::remove(ngram_path, ec));
  ASSERT_FALSE(std::filesystem::exists(ngram_path));

  // Trigger a Rewrite() with a different reading so EnsurePersonalNgramLoadedLocked()
  // detects external deletion and resets in-memory personal_ngram_.
  mock_engine_->SetScore("はし", "橋", -1.0f);
  mock_engine_->SetScore("はし", "箸", -2.0f);
  Segments probe;
  AddSegment(&probe, "はし", {"箸", "橋"});
  rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &probe);
  EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);

  // Sync() afterwards must NOT recreate old N-gram data on disk.
  EXPECT_TRUE(rewriter_->Sync());
  EXPECT_FALSE(std::filesystem::exists(ngram_path));
}

TEST_F(ZenzaiRewriterTest, HotReloadNeuralEngineModeWhenFlagEmpty) {
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "");

  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments segs_gru;
  AddSegment(&segs_gru, "はし", {"端", "橋"});
  mock_engine_->SetScore("はし", "端", -5.0f);
  mock_engine_->SetScore("はし", "橋", -1.0f);

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  rewriter_->Rewrite(req, &segs_gru);
  EXPECT_EQ(mock_engine_->score_calls(), 0);
  EXPECT_EQ(segs_gru.conversion_segment(0).candidate(0).value, "端");

  // Reload INI with neural_engine_mode = zenzai (flag remains empty).
  cfg.neural_engine_mode = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments segs_zenzai;
  AddSegment(&segs_zenzai, "はし", {"端", "橋"});
  EXPECT_TRUE(rewriter_->Rewrite(req, &segs_zenzai));
  EXPECT_EQ(mock_engine_->score_calls(), 1);
  EXPECT_EQ(segs_zenzai.conversion_segment(0).candidate(0).value, "橋");
}

TEST_F(ZenzaiRewriterTest, OptionBDoesNotTriggerOnGoodMozcCandidates) {
  mock_engine_->SetScore("きょうは", "今日ハ", -8.0f);
  mock_engine_->SetScore("きょうは", "今日は", -0.8f);
  mock_engine_->SetOutput("きょうは", "京は", -0.5f);

  Segments segs;
  AddSegment(&segs, "きょうは", {"今日ハ", "今日は"});
  EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs));
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
  EXPECT_EQ(mock_engine_->convert_calls(), 0);
}

TEST_F(ZenzaiRewriterTest,
       OptionBPromotesSingleSegmentOovCandidateIncludingSingleCandSpan) {
  // 1. Poor log-prob per char triggers Option B and promotes Top-1 on normal cost.
  mock_engine_->SetScore("ずんだもん", "頭陀門", -8.0f);
  mock_engine_->SetScore("ずんだもん", "順打問", -8.5f);
  mock_engine_->SetOutput("ずんだもん", "ずんだもん", -0.5f);

  Segments segs;
  AddSegment(&segs, "ずんだもん", {"頭陀門", "順打問"});
  EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs));
  ASSERT_EQ(segs.conversion_segment(0).candidates_size(), 3);
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "ずんだもん");
  EXPECT_FALSE(rewriter_->last_speculative_hit());
  EXPECT_TRUE(absl::StrContains(
      segs.conversion_segment(0).candidate(0).description, "ZENZ-GEN:"));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);

  // 2. High Viterbi cost triggers Option B even on a 1-candidate segment
  //    when poor-fit threshold is disabled.
  GruPenaltyConfig cfg;
  cfg.zenzai_gen_trigger_log_prob_per_char = -5.0;  // Disable poor-fit trigger.
  cfg.zenzai_gen_trigger_viterbi_cost = 9000;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments single_cand_segs;
  Segment* sseg = single_cand_segs.add_segment();
  sseg->set_key("ぼっちざろっく");
  AddCandidate(sseg, "ぼっちざろっく", "没血座六苦", 11000);
  mock_engine_->SetScore("ぼっちざろっく", "没血座六苦", -6.0f);
  mock_engine_->SetOutput("ぼっちざろっく", "ぼっち・ざ・ろっく", -0.5f);

  EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false),
                                 &single_cand_segs));
  ASSERT_EQ(sseg->candidates_size(), 2);
  EXPECT_EQ(sseg->candidate(0).value, "ぼっち・ざ・ろっく");
  EXPECT_EQ(sseg->candidate(1).value, "没血座六苦");
  EXPECT_EQ(mock_engine_->convert_calls(), 2);
}

TEST_F(ZenzaiRewriterTest,
       OptionBInsertsTop2OnSpaceOnlyWhenBelowPromotionMargin) {
  mock_engine_->SetScore("ずんだもん", "図ンだもん", -3.0f);
  // Best option A cost = 1000 + 600*3.0 = 2800.
  // Generated cost = 1000 + 1200 + 600*2.0 = 3400 (within 2400 margin of 2800).
  mock_engine_->SetOutput("ずんだもん", "ずんだもん", -2.0f);

  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Live conversion: never inserts as Top-2 when it does not beat Top-1.
  Segments live_segs;
  AddSegment(&live_segs, "ずんだもん", {"図ンだもん"});
  EXPECT_FALSE(
      rewriter_->Rewrite(MakeRequest(/*live_conversion=*/true), &live_segs));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  EXPECT_EQ(live_segs.conversion_segment(0).candidates_size(), 1);
  EXPECT_EQ(live_segs.conversion_segment(0).candidate(0).value, "図ンだもん");

  // Space conversion: inserts generated OOV candidate at index 1 (cache hit).
  Segments space_segs;
  AddSegment(&space_segs, "ずんだもん", {"図ンだもん"});
  EXPECT_TRUE(
      rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &space_segs));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  ASSERT_EQ(space_segs.conversion_segment(0).candidates_size(), 2);
  EXPECT_EQ(space_segs.conversion_segment(0).candidate(0).value, "図ンだもん");
  EXPECT_EQ(space_segs.conversion_segment(0).candidate(1).value, "ずんだもん");
  EXPECT_TRUE(absl::StrContains(
      space_segs.conversion_segment(0).candidate(1).description, "ZENZ-GEN:"));
}

TEST_F(ZenzaiRewriterTest,
       OptionBMultiSegmentAlignsWithoutMergingAndSkipsUnalignable) {
  // 1. Alignable multi-segment output splits cleanly along kana anchor ('しの').
  mock_engine_->SetScore("わたしのいおり", "私的医療理", -8.0f);
  mock_engine_->SetScore("わたしのいおり", "渡し野医療理", -8.5f);
  mock_engine_->SetOutput("わたしのいおり", "わたくしの庵", -0.5f);

  Segments aligned_segs;
  Segment* s0 = aligned_segs.add_segment();
  s0->set_key("わたしの");
  AddCandidate(s0, "わたしの", "私的", 10000);
  AddCandidate(s0, "わたしの", "渡し野", 10100);
  Segment* s1 = aligned_segs.add_segment();
  s1->set_key("いおり");
  AddCandidate(s1, "いおり", "医療理", 10000);

  EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false),
                                 &aligned_segs));
  EXPECT_EQ(aligned_segs.conversion_segments_size(), 2);
  EXPECT_EQ(aligned_segs.conversion_segment(0).candidate(0).value, "わたくしの");
  EXPECT_EQ(aligned_segs.conversion_segment(1).candidate(0).value, "庵");
  EXPECT_TRUE(absl::StrContains(
      aligned_segs.conversion_segment(0).candidate(0).description, "ZENZ-GEN:"));

  // 2. Unalignable generated text must NOT merge or mutate existing segments.
  mock_engine_->SetScore("ずんだもん", "図ン打問", -8.0f);
  mock_engine_->SetOutput("ずんだもん", "ABCDE", -0.5f);

  Segments unaligned_segs;
  Segment* u0 = unaligned_segs.add_segment();
  u0->set_key("ずん");
  AddCandidate(u0, "ずん", "図ン", 10000);
  Segment* u1 = unaligned_segs.add_segment();
  u1->set_key("だもん");
  AddCandidate(u1, "だもん", "打問", 10000);

  EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false),
                                  &unaligned_segs));
  EXPECT_EQ(unaligned_segs.conversion_segments_size(), 2);
  EXPECT_EQ(unaligned_segs.conversion_segment(0).candidate(0).value, "図ン");
  EXPECT_EQ(unaligned_segs.conversion_segment(1).candidate(0).value, "打問");
}

TEST_F(ZenzaiRewriterTest, OptionBRespectsDisableFlagsCacheAndGruDelta) {
  mock_engine_->SetScore("ずんだもん", "頭陀門", -4.0f);
  mock_engine_->SetOutput("ずんだもん", "ずんだもん", -2.5f);

  // 1. Disabling enable_zenzai_generation_fallback completely prevents Convert().
  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_zenzai_generation_fallback = false;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  {
    Segments segs;
    AddSegment(&segs, "ずんだもん", {"頭陀門"});
    rewriter_->Rewrite(MakeRequest(false), &segs);
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
  }

  // 2. Disabling live generation fallback skips Live but allows Space, and
  //    gen_cache_ reuses results until Finish/Revert changes ngram_epoch.
  cfg.enable_zenzai_generation_fallback = true;
  cfg.enable_zenzai_live_generation_fallback = false;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  {
    Segments live_segs;
    AddSegment(&live_segs, "ずんだもん", {"頭陀門"});
    rewriter_->Rewrite(MakeRequest(true), &live_segs);
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
  }
  {
    Segments sp1;
    AddSegment(&sp1, "ずんだもん", {"頭陀門"});
    rewriter_->Rewrite(MakeRequest(false), &sp1);
    EXPECT_EQ(mock_engine_->convert_calls(), 1);

    Segments sp2;
    AddSegment(&sp2, "ずんだもん", {"頭陀門"});
    rewriter_->Rewrite(MakeRequest(false), &sp2);
    EXPECT_EQ(mock_engine_->convert_calls(), 1);  // Hit gen_cache_.
  }

  // Personal N-gram Finish() increments epoch and clears gen_cache_.
  {
    Segments commit;
    commit.set_revert_id(88);
    AddSegment(&commit, "きかい", {"奇怪"}, 0, Segment::FIXED_VALUE);
    rewriter_->Finish(MakeRequest(false), commit);
  }
  {
    Segments sp3;
    AddSegment(&sp3, "ずんだもん", {"頭陀門"});
    rewriter_->Rewrite(MakeRequest(false), &sp3);
    EXPECT_EQ(mock_engine_->convert_calls(), 2);
  }

  // 3. Δ_GRU flips an Option B generated candidate from losing to winning Top-1.
  const std::string model_path =
      testing::GetSourceFileOrDie({"gru_scorer", "dummy_model.bin"});
  const std::string chardata_path =
      testing::GetSourceFileOrDie({"gru_scorer", "chardata.bin"});
  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_enable_gru_online_learning, true);
  absl::SetFlag(&FLAGS_gru_model_path, model_path);
  absl::SetFlag(&FLAGS_gru_chardata_path, chardata_path);

  GruPenaltyConfig gcfg;
  gcfg.enable_gru_rewriter = true;
  gcfg.enable_zenzai_rewriter = true;
  gcfg.neural_engine_mode = "zenzai";
  gcfg.show_gru_score = true;
  gcfg.enable_online_learning = true;
  gcfg.enable_instant_mode = true;
  gcfg.instant_learning_rate = 0.80;
  gcfg.instant_max_weight_delta = 2.0;
  gcfg.gru_score_weight = 0.0;
  gcfg.zenzai_score_weight = 600.0;
  gcfg.enable_zenzai_gru_delta = true;
  gcfg.zenzai_gru_delta_weight = 1500.0;
  gcfg.zenzai_gen_promotion_cost_penalty = 1200.0;
  gcfg.gru_model_path = model_path;
  gcfg.gru_chardata_path = chardata_path;
  WriteConfig(config::GruConfigManager::FormatConfigIni(gcfg));

  auto gru = std::make_unique<GruRewriter>(&stub_immutable_converter_);
  auto z_eng = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* mock_z = z_eng.get();
  ZenzaiRewriter hybrid(&stub_immutable_converter_, gru.get(),
                        std::move(z_eng));
  // best_cost = 1000 + 600*3.0 = 2800.
  // gen_cost (delta=0) = 1000 + 1200 + 600*2.0 = 3400 (> 2800, loses without delta).
  mock_z->SetScore("ずんだもん", "頭陀門", -3.0f);
  mock_z->SetOutput("ずんだもん", "ずんだもん", -2.0f);

  const ConversionRequest req = MakeRequest(false);
  {
    Segments segs;
    AddSegment(&segs, "ずんだもん", {"頭陀門"});
    gru->Rewrite(req, &segs);
    EXPECT_TRUE(hybrid.Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "頭陀門");
    EXPECT_EQ(segs.conversion_segment(0).candidate(1).value, "ずんだもん");
  }

  // Train GRU on "ずんだもん" so Δ_GRU tips gen_cost below 2800.
  Segments commit;
  commit.set_revert_id(99);
  AddSegment(&commit, "ずんだもん", {"ずんだもん"}, 0, Segment::FIXED_VALUE);
  gru->Finish(req, commit);
  ASSERT_TRUE(gru->HasUserWeightsDelta());

  {
    Segments segs;
    AddSegment(&segs, "ずんだもん", {"頭陀門"});
    gru->Rewrite(req, &segs);
    EXPECT_TRUE(hybrid.Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "ずんだもん");
    const std::string& desc =
        segs.conversion_segment(0).candidate(0).description;
    EXPECT_TRUE(absl::StrContains(desc, "ZENZ-GEN:"));
    EXPECT_TRUE(absl::StrContains(desc, "[Δ:"));
  }
}

}  // namespace
}  // namespace mozc
