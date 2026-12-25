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
#include "composer/composer.h"
#include "composer/table.h"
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
  {
    GruPenaltyConfig cfg;
    cfg.show_gru_score = true;
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  }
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

TEST_F(ZenzaiRewriterTest, AutoModeKeepsLiveOnGruAndUsesZenzaiOnSpace) {
  mock_engine_->SetScore("きょうは", "今日ハ", -8.0f);
  mock_engine_->SetScore("きょうは", "今日は", -0.5f);

  // Default "auto" mode keeps live conversion keystrokes on fast GRU.
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日ハ", "今日は"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_FALSE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 0);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日ハ");
    EXPECT_FALSE(rewriter_->router().is_live_session_escalated());
  }

  // Normal Space conversion still uses Zenzai in "auto" mode.
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日ハ", "今日は"});
    const ConversionRequest space_req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(space_req, &segs));
    EXPECT_EQ(mock_engine_->score_calls(), 1);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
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
  cfg.zenzai_gru_delta_weight = 2400.0;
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
  cfg.show_gru_score = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.zenzai_score_weight = 600.0;
  cfg.zenzai_gen_promotion_cost_penalty = 1200.0;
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
  {
    GruPenaltyConfig cfg;
    cfg.show_gru_score = true;
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  }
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
  cfg.show_gru_score = true;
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
  cfg.show_gru_score = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.zenzai_score_weight = 600.0;
  cfg.zenzai_gen_promotion_cost_penalty = 1200.0;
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
  {
    GruPenaltyConfig cfg;
    cfg.show_gru_score = true;
    WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  }
  // 1. Alignable multi-segment output splits cleanly along kana anchor ('しの').
  mock_engine_->SetScore("わたくしのいおり", "私的医療理", -8.0f);
  mock_engine_->SetScore("わたくしのいおり", "渡し野医療理", -8.5f);
  mock_engine_->SetOutput("わたくしのいおり", "わたくしの庵", -0.5f);

  Segments aligned_segs;
  Segment* s0 = aligned_segs.add_segment();
  s0->set_key("わたくしの");
  AddCandidate(s0, "わたくしの", "私的", 10000);
  AddCandidate(s0, "わたくしの", "渡し野", 10100);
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
  gcfg.hiragana_multiplier = 1.0;
  gcfg.zenzai_score_weight = 600.0;
  gcfg.enable_zenzai_gru_delta = true;
  gcfg.zenzai_gru_delta_weight = 7500.0;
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

TEST_F(ZenzaiRewriterTest,
       ScriptMultipliersApplyInZenzaiSingleMultiAndResegmentPaths) {
  const std::string model_path =
      testing::GetSourceFileOrDie({"gru_scorer", "dummy_model.bin"});
  const std::string chardata_path =
      testing::GetSourceFileOrDie({"gru_scorer", "chardata.bin"});
  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_gru_model_path, model_path);
  absl::SetFlag(&FLAGS_gru_chardata_path, chardata_path);

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.gru_score_weight = 0.0;
  cfg.zenzai_score_weight = 1000.0;
  cfg.katakana_multiplier = 2.0;
  cfg.hiragana_multiplier = 1.5;
  cfg.hiragana_length_power = 1.0;
  cfg.alphabet_multiplier = 2.5;
  cfg.resegment_threshold = 400.0;
  cfg.gru_model_path = model_path;
  cfg.gru_chardata_path = chardata_path;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  auto gru = std::make_unique<GruRewriter>(&stub_immutable_converter_);
  auto z_eng = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* mock_z = z_eng.get();
  ZenzaiRewriter hybrid(&stub_immutable_converter_, gru.get(),
                        std::move(z_eng));
  ASSERT_TRUE(gru->Reload());

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);

  // 1. Single-segment: katakana, all-hiragana, and alphanumeric multipliers.
  mock_z->SetScore("さくら", "サクラ", -0.9f);   // 1000 + 1000*0.9*2.0 = 2800
  mock_z->SetScore("さくら", "桜", -1.2f);       // 1000 + 1000*1.2*1.0 = 2200
  mock_z->SetScore("さくら", "さくら", -0.8f);   // mult = 1 + 0.5*2 = 2.0 -> 2600
  mock_z->SetScore("さくら", "SAKURA", -0.7f);   // mult = 2.5 -> 2750
  Segments single_segs;
  AddSegment(&single_segs, "さくら", {"サクラ", "さくら", "SAKURA", "桜"});
  EXPECT_TRUE(hybrid.Rewrite(req, &single_segs));
  EXPECT_EQ(single_segs.conversion_segment(0).candidate(0).value, "桜");

  // 2. Multi-segment: weighted script multiplier suppresses trailing katakana.
  // "ぼく"(len 1, mult 1.0) + "さくら"(len 3, mult 2.0) => weighted mult 1.75.
  mock_z->SetScore("ぼくさくら", "僕サクラ", -0.9f);  // 2000 + 1000*0.9*1.75 = 3575
  mock_z->SetScore("ぼくさくら", "僕桜", -1.2f);      // 2100 + 1000*1.2*1.0 = 3300
  Segments multi_segs;
  AddSegment(&multi_segs, "ぼく", {"僕"});
  AddSegment(&multi_segs, "さくら", {"サクラ", "桜"});
  EXPECT_TRUE(hybrid.Rewrite(req, &multi_segs));
  EXPECT_EQ(multi_segs.conversion_segment(1).candidate(0).value, "桜");

  // 3. Resegmentation: all-hiragana default span ("きょう" + "よういく" len 4, mult 2.5)
  // triggers resize where unweighted diff alone would stay below resegment_threshold.
  // default weighted mult = (1*1.0 + 4*2.5)/5 = 2.2 => default cost = 2000 + 1000*1.0*2.2 = 4200
  // alt "今日教育" cost = 0 + 1000*3.5 = 3500 => improvement = 700 >= 400!
  // (Without script multiplier: default 2000+1000=3000 < 3500 -> never resized.)
  mock_z->SetScore("きょうきょういく", "京よういく", -1.0f);
  mock_z->SetScore("きょうきょういく", "今日教育", -3.5f);
  Segments reseg_segs;
  AddSegment(&reseg_segs, "きょうき", {"京"});
  AddSegment(&reseg_segs, "ょういく", {"よういく"});
  const std::optional<RewriterInterface::ResizeSegmentsRequest> resize_req =
      hybrid.CheckResizeSegmentsRequest(req, reseg_segs);
  ASSERT_TRUE(resize_req.has_value());
  EXPECT_EQ(resize_req->segment_index, 0);
}

TEST_F(ZenzaiRewriterTest, ScoreCandidateDeltasAreNormalizedAndClamped) {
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
  gcfg.enable_online_learning = true;
  gcfg.enable_instant_mode = true;
  gcfg.instant_learning_rate = 0.80;
  gcfg.instant_max_weight_delta = 2.0;
  gcfg.gru_model_path = model_path;
  gcfg.gru_chardata_path = chardata_path;
  WriteConfig(config::GruConfigManager::FormatConfigIni(gcfg));

  GruRewriter gru(&stub_immutable_converter_);
  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  Segments commit;
  commit.set_revert_id(55);
  AddSegment(&commit, "にほん", {"二本"}, 0, Segment::FIXED_VALUE);
  gru.Finish(req, commit);
  ASSERT_TRUE(gru.HasUserWeightsDelta());

  const std::vector<float> deltas =
      gru.ScoreCandidateDeltas("", {"二本", "二本二本二本二本二本"});
  ASSERT_EQ(deltas.size(), 2);
  EXPECT_GE(deltas[0], -2.5f);
  EXPECT_LE(deltas[0], 2.5f);
  EXPECT_GE(deltas[1], -2.5f);
  EXPECT_LE(deltas[1], 2.5f);
  // Per-character normalization prevents 5x longer text from scaling linearly 5x.
  EXPECT_LT(std::abs(deltas[1]), std::abs(deltas[0]) * 2.5f + 0.5f);
}

TEST_F(ZenzaiRewriterTest,
       MultiSegmentReordersRunnerUpCandidatesAndBlendsMozcBeams) {
  // 1. Multi-segment Rewrite() reorders 2nd+ candidates per segment.
  mock_engine_->SetScore("はしわたる", "橋渡る", -0.5f);
  mock_engine_->SetScore("はしわたる", "箸渡る", -1.5f);
  mock_engine_->SetScore("はしわたる", "端渡る", -5.0f);

  Segments segs;
  AddSegment(&segs, "はし", {"端", "橋", "箸"});
  AddSegment(&segs, "わたる", {"渡る", "亘る"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "橋");
  EXPECT_EQ(segs.conversion_segment(0).candidate(1).value, "箸");
  EXPECT_EQ(segs.conversion_segment(0).candidate(2).value, "端");

  // 2. When GruRewriter produces full beams, Zenzai still reserves slots for
  //    distinct Mozc fallback beam combinations within zenzai_max_beam_candidates.
  const std::string model_path =
      testing::GetSourceFileOrDie({"gru_scorer", "dummy_model.bin"});
  const std::string chardata_path =
      testing::GetSourceFileOrDie({"gru_scorer", "chardata.bin"});
  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_gru_model_path, model_path);
  absl::SetFlag(&FLAGS_gru_chardata_path, chardata_path);

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.zenzai_max_beam_candidates = 6;
  cfg.zenzai_score_weight = 1200.0;
  cfg.gru_score_weight = 800.0;
  cfg.gru_model_path = model_path;
  cfg.gru_chardata_path = chardata_path;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  auto gru = std::make_unique<GruRewriter>(&stub_immutable_converter_);
  auto z_eng = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* mock_z = z_eng.get();
  ZenzaiRewriter hybrid(&stub_immutable_converter_, gru.get(),
                        std::move(z_eng));

  Segments blend_segs;
  AddSegment(&blend_segs, "かき", {"柿", "牡蠣", "夏季", "下記"});
  AddSegment(&blend_segs, "くう", {"食う", "空", "喰う"});
  gru->Rewrite(req, &blend_segs);
  EXPECT_TRUE(hybrid.Rewrite(req, &blend_segs));
  EXPECT_GE(mock_z->last_score_request().candidates.size(), 5);
  EXPECT_LE(mock_z->last_score_request().candidates.size(), 6);
}

TEST_F(ZenzaiRewriterTest,
       MultiSegmentBeamIncludesDemotedUserSegmentHistoryCandidate) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.zenzai_max_beam_candidates = 2;
  cfg.zenzai_score_weight = 1200.0;
  cfg.enable_zenzai_generation_fallback = false;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetScore("ばいたこうしき", "倍多項式", -5.0f);
  mock_engine_->SetScore("ばいたこうしき", "バイ多項式", -6.0f);
  mock_engine_->SetScore("ばいたこうしき", "陪多項式", -0.2f);

  Segments segs;
  Segment* seg0 = segs.add_segment();
  seg0->set_key("ばい");
  seg0->set_segment_type(Segment::FREE);
  AddCandidate(seg0, "ばい", "倍", 1000, 0);
  AddCandidate(seg0, "ばい", "バイ", 1100, 0);
  AddCandidate(seg0, "ばい", "ばい", 1200, 0);
  AddCandidate(seg0, "ばい", "売", 1300, 0);
  AddCandidate(seg0, "ばい", "陪", 1600,
               converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
  AddSegment(&segs, "たこうしき", {"多項式"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "陪");
}

TEST_F(ZenzaiRewriterTest, CheckResizeRespectsUserBoundaryHistoryCallback) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_resegmentation = true;
  cfg.resegment_threshold = 400.0;
  cfg.zenzai_score_weight = 1000.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetScore("きょうきょういく", "京よういく", -3.5f);
  mock_engine_->SetScore("きょうきょういく", "今日教育", -0.5f);

  Segments reseg_segs;
  AddSegment(&reseg_segs, "きょうき", {"京"});
  AddSegment(&reseg_segs, "ょういく", {"よういく"});
  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);

  // Callback reports matching user boundary history -> skip neural resize.
  rewriter_->set_user_boundary_history_callback(
      [](const ConversionRequest&, const Segments&) { return true; });
  EXPECT_FALSE(rewriter_->CheckResizeSegmentsRequest(req, reseg_segs).has_value());

  // Callback reports no matching boundary history -> resize proceeds.
  rewriter_->set_user_boundary_history_callback(
      [](const ConversionRequest&, const Segments&) { return false; });
  EXPECT_TRUE(rewriter_->CheckResizeSegmentsRequest(req, reseg_segs).has_value());
}

TEST_F(ZenzaiRewriterTest,
       GenerationFallbackUsesOptionAHistoryBonusWithoutDoublePenalty) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.zenzai_score_weight = 1200.0;
  cfg.show_gru_score = true;
  cfg.enable_zenzai_generation_fallback = true;
  cfg.zenzai_gen_trigger_log_prob_per_char = -0.10;
  cfg.zenzai_gen_trigger_viterbi_cost = 500;
  cfg.zenzai_gen_promotion_cost_penalty = 1000.0;
  cfg.user_history_bonus = 2000.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetScore("らばい", "ラ倍", -8.0f);
  mock_engine_->SetScore("らばい", "ラ陪", -2.0f);
  mock_engine_->SetOutput("らばい", "ラバイ", -0.1f);

  // With user_history_bonus = 2000 and count = 8 (1.00x), ラ陪 (2000 + 2400 -
  // 2000 = 2400) beats Option B's ラバイ (2000 + 1000 + 120 = 3120) and shows
  // [HIST-2000(x8)].
  {
    Segments segs;
    AddSegment(&segs, "ら", {"ラ"});
    AddSegment(&segs, "ばい", {"倍", "売"});
    AddCandidate(segs.mutable_segment(1), "ばい", "陪", 1000,
                 converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
    segs.mutable_segment(1)->mutable_candidate(2)->user_history_count = 8;

    const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "陪");
    EXPECT_NE(segs.conversion_segment(1).candidate(0).description.find(
                  "[HIST-2000(x8)]"),
              std::string::npos);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).description.find("[HIST"),
              std::string::npos);
  }

  // With user_history_bonus = 1200 and count = 8, ラ陪 (2000 + 2400 - 1200 =
  // 3200) loses to Option B's ラバイ (3120) because Option B is not
  // double-penalized.
  cfg.user_history_bonus = 1200.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  ASSERT_TRUE(rewriter_->Reload());
  {
    Segments segs;
    AddSegment(&segs, "ら", {"ラ"});
    AddSegment(&segs, "ばい", {"倍", "売"});
    AddCandidate(segs.mutable_segment(1), "ばい", "陪", 1000,
                 converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
    segs.mutable_segment(1)->mutable_candidate(2)->user_history_count = 8;

    const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "バイ");
  }

  // Single-segment Option A scales bonus by usage count and renders
  // [HIST-<bonus>(x<count>)].
  cfg.enable_zenzai_generation_fallback = false;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  ASSERT_TRUE(rewriter_->Reload());
  mock_engine_->SetScore("いち", "位置", -0.5f);   // 500 + 600 = 1100
  mock_engine_->SetScore("いち", "イチ", -1.0f);   // 500 + 1200 - bonus
  {
    Segments segs;
    Segment* seg = segs.add_segment();
    seg->set_key("いち");
    AddCandidate(seg, "いち", "位置", 500, 0);
    AddCandidate(seg, "いち", "イチ", 500,
                 converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
    seg->mutable_candidate(1)->user_history_count = 8;

    const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "イチ");
    EXPECT_NE(segs.conversion_segment(0).candidate(0).description.find(
                  "[HIST-1200(x8)]"),
              std::string::npos);
  }
  {
    Segments segs;
    Segment* seg = segs.add_segment();
    seg->set_key("いち");
    AddCandidate(seg, "いち", "位置", 500, 0);
    AddCandidate(seg, "いち", "イチ", 500,
                 converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
    seg->mutable_candidate(1)->user_history_count = 2;  // 0.67x = 800 -> 900

    const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "イチ");
    EXPECT_NE(segs.conversion_segment(0).candidate(0).description.find(
                  "[HIST-800(x2)]"),
              std::string::npos);
  }
  mock_engine_->SetScore("いち", "イチ", -3.0f);   // 500 + 3600 - 1200 = 2900
  ASSERT_TRUE(rewriter_->Reload());
  {
    Segments segs;
    Segment* seg = segs.add_segment();
    seg->set_key("いち");
    AddCandidate(seg, "いち", "イチ", 500,
                 converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
    seg->mutable_candidate(0)->user_history_count = 8;
    AddCandidate(seg, "いち", "位置", 500, 0);

    const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
    EXPECT_TRUE(rewriter_->Rewrite(req, &segs));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "位置");
    EXPECT_NE(segs.conversion_segment(0).candidate(1).description.find(
                  "[HIST-1200(x8)]"),
              std::string::npos);
  }
}

TEST_F(ZenzaiRewriterTest, ReviewLiveAutoCommitSpeculativeHitAndPriorities) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.live_conversion_auto_commit_priority = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetOutput("きょうははしを", "今日は橋を", -0.4f);

  // 1. Speculative hit -> returns false, no flags, 1 Convert() call.
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "はしを", {"橋を", "端を"});
    std::vector<bool> flagged;
    EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "わたる", &segs, &flagged));
    EXPECT_EQ(mock_engine_->convert_calls(), 1);
    EXPECT_EQ(mock_engine_->last_request().draft_text, "今日は橋を");
    EXPECT_EQ(mock_engine_->last_request().prompt.right_context, "わたる");
    ASSERT_EQ(flagged.size(), 2);
    EXPECT_FALSE(flagged[0]);
    EXPECT_FALSE(flagged[1]);
    EXPECT_TRUE(segs.live_alert_diffs().empty());
  }

  // 2. Discrepancy in GRU priority -> pauses, keeps GRU text, flags only seg 1.
  mock_engine_->SetOutput("きょうははしを", "今日は端を", -0.4f);
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "はしを", {"橋を"});
    std::vector<bool> flagged;
    EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "わたる", &segs, &flagged));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "橋を");
    ASSERT_GE(segs.conversion_segment(1).candidates_size(), 2);
    EXPECT_EQ(segs.conversion_segment(1).candidate(1).value, "端を");
    ASSERT_EQ(flagged.size(), 2);
    EXPECT_FALSE(flagged[0]);
    EXPECT_TRUE(flagged[1]);
    ASSERT_EQ(segs.live_alert_diffs().size(), 1);
    EXPECT_EQ(segs.live_alert_diffs()[0].reading, "はしを");
    EXPECT_EQ(segs.live_alert_diffs()[0].zenzai_value, "端を");
    EXPECT_EQ(segs.live_alert_diffs()[0].gru_value, "橋を");
  }

  // 3. Discrepancy in Zenzai priority -> replaces seg 1 with Zenzai & flags.
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "はしを", {"橋を"});
    std::vector<bool> flagged;
    EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "わたる", &segs, &flagged));
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "端を");
    ASSERT_GE(segs.conversion_segment(1).candidates_size(), 2);
    EXPECT_EQ(segs.conversion_segment(1).candidate(1).value, "橋を");
    ASSERT_EQ(flagged.size(), 2);
    EXPECT_FALSE(flagged[0]);
    EXPECT_TRUE(flagged[1]);
    ASSERT_EQ(segs.live_alert_diffs().size(), 1);
    EXPECT_EQ(segs.live_alert_diffs()[0].reading, "はしを");
    EXPECT_EQ(segs.live_alert_diffs()[0].zenzai_value, "端を");
    EXPECT_EQ(segs.live_alert_diffs()[0].gru_value, "橋を");
  }
}

TEST_F(ZenzaiRewriterTest, ReviewLiveAutoCommitUnalignedDiffAndModes) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.live_conversion_auto_commit_priority = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Unaligned boundary mismatch: Zenzai merges middle segments "き"+"しゃ" -> "記者".
  mock_engine_->SetOutput("きょうはきしゃです", "今日は記者です", -0.5f);

  // 1. GRU priority flags only the overlapping differing segments [1, 2].
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "き", {"木"});
    AddSegment(&segs, "しゃ", {"社"});
    AddSegment(&segs, "です", {"です"});
    std::vector<bool> flagged;
    EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
    ASSERT_EQ(segs.conversion_segments_size(), 4);
    ASSERT_EQ(flagged.size(), 4);
    EXPECT_FALSE(flagged[0]);
    EXPECT_TRUE(flagged[1]);
    EXPECT_TRUE(flagged[2]);
    EXPECT_FALSE(flagged[3]);
  }

  // 2. Zenzai priority merges/replaces [1, 2] -> "記者" while preserving prefix/suffix.
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "き", {"木"});
    AddSegment(&segs, "しゃ", {"社"});
    AddSegment(&segs, "です", {"です"});
    std::vector<bool> flagged;
    EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
    ASSERT_EQ(segs.conversion_segments_size(), 3);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
    EXPECT_EQ(segs.conversion_segment(1).key(), "きしゃ");
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "記者");
    ASSERT_GE(segs.conversion_segment(1).candidates_size(), 2);
    EXPECT_EQ(segs.conversion_segment(1).candidate(1).value, "木社");
    EXPECT_EQ(segs.conversion_segment(2).candidate(0).value, "です");
    ASSERT_EQ(flagged.size(), 3);
    EXPECT_FALSE(flagged[0]);
    EXPECT_TRUE(flagged[1]);
    EXPECT_FALSE(flagged[2]);
  }

  // 3. Respects review_start_index (uses earlier frozen segs as left context).
  mock_engine_->ClearHistory();
  mock_engine_->SetOutput("はしを", "端を", -0.4f);
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日は"});
    AddSegment(&segs, "はしを", {"橋を"});
    std::vector<bool> flagged;
    EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 1, "", &segs, &flagged));
    EXPECT_EQ(mock_engine_->convert_calls(), 1);
    EXPECT_EQ(mock_engine_->last_request().prompt.left_context, "今日は");
    EXPECT_EQ(mock_engine_->last_request().prompt.reading_hiragana, "はしを");
    ASSERT_EQ(flagged.size(), 2);
    EXPECT_FALSE(flagged[0]);
    EXPECT_TRUE(flagged[1]);
  }

  // 4. Timeout fails open (does not pause auto-commit).
  mock_engine_->set_force_timeout(true);
  {
    Segments segs;
    AddSegment(&segs, "はしを", {"橋を"});
    std::vector<bool> flagged;
    EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
  }
  mock_engine_->set_force_timeout(false);

  // 5. "gru" engine mode skips Zenzai review completely.
  cfg.neural_engine_mode = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));
  mock_engine_->ClearHistory();
  {
    Segments segs;
    AddSegment(&segs, "はしを", {"橋を"});
    std::vector<bool> flagged;
    EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
        MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
  }
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitIsolatesNonAdjacentDiffsAndPreservesMiddle) {
  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetOutput("きょうのはしはいしです", "今日の橋は石です");

  Segments segs;
  AddSegment(&segs, "きょうの", {"今日の"});
  AddSegment(&segs, "はし", {"端"});
  AddSegment(&segs, "は", {"は"});
  AddSegment(&segs, "いし", {"意思"});
  AddSegment(&segs, "です", {"です"});

  std::vector<bool> flagged;
  EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
  ASSERT_EQ(segs.conversion_segments_size(), 5);
  ASSERT_EQ(flagged.size(), 5);
  EXPECT_FALSE(flagged[0]);
  EXPECT_TRUE(flagged[1]);
  EXPECT_FALSE(flagged[2]);  // Unchanged middle segment stays unflagged.
  EXPECT_TRUE(flagged[3]);
  EXPECT_FALSE(flagged[4]);
  EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "橋");
  EXPECT_EQ(segs.conversion_segment(2).candidate(0).value, "は");
  EXPECT_EQ(segs.conversion_segment(3).candidate(0).value, "石");
  ASSERT_EQ(segs.live_alert_diffs().size(), 2);
  EXPECT_EQ(segs.live_alert_diffs()[0].reading, "はし");
  EXPECT_EQ(segs.live_alert_diffs()[0].zenzai_value, "橋");
  EXPECT_EQ(segs.live_alert_diffs()[0].gru_value, "端");
  EXPECT_EQ(segs.live_alert_diffs()[1].reading, "いし");
  EXPECT_EQ(segs.live_alert_diffs()[1].zenzai_value, "石");
  EXPECT_EQ(segs.live_alert_diffs()[1].gru_value, "意思");
}

class LocalSplitImmutableConverter : public ImmutableConverterInterface {
 public:
  bool Convert(const ConversionOptions& options,
               Segments* segments) const override {
    if (options.request_type != RequestType::PREDICTION) {
      return false;
    }
    last_history_size = segments->history_segments_size();
    last_conv_size = segments->conversion_segments_size();
    if (segments->conversion_segments_size() != 1) {
      return false;
    }
    Segment* seg = segments->mutable_conversion_segment(0);
    if (seg->key() == "きょうきょういく") {
      Segment::Candidate* c = seg->add_candidate();
      c->key = "きょうきょういく";
      c->value = "今日教育";
      c->content_key = c->key;
      c->content_value = c->value;
      c->cost = 2000;
      c->wcost = 2000;
      converter::InnerSegmentBoundaryBuilder builder;
      builder.Add(absl::string_view("きょう").size(),
                  absl::string_view("今日").size(),
                  absl::string_view("きょう").size(),
                  absl::string_view("今日").size());
      builder.Add(absl::string_view("きょういく").size(),
                  absl::string_view("教育").size(),
                  absl::string_view("きょういく").size(),
                  absl::string_view("教育").size());
      c->inner_segment_boundary = builder.Build(c->key, c->value);
      return true;
    }
    return false;
  }

  mutable size_t last_history_size = 0;
  mutable size_t last_conv_size = 0;
};

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitZenzaiPriorityResizesCleanlyBeforeMerging) {
  LocalSplitImmutableConverter split_converter;
  auto local_engine = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* eng_ptr = local_engine.get();
  ZenzaiRewriter local_rewriter(&split_converter, nullptr,
                                std::move(local_engine));

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Unaligned 2-seg boundary mismatch that ImmutableConverter can split into
  // clean dictionary segments {"今日", "教育"} without merging into 1 segment.
  eng_ptr->SetOutput("きょうきょういく", "今日教育");

  Segments segs;
  AddSegment(&segs, "きょうき", {"狂気"});
  AddSegment(&segs, "ょういく", {"養育"});

  std::vector<bool> flagged;
  EXPECT_TRUE(local_rewriter.ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
  EXPECT_EQ(split_converter.last_conv_size, 1);
  ASSERT_EQ(segs.conversion_segments_size(), 2);
  EXPECT_EQ(segs.conversion_segment(0).key(), "きょう");
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日");
  EXPECT_EQ(segs.conversion_segment(1).key(), "きょういく");
  EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "教育");
  EXPECT_EQ(flagged, (std::vector<bool>{true, true}));
  ASSERT_EQ(segs.live_alert_diffs().size(), 1);
  EXPECT_EQ(segs.live_alert_diffs()[0].reading, "きょうきょういく");
  EXPECT_EQ(segs.live_alert_diffs()[0].zenzai_value, "今日教育");
  EXPECT_EQ(segs.live_alert_diffs()[0].gru_value, "狂気養育");
}

TEST_F(ZenzaiRewriterTest,
       CheckResizeUsesHistoryForSpanStartAboveZeroAndZenzaiProposal) {
  LocalSplitImmutableConverter split_converter;
  auto local_engine = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* eng_ptr = local_engine.get();
  ZenzaiRewriter local_rewriter(&split_converter, nullptr,
                                std::move(local_engine));

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_resegmentation = true;
  cfg.resegment_threshold = 400.0;
  cfg.zenzai_score_weight = 100.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  eng_ptr->SetOutput("きょうきょういく", "今日教育");
  eng_ptr->SetScore("きょうきょういく", "狂気養育", -20.0f);
  eng_ptr->SetScore("きょうきょういく", "今日教育", -1.0f);

  // Prefix ASCII segment sits at span index 0 -> target Japanese span starts
  // at span.start == 1 (> 0).
  Segments segs;
  AddSegment(&segs, "abc", {"abc"});
  AddSegment(&segs, "きょうき", {"狂気"});
  AddSegment(&segs, "ょういく", {"養育"});

  auto resize_req = local_rewriter.CheckResizeSegmentsRequest(
      MakeRequest(/*live_conversion=*/false), segs);
  EXPECT_EQ(split_converter.last_history_size, 1);
  EXPECT_EQ(split_converter.last_conv_size, 1);
  ASSERT_TRUE(resize_req.has_value());
  EXPECT_EQ(resize_req->segment_index, 1);
  EXPECT_EQ(resize_req->segment_sizes,
            (RewriterInterface::ResizeSegmentsRequest::SegmentSizes{
                3, 5, 0, 0, 0, 0, 0, 0}));
}

TEST_F(ZenzaiRewriterTest, MultiSegmentPropagatesDescriptionsToSecondSegment) {
  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.show_gru_score = true;
  cfg.enable_zenzai_generation_fallback = true;
  cfg.zenzai_gen_trigger_log_prob_per_char = -1.0;
  cfg.zenzai_gen_promotion_cost_penalty = 0.0;
  cfg.zenzai_score_weight = 500.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Part 1: Option A multi-segment beam rerank propagates ZENZ: onto 2nd seg.
  {
    mock_engine_->SetScore("わたしのだいがく", "私の大学", -1.0f);
    mock_engine_->SetScore("わたしのだいがく", "私のだい額", -8.0f);
    Segments segs;
    AddSegment(&segs, "わたしの", {"私の"});
    AddSegment(&segs, "だいがく", {"だい額", "大学"});
    segs.mutable_conversion_segment(1)->mutable_candidate(0)->cost = 1000;
    segs.mutable_conversion_segment(1)->mutable_candidate(1)->cost = 1200;

    EXPECT_TRUE(
        rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs));
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "大学");
    EXPECT_TRUE(absl::StrContains(
        segs.conversion_segment(1).candidate(0).description, "ZENZ:"));
    EXPECT_TRUE(absl::StrContains(
        segs.conversion_segment(1).candidate(1).description, "ZENZ:"));
    EXPECT_LE(mock_engine_->last_score_request().candidates.size(), 6);
  }

  // Part 2: Option B OOV generation tags ZENZ-GEN: on 2nd segment too.
  {
    mock_engine_->SetScore("わたしのずんだ", "私の順だ", -20.0f);
    mock_engine_->SetOutput("わたしのずんだ", "私のズンダ", -1.0f);

    Segments segs;
    AddSegment(&segs, "わたしの", {"私の"});
    AddSegment(&segs, "ずんだ", {"順だ"});
    segs.mutable_conversion_segment(0)->mutable_candidate(0)->cost = 3000;
    segs.mutable_conversion_segment(1)->mutable_candidate(0)->cost = 3000;

    EXPECT_TRUE(
        rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs));
    EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "ズンダ");
    EXPECT_TRUE(absl::StrContains(
        segs.conversion_segment(1).candidate(0).description, "ZENZ-GEN:"));
    EXPECT_LE(mock_engine_->last_score_request().candidates.size(), 6);
  }
}

TEST_F(ZenzaiRewriterTest,
       CheckResizeNormalizesConversionVsPredictionScaleAndNeverCollapses) {
  class MultiScaleImmutableConverter : public ImmutableConverterInterface {
   public:
    bool Convert(const ConversionOptions& /*options*/,
                 Segments* segments) const override {
      if (segments == nullptr || segments->conversion_segments_size() != 1) {
        return false;
      }
      Segment* seg = segments->mutable_conversion_segment(0);
      if (seg->key() != "ばいたこうしき") {
        return false;
      }
      {
        Segment::Candidate* c0 = seg->add_candidate();
        c0->key = "ばいたこうしき";
        c0->value = "バイ多項式";
        c0->content_key = c0->key;
        c0->content_value = c0->value;
        c0->cost = 41800;
        converter::InnerSegmentBoundaryBuilder b;
        b.Add(absl::string_view("ばい").size(),
              absl::string_view("バイ").size(),
              absl::string_view("ばい").size(),
              absl::string_view("バイ").size());
        b.Add(absl::string_view("たこうしき").size(),
              absl::string_view("多項式").size(),
              absl::string_view("たこうしき").size(),
              absl::string_view("多項式").size());
        c0->inner_segment_boundary = b.Build(c0->key, c0->value);
      }
      {
        Segment::Candidate* c1 = seg->add_candidate();
        c1->key = "ばいたこうしき";
        c1->value = "売女公式";
        c1->content_key = c1->key;
        c1->content_value = c1->value;
        c1->cost = 42500;
        converter::InnerSegmentBoundaryBuilder b;
        b.Add(absl::string_view("ばいた").size(),
              absl::string_view("売女").size(),
              absl::string_view("ばいた").size(),
              absl::string_view("売女").size());
        b.Add(absl::string_view("こうしき").size(),
              absl::string_view("公式").size(),
              absl::string_view("こうしき").size(),
              absl::string_view("公式").size());
        c1->inner_segment_boundary = b.Build(c1->key, c1->value);
      }
      return true;
    }
  };

  MultiScaleImmutableConverter scale_converter;
  auto local_engine = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* eng_ptr = local_engine.get();
  ZenzaiRewriter local_rewriter(&scale_converter, nullptr,
                                std::move(local_engine));

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_resegmentation = true;
  cfg.resegment_threshold = 400.0;
  cfg.zenzai_score_weight = 1200.0;
  cfg.zenzai_gen_promotion_cost_penalty = 1000.0;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Part 1: High CONVERSION segment sum (25000+26000=51000) vs lower
  // PREDICTION cost (42500) must normalize via default_sizes PREDICTION cost
  // (41800) so worse Zenzai candidate "売女公式" never overrides "倍多項式".
  eng_ptr->SetScore("ばいたこうしき", "倍多項式", -5.0f);
  eng_ptr->SetScore("ばいたこうしき", "バイ多項式", -12.0f);
  eng_ptr->SetScore("ばいたこうしき", "売女公式", -10.0f);

  Segments segs;
  Segment* s0 = AddSegment(&segs, "ばい", {"倍"});
  s0->mutable_candidate(0)->cost = 25000;
  Segment* s1 = AddSegment(&segs, "たこうしき", {"多項式"});
  s1->mutable_candidate(0)->cost = 26000;

  EXPECT_FALSE(local_rewriter
                   .CheckResizeSegmentsRequest(
                       MakeRequest(/*live_conversion=*/false), segs)
                   .has_value());

  // Part 2: Even when Zenzai Convert() generates unaligned output that
  // ProposeResizeDetailed cannot split into >= 2 dictionary segments,
  // CheckResizeSegmentsRequest must never propose a 1-segment collapse.
  eng_ptr->SetOutput("あいうえおかきく", "ラゲールだよ", -0.5f);
  eng_ptr->SetScore("あいうえおかきく", "愛上尾書きく", -20.0f);
  eng_ptr->SetScore("あいうえおかきく", "ラゲールだよ", -0.5f);

  Segments collapse_segs;
  AddSegment(&collapse_segs, "あいうえ", {"愛上尾"});
  AddSegment(&collapse_segs, "おかきく", {"書きく"});

  EXPECT_FALSE(local_rewriter
                   .CheckResizeSegmentsRequest(
                       MakeRequest(/*live_conversion=*/false), collapse_segs)
                   .has_value());
}

TEST_F(ZenzaiRewriterTest,
       SkipZenzaiRewriterOptionAndReviewLiveRespectsUserSegmentHistory) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "zenzai";
  cfg.enable_resegmentation = true;
  cfg.live_conversion_auto_commit_priority = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetOutput("きょうははしを", "今日は橋を", -0.4f);

  // 1. skip_zenzai_rewriter prevents ShouldHandle, CheckResize, and Rewrite.
  ConversionRequest::Options skip_opts;
  skip_opts.skip_zenzai_rewriter = true;
  const ConversionRequest skip_req =
      ConversionRequestBuilder().SetOptions(skip_opts).Build();
  Segments skip_segs;
  AddSegment(&skip_segs, "きょうは", {"今日は"});
  AddSegment(&skip_segs, "はしを", {"箸を", "橋を"});
  EXPECT_FALSE(rewriter_->ShouldHandle(skip_req, skip_segs));
  EXPECT_FALSE(
      rewriter_->CheckResizeSegmentsRequest(skip_req, skip_segs).has_value());
  EXPECT_FALSE(rewriter_->Rewrite(skip_req, &skip_segs));
  EXPECT_EQ(mock_engine_->convert_calls(), 0);
  EXPECT_EQ(mock_engine_->score_calls(), 0);

  // 2. ReviewLiveAutoCommit does not flag or clobber a segment already chosen
  // by USER_SEGMENT_HISTORY_REWRITER.
  skip_segs.mutable_conversion_segment(1)->mutable_candidate(0)->attributes |=
      converter::Attribute::USER_SEGMENT_HISTORY_REWRITER;
  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &skip_segs, &flagged));
  ASSERT_EQ(flagged.size(), 2);
  EXPECT_FALSE(flagged[0]);
  EXPECT_FALSE(flagged[1]);
  EXPECT_EQ(skip_segs.conversion_segment(1).candidate(0).value, "箸を");
}

TEST_F(ZenzaiRewriterTest, ReviewLiveAutoCommitDoesNotApplyPersonalNgramBias) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.enable_zenzai_personalization = true;
  cfg.zenzai_personalization_scale = 2.0;
  cfg.zenzai_personalization_learning_rate = 1.0;
  cfg.live_conversion_auto_commit_priority = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Even after Finish() trains PersonalNgramModel, ReviewLiveAutoCommit must
  // verify the frozen draft using only the unbiased base Zenzai model so
  // stale reading n-grams cannot suppress homophone warnings.
  mock_engine_->SetOutput("せいどはひやくてきに", "精度は飛躍的に", -0.2f);
  Segments trained_segs;
  AddSegment(&trained_segs, "せいどは", {"制度は"}, 0, Segment::FIXED_VALUE);
  AddSegment(&trained_segs, "ひやくてきに", {"飛躍的に"}, 0, Segment::FIXED_VALUE);
  trained_segs.set_revert_id(123);
  rewriter_->Finish(MakeRequest(/*live_conversion=*/false), trained_segs);

  Segments review_segs;
  AddSegment(&review_segs, "せいどは", {"制度は", "精度は"});
  AddSegment(&review_segs, "ひやくてきに", {"飛躍的に"});
  std::vector<bool> flagged;
  EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "向上した", &review_segs,
      &flagged));
  ASSERT_EQ(flagged.size(), 2);
  EXPECT_TRUE(flagged[0]);
  EXPECT_FALSE(flagged[1]);
  EXPECT_EQ(mock_engine_->last_request().personal_ngram, nullptr);
  EXPECT_FLOAT_EQ(mock_engine_->last_request().personalization_scale, 0.0f);
}

TEST_F(ZenzaiRewriterTest,
       BuildInitialLeftContextPrefersLongerConsistentPrecedingText) {
  mock_engine_->SetOutput("かかえていた", "抱えていた");

  Segments review_segs;
  Segment* hist = review_segs.add_segment();
  hist->set_segment_type(Segment::HISTORY);
  hist->set_key("ねっとわーくが");
  AddCandidate(hist, "ねっとわーくが", "ネットワークが", 1000);
  AddSegment(&review_segs, "かかえていた", {"抱えていた"});

  commands::Context ctx;
  ctx.set_preceding_text(
      "自然言語処理の精度は飛躍的に向上した。特に、自己注意機構は系列データ内の"
      "長距離依存関係を効率的に捉えることが可能であり、従来の再帰型ニューラル"
      "ネットワークが");

  ConversionRequest::Options opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  config::Config cfg;
  const ConversionRequest req = ConversionRequestBuilder()
                                    .SetOptions(std::move(opts))
                                    .SetContextView(ctx)
                                    .SetConfigView(cfg)
                                    .Build();

  std::vector<bool> flagged;
  EXPECT_FALSE(
      rewriter_->ReviewLiveAutoCommit(req, 0, "", &review_segs, &flagged));
  EXPECT_EQ(mock_engine_->last_request().prompt.left_context,
            ctx.preceding_text());
  EXPECT_GT(Util::CharsLen(mock_engine_->last_request().prompt.left_context),
            64);

  // Inconsistent/stale preceding text that does not end with history_value()
  // must fall back to history_value().
  commands::Context stale_ctx;
  stale_ctx.set_preceding_text(
      "まったく別の古い文脈で歴史セグメントと一致しない文字列です。");
  ConversionRequest::Options stale_opts;
  stale_opts.request_type = ConversionRequest::CONVERSION;
  stale_opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  const ConversionRequest stale_req = ConversionRequestBuilder()
                                          .SetOptions(std::move(stale_opts))
                                          .SetContextView(stale_ctx)
                                          .SetConfigView(cfg)
                                          .Build();
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(stale_req, 0, "", &review_segs,
                                               &flagged));
  EXPECT_EQ(mock_engine_->last_request().prompt.left_context, "ネットワークが");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitSuppressesDraftPreferredCombinedScore) {
  mock_engine_->SetOutput("とらえることが", "とらえることが");
  mock_engine_->SetScore("とらえることが", "捉えることが", -0.87f);
  mock_engine_->SetScore("とらえることが", "とらえることが", -0.70f);

  Segments review_segs;
  Segment* s0 = review_segs.add_segment();
  s0->set_key("とらえる");
  s0->set_segment_type(Segment::FREE);
  AddCandidate(s0, "とらえる", "捉える", 3000);
  AddCandidate(s0, "とらえる", "とらえる", 5500);
  Segment* s1 = review_segs.add_segment();
  s1->set_key("ことが");
  s1->set_segment_type(Segment::FREE);
  AddCandidate(s1, "ことが", "ことが", 3000);

  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &review_segs, &flagged));
  ASSERT_EQ(flagged.size(), 2);
  EXPECT_FALSE(flagged[0]);
  EXPECT_FALSE(flagged[1]);
  EXPECT_EQ(review_segs.conversion_segment(0).candidate(0).value, "捉える");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitSuppressesWeakUnalignedOovOnWellFittingDraft) {
  mock_engine_->SetOutput("じこちゅういきこうは", "自己中イキ行は");
  mock_engine_->SetScore("じこちゅういきこうは", "自己注意機構は", -2.2f);
  mock_engine_->SetScore("じこちゅういきこうは", "自己中イキ行は", -1.2f);

  Segments review_segs;
  AddSegment(&review_segs, "じこちゅうい", {"自己注意"});
  AddSegment(&review_segs, "きこうは", {"機構は"});

  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &review_segs, &flagged));
  ASSERT_EQ(flagged.size(), 2);
  EXPECT_FALSE(flagged[0]);
  EXPECT_FALSE(flagged[1]);
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitStillFlagsHomophoneWithLowerCombinedCost) {
  mock_engine_->SetOutput("せいどは", "精度は");
  mock_engine_->SetScore("せいどは", "制度は", -3.5f);
  mock_engine_->SetScore("せいどは", "精度は", -0.1f);

  Segments review_segs;
  AddSegment(&review_segs, "せいどは", {"制度は", "精度は"});

  std::vector<bool> flagged;
  EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "向上した", &review_segs,
      &flagged));
  ASSERT_EQ(flagged.size(), 1);
  EXPECT_TRUE(flagged[0]);
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitPreservesCommaAndPeriodStyleWhileFixingKanji) {
  GruPenaltyConfig cfg;
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // User typed academic punctuation '，' and '．'; Zenzai responds with
  // '、' and '。' alongside a real kanji fix ("研削" -> "検索").
  mock_engine_->SetOutput("きのう，けんさく．", "昨日、検索。");
  mock_engine_->SetScore("きのう，けんさく．", "昨日，研削．", -4.0f);
  mock_engine_->SetScore("きのう，けんさく．", "昨日，検索．", -0.5f);

  Segments review_segs;
  AddSegment(&review_segs, "きのう", {"昨日"});
  AddSegment(&review_segs, "，", {"，"});
  AddSegment(&review_segs, "けんさく", {"研削", "検索"});
  AddSegment(&review_segs, "．", {"．"});

  std::vector<bool> flagged;
  EXPECT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &review_segs, &flagged));
  ASSERT_EQ(review_segs.conversion_segments_size(), 4);
  ASSERT_EQ(flagged.size(), 4);
  EXPECT_FALSE(flagged[0]);
  EXPECT_FALSE(flagged[1]);
  EXPECT_TRUE(flagged[2]);
  EXPECT_FALSE(flagged[3]);
  EXPECT_EQ(review_segs.conversion_segment(1).candidate(0).value, "，");
  EXPECT_EQ(review_segs.conversion_segment(2).candidate(0).value, "検索");
  EXPECT_EQ(review_segs.conversion_segment(3).candidate(0).value, "．");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitIgnoresPunctuationStyleOnlyDiff) {
  GruPenaltyConfig cfg;
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetOutput("きのう，けんさく．", "昨日、検索。");

  Segments review_segs;
  AddSegment(&review_segs, "きのう", {"昨日"});
  AddSegment(&review_segs, "，", {"，"});
  AddSegment(&review_segs, "けんさく", {"検索"});
  AddSegment(&review_segs, "．", {"．"});

  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &review_segs, &flagged));
  ASSERT_EQ(review_segs.conversion_segments_size(), 4);
  EXPECT_EQ(review_segs.conversion_segment(1).candidate(0).value, "，");
  EXPECT_EQ(review_segs.conversion_segment(3).candidate(0).value, "．");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitDoesNotDeleteOrMergePunctuationInUnalignedDiff) {
  GruPenaltyConfig cfg;
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Zenzai drops '，' completely, producing an unaligned diff chunk across
  // the punctuation segment. Must not delete, overwrite, or merge '，'.
  mock_engine_->SetOutput("きのう，はれた", "昨日晴れた");
  mock_engine_->SetScore("きのう，はれた", "昨日，晴れた", -3.0f);
  mock_engine_->SetScore("きのう，はれた", "昨日晴れた", -0.2f);

  Segments review_segs;
  AddSegment(&review_segs, "きのう", {"昨日"});
  AddSegment(&review_segs, "，", {"，"});
  AddSegment(&review_segs, "はれた", {"晴れた"});

  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &review_segs, &flagged));
  ASSERT_EQ(review_segs.conversion_segments_size(), 3);
  EXPECT_EQ(review_segs.conversion_segment(0).candidate(0).value, "昨日");
  EXPECT_EQ(review_segs.conversion_segment(1).candidate(0).value, "，");
  EXPECT_EQ(review_segs.conversion_segment(2).candidate(0).value, "晴れた");
}

TEST_F(ZenzaiRewriterTest,
       RerankSpanGenerationFallbackPreservesSegmentPunctuation) {
  // Single segment containing trailing '，': Zenzai drops '，' -> must reject.
  mock_engine_->SetOutput("けんさく，", "検索");
  mock_engine_->SetScore("けんさく，", "研削，", -12.0f);
  mock_engine_->SetScore("けんさく，", "検索", -0.1f);

  Segments segs;
  AddSegment(&segs, "けんさく，", {"研削，"});

  rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs);
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "研削，");
}

TEST_F(ZenzaiRewriterTest,
       FinishMultiSpanRevertRollsBackAllSpansAtomically) {
  Segments commit;
  commit.set_revert_id(303);
  AddSegment(&commit, "きかい", {"奇怪"}, 0, Segment::FIXED_VALUE);
  AddSegment(&commit, "AI", {"AI"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::DISABLE_RESCORING,
             Segment::FIXED_VALUE);
  AddSegment(&commit, "こうど", {"高度"}, 0, Segment::FIXED_VALUE);

  rewriter_->Finish(MakeRequest(/*live_conversion=*/false), commit);
  ASSERT_GT(rewriter_->personal_ngram().EntryCount(), 0);
  ASSERT_TRUE(rewriter_->personal_ngram().has_revert_snapshot());

  // Reverting the multi-span commit must roll back BOTH Japanese spans.
  rewriter_->Revert(commit);
  EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);
}

TEST_F(ZenzaiRewriterTest,
       SingleSegmentShowScoreAttachesDescriptionBeforePinningTypo) {
  GruPenaltyConfig cfg;
  cfg.show_gru_score = true;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  mock_engine_->SetScore("はし", "端", -8.0f);
  mock_engine_->SetScore("はし", "橋", -1.0f);

  Segments segs;
  Segment* seg = segs.add_segment();
  seg->set_key("はし");
  seg->set_segment_type(Segment::FREE);
  AddCandidate(seg, "はし", "端", 1000, 0);
  AddCandidate(seg, "はし", "橋", 1100, 0);
  AddCandidate(seg, "はし", "箸(typo)", 1200,
               converter::Attribute::TYPING_CORRECTION);

  EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &segs));
  // Expected order after rerank + PinNonTop1TypoCandidates:
  // [0]="橋" (ZENZ:-1.00), [1]="箸(typo)" (no ZENZ:), [2]="端" (ZENZ:-8.00).
  ASSERT_EQ(seg->candidates_size(), 3);
  EXPECT_EQ(seg->candidate(0).value, "橋");
  EXPECT_EQ(seg->candidate(1).value, "箸(typo)");
  EXPECT_EQ(seg->candidate(2).value, "端");
  EXPECT_TRUE(absl::StrContains(seg->candidate(0).description, "ZENZ:-1.00"));
  EXPECT_FALSE(absl::StrContains(seg->candidate(1).description, "ZENZ:"));
  EXPECT_TRUE(absl::StrContains(seg->candidate(2).description, "ZENZ:-8.00"));
}

TEST_F(ZenzaiRewriterTest,
       FocusSkipsMultiSegmentCandidateSpanAndReviewRespectsSkipOption) {
  mock_engine_->SetContextualScore("橋を", "ひと", "火と", -8.0f);
  mock_engine_->SetContextualScore("橋を", "ひと", "人", -1.0f);

  Segments segs;
  Segment* s0 = segs.add_segment();
  s0->set_key("はし");
  AddCandidate(s0, "はし", "端", 1000, 0);
  AddCandidate(s0, "はしを", "橋を", 1050, 0);
  s0->mutable_candidate(1)->converted_segment_count = 2;
  AddSegment(&segs, "を", {"を"});
  AddSegment(&segs, "ひと", {"火と", "人"});

  // Focusing candidate 1 (converted_segment_count == 2) must skip segment 1
  // and rerank segment 2 ("ひと") with left_context "橋を".
  EXPECT_TRUE(rewriter_->Focus(&segs, 0, 1));
  EXPECT_EQ(mock_engine_->last_score_request().prompt.reading_hiragana, "ひと");
  EXPECT_EQ(mock_engine_->last_score_request().prompt.left_context, "橋を");
  EXPECT_EQ(segs.conversion_segment(2).candidate(0).value, "人");

  // ReviewLiveAutoCommit must honor skip_zenzai_rewriter.
  mock_engine_->ClearHistory();
  mock_engine_->SetOutput("はしを", "端を", -0.4f);
  ConversionRequest::Options skip_opts;
  skip_opts.skip_zenzai_rewriter = true;
  const ConversionRequest skip_req =
      ConversionRequestBuilder().SetOptions(skip_opts).Build();
  Segments review_segs;
  AddSegment(&review_segs, "はしを", {"橋を"});
  std::vector<bool> flagged;
  EXPECT_FALSE(
      rewriter_->ReviewLiveAutoCommit(skip_req, 0, "", &review_segs, &flagged));
  EXPECT_EQ(mock_engine_->convert_calls(), 0);
}

TEST_F(ZenzaiRewriterTest,
       GenerationFallbackBlocksReadingMutatingHiraganaRewrite) {
  // 1) Single segment: "はれ" ("晴れ") -> Zenzai Option B outputs "それ"
  // (different pure-hiragana reading) -> must be blocked from Top-1.
  mock_engine_->SetOutput("はれ", "それ");
  mock_engine_->SetScore("はれ", "晴れ", -12.0f);
  mock_engine_->SetScore("はれ", "それ", -0.1f);

  Segments single_segs;
  AddSegment(&single_segs, "はれ", {"晴れ"});
  rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &single_segs);
  EXPECT_EQ(single_segs.conversion_segment(0).candidate(0).value, "晴れ");

  // 2) Multi-segment: "きょうのてんきははれです．" -> Zenzai Option B outputs
  // "今日の天気はそれです．" -> must be blocked from Top-1.
  mock_engine_->ClearHistory();
  mock_engine_->SetOutput("きょうのてんきははれです．",
                          "今日の天気はそれです．");
  mock_engine_->SetScore("きょうのてんきははれです．",
                         "今日の天気は晴れです．", -16.0f);
  mock_engine_->SetScore("きょうのてんきははれです．",
                         "今日の天気はそれです．", -0.2f);

  Segments multi_segs;
  AddSegment(&multi_segs, "きょうの", {"今日の"});
  AddSegment(&multi_segs, "てんきは", {"天気は"});
  AddSegment(&multi_segs, "はれ", {"晴れ"});
  AddSegment(&multi_segs, "です．", {"です．"});
  rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &multi_segs);
  EXPECT_EQ(multi_segs.conversion_segment(2).candidate(0).value, "晴れ");

  // 3) Legitimate kanji+okurigana OOV generation ("はれです．" -> "晴れです．")
  // MUST still be allowed to promote to Top-1.
  mock_engine_->ClearHistory();
  mock_engine_->SetOutput("はれです．", "晴れです．");
  mock_engine_->SetScore("はれです．", "はれです．", -14.0f);
  mock_engine_->SetScore("はれです．", "晴れです．", -0.2f);

  Segments valid_segs;
  AddSegment(&valid_segs, "はれです．", {"はれです．"});
  rewriter_->Rewrite(MakeRequest(/*live_conversion=*/false), &valid_segs);
  EXPECT_EQ(valid_segs.conversion_segment(0).candidate(0).value, "晴れです．");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitBlocksReadingMutatingRewrite) {
  GruPenaltyConfig cfg;
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Aligned diff: "晴れ" -> "それ" changes hiragana reading -> must NOT flag
  // or rewrite.
  mock_engine_->SetOutput("きょうのてんきははれです．",
                          "今日の天気はそれです．", -0.3f);
  mock_engine_->SetScore("きょうのてんきははれです．",
                         "今日の天気は晴れです．", -16.0f);
  mock_engine_->SetScore("きょうのてんきははれです．",
                         "今日の天気はそれです．", -0.3f);

  Segments aligned_segs;
  AddSegment(&aligned_segs, "きょうの", {"今日の"});
  AddSegment(&aligned_segs, "てんきは", {"天気は"});
  AddSegment(&aligned_segs, "はれ", {"晴れ"});
  AddSegment(&aligned_segs, "です．", {"です．"});
  std::vector<bool> flagged;
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &aligned_segs, &flagged));
  EXPECT_EQ(aligned_segs.conversion_segment(2).candidate(0).value, "晴れ");

  // Okurigana/tense mismatch: "たべます" ("食べます") -> "食べました" -> must
  // NOT flag or rewrite.
  mock_engine_->ClearHistory();
  mock_engine_->SetOutput("たべます", "食べました", -0.2f);
  mock_engine_->SetScore("たべます", "食べます", -14.0f);
  mock_engine_->SetScore("たべます", "食べました", -0.2f);
  Segments tense_segs;
  AddSegment(&tense_segs, "たべます", {"食べます"});
  EXPECT_FALSE(rewriter_->ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &tense_segs, &flagged));
  EXPECT_EQ(tense_segs.conversion_segment(0).candidate(0).value, "食べます");
}

TEST_F(ZenzaiRewriterTest,
       ReviewLiveAutoCommitZenzaiPriorityResizePreservesFullCandidateList) {
  class MultiCandidateResizeImmutableConverter
      : public ImmutableConverterInterface {
   public:
    bool Convert(const ConversionOptions& options,
                 Segments* segments) const override {
      if (options.request_type == RequestType::PREDICTION &&
          segments->conversion_segments_size() == 1 &&
          segments->conversion_segment(0).key() == "きょうきょういく") {
        Segment* seg = segments->mutable_conversion_segment(0);
        seg->clear_candidates();
        Segment::Candidate* c = seg->add_candidate();
        c->key = "きょうきょういく";
        c->content_key = c->key;
        c->value = "今日教育";
        c->content_value = c->value;
        c->cost = 2500;
        converter::InnerSegmentBoundaryBuilder builder;
        builder.Add(absl::string_view("きょう").size(),
                    absl::string_view("今日").size(),
                    absl::string_view("きょう").size(),
                    absl::string_view("今日").size());
        builder.Add(absl::string_view("きょういく").size(),
                    absl::string_view("教育").size(),
                    absl::string_view("きょういく").size(),
                    absl::string_view("教育").size());
        c->inner_segment_boundary = builder.Build(c->key, c->value);
        return true;
      }
      if (options.request_type == RequestType::CONVERSION &&
          segments->resized() && segments->conversion_segments_size() == 2 &&
          segments->conversion_segment(0).key() == "きょう" &&
          segments->conversion_segment(1).key() == "きょういく") {
        Segment* s0 = segments->mutable_conversion_segment(0);
        s0->clear_candidates();
        for (const char* v : {"強", "京", "今日"}) {
          auto* c = s0->add_candidate();
          c->key = "きょう";
          c->content_key = c->key;
          c->value = v;
          c->content_value = v;
          c->cost = 1000;
        }
        Segment* s1 = segments->mutable_conversion_segment(1);
        s1->clear_candidates();
        for (const char* v : {"協育", "教育", "きょういく"}) {
          auto* c = s1->add_candidate();
          c->key = "きょういく";
          c->content_key = c->key;
          c->value = v;
          c->content_value = v;
          c->cost = 1000;
        }
        return true;
      }
      return false;
    }
  };

  MultiCandidateResizeImmutableConverter imm_conv;
  auto local_engine = std::make_unique<MockZenzaiEngine>();
  MockZenzaiEngine* eng_ptr = local_engine.get();
  ZenzaiRewriter local_rewriter(&imm_conv, nullptr, std::move(local_engine));

  GruPenaltyConfig cfg;
  cfg.enable_gru_rewriter = true;
  cfg.enable_zenzai_rewriter = true;
  cfg.neural_engine_mode = "auto";
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  eng_ptr->SetOutput("きょうきょういく", "今日教育");

  Segments segs;
  AddSegment(&segs, "きょうき", {"狂気"});
  AddSegment(&segs, "ょういく", {"養育"});

  std::vector<bool> flagged;
  ASSERT_TRUE(local_rewriter.ReviewLiveAutoCommit(
      MakeRequest(/*live_conversion=*/false), 0, "", &segs, &flagged));
  ASSERT_EQ(segs.conversion_segments_size(), 2);

  // Zenzai's resized top-1 must be at candidate(0) while preserving all
  // dictionary candidates underneath for Space/candidate selection.
  const Segment& r0 = segs.conversion_segment(0);
  EXPECT_EQ(r0.key(), "きょう");
  ASSERT_EQ(r0.candidates_size(), 3);
  EXPECT_EQ(r0.candidate(0).value, "今日");
  EXPECT_EQ(r0.candidate(1).value, "強");
  EXPECT_EQ(r0.candidate(2).value, "京");

  const Segment& r1 = segs.conversion_segment(1);
  EXPECT_EQ(r1.key(), "きょういく");
  ASSERT_EQ(r1.candidates_size(), 3);
  EXPECT_EQ(r1.candidate(0).value, "教育");
  EXPECT_EQ(r1.candidate(1).value, "協育");
  EXPECT_EQ(r1.candidate(2).value, "きょういく");
}

ConversionRequest MakeRomajiRequest(absl::string_view raw_romaji,
                                    bool live_conversion = false) {
  auto table = std::make_shared<composer::Table>();
  table->AddRule("n", "", "n");
  table->AddRule("no", "の", "");
  table->AddRule("te", "て", "");
  table->AddRule("wo", "を", "");
  table->AddRule("ko", "こ", "");
  table->AddRule("mo", "も", "");
  table->AddRule("de", "で", "");
  table->AddRule("da", "だ", "");
  table->AddRule("ma", "ま", "");
  table->AddRule("ke", "け", "");
  table->AddRule("me", "め", "");
  table->AddRule("ge", "げ", "");
  table->AddRule("su", "す", "");
  table->AddRule("ru", "る", "");
  table->AddRule("gi", "ぎ", "");
  table->AddRule("ta", "た", "");

  auto* cfg = new config::Config();
  cfg->set_preedit_method(config::Config::ROMAN);
  static auto* owned_configs = new std::vector<std::unique_ptr<config::Config>>();
  owned_configs->emplace_back(cfg);

  auto* comp = new composer::Composer(table, commands::Request::default_instance(), *cfg);
  for (char ch : raw_romaji) {
    comp->InsertCharacter(std::string(1, ch));
  }
  static auto* owned_composers = new std::vector<std::unique_ptr<composer::Composer>>();
  owned_composers->emplace_back(comp);

  ConversionRequest::Options opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = live_conversion
                                    ? ConversionRequest::PREDICTION_KEY
                                    : ConversionRequest::CONVERSION_KEY;
  return ConversionRequestBuilder()
      .SetComposer(*comp)
      .SetOptions(std::move(opts))
      .SetConfigView(*cfg)
      .Build();
}

TEST_F(ZenzaiRewriterTest, EnglishFallbackFalsePositiveSuppressedAndHardAsciiProtected) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback = true;
  cfg.enable_english_fallback_scoring = true;
  cfg.alphabet_multiplier = 2.0;  // alpha_pen = 1.5
  cfg.english_fallback_promote_margin = 2.5;
  cfg.show_gru_score = true;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // 1. Ambiguous pure-kana English fallback ("だて" -> "date" vs "伊達"):
  // Zenzai reading-free score strongly prefers "伊達" -> demotes "date".
  mock_engine_->SetScore("", "伊達", -14.0f);
  mock_engine_->SetScore("", "date", -26.0f);

  Segments segs;
  Segment* s0 = segs.add_segment();
  s0->set_key("だて");
  s0->set_segment_type(Segment::FREE);
  AddCandidate(s0, "だて", "date", 6000,
               converter::Attribute::ENGLISH |
                   converter::Attribute::DISABLE_RESCORING |
                   converter::Attribute::NO_HISTORY_LEARNING);
  AddCandidate(s0, "だて", "伊達", 15500, 0);

  EXPECT_TRUE(rewriter_->Rewrite(MakeRomajiRequest("date"), &segs));
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "伊達");
  EXPECT_EQ(segs.conversion_segment(0).candidate(1).value, "date");

  // 2. Hard unconverted ASCII anomaly ("めrげ" -> "merge") stays protected even
  // if reading-free score would favor Japanese.
  mock_engine_->SetScore("", "めrげ", -10.0f);
  mock_engine_->SetScore("", "merge", -30.0f);

  Segments ascii_segs;
  Segment* a0 = ascii_segs.add_segment();
  a0->set_key("めrげ");
  a0->set_segment_type(Segment::FREE);
  AddCandidate(a0, "めrげ", "merge", 6000,
               converter::Attribute::ENGLISH |
                   converter::Attribute::DISABLE_RESCORING);
  AddCandidate(a0, "めrげ", "めrげ", 18000, 0);

  rewriter_->Rewrite(MakeRomajiRequest("merge"), &ascii_segs);
  EXPECT_EQ(ascii_segs.conversion_segment(0).candidate(0).value, "merge");
}

TEST_F(ZenzaiRewriterTest, EnglishFallbackStage2LowCostRescuePromoteAndSuggest) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback = true;
  cfg.enable_english_fallback_scoring = true;
  cfg.alphabet_multiplier = 2.0;  // alpha_pen = 1.5
  cfg.english_fallback_context_trigger_zenzai_lp = -0.85;
  cfg.english_fallback_promote_margin = 2.5;
  cfg.english_fallback_suggest_margin = 0.5;
  cfg.english_fallback_low_cost_min_word_length = 4;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Case 1: High advantage -> Top-1 promotion with NO_HISTORY_LEARNING.
  // Reading-conditioned Zenzai lp/char for "のて" -> -4.0 / 2 = -2.0 <= -0.85.
  mock_engine_->SetScore("のて", "野手", -4.0f);
  mock_engine_->SetScore("のて", "の手", -4.5f);
  // Reading-free Zenzai: dNR = (-16.0) - (-26.0) = +10.0; adv = 10.0 - 1.5 = +8.5 >= 2.5.
  mock_engine_->SetScore("", "野手", -26.0f);
  mock_engine_->SetScore("", "note", -16.0f);

  Segments promote_segs;
  AddSegment(&promote_segs, "のて", {"野手", "の手"});
  EXPECT_TRUE(rewriter_->Rewrite(MakeRomajiRequest("note"), &promote_segs));
  ASSERT_GE(promote_segs.conversion_segment(0).candidates_size(), 2);
  EXPECT_EQ(promote_segs.conversion_segment(0).candidate(0).value, "note");
  EXPECT_NE(promote_segs.conversion_segment(0).candidate(0).attributes &
                converter::Attribute::ENGLISH,
            0);
  EXPECT_NE(promote_segs.conversion_segment(0).candidate(0).attributes &
                converter::Attribute::NO_HISTORY_LEARNING,
            0);

  // Case 2: Medium advantage -> Top-2 suggestion (Japanese stays Top-1).
  // dNR = (-22.0) - (-25.0) = +3.0; adv = 3.0 - 1.5 = +1.5 (0.5 <= 1.5 < 2.5).
  mock_engine_->SetScore("もで", "模で", -4.0f);
  mock_engine_->SetScore("もで", "もで", -4.5f);
  mock_engine_->SetScore("", "模で", -25.0f);
  mock_engine_->SetScore("", "mode", -22.0f);

  Segments suggest_segs;
  AddSegment(&suggest_segs, "もで", {"模で", "もで"});
  EXPECT_TRUE(rewriter_->Rewrite(MakeRomajiRequest("mode"), &suggest_segs));
  ASSERT_GE(suggest_segs.conversion_segment(0).candidates_size(), 2);
  EXPECT_EQ(suggest_segs.conversion_segment(0).candidate(0).value, "模で");
  EXPECT_EQ(suggest_segs.conversion_segment(0).candidate(1).value, "mode");

  // Case 3: Healthy Japanese (lp/char = -0.2 > -0.85) -> Stage 2 does not trigger.
  mock_engine_->SetScore("まけ", "負け", -0.4f);
  mock_engine_->SetScore("まけ", "まけ", -2.0f);
  mock_engine_->SetScore("", "負け", -28.0f);
  mock_engine_->SetScore("", "make", -10.0f);

  Segments healthy_segs;
  AddSegment(&healthy_segs, "まけ", {"負け", "まけ"});
  rewriter_->Rewrite(MakeRomajiRequest("make"), &healthy_segs);
  EXPECT_EQ(healthy_segs.conversion_segment(0).candidate(0).value, "負け");
  for (size_t i = 0; i < healthy_segs.conversion_segment(0).candidates_size(); ++i) {
    EXPECT_NE(healthy_segs.conversion_segment(0).candidate(i).value, "make");
  }
}

TEST_F(ZenzaiRewriterTest, EnglishFallbackMultiSegmentTrailingParticleSplit) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback = true;
  cfg.enable_english_fallback_scoring = true;
  cfg.alphabet_multiplier = 1.0;
  cfg.english_fallback_context_trigger_zenzai_lp = -0.85;
  cfg.english_fallback_promote_margin = 2.5;
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Multi-segment span "の|てを" (raw: "notewo") -> splits into "note" + "を".
  mock_engine_->SetScore("のてを", "の手を", -6.0f);
  mock_engine_->SetScore("", "の手", -28.0f);
  mock_engine_->SetScore("", "note", -16.0f);

  Segments segs;
  AddSegment(&segs, "の", {"の"});
  AddSegment(&segs, "てを", {"手を"});

  EXPECT_TRUE(rewriter_->Rewrite(MakeRomajiRequest("notewo"), &segs));
  ASSERT_EQ(segs.conversion_segments_size(), 2);
  EXPECT_EQ(segs.conversion_segment(0).key(), "のて");
  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "note");
  EXPECT_EQ(segs.conversion_segment(1).key(), "を");
  EXPECT_EQ(segs.conversion_segment(1).candidate(0).value, "を");
}

TEST_F(ZenzaiRewriterTest,
       EnglishFallbackProtectsUserHistoryAndBonusesUserWords) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback = true;
  cfg.enable_english_fallback_scoring = true;
  cfg.alphabet_multiplier = 2.0;  // alpha_pen = 1.5
  cfg.english_fallback_context_trigger_zenzai_lp = -0.85;
  cfg.english_fallback_promote_margin = 2.5;
  cfg.english_fallback_user_word_bonus = 3.0;
  cfg.user_english_words = {"note"};
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // 1. UserSegmentHistory Japanese candidate is protected from Stage-2 rescue.
  mock_engine_->SetScore("のて", "野手", -6.0f);
  mock_engine_->SetScore("", "野手", -30.0f);
  mock_engine_->SetScore("", "note", -12.0f);

  Segments hist_segs;
  AddSegment(&hist_segs, "のて", {"野手", "の手"},
             converter::Attribute::USER_SEGMENT_HISTORY_REWRITER);
  rewriter_->Rewrite(MakeRomajiRequest("note"), &hist_segs);
  EXPECT_EQ(hist_segs.conversion_segment(0).candidate(0).value, "野手");

  // 2. User English word gets +3.0 bonus: dNR = +1.5 -> adv = 1.5 + 3.0 - 1.5 = +3.0 >= 2.5.
  mock_engine_->SetScore("", "野手", -22.0f);
  mock_engine_->SetScore("", "note", -20.5f);

  Segments user_word_segs;
  AddSegment(&user_word_segs, "のて", {"野手", "の手"});
  EXPECT_TRUE(rewriter_->Rewrite(MakeRomajiRequest("note"), &user_word_segs));
  EXPECT_EQ(user_word_segs.conversion_segment(0).candidate(0).value, "note");
}

TEST_F(ZenzaiRewriterTest, ReviewLiveAutoCommitEnglishFallbackAlertAndPriority) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback = true;
  cfg.enable_english_fallback_scoring = true;
  cfg.enable_live_conversion_english_fallback = true;
  cfg.alphabet_multiplier = 1.0;
  cfg.english_fallback_context_trigger_zenzai_lp = -0.85;
  cfg.english_fallback_promote_margin = 2.5;
  cfg.live_conversion_auto_commit_priority = "gru";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  // Zenzai agrees with Japanese draft during normal Convert (no Japanese diff),
  // but Stage-2 English audit detects "note" beats "野手".
  mock_engine_->SetOutput("のて", "野手", -4.0f);
  mock_engine_->SetScore("のて", "野手", -4.0f);
  mock_engine_->SetScore("", "野手", -28.0f);
  mock_engine_->SetScore("", "note", -16.0f);

  // 1. GRU priority: keep "野手" at Top-1, put "note" at index 1, raise Live Alert.
  Segments gru_prio_segs;
  AddSegment(&gru_prio_segs, "のて", {"野手", "の手"});
  std::vector<bool> flagged;
  ASSERT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRomajiRequest("note", /*live_conversion=*/true), 0, "",
      &gru_prio_segs, &flagged));
  ASSERT_EQ(flagged.size(), 1);
  EXPECT_TRUE(flagged[0]);
  EXPECT_EQ(gru_prio_segs.conversion_segment(0).candidate(0).value, "野手");
  EXPECT_EQ(gru_prio_segs.conversion_segment(0).candidate(1).value, "note");
  ASSERT_EQ(gru_prio_segs.live_alert_diffs().size(), 1);
  EXPECT_EQ(gru_prio_segs.live_alert_diffs()[0].zenzai_value, "note");
  EXPECT_EQ(gru_prio_segs.live_alert_diffs()[0].gru_value, "野手");

  // 2. Zenzai priority: replace Top-1 with "note" and raise Live Alert.
  cfg.live_conversion_auto_commit_priority = "zenzai";
  WriteConfig(config::GruConfigManager::FormatConfigIni(cfg));

  Segments zenz_prio_segs;
  AddSegment(&zenz_prio_segs, "のて", {"野手", "の手"});
  flagged.clear();
  ASSERT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRomajiRequest("note", /*live_conversion=*/true), 0, "",
      &zenz_prio_segs, &flagged));
  ASSERT_EQ(flagged.size(), 1);
  EXPECT_TRUE(flagged[0]);
  EXPECT_EQ(zenz_prio_segs.conversion_segment(0).candidate(0).value, "note");
  ASSERT_EQ(zenz_prio_segs.live_alert_diffs().size(), 1);
  EXPECT_EQ(zenz_prio_segs.live_alert_diffs()[0].zenzai_value, "note");
  EXPECT_EQ(zenz_prio_segs.live_alert_diffs()[0].gru_value, "野手");

  // 3. Ambiguous English Top-1 rejected by Zenzai in ReviewLiveAutoCommit.
  mock_engine_->SetScore("", "伊達", -14.0f);
  mock_engine_->SetScore("", "date", -26.0f);
  Segments fp_segs;
  Segment* s0 = fp_segs.add_segment();
  s0->set_key("だて");
  s0->set_segment_type(Segment::FREE);
  AddCandidate(s0, "だて", "date", 6000,
               converter::Attribute::ENGLISH |
                   converter::Attribute::DISABLE_RESCORING |
                   converter::Attribute::NO_HISTORY_LEARNING);
  AddCandidate(s0, "だて", "伊達", 15500, 0);

  flagged.clear();
  ASSERT_TRUE(rewriter_->ReviewLiveAutoCommit(
      MakeRomajiRequest("date", /*live_conversion=*/true), 0, "", &fp_segs,
      &flagged));
  EXPECT_TRUE(flagged[0]);
  EXPECT_EQ(fp_segs.conversion_segment(0).candidate(0).value, "伊達");
  ASSERT_EQ(fp_segs.live_alert_diffs().size(), 1);
  EXPECT_EQ(fp_segs.live_alert_diffs()[0].zenzai_value, "伊達");
  EXPECT_EQ(fp_segs.live_alert_diffs()[0].gru_value, "date");
}

TEST_F(ZenzaiRewriterTest, FinishTrainsPersonalNgramForScoreEnglishFallback) {
  Segments commit;
  commit.set_revert_id(505);
  AddSegment(&commit, "のて", {"note"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::NO_HISTORY_LEARNING,
             Segment::FIXED_VALUE);

  rewriter_->Finish(MakeRequest(/*live_conversion=*/false), commit);
  EXPECT_GT(rewriter_->personal_ngram().EntryCount(), 0);
  rewriter_->Revert(commit);
  EXPECT_EQ(rewriter_->personal_ngram().EntryCount(), 0);
}

}  // namespace
}  // namespace mozc
