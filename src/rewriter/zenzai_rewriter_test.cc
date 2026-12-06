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

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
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
    res.output_text = it->second;
    res.speculative_hit =
        (!req.draft_text.empty() && req.draft_text == res.output_text);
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

  void SetOutput(absl::string_view reading, absl::string_view output) {
    outputs_[std::string(reading)] = std::string(output);
  }
  void set_force_timeout(bool timeout) { force_timeout_ = timeout; }
  void set_fixed_elapsed_ms(double ms) { fixed_elapsed_ms_ = ms; }

  int convert_calls() const { return convert_calls_; }
  int reset_kv_calls() const { return reset_kv_calls_; }
  const zenzai::ZenzaiRequest& last_request() const { return last_request_; }
  const std::vector<zenzai::ZenzaiRequest>& requests() const {
    return requests_;
  }
  void ClearHistory() {
    convert_calls_ = 0;
    requests_.clear();
  }

 private:
  bool loaded_ = true;
  uint64_t vocab_fingerprint_ = 987654321ULL;
  std::string loaded_path_ = "mock_zenz.gguf";
  bool force_timeout_ = false;
  double fixed_elapsed_ms_ = 90.0;
  int convert_calls_ = 0;
  int reset_kv_calls_ = 0;
  std::map<std::string, std::string> outputs_;
  zenzai::ZenzaiRequest last_request_;
  std::vector<zenzai::ZenzaiRequest> requests_;
};

class StubImmutableConverter : public ImmutableConverterInterface {
 public:
  bool Convert(const ConversionOptions& /*options*/,
               Segments* segments) const override {
    if (segments == nullptr || segments->segments_size() == 0) {
      return false;
    }
    Segment* seg = segments->mutable_segment(segments->segments_size() - 1);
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

TEST_F(ZenzaiRewriterTest, NormalConversionPrefersZenzaiAndPassesDraft) {
  mock_engine_->SetOutput("はし", "橋");
  Segments segments;
  AddSegment(&segments, "はし", {"端", "橋"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segments));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  EXPECT_EQ(mock_engine_->last_request().draft_text, "端");
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "橋");
  EXPECT_TRUE(rewriter_->last_used_zenzai());
  EXPECT_FALSE(rewriter_->last_speculative_hit());

  // When GRU draft already matches Zenzai output, speculative_hit is true.
  mock_engine_->SetOutput("かわ", "川");
  Segments match_segs;
  AddSegment(&match_segs, "かわ", {"川", "皮"});
  EXPECT_FALSE(rewriter_->Rewrite(req, &match_segs));
  EXPECT_EQ(mock_engine_->convert_calls(), 2);
  EXPECT_TRUE(rewriter_->last_used_zenzai());
  EXPECT_TRUE(rewriter_->last_speculative_hit());
}

TEST_F(ZenzaiRewriterTest, AdaptiveRouterLiveHysteresisAndReset) {
  mock_engine_->SetOutput("き", "木");
  mock_engine_->SetOutput("きょう", "今日");
  mock_engine_->SetOutput("きょうは", "今日は");
  mock_engine_->SetOutput("あ", "あ");

  // 1. Short 2-char live conversion with no context uses fast GRU.
  {
    Segments segs;
    AddSegment(&segs, "きょう", {"京"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_FALSE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "京");
    EXPECT_FALSE(rewriter_->router().is_live_session_escalated());
  }

  // 2. Reaching 4+ chars escalates to Zenzai and latches hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "きょうは", {"今日ハ"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_TRUE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 1);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "今日は");
    EXPECT_TRUE(rewriter_->router().is_live_session_escalated());
  }

  // 3. Backspacing within same composition keeps Zenzai due to hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "き", {"気"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_TRUE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 2);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "木");
  }

  // 4. Starting an unrelated live composition without Finish resets hysteresis.
  {
    Segments segs;
    AddSegment(&segs, "あ", {"亜"});
    const ConversionRequest live_req = MakeRequest(/*live_conversion=*/true);
    EXPECT_FALSE(rewriter_->Rewrite(live_req, &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 2);
    EXPECT_FALSE(rewriter_->router().is_live_session_escalated());
  }
}

TEST_F(ZenzaiRewriterTest, EngineModesAndTimeoutCooldownFallback) {
  mock_engine_->SetOutput("き", "木");
  mock_engine_->SetOutput("てすと", "テスト");

  // "gru" mode bypasses Zenzai even for normal conversion.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "gru");
  {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
  }

  // "zenzai" mode forces Zenzai even for short live input.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "zenzai");
  {
    Segments segs;
    AddSegment(&segs, "き", {"気"});
    EXPECT_TRUE(rewriter_->Rewrite(MakeRequest(true), &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 1);
    EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "木");
  }

  // Consecutive timeouts in "auto" mode trigger cooldown fallback to GRU.
  absl::SetFlag(&FLAGS_zenzai_engine_mode, "auto");
  mock_engine_->set_force_timeout(true);
  for (int i = 0; i < 2; ++i) {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
  }
  EXPECT_TRUE(rewriter_->router().is_in_cooldown());

  mock_engine_->set_force_timeout(false);
  mock_engine_->ClearHistory();
  {
    Segments segs;
    AddSegment(&segs, "てすと", {"てすと"});
    EXPECT_FALSE(rewriter_->Rewrite(MakeRequest(false), &segs));
    EXPECT_EQ(mock_engine_->convert_calls(), 0);
  }
}

TEST_F(ZenzaiRewriterTest, EnglishFallbackPreservedAndThreadedIntoContext) {
  mock_engine_->SetOutput("けんさく", "検索");

  Segments segments;
  AddSegment(&segments, "AI", {"AI"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::DISABLE_RESCORING);
  AddSegment(&segments, "けんさく", {"研削"});
  AddSegment(&segments, "Google", {"Google"},
             converter::Attribute::ENGLISH |
                 converter::Attribute::DISABLE_RESCORING);

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  EXPECT_TRUE(rewriter_->Rewrite(req, &segments));

  // English fallback segments remain untouched.
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "AI");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "検索");
  EXPECT_EQ(segments.conversion_segment(2).candidate(0).value, "Google");

  // Preceding/following English segments are threaded into left/right context.
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  EXPECT_EQ(mock_engine_->last_request().prompt.left_context, "AI");
  EXPECT_EQ(mock_engine_->last_request().prompt.right_context, "Google");
}

TEST_F(ZenzaiRewriterTest, MultiSegmentAlignmentResizeAndLruCache) {
  mock_engine_->SetOutput("きょうきょういく", "今日教育");

  Segments segments;
  AddSegment(&segments, "きょうき", {"狂気"});
  AddSegment(&segments, "ょういく", {"養育"});

  const ConversionRequest req = MakeRequest(/*live_conversion=*/false);
  // First call: CheckResizeSegmentsRequest invokes Zenzai and proposes {3, 5}.
  const std::optional<RewriterInterface::ResizeSegmentsRequest> resize_req =
      rewriter_->CheckResizeSegmentsRequest(req, segments);
  ASSERT_TRUE(resize_req.has_value());
  EXPECT_EQ(resize_req->segment_index, 0);
  EXPECT_EQ(resize_req->segment_sizes[0], 3);
  EXPECT_EQ(resize_req->segment_sizes[1], 5);
  EXPECT_EQ(mock_engine_->convert_calls(), 1);

  // Resized segments share identical span reading and context, so Rewrite
  // hits the LRU cache with zero extra inference calls.
  Segments resized;
  AddSegment(&resized, "きょう", {"京", "今日"});
  AddSegment(&resized, "きょういく", {"脅威苦", "教育"});
  EXPECT_TRUE(rewriter_->Rewrite(req, &resized));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  EXPECT_EQ(resized.conversion_segment(0).candidate(0).value, "今日");
  EXPECT_EQ(resized.conversion_segment(1).candidate(0).value, "教育");
}

TEST_F(ZenzaiRewriterTest, FocusRewritesTrailingSegmentsWithFocusedCandidate) {
  mock_engine_->SetOutput("わたる", "渡る");
  Segments segments;
  AddSegment(&segments, "はしを", {"端を", "橋を"});
  AddSegment(&segments, "わたる", {"亘る", "渡る"});

  EXPECT_TRUE(rewriter_->Focus(&segments, 0, 1));
  EXPECT_EQ(mock_engine_->convert_calls(), 1);
  EXPECT_EQ(mock_engine_->last_request().prompt.left_context, "橋を");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "渡る");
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

}  // namespace
}  // namespace mozc
