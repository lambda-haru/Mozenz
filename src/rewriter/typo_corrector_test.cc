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

#include "rewriter/typo_corrector.h"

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

#include "absl/flags/declare.h"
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
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "dictionary/dictionary_token.h"
#include "gru_scorer/charindex.hh"
#include "gru_scorer/gru_model.hh"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "request/options.h"
#include "rewriter/gru_rewriter.h"
#include "rewriter/zenzai_rewriter.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"
#include "zenzai/personal_ngram.h"
#include "zenzai/prompt_builder.h"
#include "zenzai/zenzai_engine.h"

ABSL_DECLARE_FLAG(bool, enable_gru_rewriter);
ABSL_DECLARE_FLAG(bool, enable_zenzai_rewriter);
ABSL_DECLARE_FLAG(std::string, gru_model_path);
ABSL_DECLARE_FLAG(std::string, gru_chardata_path);
ABSL_DECLARE_FLAG(std::string, gru_config_path);
ABSL_DECLARE_FLAG(std::string, zenzai_engine_mode);

namespace mozc {
namespace {

using ::mozc::converter::Attribute;
using ::mozc::converter::Candidate;

bool ContainsReading(const std::vector<RomajiEditCandidate>& cands,
                     absl::string_view target, double* out_cost = nullptr) {
  for (const auto& c : cands) {
    if (c.hiragana == target) {
      if (out_cost != nullptr) {
        *out_cost = c.edit_cost;
      }
      return true;
    }
  }
  return false;
}

class StubDictionary : public dictionary::DictionaryInterface {
 public:
  void AddEntry(absl::string_view key, int cost) {
    entries_[std::string(key)] = cost;
  }

  bool HasKey(absl::string_view key) const override {
    return entries_.contains(std::string(key));
  }

  void LookupPrefix(absl::string_view key,
                    const ConversionOptions& /*options*/,
                    Callback* callback) const override {
    if (callback == nullptr) return;
    for (const auto& [k, cost] : entries_) {
      if (absl::StartsWith(key, k)) {
        if (callback->OnKey(k) == Callback::TRAVERSE_DONE) return;
        dictionary::Token tok(k, k, cost, 1, 1, dictionary::Token::NONE);
        if (callback->OnToken(k, k, std::move(tok)) == Callback::TRAVERSE_DONE) {
          return;
        }
      }
    }
  }

 private:
  std::map<std::string, int> entries_;
};

class StubImmutableConverter : public ImmutableConverterInterface {
 public:
  struct Entry {
    std::string value;
    int32_t cost = 3500;
    int32_t wcost = 3000;
  };

  void RegisterReading(absl::string_view reading, std::vector<Entry> entries) {
    entries_[std::string(reading)] = std::move(entries);
  }

  bool Convert(const ConversionOptions& /*options*/,
               Segments* segments) const override {
    if (segments == nullptr || segments->conversion_segments_size() == 0) {
      return false;
    }
    bool converted_any = false;
    for (size_t si = 0; si < segments->conversion_segments_size(); ++si) {
      Segment* seg = segments->mutable_conversion_segment(si);
      if (seg->segment_type() == Segment::FIXED_VALUE &&
          seg->candidates_size() > 0) {
        continue;
      }
      const std::string key(seg->key());
      seg->clear_candidates();
      auto it = entries_.find(key);
      if (it != entries_.end()) {
        for (const Entry& e : it->second) {
          Candidate* c = seg->add_candidate();
          c->key = key;
          c->content_key = key;
          c->value = e.value;
          c->content_value = e.value;
          c->cost = e.cost;
          c->wcost = e.wcost;
          c->lid = 1;
          c->rid = 1;
        }
        converted_any |= (seg->candidates_size() > 0);
      } else {
        // High-cost fallback for unknown readings.
        Candidate* c = seg->add_candidate();
        c->key = key;
        c->content_key = key;
        c->value = key;
        c->content_value = key;
        c->cost = 18000;
        c->wcost = 18000;
        c->lid = 1;
        c->rid = 1;
        converted_any = true;
      }
    }
    return converted_any;
  }

 private:
  std::map<std::string, std::vector<Entry>> entries_;
};

class FakeZenzaiEngine : public zenzai::ZenzaiEngineInterface {
 public:
  bool IsLoaded() const override { return true; }
  bool LoadModel(absl::string_view /*model_path*/,
                 const zenzai::ZenzaiModelOptions& /*options*/) override {
    return true;
  }
  zenzai::ZenzaiResult Convert(const zenzai::ZenzaiRequest& /*req*/) override {
    zenzai::ZenzaiResult r;
    r.ok = false;
    return r;
  }
  zenzai::ZenzaiScoreResult ScoreCandidates(
      const zenzai::ZenzaiScoreRequest& req) override {
    score_requests.push_back(req);
    zenzai::ZenzaiScoreResult res;
    res.log_probs.assign(req.candidates.size(), std::nullopt);
    for (size_t i = 0; i < req.candidates.size(); ++i) {
      auto it = scores.find({req.prompt.reading_hiragana, req.candidates[i]});
      res.log_probs[i] = (it != scores.end()) ? it->second : -10.0f;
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
  uint64_t VocabFingerprint() const override { return 424242ULL; }
  std::string LoadedModelPath() const override { return "fake.gguf"; }
  void ResetKvCache() override {}

  std::map<std::pair<std::string, std::string>, float> scores;
  std::vector<zenzai::ZenzaiScoreRequest> score_requests;
};

std::shared_ptr<const composer::Table> GetDefaultRomajiTable() {
  static const auto* kTable = new std::shared_ptr<const composer::Table>([]() {
    auto table = std::make_shared<composer::Table>();
    commands::Request req;
    config::Config cfg;
    CHECK(table->InitializeWithRequestAndConfig(req, cfg));
    return table;
  }());
  return *kTable;
}

composer::Composer BuildComposerWithAscii(absl::string_view ascii) {
  auto table = GetDefaultRomajiTable();
  commands::Request req;
  config::Config cfg;
  composer::Composer composer(table, req, cfg);
  for (char ch : ascii) {
    commands::KeyEvent key;
    key.set_key_code(static_cast<unsigned char>(ch));
    composer.InsertCharacterKeyEvent(key);
  }
  return composer;
}

class TypoCorrectorTest : public testing::TestWithTempUserProfile {
 protected:
  void SetUp() override {
    flag_saver_ = std::make_unique<absl::FlagSaver>();
    absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
    absl::SetFlag(&FLAGS_enable_zenzai_rewriter, true);
    absl::SetFlag(&FLAGS_gru_model_path,
                  testing::GetSourceFileOrDie({"gru_scorer", "dummy_model.bin"}));
    absl::SetFlag(&FLAGS_gru_chardata_path,
                  testing::GetSourceFileOrDie({"gru_scorer", "chardata.bin"}));
    absl::SetFlag(&FLAGS_gru_config_path, "");
  }

  std::unique_ptr<absl::FlagSaver> flag_saver_;
};

TEST_F(TypoCorrectorTest, QwertyDistanceProperties) {
  EXPECT_DOUBLE_EQ(TypoCorrector::QwertyDistance('e', 'e'), 0.0);
  EXPECT_DOUBLE_EQ(TypoCorrector::QwertyDistance('E', 'e'), 0.0);
  EXPECT_NEAR(TypoCorrector::QwertyDistance('w', 'e'), 1.0, 1e-6);
  EXPECT_NEAR(TypoCorrector::QwertyDistance('e', 'w'), 1.0, 1e-6);
  EXPECT_LT(TypoCorrector::QwertyDistance('e', 'd'), 1.1);
  EXPECT_GT(TypoCorrector::QwertyDistance('q', 'p'), 8.0);
  EXPECT_GT(TypoCorrector::QwertyDistance('a', '1'), 50.0);
}

TEST_F(TypoCorrectorTest, EligibilityGuardsRejectUrlsPathsAcronymsAndShort) {
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("あ", "a"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("ab", "ab"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("12345", "12345"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("https://", "https://foo"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("a/b/c", "a/b/c"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("a@b", "foo@bar"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("foo_bar", "foo_bar"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("CPU", "CPU"));
  EXPECT_FALSE(TypoCorrector::IsEligibleInputText("fooBar", "fooBar"));

  EXPECT_TRUE(TypoCorrector::IsEligibleInputText("てsと", "testo"));
  EXPECT_TRUE(TypoCorrector::IsEligibleInputText("Hえんかん", "Henkan"));
  EXPECT_TRUE(TypoCorrector::IsEligibleInputText("にひん", "nihin"));
  EXPECT_TRUE(TypoCorrector::IsEligibleInputText("こーhー", "ko-h-"));
}

TEST_F(TypoCorrectorTest, GenerateRomajiCandidatesCoversAllFiveTypoCategories) {
  const auto table_ptr = GetDefaultRomajiTable();
  const composer::Table& table = *table_ptr;

  struct Case {
    std::string raw;
    std::string expected;
    int max_edits;
  };
  const std::vector<Case> cases = {
      // 1. Unconverted consonant / vowel omission
      {"testo", "てすと", 1},
      {"pasokonn", "ぱそこん", 1},  // exact-already/dup
      {"kangaer", "かんがえる", 1},
      // 2. Adjacent key substitution
      {"hwnkan", "へんかん", 1},
      {"nihin", "にほん", 1},
      {"dakura", "さくら", 1},
      {"watadgi", "わたし", 2},
      // 3. Transposition
      {"ktoo", "こと", 1},
      {"dseu", "です", 1},
      {"hsimasu", "します", 1},
      {"shimaus", "します", 1},
      // 4. Omission (sokuon / yoon / 'n' / long vowel)
      {"zashi", "ざっし", 1},
      {"keka", "けっか", 1},
      {"kou", "きょう", 1},
      {"konichiwa", "こんにちわ", 1},
      {"tokyo", "とうきょう", 2},
      // 5. Insertion / double-tap / fat-finger
      {"aarigato", "ありがと", 1},
      {"zassshi", "ざっし", 1},
      {"hrenkan", "へんかん", 1},
      // 6. Leading Shift held too long
      {"Henkan", "へんかん", 1},
      {"Hwnkan", "へんかん", 1},
  };

  auto dump_cands = [](const std::vector<RomajiEditCandidate>& cands) {
    std::string s = absl::StrCat("size=", cands.size(), " [");
    for (size_t i = 0; i < std::min<size_t>(cands.size(), 8); ++i) {
      if (i > 0) s.append(", ");
      absl::StrAppend(&s, cands[i].hiragana, ":", cands[i].edit_cost);
    }
    s.append("]");
    return s;
  };
  for (const Case& c : cases) {
    const auto cands = TypoCorrector::GenerateRomajiCandidates(
        c.raw, table, c.max_edits, /*max_beam=*/64,
        /*allow_leading_uppercase_fold=*/true);
    double cost = 0.0;
    EXPECT_TRUE(ContainsReading(cands, c.expected, &cost))
        << "Failed for raw=" << c.raw << " expected=" << c.expected
        << " cands=" << dump_cands(cands);
  }

  // Adjacent substitution should have lower edit cost than 2-edit fallback.
  double near_cost = 0.0;
  const auto sub_cands =
      TypoCorrector::GenerateRomajiCandidates("hwnkan", table, 2, 64, true);
  ASSERT_TRUE(ContainsReading(sub_cands, "へんかん", &near_cost));
  EXPECT_LT(near_cost, 1.2);
}

TEST_F(TypoCorrectorTest, SuppressionCacheLruEvictionAndClear) {
  TypoSuppressionCache cache(2);
  cache.Suppress("てsと", "てすと");
  cache.Suppress("にひん", "にほん");
  EXPECT_TRUE(cache.IsSuppressed("てsと", "てすと"));
  EXPECT_TRUE(cache.IsSuppressed("にひん", "にほん"));

  // Adding a 3rd entry evicts the least-recently-used ("てsと").
  cache.Suppress("くとお", "こと");
  EXPECT_FALSE(cache.IsSuppressed("てsと", "てすと"));
  EXPECT_TRUE(cache.IsSuppressed("にひん", "にほん"));
  EXPECT_TRUE(cache.IsSuppressed("くとお", "こと"));
  EXPECT_EQ(cache.size(), 2);

  cache.Clear();
  EXPECT_EQ(cache.size(), 0);
  EXPECT_FALSE(cache.IsSuppressed("くとお", "こと"));
}

TEST_F(TypoCorrectorTest, CorrectSegmentSpanStage1AndDictPreFilter) {
  StubDictionary dict;
  dict.AddEntry("てすと", 3200);
  dict.AddEntry("てさと", 9500);
  dict.AddEntry("へんかん", 3000);
  dict.AddEntry("にほん", 2800);
  dict.AddEntry("こと", 2600);
  dict.AddEntry("わたし", 2900);

  StubImmutableConverter imm;
  imm.RegisterReading("てすと", {{"テスト", 3500, 3000}, {"てすと", 6000, 5500}});
  imm.RegisterReading("てさと", {{"てさと", 11000, 10000}});
  imm.RegisterReading("へんかん", {{"変換", 3200, 2800}, {"返還", 4100, 3700}});

  TypoCorrector corrector(&dict, &imm);

  // Stage 1: unconverted ASCII "てsと" (from "testo").
  composer::Composer comp = BuildComposerWithAscii("testo");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segments;
  Segment* seg = segments.add_segment();
  seg->set_key("てsと");
  Candidate* orig = seg->add_candidate();
  orig->key = "てsと";
  orig->value = "てsと";
  orig->cost = 20000;
  orig->wcost = 20000;

  GruPenaltyConfig cfg;
  const TypoCorrectionOptions opts =
      TypoCorrectionOptions::FromGruConfig(cfg, /*is_live_conversion=*/false,
                                           cfg.gru_score_weight);
  const TypoCorrectSpanResult res = corrector.CorrectSegmentSpan(
      req, segments, 0, 1, opts, "default", nullptr, nullptr);

  EXPECT_TRUE(res.triggered);
  EXPECT_TRUE(res.stage1_triggered);
  EXPECT_GE(res.generated_readings, 1);
  EXPECT_GE(res.dict_filtered_readings, 1);
  ASSERT_FALSE(res.candidates.empty());
  EXPECT_EQ(res.candidates.front().reading, "てすと");
  ASSERT_FALSE(res.candidates.front().surface_options.empty());
  EXPECT_EQ(res.candidates.front().surface_options.front().value, "テスト");
}

TEST_F(TypoCorrectorTest, MultiSegmentTypoCorrectionPreservesOriginalSegments) {
  StubDictionary dict;
  dict.AddEntry("わたし", 2800);

  StubImmutableConverter imm;
  imm.RegisterReading("わたし", {{"私", 3100, 2700}, {"わたし", 5000, 4500}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("watadgi");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segments;
  // Simulate Mozc splitting "わただぎ" into 3 segments: "わ" / "ただ" / "ぎ".
  auto add_seg = [&](absl::string_view k, int32_t cost) {
    Segment* s = segments.add_segment();
    s->set_key(k);
    Candidate* c = s->add_candidate();
    c->key = std::string(k);
    c->value = std::string(k);
    c->cost = cost;
    c->wcost = cost;
  };
  add_seg("わ", 5000);
  add_seg("ただ", 5500);
  add_seg("ぎ", 11000);  // triggers Stage 1 high wcost (>= 10000)

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = false;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));

  ASSERT_EQ(segments.conversion_segments_size(), 3);
  const Segment& head = segments.conversion_segment(0);
  ASSERT_GE(head.candidates_size(), 2);
  // Non-structural (pure hiragana) Stage 1 keeps original Top-1 ("わ") and
  // places the correction suggestion at index 1 (Top-2), at most 2 candidates.
  EXPECT_EQ(head.candidate(0).value, "わ");
  EXPECT_EQ(head.candidate(0).effective_converted_segment_count(), 1);
  EXPECT_EQ(head.candidate(1).value, "私");
  EXPECT_EQ(head.candidate(1).key, "わたし");
  EXPECT_EQ(head.candidate(1).converted_segment_count, 3);
  EXPECT_TRUE((head.candidate(1).attributes & Attribute::TYPING_CORRECTION) !=
              0);
  EXPECT_TRUE((head.candidate(1).attributes & Attribute::NO_HISTORY_LEARNING) !=
              0);
  EXPECT_TRUE((head.candidate(1).attributes & Attribute::NO_SUGGEST_LEARNING) !=
              0);
  EXPECT_TRUE(absl::StrContains(head.candidate(1).description, "補正: わたし"));
  EXPECT_LE(head.candidates_size(), 3);
}

TEST_F(TypoCorrectorTest, CodingProfileSkipsEnglishFallbackAndStage2Context) {
  StubDictionary dict;
  dict.AddEntry("めぐる", 3000);
  StubImmutableConverter imm;
  imm.RegisterReading("めぐる", {{"巡る", 3000, 2600}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("merge");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segments;
  Segment* seg = segments.add_segment();
  seg->set_key("めrげ");
  Candidate* eng = seg->add_candidate();
  eng->key = "めrげ";
  eng->value = "merge";
  eng->cost = 6000;
  eng->wcost = 5000;
  eng->attributes = Attribute::ENGLISH | Attribute::DISABLE_RESCORING;

  GruPenaltyConfig coding_cfg;
  coding_cfg.enable_typo_context_detection = false;
  EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
      req, coding_cfg, coding_cfg.gru_score_weight, "coding", nullptr, nullptr,
      &segments));
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "merge");
}

TEST_F(TypoCorrectorTest, RejectionAndRevertSuppressSubsequentSuggestions) {
  StubDictionary dict;
  dict.AddEntry("てすと", 3200);
  StubImmutableConverter imm;
  imm.RegisterReading("てすと", {{"テスト", 3500, 3000}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("testo");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  auto build_segments = []() {
    Segments s;
    Segment* seg = s.add_segment();
    seg->set_key("てsと");
    Candidate* c = seg->add_candidate();
    c->key = "てsと";
    c->value = "てsと";
    c->cost = 20000;
    c->wcost = 20000;
    return s;
  };

  GruPenaltyConfig cfg;
  // 1. Apply correction, then simulate user rejecting it by selecting "てsと".
  Segments segs1 = build_segments();
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs1));
  ASSERT_EQ(segs1.conversion_segment(0).candidate(0).value, "テスト");

  Segment* mseg = segs1.mutable_conversion_segment(0);
  mseg->move_candidate(static_cast<int>(mseg->candidates_size() - 1), 0);
  mseg->set_segment_type(Segment::FIXED_VALUE);
  ASSERT_EQ(mseg->candidate(0).value, "てsと");
  corrector.OnFinish(segs1);
  EXPECT_TRUE(corrector.suppression_cache().IsSuppressed("てsと", "てすと"));

  // Next time same input appears, suppressed correction is not re-suggested.
  Segments segs2 = build_segments();
  EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs2));

  // 2. Clear and test Revert rollback suppression.
  corrector.ClearSessionState();
  Segments segs3 = build_segments();
  segs3.set_revert_id(777);
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs3));
  segs3.mutable_conversion_segment(0)->set_segment_type(Segment::FIXED_VALUE);
  corrector.OnFinish(segs3);
  EXPECT_FALSE(corrector.suppression_cache().IsSuppressed("てsと", "てすと"));
  corrector.OnRevert(segs3);
  EXPECT_TRUE(corrector.suppression_cache().IsSuppressed("てsと", "てすと"));
}

TEST_F(TypoCorrectorTest,
       GruAndZenzaiIntegrationRefinesUnderCorrectedReadingAndProtectsNgram) {
  auto imm = std::make_unique<StubImmutableConverter>();
  imm->RegisterReading("てすと", {{"てすと", 3500, 3000}, {"テスト", 3600, 3100}});

  GruRewriter gru(imm.get());
  auto dict = std::make_unique<StubDictionary>();
  dict->AddEntry("てすと", 3000);
  gru.set_dictionary(dict.get());

  auto fake_engine = std::make_unique<FakeZenzaiEngine>();
  fake_engine->scores[{"てすと", "てすと"}] = -4.0f;
  fake_engine->scores[{"てすと", "テスト"}] = -0.5f;  // Zenzai prefers "テスト"
  FakeZenzaiEngine* engine_ptr = fake_engine.get();

  ZenzaiRewriter zenzai(imm.get(), &gru, std::move(fake_engine));

  composer::Composer comp = BuildComposerWithAscii("testo");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(opts)
          .Build();

  Segments segments;
  Segment* seg = segments.add_segment();
  seg->set_key("てsと");
  Candidate* orig = seg->add_candidate();
  orig->key = "てsと";
  orig->value = "てsと";
  orig->cost = 20000;
  orig->wcost = 20000;

  gru.Rewrite(req, &segments);
  ASSERT_GE(seg->candidates_size(), 2);
  EXPECT_TRUE((seg->candidate(0).attributes & Attribute::TYPING_CORRECTION) != 0);
  EXPECT_EQ(seg->candidate(0).key, "てすと");

  // ZenzaiRewriter Stage C2 must evaluate candidates using the corrected reading
  // "てすと" (NEVER broken "てsと") and promote "テスト" to index 0.
  zenzai.Rewrite(req, &segments);
  ASSERT_FALSE(engine_ptr->score_requests.empty());
  EXPECT_EQ(engine_ptr->score_requests.front().prompt.reading_hiragana,
            "てすと");
  EXPECT_EQ(seg->candidate(0).value, "テスト");

  // Finish must train PersonalNgramModel under corrected reading "テスト"
  // (katakana of "てすと"), NOT broken "てsと".
  seg->set_segment_type(Segment::FIXED_VALUE);
  segments.set_revert_id(123);
  gru.Finish(req, segments);
  zenzai.Finish(req, segments);

  const uint64_t corrected_hash =
      zenzai::PersonalNgramModel::ComputeReadingHash("テスト");
  const uint64_t broken_hash = zenzai::PersonalNgramModel::ComputeReadingHash(
      zenzai::ReadingToKatakana("てsと"));
  EXPECT_GT(zenzai.personal_ngram().EntryCount(), 0);
  // Train token check: personal_ngram should contain entries with corrected_hash
  // (verified by reading_only logit bias under corrected vs broken reading_hash).
  const auto tokens = engine_ptr->Tokenize("テスト", false, false);
  ASSERT_GE(tokens.size(), 2);
  const int32_t prev1 = tokens[0];
  const int32_t target = tokens[1];
  ASSERT_GE(prev1, 0);
  ASSERT_GE(target, 0);
  std::vector<float> logits_corrected(target + 1, 0.0f);
  std::vector<float> logits_broken(target + 1, 0.0f);
  zenzai.personal_ngram().ApplyLogitBias(
      -1, prev1, corrected_hash, logits_corrected.data(),
      static_cast<int32_t>(logits_corrected.size()), 1.0f,
      /*reading_only=*/true);
  zenzai.personal_ngram().ApplyLogitBias(
      -1, prev1, broken_hash, logits_broken.data(),
      static_cast<int32_t>(logits_broken.size()), 1.0f,
      /*reading_only=*/true);
  EXPECT_GT(logits_corrected[target], 0.0f);
  EXPECT_FLOAT_EQ(logits_broken[target], 0.0f);
}

TEST_F(TypoCorrectorTest, DoesNotSwallowTrailingMultiMorphemeKanjiBunsetsu) {
  StubDictionary dict;
  dict.AddEntry("てんき", 2800);
  dict.AddEntry("は", 2500);
  StubImmutableConverter imm;
  imm.RegisterReading("てんきは", {{"天気は", 4800, 3200}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("tnkihaharedesuga");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segments;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wcost,
                     int32_t cost) {
    Segment* s = segments.add_segment();
    s->set_key(k);
    Candidate* c = s->add_candidate();
    c->key = std::string(k);
    c->value = std::string(v);
    c->cost = cost;
    c->wcost = wcost;
  };
  add_seg("tん", "tん", 38255, 42185);
  add_seg("きは", "きは", 2853, 7058);
  // Multi-morpheme valid Kanji bunsetsu with high summed wcost (>= 7500).
  add_seg("はれですが", "晴れですが", 8711, 9635);

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = false;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));

  const Segment& head = segments.conversion_segment(0);
  ASSERT_GE(head.candidates_size(), 2);
  EXPECT_EQ(head.candidate(0).value, "天気は");
  EXPECT_EQ(head.candidate(0).key, "てんきは");
  EXPECT_EQ(head.candidate(0).converted_segment_count, 2);
  EXPECT_EQ(segments.conversion_segment(2).candidate(0).value, "晴れですが");
}

TEST_F(TypoCorrectorTest, RightShrinkFallbackRecoversWhenExpandedWindowEmpty) {
  StubDictionary dict;
  dict.AddEntry("てんき", 2800);
  dict.AddEntry("は", 2500);
  StubImmutableConverter imm;
  imm.RegisterReading("てんきは", {{"天気は", 4800, 3200}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("tnkihakamo");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segments;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wcost,
                     int32_t cost) {
    Segment* s = segments.add_segment();
    s->set_key(k);
    Candidate* c = s->add_candidate();
    c->key = std::string(k);
    c->value = std::string(v);
    c->cost = cost;
    c->wcost = wcost;
  };
  add_seg("tん", "tん", 38255, 42185);
  add_seg("きは", "きは", 2853, 7058);
  // Short non-Kanji trailing segment gets joined initially ("tんきはかも"),
  // which has no dictionary match; right-shrink must recover [0, 2).
  add_seg("かも", "かも", 4500, 6500);

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = false;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));

  const Segment& head = segments.conversion_segment(0);
  ASSERT_GE(head.candidates_size(), 2);
  EXPECT_EQ(head.candidate(0).value, "天気は");
  EXPECT_EQ(head.candidate(0).key, "てんきは");
  EXPECT_EQ(head.candidate(0).converted_segment_count, 2);
}

TEST_F(TypoCorrectorTest,
       LiveConversionCorrectionRespectsFrontierAndAppliesWhenClosed) {
  StubDictionary dict;
  dict.AddEntry("きょう", 2000);
  dict.AddEntry("の", 1500);
  dict.AddEntry("てんき", 2800);
  dict.AddEntry("は", 2500);
  dict.AddEntry("てん", 2900);
  StubImmutableConverter imm;
  imm.RegisterReading("てんきは", {{"天気は", 4800, 3200}});
  imm.RegisterReading("きょうのてんきは", {{"今日の天気は", 5000, 3400}});
  imm.RegisterReading("きょうのてん", {{"今日の点", 5200, 3600}});
  TypoCorrector corrector(&dict, &imm);

  auto add_seg = [](Segments* segments, absl::string_view k,
                    absl::string_view v, int32_t wcost, int32_t cost) {
    Segment* s = segments->add_segment();
    s->set_key(k);
    Candidate* c = s->add_candidate();
    c->key = std::string(k);
    c->value = std::string(v);
    c->cost = cost;
    c->wcost = wcost;
  };

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  // Avoid wall-clock budget flakes on slow -c dbg CI runners.
  cfg.typo_live_budget_ms = 100;

  // Case 1: Mid-typing incomplete frontier "きょうの | tん" with pending 'k'
  // in composer must NOT prematurely flash "今日の点".
  {
    composer::Composer comp = BuildComposerWithAscii("kyounotnk");
    ConversionOptions opts;
    opts.request_type = ConversionRequest::CONVERSION;
    opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest req = ConversionRequestBuilder()
                                      .SetComposerData(comp.CreateComposerData())
                                      .SetOptions(opts)
                                      .Build();
    Segments segments;
    add_seg(&segments, "きょうの", "今日の", 901, 5755);
    add_seg(&segments, "tん", "tん", 38255, 42185);
    EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
        req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segments));
    EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "tん");
  }

  // Case 2: Once "きは" is completed, live conversion fixes it to "今日の天気は".
  {
    composer::Composer comp = BuildComposerWithAscii("kyounotnkihaharedesuga");
    ConversionOptions opts;
    opts.request_type = ConversionRequest::CONVERSION;
    opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest req = ConversionRequestBuilder()
                                      .SetComposerData(comp.CreateComposerData())
                                      .SetOptions(opts)
                                      .Build();
    Segments segments;
    add_seg(&segments, "きょうの", "今日の", 901, 5755);
    add_seg(&segments, "tん", "tん", 38255, 42185);
    add_seg(&segments, "きは", "きは", 2853, 7058);
    add_seg(&segments, "はれですが", "晴れですが", 8711, 9635);
    ASSERT_TRUE(corrector.ApplyLiveConversionCorrections(
        req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segments));
    const Segment& head = segments.conversion_segment(0);
    ASSERT_GE(head.candidates_size(), 2);
    EXPECT_EQ(head.candidate(0).value, "今日の天気は");
    EXPECT_EQ(head.candidate(0).key, "きょうのてんきは");
    EXPECT_EQ(head.candidate(0).converted_segment_count, 3);
    EXPECT_TRUE((head.candidate(0).attributes & Attribute::TYPING_CORRECTION) !=
                0);
  }
}

TEST_F(TypoCorrectorTest, MultiSegmentRejectionSuppressionTracksOriginalSpanKey) {
  StubDictionary dict;
  dict.AddEntry("きょう", 2000);
  dict.AddEntry("の", 1500);
  dict.AddEntry("てんき", 2800);
  dict.AddEntry("は", 2500);
  StubImmutableConverter imm;
  imm.RegisterReading("てんきは", {{"天気は", 4800, 3200}});
  imm.RegisterReading("きょうのてんきは", {{"今日の天気は", 5000, 3400}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("kyounotnkiha");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  auto build_segments = []() {
    Segments s;
    auto add = [&](absl::string_view k, absl::string_view v, int32_t wc,
                   int32_t c) {
      Segment* seg = s.add_segment();
      seg->set_key(k);
      Candidate* cand = seg->add_candidate();
      cand->key = std::string(k);
      cand->value = std::string(v);
      cand->wcost = wc;
      cand->cost = c;
    };
    add("きょうの", "今日の", 901, 5755);
    add("tん", "tん", 38255, 42185);
    add("きは", "きは", 2853, 7058);
    return s;
  };

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = false;
  Segments segs1 = build_segments();
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs1));
  Segment* head = segs1.mutable_conversion_segment(0);
  ASSERT_EQ(head->candidate(0).value, "今日の天気は");
  ASSERT_GE(head->candidates_size(), 2);

  // User rejects the 3-segment TYPING_CORRECTION by moving the original
  // "今日の" candidate to index 0 and committing.
  int orig_idx = -1;
  for (size_t ci = 0; ci < head->candidates_size(); ++ci) {
    if ((head->candidate(ci).attributes & Attribute::TYPING_CORRECTION) == 0 &&
        head->candidate(ci).value == "今日の") {
      orig_idx = static_cast<int>(ci);
      break;
    }
  }
  ASSERT_GT(orig_idx, 0);
  head->move_candidate(orig_idx, 0);
  head->set_segment_type(Segment::FIXED_VALUE);
  corrector.OnFinish(segs1);

  EXPECT_TRUE(corrector.suppression_cache().IsSuppressed(
      "きょうのtんきは", "きょうのてんきは"));
}

TEST_F(TypoCorrectorTest,
       DoesNotRewriteParticleOrBoundaryDropOnValidHiragana) {
  StubDictionary dict;
  dict.AddEntry("へんかんが", 2000);
  dict.AddEntry("へんかんは", 2200);
  dict.AddEntry("おんの", 1800);
  dict.AddEntry("おんに", 2100);
  dict.AddEntry("がおんの", 8000);
  dict.AddEntry("がんの", 4900);

  StubImmutableConverter imm;
  // Simulate local baseline matching (same segment without right boundary) AND
  // tempting lower-cost particle swaps / leading-particle vowel drops.
  imm.RegisterReading("へんかんが", {{"変換が", 7200, 1823}});
  imm.RegisterReading("へんかんは", {{"変換は", 7605, 2078}});
  imm.RegisterReading("おんの", {{"音の", 6500, 1725}, {"オンの", 7000, 5861}});
  imm.RegisterReading("おんに", {{"音に", 6607, 2005}});
  imm.RegisterReading("がおんの", {{"ガオンの", 13065, 8431}});
  imm.RegisterReading("がんの", {{"がんの", 6048, 4982}});

  TypoCorrector corrector(&dict, &imm);
  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = true;

  // Case 1: Particle swap ("へんかんが" -> "へんかんは") and ("おんの" -> "おんに")
  // must NOT fire even with inflated full-sentence cost in `segments`.
  {
    composer::Composer comp = BuildComposerWithAscii("raibuhenkangaonno");
    const ConversionRequest req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .Build();
    Segments segments;
    auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wc,
                       int32_t c) {
      Segment* seg = segments.add_segment();
      seg->set_key(k);
      Candidate* cand = seg->add_candidate();
      cand->key = std::string(k);
      cand->value = std::string(v);
      cand->wcost = wc;
      cand->cost = c;
    };
    add_seg("らいぶ", "ライブ", 3502, 10269);
    add_seg("へんかんが", "変換が", 1823, 12290);
    add_seg("おんの", "オンの", 5861, 10432);
    EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
        req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segments));
    EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "変換が");
    EXPECT_EQ(segments.conversion_segment(2).candidate(0).value, "オンの");
  }

  // Case 2: Leading particle + vowel drop ("がおんの" -> "がんの") must be
  // blocked even if `がおんの` has high wcost=8431.
  {
    composer::Composer comp = BuildComposerWithAscii("gaonnno");
    const ConversionRequest req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .Build();
    Segments segments;
    Segment* seg = segments.add_segment();
    seg->set_key("がおんの");
    Candidate* cand = seg->add_candidate();
    cand->key = "がおんの";
    cand->value = "ガオンの";
    cand->wcost = 8431;
    cand->cost = 13065;
    EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
        req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segments));
    EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "ガオンの");
  }
}

TEST_F(TypoCorrectorTest,
       LiveConversionSkipsModerateHiraganaAndPreservesValidKatakanaStem) {
  StubDictionary dict;
  dict.AddEntry("おん", 3800);
  dict.AddEntry("おのとくに", 5200);
  dict.AddEntry("おときに", 6500);
  StubImmutableConverter imm;
  imm.RegisterReading("おん", {{"オン", 6801, 4473}});
  imm.RegisterReading("おときに", {{"おトキに", 10001, 8676}});
  imm.RegisterReading("おのとくに", {{"小野特に", 10753, 5334}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("onnotokini");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
  const ConversionRequest req = ConversionRequestBuilder()
                                    .SetComposerData(comp.CreateComposerData())
                                    .SetOptions(opts)
                                    .Build();

  Segments segments;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wc,
                     int32_t c) {
    Segment* seg = segments.add_segment();
    seg->set_key(k);
    Candidate* cand = seg->add_candidate();
    cand->key = std::string(k);
    cand->value = std::string(v);
    cand->wcost = wc;
    cand->cost = c;
  };
  add_seg("おん", "オン", 4473, 6801);
  add_seg("おときに", "おトキに", 8676, 10001);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = true;
  cfg.enable_typo_context_detection = true;
  EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));
  EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "オン");
  EXPECT_EQ(segments.conversion_segment(1).candidate(0).value, "おトキに");
}

TEST_F(TypoCorrectorTest,
       LiveConversionStemMergeRecoversOrphanedSingleKanaBeforeAscii) {
  StubDictionary dict;
  dict.AddEntry("てすとです", 3500);
  dict.AddEntry("しょです", 4500);
  StubImmutableConverter imm;
  imm.RegisterReading("しょです", {{"所です", 7870, 5266}});
  imm.RegisterReading("てすとです", {{"テストです", 6200, 4200}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("korehatestodesu");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
  const ConversionRequest req = ConversionRequestBuilder()
                                    .SetComposerData(comp.CreateComposerData())
                                    .SetOptions(opts)
                                    .Build();

  Segments segments;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wc,
                     int32_t c) {
    Segment* seg = segments.add_segment();
    seg->set_key(k);
    Candidate* cand = seg->add_candidate();
    cand->key = std::string(k);
    cand->value = std::string(v);
    cand->wcost = wc;
    cand->cost = c;
  };
  add_seg("これは", "これは", 1269, 8245);
  add_seg("て", "手", 8, 6328);
  add_seg("sとです", "sとです", 40379, 42740);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  // Avoid wall-clock budget flakes on slow -c dbg CI runners.
  cfg.typo_live_budget_ms = 100;
  ASSERT_TRUE(corrector.ApplyLiveConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segments));
  const Segment& head = segments.conversion_segment(1);
  ASSERT_GE(head.candidates_size(), 2);
  EXPECT_EQ(head.candidate(0).value, "テストです");
  EXPECT_EQ(head.candidate(0).key, "てすとです");
  EXPECT_EQ(head.candidate(0).converted_segment_count, 2);
}

TEST_F(TypoCorrectorTest,
       LiveAndFrozenPrefixModesStrictlySkipPureHiraganaHighCost) {
  StubDictionary dict;
  dict.AddEntry("わたし", 2800);
  StubImmutableConverter imm;
  imm.RegisterReading("わたし", {{"私", 3100, 2700}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp = BuildComposerWithAscii("watadgidesu");
  Segments segments;
  auto add_seg = [&](absl::string_view k, int32_t wc, int32_t c) {
    Segment* s = segments.add_segment();
    s->set_key(k);
    Candidate* cand = s->add_candidate();
    cand->key = std::string(k);
    cand->value = std::string(k);
    cand->wcost = wc;
    cand->cost = c;
  };
  add_seg("わただぎ", 15000, 18000);
  add_seg("です", 1200, 3000);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = true;
  cfg.enable_typo_context_detection = true;
  cfg.typo_trigger_viterbi_cost = 11000;

  // 1. Live PREDICTION_KEY must NOT rewrite pure-hiragana segments even when
  // wcost far exceeds typo_trigger_viterbi_cost.
  {
    ConversionOptions opts;
    opts.request_type = ConversionRequest::CONVERSION;
    opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest live_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(opts)
            .Build();
    EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
        live_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segments));
  }

  // 2. Prefix-freeze re-conversion uses CONVERSION_KEY with
  // `force_live_typo_mode = true` and must ALSO stay strictly structural-only.
  {
    ConversionOptions opts;
    opts.request_type = ConversionRequest::CONVERSION;
    opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    opts.force_live_typo_mode = true;
    const ConversionRequest freeze_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(opts)
            .Build();
    GruRewriter gru(&imm);
    gru.set_dictionary(&dict);
    EXPECT_FALSE(gru.Rewrite(freeze_req, &segments));
    EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, "わただぎ");
  }
}

TEST_F(TypoCorrectorTest,
       NonStructuralStage1PlacesCandidateAtTop2AndZenzaiPreservesTop1) {
  StubDictionary dict;
  dict.AddEntry("わたし", 2800);
  StubImmutableConverter imm;
  imm.RegisterReading("わたし", {{"私", 3100, 2700}, {"ワタシ", 3200, 2800}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("watazi");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(opts)
          .Build();

  // Stage 2 / Stage 1 pure hiragana suggestion on "わたじ" (wcost=12000).
  Segments segs;
  Segment* seg = segs.add_segment();
  seg->set_key("わたじ");
  Candidate* c0 = seg->add_candidate();
  c0->key = "わたじ";
  c0->value = "渡じ";
  c0->wcost = 12000;
  c0->cost = 14000;
  Candidate* c1 = seg->add_candidate();
  c1->key = "わたじ";
  c1->value = "綿路";
  c1->wcost = 12200;
  c1->cost = 14200;

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = false;
  cfg.typo_trigger_viterbi_cost = 11000;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));

  // Original candidate must stay at Top-1 (index 0); typo fix sits at index 1.
  ASSERT_GE(seg->candidates_size(), 3);
  EXPECT_EQ(seg->candidate(0).value, "渡じ");
  EXPECT_EQ((seg->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);
  EXPECT_EQ(seg->candidate(1).value, "私");
  EXPECT_NE((seg->candidate(1).attributes & Attribute::TYPING_CORRECTION), 0);

  // Zenzai reranks only original candidates ("綿路" -> Top-1), pinning
  // non-structural TYPING_CORRECTION right underneath at Top-2.
  auto fake_engine = std::make_unique<FakeZenzaiEngine>();
  fake_engine->scores[{"わたじ", "渡じ"}] = -4.0f;
  fake_engine->scores[{"わたじ", "綿路"}] = -0.5f;
  GruRewriter gru(&imm);
  gru.set_dictionary(&dict);
  ZenzaiRewriter zenzai(&imm, &gru, std::move(fake_engine));
  zenzai.Rewrite(req, &segs);
  EXPECT_EQ(seg->candidate(0).value, "綿路");
  EXPECT_EQ(seg->candidate(1).value, "私");
}

TEST_F(TypoCorrectorTest,
       NormalStage2DoesNotSwallowHealthyTwoCharFollowingSegment) {
  StubDictionary dict;
  dict.AddEntry("さいき", 3500);
  dict.AddEntry("さいこがた", 2000);
  dict.AddEntry("がた", 500);
  StubImmutableConverter imm;
  imm.RegisterReading("さいき", {{"再起", 5530, 5530}});
  imm.RegisterReading("がた", {{"型", 493, 493}});
  imm.RegisterReading("さいこがた", {{"最小型", 4227, 4227}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("saikigata");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segs;
  Segment* s0 = segs.add_segment();
  s0->set_key("さいき");
  Candidate* c0 = s0->add_candidate();
  c0->key = "さいき";
  c0->value = "再起";
  c0->wcost = 5530;
  c0->cost = 14000;
  Segment* s1 = segs.add_segment();
  s1->set_key("がた");
  Candidate* c1 = s1->add_candidate();
  c1->key = "がた";
  c1->value = "型";
  c1->wcost = 493;
  c1->cost = 7292;

  GruPenaltyConfig cfg;
  cfg.enable_typo_context_detection = true;
  cfg.typo_trigger_viterbi_cost = 11000;
  EXPECT_FALSE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));
  EXPECT_EQ(s0->candidate(0).value, "再起");
  EXPECT_EQ(s1->candidate(0).value, "型");
}

TEST_F(TypoCorrectorTest,
       LiveConversionFinishRecordsSuppressionInTypoCorrector) {
  // Avoid wall-clock budget flakes on slow -c dbg CI runners (default is 5ms).
  const std::filesystem::path temp_config =
      std::filesystem::path(::testing::TempDir()) /
      "typo_live_suppression_test.ini";
  {
    std::ofstream ofs(temp_config);
    ASSERT_TRUE(ofs.is_open());
    ofs << "typo_live_budget_ms = 100\n";
  }
  absl::SetFlag(&FLAGS_gru_config_path, temp_config.string());

  auto imm = std::make_unique<StubImmutableConverter>();
  imm->RegisterReading("てすと", {{"テスト", 3500, 3000}});
  GruRewriter gru(imm.get());
  auto dict = std::make_unique<StubDictionary>();
  dict->AddEntry("てすと", 3000);
  gru.set_dictionary(dict.get());

  composer::Composer comp = BuildComposerWithAscii("testo");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(opts)
          .Build();

  Segments segs;
  Segment* seg = segs.add_segment();
  seg->set_key("てsと");
  Candidate* orig = seg->add_candidate();
  orig->key = "てsと";
  orig->value = "てsと";
  orig->wcost = 20000;
  orig->cost = 20000;

  ASSERT_TRUE(gru.Rewrite(req, &segs));
  ASSERT_GE(seg->candidates_size(), 2);
  ASSERT_EQ(seg->candidate(0).value, "テスト");

  // User rejects and commits "てsと" during live conversion -> must suppress.
  seg->move_candidate(static_cast<int>(seg->candidates_size() - 1), 0);
  seg->set_segment_type(Segment::FIXED_VALUE);
  gru.Finish(req, segs);

  Segments segs2;
  Segment* seg2 = segs2.add_segment();
  seg2->set_key("てsと");
  Candidate* orig2 = seg2->add_candidate();
  orig2->key = "てsと";
  orig2->value = "てsと";
  orig2->wcost = 20000;
  orig2->cost = 20000;
  EXPECT_FALSE(gru.Rewrite(req, &segs2));

  std::error_code ec;
  std::filesystem::remove(temp_config, ec);
}

TEST_F(TypoCorrectorTest,
       MultiWidthSearchMergesFragmentedStructuralTypoAndMixesAltSpan) {
  StubDictionary dict;
  dict.AddEntry("す", 3000);
  dict.AddEntry("すと", 3200);
  dict.AddEntry("てすと", 1800);
  dict.AddEntry("てすとを", 2100);

  StubImmutableConverter imm;
  // Narrow fragmented candidate ("s" -> "す") vs full merged word ("てsと" -> "テスト")
  // vs wider phrase ("てsとを" -> "テストを").
  imm.RegisterReading("す", {{"す", 5800, 3500}});
  imm.RegisterReading("すと", {{"スト", 6200, 3800}});
  imm.RegisterReading("てすと", {{"テスト", 3200, 2200}});
  imm.RegisterReading("てすとを", {{"テストを", 5600, 3000}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("testowo");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segs;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wc,
                     int32_t c) {
    Segment* seg = segs.add_segment();
    seg->set_key(k);
    Candidate* cand = seg->add_candidate();
    cand->key = std::string(k);
    cand->value = std::string(v);
    cand->wcost = wc;
    cand->cost = c;
  };
  // Healthy low-cost left segment "て" (wcost=1800) would previously block
  // left merging, leaving "s" fragmented.
  add_seg("て", "手", 1800, 3800);
  add_seg("s", "s", 24000, 26000);
  add_seg("と", "と", 1500, 3500);
  add_seg("を", "を", 1200, 2800);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  cfg.typo_suggest_margin = 1500.0;
  cfg.typo_edit_cost_weight = 2400.0;

  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));

  // Best merged span absorbs both the low-cost left "て" and right "とを"
  // ("てsとを" -> "テストを", span=4).
  const Segment& head = segs.conversion_segment(0);
  ASSERT_GE(head.candidates_size(), 3);
  EXPECT_EQ(head.candidate(0).value, "テストを");
  EXPECT_EQ(head.candidate(0).converted_segment_count, 4);
  EXPECT_NE((head.candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);

  // Alternative narrower span ("てsと" -> "テスト", span=3) sharing win_start=0
  // should also be mixed into the candidate list.
  bool found_alt_span = false;
  for (size_t ci = 1; ci < head.candidates_size(); ++ci) {
    const auto& c = head.candidate(ci);
    if (c.value == "テスト" && c.converted_segment_count == 3 &&
        (c.attributes & Attribute::TYPING_CORRECTION) != 0) {
      found_alt_span = true;
      break;
    }
  }
  EXPECT_TRUE(found_alt_span);
}

TEST_F(TypoCorrectorTest,
       StructuralNormalConversionOffersMultipleReadingsUnderStrictIniMargin) {
  StubDictionary dict;
  dict.AddEntry("てんき", 1800);
  dict.AddEntry("たんき", 2200);
  dict.AddEntry("とんき", 2600);
  dict.AddEntry("つんき", 3000);

  StubImmutableConverter imm;
  imm.RegisterReading("てんき", {{"天気", 3600, 2200}, {"転機", 4100, 2600}});
  imm.RegisterReading("たんき", {{"短期", 4200, 2500}, {"単騎", 4600, 2800}});
  imm.RegisterReading("とんき", {{"頓機", 4800, 3100}});
  imm.RegisterReading("つんき", {{"つんき", 5100, 3300}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("tnki");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segs;
  Segment* seg = segs.add_segment();
  seg->set_key("tんき");
  Candidate* orig = seg->add_candidate();
  orig->key = "tんき";
  orig->value = "tんき";
  orig->wcost = 18000;
  orig->cost = 20000;

  // Mimic user's existing strict INI parameters.
  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  cfg.typo_suggest_margin = 1500.0;
  cfg.typo_edit_cost_weight = 2400.0;
  cfg.typo_max_viterbi_candidates_conv = 8;

  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));

  absl::flat_hash_set<std::string> typo_readings;
  size_t typo_cand_count = 0;
  for (size_t ci = 0; ci < seg->candidates_size(); ++ci) {
    const auto& c = seg->candidate(ci);
    if ((c.attributes & Attribute::TYPING_CORRECTION) != 0) {
      ++typo_cand_count;
      typo_readings.insert(c.key);
    }
  }
  EXPECT_GE(typo_readings.size(), 4);
  EXPECT_GE(typo_cand_count, 5);
}

TEST_F(TypoCorrectorTest,
       ManualSegmentResizeRespectsFixedBoundaryWithoutAutoMerging) {
  StubDictionary dict;
  dict.AddEntry("てすと", 1800);
  dict.AddEntry("てすとを", 1600);

  StubImmutableConverter imm;
  imm.RegisterReading("てすと", {{"テスト", 3200, 2200}});
  imm.RegisterReading("てすとを", {{"テストを", 3000, 2000}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("testowo");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.is_manual_segment_resize = true;
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(opts)
          .Build();

  Segments segs;
  Segment* s0 = segs.add_segment();
  s0->set_key("てsと");
  s0->set_segment_type(Segment::FIXED_BOUNDARY);
  Candidate* c0 = s0->add_candidate();
  c0->key = "てsと";
  c0->value = "てsと";
  c0->wcost = 24000;
  c0->cost = 26000;

  Segment* s1 = segs.add_segment();
  s1->set_key("を");
  s1->set_segment_type(Segment::FREE);
  Candidate* c1 = s1->add_candidate();
  c1->key = "を";
  c1->value = "を";
  c1->wcost = 1200;
  c1->cost = 2800;

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));

  // Manual resize boundary must remain span=1 ("テスト"), never re-absorbing
  // the following segment "を".
  EXPECT_EQ(s0->candidate(0).value, "テスト");
  EXPECT_EQ(s0->candidate(0).effective_converted_segment_count(), 1);
  for (size_t ci = 0; ci < s0->candidates_size(); ++ci) {
    EXPECT_EQ(s0->candidate(ci).effective_converted_segment_count(), 1);
  }
}

TEST_F(TypoCorrectorTest,
       SubsequentLeftMergeNeverOverlapsPreviousMultiSegmentSpan) {
  StubDictionary dict;
  dict.AddEntry("てんき", 1800);
  dict.AddEntry("きてすと", 1500);
  dict.AddEntry("てすと", 1800);

  StubImmutableConverter imm;
  imm.RegisterReading("てんき", {{"天気", 3200, 2200}});
  imm.RegisterReading("きてすと", {{"来てスト", 2800, 2000}});
  imm.RegisterReading("てすと", {{"テスト", 3300, 2300}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("tnkitesto");
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();

  Segments segs;
  auto add_seg = [&](absl::string_view k, absl::string_view v, int32_t wc,
                     int32_t c) {
    Segment* seg = segs.add_segment();
    seg->set_key(k);
    Candidate* cand = seg->add_candidate();
    cand->key = std::string(k);
    cand->value = std::string(v);
    cand->wcost = wc;
    cand->cost = c;
  };
  // seg[0..2) forms "天気" (span=2). seg[1] ("き") is covered by seg[0]'s span
  // and must NOT be left-merged by seg[2] ("てsと").
  add_seg("tん", "tん", 24000, 26000);
  add_seg("き", "き", 3000, 5000);
  add_seg("てsと", "てsと", 24000, 26000);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));

  EXPECT_EQ(segs.conversion_segment(0).candidate(0).value, "天気");
  EXPECT_EQ(segs.conversion_segment(0)
                .candidate(0)
                .effective_converted_segment_count(),
            2);
  // Covered inner seg[1] must NOT receive any TYPING_CORRECTION candidate.
  for (size_t ci = 0; ci < segs.conversion_segment(1).candidates_size(); ++ci) {
    EXPECT_EQ((segs.conversion_segment(1).candidate(ci).attributes &
               Attribute::TYPING_CORRECTION),
              0);
  }
  EXPECT_EQ(segs.conversion_segment(2).candidate(0).value, "テスト");
  EXPECT_EQ(segs.conversion_segment(2)
                .candidate(0)
                .effective_converted_segment_count(),
            1);
}

TEST_F(TypoCorrectorTest, KeyDistanceSupportsPresetsAndCustomRows) {
  // QWERTY includes punctuation keys on the right side (l-; and m-,).
  EXPECT_NEAR(TypoCorrector::KeyDistance('l', ';', "qwerty"), 1.0, 1e-6);
  EXPECT_NEAR(TypoCorrector::KeyDistance('m', ',', "qwerty"), 1.0, 1e-6);
  EXPECT_GT(TypoCorrector::KeyDistance('a', 'o', "qwerty"), 5.0);

  // Dvorak places 'a' and 'o' right next to each other on home row.
  EXPECT_NEAR(TypoCorrector::KeyDistance('a', 'o', "dvorak"), 1.0, 1e-6);
  EXPECT_NEAR(TypoCorrector::KeyDistance('t', 'n', "dvorak"), 1.0, 1e-6);

  // Onishi places 'e','i','a','o' on home row and 'k','t','n','s' on right.
  EXPECT_NEAR(TypoCorrector::KeyDistance('e', 'i', "onishi"), 1.0, 1e-6);
  EXPECT_NEAR(TypoCorrector::KeyDistance('k', 't', "onishi"), 1.0, 1e-6);

  // Custom 3-row layout places 'x' next to 'z' and '1' next to '2'.
  const std::string custom_rows = "12345|zxqwe|asdfg";
  EXPECT_NEAR(TypoCorrector::KeyDistance('z', 'x', "custom", custom_rows), 1.0,
              1e-6);
  EXPECT_NEAR(TypoCorrector::KeyDistance('x', 'q', "custom", custom_rows), 1.0,
              1e-6);
  EXPECT_GT(TypoCorrector::KeyDistance('z', 'e', "custom", custom_rows), 3.0);
}

TEST_F(TypoCorrectorTest,
       CustomRomajiTableAutoDetectsNonAiueoVowelsAndSymbols) {
  // Build a custom Romaji table on top of a QWERTY physical keyboard where
  // vowels are mapped to right-hand home keys: j=あ, k=い, l=う, ;=え, '=お
  // and consonants use disjoint keys including symbols ',' (ma-row),
  // '.' (da-row), '/' (ba-row), with 'q' as a custom yoon modifier
  // (c q j -> きゃ). Note that 'm' is intentionally unused in the table to
  // verify physical-neighbor substitution from an unused key ('m' -> ',').
  auto custom_table = std::make_shared<composer::Table>();
  custom_table->AddRule("j", "あ", "");
  custom_table->AddRule("k", "い", "");
  custom_table->AddRule("l", "う", "");
  custom_table->AddRule(";", "え", "");
  custom_table->AddRule("'", "お", "");
  custom_table->AddRule("tj", "た", "");
  custom_table->AddRule("tk", "ち", "");
  custom_table->AddRule("tl", "つ", "");
  custom_table->AddRule("t;", "て", "");
  custom_table->AddRule("t'", "と", "");
  custom_table->AddRule("sj", "さ", "");
  custom_table->AddRule("sk", "し", "");
  custom_table->AddRule("sl", "す", "");
  custom_table->AddRule("s;", "せ", "");
  custom_table->AddRule("s'", "そ", "");
  custom_table->AddRule("cj", "か", "");
  custom_table->AddRule("ck", "き", "");
  custom_table->AddRule("cl", "く", "");
  custom_table->AddRule("c;", "け", "");
  custom_table->AddRule("c'", "こ", "");
  custom_table->AddRule("cqj", "きゃ", "");
  custom_table->AddRule("cql", "きゅ", "");
  custom_table->AddRule("cq'", "きょ", "");
  custom_table->AddRule("n", "ん", "");
  custom_table->AddRule("nn", "ん", "");
  custom_table->AddRule("nj", "な", "");
  custom_table->AddRule("nk", "に", "");
  custom_table->AddRule(",j", "ま", "");
  custom_table->AddRule(",k", "み", "");
  custom_table->AddRule(",;", "め", "");
  custom_table->AddRule(".j", "だ", "");
  custom_table->AddRule(".;", "で", "");
  custom_table->AddRule("/j", "ば", "");
  custom_table->AddRule("/;", "べ", "");

  // 1) Stuck consonant omission recovery: "tnck" (omitted vowel ';' after 't')
  // must auto-detect ';' as a vowel and recover "てんき" ("t;nck").
  const auto omit_cands = TypoCorrector::GenerateRomajiCandidates(
      "tnck", *custom_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_TRUE(ContainsReading(omit_cands, "てんき"));

  // 2) Auto-detected custom yoon modifier 'q' omission: "c'l" -> "きょう"
  // ("cq'l" = きょう) with 1 edit.
  const auto yoon_cands = TypoCorrector::GenerateRomajiCandidates(
      "c'l", *custom_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_TRUE(ContainsReading(yoon_cands, "きょう"));

  // 3) Long vowel omission at EOI appends kana directly ("う") without
  // assuming ASCII 'u' maps to "う": "c't'" ("こと") -> "ことう".
  const auto lv_cands = TypoCorrector::GenerateRomajiCandidates(
      "c't'", *custom_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_TRUE(ContainsReading(lv_cands, "ことう"));

  // 4) Adjacent physical QWERTY substitution involving symbol key ',':
  // On QWERTY, 'm' is adjacent to ','; mistyping unused key "m" instead of ","
  // in "mjc;" ("mjc;" -> ",jc;" = "まけ") should recover "まけ".
  const auto sym_adj_cands = TypoCorrector::GenerateRomajiCandidates(
      "mjc;", *custom_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_TRUE(ContainsReading(sym_adj_cands, "まけ"));

  // 5) End-to-end conversion with '.' kana key in composer raw must NOT be
  // falsely rejected as a URL/filename and must fix unconverted symbol
  // consonant '.' (".nck" -> ".;nck" = "でんき" -> "電気").
  StubDictionary dict;
  dict.AddEntry("てんき", 1800);
  dict.AddEntry("でんき", 1800);
  StubImmutableConverter imm;
  imm.RegisterReading("てんき", {{"天気", 3200, 2200}});
  imm.RegisterReading("でんき", {{"電気", 3200, 2200}});
  TypoCorrector corrector(&dict, &imm);

  composer::Composer comp(custom_table, commands::Request::default_instance(),
                          config::Config::default_instance());
  for (char ch : absl::string_view(".nck")) {
    commands::KeyEvent ev;
    ev.set_key_code(ch);
    comp.InsertCharacterKeyEvent(ev);
  }
  const ConversionRequest req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .Build();
  Segments segs;
  Segment* s0 = segs.add_segment();
  s0->set_key(".んき");
  Candidate* c0 = s0->add_candidate();
  c0->key = ".んき";
  c0->value = ".んき";
  c0->wcost = 24000;
  c0->cost = 26000;

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  cfg.typo_keyboard_layout = "qwerty";
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr, &segs));
  // Symbol keys (even in custom Romaji tables) must not promote to Top-1;
  // original Top-1 is preserved and "電気" is offered at Top-2.
  ASSERT_GE(s0->candidates_size(), 2);
  EXPECT_EQ(s0->candidate(0).value, ".んき");
  EXPECT_EQ(s0->candidate(1).value, "電気");
  EXPECT_NE((s0->candidate(1).attributes & Attribute::TYPING_CORRECTION), 0);
}

TEST_F(TypoCorrectorTest,
       PhysicalKeyboardLayoutAndManualOverridesControlCandidates) {
  auto default_table = GetDefaultRomajiTable();
  // On standard Romaji table, 'a' and 'o' are far apart on QWERTY (>5 keys),
  // so with allow_vowel_subs=false, "taka" should NOT mutate to "toka" via
  // physical neighbor substitution on QWERTY — whereas on Dvorak ('a' and 'o'
  // are adjacent on the home row), "taka" MUST generate "とか".
  const auto qwerty_cands = TypoCorrector::GenerateRomajiCandidates(
      "taka", *default_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_FALSE(ContainsReading(qwerty_cands, "とか"));

  const auto dvorak_cands = TypoCorrector::GenerateRomajiCandidates(
      "taka", *default_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"dvorak");
  EXPECT_TRUE(ContainsReading(dvorak_cands, "とか"));

  // Custom 3-row physical layout putting 'z' adjacent to 'k':
  // "zaka" -> "かか" on custom layout, but NOT on QWERTY ('z' and 'k' are far).
  const auto qwerty_zk = TypoCorrector::GenerateRomajiCandidates(
      "zaka", *default_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty");
  EXPECT_FALSE(ContainsReading(qwerty_zk, "かか"));

  const auto custom_zk = TypoCorrector::GenerateRomajiCandidates(
      "zaka", *default_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"custom",
      /*custom_keyboard_rows=*/"qwertyuiop|asdfghjzk|xcvbnml");
  EXPECT_TRUE(ContainsReading(custom_zk, "かか"));

  // Manual custom_yoon_keys override: restrict yoon insertion to 'h' only
  // (excluding 'y'), so "sa" -> "しゃ" ("sha") works via 'h' while "kou" ->
  // "きょう" ("kyou") does not fire via 'y'.
  const auto manual_yoon_cands = TypoCorrector::GenerateRomajiCandidates(
      "kou", *default_table, /*max_edits=*/1, /*max_beam=*/64,
      /*allow_leading_uppercase_fold=*/false, /*allow_vowel_subs=*/false,
      /*keyboard_layout=*/"qwerty", /*custom_keyboard_rows=*/"",
      /*custom_vowel_keys=*/"", /*custom_yoon_keys=*/"h");
  EXPECT_FALSE(ContainsReading(manual_yoon_cands, "きょう"));
}

TEST_F(TypoCorrectorTest,
       DefaultTriggerCost5000SuggestsAtTop2InNormalAndSkipsLive) {
  StubDictionary dict;
  dict.AddEntry("わたし", 2800);
  StubImmutableConverter imm;
  imm.RegisterReading("わたし", {{"私", 3100, 2700}});

  TypoCorrector corrector(&dict, &imm);
  composer::Composer comp = BuildComposerWithAscii("watazi");
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
  const ConversionRequest conv_req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(opts)
          .Build();

  Segments segs;
  Segment* seg = segs.add_segment();
  seg->set_key("わたじ");
  Candidate* c0 = seg->add_candidate();
  c0->key = "わたじ";
  c0->value = "渡じ";
  c0->wcost = 5500;
  c0->cost = 10000;

  // Use unmodified default config (typo_trigger_viterbi_cost == 5000).
  GruPenaltyConfig default_cfg;
  EXPECT_EQ(default_cfg.typo_trigger_viterbi_cost, 5000);
  ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
      conv_req, default_cfg, default_cfg.gru_score_weight, "default", nullptr,
      nullptr, &segs));
  ASSERT_GE(seg->candidates_size(), 2);
  EXPECT_EQ(seg->candidate(0).value, "渡じ");
  EXPECT_EQ((seg->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);
  EXPECT_EQ(seg->candidate(1).value, "私");
  EXPECT_NE((seg->candidate(1).attributes & Attribute::TYPING_CORRECTION), 0);

  // Live conversion must still skip pure-hiragana segments even at wcost=5500.
  ConversionOptions live_opts = opts;
  live_opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
  const ConversionRequest live_req =
      ConversionRequestBuilder()
          .SetComposerData(comp.CreateComposerData())
          .SetOptions(live_opts)
          .Build();
  Segments live_segs;
  Segment* ls = live_segs.add_segment();
  ls->set_key("わたじ");
  Candidate* lc0 = ls->add_candidate();
  lc0->key = "わたじ";
  lc0->value = "渡じ";
  lc0->wcost = 5500;
  lc0->cost = 10000;
  EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
      live_req, default_cfg, default_cfg.gru_score_weight, "default", nullptr,
      nullptr, &live_segs));
}

TEST_F(TypoCorrectorTest, HasObviousIsolatedAlphabetTypoPredicateEdgeCases) {
  auto default_table = GetDefaultRomajiTable();

  // Allowed for Top-1 promotion: kana + isolated 1-char lowercase or 2-char
  // unconverted lowercase consonant cluster (halfwidth or fullwidth).
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("てsと", *default_table));
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("hれ", *default_table));
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("tんき", *default_table));
  EXPECT_TRUE(TypoCorrector::HasObviousIsolatedAlphabetTypo(
      "ありがとうgざいます", *default_table));
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("てｓと", *default_table));
  EXPECT_TRUE(TypoCorrector::HasObviousIsolatedAlphabetTypo("きょうはshれ",
                                                            *default_table));
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("tsくえ", *default_table));
  EXPECT_TRUE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("twんき", *default_table));
  EXPECT_TRUE(TypoCorrector::HasObviousIsolatedAlphabetTypo("hwんかん",
                                                            *default_table));
  EXPECT_TRUE(TypoCorrector::HasObviousIsolatedAlphabetTypo("きょうははれdす",
                                                            *default_table));

  // Rejected from Top-1 promotion: pure hiragana, punctuation, "っっ", 3+
  // letter ASCII runs, pure-ASCII without kana, uppercase abbreviations,
  // 2-letter runs containing a vowel, and custom-table symbol keys.
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo(
      "きょうのてんきははれです．", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("はれです．", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("やったっっ", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("っっ", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("tokyo", *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("tokyoえき",
                                                             *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("pr", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("cd", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("ts", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("s", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("Cげんご", *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("PRさくせい",
                                                             *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("Xとうこう",
                                                             *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("AIぎじゅつ",
                                                             *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("OSせってい",
                                                             *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("Henkan", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("Tんき", *default_table));
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo("てSと", *default_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("きょうはok",
                                                             *default_table));

  auto custom_table = std::make_shared<composer::Table>();
  custom_table->AddRule(".;", "で", "");
  custom_table->AddRule("n", "ん", "");
  custom_table->AddRule("ck", "き", "");
  EXPECT_FALSE(
      TypoCorrector::HasObviousIsolatedAlphabetTypo(".んき", *custom_table));
  EXPECT_FALSE(TypoCorrector::HasObviousIsolatedAlphabetTypo("はれです．",
                                                             *custom_table));
}

TEST_F(TypoCorrectorTest,
       StrictTop1PromotionAllowsTwoCharConsonantAndBlocksNonObvious) {
  StubDictionary dict;
  dict.AddEntry("はれ", 1800);
  dict.AddEntry("それ", 1600);
  dict.AddEntry("つくえ", 1800);
  dict.AddEntry("とうきょう", 1800);
  dict.AddEntry("やった", 1800);
  dict.AddEntry("やったです", 1800);
  dict.AddEntry("さくせい", 1800);

  StubImmutableConverter imm;
  imm.RegisterReading("はれ", {{"晴れ", 3200, 2200}});
  imm.RegisterReading("それ", {{"それ", 2200, 1500}});
  imm.RegisterReading("つくえ", {{"机", 3200, 2200}});
  imm.RegisterReading("とうきょう", {{"東京", 3200, 2200}});
  imm.RegisterReading("やった", {{"やった", 3200, 2200}});
  imm.RegisterReading("やったです", {{"やったです", 3200, 2200}});
  TypoCorrector corrector(&dict, &imm);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = true;
  cfg.enable_typo_context_detection = false;
  cfg.typo_keyboard_layout = "qwerty";
  // Avoid wall-clock budget flakes on slow -c dbg CI runners.
  cfg.typo_live_budget_ms = 100;

  // 1) Isolated 2-char unconverted consonant cluster ("tsくえ" -> "つくえ" ->
  // "机"): MUST promote to Top-1 in both Normal and Live conversion.
  {
    composer::Composer comp = BuildComposerWithAscii("tskue");
    ConversionOptions conv_opts;
    conv_opts.request_type = ConversionRequest::CONVERSION;
    conv_opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    const ConversionRequest conv_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(conv_opts)
            .Build();
    Segments segs;
    Segment* s0 = segs.add_segment();
    s0->set_key("tsくえ");
    Candidate* c0 = s0->add_candidate();
    c0->key = "tsくえ";
    c0->value = "tsくえ";
    c0->wcost = 24000;
    c0->cost = 26000;
    ASSERT_TRUE(corrector.ApplyNormalConversionCorrections(
        conv_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segs));
    EXPECT_EQ(s0->candidate(0).value, "机");
    EXPECT_NE((s0->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);

    ConversionOptions live_opts = conv_opts;
    live_opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest live_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(live_opts)
            .Build();
    Segments live_segs;
    Segment* ls0 = live_segs.add_segment();
    ls0->set_key("tsくえ");
    Candidate* lc0 = ls0->add_candidate();
    lc0->key = "tsくえ";
    lc0->value = "tsくえ";
    lc0->wcost = 24000;
    lc0->cost = 26000;
    ASSERT_TRUE(corrector.ApplyLiveConversionCorrections(
        live_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &live_segs));
    EXPECT_EQ(ls0->candidate(0).value, "机");
  }

  // 2) "っっ" (double sokuon) + trailing segment (triggers alt_windows):
  // Must NEVER promote to Top-1 in Normal (stays at Top-2+) and must NOT
  // rewrite in Live conversion.
  {
    composer::Composer comp = BuildComposerWithAscii("yattattadesu");
    ConversionOptions conv_opts;
    conv_opts.request_type = ConversionRequest::CONVERSION;
    conv_opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    const ConversionRequest conv_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(conv_opts)
            .Build();
    Segments segs;
    Segment* s0 = segs.add_segment();
    s0->set_key("やっった");
    Candidate* c0 = s0->add_candidate();
    c0->key = "やっった";
    c0->value = "やっった";
    c0->wcost = 22000;
    c0->cost = 24000;
    Segment* s1 = segs.add_segment();
    s1->set_key("です");
    Candidate* c1 = s1->add_candidate();
    c1->key = "です";
    c1->value = "です";
    c1->wcost = 2000;
    c1->cost = 3000;

    corrector.ApplyNormalConversionCorrections(
        conv_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segs);
    EXPECT_EQ(s0->candidate(0).value, "やっった");
    EXPECT_EQ((s0->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);

    ConversionOptions live_opts = conv_opts;
    live_opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest live_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(live_opts)
            .Build();
    Segments live_segs;
    Segment* ls0 = live_segs.add_segment();
    ls0->set_key("やっった");
    Candidate* lc0 = ls0->add_candidate();
    lc0->key = "やっった";
    lc0->value = "やっった";
    lc0->wcost = 22000;
    lc0->cost = 24000;
    EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
        live_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &live_segs));
    EXPECT_EQ(ls0->candidate(0).value, "やっった");
  }

  // 3) 3+ letter pure-ASCII token ("tokyo"): must NOT promote to Top-1 in
  // Normal (stays at Top-2 if suggested) and must NOT rewrite in Live.
  {
    composer::Composer comp = BuildComposerWithAscii("tokyo");
    ConversionOptions conv_opts;
    conv_opts.request_type = ConversionRequest::CONVERSION;
    conv_opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    const ConversionRequest conv_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(conv_opts)
            .Build();
    Segments segs;
    Segment* s0 = segs.add_segment();
    s0->set_key("tokyo");
    Candidate* c0 = s0->add_candidate();
    c0->key = "tokyo";
    c0->value = "tokyo";
    c0->wcost = 24000;
    c0->cost = 26000;
    corrector.ApplyNormalConversionCorrections(
        conv_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &segs);
    EXPECT_EQ(s0->candidate(0).value, "tokyo");
    EXPECT_EQ((s0->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);

    ConversionOptions live_opts = conv_opts;
    live_opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    const ConversionRequest live_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(live_opts)
            .Build();
    Segments live_segs;
    Segment* ls0 = live_segs.add_segment();
    ls0->set_key("tokyo");
    Candidate* lc0 = ls0->add_candidate();
    lc0->key = "tokyo";
    lc0->value = "tokyo";
    lc0->wcost = 24000;
    lc0->cost = 26000;
    EXPECT_FALSE(corrector.ApplyLiveConversionCorrections(
        live_req, cfg, cfg.gru_score_weight, "default", nullptr, nullptr,
        &live_segs));
  }

  // 4) Pure-hiragana "はれ" in "今日の天気は晴れです．" must NEVER be
  // promoted to "それ" at Top-1 (even if "それ" has lower cost on Onishi).
  {
    GruPenaltyConfig onishi_cfg = cfg;
    onishi_cfg.typo_keyboard_layout = "onishi";
    composer::Composer comp = BuildComposerWithAscii("hare");
    ConversionOptions conv_opts;
    conv_opts.request_type = ConversionRequest::CONVERSION;
    conv_opts.composer_key_selection = ConversionRequest::CONVERSION_KEY;
    const ConversionRequest conv_req =
        ConversionRequestBuilder()
            .SetComposerData(comp.CreateComposerData())
            .SetOptions(conv_opts)
            .Build();
    Segments segs;
    Segment* s0 = segs.add_segment();
    s0->set_key("はれ");
    Candidate* c0 = s0->add_candidate();
    c0->key = "はれ";
    c0->value = "晴れ";
    c0->wcost = 6000;
    c0->cost = 9500;
    corrector.ApplyNormalConversionCorrections(
        conv_req, onishi_cfg, onishi_cfg.gru_score_weight, "default", nullptr,
        nullptr, &segs);
    EXPECT_EQ(s0->candidate(0).value, "晴れ");
    EXPECT_EQ((s0->candidate(0).attributes & Attribute::TYPING_CORRECTION), 0);
  }
}

}  // namespace
}  // namespace mozc
