// Copyright 2010-2021, Google Inc.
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
//     * Neither the name of Google Inc. nor the names of its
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

// Tests for session converter.
//
// Note that we have a lot of tests which assume that the converter fills
// T13Ns. If you want to add test case related to T13Ns, please make sure
// you set T13Ns to the result for a mock converter.

#include "engine/engine_converter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "config/conversion_stats.h"
#include "config/gru_config.h"
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "base/util.h"
#include "composer/composer.h"
#include "composer/table.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/converter_mock.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "converter/segments_matchers.h"
#include "data_manager/testing/mock_data_manager.h"
#include "engine/candidate_list.h"
#include "engine/engine_converter_interface.h"
#include "protocol/candidate_window.pb.h"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "request/request_test_util.h"
#include "testing/gmock.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"
#include "testing/testing_util.h"
#include "transliteration/transliteration.h"

ABSL_DECLARE_FLAG(bool, enable_live_conversion);

namespace mozc {
namespace engine {
namespace {

#if defined(_WIN32)
inline int setenv(const char* name, const char* value, int overwrite) {
  if (!overwrite) {
    size_t envsize = 0;
    if (_dupenv_s(nullptr, &envsize, name) == 0 && envsize > 0) {
      return 0;
    }
  }
  return _putenv_s(name, value);
}

inline int unsetenv(const char* name) {
  return _putenv_s(name, "");
}
#endif

using ::mozc::commands::Context;
using ::mozc::commands::Request;
using ::mozc::config::Config;
using ::testing::_;
using ::testing::DoAll;
using ::testing::Eq;
using ::testing::Mock;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::Return;
using ::testing::SaveArgPointee;
using ::testing::SetArgPointee;

constexpr char kChars_Aiueo[] = "あいうえお";
constexpr char kChars_Mo[] = "も";
constexpr char kChars_Mozuku[] = "もずく";
constexpr char kChars_Mozukusu[] = "もずくす";
constexpr char kChars_Momonga[] = "ももんが";
}  // namespace

void AddSegmentWithSingleCandidate(Segments* segments, absl::string_view key,
                                   absl::string_view value) {
  Segment* seg = segments->add_segment();
  seg->set_key(key);
  converter::Candidate* cand = seg->add_candidate();
  cand->key.assign(key.data(), key.size());
  cand->content_key = cand->key;
  cand->value.assign(value.data(), value.size());
  cand->content_value = cand->value;
}

class EngineConverterTest : public testing::TestWithTempUserProfile {
 protected:
  void SetUp() override {
    config_ = std::make_shared<Config>();
    config_->set_use_cascading_window(true);
    request_ = std::make_shared<Request>();

    table_ = std::make_shared<composer::Table>();
    table_->InitializeWithRequestAndConfig(*request_, *config_);
    composer_ =
        std::make_unique<composer::Composer>(table_, *request_, *config_);
  }

  void TearDown() override {
    table_.reset();
    composer_.reset();
  }

  static void GetSegments(const EngineConverter& converter, Segments* dest) {
    CHECK(dest);
    *dest = converter.segments_;
  }

  static const Segments& GetSegments(const EngineConverter& converter) {
    return converter.segments_;
  }

  static void SetSegments(const Segments& src, EngineConverter* converter) {
    CHECK(converter);
    converter->segments_ = src;
  }

  static const commands::Result& GetResult(const EngineConverter& converter) {
    return converter.result_;
  }

  static const CandidateList& GetCandidateList(
      const EngineConverter& converter) {
    return converter.candidate_list_;
  }

  static EngineConverterInterface::State GetState(
      const EngineConverter& converter) {
    return converter.state_;
  }

  static void SetState(EngineConverterInterface::State state,
                       EngineConverter* converter) {
    converter->state_ = state;
  }

  static size_t GetSegmentIndex(const EngineConverter& converter) {
    return converter.segment_index_;
  }

  static bool IsCandidateListVisible(const EngineConverter& converter) {
    return converter.candidate_list_visible_;
  }

  static const commands::Request& GetRequest(const EngineConverter& converter) {
    return *converter.request_;
  }

  static void GetPreedit(const EngineConverter& converter, size_t index,
                         size_t size, std::string* conversion) {
    converter.GetPreedit(index, size, conversion);
  }

  static void GetConversion(const EngineConverter& converter, size_t index,
                            size_t size, std::string* conversion) {
    converter.GetConversion(index, size, conversion);
  }

  static size_t GetSegmentSpan(const EngineConverter& converter,
                               size_t segment_index) {
    return converter.GetSegmentSpan(segment_index);
  }

  static bool IsFullSentenceCandidateSelected(
      const EngineConverter& converter) {
    return converter.IsFullSentenceCandidateSelected();
  }

  static void AppendCandidateList(ConversionRequest::RequestType request_type,
                                  EngineConverter* converter) {
    ConversionRequest::Options unused_options;
    converter->SetRequestType(request_type, unused_options);
    converter->AppendCandidateList();
  }

  // set result for "あいうえお"
  static void SetAiueo(Segments* segments) {
    segments->Clear();
    Segment* segment;
    converter::Candidate* candidate;

    segment = segments->add_segment();
    segment->set_key("あいうえお");
    candidate = segment->add_candidate();
    candidate->key = "あいうえお";
    candidate->content_key = candidate->key;
    candidate->value = candidate->key;
    candidate->content_value = candidate->value;
    candidate = segment->add_candidate();
    candidate->key = "あいうえお";
    candidate->content_key = candidate->key;
    candidate->value = "アイウエオ";
    candidate->content_value = candidate->value;
  }

  // set result for "かまぼこのいんぼう"
  static void SetKamaboko(Segments* segments) {
    Segment* segment;
    converter::Candidate* candidate;

    segments->Clear();
    segment = segments->add_segment();

    segment->set_key("かまぼこの");
    candidate = segment->add_candidate();
    candidate->key = "かまぼこの";
    candidate->content_key = candidate->key;
    candidate->value = "かまぼこの";
    candidate->content_value = candidate->value;
    candidate = segment->add_candidate();
    candidate->key = "かまぼこの";
    candidate->content_key = candidate->key;
    candidate->value = "カマボコの";
    candidate->content_value = candidate->value;
    segment = segments->add_segment();
    segment->set_key("いんぼう");
    candidate = segment->add_candidate();
    candidate->key = "いんぼう";
    candidate->content_key = candidate->key;
    candidate->value = "陰謀";
    candidate->content_value = candidate->value;
    candidate = segment->add_candidate();
    candidate->key = "いんぼう";
    candidate->content_key = candidate->key;
    candidate->value = "印房";
    candidate->content_value = candidate->value;

    // Set dummy T13Ns
    std::vector<converter::Candidate>* meta_candidates =
        segment->mutable_meta_candidates();
    meta_candidates->resize(transliteration::NUM_T13N_TYPES);
    for (size_t i = 0; i < transliteration::NUM_T13N_TYPES; ++i) {
      meta_candidates->at(i).value = segment->key();
      meta_candidates->at(i).content_value = segment->key();
      meta_candidates->at(i).content_key = segment->key();
    }
  }

  // set T13N candidates to segments using composer
  static void FillT13Ns(Segments* segments,
                        const composer::Composer* composer) {
    size_t composition_pos = 0;
    for (Segment& segment : segments->conversion_segments()) {
      const size_t composition_len = Util::CharsLen(segment.key());
      std::vector<std::string> t13ns;
      composer->GetSubTransliterations(composition_pos, composition_len,
                                       &t13ns);
      std::vector<converter::Candidate>* meta_candidates =
          segment.mutable_meta_candidates();
      meta_candidates->resize(transliteration::NUM_T13N_TYPES);
      for (size_t j = 0; j < transliteration::NUM_T13N_TYPES; ++j) {
        meta_candidates->at(j).value = t13ns[j];
        meta_candidates->at(j).content_value = t13ns[j];
        meta_candidates->at(j).key = segment.key();
        meta_candidates->at(j).content_key = segment.key();
      }
      composition_pos += composition_len;
    }
  }

  // Sets the result for "like"
  void SetLike(Segments* segments) {
    composer_->InsertCharacterKeyAndPreedit("li", "ぃ");
    composer_->InsertCharacterKeyAndPreedit("ke", "け");

    Segment* segment;
    converter::Candidate* candidate;

    segments->Clear();
    segment = segments->add_segment();

    segment->set_key("ぃ");
    candidate = segment->add_candidate();
    candidate->value = "ぃ";

    candidate = segment->add_candidate();
    candidate->value = "ィ";

    segment = segments->add_segment();
    segment->set_key("け");
    candidate = segment->add_candidate();
    candidate->value = "家";
    candidate = segment->add_candidate();
    candidate->value = "け";

    FillT13Ns(segments, composer_.get());
  }

  static Segments GetSegmentsTest() {
    Segments segments;
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("てすと");
    candidate = segment->add_candidate();
    candidate->value = "テスト";
    candidate->key = "てすと";
    candidate->content_key = "てすと";
    return segments;
  }

  static void InsertASCIISequence(absl::string_view text,
                                  composer::Composer* composer) {
    for (size_t i = 0; i < text.size(); ++i) {
      commands::KeyEvent key;
      key.set_key_code(text[i]);
      composer->InsertCharacterKeyEvent(key);
    }
  }

  static void ExpectSameEngineConverter(const EngineConverter& lhs,
                                        const EngineConverter& rhs) {
    EXPECT_EQ(lhs.IsActive(), rhs.IsActive());
    EXPECT_EQ(IsCandidateListVisible(lhs), IsCandidateListVisible(rhs));
    EXPECT_EQ(GetSegmentIndex(lhs), GetSegmentIndex(rhs));

    EXPECT_EQ(lhs.conversion_preferences().use_history,
              rhs.conversion_preferences().use_history);
    EXPECT_EQ(IsCandidateListVisible(lhs), IsCandidateListVisible(rhs));

    Segments segments_lhs, segments_rhs;
    GetSegments(lhs, &segments_lhs);
    GetSegments(rhs, &segments_rhs);
    EXPECT_EQ(segments_lhs.segments_size(), segments_rhs.segments_size());
    for (size_t i = 0; i < segments_lhs.segments_size(); ++i) {
      const Segment& segment_lhs = segments_lhs.segment(i);
      const Segment& segment_rhs = segments_rhs.segment(i);
      EXPECT_EQ(segment_lhs.key(), segment_rhs.key()) << " i=" << i;
      EXPECT_EQ(segment_lhs.segment_type(), segment_rhs.segment_type())
          << " i=" << i;
      EXPECT_EQ(segment_lhs.candidates_size(), segment_rhs.candidates_size());
    }

    const CandidateList& candidate_list_lhs = GetCandidateList(lhs);
    const CandidateList& candidate_list_rhs = GetCandidateList(rhs);
    EXPECT_EQ(candidate_list_lhs.name(), candidate_list_rhs.name());
    EXPECT_EQ(candidate_list_lhs.page_size(), candidate_list_rhs.page_size());
    EXPECT_EQ(candidate_list_lhs.size(), candidate_list_rhs.size());
    EXPECT_EQ(candidate_list_lhs.last_index(), candidate_list_rhs.last_index());
    EXPECT_EQ(candidate_list_lhs.focused_id(), candidate_list_rhs.focused_id());
    EXPECT_EQ(candidate_list_lhs.focused_index(),
              candidate_list_rhs.focused_index());
    EXPECT_EQ(candidate_list_lhs.focused(), candidate_list_rhs.focused());

    for (int i = 0; i < candidate_list_lhs.size(); ++i) {
      const Candidate& candidate_lhs = candidate_list_lhs.candidate(i);
      const Candidate& candidate_rhs = candidate_list_rhs.candidate(i);
      EXPECT_EQ(candidate_lhs.id(), candidate_rhs.id());
      EXPECT_EQ(candidate_lhs.attributes(), candidate_rhs.attributes());
      EXPECT_EQ(candidate_lhs.HasSubcandidateList(),
                candidate_rhs.HasSubcandidateList());
      if (candidate_lhs.HasSubcandidateList()) {
        EXPECT_EQ(candidate_lhs.subcandidate_list().size(),
                  candidate_rhs.subcandidate_list().size());
      }
    }

    EXPECT_PROTO_EQ(GetResult(lhs), GetResult(rhs));
    EXPECT_PROTO_EQ(GetRequest(lhs), GetRequest(rhs));
  }

  static ::testing::AssertionResult ExpectSelectedCandidateIndices(
      const char*, const char*, const EngineConverter& converter,
      absl::Span<const int> expected) {
    absl::Span<const int> actual = converter.selected_candidate_indices_;

    if (expected.size() != actual.size()) {
      return ::testing::AssertionFailure()
             << "Indices size mismatch.\n"
             << "Expected: " << expected.size() << "\n"
             << "Actual:   " << actual.size();
    }

    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        return ::testing::AssertionFailure()
               << "Index mismatch.\n"
               << "Expected: " << expected[i] << "\n"
               << "Actual:   " << actual[i];
      }
    }

    return ::testing::AssertionSuccess();
  }

  static void SetCommandCandidate(Segments* segments, int segment_index,
                                  int candidate_index,
                                  converter::Candidate::Command command) {
    segments->mutable_conversion_segment(segment_index)
        ->mutable_candidate(candidate_index)
        ->attributes |= converter::Attribute::COMMAND_CANDIDATE;
    segments->mutable_conversion_segment(segment_index)
        ->mutable_candidate(candidate_index)
        ->command = command;
  }

  std::unique_ptr<composer::Composer> composer_;
  std::shared_ptr<composer::Table> table_;
  std::shared_ptr<Request> request_;
  std::shared_ptr<Config> config_;

 private:
  const testing::MockDataManager mock_data_manager_;
};

#define EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, indices) \
  EXPECT_PRED_FORMAT2(ExpectSelectedCandidateIndices, converter, indices);

TEST_F(EngineConverterTest, Convert) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  std::vector<int> expected_indices;
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());
  expected_indices.push_back(0);
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_result());
  EXPECT_TRUE(output.has_preedit());
  EXPECT_FALSE(output.has_candidate_window());

  const commands::Preedit& conversion = output.preedit();
  EXPECT_EQ(conversion.segment_size(), 1);
  EXPECT_EQ(conversion.segment(0).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);
  EXPECT_EQ(conversion.segment(0).value(), kChars_Aiueo);
  EXPECT_EQ(conversion.segment(0).key(), kChars_Aiueo);

  // Converter should be active before submission
  EXPECT_TRUE(converter.IsActive());
  EXPECT_FALSE(IsCandidateListVisible(converter));

  converter.Commit(*composer_, Context::default_instance());
  composer_->Reset();
  output.Clear();
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_result());
  EXPECT_FALSE(output.has_preedit());
  EXPECT_FALSE(output.has_candidate_window());
  expected_indices.clear();
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  const commands::Result& result = output.result();
  EXPECT_EQ(result.value(), kChars_Aiueo);
  EXPECT_EQ(result.key(), kChars_Aiueo);

  // Converter should be inactive after submission
  EXPECT_FALSE(converter.IsActive());
  EXPECT_FALSE(IsCandidateListVisible(converter));
}

TEST_F(EngineConverterTest, ConvertWithSpellingCorrection) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    segments.mutable_conversion_segment(0)->mutable_candidate(0)->attributes |=

        converter::Attribute::SPELLING_CORRECTION;
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());
  EXPECT_TRUE(IsCandidateListVisible(converter));
}

TEST_F(EngineConverterTest, ConvertWithA11yTalkbackEnabled) {
  request_->set_is_a11y_talkback_enabled(true);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());
  EXPECT_TRUE(IsCandidateListVisible(converter));
}

TEST_F(EngineConverterTest, ConvertToTransliteration) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterKeyAndPreedit("aiueo", kChars_Aiueo);
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));
  std::vector<int> expected_indices = {0};
  {  // Check the conversion #1
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "aiueo");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));
  {  // Check the conversion #2
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "AIUEO");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::FULL_ASCII));
  {  // Check the conversion #3
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ＡＩＵＥＯ");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  converter.Commit(*composer_, Context::default_instance());
}

TEST_F(EngineConverterTest, ConvertToTransliterationWithMultipleSegments) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  {
    Segments segments;
    SetLike(&segments);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  // Convert
  EXPECT_TRUE(converter.Convert(*composer_));
  std::vector<int> expected_indices = {0, 0};
  {  // Check the conversion #1
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 2);
    EXPECT_EQ(conversion.segment(0).value(), "ぃ");
    EXPECT_EQ(conversion.segment(1).value(), "家");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  // Convert to half-width alphanumeric.
  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));
  {  // Check the conversion #2
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 2);
    EXPECT_EQ(conversion.segment(0).value(), "li");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }
}

TEST_F(EngineConverterTest, ConvertToTransliterationWithoutCascadigWindow) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    {
      Segment* segment;
      converter::Candidate* candidate;
      segment = segments.add_segment();
      segment->set_key("dvd");
      candidate = segment->add_candidate();
      candidate->value = "dvd";
      candidate = segment->add_candidate();
      candidate->value = "DVD";
    }
    {  // Set OperationPreferences
      converter.set_use_cascading_window(false);
      converter.set_selection_shortcut(config::Config::NO_SHORTCUT);
    }
    composer_->InsertCharacterKeyAndPreedit("dvd", "ｄｖｄ");
    FillT13Ns(&segments, composer_.get());

    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::FULL_ASCII));
  std::vector<int> expected_indices = {0};
  {  // Check the conversion #1
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ｄｖｄ");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::FULL_ASCII));
  {  // Check the conversion #2
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ＤＶＤ");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::FULL_ASCII));
  {  // Check the conversion #3
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "Ｄｖｄ");
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }
}

TEST_F(EngineConverterTest, MultiSegmentsConversion) {
  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    SetKamaboko(&segments);
    composer_->InsertCharacterPreedit(kKamabokono + kInbou);
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }
  EXPECT_TRUE(converter.Convert(*composer_));
  std::vector<int> expected_indices = {0, 0};
  {
    EXPECT_EQ(GetSegmentIndex(converter), 0);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    ASSERT_EQ(conversion.segment_size(), 2);
    EXPECT_EQ(conversion.segment(0).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
    EXPECT_EQ(conversion.segment(0).key(), kKamabokono);
    EXPECT_EQ(conversion.segment(0).value(), kKamabokono);

    EXPECT_EQ(conversion.segment(1).annotation(),
              commands::Preedit::Segment::UNDERLINE);
    EXPECT_EQ(conversion.segment(1).key(), kInbou);
    EXPECT_EQ(conversion.segment(1).value(), "陰謀");
  }

  // Test for candidates [CandidateNext]
  EXPECT_FALSE(IsCandidateListVisible(converter));
  converter.CandidateNext(*composer_);
  expected_indices[0] += 1;
  {
    EXPECT_TRUE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  // Test for candidates [CandidatePrev]
  converter.CandidatePrev();
  expected_indices[0] -= 1;
  {
    EXPECT_TRUE(IsCandidateListVisible(converter));
    EXPECT_EQ(GetSegmentIndex(converter), 0);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 0);
    EXPECT_EQ(candidate_window.candidate(0).value(), kKamabokono);
    EXPECT_EQ(candidate_window.candidate(1).value(), "カマボコの");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");
  }

  // Test for segment motion. [SegmentFocusRight]
  converter.SegmentFocusRight();
  {
    EXPECT_EQ(GetSegmentIndex(converter), 1);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SetCandidateListVisible(true);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 0);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 5);
    EXPECT_EQ(candidate_window.candidate(0).value(), "陰謀");
    EXPECT_EQ(candidate_window.candidate(1).value(), "印房");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");
  }

  // Test for segment motion. [SegmentFocusLeft]
  converter.SegmentFocusLeft();
  {
    EXPECT_EQ(GetSegmentIndex(converter), 0);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SetCandidateListVisible(true);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 0);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 0);
    EXPECT_EQ(candidate_window.candidate(0).value(), kKamabokono);
    EXPECT_EQ(candidate_window.candidate(1).value(), "カマボコの");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");
  }

  // Test for segment motion. [SegmentFocusLeft] at the head of segments.
  // http://b/2990134
  // Focus changing at the tail of segments to right,
  // and at the head of segments to left, should work.
  converter.SegmentFocusLeft();
  {
    EXPECT_EQ(GetSegmentIndex(converter), 1);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SetCandidateListVisible(true);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 0);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 5);
    EXPECT_EQ(candidate_window.candidate(0).value(), "陰謀");
    EXPECT_EQ(candidate_window.candidate(1).value(), "印房");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");
  }

  // Test for segment motion. [SegmentFocusRight] at the tail of segments.
  // http://b/2990134
  // Focus changing at the tail of segments to right,
  // and at the head of segments to left, should work.
  converter.SegmentFocusRight();
  {
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SetCandidateListVisible(true);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    EXPECT_EQ(GetSegmentIndex(converter), 0);
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 0);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 0);
    EXPECT_EQ(candidate_window.candidate(0).value(), kKamabokono);
    EXPECT_EQ(candidate_window.candidate(1).value(), "カマボコの");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");
  }

  // Test for candidate motion. [CandidateNext]
  converter.SegmentFocusRight();  // Focus to the last segment.
  EXPECT_EQ(GetSegmentIndex(converter), 1);
  converter.CandidateNext(*composer_);
  expected_indices[1] += 1;
  {
    EXPECT_TRUE(IsCandidateListVisible(converter));
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 1);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 5);
    EXPECT_EQ(candidate_window.candidate(0).value(), "陰謀");
    EXPECT_EQ(candidate_window.candidate(1).value(), "印房");
    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment(0).value(), kKamabokono);
    EXPECT_EQ(conversion.segment(1).value(), "印房");
  }

  // Test for segment motion again [SegmentFocusLeftEdge] [SegmentFocusLast]
  // The positions of "陰謀" and "印房" should be swapped.
  {
    Segments fixed_segments;
    SetKamaboko(&fixed_segments);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    ASSERT_EQ(fixed_segments.segment(1).candidate(0).value, "陰謀");
    ASSERT_EQ(fixed_segments.segment(1).candidate(1).value, "印房");
    // swap the values.
    fixed_segments.mutable_segment(1)->mutable_candidate(0)->value.swap(
        fixed_segments.mutable_segment(1)->mutable_candidate(1)->value);
    ASSERT_EQ(fixed_segments.segment(1).candidate(0).value, "印房");
    ASSERT_EQ(fixed_segments.segment(1).candidate(1).value, "陰謀");
    EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, _))
        .WillRepeatedly(DoAll(SetArgPointee<0>(fixed_segments), Return(true)));
  }
  converter.SegmentFocusLeftEdge();
  {
    EXPECT_EQ(GetSegmentIndex(converter), 0);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SegmentFocusLast();
    EXPECT_EQ(GetSegmentIndex(converter), 1);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    converter.SetCandidateListVisible(true);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.focused_index(), 0);
    ASSERT_EQ(candidate_window.size(),
              3);  // two candidates + one t13n sub list.
    EXPECT_EQ(candidate_window.position(), 5);
    EXPECT_EQ(candidate_window.candidate(0).value(), "印房");

    EXPECT_EQ(candidate_window.candidate(1).value(), "陰謀");

    EXPECT_EQ(candidate_window.candidate(2).value(), "そのほかの文字種");

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment(0).value(), kKamabokono);
    EXPECT_EQ(conversion.segment(1).value(), "印房");
  }

  converter.Commit(*composer_, Context::default_instance());
  expected_indices.clear();
  {
    composer_->Reset();
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), "かまぼこの印房");
    EXPECT_EQ(result.key(), "かまぼこのいんぼう");
    EXPECT_FALSE(converter.IsActive());
  }
}

TEST_F(EngineConverterTest, Transliterations) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterKeyAndPreedit("h", "く");
  composer_->InsertCharacterKeyAndPreedit("J", "ま");

  Segments segments;
  {  // Initialize segments.
    Segment* segment = segments.add_segment();
    segment->set_key("くま");
    segment->add_candidate()->value = "クマー";
  }
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  EXPECT_TRUE(converter.Convert(*composer_));
  std::vector<int> expected_indices;
  expected_indices.push_back(0);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // Move to the t13n list.
  converter.CandidateNext(*composer_);
  expected_indices[0] = -1;
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_result());
  EXPECT_TRUE(output.has_preedit());
  EXPECT_TRUE(output.has_candidate_window());

  const commands::CandidateWindow& candidate_window = output.candidate_window();
  EXPECT_EQ(candidate_window.size(), 2);  // one candidate + one t13n sub list.
  EXPECT_EQ(candidate_window.focused_index(), 1);
  EXPECT_EQ(candidate_window.candidate(1).value(), "そのほかの文字種");

  std::vector<std::string> t13ns;
  composer_->GetTransliterations(&t13ns);

  EXPECT_TRUE(candidate_window.has_sub_candidate_window());
  EXPECT_EQ(candidate_window.sub_candidate_window().size(), t13ns.size());
  EXPECT_EQ(candidate_window.sub_candidate_window().candidate_size(), 9);

  for (size_t i = 0;
       i < candidate_window.sub_candidate_window().candidate_size(); ++i) {
    EXPECT_EQ(candidate_window.sub_candidate_window().candidate(i).value(),
              t13ns[i]);
  }
}

TEST_F(EngineConverterTest, T13NWithResegmentation) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  {
    Segments segments;
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    CHECK(segment);
    segment->set_key("かまぼこの");
    candidate = segment->add_candidate();
    CHECK(candidate);
    candidate->value = "かまぼこの";

    segment = segments.add_segment();
    CHECK(segment);
    segment->set_key("いんぼう");
    candidate = segment->add_candidate();
    CHECK(candidate);
    candidate->value = "いんぼう";

    InsertASCIISequence("kamabokonoinbou", composer_.get());
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }
  EXPECT_TRUE(converter.Convert(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  std::vector<int> expected_indices = {0, 0};
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // Test for segment motion. [SegmentFocusRight]
  converter.SegmentFocusRight();
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  // Shrink segment
  {
    Segments segments;
    Segment* segment;
    converter::Candidate* candidate;

    segments.Clear();
    segment = segments.add_segment();

    segment->set_key("かまぼこの");
    candidate = segment->add_candidate();
    candidate->value = "かまぼこの";
    candidate = segment->add_candidate();
    candidate->value = "カマボコの";

    segment = segments.add_segment();
    segment->set_key("いんぼ");
    candidate = segment->add_candidate();
    candidate->value = "インボ";

    segment = segments.add_segment();
    segment->set_key("う");
    candidate = segment->add_candidate();
    candidate->value = "ウ";

    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, ResizeSegment(_, _, _, _))
        .WillOnce(DoAll(SetArgPointee<0>(segments), Return(true)));
  }
  converter.SegmentWidthShrink(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  expected_indices.push_back(0);
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // Convert to half katakana. Expected index should be 0.
  converter.ConvertToTransliteration(*composer_,
                                     transliteration::HALF_KATAKANA);
  expected_indices[0] = 0;
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    const commands::Preedit& preedit = output.preedit();
    EXPECT_EQ(preedit.segment_size(), 3);
    EXPECT_EQ(preedit.segment(1).value(), "ｲﾝﾎﾞ");
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }
}

TEST_F(EngineConverterTest, ConvertToHalfWidth) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  std::vector<int> expected_indices;
  composer_->InsertCharacterKeyAndPreedit("a", "あ");
  composer_->InsertCharacterKeyAndPreedit("b", "ｂ");
  composer_->InsertCharacterKeyAndPreedit("c", "ｃ");

  Segments segments;
  {  // Initialize segments.
    Segment* segment = segments.add_segment();
    segment->set_key("あｂｃ");
    segment->add_candidate()->value = "あべし";
  }
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.ConvertToHalfWidth(*composer_));
  expected_indices.push_back(0);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ｱbc");
  }

  // Composition will be transliterated to "ａｂｃ".
  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::FULL_ASCII));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ａｂｃ");
  }

  EXPECT_TRUE(converter.ConvertToHalfWidth(*composer_));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "abc");
  }

  EXPECT_TRUE(converter.ConvertToHalfWidth(*composer_));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ABC");
  }
}

TEST_F(EngineConverterTest, ConvertToHalfWidth2) {
  // http://b/2517514
  // ConvertToHalfWidth converts punctuations differently w/ or w/o kana.
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterKeyAndPreedit("q", "ｑ");
  composer_->InsertCharacterKeyAndPreedit(",", "、");
  composer_->InsertCharacterKeyAndPreedit(".", "。");

  Segments segments;
  {  // Initialize segments.
    Segment* segment = segments.add_segment();
    segment->set_key("ｑ、。");
    segment->add_candidate()->value = "q,.";
    segment->add_candidate()->value = "q､｡";
  }
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.ConvertToHalfWidth(*composer_));
  std::vector<int> expected_indices;
  expected_indices.push_back(0);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "q､｡");
  }
}

TEST_F(EngineConverterTest, SwitchKanaTypeFromCompositionMode) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterKeyAndPreedit("a", "あ");
  composer_->InsertCharacterKeyAndPreedit("b", "ｂ");
  composer_->InsertCharacterKeyAndPreedit("c", "ｃ");

  Segments segments;
  {  // Initialize segments.
    Segment* segment = segments.add_segment();
    segment->set_key("あｂｃ");
    segment->add_candidate()->value = "あべし";
  }
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  std::vector<int> expected_indices = {0};
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "アｂｃ");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ｱbc");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "あｂｃ");
  }
}

TEST_F(EngineConverterTest, SwitchKanaTypeFromConversionMode) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->EditErase();
  composer_->InsertCharacterKeyAndPreedit("ka", "か");
  composer_->InsertCharacterKeyAndPreedit("n", "ん");
  composer_->InsertCharacterKeyAndPreedit("ji", "じ");

  Segments segments;
  {  // Initialize segments.
    Segment* segment = segments.add_segment();
    segment->set_key("かんじ");
    segment->add_candidate()->value = "漢字";
  }
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Convert(*composer_));
  std::vector<int> expected_indices = {0};
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Make sure the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "漢字");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "かんじ");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "カンジ");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "ｶﾝｼﾞ");
  }

  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "かんじ");
  }
}

TEST_F(EngineConverterTest, ResizeSegmentsFailedInSwitchKanaType) {
  const auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // ResizeSegments() is called when the conversion result has multiple
  // segments. Let the underlying converter return the result with two segments.
  Segments segments;
  AddSegmentWithSingleCandidate(&segments, "かな", "カナ");
  AddSegmentWithSingleCandidate(&segments, "たいぷ", "タイプ");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  // Suppose that ResizeSegments() fails for "かな|たいぷ" (UTF8-length is 5).
  static constexpr std::array<const uint8_t, 1> new_sizes_array = {5};
  static constexpr absl::Span<const uint8_t> new_sizes = new_sizes_array;
  EXPECT_CALL(*mock_converter, ResizeSegments(_, _, 0, new_sizes))
      .WillOnce(Return(false));

  // FocusSegmentValue() is called in the last step.
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 0))
      .WillOnce(Return(true));

  // Calling SwitchKanaType() with the above set up doesn't crash.
  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
}

TEST_F(EngineConverterTest, CommitFirstSegment) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  SetKamaboko(&segments);
  composer_->InsertCharacterPreedit("かまぼこ");
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";

  composer_->InsertCharacterPreedit(kKamabokono + kInbou);
  EXPECT_TRUE(converter.Convert(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  std::vector<int> expected_indices = {0, 0};
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the conversion.
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment(0).value(), kKamabokono);
    EXPECT_EQ(conversion.segment(1).value(), "陰謀");
  }

  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  expected_indices[0] += 1;
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the conversion.
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment(0).value(), "カマボコの");
    EXPECT_EQ(conversion.segment(1).value(), "陰謀");
  }

  {  // Initialization of CommitSegments.
    Segments segments_after_submit;
    Segment* segment = segments_after_submit.add_segment();
    segment->set_key("いんぼう");
    segment->add_candidate()->value = "陰謀";
    segment->add_candidate()->value = "印房";
    EXPECT_CALL(*mock_converter, CommitSegments(_, _))
        .WillOnce(DoAll(SetArgPointee<0>(segments), Return(true)));
  }
  size_t size;
  converter.CommitFirstSegment(*composer_, Context::default_instance(), &size);
  expected_indices.erase(expected_indices.begin(),
                         expected_indices.begin() + 1);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_EQ(size, Util::CharsLen(kKamabokono));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
}

TEST_F(EngineConverterTest, CommitHeadToFocusedSegments) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  const std::string kIberiko = "いべりこ";
  const std::string kNekowo = "ねこを";
  const std::string kItadaita = "いただいた";
  {  // Three segments as the result of conversion.
    Segments segments;
    Segment* segment;
    converter::Candidate* candidate;

    segment = segments.add_segment();
    segment->set_key(kIberiko);
    candidate = segment->add_candidate();
    candidate->value = "イベリコ";

    segment = segments.add_segment();
    segment->set_key(kNekowo);
    candidate = segment->add_candidate();
    candidate->value = "猫を";

    segment = segments.add_segment();
    segment->set_key(kItadaita);
    candidate = segment->add_candidate();
    candidate->value = "頂いた";

    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }

  composer_->InsertCharacterPreedit(kIberiko + kNekowo + kItadaita);
  EXPECT_TRUE(converter.Convert(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  // Here [イベリコ]|猫を|頂いた

  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();
  // Here イベリコ|[猫を]|頂いた

  {  // Initialization of CommitSegments.
    Segments segments;
    Segment* segment;
    converter::Candidate* candidate;

    segment = segments.add_segment();
    segment->set_key(kItadaita);
    candidate = segment->add_candidate();
    candidate->value = "頂いた";
    EXPECT_CALL(*mock_converter, CommitSegments(_, _))
        .WillOnce(DoAll(SetArgPointee<0>(segments), Return(true)));
  }
  size_t size;
  converter.CommitHeadToFocusedSegments(*composer_, Context::default_instance(),
                                        &size);
  // Here 頂いた
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_EQ(size, Util::CharsLen(kIberiko + kNekowo));
  EXPECT_TRUE(converter.IsActive());
}

TEST_F(EngineConverterTest, CommitHeadToFocusedSegmentsAtLastSegment) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  SetKamaboko(&segments);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";

  composer_->InsertCharacterPreedit(kKamabokono + kInbou);
  EXPECT_TRUE(converter.Convert(*composer_));
  // Here [かまぼこの]|陰謀

  converter.SegmentFocusRight();
  // Here かまぼこの|[陰謀]

  size_t size;
  // All the segments should be committed.
  converter.CommitHeadToFocusedSegments(*composer_, Context::default_instance(),
                                        &size);
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_EQ(size, 0);
  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, CommitConvertedBracketPairText) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  const std::string kKakko = "かっこ";

  {  // Initialize segments.
    segments.Clear();
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kKakko);
    candidate = segment->add_candidate();
    candidate->value = "（）";
    candidate->key = kKakko;
    candidate->content_key = kKakko;
    candidate = segment->add_candidate();
    candidate->value = "「」";
    candidate->key = kKakko;
    candidate->content_key = kKakko;
  }

  composer_->InsertCharacterPreedit(kKakko);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  std::vector<int> expected_indices = {0};
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());

  {  // Check the candidate list.
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& preedit = output.preedit();
    EXPECT_EQ(preedit.segment_size(), 1);
    EXPECT_EQ(preedit.segment(0).value(), kKakko);

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), "（）");
    EXPECT_FALSE(candidate_window.has_focused_index());
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  // FinishConversion is expected to return empty Segments.
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce(SetArgPointee<1>(Segments()));

  size_t committed_key_size = 0;
  converter.CommitSuggestionByIndex(1, *composer_, Context::default_instance(),
                                    &committed_key_size);
  expected_indices.clear();
  composer_->Reset();
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_FALSE(converter.IsActive());
  EXPECT_EQ(committed_key_size, EngineConverter::kConsumedAllCharacters);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), "「」");
    EXPECT_EQ(result.key(), kKakko);
    EXPECT_EQ(result.cursor_offset(), -1);
    EXPECT_EQ(GetState(converter), EngineConverterInterface::COMPOSITION);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, CommitPreedit) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  std::vector<int> expected_indices;
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  converter.CommitPreedit(*composer_, Context::default_instance());
  composer_->Reset();
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), kChars_Aiueo);
    EXPECT_EQ(result.key(), kChars_Aiueo);

    EXPECT_EQ(result.tokens_size(), 1);
    EXPECT_EQ(result.tokens(0).key(), kChars_Aiueo);
    EXPECT_EQ(result.tokens(0).value(), kChars_Aiueo);
    EXPECT_EQ(result.tokens(0).lid(), -1);
    EXPECT_EQ(result.tokens(0).rid(), -1);
  }
  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, CommitPreeditBracketPairText) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  std::vector<int> expected_indices;
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  composer_->InsertCharacterPreedit("（）");
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  converter.CommitPreedit(*composer_, Context::default_instance());
  composer_->Reset();
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), "（）");
    EXPECT_EQ(result.key(), "（）");
    EXPECT_EQ(result.cursor_offset(), -1);
  }

  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, ClearSegmentsBeforeSuggest) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Call Suggest() and sets the segments of converter to the following one.
  const Segments& segments = GetSegmentsTest();
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  composer_->InsertCharacterPreedit("てすと");
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);

  // Then, call Suggest() again. It should be called with brand new segments.
  Segments empty;
  EXPECT_CALL(*mock_converter,
              StartPrediction(_, Pointee(EqualsSegments(empty))))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
}

TEST_F(EngineConverterTest, PredictIsNotCalledInPredictionState) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Call Predict() and sets the segments of converter to the following one. By
  // calling Predict(), converter enters PREDICTION state.
  const Segments& segments = GetSegmentsTest();
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .WillOnce(DoAll(SetArgPointee<2>(segments), Return(true)));
  composer_->InsertCharacterPreedit("てすと");
  EXPECT_TRUE(converter.Predict(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);

  // Then, call Predict() again. PredictForRequest() is not called.
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .Times(0);
  EXPECT_CALL(*mock_converter, PrependCandidates(_, _, _))
      .WillOnce(SetArgPointee<2>(segments));
  EXPECT_TRUE(converter.Predict(*composer_));
}

TEST_F(EngineConverterTest, CommitSuggestionByIndex) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  {  // Initialize mock segments for suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->key = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->key = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  std::vector<int> expected_indices = {0};
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());

  {  // Check the candidate list
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& preedit = output.preedit();
    EXPECT_EQ(preedit.segment_size(), 1);
    EXPECT_EQ(preedit.segment(0).value(), kChars_Mo);

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozukusu);
    EXPECT_FALSE(candidate_window.has_focused_index());
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }

  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  // FinishConversion is expected to return empty Segments.
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce(SetArgPointee<1>(Segments()));

  size_t committed_key_size = 0;
  converter.CommitSuggestionByIndex(1, *composer_, Context::default_instance(),
                                    &committed_key_size);
  expected_indices.clear();
  composer_->Reset();
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_FALSE(converter.IsActive());
  EXPECT_EQ(committed_key_size, EngineConverter::kConsumedAllCharacters);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), kChars_Momonga);
    EXPECT_EQ(result.key(), kChars_Momonga);
    EXPECT_EQ(GetState(converter), EngineConverterInterface::COMPOSITION);
    EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  }
}

TEST_F(EngineConverterTest, CommitSuggestionById) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  {  // Initialize mock segments for suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->key = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->key = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);

  std::vector<int> expected_indices = {0};
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // FinishConversion is expected to return empty Segments.
  constexpr int kCandidateIndex = 1;
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce(SetArgPointee<1>(Segments()));
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, kCandidateIndex))
      .WillOnce(DoAll(SetArgPointee<0>(segments), Return(true)));
  size_t committed_key_size = 0;
  converter.CommitSuggestionById(kCandidateIndex, *composer_,
                                 Context::default_instance(),
                                 &committed_key_size);
  Mock::VerifyAndClearExpectations(&mock_converter);
  expected_indices.clear();
  composer_->Reset();
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_FALSE(converter.IsActive());
  EXPECT_EQ(committed_key_size, EngineConverter::kConsumedAllCharacters);
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), kChars_Momonga);
    EXPECT_EQ(result.key(), kChars_Momonga);
    EXPECT_EQ(GetState(converter), EngineConverterInterface::COMPOSITION);
  }
}

TEST_F(EngineConverterTest, PartialPrediction) {
  request_test_util::FillMobileRequest(request_.get());
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments1, segments2;
  Segments suggestion_segments;
  const std::string kChars_Kokode = "ここで";
  const std::string kChars_Hakimonowo = "はきものを";

  {  // Initialize mock segments for partial prediction
    Segment* segment = segments1.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Kokode);
    candidate = segment->add_candidate();
    candidate->value = "此処では";
    candidate->key = kChars_Kokode;
    candidate->content_key = kChars_Kokode;
    candidate->attributes = converter::Attribute::PARTIALLY_KEY_CONSUMED;
    candidate->consumed_key_size = Util::CharsLen(kChars_Kokode);
  }

  // Suggestion that matches to the same key by its prefix.
  // Should not be used by partial prediction.
  {
    Segment* segment = suggestion_segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Kokode);
    candidate = segment->add_candidate();
    candidate->value = "ここでは着物を";
    candidate->key = "ここではきものを";
    candidate->content_key = candidate->key;
    candidate = segment->add_candidate();
  }

  {  // Initialize mock segments for prediction
    Segment* segment = segments2.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Hakimonowo);
    candidate = segment->add_candidate();
    candidate->value = "此処では";
    candidate->key = kChars_Hakimonowo;
    candidate->content_key = kChars_Hakimonowo;
  }

  // "ここではきものを|"    ("|" is cursor position)
  composer_->InsertCharacterPreedit(kChars_Kokode + kChars_Hakimonowo);
  composer_->MoveCursorToEnd();
  // Prediction for "ここではきものを".
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(suggestion_segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  std::vector<int> expected_indices = {0};
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // "|ここではきものを"    ("|" is cursor position)
  composer_->MoveCursorTo(0);

  // Prediction for "ここではきものを".
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(suggestion_segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // "ここで|はきものを"    ("|" is cursor position)
  composer_->MoveCursorTo(3);

  // Partial prediction for "ここで"
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // commit partial suggestion
  size_t committed_key_size = 0;
  EXPECT_CALL(*mock_converter,
              CommitPartialSuggestionSegmentValue(_, _, _, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(segments2), Return(true)));
  converter.CommitSuggestionById(0, *composer_, Context::default_instance(),
                                 &committed_key_size);
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_EQ(committed_key_size, Util::CharsLen(kChars_Kokode));
  // Indices should be {0} since there is another segment.
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the result
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), "此処では");
    EXPECT_EQ(result.key(), kChars_Kokode);
    EXPECT_EQ(GetState(converter), EngineConverterInterface::SUGGESTION);
  }
}

TEST_F(EngineConverterTest, SuggestAndPredict) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  const Segments suggest_segments = []() {
    // Initialize mock segments for suggestion
    Segments segments;
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
    return segments;
  }();
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Action 1. Suggest()
  // ["もずくす", "ももんが"] will be suggested.
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(suggest_segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));

  Mock::VerifyAndClearExpectations(&mock_converter);

  std::vector<int> expected_indices = {0};
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {  // Check the candidate list
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_TRUE(output.candidate_window().has_footer());
#if defined(CHANNEL_DEV) && defined(GOOGLE_JAPANESE_INPUT_BUILD)
    EXPECT_FALSE(output.candidate_window().footer().has_label());
    EXPECT_TRUE(output.candidate_window().footer().has_sub_label());
#else   // CHANNEL_DEV && GOOGLE_JAPANESE_INPUT_BUILD
    EXPECT_TRUE(output.candidate_window().footer().has_label());
    EXPECT_FALSE(output.candidate_window().footer().has_sub_label());
#endif  // CHANNEL_DEV && GOOGLE_JAPANESE_INPUT_BUILD
    EXPECT_FALSE(output.candidate_window().footer().index_visible());
    EXPECT_FALSE(output.candidate_window().footer().logo_visible());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozukusu);
    EXPECT_FALSE(candidate_window.has_focused_index());
  }

  // Action 2. Predict()
  // ["もずくす", "ももんが"] will be shown as prediction.
  // "もずくす" is focused.
  //
  // Since Suggest() was called, the converter stores its results internally. In
  // this case, the prediction is not triggered.
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .Times(0);
  // b/417900855: Post processing should be called for the previous segments.
  // We have different rewriter set for prediction and suggestion.
  EXPECT_CALL(*mock_converter,
              PrependCandidates(
                  _, EqualsSegment(suggest_segments.conversion_segment(0)), _))
      .WillOnce(SetArgPointee<2>(suggest_segments));
  EXPECT_TRUE(converter.Predict(*composer_));

  Mock::VerifyAndClearExpectations(&mock_converter);

  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_FALSE(output.candidate_window().footer().has_label());
    EXPECT_TRUE(output.candidate_window().footer().index_visible());
    EXPECT_TRUE(output.candidate_window().footer().logo_visible());

    // Check the conversion
    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), kChars_Mozukusu);

    // Check the candidate list
    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    // Candidates should be the same as suggestion
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozukusu);
    EXPECT_EQ(candidate_window.candidate(1).value(), kChars_Momonga);
    EXPECT_TRUE(candidate_window.has_focused_index());
    EXPECT_EQ(candidate_window.focused_index(), 0);
  }

  // Action 3. CandidateNext()
  // "ももんが" is focused.

  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  Mock::VerifyAndClearExpectations(&mock_converter);

  // Action 4. CandidateNext()
  // Prediction is expanded.
  // converter returns:
  // ["もずくす", "ももんが", "もずく", "ももんが", "モンドリアン"]
  // output is deduped:
  // ["もずくす", "ももんが", "もずく", "モンドリアン"]
  // "もずく" is focused.
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 2))
      .WillOnce(Return(true));
  const Segments expanded_segments = []() {
    Segments segments;
    // Initialize mock segments for prediction
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    // From previous suggestion
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
    // From prediction
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozuku;
    candidate->content_key = kChars_Mozuku;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
    candidate = segment->add_candidate();
    candidate->value = "モンドリアン";
    candidate->content_key = "もんどりあん";
    return segments;
  }();
  EXPECT_CALL(*mock_converter,
              StartPredictionWithPreviousSuggestion(
                  _, EqualsSegment(suggest_segments.conversion_segment(0)), _))
      .WillRepeatedly(DoAll(SetArgPointee<2>(expanded_segments), Return(true)));
  converter.CandidateNext(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  expected_indices[0] += 2;
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  {
    // Check the candidate list
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    // Candidates should be merged with the previous suggestions.
    EXPECT_EQ(candidate_window.size(), 4);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozukusu);
    EXPECT_EQ(candidate_window.candidate(1).value(), kChars_Momonga);
    EXPECT_EQ(candidate_window.candidate(2).value(), kChars_Mozuku);
    EXPECT_EQ(candidate_window.candidate(3).value(), "モンドリアン");
    EXPECT_TRUE(candidate_window.has_focused_index());
  }

  // Action 5. CandidateNext()
  // "モンドリアン" is focused.
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 4))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  expected_indices[0] += 1;
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);

  // Action 6. Commit()
  // Commit "モンドリアン".
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 4))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));
  converter.Commit(*composer_, Context::default_instance());
  Mock::VerifyAndClearExpectations(&mock_converter);
  composer_->Reset();
  expected_indices.clear();
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {  // Check the submitted value
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Result& result = output.result();
    EXPECT_EQ(result.value(), "モンドリアン");
    EXPECT_EQ(result.key(), "もんどりあん");
  }

  // Action 7. Predict() (Next Word Prediction)
  // After commit, the state should be reset. Thus, calling prediction before
  // suggestion should trigger StartPrediction().
  const Segment kEmptySegment;
  const Segments nwp_segments = []() {
    Segments segments;
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    candidate = segment->add_candidate();
    candidate->value = "が";
    candidate->content_key = "が";
    candidate = segment->add_candidate();
    candidate->value = "の";
    candidate->content_key = "の";
    return segments;
  }();
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(
                                   _, EqualsSegment(kEmptySegment), _))
      .WillOnce(DoAll(SetArgPointee<2>(nwp_segments), Return(true)));
  expected_indices.push_back(0);
  EXPECT_TRUE(converter.Predict(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(converter.IsActive());
  EXPECT_SELECTED_CANDIDATE_INDICES_EQ(converter, expected_indices);
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    // Check the composition
    const commands::Preedit& composition = output.preedit();
    EXPECT_EQ(composition.segment_size(), 1);
    EXPECT_EQ(composition.segment(0).value(), "が");

    // Check the candidate list
    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    // Candidates should NOT be merged with the previous suggestions.
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), "が");
    EXPECT_EQ(candidate_window.candidate(1).value(), "の");
    EXPECT_TRUE(candidate_window.has_focused_index());
  }
}

TEST_F(EngineConverterTest, SuggestFillIncognitoCandidateWords) {
  Segments segments;
  {  // Initialize mock segments for suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // A matcher to test if the given conversion request sets incognito_mode().
  constexpr auto IsIncognitoConversionRequest = [](bool is_incognito) {
    return Property(&ConversionRequest::incognito_mode, Eq(is_incognito));
  };
  {
    request_->set_fill_incognito_candidate_words(false);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    EXPECT_CALL(*mock_converter,
                StartPrediction(IsIncognitoConversionRequest(false), _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_FALSE(output.has_incognito_candidate_words());
  }
  {
    request_->set_fill_incognito_candidate_words(true);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    EXPECT_CALL(*mock_converter,
                StartPrediction(IsIncognitoConversionRequest(false), _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    EXPECT_CALL(*mock_converter,
                StartPrediction(IsIncognitoConversionRequest(true), _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_TRUE(output.has_incognito_candidate_words());
  }
}

TEST_F(EngineConverterTest, SuggestFillIncognitoCandidateWordsEmptySegments) {
  Segments segments;
  {  // Initialize mock segments for suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // A matcher to test if the given conversion request sets incognito_mode().
  constexpr auto IsIncognitoConversionRequest = [](bool is_incognito) {
    return Property(&ConversionRequest::incognito_mode, Eq(is_incognito));
  };
  request_->set_fill_incognito_candidate_words(true);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Normal suggestion succeeds, but the incognito suggestion fails to produce
  // any candidates.  In this case |incognito_segments_| is left empty even
  // though the request asks to fill incognito candidate words.
  // FillOutput must not access out-of-bounds segments, and must not materialize
  // the field either, so has_incognito_candidate_words() stays false.
  EXPECT_CALL(*mock_converter,
              StartPrediction(IsIncognitoConversionRequest(false), _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_CALL(*mock_converter,
              StartPrediction(IsIncognitoConversionRequest(true), _))
      .WillOnce(Return(false));

  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_incognito_candidate_words());
}

TEST_F(EngineConverterTest, OnePhaseSuggestion) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  request_->set_mixed_conversion(true);
  Segments segments;
  {  // Initialize mock segments for suggestion (internally prediction)
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozuku;
    candidate->content_key = kChars_Mozuku;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
    candidate = segment->add_candidate();
    candidate->value = "モンドリアン";
    candidate->content_key = "もんどりあん";
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion (internally prediction)
  // Use "prediction" mock as this suggestion uses prediction internally.
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());

  {  // Check the candidate list
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.size(), 3);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozuku);
    EXPECT_EQ(candidate_window.candidate(1).value(), kChars_Momonga);
    EXPECT_EQ(candidate_window.candidate(2).value(), "モンドリアン");
    EXPECT_FALSE(candidate_window.has_focused_index());
  }
}

TEST_F(EngineConverterTest, SuppressSuggestionWhenNotRequested) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _)).Times(0);
  // No candidates should be visible because we are on password field.

  ConversionPreferences conversion_preferences =
      converter.conversion_preferences();
  conversion_preferences.request_suggestion = false;
  EXPECT_FALSE(converter.Suggest(*composer_, Context::default_instance(),
                                 conversion_preferences));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, SuppressSuggestionOnPasswordField) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->SetInputFieldType(Context::PASSWORD);
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _)).Times(0);

  // No candidates should be visible because we are on password field.
  EXPECT_FALSE(converter.Suggest(*composer_, Context::default_instance()));
  EXPECT_FALSE(IsCandidateListVisible(converter));
  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, AppendCandidateList) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  SetState(EngineConverterInterface::CONVERSION, &converter);
  converter.set_use_cascading_window(true);
  Segments segments;

  {
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());

    SetSegments(segments, &converter);
    AppendCandidateList(ConversionRequest::CONVERSION, &converter);
    const CandidateList& candidate_list = GetCandidateList(converter);
    // 3 == hiragana cand, katakana cand and sub candidate list.
    EXPECT_EQ(candidate_list.size(), 3);
    EXPECT_TRUE(candidate_list.focused());
    size_t sub_cand_list_count = 0;
    for (size_t i = 0; i < candidate_list.size(); ++i) {
      if (candidate_list.candidate(i).HasSubcandidateList()) {
        ++sub_cand_list_count;
      }
    }
    // Sub candidate list for T13N.
    EXPECT_EQ(sub_cand_list_count, 1);
  }
  {
    Segment* segment = segments.mutable_conversion_segment(0);
    converter::Candidate* candidate = segment->add_candidate();
    candidate->value = "あいうえお_2";
    // New meta candidates.
    // They should be ignored.
    std::vector<converter::Candidate>* meta_candidates =
        segment->mutable_meta_candidates();
    meta_candidates->clear();
    meta_candidates->resize(1);
    meta_candidates->at(0).value = "t13nValue";
    meta_candidates->at(0).content_value = "t13nValue";
    meta_candidates->at(0).content_key = segment->key();

    SetSegments(segments, &converter);
    AppendCandidateList(ConversionRequest::CONVERSION, &converter);
    const CandidateList& candidate_list = GetCandidateList(converter);
    // 4 == hiragana cand, katakana cand, hiragana cand2
    // and sub candidate list.
    EXPECT_EQ(candidate_list.size(), 4);
    EXPECT_TRUE(candidate_list.focused());
    size_t sub_cand_list_count = 0;
    std::set<int> id_set;
    for (size_t i = 0; i < candidate_list.size(); ++i) {
      if (candidate_list.candidate(i).HasSubcandidateList()) {
        ++sub_cand_list_count;
      } else {
        // No duplicate ids are expected.
        int id = candidate_list.candidate(i).id();
        // EXPECT_EQ(iterator, iterator) might cause compile error in specific
        // environment.
        EXPECT_TRUE(id_set.end() == id_set.find(id));
        id_set.insert(id);
      }
    }
    // Sub candidate list shouldn't be duplicated.
    EXPECT_EQ(sub_cand_list_count, 1);
  }
}

TEST_F(EngineConverterTest, AppendCandidateListForRequestTypes) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  SetState(EngineConverterInterface::SUGGESTION, &converter);
  Segments segments;

  {
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    SetSegments(segments, &converter);
    AppendCandidateList(ConversionRequest::SUGGESTION, &converter);
    const CandidateList& candidate_list = GetCandidateList(converter);
    EXPECT_FALSE(candidate_list.focused());
  }

  segments.Clear();
  {
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    SetSegments(segments, &converter);
    AppendCandidateList(ConversionRequest::PARTIAL_SUGGESTION, &converter);
    const CandidateList& candidate_list = GetCandidateList(converter);
    EXPECT_FALSE(candidate_list.focused());
  }

  segments.Clear();
  {
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    SetSegments(segments, &converter);
    AppendCandidateList(ConversionRequest::PARTIAL_PREDICTION, &converter);
    const CandidateList& candidate_list = GetCandidateList(converter);
    EXPECT_FALSE(candidate_list.focused());
  }
}

TEST_F(EngineConverterTest, ReloadConfig) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  SetAiueo(&segments);
  composer_->InsertCharacterPreedit("あいうえお");
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("aiueo");
  EXPECT_TRUE(converter.Convert(*composer_));
  converter.SetCandidateListVisible(true);

  {  // Set OperationPreferences
    converter.set_use_cascading_window(false);
    converter.set_selection_shortcut(config::Config::SHORTCUT_123456789);
    EXPECT_TRUE(IsCandidateListVisible(converter));
  }
  {  // Check the config update
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.candidate(0).annotation().shortcut(), "1");
    EXPECT_EQ(candidate_window.candidate(1).annotation().shortcut(), "2");
  }

  {  // Set OperationPreferences #2
    converter.set_use_cascading_window(false);
    converter.set_selection_shortcut(config::Config::NO_SHORTCUT);
  }
  {  // Check the config update
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_TRUE(candidate_window.candidate(0).annotation().shortcut().empty());
    EXPECT_TRUE(candidate_window.candidate(1).annotation().shortcut().empty());
  }
}

TEST_F(EngineConverterTest, OutputAllCandidateWords) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  SetKamaboko(&segments);
  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";
  composer_->InsertCharacterPreedit(kKamabokono + kInbou);
  FillT13Ns(&segments, composer_.get());

  commands::Output output;

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Convert(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  {
    ASSERT_TRUE(converter.IsActive());
    EXPECT_FALSE(IsCandidateListVisible(converter));

    output.Clear();
    converter.PopOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());
    EXPECT_TRUE(output.has_all_candidate_words());

    EXPECT_EQ(output.all_candidate_words().focused_index(), 0);
    EXPECT_EQ(output.all_candidate_words().category(), commands::CONVERSION);
    // [ "かまぼこの", "カマボコの", "カマボコノ" (t13n), "かまぼこの" (t13n),
    //   "ｶﾏﾎﾞｺﾉ" (t13n) ]
    EXPECT_EQ(output.all_candidate_words().candidates_size(), 5);
  }

  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  {
    ASSERT_TRUE(converter.IsActive());
    EXPECT_TRUE(IsCandidateListVisible(converter));

    output.Clear();
    converter.PopOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());
    EXPECT_TRUE(output.has_all_candidate_words());

    EXPECT_EQ(output.all_candidate_words().focused_index(), 1);
    EXPECT_EQ(output.all_candidate_words().category(), commands::CONVERSION);
    // [ "かまぼこの", "カマボコの", "カマボコノ" (t13n), "かまぼこの" (t13n),
    //   "ｶﾏﾎﾞｺﾉ" (t13n) ]
    EXPECT_EQ(output.all_candidate_words().candidates_size(), 5);
  }

  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();
  Mock::VerifyAndClearExpectations(&mock_converter);
  {
    ASSERT_TRUE(converter.IsActive());
    EXPECT_FALSE(IsCandidateListVisible(converter));

    output.Clear();
    converter.PopOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());
    EXPECT_TRUE(output.has_all_candidate_words());

    EXPECT_EQ(output.all_candidate_words().focused_index(), 0);
    EXPECT_EQ(output.all_candidate_words().category(), commands::CONVERSION);
    // [ "陰謀", "印房", "インボウ" (t13n), "いんぼう" (t13n), "ｲﾝﾎﾞｳ" (t13n) ]
    EXPECT_EQ(output.all_candidate_words().candidates_size(), 5);
  }
}

TEST_F(EngineConverterTest, GetPreeditAndGetConversion) {
  Segments segments;

  Segment* segment;
  converter::Candidate* candidate;

  segment = segments.add_segment();
  segment->set_segment_type(Segment::HISTORY);
  segment->set_key("[key:history1]");
  candidate = segment->add_candidate();
  candidate->content_key = "[content_key:history1-1]";
  candidate = segment->add_candidate();
  candidate->content_key = "[content_key:history1-2]";

  segment = segments.add_segment();
  segment->set_segment_type(Segment::FREE);
  segment->set_key("[key:conversion1]");
  candidate = segment->add_candidate();
  candidate->key = "[key:conversion1-1]";
  candidate->content_key = "[content_key:conversion1-1]";
  candidate->value = "[value:conversion1-1]";
  candidate->content_value = "[content_value:conversion1-1]";
  candidate = segment->add_candidate();
  candidate->key = "[key:conversion1-2]";
  candidate->content_key = "[content_key:conversion1-2]";
  candidate->value = "[value:conversion1-2]";
  candidate->content_value = "[content_value:conversion1-2]";
  {
    // PREDICTION
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
        .WillOnce(DoAll(SetArgPointee<2>(segments), Return(true)));
    EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
        .WillOnce(Return(true));
    converter.Predict(*composer_);
    converter.CandidateNext(*composer_);
    std::string preedit;
    GetPreedit(converter, 0, 1, &preedit);
    EXPECT_EQ(preedit, "[content_key:conversion1-2]");
    std::string conversion;
    GetConversion(converter, 0, 1, &conversion);
    EXPECT_EQ(conversion, "[value:conversion1-2]");
  }
  {
    // SUGGESTION
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    converter.Suggest(*composer_, Context::default_instance());
    std::string preedit;
    GetPreedit(converter, 0, 1, &preedit);
    EXPECT_EQ(preedit, "[content_key:conversion1-1]");
    std::string conversion;
    GetConversion(converter, 0, 1, &conversion);
    EXPECT_EQ(conversion, "[value:conversion1-1]");
  }
  segment = segments.add_segment();
  segment->set_segment_type(Segment::FREE);
  segment->set_key("[key:conversion2]");
  candidate = segment->add_candidate();
  candidate->key = "[key:conversion2-1]";
  candidate->content_key = "[content_key:conversion2-1]";
  candidate->value = "[value:conversion2-1]";
  candidate->content_value = "[content_value:conversion2-1]";
  candidate = segment->add_candidate();
  candidate->key = "[key:conversion2-2]";
  candidate->content_key = "[content_key:conversion2-2]";
  candidate->value = "[value:conversion2-2]";
  candidate->content_value = "[content_value:conversion2-2]";
  {
    // CONVERSION
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
        .WillOnce(Return(true));
    converter.Convert(*composer_);
    converter.CandidateNext(*composer_);
    std::string preedit;
    GetPreedit(converter, 0, 2, &preedit);
    EXPECT_EQ(preedit, "[key:conversion1][key:conversion2]");
    std::string conversion;
    GetConversion(converter, 0, 2, &conversion);
    EXPECT_EQ(conversion, "[value:conversion1-2][value:conversion2-1]");
  }
}

TEST_F(EngineConverterTest, GetAndSetSegments) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;

  // Set history segments.
  const std::string kHistoryInput[] = {"車で", "行く"};
  for (size_t i = 0; i < std::size(kHistoryInput); ++i) {
    Segment* segment = segments.add_segment();
    segment->set_segment_type(Segment::HISTORY);
    converter::Candidate* candidate = segment->add_candidate();
    candidate->value = kHistoryInput[i];
  }
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce(SetArgPointee<1>(segments));
  converter.CommitPreedit(*composer_, Context::default_instance());

  Segments src;
  GetSegments(converter, &src);
  ASSERT_EQ(src.history_segments_size(), 2);
  EXPECT_EQ(src.history_segment(0).candidate(0).value, "車で");
  EXPECT_EQ(src.history_segment(1).candidate(0).value, "行く");

  src.mutable_history_segment(0)->mutable_candidate(0)->value = "歩いて";
  Segment* segment = src.add_segment();
  segment->set_segment_type(Segment::FREE);
  converter::Candidate* candidate = segment->add_candidate();
  candidate->value = "?";

  SetSegments(src, &converter);

  Segments dest;
  GetSegments(converter, &dest);

  ASSERT_EQ(dest.history_segments_size(), 2);
  ASSERT_EQ(dest.conversion_segments_size(), 1);
  EXPECT_EQ(dest.history_segment(0).candidate(0).value,
            src.history_segment(0).candidate(0).value);
  EXPECT_EQ(dest.history_segment(1).candidate(0).value,
            src.history_segment(1).candidate(0).value);
  EXPECT_EQ(dest.history_segment(2).candidate(0).value,
            src.history_segment(2).candidate(0).value);
}

TEST_F(EngineConverterTest, Clone) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter src(mock_converter, request_, config_);

  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";
  const std::string kInbouKanji = "陰謀";

  {  // create source converter
    Segments segments;
    SetKamaboko(&segments);

    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillRepeatedly(DoAll(SetArgPointee<1>(segments), Return(true)));

    src.set_use_cascading_window(false);
    src.set_selection_shortcut(config::Config::SHORTCUT_123456789);
  }

  {  // validation
    // Copy and validate
    std::unique_ptr<EngineConverter> dest(src.Clone());
    ASSERT_TRUE(dest.get() != nullptr);
    ExpectSameEngineConverter(src, *dest);

    // Convert source
    EXPECT_TRUE(src.Convert(*composer_));
    EXPECT_TRUE(src.IsActive());

    // Convert destination and validate
    EXPECT_TRUE(dest->Convert(*composer_));
    ExpectSameEngineConverter(src, *dest);

    // Copy converted and validate
    dest.reset(src.Clone());
    ASSERT_TRUE(dest.get() != nullptr);
    ExpectSameEngineConverter(src, *dest);
  }
}

// Suggest() in the suggestion state was not accepted.  (http://b/1948334)
TEST_F(EngineConverterTest, Issue1948334) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  {  // Initialize mock segments for the first suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }
  composer_->InsertCharacterPreedit(kChars_Mo);

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillRepeatedly(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(converter.IsActive());

  segments.Clear();
  {  // Initialize mock segments for the second suggestion
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("もず");
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozukusu;
    candidate->content_key = kChars_Mozukusu;
  }
  composer_->InsertCharacterPreedit("もず");

  // Suggestion
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillRepeatedly(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(converter.IsActive());

  {  // Check the candidate list
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    // Candidates should be merged with the previous suggestions.
    EXPECT_EQ(candidate_window.size(), 1);
    EXPECT_EQ(candidate_window.candidate(0).value(), kChars_Mozukusu);
    EXPECT_FALSE(candidate_window.has_focused_index());
  }
}

TEST_F(EngineConverterTest, Issue1960362) {
  // Testcase against http://b/1960362, a candidate list was not
  // updated when ConvertToTransliteration changed the size of segments.

  table_->AddRule("zyu", "ZYU", "");
  table_->AddRule("jyu", "ZYU", "");
  table_->AddRule("tt", "XTU", "t");
  table_->AddRule("ta", "TA", "");

  composer_->InsertCharacter("j");
  composer_->InsertCharacter("y");
  composer_->InsertCharacter("u");
  composer_->InsertCharacter("t");

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* segment;
    converter::Candidate* candidate;

    segment = segments.add_segment();
    segment->set_key("ZYU");
    candidate = segment->add_candidate();
    candidate->value = "[ZYU]";
    candidate->content_key = "[ZYU]";

    segment = segments.add_segment();
    segment->set_key("t");
    candidate = segment->add_candidate();
    candidate->value = "[t]";
    candidate->content_key = "[t]";
  }

  Segments resized_segments;
  {
    Segment* segment = resized_segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("ZYUt");
    candidate = segment->add_candidate();
    candidate->value = "[ZYUt]";
    candidate->content_key = "[ZYUt]";
  }
  FillT13Ns(&segments, composer_.get());
  FillT13Ns(&resized_segments, composer_.get());

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillRepeatedly(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, _, _))
      .WillRepeatedly(DoAll(SetArgPointee<0>(resized_segments), Return(true)));
  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));
  EXPECT_FALSE(IsCandidateListVisible(converter));

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_result());
  EXPECT_TRUE(output.has_preedit());
  EXPECT_FALSE(output.has_candidate_window());

  const commands::Preedit& conversion = output.preedit();
  EXPECT_EQ(conversion.segment(0).value(), "jyut");
}

TEST_F(EngineConverterTest, Issue1978201) {
  // This is a unittest against http://b/1978201
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  composer_->InsertCharacterPreedit(kChars_Mo);

  {  // Initialize mock segments for prediction
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key(kChars_Mo);
    candidate = segment->add_candidate();
    candidate->value = kChars_Mozuku;
    candidate->content_key = kChars_Mozuku;
    candidate = segment->add_candidate();
    candidate->value = kChars_Momonga;
    candidate->content_key = kChars_Momonga;
  }

  // Prediction
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .WillRepeatedly(DoAll(SetArgPointee<2>(segments), Return(true)));

  EXPECT_TRUE(converter.Predict(*composer_));
  EXPECT_TRUE(converter.IsActive());

  {  // Check the conversion
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), kChars_Mozuku);
  }

  // Meaningless segment manipulations.
  converter.SegmentWidthShrink(*composer_);
  converter.SegmentFocusLeft();
  converter.SegmentFocusLast();

  {  // Check the conversion again
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), kChars_Mozuku);
  }
}

TEST_F(EngineConverterTest, Issue1981020) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  // "〜〜〜〜" U+301C * 4
  const std::string wave_dash_301c = "〜〜〜〜";
  composer_->InsertCharacterPreedit(wave_dash_301c);
  Segments segments;
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce(SaveArgPointee<1>(&segments));
  converter.CommitPreedit(*composer_, Context::default_instance());

#ifdef _WIN32
  // "～～～～" U+FF5E * 4
  const std::string fullwidth_tilde_ff5e = "～～～～";
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value,
            fullwidth_tilde_ff5e);
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).content_value,
            fullwidth_tilde_ff5e);
#else   // _WIN32
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).value, wave_dash_301c);
  EXPECT_EQ(segments.conversion_segment(0).candidate(0).content_value,
            wave_dash_301c);
#endif  // _WIN32
}

TEST_F(EngineConverterTest, Issue2029557) {
  // Unittest against http://b/2029557
  // a<tab><F6> raised a DCHECK error.
  auto mock_converter = std::make_shared<MockConverter>();

  EngineConverter converter(mock_converter, request_, config_);
  // Composition (as "a")
  composer_->InsertCharacterPreedit("a");

  // Prediction (as <tab>)
  Segments segments;
  SetAiueo(&segments);
  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .WillOnce(DoAll(SetArgPointee<2>(segments), Return(true)));
  EXPECT_TRUE(converter.Predict(*composer_));
  EXPECT_TRUE(converter.IsActive());

  // Transliteration (as <F6>)
  segments.Clear();
  Segment* segment = segments.add_segment();
  segment->set_key("a");
  converter::Candidate* candidate = segment->add_candidate();
  candidate->value = "a";

  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HIRAGANA));
  EXPECT_TRUE(converter.IsActive());
}

TEST_F(EngineConverterTest, Issue2031986) {
  // Unittest against http://b/2031986
  // aaaaa<Shift+Enter> raised a CRT error.
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  {  // Initialize a suggest result triggered by "aaaa".
    Segments segments;
    Segment* segment = segments.add_segment();
    segment->set_key("aaaa");
    converter::Candidate* candidate;
    candidate = segment->add_candidate();
    candidate->value = "AAAA";
    candidate = segment->add_candidate();
    candidate->value = "Aaaa";
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  }
  // Get suggestion
  composer_->InsertCharacterPreedit("aaaa");
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  EXPECT_TRUE(converter.IsActive());

  {  // Initialize no suggest result triggered by "aaaaa".
    Segments segments;
    Segment* segment = segments.add_segment();
    segment->set_key("aaaaa");
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(false)));
  }
  // Hide suggestion
  composer_->InsertCharacterPreedit("a");
  EXPECT_FALSE(converter.Suggest(*composer_, Context::default_instance()));
  EXPECT_FALSE(converter.IsActive());
}

TEST_F(EngineConverterTest, Issue2040116) {
  // Unittest against http://b/2040116
  //
  // It happens when the first Predict returns results but the next
  // MaybeExpandPrediction does not return any results.  That's a
  // trick by GoogleSuggest.
  auto mock_converter = std::make_shared<MockConverter>();

  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterPreedit("G");

  {
    // Initialize no predict result.
    Segments segments;
    Segment* segment = segments.add_segment();
    segment->set_key("G");
    EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
        .WillOnce(DoAll(SetArgPointee<2>(segments), Return(false)));
  }
  // Get prediction
  EXPECT_FALSE(converter.Predict(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_FALSE(converter.IsActive());

  {
    // Initialize a suggest result triggered by "G".
    Segments segments;
    Segment* segment = segments.add_segment();
    segment->set_key("G");
    converter::Candidate* candidate;
    candidate = segment->add_candidate();
    candidate->value = "GoogleSuggest";
    EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
        .WillOnce(DoAll(SetArgPointee<2>(segments), Return(true)));
  }
  // Get prediction again
  EXPECT_TRUE(converter.Predict(*composer_));
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(converter.IsActive());

  {  // Check the conversion.
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "GoogleSuggest");
  }

  {
    // Initialize no predict result triggered by "G".  It's possible
    // by Google Suggest.
    Segments segments;
    Segment* segment = segments.add_segment();
    segment->set_key("G");
    EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
        .Times(0);
  }
  // Hide prediction
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 0));
  converter.CandidateNext(*composer_);
  Mock::VerifyAndClearExpectations(&mock_converter);
  EXPECT_TRUE(converter.IsActive());

  {  // Check the conversion.
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::Preedit& conversion = output.preedit();
    EXPECT_EQ(conversion.segment_size(), 1);
    EXPECT_EQ(conversion.segment(0).value(), "GoogleSuggest");

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.candidate_size(), 1);
  }
}

TEST_F(EngineConverterTest, GetReadingText) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  const char* kKanjiAiueo = "阿伊宇江於";
  // Set up Segments for reverse conversion.
  Segments reverse_segments;
  Segment* segment;
  segment = reverse_segments.add_segment();
  segment->set_key(kKanjiAiueo);
  converter::Candidate* candidate;
  candidate = segment->add_candidate();
  // For reverse conversion, key is the original kanji string.
  candidate->key = kKanjiAiueo;
  candidate->value = kChars_Aiueo;
  EXPECT_CALL(*mock_converter,
              StartReverseConversion(_, absl::string_view(kKanjiAiueo)))
      .WillOnce(DoAll(SetArgPointee<0>(reverse_segments), Return(true)));
  std::string reading;
  EXPECT_TRUE(converter.GetReadingText(kKanjiAiueo, &reading));
  EXPECT_EQ(reading, kChars_Aiueo);
}

TEST_F(EngineConverterTest, ZeroQuerySuggestion) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Set up a mock suggestion result.
  Segments segments;
  Segment* segment;
  segment = segments.add_segment();
  segment->set_key("");
  segment->add_candidate()->value = "search";
  segment->add_candidate()->value = "input";
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  EXPECT_TRUE(composer_->Empty());
  EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
  EXPECT_TRUE(IsCandidateListVisible(converter));
  EXPECT_TRUE(converter.IsActive());

  {  // Check the output
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_FALSE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    const commands::CandidateWindow& candidate_window =
        output.candidate_window();
    EXPECT_EQ(candidate_window.size(), 2);
    EXPECT_EQ(candidate_window.candidate(0).value(), "search");
    EXPECT_EQ(candidate_window.candidate(1).value(), "input");
  }
}

TEST(EngineConverterResetTest, Reset) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter);
  EXPECT_CALL(*mock_converter, ResetConversion(_));
  converter.Reset();
}

TEST(EngineConverterRevertTest, Revert) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter);
  EXPECT_CALL(*mock_converter, RevertConversion(_));
  converter.Revert();
}

TEST_F(EngineConverterTest, DeleteCandidateFromHistory) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  EXPECT_CALL(*mock_converter, DeleteCandidateFromHistory(_, _, _))
      .WillRepeatedly(Return(true));

  // No valid segments / focused candidate list
  EXPECT_FALSE(converter.DeleteCandidateFromHistory(std::nullopt));
  EXPECT_FALSE(converter.DeleteCandidateFromHistory(1));

  {
    // Set segments
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit(kChars_Aiueo);
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    converter.Convert(*composer_);
  }
  EXPECT_TRUE(converter.DeleteCandidateFromHistory(std::nullopt));
  EXPECT_TRUE(converter.DeleteCandidateFromHistory(1));
  // Invalid candidate id
  EXPECT_FALSE(converter.DeleteCandidateFromHistory(-100));
}

TEST_F(EngineConverterTest, CommitHead) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  composer_->InsertCharacterPreedit(kChars_Aiueo);

  size_t committed_size;
  converter.CommitHead(1, *composer_, &committed_size);
  EXPECT_EQ(committed_size, 1);
  composer_->DeleteAt(0);

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_result());
  EXPECT_FALSE(output.has_candidate_window());

  const commands::Result& result = output.result();
  EXPECT_EQ(result.value(), "あ");
  EXPECT_EQ(result.key(), "あ");
  std::string preedit = composer_->GetStringForPreedit();
  EXPECT_EQ(preedit, "いうえお");

  converter.CommitHead(3, *composer_, &committed_size);
  EXPECT_EQ(committed_size, 3);
  composer_->DeleteAt(0);
  composer_->DeleteAt(0);
  composer_->DeleteAt(0);
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_result());
  EXPECT_FALSE(output.has_candidate_window());

  const commands::Result& result2 = output.result();
  EXPECT_EQ(result2.value(), "いうえ");
  EXPECT_EQ(result2.key(), "いうえ");
  preedit = composer_->GetStringForPreedit();
  EXPECT_EQ(preedit, "お");
}

TEST_F(EngineConverterTest, CommandCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Segments segments;
  SetAiueo(&segments);
  composer_->InsertCharacterPreedit("あいうえお");
  FillT13Ns(&segments, composer_.get());
  // set COMMAND_CANDIDATE.
  SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Convert(*composer_));

  converter.Commit(*composer_, Context::default_instance());
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_result());
}

TEST_F(EngineConverterTest, CommandCandidateWithCommitCommands) {
  const std::string kKamabokono = "かまぼこの";
  const std::string kInbou = "いんぼう";
  composer_->InsertCharacterPreedit(kKamabokono + kInbou);

  {
    // The first candidate is a command candidate, so
    // CommitFirstSegment resets all conversion.
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    Segments segments;
    SetKamaboko(&segments);
    SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    converter.Convert(*composer_);

    size_t committed_size = 0;
    converter.CommitFirstSegment(*composer_, Context::default_instance(),
                                 &committed_size);
    EXPECT_EQ(committed_size, 0);

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(converter.IsActive());
    EXPECT_FALSE(output.has_result());
  }

  {
    // The second candidate is a command candidate, so
    // CommitFirstSegment commits all conversion.
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    Segments segments;
    SetKamaboko(&segments);
    SetCommandCandidate(&segments, 1, 0, converter::Candidate::DEFAULT_COMMAND);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    converter.Convert(*composer_);

    size_t committed_size = 0;
    converter.CommitFirstSegment(*composer_, Context::default_instance(),
                                 &committed_size);
    EXPECT_EQ(committed_size, Util::CharsLen(kKamabokono));

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(converter.IsActive());
    EXPECT_TRUE(output.has_result());
  }

  {
    // The selected suggestion with Id is a command candidate.
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    converter.Suggest(*composer_, Context::default_instance());

    size_t committed_size = 0;
    EXPECT_FALSE(converter.CommitSuggestionById(
        0, *composer_, Context::default_instance(), &committed_size));
    EXPECT_EQ(committed_size, 0);
  }

  {
    // The selected suggestion with Index is a command candidate.
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 1, converter::Candidate::DEFAULT_COMMAND);
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    converter.Suggest(*composer_, Context::default_instance());

    size_t committed_size = 0;
    EXPECT_FALSE(converter.CommitSuggestionByIndex(
        1, *composer_, Context::default_instance(), &committed_size));
    EXPECT_EQ(committed_size, 0);
  }
}

TEST_F(EngineConverterTest, ExecuteCommandCandidate) {
  // Enable Incognito mode
  {
    config_->set_incognito_mode(false);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0,
                        converter::Candidate::ENABLE_INCOGNITO_MODE);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // The config in the |output| has the updated value, but |config_| keeps
    // the previous value.
    EXPECT_TRUE(output.has_config());
    EXPECT_TRUE(output.config().incognito_mode());
    EXPECT_FALSE(config_->incognito_mode());
  }

  // Disable Incognito mode
  {
    config_->set_incognito_mode(false);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0,
                        converter::Candidate::DISABLE_INCOGNITO_MODE);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // The config in the |output| has the updated value, but |config_| keeps
    // the previous value.
    EXPECT_TRUE(output.has_config());
    EXPECT_FALSE(output.config().incognito_mode());
    EXPECT_FALSE(config_->incognito_mode());
  }

  // Enable Presentation mode
  {
    config_->set_presentation_mode(false);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0,
                        converter::Candidate::ENABLE_PRESENTATION_MODE);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // The config in the |output| has the updated value, but |config_| keeps
    // the previous value.
    EXPECT_TRUE(output.has_config());
    EXPECT_TRUE(output.config().presentation_mode());
    EXPECT_FALSE(config_->presentation_mode());
  }

  // Disable Presentation mode
  {
    config_->set_incognito_mode(true);
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0,
                        converter::Candidate::DISABLE_PRESENTATION_MODE);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // The config in the |output| has the updated value, but |config_| keeps
    // the previous value.
    EXPECT_TRUE(output.has_config());
    EXPECT_FALSE(output.config().presentation_mode());
    EXPECT_FALSE(config_->presentation_mode());
  }

  // MoGRU Profile Switch Command Candidate
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
    segments.mutable_conversion_segment(0)->mutable_candidate(0)->value =
        "Mozenz: プロファイル切替 [business]";
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // Verify config was updated
    const std::string config_path =
        config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
    const auto cfg = config::GruConfigManager::LoadConfig(config_path);
    EXPECT_EQ(cfg.current_profile, "business");
  }

  // MoGRU App Profile Registration Command Candidate
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Segments segments;
    SetAiueo(&segments);
    SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
    segments.mutable_conversion_segment(0)->mutable_candidate(0)->value =
        "Mozenz: 現在のアプリ (slack) を [business] に登録";
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    composer_->InsertCharacterPreedit(kChars_Aiueo);
    EXPECT_TRUE(converter.Convert(*composer_));

    converter.Commit(*composer_, Context::default_instance());
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());

    // Verify app profile map was updated and app profile switching was enabled
    const std::string config_path =
        config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
    const auto cfg = config::GruConfigManager::LoadConfig(config_path);
    EXPECT_TRUE(cfg.enable_app_profile_switching);
    EXPECT_EQ(config::GruConfigManager::DetectProfileFromApplication("slack", cfg), "business");
  }

  // MoGRU Instant Mode Toggle Command Candidate (on non-default & app-switched profile)
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    Context slack_ctx;
    slack_ctx.set_application_name("slack");

    // 1. Toggle ON while active profile is "business" (via current_profile + slack -> business)
    {
      Segments segments;
      SetAiueo(&segments);
      SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
      segments.mutable_conversion_segment(0)->mutable_candidate(0)->value =
          "Mozenz: インスタント速習モード ON";
      EXPECT_CALL(*mock_converter, StartConversion(_, _))
          .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

      composer_->InsertCharacterPreedit(kChars_Aiueo);
      EXPECT_TRUE(converter.Convert(*composer_));
      converter.Commit(*composer_, slack_ctx);

      const std::string config_path =
          config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
      const auto cfg = config::GruConfigManager::LoadConfig(config_path);
      EXPECT_TRUE(
          config::GruConfigManager::GetEffectiveProfileConfig(cfg, "business")
              .enable_instant_mode);
    }

    // 2. Toggle OFF while active profile is "business"
    {
      Segments segments;
      SetAiueo(&segments);
      SetCommandCandidate(&segments, 0, 0, converter::Candidate::DEFAULT_COMMAND);
      segments.mutable_conversion_segment(0)->mutable_candidate(0)->value =
          "Mozenz: インスタント速習モード OFF";
      EXPECT_CALL(*mock_converter, StartConversion(_, _))
          .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

      composer_->InsertCharacterPreedit(kChars_Aiueo);
      EXPECT_TRUE(converter.Convert(*composer_));
      converter.Commit(*composer_, slack_ctx);

      const std::string config_path =
          config::GruConfigManager::ResolveConfigFilePath("", /*allow_in_test=*/true);
      const auto cfg = config::GruConfigManager::LoadConfig(config_path);
      EXPECT_FALSE(
          config::GruConfigManager::GetEffectiveProfileConfig(cfg, "business")
              .enable_instant_mode);
    }
  }
}

TEST_F(EngineConverterTest, PropagateConfigToRenderer) {
  // Disable information_list_config()
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

    commands::Output output;
    composer_->InsertCharacterPreedit(kChars_Aiueo);
    converter.Convert(*composer_);

    EXPECT_FALSE(IsCandidateListVisible(converter));
    output.Clear();
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_config());

    converter.CandidateNext(*composer_);
    EXPECT_TRUE(IsCandidateListVisible(converter));
    output.Clear();
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_config());
  }
}

TEST_F(EngineConverterTest, ConversionFail) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Conversion fails.
  {
    // segments doesn't have any candidates.
    Segments segments;
    segments.add_segment()->set_key(kChars_Aiueo);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(false)));
    composer_->InsertCharacterPreedit(kChars_Aiueo);

    // Falls back to composition state.
    EXPECT_FALSE(converter.Convert(*composer_));
    Mock::VerifyAndClearExpectations(&mock_converter);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_TRUE(converter.CheckState(EngineConverterInterface::COMPOSITION));

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());
    EXPECT_FALSE(IsCandidateListVisible(converter));
  }

  composer_->Reset();

  // Suggestion succeeds and conversion fails.
  {
    Segments segments;
    SetAiueo(&segments);
    EXPECT_CALL(*mock_converter, StartPrediction(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
    composer_->InsertCharacterPreedit(kChars_Aiueo);

    EXPECT_TRUE(converter.Suggest(*composer_, Context::default_instance()));
    Mock::VerifyAndClearExpectations(&mock_converter);
    EXPECT_TRUE(IsCandidateListVisible(converter));
    EXPECT_TRUE(converter.CheckState(EngineConverterInterface::SUGGESTION));

    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_TRUE(output.has_candidate_window());

    segments.Clear();
    output.Clear();

    // segments doesn't have any candidates.
    segments.add_segment()->set_key(kChars_Aiueo);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segments), Return(false)));

    // Falls back to composition state.
    EXPECT_FALSE(converter.Convert(*composer_));
    Mock::VerifyAndClearExpectations(&mock_converter);
    EXPECT_FALSE(IsCandidateListVisible(converter));
    EXPECT_TRUE(converter.CheckState(EngineConverterInterface::COMPOSITION));

    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());
  }
}

TEST_F(EngineConverterTest, ResetByClientRevision) {
  const int32_t kRevision = 0x1234;

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  Context context;

  // Initialize the session converter with given context age.
  EXPECT_CALL(*mock_converter, ResetConversion(_));
  context.set_revision(kRevision);
  converter.OnStartComposition(context);
  EXPECT_CALL(*mock_converter, RevertConversion(_));
  converter.Revert();

  // OnStartComposition with different context age causes Reset()
  EXPECT_CALL(*mock_converter, ResetConversion(_));
  context.set_revision(kRevision + 1);
  converter.OnStartComposition(context);
}

TEST_F(EngineConverterTest, ResetByPrecedingText) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // no preceding_text -> Reset should not be called.
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    for (Segment& segment : segments) {
      segment.set_segment_type(Segment::HISTORY);
    }
    SetSegments(segments, &converter);
    converter.OnStartComposition(Context::default_instance());
    EXPECT_CALL(*mock_converter, RevertConversion(_));
    converter.Revert();
  }

  // preceding_text == history_segments -> Reset should not be called.
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    for (Segment& segment : segments) {
      segment.set_segment_type(Segment::HISTORY);
    }
    SetSegments(segments, &converter);
    Context context;
    context.set_preceding_text(kChars_Aiueo);
    converter.OnStartComposition(context);
    EXPECT_CALL(*mock_converter, RevertConversion(_));
    converter.Revert();
  }

  // preceding_text == "" && history_segments != "" -> Reset should be called.
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    for (Segment& segment : segments) {
      segment.set_segment_type(Segment::HISTORY);
    }
    SetSegments(segments, &converter);
    Context context;
    context.set_preceding_text("");
    EXPECT_CALL(*mock_converter, ResetConversion(_));
    converter.OnStartComposition(context);
    EXPECT_CALL(*mock_converter, RevertConversion(_));
    converter.Revert();
  }

  // preceding_text != "" && preceding_text.EndsWith(history_segments).
  //    -> Reset should not be called.
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    for (Segment& segment : segments) {
      segment.set_segment_type(Segment::HISTORY);
    }
    SetSegments(segments, &converter);
    Context context;
    context.set_preceding_text(kChars_Aiueo);
    converter.OnStartComposition(context);
  }

  // preceding_text != "" && history_segments.EndsWith(preceding_text).
  //    -> Reset should not be called.
  {
    Segments segments;
    SetAiueo(&segments);
    composer_->InsertCharacterPreedit("あいうえお");
    FillT13Ns(&segments, composer_.get());
    for (Segment& segment : segments) {
      segment.set_segment_type(Segment::HISTORY);
    }
    SetSegments(segments, &converter);
    Context context;
    context.set_preceding_text(kChars_Aiueo);
    converter.OnStartComposition(context);
    EXPECT_CALL(*mock_converter, RevertConversion(_));
    converter.Revert();
  }
}

TEST_F(EngineConverterTest, ReconstructHistoryByPrecedingText) {
  constexpr uint16_t kId = 1234;
  constexpr char kKey[] = "1";
  constexpr char kValue[] = "1";

  // Set up the result which mock_converter.ReconstructHistory() returns.
  Segments mock_result;
  {
    Segment* segment = mock_result.add_segment();
    segment->set_key(kKey);
    segment->set_segment_type(Segment::HISTORY);
    converter::Candidate* candidate = segment->push_back_candidate();
    candidate->rid = kId;
    candidate->lid = kId;
    candidate->content_key = kKey;
    candidate->key = kKey;
    candidate->content_value = kValue;
    candidate->value = kValue;
    candidate->attributes = converter::Attribute::NO_LEARNING;
  }

  // With revision
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    EXPECT_CALL(*mock_converter, ReconstructHistory(_, absl::string_view(kKey)))
        .WillOnce(DoAll(SetArgPointee<0>(mock_result), Return(true)));

    Context context;
    context.set_revision(0);
    context.set_preceding_text(kKey);
    // History segments should be reconstructed by this call.
    converter.OnStartComposition(context);
    EXPECT_THAT(GetSegments(converter), EqualsSegments(mock_result));

    // Increment the revision. Since the history segments for kKey was already
    // constructed, ReconstructHistory should not be called.
    context.set_revision(1);
    context.set_preceding_text(kKey);
    converter.OnStartComposition(context);
  }

  // Without revision
  {
    auto mock_converter = std::make_shared<MockConverter>();
    EngineConverter converter(mock_converter, request_, config_);

    EXPECT_CALL(*mock_converter, ReconstructHistory(_, absl::string_view(kKey)))
        .WillOnce(DoAll(SetArgPointee<0>(mock_result), Return(true)));

    Context context;
    context.set_preceding_text(kKey);
    converter.OnStartComposition(context);
    // History segments should be reconstructed by this call.
    converter.OnStartComposition(context);
    EXPECT_THAT(GetSegments(converter), EqualsSegments(mock_result));

    // Revision is not present but, since the history segments for kKey was
    // already constructed, ReconstructHistory should not be called.
    context.set_preceding_text(kKey);
    converter.OnStartComposition(context);
  }
}

// Test whether Request::candidate_page_size is correctly propagated to
// CandidateList.page_size in EngineConverter.  The tests for the behavior
// of CandidateList.page_size is in session/internal/candidate_list_test.cc
TEST_F(EngineConverterTest, CandidatePageSize) {
  constexpr size_t kPageSize = 3;
  request_->set_candidate_page_size(kPageSize);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  EXPECT_EQ(GetCandidateList(converter).page_size(), kPageSize);
}

// Test output.result.tokens is filled on commit.
TEST_F(EngineConverterTest, ResultTokens) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("きょうは");
    candidate = segment->add_candidate();
    candidate->key = "きょうは";
    candidate->value = "今日は";
    candidate->content_key = "きょう";
    candidate->content_value = "今日";
    candidate->lid = 100;
    candidate->rid = 101;
  }
  {
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("はれ");
    candidate = segment->add_candidate();
    candidate->key = "はれ";
    candidate->value = "晴れ";
    candidate->content_key = candidate->key;
    candidate->content_value = candidate->value;
    candidate->lid = 200;
    candidate->rid = 201;
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうははれ");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  commands::Output output;
  converter.Commit(*composer_, Context::default_instance());
  converter.FillOutput(*composer_, &output);

  EXPECT_TRUE(output.has_result());
  EXPECT_EQ(output.result().tokens_size(), 3);
  EXPECT_EQ(output.result().tokens(0).key(), "きょう");
  EXPECT_EQ(output.result().tokens(0).value(), "今日");
  EXPECT_EQ(output.result().tokens(0).lid(), 100);
  EXPECT_EQ(output.result().tokens(0).rid(), -1);

  EXPECT_EQ(output.result().tokens(1).key(), "は");
  EXPECT_EQ(output.result().tokens(1).value(), "は");
  EXPECT_EQ(output.result().tokens(1).lid(), -1);
  EXPECT_EQ(output.result().tokens(1).rid(), 101);

  EXPECT_EQ(output.result().tokens(2).key(), "はれ");
  EXPECT_EQ(output.result().tokens(2).value(), "晴れ");
  EXPECT_EQ(output.result().tokens(2).lid(), 200);
  EXPECT_EQ(output.result().tokens(2).rid(), 201);
}

TEST_F(EngineConverterTest, ResultTokensWithInnerSegements) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* segment = segments.add_segment();
    converter::Candidate* candidate;
    segment->set_key("きょうははれ");
    candidate = segment->add_candidate();
    candidate->key = "きょうははれ";
    candidate->value = "今日は晴れ";
    candidate->content_key = "きょうははれ";
    candidate->content_value = "今日は晴れ";
    candidate->lid = 100;
    candidate->rid = 201;
    candidate->inner_segment_boundary = converter::BuildInnerSegmentBoundary(
        {// len("きょうは"), len("今日"), len("きょう"), len("今日")
         {12, 9, 9, 6},
         // len("はれ"), len("晴れ"), len("はれ"), len("晴れ")
         {6, 6, 6, 6}},
        candidate->key, candidate->value);
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうははれ");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  commands::Output output;
  converter.Commit(*composer_, Context::default_instance());
  converter.FillOutput(*composer_, &output);

  EXPECT_TRUE(output.has_result());
  EXPECT_EQ(output.result().tokens_size(), 3);
  EXPECT_EQ(output.result().tokens(0).key(), "きょう");
  EXPECT_EQ(output.result().tokens(0).value(), "今日");
  EXPECT_EQ(output.result().tokens(0).lid(), 100);
  EXPECT_EQ(output.result().tokens(0).rid(), -1);

  EXPECT_EQ(output.result().tokens(1).key(), "は");
  EXPECT_EQ(output.result().tokens(1).value(), "は");
  EXPECT_EQ(output.result().tokens(1).lid(), -1);
  EXPECT_EQ(output.result().tokens(1).rid(), -1);

  EXPECT_EQ(output.result().tokens(2).key(), "はれ");
  EXPECT_EQ(output.result().tokens(2).value(), "晴れ");
  EXPECT_EQ(output.result().tokens(2).lid(), -1);
  EXPECT_EQ(output.result().tokens(2).rid(), 201);
}

TEST_F(EngineConverterTest, CommitContext) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  EXPECT_CALL(*mock_converter, CommitContext(_)).WillOnce(Return());
  converter.CommitContext(*composer_, Context::default_instance());
}

TEST_F(EngineConverterTest, ConvertWithContext) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  commands::Context context;
  context.set_preceding_text("left_context");
  context.set_following_text("right_context");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segments) {
        EXPECT_EQ(req.context().preceding_text(), "left_context");
        EXPECT_EQ(req.context().following_text(), "right_context");
        SetAiueo(segments);
        return true;
      });

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Convert(*composer_, context));
}

TEST_F(EngineConverterTest, PredictWithContext) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  commands::Context context;
  context.set_preceding_text("left_context");
  context.set_following_text("right_context");

  EXPECT_CALL(*mock_converter, StartPredictionWithPreviousSuggestion(_, _, _))
      .WillOnce([&](const ConversionRequest& req,
                    const Segment& previous_suggestions, Segments* segments) {
        EXPECT_EQ(req.context().preceding_text(), "left_context");
        EXPECT_EQ(req.context().following_text(), "right_context");
        SetAiueo(segments);
        return true;
      });

  composer_->InsertCharacterPreedit(kChars_Aiueo);
  EXPECT_TRUE(converter.Predict(*composer_, context));
}

TEST_F(EngineConverterTest, FullSentenceCandidateInConversion) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("わたしは");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "私";
    cand0->key = "わたし";
    cand0->content_key = "わたし";

    converter::Candidate* cand1 = seg0->add_candidate();
    cand1->value = "私は";
    cand1->key = "わたしは";
    cand1->content_key = "わたしは";
    cand1->converted_segment_count = 2;
    cand1->lid = 10;
    cand1->rid = 20;

    Segment* seg1 = segments.add_segment();
    seg1->set_key("は");
    converter::Candidate* cand2 = seg1->add_candidate();
    cand2->value = "は";
    cand2->key = "は";
    cand2->content_key = "は";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしは");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Default: candidate 0 is focused -> 2 segments rendered
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "私");
    EXPECT_EQ(output.preedit().segment(1).value(), "は");
  }

  // Move candidate to candidate 1 (FULL_SENTENCE)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Now candidate 1 is focused -> 1 segment rendered for the full sentence
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 1);
    EXPECT_EQ(output.preedit().segment(0).value(), "私は");
  }

  // Commit the conversion with candidate 1 (FULL_SENTENCE)
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).WillOnce(Return());

  commands::Output output;
  converter.Commit(*composer_, Context::default_instance());
  converter.FillOutput(*composer_, &output);

  EXPECT_TRUE(output.has_result());
  EXPECT_EQ(output.result().value(), "私は");
  EXPECT_EQ(output.result().key(), "わたしは");
}

TEST_F(EngineConverterTest, MultiSegmentCandidateAtNonZeroIndex) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("きょう");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "今日";
    cand0->key = "きょう";
    cand0->content_key = "きょう";

    Segment* seg1 = segments.add_segment();
    seg1->set_key("はいい");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "は";
    cand1_0->key = "は";
    cand1_0->content_key = "は";

    converter::Candidate* cand1_1 = seg1->add_candidate();
    cand1_1->value = "は良い";
    cand1_1->key = "はいい";
    cand1_1->content_key = "はいい";
    cand1_1->converted_segment_count = 2;

    Segment* seg2 = segments.add_segment();
    seg2->set_key("いい");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "良い";
    cand2_0->key = "いい";
    cand2_0->content_key = "いい";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうはいい");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Focus segment 1
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();

  // Select candidate 1 on segment 1 (converted_segment_count = 2)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 1, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Preedit should show 2 segments: seg 0 ("今日", unfocused) and seg 1
  // ("は良い", focused)
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日");
    EXPECT_EQ(output.preedit().segment(1).value(), "は良い");
  }
}

TEST_F(EngineConverterTest, ResizeMultiSegmentCandidateWidth) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("わたしの");
    converter::Candidate* cand0_0 = seg0->add_candidate();
    cand0_0->value = "私の";
    cand0_0->key = "わたしの";
    cand0_0->content_key = "わたしの";

    converter::Candidate* cand0_1 = seg0->add_candidate();
    cand0_1->value = "私の名前は";
    cand0_1->key = "わたしのなまえは";
    cand0_1->content_key = "わたしのなまえは";
    cand0_1->converted_segment_count = 2;

    Segment* seg1 = segments.add_segment();
    seg1->set_key("なまえは");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "名前は";
    cand1_0->key = "なまえは";
    cand1_0->content_key = "なまえは";

    Segment* seg2 = segments.add_segment();
    seg2->set_key("なかのです");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "中野です";
    cand2_0->key = "なかのです";
    cand2_0->content_key = "なかのです";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Select candidate 1 on segment 0 ("私の名前は", key length = 8)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Shrink segment width by 1.
  // Original segment 0 has key_len = 4, but selected candidate has key_len = 8.
  // Target key length is 8 - 1 = 7, so offset_length should be 7 - 4 = 3.
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, 3))
      .WillOnce(Return(true));
  converter.SegmentWidthShrink(*composer_);
}

TEST_F(EngineConverterTest, FocusRightAfterMultiSegmentCandidateSelection) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("わたしの");
    converter::Candidate* cand0_0 = seg0->add_candidate();
    cand0_0->value = "私の";
    cand0_0->key = "わたしの";
    cand0_0->content_key = "わたしの";

    converter::Candidate* cand0_1 = seg0->add_candidate();
    cand0_1->value = "私の名前は";
    cand0_1->key = "わたしのなまえは";
    cand0_1->content_key = "わたしのなまえは";
    cand0_1->converted_segment_count = 2;

    Segment* seg1 = segments.add_segment();
    seg1->set_key("なまえは");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "名前は";
    cand1_0->key = "なまえは";
    cand1_0->content_key = "なまえは";

    Segment* seg2 = segments.add_segment();
    seg2->set_key("なかのです");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "中野です";
    cand2_0->key = "なかのです";
    cand2_0->content_key = "なかのです";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Select candidate 1 on segment 0 ("私の名前は", converted_segment_count = 2)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Focus right. SegmentFix commits segment 0 candidate 1.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();

  // The focused segment should now be "なかのです" (index 2 in the 3-segment
  // list when converter mock does not resize segments). Shrinking this segment
  // should invoke ResizeSegment on index 2 with offset -1.
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 2, -1))
      .WillOnce(Return(true));
  converter.SegmentWidthShrink(*composer_);
}

TEST_F(EngineConverterTest, FocusLeftAfterMultiSegmentCandidateSelection) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("わたしの");
    converter::Candidate* cand0_0 = seg0->add_candidate();
    cand0_0->value = "私の";
    cand0_0->key = "わたしの";
    cand0_0->content_key = "わたしの";
    converter::Candidate* cand0_1 = seg0->add_candidate();
    cand0_1->value = "私の名前は";
    cand0_1->key = "わたしのなまえは";
    cand0_1->content_key = "わたしのなまえは";
    cand0_1->converted_segment_count = 2;

    Segment* seg1 = segments.add_segment();
    seg1->set_key("なまえは");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "名前は";
    cand1_0->key = "なまえは";
    cand1_0->content_key = "なまえは";

    Segment* seg2 = segments.add_segment();
    seg2->set_key("なかのです");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "中野です";
    cand2_0->key = "なかのです";
    cand2_0->content_key = "なかのです";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Select candidate 1 on segment 0 ("私の名前は", converted_segment_count = 2)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Focus right -> moves to "中野です" (index 2).
  // CommitSegmentValue moves candidate to position 0 without erasing segments.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(0)->set_segment_type(
            Segment::FIXED_VALUE);
        segs->mutable_conversion_segment(0)->move_candidate(cand_idx, 0);
        return true;
      });
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 2);

  // Focus left -> moves back to "私の名前は" (index 0) because
  // GetSegmentSpan(0) == 2.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 2, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusLeft();
  EXPECT_EQ(GetSegmentIndex(converter), 0);

  // Check preedit with "私の名前は" selected: [私の名前は] 中野です
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "私の名前は");
    EXPECT_EQ(output.preedit().segment(1).value(), "中野です");
  }

  // Change candidate on segment 0 back to single-segment candidate "私の"
  // (index 1 after move).
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Preedit should now restore "名前は": [私の] 名前は 中野です
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 3);
    EXPECT_EQ(output.preedit().segment(0).value(), "私の");
    EXPECT_EQ(output.preedit().segment(1).value(), "名前は");
    EXPECT_EQ(output.preedit().segment(2).value(), "中野です");
  }
}

TEST_F(EngineConverterTest, FocusNavigationWithSpan3Candidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("とうきょう");
    converter::Candidate* cand0_0 = seg0->add_candidate();
    cand0_0->value = "東京";
    cand0_0->key = "とうきょう";
    converter::Candidate* cand0_1 = seg0->add_candidate();
    cand0_1->value = "東京都渋谷区";
    cand0_1->key = "とうきょうとしぶやく";
    cand0_1->converted_segment_count = 3;

    Segment* seg1 = segments.add_segment();
    seg1->set_key("と");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "都";
    cand1_0->key = "と";

    Segment* seg2 = segments.add_segment();
    seg2->set_key("しぶやく");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "渋谷区";
    cand2_0->key = "しぶやく";

    Segment* seg3 = segments.add_segment();
    seg3->set_key("に");
    converter::Candidate* cand3_0 = seg3->add_candidate();
    cand3_0->value = "に";
    cand3_0->key = "に";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("とうきょうとしぶやくに");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Select candidate 1 on segment 0 ("東京都渋谷区", converted_segment_count =
  // 3)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Focus right -> moves to "に" (index 3).
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 1))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(0)->set_segment_type(
            Segment::FIXED_VALUE);
        segs->mutable_conversion_segment(0)->move_candidate(cand_idx, 0);
        return true;
      });
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 3);

  // Focus left -> moves back to "東京都渋谷区" (index 0) because
  // GetSegmentSpan(0) == 3.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 3, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusLeft();
  EXPECT_EQ(GetSegmentIndex(converter), 0);

  // Check preedit: [東京都渋谷区] に
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "東京都渋谷区");
    EXPECT_EQ(output.preedit().segment(1).value(), "に");
  }

  // Change back to single-segment candidate "東京" (index 1 after move).
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Preedit should restore all segments: [東京] 都 渋谷区 に
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 4);
    EXPECT_EQ(output.preedit().segment(0).value(), "東京");
    EXPECT_EQ(output.preedit().segment(1).value(), "都");
    EXPECT_EQ(output.preedit().segment(2).value(), "渋谷区");
    EXPECT_EQ(output.preedit().segment(3).value(), "に");
  }
}

TEST_F(EngineConverterTest,
       FocusNavigationWithMiddleSegmentMultiSegmentCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("きょうは");
    converter::Candidate* cand0_0 = seg0->add_candidate();
    cand0_0->value = "今日は";
    cand0_0->key = "きょうは";

    Segment* seg1 = segments.add_segment();
    seg1->set_key("いい");
    converter::Candidate* cand1_0 = seg1->add_candidate();
    cand1_0->value = "良い";
    cand1_0->key = "いい";
    converter::Candidate* cand1_1 = seg1->add_candidate();
    cand1_1->value = "いい天気";
    cand1_1->key = "いいてんき";
    cand1_1->converted_segment_count = 2;

    Segment* seg2 = segments.add_segment();
    seg2->set_key("てんき");
    converter::Candidate* cand2_0 = seg2->add_candidate();
    cand2_0->value = "天気";
    cand2_0->key = "てんき";

    Segment* seg3 = segments.add_segment();
    seg3->set_key("ですね");
    converter::Candidate* cand3_0 = seg3->add_candidate();
    cand3_0->value = "ですね";
    cand3_0->key = "ですね";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうはいいてんきですね");
  EXPECT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Focus right from seg 0 to seg 1.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 1);

  // Select candidate 1 on segment 1 ("いい天気", converted_segment_count = 2)
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 1, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Focus right -> moves to "ですね" (index 3).
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 1, 1))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(1)->set_segment_type(
            Segment::FIXED_VALUE);
        segs->mutable_conversion_segment(1)->move_candidate(cand_idx, 0);
        return true;
      });
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 3);

  // Focus left -> moves back to "いい天気" (index 1) because GetSegmentSpan(1)
  // == 2.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 3, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusLeft();
  EXPECT_EQ(GetSegmentIndex(converter), 1);

  // Check preedit: 今日は [いい天気] ですね
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 3);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(1).value(), "いい天気");
    EXPECT_EQ(output.preedit().segment(2).value(), "ですね");
  }

  // Change back to single-segment candidate "良い" (index 1 after move).
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 1, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);

  // Preedit should restore segment 2: 今日は [良い] 天気 ですね
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_EQ(output.preedit().segment_size(), 4);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(1).value(), "良い");
    EXPECT_EQ(output.preedit().segment(2).value(), "天気");
    EXPECT_EQ(output.preedit().segment(3).value(), "ですね");
  }
}

TEST_F(EngineConverterTest, Commit_FullSentenceCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("わたしは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "私は中野です";
  cand0->key = "わたしはなかのです";
  cand0->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("なかのです");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "中野です";
  cand1->key = "なかのです";

  composer_->InsertCharacterPreedit("わたしはなかのです");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  EXPECT_TRUE(converter.Convert(*composer_));

  // Commit with full-sentence candidate selected on segment 0 (L1441).
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));
  converter.Commit(*composer_, commands::Context::default_instance());
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_result());
  EXPECT_EQ(output.result().value(), "私は中野です");
}

TEST_F(EngineConverterTest, GetSegmentSpan_TruncatedWhenFocusIsInsideSpan) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("きょうは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "今日は";
  cand0->key = "きょうは";
  cand0->converted_segment_count = 1;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("いいてんき");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "いい天気";
  cand1->key = "いいてんき";
  cand1->converted_segment_count = 2;

  Segment* seg2 = segments.add_segment();
  seg2->set_key("ですね");
  converter::Candidate* cand2 = seg2->push_back_candidate();
  cand2->value = "ですね";
  cand2->key = "ですね";
  cand2->converted_segment_count = 1;

  composer_->InsertCharacterPreedit("きょうはいいてんきですね");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  EXPECT_TRUE(converter.Convert(*composer_));

  // Initially focus is at seg0.
  EXPECT_EQ(GetSegmentIndex(converter), 0);
  EXPECT_EQ(GetSegmentSpan(converter, 0), 1);
  EXPECT_EQ(GetSegmentSpan(converter, 1), 2);
  EXPECT_EQ(GetSegmentSpan(converter, 2), 1);

  // Focus right from seg0 to seg1, modifying seg0's candidate count to 2.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(0)
            ->mutable_candidate(0)
            ->converted_segment_count = 2;
        return true;
      });
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 1);

  // When segment_index_ is 1, GetSegmentSpan(0) has current_index(0) <
  // focused_index(1) and 0 + 2 > 1, so span is truncated to 1 - 0 = 1 (L1633).
  EXPECT_EQ(GetSegmentSpan(converter, 0), 1);
  // GetSegmentSpan for current and later segments should return their normal
  // counts.
  EXPECT_EQ(GetSegmentSpan(converter, 1), 2);
  EXPECT_EQ(GetSegmentSpan(converter, 2), 1);

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_preedit());
  ASSERT_EQ(output.preedit().segment_size(), 2);
  EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
  EXPECT_EQ(output.preedit().segment(1).value(), "いい天気");
  EXPECT_EQ(output.preedit().segment(1).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);
}

TEST_F(EngineConverterTest, GetPreeditWithMultiSegmentCandidateKey) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("わたし");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "私の名前は";
  cand0->key = "わたしのなまえは";
  cand0->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("のなまえは");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "の名前は";
  cand1->key = "のなまえは";

  Segment* seg2 = segments.add_segment();
  seg2->set_key("なかのです");
  converter::Candidate* cand2 = seg2->push_back_candidate();
  cand2->value = "中野です";
  cand2->key = "なかのです";
  cand2->converted_segment_count = 1;

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  EXPECT_TRUE(converter.Convert(*composer_));

  // Multi-segment candidate on segment 0 (span = 2) + single segment 2:
  std::string preedit;
  GetPreedit(converter, 0, 3, &preedit);
  EXPECT_EQ(preedit, "わたしのなまえはなかのです");

  // Partial ranges:
  preedit.clear();
  GetPreedit(converter, 0, 2, &preedit);
  EXPECT_EQ(preedit, "わたしのなまえは");

  preedit.clear();
  GetPreedit(converter, 2, 1, &preedit);
  EXPECT_EQ(preedit, "なかのです");
}

TEST_F(EngineConverterTest, GetPreedit_FallbackWhenCandidateKeyIsEmpty) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("わたしは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "私は";
  cand0->key = "";  // Empty candidate key with converted_segment_count = 2.
  cand0->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("なかのです");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "中野です";
  cand1->key = "なかのです";
  cand1->converted_segment_count = 1;

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしはなかのです");
  EXPECT_TRUE(converter.Convert(*composer_));

  // When cand0->key is empty on a 2-span candidate, it falls back to
  // segment(0).key() ("わたしは") and advances span (2), so only "わたしは"
  // is returned for range [0, 2).
  std::string preedit;
  GetPreedit(converter, 0, 2, &preedit);
  EXPECT_EQ(preedit, "わたしは");
}

TEST_F(EngineConverterTest, IsFullSentenceCandidateSelected) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("わたしは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "私は中野です";
  cand0->key = "わたしはなかのです";
  cand0->converted_segment_count = 3;

  converter::Candidate* cand1 = seg0->push_back_candidate();
  cand1->value = "私の名前は";
  cand1->key = "わたしのなまえは";
  cand1->converted_segment_count = 2;

  converter::Candidate* cand2 = seg0->push_back_candidate();
  cand2->value = "私は";
  cand2->key = "わたしは";
  cand2->converted_segment_count = 1;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("なか");
  converter::Candidate* cand1_0 = seg1->push_back_candidate();
  cand1_0->value = "中";
  cand1_0->key = "なか";

  Segment* seg2 = segments.add_segment();
  seg2->set_key("のです");
  converter::Candidate* cand2_0 = seg2->push_back_candidate();
  cand2_0->value = "野です";
  cand2_0->key = "のです";

  composer_->InsertCharacterPreedit("わたしはなかのです");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  EXPECT_TRUE(converter.Convert(*composer_));

  // 1. Full-sentence candidate covering all 3 segments (cand0, count = 3 >= 3).
  EXPECT_TRUE(IsFullSentenceCandidateSelected(converter));

  // 2. Partial multi-segment candidate (cand1, count = 2 < 3): returns false.
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 1))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);
  EXPECT_FALSE(IsFullSentenceCandidateSelected(converter));

  // 3. Single-segment candidate (cand2, count = 1 < 3): returns false.
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, 0, 2))
      .WillOnce(Return(true));
  converter.CandidateNext(*composer_);
  EXPECT_FALSE(IsFullSentenceCandidateSelected(converter));

  // 4. Focus right to segment 1. Now segment_index_ != 0, so returns false.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 2))
      .WillOnce(Return(true));
  converter.SegmentFocusRight();
  EXPECT_EQ(GetSegmentIndex(converter), 1);
  EXPECT_FALSE(IsFullSentenceCandidateSelected(converter));
}

TEST_F(EngineConverterTest, CommitFirstSegmentFullSentenceCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("きょうは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "今日は良い天気ですね";
  cand0->key = "きょうはいいてんきですね";
  cand0->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("いいてんきですね");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "良い天気ですね";
  cand1->key = "いいてんきですね";

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうはいいてんきですね");
  EXPECT_TRUE(converter.Convert(*composer_));

  // When full-sentence candidate is selected at segment 0, CommitFirstSegment
  // should commit all segments at once via Commit().
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  commands::Context context;
  size_t consumed_key_size = 12345;
  converter.CommitFirstSegment(*composer_, context, &consumed_key_size);
  EXPECT_FALSE(converter.IsActive());
  EXPECT_EQ(consumed_key_size, 0);
}

TEST_F(EngineConverterTest, CommitFirstSegmentSingleSegmentCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("きょうは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "今日は";
  cand0->key = "きょうは";
  cand0->converted_segment_count = 1;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("いいてんきですね");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "良い天気ですね";
  cand1->key = "いいてんきですね";

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("きょうはいいてんきですね");
  EXPECT_TRUE(converter.Convert(*composer_));

  // Single-segment candidate at segment 0 commits only the first segment.
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));

  commands::Context context;
  size_t consumed_key_size = 0;
  converter.CommitFirstSegment(*composer_, context, &consumed_key_size);
  EXPECT_TRUE(converter.IsActive());
  EXPECT_EQ(consumed_key_size, Util::CharsLen("きょうは"));
}

TEST_F(EngineConverterTest, CommitFirstSegmentPartialMultiSegmentCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("ここでは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "ここで履物を";
  cand0->key = "ここではきものを";
  cand0->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("きものを");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "着物を";
  cand1->key = "きものを";

  Segment* seg2 = segments.add_segment();
  seg2->set_key("ぬぐ");
  converter::Candidate* cand2 = seg2->push_back_candidate();
  cand2->value = "脱ぐ";
  cand2->key = "ぬぐ";

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("ここではきものをぬぐ");
  EXPECT_TRUE(converter.Convert(*composer_));

  EXPECT_CALL(*mock_converter, CommitSegments(_, ::testing::ElementsAre(0)))
      .WillOnce([](Segments* segs, absl::Span<const size_t> ids) {
        segs->mutable_conversion_segment(0)->set_segment_type(
            Segment::SUBMITTED);
        segs->erase_segments(segs->history_segments_size(), 1);
        return true;
      });

  commands::Context context;
  size_t consumed_key_size = 0;
  converter.CommitFirstSegment(*composer_, context, &consumed_key_size);
  EXPECT_TRUE(converter.IsActive());
  EXPECT_EQ(consumed_key_size, Util::CharsLen("ここではきものを"));

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_EQ(output.result().value(), "ここで履物を");
  EXPECT_EQ(output.result().key(), "ここではきものを");
}

TEST_F(EngineConverterTest, CommitHeadToFocusedSegmentsMultiSegmentCandidate) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  Segment* seg0 = segments.add_segment();
  seg0->set_key("ここでは");
  converter::Candidate* cand0 = seg0->push_back_candidate();
  cand0->value = "ここでは";
  cand0->key = "ここでは";
  converter::Candidate* cand0_multi = seg0->push_back_candidate();
  cand0_multi->value = "ここで履物を";
  cand0_multi->key = "ここではきものを";
  cand0_multi->converted_segment_count = 2;

  Segment* seg1 = segments.add_segment();
  seg1->set_key("きものを");
  converter::Candidate* cand1 = seg1->push_back_candidate();
  cand1->value = "着物を";
  cand1->key = "きものを";

  Segment* seg2 = segments.add_segment();
  seg2->set_key("ぬぐ");
  converter::Candidate* cand2 = seg2->push_back_candidate();
  cand2->value = "脱ぐ";
  cand2->key = "ぬぐ";

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("ここではきものをぬぐ");
  EXPECT_TRUE(converter.Convert(*composer_));
  converter.CandidateMoveToId(1, *composer_);

  EXPECT_CALL(*mock_converter, CommitSegments(_, ::testing::ElementsAre(1)))
      .WillOnce([](Segments* segs, absl::Span<const size_t> ids) {
        segs->mutable_conversion_segment(0)->set_segment_type(
            Segment::SUBMITTED);
        segs->erase_segments(segs->history_segments_size(), 1);
        return true;
      });

  commands::Context context;
  size_t consumed_key_size = 0;
  converter.CommitHeadToFocusedSegments(*composer_, context,
                                        &consumed_key_size);
  EXPECT_TRUE(converter.IsActive());
  EXPECT_EQ(consumed_key_size, Util::CharsLen("ここではきものを"));

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_EQ(output.result().value(), "ここで履物を");
  EXPECT_EQ(output.result().key(), "ここではきものを");
}

TEST_F(EngineConverterTest, LiveConversionInlineAndSpaceShowsCandidates) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 1. Single unconfirmed consonant "k" -> no live conversion yet.
  composer_->InsertCharacter("k");
  EXPECT_FALSE(converter.Suggest(*composer_));

  // 2. Complete kana "kyou" ("きょう") + trailing consonant "k" ("きょうｋ")
  composer_->InsertCharacter("youk");

  Segments live_segments;
  {
    Segment* seg = live_segments.add_segment();
    seg->set_key("きょう");
    converter::Candidate* cand0 = seg->add_candidate();
    cand0->value = "今日";
    cand0->key = "きょう";
    cand0->content_key = "きょう";
    cand0->content_value = "今日";
    converter::Candidate* cand1 = seg->add_candidate();
    cand1->value = "京";
    cand1->key = "きょう";
    cand1->content_key = "きょう";
    cand1->content_value = "京";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segments), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_FALSE(IsCandidateListVisible(converter));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_candidate_window());
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日");
    EXPECT_EQ(output.preedit().segment(1).value(), "ｋ");
  }

  // 3. Complete "a" -> "きょうか", then press Space (Convert) -> candidate window
  // should become immediately visible.
  composer_->InsertCharacter("a");
  Segments kyouka_segments;
  {
    Segment* seg = kyouka_segments.add_segment();
    seg->set_key("きょうか");
    converter::Candidate* cand0 = seg->add_candidate();
    cand0->value = "強化";
    cand0->key = "きょうか";
    cand0->content_key = "きょうか";
    cand0->content_value = "強化";
    converter::Candidate* cand1 = seg->add_candidate();
    cand1->value = "教科";
    cand1->key = "きょうか";
    cand1->content_key = "きょうか";
    cand1->content_value = "教科";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillRepeatedly(DoAll(SetArgPointee<1>(kyouka_segments), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));
  EXPECT_FALSE(IsCandidateListVisible(converter));

  // Press Space -> Convert()
  EXPECT_TRUE(converter.Convert(*composer_));
  EXPECT_TRUE(IsCandidateListVisible(converter));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_candidate_window());
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
}

TEST_F(EngineConverterTest, LiveConversionCommitPreeditAndTrailingN) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Type "kan" -> preedit is "かｎ", pred_key is "か", conv_key is "かん".
  composer_->InsertCharacter("kan");

  Segments ka_segments;
  {
    Segment* seg = ka_segments.add_segment();
    seg->set_key("か");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "蚊";
    cand->key = "か";
    cand->content_key = "か";
    cand->content_value = "蚊";
  }
  Segments kan_segments;
  {
    Segment* seg = kan_segments.add_segment();
    seg->set_key("かん");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "缶";
    cand->key = "かん";
    cand->content_key = "かん";
    cand->content_value = "缶";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(ka_segments), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(kan_segments), Return(true)));
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  EXPECT_TRUE(converter.Suggest(*composer_));
  converter.CommitPreedit(*composer_, Context::default_instance());

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_TRUE(output.has_result());
  EXPECT_EQ(output.result().value(), "缶");
  EXPECT_EQ(output.result().key(), "かん");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
}

TEST_F(EngineConverterTest, LiveConversionPrefixFreezingAndSlashBoundary) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Type "kyouhatenkiga" ("きょうはてんきが" - 8 kana chars)
  InsertASCIISequence("kyouhatenkiga", composer_.get());

  Segments segments1;
  {
    Segment* seg0 = segments1.add_segment();
    seg0->set_key("きょうは");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "今日は";
    cand0->key = "きょうは";
    cand0->content_key = "きょうは";
    cand0->content_value = "今日は";

    Segment* seg1 = segments1.add_segment();
    seg1->set_key("てんきが");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->value = "天気が";
    cand1->key = "てんきが";
    cand1->content_key = "てんきが";
    cand1->content_value = "天気が";
  }

  Segments frozen_only_segs;
  *frozen_only_segs.add_segment() = segments1.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_only_segs), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));

  // Verify preedit has full-width slash "／" at the boundary between frozen
  // "今日は" and active "天気が".
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    EXPECT_FALSE(output.has_result());
    ASSERT_EQ(output.preedit().segment_size(), 3);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(1).value(), "／");
    EXPECT_EQ(output.preedit().segment(2).value(), "天気が");
  }

  // Next keystroke: type "i" -> active key passed to StartConversion should be
  // only "てんきがい" (4+1=5 chars), NOT "きょうはてんきがい" (9 chars).
  InsertASCIISequence("i", composer_.get());

  Segments segments2;
  {
    Segment* seg0 = segments2.add_segment();
    seg0->set_key("てんきが");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "天気が";
    cand0->key = "てんきが";
    cand0->content_key = "てんきが";
    cand0->content_value = "天気が";

    Segment* seg1 = segments2.add_segment();
    seg1->set_key("い");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->value = "良";
    cand1->key = "い";
    cand1->content_key = "い";
    cand1->content_value = "良";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(
          ::testing::Invoke([](const ConversionRequest& request, Segments* segments) {
            EXPECT_EQ(request.key(), "てんきがい");
          }),
          SetArgPointee<1>(segments2), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    ASSERT_EQ(output.preedit().segment_size(), 5);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(1).value(), "／");
    EXPECT_EQ(output.preedit().segment(2).value(), "天気が");
    EXPECT_EQ(output.preedit().segment(3).value(), "/");
    EXPECT_EQ(output.preedit().segment(4).value(), "良");
  }

  // Commit on Enter -> both frozen and active parts committed.
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillRepeatedly(Return(true));
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, _)).WillRepeatedly(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  converter.CommitPreedit(*composer_, Context::default_instance());
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_EQ(output.result().value(), "今日は天気が良");
    EXPECT_EQ(output.result().key(), "きょうはてんきがい");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest, LiveConversionPhasedAutoCommit) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Step 1: Type 8 chars ("きょうはてんきが") -> threshold exceeded.
  InsertASCIISequence("kyouhatenkiga", composer_.get());

  Segments segments1;
  {
    Segment* seg0 = segments1.add_segment();
    seg0->set_key("きょうは");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "今日は";
    cand0->key = "きょうは";
    cand0->content_key = "きょうは";
    cand0->content_value = "今日は";

    Segment* seg1 = segments1.add_segment();
    seg1->set_key("てんきが");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->value = "天気が";
    cand1->key = "てんきが";
    cand1->content_key = "てんきが";
    cand1->content_value = "天気が";
  }

  Segments phased_frozen_only;
  *phased_frozen_only.add_segment() = segments1.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(phased_frozen_only), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));

  // First step: NOT committed yet! Preedit shows boundary indicator "／".
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    ASSERT_EQ(output.preedit().segment_size(), 3);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(1).value(), "／");
    EXPECT_EQ(output.preedit().segment(2).value(), "天気が");
  }

  // Step 2: Next keystroke -> PopPendingAutoCommit executes!
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillRepeatedly(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  size_t consumed_chars = 0;
  EXPECT_TRUE(converter.PopPendingAutoCommit(*composer_, Context::default_instance(),
                                             &consumed_chars));
  EXPECT_EQ(consumed_chars, 4);  // "きょうは" is 4 chars

  // Result has the committed value "今日は"
  {
    commands::Output output;
    converter.PopOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_EQ(output.result().value(), "今日は");
    EXPECT_EQ(output.result().key(), "きょうは");
  }

  // Delete consumed characters from composer (simulating Session behavior)
  composer_->DeleteRange(0, consumed_chars);
  EXPECT_EQ(composer_->GetQueryForPrediction(), "てんきが");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest, LiveConversionHiraganaExclusion) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS", "1", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 1. Type "kanji" -> pred_key is "かんじ".
  // With N=1, trailing hiragana "じ" is excluded into tail.
  // active_key becomes "かん".
  composer_->InsertCharacter("kanji");

  Segments kan_segments;
  {
    Segment* seg = kan_segments.add_segment();
    seg->set_key("かん");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "感";
    cand->key = "かん";
    cand->content_key = "かん";
    cand->content_value = "感";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(kan_segments), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_FALSE(IsCandidateListVisible(converter));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "感");
    EXPECT_EQ(output.preedit().segment(1).value(), "じ");
  }

  // 2. Type "wo" -> "かんじを".
  // With N=1, trailing hiragana "を" is excluded into tail.
  // active_key becomes "かんじ".
  composer_->InsertCharacter("wo");

  Segments kanji_segments;
  {
    Segment* seg = kanji_segments.add_segment();
    seg->set_key("かんじ");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "漢字";
    cand->key = "かんじ";
    cand->content_key = "かんじ";
    cand->content_value = "漢字";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(kanji_segments), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "漢字");
    EXPECT_EQ(output.preedit().segment(1).value(), "を");
  }

  // 3. CommitPreedit (Enter key): commits as-is displayed ("漢字" + "を" = "漢字を")
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  converter.CommitPreedit(*composer_, Context::default_instance());
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_EQ(output.result().value(), "漢字を");
    EXPECT_EQ(output.result().key(), "かんじを");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS");
}

TEST_F(EngineConverterTest, LiveConversionHiraganaExclusionShortInput) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS", "2", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Type "ka" -> pred_key is "か" (1 hiragana).
  // With N=2, all hiragana (1 char) are excluded.
  // active_key becomes empty, tail is "か".
  composer_->InsertCharacter("ka");

  EXPECT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.IsActive());
  EXPECT_FALSE(IsCandidateListVisible(converter));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    ASSERT_EQ(output.preedit().segment_size(), 1);
    EXPECT_EQ(output.preedit().segment(0).value(), "か");
  }

  // CommitPreedit commits unconverted text "か"
  converter.CommitPreedit(*composer_, Context::default_instance());
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_result());
    EXPECT_EQ(output.result().value(), "か");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS");
}

TEST_F(EngineConverterTest, LiveConversionHiraganaExclusionWithAlphabetTail) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS", "1", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Type "kanjik" -> preedit is "かんじｋ", pred_key is "かんじ".
  // Trailing alphabet is "ｋ".
  // With N=1, trailing hiragana "じ" is also excluded.
  // active_key is "かん", tail is "じｋ".
  composer_->InsertCharacter("kanjik");

  Segments kan_segments;
  {
    Segment* seg = kan_segments.add_segment();
    seg->set_key("かん");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "感";
    cand->key = "かん";
    cand->content_key = "かん";
    cand->content_value = "感";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(kan_segments), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.has_preedit());
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "感");
    EXPECT_EQ(output.preedit().segment(1).value(), "じｋ");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS");
}

TEST_F(EngineConverterTest, ConversionStatsLiveAndSpaceRecording) {
  const std::string tmp_stats_path = FileUtil::JoinPath(
      SystemUtil::GetUserProfileDirectory(), "engine_test_stats.json");
  std::filesystem::remove(tmp_stats_path);
  setenv("MOZC_GRU_CONVERSION_STATS_PATH", tmp_stats_path.c_str(), 1);
  setenv("MOZC_GRU_ENABLE_CONVERSION_STATS", "true", 1);
  absl::SetFlag(&FLAGS_enable_live_conversion, true);

  config::ConversionStatsManager::ResetStats(tmp_stats_path);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacter("watasi");  // "わたし"

  Segments segments;
  {
    Segment* seg = segments.add_segment();
    seg->set_key("わたし");
    converter::Candidate* cand1 = seg->add_candidate();
    cand1->value = "私";
    cand1->key = "わたし";
    cand1->content_key = "わたし";
    cand1->content_value = "私";
    converter::Candidate* cand2 = seg->add_candidate();
    cand2->value = "わたし";
    cand2->key = "わたし";
    cand2->content_key = "わたし";
    cand2->content_value = "わたし";
  }

  // 1. Live conversion commit
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, _))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).Times(1);

  EXPECT_TRUE(converter.Suggest(*composer_));
  converter.CommitPreedit(*composer_, Context::default_instance());

  config::ConversionStats stats1 =
      config::ConversionStatsManager::LoadStats(tmp_stats_path);
  EXPECT_EQ(stats1.live.commit_count, 1);
  EXPECT_EQ(stats1.live.fallback_to_space_count, 0);
  EXPECT_EQ(stats1.live.total_segments, 1);

  // 2. Live conversion fallback to space
  composer_->Reset();
  composer_->InsertCharacter("anata");  // "あなた"
  Segments seg_anata;
  {
    Segment* seg = seg_anata.add_segment();
    seg->set_key("あなた");
    converter::Candidate* cand = seg->add_candidate();
    cand->value = "貴方";
    cand->key = "あなた";
    cand->content_key = "あなた";
    cand->content_value = "貴方";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(seg_anata), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_));

  // User presses Space key -> Convert() called
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(seg_anata), Return(true)));
  EXPECT_TRUE(converter.Convert(*composer_));

  config::ConversionStats stats2 =
      config::ConversionStatsManager::LoadStats(tmp_stats_path);
  EXPECT_EQ(stats2.live.commit_count, 1);
  EXPECT_EQ(stats2.live.fallback_to_space_count, 1);

  // 3. User commits space conversion with top1 candidate
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, 0))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).Times(1);
  converter.Commit(*composer_, Context::default_instance());

  config::ConversionStats stats3 =
      config::ConversionStatsManager::LoadStats(tmp_stats_path);
  EXPECT_EQ(stats3.space.commit_count, 1);
  EXPECT_EQ(stats3.space.top1_commit_count, 1);
  EXPECT_EQ(stats3.space.total_segments, 1);
  EXPECT_EQ(stats3.space.top1_segments, 1);

  // 4. Live conversion auto-commit
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "4", 1);

  composer_->Reset();
  composer_->InsertCharacter("kyouhatenkigaii");  // length > threshold

  Segments auto_commit_segs;
  {
    Segment* s1 = auto_commit_segs.add_segment();
    s1->set_key("きょうは");
    converter::Candidate* c1 = s1->add_candidate();
    c1->value = "今日は";
    c1->key = "きょうは";
    c1->content_key = "きょうは";
    c1->content_value = "今日は";

    Segment* s2 = auto_commit_segs.add_segment();
    s2->set_key("てんきが");
    converter::Candidate* c2 = s2->add_candidate();
    c2->value = "天気が";
    c2->key = "てんきが";
    c2->content_key = "てんきが";
    c2->content_value = "天気が";
  }

  Segments ac_frozen_only;
  *ac_frozen_only.add_segment() = auto_commit_segs.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(auto_commit_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(ac_frozen_only), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_));

  // Next keystroke triggers PopPendingAutoCommit
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).Times(1);

  size_t consumed_chars = 0;
  EXPECT_TRUE(converter.PopPendingAutoCommit(*composer_, Context::default_instance(),
                                             &consumed_chars));

  config::ConversionStats stats4 =
      config::ConversionStatsManager::LoadStats(tmp_stats_path);
  EXPECT_EQ(stats4.live.commit_count, 2);  // 1 (step 1) + 1 (auto-commit)
  EXPECT_EQ(stats4.live.total_segments, 2);  // 1 (step 1) + 1 (frozen seg "今日は")

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_CONVERSION_STATS_PATH");
  unsetenv("MOZC_GRU_ENABLE_CONVERSION_STATS");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  std::filesystem::remove(tmp_stats_path);
}

TEST_F(EngineConverterTest, CrossBoundaryEnglishFallbackInConvert) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacter("wordapuri");
  ASSERT_EQ(composer_->GetQueryForConversion(), "をrだぷり");

  Segments high_cost_segments;
  {
    Segment* seg = high_cost_segments.add_segment();
    seg->set_key("をrだぷり");
    converter::Candidate* cand = seg->add_candidate();
    cand->key = "をrだぷり";
    cand->content_key = "をrだぷり";
    cand->value = "をrだぷり";
    cand->content_value = "をrだぷり";
    cand->cost = 30000;
    cand->wcost = 16383;
  }

  Segments separated_segments;
  {
    Segment* seg0 = separated_segments.add_segment();
    seg0->set_key("をrd");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->key = "をrd";
    cand0->content_key = "をrd";
    cand0->value = "word";
    cand0->content_value = "word";
    cand0->cost = 25000;
    cand0->wcost = 16383;

    Segment* seg1 = separated_segments.add_segment();
    seg1->set_key("あぷり");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->key = "あぷり";
    cand1->content_key = "あぷり";
    cand1->value = "アプリ";
    cand1->content_value = "アプリ";
    cand1->cost = 3000;
  }

  ::testing::InSequence seq;
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.composer().GetQueryForConversion(), "をrだぷり");
        *segs = high_cost_segments;
        return true;
      });
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.composer().GetQueryForConversion(), "をrdあぷり");
        *segs = separated_segments;
        return true;
      });

  ASSERT_TRUE(converter.Convert(*composer_));
  converter.SyncComposerAfterConversion(composer_.get());

  EXPECT_EQ(composer_->GetQueryForConversion(), "をrdあぷり");

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  ASSERT_TRUE(output.has_preedit());
  ASSERT_EQ(output.preedit().segment_size(), 2);
  EXPECT_EQ(output.preedit().segment(0).value(), "word");
  EXPECT_EQ(output.preedit().segment(1).value(), "アプリ");
}

TEST_F(EngineConverterTest, CrossBoundaryEnglishFallbackInLiveConversion) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacter("wordapuri");
  ASSERT_EQ(composer_->GetQueryForConversion(), "をrだぷり");

  Segments high_cost_segments;
  {
    Segment* seg = high_cost_segments.add_segment();
    seg->set_key("をrだぷり");
    converter::Candidate* cand = seg->add_candidate();
    cand->key = "をrだぷり";
    cand->content_key = "をrだぷり";
    cand->value = "をrだぷり";
    cand->content_value = "をrだぷり";
    cand->cost = 30000;
    cand->wcost = 16383;
  }

  Segments separated_segments;
  {
    Segment* seg0 = separated_segments.add_segment();
    seg0->set_key("をrd");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->key = "をrd";
    cand0->content_key = "をrd";
    cand0->value = "word";
    cand0->content_value = "word";
    cand0->cost = 25000;
    cand0->wcost = 16383;

    Segment* seg1 = separated_segments.add_segment();
    seg1->set_key("あぷり");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->key = "あぷり";
    cand1->content_key = "あぷり";
    cand1->value = "アプリ";
    cand1->content_value = "アプリ";
    cand1->cost = 3000;
  }

  ::testing::InSequence seq;
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.composer().GetQueryForConversion(), "をrだぷり");
        *segs = high_cost_segments;
        return true;
      });
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.composer().GetQueryForConversion(), "をrdあぷり");
        *segs = separated_segments;
        return true;
      });

  ASSERT_TRUE(converter.Suggest(*composer_));
  // Live conversion must not mutate the real Composer owned by Session.
  EXPECT_EQ(composer_->GetQueryForConversion(), "をrだぷり");

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  ASSERT_TRUE(output.has_preedit());
  ASSERT_EQ(output.preedit().segment_size(), 2);
  EXPECT_EQ(output.preedit().segment(0).value(), "word");
  EXPECT_EQ(output.preedit().segment(1).value(), "アプリ");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
}

TEST_F(EngineConverterTest,
       ConvertToTransliterationSkipsCrossBoundaryEnglishFallback) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacter("wordapuri");
  ASSERT_EQ(composer_->GetQueryForConversion(), "をrだぷり");

  Segments high_cost_segments;
  {
    Segment* seg = high_cost_segments.add_segment();
    seg->set_key("をrだぷり");
    converter::Candidate* cand = seg->add_candidate();
    cand->key = "をrだぷり";
    cand->content_key = "をrだぷり";
    cand->value = "をrだぷり";
    cand->content_value = "をrだぷり";
    cand->cost = 30000;
    cand->wcost = 16383;
  }
  FillT13Ns(&high_cost_segments, composer_.get());

  // Must invoke StartConversion only once without splitting chunks.
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.composer().GetQueryForConversion(), "をrだぷり");
        *segs = high_cost_segments;
        return true;
      });

  ASSERT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  ASSERT_TRUE(output.has_preedit());
  ASSERT_EQ(output.preedit().segment_size(), 1);
  EXPECT_EQ(output.preedit().segment(0).value(), "wordapuri");
}

TEST_F(EngineConverterTest,
       ResizeSegmentWidthLocksAndPreservesPrecedingSegments) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  {
    Segment* seg0 = segments.add_segment();
    seg0->set_key("わたしの");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->value = "私の";
    cand0->key = "わたしの";
    cand0->content_key = "わたしの";
    cand0->content_value = "私";

    Segment* seg1 = segments.add_segment();
    seg1->set_key("なまえは");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->value = "名前は";
    cand1->key = "なまえは";
    cand1->content_key = "なまえ";
    cand1->content_value = "名前";
    cand1->attributes = converter::Attribute::NO_VARIANTS_EXPANSION |
                       converter::Attribute::DISABLE_RESCORING;
    cand1->description = "custom_desc";

    Segment* seg2 = segments.add_segment();
    seg2->set_key("なかのです");
    converter::Candidate* cand2 = seg2->add_candidate();
    cand2->value = "中野です";
    cand2->key = "なかのです";
    cand2->content_key = "なかの";
    cand2->content_value = "中野";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  ASSERT_TRUE(converter.Convert(*composer_));
  ASSERT_TRUE(converter.IsActive());

  // Jump directly from segment 0 to the last segment (index 2).
  // Segment 0 is fixed by SegmentFix, while segment 1 remains FREE.
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(seg_idx)->set_segment_type(
            Segment::FIXED_VALUE);
        return true;
      });
  converter.SegmentFocusLeft();
  EXPECT_EQ(GetSegments(converter).conversion_segment(1).segment_type(),
            Segment::FREE);

  // Shrink segment 2: ResizeSegment must receive FIXED_VALUE on segment 1,
  // and even if ResizeSegment rebuilds prefix candidates without attributes,
  // EngineConverter restores the original prefix segments as FIXED_VALUE.
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 2, -1))
      .WillOnce([](Segments* segs, const ConversionRequest& req,
                   size_t seg_idx, int offset) {
        EXPECT_EQ(segs->conversion_segment(0).segment_type(),
                  Segment::FIXED_VALUE);
        EXPECT_EQ(segs->conversion_segment(1).segment_type(),
                  Segment::FIXED_VALUE);

        // Simulate CON_NODE rebuild dropping attributes/description on seg 1.
        Segment* seg1 = segs->mutable_conversion_segment(1);
        seg1->mutable_candidate(0)->attributes = 0;
        seg1->mutable_candidate(0)->description.clear();

        // Simulate shrinking segment 2 into "なかの" + "です".
        Segment* seg2 = segs->mutable_conversion_segment(2);
        seg2->set_key("なかの");
        seg2->set_segment_type(Segment::FIXED_BOUNDARY);
        seg2->mutable_candidate(0)->value = "中野";
        Segment* seg3 = segs->add_segment();
        seg3->set_key("です");
        seg3->set_segment_type(Segment::FREE);
        seg3->add_candidate()->value = "です";
        return true;
      });
  converter.SegmentWidthShrink(*composer_);

  const Segments& after_segments = GetSegments(converter);
  ASSERT_EQ(after_segments.conversion_segments_size(), 4);
  EXPECT_EQ(after_segments.conversion_segment(0).segment_type(),
            Segment::FIXED_VALUE);
  EXPECT_EQ(after_segments.conversion_segment(1).segment_type(),
            Segment::FIXED_VALUE);
  EXPECT_EQ(after_segments.conversion_segment(1).candidate(0).value,
            "名前は");
  EXPECT_EQ(after_segments.conversion_segment(1).candidate(0).attributes,
            converter::Attribute::NO_VARIANTS_EXPANSION |
                converter::Attribute::DISABLE_RESCORING);
  EXPECT_EQ(after_segments.conversion_segment(1).candidate(0).description,
            "custom_desc");
  EXPECT_EQ(GetSegmentIndex(converter), 2);
}

TEST_F(EngineConverterTest,
       ResizeSegmentWidthRestoresPrefixTypesOnResizeFailure) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Segments segments;
  for (const absl::string_view key : {"わたしの", "なまえは", "なかのです"}) {
    Segment* seg = segments.add_segment();
    seg->set_key(key);
    seg->add_candidate()->value = std::string(key);
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments), Return(true)));

  composer_->InsertCharacterPreedit("わたしのなまえはなかのです");
  ASSERT_TRUE(converter.Convert(*composer_));

  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce([](Segments* segs, size_t seg_idx, int cand_idx) {
        segs->mutable_conversion_segment(seg_idx)->set_segment_type(
            Segment::FIXED_VALUE);
        return true;
      });
  converter.SegmentFocusLeft();
  ASSERT_EQ(GetSegments(converter).conversion_segment(1).segment_type(),
            Segment::FREE);

  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 2, 1))
      .WillOnce(Return(false));
  converter.SegmentWidthExpand(*composer_);

  EXPECT_EQ(GetSegments(converter).conversion_segment(0).segment_type(),
            Segment::FIXED_VALUE);
  EXPECT_EQ(GetSegments(converter).conversion_segment(1).segment_type(),
            Segment::FREE);
}

TEST_F(EngineConverterTest, LiveConversionAutoCommitWithCrossBoundaryEnglishFallback) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_ENABLE_ENGLISH_FALLBACK", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_ENGLISH_FALLBACK", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "5", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS", "0", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("wordapuri", composer_.get());

  Segments unsplit_segments;
  {
    Segment* seg = unsplit_segments.add_segment();
    seg->set_key("をｒだぷり");
    converter::Candidate* cand = seg->add_candidate();
    cand->key = "をｒだぷり";
    cand->value = "をｒだぷり";
    cand->content_key = cand->key;
    cand->content_value = cand->value;
    cand->cost = 30000;
    cand->wcost = 16383;
  }

  Segments split_segments;
  {
    Segment* seg0 = split_segments.add_segment();
    seg0->set_key("をrd");
    converter::Candidate* cand0 = seg0->add_candidate();
    cand0->key = "をrd";
    cand0->value = "word";
    cand0->content_key = cand0->key;
    cand0->content_value = cand0->value;
    cand0->cost = 1000;

    Segment* seg1 = split_segments.add_segment();
    seg1->set_key("あぷり");
    converter::Candidate* cand1 = seg1->add_candidate();
    cand1->key = "あぷり";
    cand1->value = "アプリ";
    cand1->content_key = cand1->key;
    cand1->content_value = cand1->value;
    cand1->cost = 1000;
  }

  Segments frozen_word_seg;
  *frozen_word_seg.add_segment() = split_segments.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(unsplit_segments), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(split_segments), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_word_seg), Return(true)));

  EXPECT_TRUE(converter.Suggest(*composer_));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    std::string combined;
    for (const auto& seg : output.preedit().segment()) {
      combined.append(seg.value());
    }
    EXPECT_EQ(combined, "wordアプリ");
  }

  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillRepeatedly(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));

  size_t consumed_chars = 0;
  std::vector<size_t> split_raw_offsets;
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed_chars,
      &split_raw_offsets));
  EXPECT_EQ(consumed_chars, 3);
  EXPECT_EQ(split_raw_offsets, (std::vector<size_t>{4}));

  composer_->SeparateChunksAtRawBoundaries(split_raw_offsets);
  composer_->DeleteRange(0, consumed_chars);
  EXPECT_EQ(composer_->GetQueryForPrediction(), "あぷり");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_ENABLE_ENGLISH_FALLBACK");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_ENGLISH_FALLBACK");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS");
}

TEST_F(EngineConverterTest,
       LiveConversionShiftTempHalfAsciiPreservesFrozenAndEmptyGuard) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS", "0", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 1. Empty composer + Shift+G (temporary HALF_ASCII) returns Suggest() ==
  // false so leading English capitals stay in raw composition.
  InsertASCIISequence("G", composer_.get());
  ASSERT_EQ(composer_->GetInputMode(), transliteration::HALF_ASCII);
  ASSERT_EQ(composer_->GetComebackInputMode(), transliteration::HIRAGANA);
  EXPECT_FALSE(converter.Suggest(*composer_));
  composer_->Reset();

  // 2. Active hiragana + Shift+G keeps hiragana converted with "G" tail.
  InsertASCIISequence("waG", composer_.get());
  ASSERT_EQ(composer_->GetInputMode(), transliteration::HALF_ASCII);
  ASSERT_EQ(composer_->GetComebackInputMode(), transliteration::HIRAGANA);
  Segments wa_segments;
  {
    Segment* seg = wa_segments.add_segment();
    seg->set_key("わ");
    seg->add_candidate()->value = "和";
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(wa_segments), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    std::string combined;
    for (const auto& seg : output.preedit().segment()) {
      combined.append(seg.value());
    }
    EXPECT_EQ(combined, "和G");
  }
  converter.Reset();
  composer_->Reset();

  // 3. Frozen prefix + backspace back to frozen key + Shift+G keeps live
  // conversion active and commits "今日はG".
  InsertASCIISequence("kyouhatenkiga", composer_.get());
  Segments kyouha_segments;
  {
    Segment* seg0 = kyouha_segments.add_segment();
    seg0->set_key("きょうは");
    seg0->add_candidate()->value = "今日は";
    Segment* seg1 = kyouha_segments.add_segment();
    seg1->set_key("てんきが");
    seg1->add_candidate()->value = "天気が";
  }
  Segments kyouha_frozen;
  *kyouha_frozen.add_segment() = kyouha_segments.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(kyouha_segments), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(kyouha_frozen), Return(true)));
  EXPECT_TRUE(converter.Suggest(*composer_));

  // Erase active "てんきが" (4 chars) leaving only frozen "きょうは", then type G.
  composer_->DeleteRange(4, 4);
  InsertASCIISequence("G", composer_.get());
  ASSERT_EQ(composer_->GetQueryForPrediction(), "きょうはG");
  EXPECT_TRUE(converter.Suggest(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    std::string combined;
    for (const auto& seg : output.preedit().segment()) {
      combined.append(seg.value());
    }
    EXPECT_EQ(combined, "今日はG");
  }

  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillRepeatedly(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));
  converter.CommitPreedit(*composer_, Context::default_instance());
  {
    commands::Output output;
    converter.PopOutput(*composer_, &output);
    ASSERT_TRUE(output.has_result());
    EXPECT_EQ(output.result().value(), "今日はG");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS");
}

TEST_F(EngineConverterTest, SegmentWidthExpandAndShrinkPropagateContext) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacterPreedit(kChars_Aiueo);

  Segments initial_segments;
  AddSegmentWithSingleCandidate(&initial_segments, "あいう", "あいう");
  AddSegmentWithSingleCandidate(&initial_segments, "えお", "えお");
  FillT13Ns(&initial_segments, composer_.get());

  Context initial_ctx;
  initial_ctx.set_preceding_text("saved_left");
  initial_ctx.set_following_text("saved_right");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.context().preceding_text(), "saved_left");
        EXPECT_EQ(req.context().following_text(), "saved_right");
        *segs = initial_segments;
        return true;
      });
  ASSERT_TRUE(converter.Convert(*composer_, initial_ctx));

  // 1-arg SegmentWidthShrink falls back to saved last_context_.
  Segments shrunk_segments;
  AddSegmentWithSingleCandidate(&shrunk_segments, "あい", "あい");
  AddSegmentWithSingleCandidate(&shrunk_segments, "うえお", "うえお");
  FillT13Ns(&shrunk_segments, composer_.get());
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, -1))
      .WillOnce([&](Segments* segs, const ConversionRequest& req, size_t, int) {
        EXPECT_EQ(req.context().preceding_text(), "saved_left");
        EXPECT_EQ(req.context().following_text(), "saved_right");
        *segs = shrunk_segments;
        return true;
      });
  converter.SegmentWidthShrink(*composer_);

  // 1-arg SegmentWidthExpand falls back to saved last_context_.
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, 1))
      .WillOnce([&](Segments* segs, const ConversionRequest& req, size_t, int) {
        EXPECT_EQ(req.context().preceding_text(), "saved_left");
        EXPECT_EQ(req.context().following_text(), "saved_right");
        *segs = initial_segments;
        return true;
      });
  converter.SegmentWidthExpand(*composer_);

  // 2-arg overloads forward the explicit Context passed by caller.
  Context shrink_ctx;
  shrink_ctx.set_preceding_text("explicit_shrink");
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, -1))
      .WillOnce([&](Segments* segs, const ConversionRequest& req, size_t, int) {
        EXPECT_EQ(req.context().preceding_text(), "explicit_shrink");
        *segs = shrunk_segments;
        return true;
      });
  converter.SegmentWidthShrink(*composer_, shrink_ctx);

  Context expand_ctx;
  expand_ctx.set_preceding_text("explicit_expand");
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, 1))
      .WillOnce([&](Segments* segs, const ConversionRequest& req, size_t, int) {
        EXPECT_EQ(req.context().preceding_text(), "explicit_expand");
        *segs = initial_segments;
        return true;
      });
  converter.SegmentWidthExpand(*composer_, expand_ctx);
}

TEST_F(EngineConverterTest, SuggestPreservesLastPrecedingTextAndResetClearsIt) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  composer_->InsertCharacterKeyAndPreedit("a", "あ");
  composer_->InsertCharacterKeyAndPreedit("i", "い");
  composer_->InsertCharacterKeyAndPreedit("u", "う");
  composer_->InsertCharacterKeyAndPreedit("e", "え");
  composer_->InsertCharacterKeyAndPreedit("o", "お");

  Context start_ctx;
  start_ctx.set_preceding_text("initial_left");
  converter.OnStartComposition(start_ctx);

  Segments pred_segments;
  SetAiueo(&pred_segments);
  FillT13Ns(&pred_segments, composer_.get());

  // Suggest() with empty Context preserves last_context_.preceding_text().
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(pred_segments), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_, Context::default_instance()));

  // Suggest() with non-empty Context omitting preceding_text preserves
  // last_context_.preceding_text() while adopting following_text.
  Context following_only_ctx;
  following_only_ctx.set_following_text("updated_right");
  EXPECT_CALL(*mock_converter, StartPrediction(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(pred_segments), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_, following_only_ctx));

  // Verify saved preceding_text and updated following_text reach ResizeSegment
  // via Convert() + 1-arg SegmentWidthShrink().
  Segments conv_segments;
  AddSegmentWithSingleCandidate(&conv_segments, "あいう", "あいう");
  AddSegmentWithSingleCandidate(&conv_segments, "えお", "えお");
  FillT13Ns(&conv_segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(conv_segments), Return(true)));
  ASSERT_TRUE(converter.Convert(*composer_));

  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 0, -1))
      .WillOnce([&](Segments* segs, const ConversionRequest& req, size_t, int) {
        EXPECT_EQ(req.context().preceding_text(), "initial_left");
        EXPECT_EQ(req.context().following_text(), "updated_right");
        *segs = conv_segments;
        return true;
      });
  converter.SegmentWidthShrink(*composer_);

  // Reset() must clear last_context_.
  EXPECT_CALL(*mock_converter, ResetConversion(_)).WillRepeatedly(Return());
  converter.Reset();
  composer_->Reset();
  composer_->InsertCharacterPreedit(kChars_Aiueo);

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_TRUE(req.context().preceding_text().empty());
        EXPECT_TRUE(req.context().following_text().empty());
        SetAiueo(segs);
        return true;
      });
  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
}

TEST_F(EngineConverterTest, TransliterationAndSwitchKanaTypePassLastContext) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  Context ctx;
  ctx.set_preceding_text("left_translit");
  ctx.set_following_text("right_translit");

  composer_->InsertCharacterKeyAndPreedit("aiueo", kChars_Aiueo);
  converter.OnStartComposition(ctx);

  Segments segments;
  SetAiueo(&segments);
  FillT13Ns(&segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.context().preceding_text(), "left_translit");
        EXPECT_EQ(req.context().following_text(), "right_translit");
        *segs = segments;
        return true;
      });
  EXPECT_TRUE(converter.ConvertToTransliteration(*composer_,
                                                 transliteration::HALF_ASCII));

  EXPECT_CALL(*mock_converter, ResetConversion(_)).WillRepeatedly(Return());
  converter.Reset();
  composer_->Reset();
  composer_->InsertCharacterKeyAndPreedit("a", "あ");
  composer_->InsertCharacterKeyAndPreedit("i", "い");
  composer_->InsertCharacterKeyAndPreedit("u", "う");
  composer_->InsertCharacterKeyAndPreedit("e", "え");
  composer_->InsertCharacterKeyAndPreedit("o", "お");
  converter.OnStartComposition(ctx);

  Segments kana_segments;
  SetAiueo(&kana_segments);
  FillT13Ns(&kana_segments, composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.context().preceding_text(), "left_translit");
        EXPECT_EQ(req.context().following_text(), "right_translit");
        *segs = kana_segments;
        return true;
      });
  EXPECT_TRUE(converter.SwitchKanaType(*composer_));
}

TEST_F(EngineConverterTest,
       LiveConversionAutoCommitPausedAndHighlightedOnZenzaiReview) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Step 1: Type 13 chars -> freezes front 2 segments ("きょうは" + "はしを",
  // 7 chars vs half=6.5).
  InsertASCIISequence("kyouhahashiwotenkigadesu", composer_.get());

  Segments segments1;
  {
    Segment* seg0 = segments1.add_segment();
    seg0->set_key("きょうは");
    auto* c0 = seg0->add_candidate();
    c0->value = "今日は";
    c0->key = "きょうは";
    c0->content_key = "きょうは";
    c0->content_value = "今日は";

    Segment* seg1 = segments1.add_segment();
    seg1->set_key("はしを");
    auto* c1 = seg1->add_candidate();
    c1->value = "橋を";
    c1->key = "はしを";
    c1->content_key = "はしを";
    c1->content_value = "橋を";

    Segment* seg2 = segments1.add_segment();
    seg2->set_key("てんきがです");
    auto* c2 = seg2->add_candidate();
    c2->value = "天気がです";
    c2->key = "てんきがです";
    c2->content_key = "てんきがです";
    c2->content_value = "天気がです";
  }

  // Freeze-time verification runs immediately inside Suggest() when front
  // segments are frozen, flagging segment 1 ("はしを") and pausing auto-commit.
  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "天気がです", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 2);
        flagged->assign(2, false);
        (*flagged)[1] = true;
        segs->mutable_live_alert_diffs()->push_back({"はしを", "端を", "橋を"});
        return true;
      });
  Segments paused_frozen;
  *paused_frozen.add_segment() = segments1.conversion_segment(0);
  *paused_frozen.add_segment() = segments1.conversion_segment(1);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(paused_frozen), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  // PopPendingAutoCommit respects the paused state without re-running
  // ReviewLiveAutoCommit or committing.
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).Times(0);

  size_t consumed_chars = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed_chars));
  EXPECT_EQ(consumed_chars, 0);

  // Subsequent Suggest preserves the frozen segments and highlights seg 1
  // without moving preedit cursor (`has_highlighted_position() == false`).
  InsertASCIISequence("i", composer_.get());
  Segments segments_next;
  {
    Segment* seg2 = segments_next.add_segment();
    seg2->set_key("てんきがですい");
    auto* c2 = seg2->add_candidate();
    c2->value = "天気がですい";
    c2->key = "てんきがですい";
    c2->content_key = "てんきがですい";
    c2->content_value = "天気がですい";
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments_next), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Calling PopPendingAutoCommit again while auto_commit_pending_ is false
  // does NOT re-run ReviewLiveAutoCommit.
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed_chars));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_FALSE(output.has_result());
    EXPECT_FALSE(output.preedit().has_highlighted_position());
    ASSERT_EQ(output.preedit().segment_size(), 3);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日は");
    EXPECT_EQ(output.preedit().segment(0).annotation(),
              commands::Preedit::Segment::UNDERLINE);
    EXPECT_EQ(output.preedit().segment(1).value(), "橋を");
    EXPECT_EQ(output.preedit().segment(1).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
    EXPECT_EQ(output.preedit().segment(2).value(), "天気がですい");
    EXPECT_EQ(output.preedit().segment(2).annotation(),
              commands::Preedit::Segment::UNDERLINE);
    EXPECT_TRUE(output.preedit().is_live_alert());
    ASSERT_EQ(output.preedit().live_alert_diffs_size(), 1);
    EXPECT_EQ(output.preedit().live_alert_diffs(0).reading(), "はしを");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).zenzai_value(), "端を");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).gru_value(), "橋を");
  }

  // Pressing Space (Convert) focuses the flagged segment ("はしを", index 1).
  Segments space_segments;
  {
    Segment* s0 = space_segments.add_segment();
    s0->set_key("きょうは");
    s0->add_candidate()->value = "今日は";
    Segment* s1 = space_segments.add_segment();
    s1->set_key("はしを");
    s1->add_candidate()->value = "橋を";
    s1->add_candidate()->value = "端を";
    Segment* s2 = space_segments.add_segment();
    s2->set_key("てんきがですい");
    s2->add_candidate()->value = "天気がですい";
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(space_segments), Return(true)));
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, _, _))
      .WillRepeatedly(Return(true));
  ASSERT_TRUE(converter.Convert(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_EQ(output.preedit().segment(0).annotation(),
              commands::Preedit::Segment::UNDERLINE);
    EXPECT_EQ(output.preedit().segment(1).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
    EXPECT_EQ(output.preedit().highlighted_position(), 3);
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionAutoCommitSubsequentFreezeReviewsOnlyNewSegments) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyouhahashiwo", composer_.get());
  Segments segments1;
  {
    Segment* s0 = segments1.add_segment();
    s0->set_key("きょうは");
    auto* c0 = s0->add_candidate();
    c0->value = "今日は";
    c0->key = "きょうは";
    Segment* s1 = segments1.add_segment();
    s1->set_key("はしを");
    auto* c1 = s1->add_candidate();
    c1->value = "橋を";
    c1->key = "はしを";
  }
  // Batch 1 review runs immediately inside Suggest() upon freeze and pauses
  // auto-commit on seg 0 ("きょうは").
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments*, std::vector<bool>* flagged) {
        flagged->assign(1, true);
        return true;
      });
  Segments subseq_batch1;
  *subseq_batch1.add_segment() = segments1.conversion_segment(0);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(subseq_batch1), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));

  // Type enough more chars to trigger a second freeze.
  InsertASCIISequence("wataru", composer_.get());
  Segments segments2;
  {
    Segment* s1 = segments2.add_segment();
    s1->set_key("はしを");
    auto* c1 = s1->add_candidate();
    c1->value = "橋を";
    c1->key = "はしを";
    Segment* s2 = segments2.add_segment();
    s2->set_key("わたる");
    auto* c2 = s2->add_candidate();
    c2->value = "渡る";
    c2->key = "わたる";
  }
  // Batch 2 review starts at index 1 inside Suggest(), passes, and arms
  // auto-commit for the next keystroke's PopPendingAutoCommit.
  Segments frozen_batch2;
  *frozen_batch2.add_segment() = segments2.conversion_segment(0);
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 1, _, _, _))
      .WillOnce(Return(false));
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments2), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_batch2), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _));
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 7);  // "きょうは" (4) + "はしを" (3)

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionPrefixFreezeVerifiesZenzaiWithoutAutoCommit) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyouhahashiwotenkigadesu", composer_.get());

  Segments segments1;
  {
    Segment* seg0 = segments1.add_segment();
    seg0->set_key("きょうは");
    seg0->add_candidate()->value = "今日は";
    Segment* seg1 = segments1.add_segment();
    seg1->set_key("はしを");
    seg1->add_candidate()->value = "橋を";
    Segment* seg2 = segments1.add_segment();
    seg2->set_key("てんきがです");
    seg2->add_candidate()->value = "天気がです";
  }

  // Even when auto-commit is OFF, prefix freezing triggers ReviewLiveAutoCommit
  // immediately inside Suggest() and highlights the flagged segment.
  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "天気がです", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(2, false);
        (*flagged)[1] = true;
        auto* alt = segs->mutable_conversion_segment(1)->insert_candidate(0);
        alt->key = "はしを";
        alt->value = "箸を";
        alt->content_key = "はしを";
        alt->content_value = "箸を";
        return true;
      });
  Segments frozen_no_ac;
  *frozen_no_ac.add_segment() = segments1.conversion_segment(0);
  *frozen_no_ac.add_segment() = segments1.conversion_segment(1);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_no_ac), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 0);

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_FALSE(output.has_result());
  ASSERT_EQ(output.preedit().segment_size(), 3);
  EXPECT_EQ(output.preedit().segment(1).value(), "箸を");
  EXPECT_EQ(output.preedit().segment(1).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionSpaceHandoverPreservesMultiSpanAndMergedCandidates) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 5 segments totaling 17 chars -> freezes front 4 segments (9 chars >= 8.5):
  // "きょう"+"は"+"てす"+"とだよ", leaving "あしたのよていは" as right context.
  InsertASCIISequence("kyouhatesutodayoashitanoyoteiha", composer_.get());
  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("きょう");
    s0->add_candidate()->value = "今日";
    Segment* s1 = live_segs.add_segment();
    s1->set_key("は");
    s1->add_candidate()->value = "歯";
    Segment* s2 = live_segs.add_segment();
    s2->set_key("てす");
    s2->add_candidate()->value = "手数";
    Segment* s3 = live_segs.add_segment();
    s3->set_key("とだよ");
    s3->add_candidate()->value = "とだよ";
    Segment* s4 = live_segs.add_segment();
    s4->set_key("あしたのよていは");
    s4->add_candidate()->value = "明日の予定は";
  }

  // ReviewLiveAutoCommit merges ("てす"+"とだよ") -> "てすとだよ" ("テストだよ"
  // / "手数とだよ") AND separately flags seg 1 ("は": "は" / "歯").
  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "明日の予定は", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 4);
        segs->clear_conversion_segments();
        Segment* f0 = segs->add_segment();
        f0->set_key("きょう");
        f0->add_candidate()->value = "今日";
        Segment* f1 = segs->add_segment();
        f1->set_key("は");
        f1->add_candidate()->value = "は";
        f1->add_candidate()->value = "歯";
        Segment* f2 = segs->add_segment();
        f2->set_key("てすとだよ");
        f2->add_candidate()->value = "テストだよ";
        f2->add_candidate()->value = "手数とだよ";
        flagged->assign(3, false);
        (*flagged)[1] = true;
        (*flagged)[2] = true;
        return true;
      });
  Segments frozen_handover;
  for (int fi = 0; fi < 4; ++fi) {
    *frozen_handover.add_segment() = live_segs.conversion_segment(fi);
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_handover), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  commands::Output live_output;
  converter.FillOutput(*composer_, &live_output);
  EXPECT_TRUE(live_output.preedit().is_live_alert());
  ASSERT_EQ(live_output.preedit().live_alert_diffs_size(), 1);
  EXPECT_EQ(live_output.preedit().live_alert_diffs(0).reading(),
            "はてすとだよ");
  EXPECT_EQ(live_output.preedit().live_alert_diffs(0).zenzai_value(),
            "歯手数とだよ");
  EXPECT_EQ(live_output.preedit().live_alert_diffs(0).gru_value(),
            "はテストだよ");

  // On Space (Convert), StartConversion splits "てすとだよ" back into
  // "てす"("手数") + "とだよ"("とだよ") and only has "歯" on "は".
  // ConvertInternal must restore ALL flagged spans by char offset, injecting
  // "は" into segment 1 AND recovering merged "テストだよ" alongside "手数とだよ".
  Segments space_segs;
  {
    Segment* s0 = space_segs.add_segment();
    s0->set_key("きょう");
    s0->add_candidate()->value = "今日";
    Segment* s1 = space_segs.add_segment();
    s1->set_key("は");
    s1->add_candidate()->value = "歯";
    Segment* s2 = space_segs.add_segment();
    s2->set_key("てす");
    s2->add_candidate()->value = "手数";
    Segment* s3 = space_segs.add_segment();
    s3->set_key("とだよ");
    s3->add_candidate()->value = "とだよ";
    Segment* s4 = space_segs.add_segment();
    s4->set_key("あしたのよていは");
    s4->add_candidate()->value = "明日の予定は";
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(space_segs), Return(true)));
  EXPECT_CALL(*mock_converter, FocusSegmentValue(_, _, _))
      .WillRepeatedly(Return(true));
  ASSERT_TRUE(converter.Convert(*composer_));

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  // First flagged segment ("は" at index 1) is focused and shows "は" / "歯".
  ASSERT_EQ(output.preedit().segment_size(), 4);
  EXPECT_EQ(output.preedit().segment(1).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);
  EXPECT_EQ(output.preedit().segment(2).value(), "テストだよ");
  bool saw_ha = false;
  for (const auto& c : output.all_candidate_words().candidates()) {
    if (c.value() == "は") {
      saw_ha = true;
    }
  }
  EXPECT_TRUE(saw_ha);
  EXPECT_FALSE(output.preedit().is_live_alert());

  // Moving segment focus (Right arrow) hides the candidate window while
  // keeping HIGHLIGHT on the focused conversion segment; is_live_alert must
  // stay false so conversion navigation never displays live alert badges.
  converter.SegmentFocusRight();
  commands::Output right_output;
  converter.FillOutput(*composer_, &right_output);
  EXPECT_FALSE(right_output.has_candidate_window());
  EXPECT_FALSE(right_output.preedit().is_live_alert());

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionFreezeRunsFullConversionWithHistoryBeforeZenzaiReview) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyouhahashiwotenkigadesu", composer_.get());

  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("きょうは");
    s0->add_candidate()->value = "今日は";
    Segment* s1 = live_segs.add_segment();
    s1->set_key("はしを");
    s1->add_candidate()->value = "橋を";
    Segment* s2 = live_segs.add_segment();
    s2->set_key("てんきがです");
    s2->add_candidate()->value = "天気がです";
  }

  // Full conversion on the entire active span reflects user history ("箸を")
  // using CONVERSION_KEY + skip_zenzai_rewriter = true before freezing, while
  // keeping the displayed back half ("天気がです") unchanged on the live side.
  Segments full_active_segs;
  {
    Segment* s0 = full_active_segs.add_segment();
    s0->set_key("きょうは");
    s0->add_candidate()->value = "今日は";
    Segment* s1 = full_active_segs.add_segment();
    s1->set_key("はしを");
    auto* c = s1->add_candidate();
    c->value = "箸を";
    c->attributes |= converter::Attribute::USER_SEGMENT_HISTORY_REWRITER;
    Segment* s2 = full_active_segs.add_segment();
    s2->set_key("てんきがです");
    s2->add_candidate()->value = "転機がです";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.options().composer_key_selection,
                  ConversionRequest::PREDICTION_KEY);
        EXPECT_FALSE(req.options().skip_zenzai_rewriter);
        *segs = live_segs;
        return true;
      })
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.key(), "きょうははしをてんきがです");
        EXPECT_EQ(req.options().composer_key_selection,
                  ConversionRequest::CONVERSION_KEY);
        EXPECT_TRUE(req.options().skip_zenzai_rewriter);
        EXPECT_TRUE(req.options().enable_user_history_for_conversion);
        *segs = full_active_segs;
        return true;
      });

  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "天気がです", _, _))
      .WillOnce([](const ConversionRequest& req, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(req.options().composer_key_selection,
                  ConversionRequest::CONVERSION_KEY);
        EXPECT_EQ(segs->conversion_segments_size(), 2);
        if (segs->conversion_segments_size() == 2) {
          EXPECT_EQ(segs->conversion_segment(1).candidate(0).value, "箸を");
        }
        flagged->assign(2, false);
        return false;
      });

  ASSERT_TRUE(converter.Suggest(*composer_));
  commands::Output pre_out;
  converter.FillOutput(*composer_, &pre_out);
  ASSERT_EQ(pre_out.preedit().segment_size(), 3);
  EXPECT_EQ(pre_out.preedit().segment(1).value(), "箸を");
  // Displayed back half remains the live segment ("天気がです"), not the full
  // conversion's back half ("転機がです").
  EXPECT_EQ(pre_out.preedit().segment(2).value(), "天気がです");
  EXPECT_FALSE(pre_out.preedit().is_live_alert());

  // PopPendingAutoCommit commits the full-converted frozen segments while
  // marking them NO_HISTORY_LEARNING | NO_SUGGEST_LEARNING so unconfirmed
  // auto-commits preserve in-session Segment::HISTORY without polluting
  // persistent user models.
  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce([](const ConversionRequest&, Segments* segs) {
        ASSERT_EQ(segs->conversion_segments_size(), 2);
        EXPECT_EQ(segs->conversion_segment(1).candidate(0).value, "箸を");
        for (size_t i = 0; i < segs->conversion_segments_size(); ++i) {
          const uint32_t attrs = segs->conversion_segment(i).candidate(0).attributes;
          EXPECT_NE(attrs & converter::Attribute::NO_HISTORY_LEARNING, 0);
          EXPECT_NE(attrs & converter::Attribute::NO_SUGGEST_LEARNING, 0);
        }
      });
  size_t consumed = 0;
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionCommitLearnsFrozenSegmentsIntoFinishConversion) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyouhatenkiga", composer_.get());
  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("きょうは");
    s0->add_candidate()->value = "今日は";
    Segment* s1 = live_segs.add_segment();
    s1->set_key("てんきが");
    s1->add_candidate()->value = "天気が";
  }
  Segments frozen_only;
  *frozen_only.add_segment() = live_segs.conversion_segment(0);

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_only), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, _))
      .WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _))
      .WillOnce([](const ConversionRequest&, Segments* segs) {
        ASSERT_EQ(segs->segments_size(), 2);
        EXPECT_EQ(segs->segment(0).candidate(0).value, "今日は");
        EXPECT_EQ(segs->segment(1).candidate(0).value, "天気が");
      });
  converter.CommitPreedit(*composer_, Context::default_instance());

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionSessionPrecedingTextSurvivesBeyondHistoryLimit) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  struct StepBatch {
    std::string raw;
    std::string seg0_key;
    std::string seg0_val;
    std::string seg1_key;
    std::string seg1_val;
  };
  const std::vector<StepBatch> batches = {
      {"shizengengoshorinoseidoha", "しぜんげんごしょりのせいどは",
       "自然言語処理の精度は", "hiyakutekini", "飛躍的に"},
      {"hiyakutekinikoujoushitatokuni", "ひやくてきにこうじょうしたとくに",
       "飛躍的に向上した特に", "jikochuuikikou", "自己注意機構"},
      {"jikochuuikikouhakeiretsudeta", "じこちゅういきこうはけいれつ",
       "自己注意機構は系列", "de-tanaino", "データ内の"},
      {"nainochoukyoriizonkankeiwo", "ないのちょうきょりいぞんかんけい",
       "内の長距離依存関係", "kouritsutekini", "効率的に"},
      {"kouritsutekinitoraerukotoga", "こうりつてきにとらえることが",
       "効率的に捉えることが", "kanoudeari", "可能であり"},
      {"kanoudearijuurainosaikigata", "かのうでありじゅうらいのさいきがた",
       "可能であり従来の再帰型", "nyu-raru", "ニューラル"},
      {"nettowa-kugakakaeteitamondai", "ねっとわーくがかかえていた",
       "ネットワークが抱えていた", "koubai", "勾配"},
  };

  std::string expected_preceding;
  for (const auto& b : batches) {
    InsertASCIISequence(b.raw, composer_.get());
    Segments segs;
    Segment* s0 = segs.add_segment();
    s0->set_key(b.seg0_key);
    auto* c0 = s0->add_candidate();
    c0->key = b.seg0_key;
    c0->value = b.seg0_val;
    Segment* s1 = segs.add_segment();
    s1->set_key(b.seg1_key);
    auto* c1 = s1->add_candidate();
    c1->key = b.seg1_key;
    c1->value = b.seg1_val;

    Segments frozen_segs;
    *frozen_segs.add_segment() = segs.conversion_segment(0);
    EXPECT_CALL(*mock_converter, StartConversion(_, _))
        .WillOnce(DoAll(SetArgPointee<1>(segs), Return(true)))
        .WillOnce(DoAll(SetArgPointee<1>(frozen_segs), Return(true)));
    EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, _, _, _, _))
        .WillOnce([&](const ConversionRequest& req, size_t, absl::string_view,
                      Segments*, std::vector<bool>*) {
          EXPECT_EQ(req.context().preceding_text(), expected_preceding);
          return false;
        });
    ASSERT_TRUE(converter.Suggest(*composer_));

    EXPECT_CALL(*mock_converter, CommitSegments(_, _)).WillOnce(Return(true));
    EXPECT_CALL(*mock_converter, FinishConversion(_, _));
    size_t consumed = 0;
    ASSERT_TRUE(converter.PopPendingAutoCommit(
        *composer_, Context::default_instance(), &consumed));
    ASSERT_GT(consumed, 0);
    composer_->DeleteRange(0, consumed);
    composer_->Reset();
    expected_preceding.append(b.seg0_val);
  }

  ASSERT_GT(Util::CharsLen(expected_preceding), 64);
  InsertASCIISequence("koubai", composer_.get());
  Segments final_segs;
  Segment* sf = final_segs.add_segment();
  sf->set_key("こうばい");
  auto* cf = sf->add_candidate();
  cf->key = "こうばい";
  cf->value = "勾配";
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.context().preceding_text(), expected_preceding);
        *segs = final_segs;
        return true;
      });
  ASSERT_TRUE(converter.Convert(*composer_));

  // Reset() must clear the accumulated session preceding text.
  EXPECT_CALL(*mock_converter, ResetConversion(_));
  converter.Reset();
  composer_->Reset();
  InsertASCIISequence("koubai", composer_.get());
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_TRUE(req.context().preceding_text().empty());
        *segs = final_segs;
        return true;
      });
  EXPECT_TRUE(converter.Convert(*composer_));

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionFrozenMultiSegmentTypoDoesNotDuplicateKeyOrValue) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "12", 1);
  setenv("MOZC_TYPO_LIVE_ALERT", "false", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyounotnkihaharedesuga", composer_.get());
  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("きょうの");
    converter::Candidate* c0 = s0->add_candidate();
    c0->key = "きょうのてんきは";
    c0->content_key = "きょうの";
    c0->value = "今日の天気は";
    c0->content_value = "今日";
    c0->converted_segment_count = 3;
    c0->attributes = converter::Attribute::TYPING_CORRECTION;

    Segment* s1 = live_segs.add_segment();
    s1->set_key("tん");
    converter::Candidate* c1 = s1->add_candidate();
    c1->key = "tん";
    c1->value = "tん";

    Segment* s2 = live_segs.add_segment();
    s2->set_key("きは");
    converter::Candidate* c2 = s2->add_candidate();
    c2->key = "きは";
    c2->value = "きは";

    Segment* s3 = live_segs.add_segment();
    s3->set_key("はれですが");
    converter::Candidate* c3 = s3->add_candidate();
    c3->key = "はれですが";
    c3->value = "晴れですが";
  }

  Segments frozen_conv_segs;
  *frozen_conv_segs.add_segment() = live_segs.conversion_segment(0);
  *frozen_conv_segs.add_segment() = live_segs.conversion_segment(1);
  *frozen_conv_segs.add_segment() = live_segs.conversion_segment(2);

  // Prefix freezing must keep the 3-segment TYPING_CORRECTION span atomic
  // (k == 3), rather than slicing between "今日の天気は" and "tん"/"きは".
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_conv_segs), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, "晴れですが", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 3);
        flagged->assign(3, false);
        return false;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "今日の天気は");
    EXPECT_EQ(output.preedit().segment(0).key(), "きょうのてんきは");
    EXPECT_EQ(output.preedit().segment(1).value(), "晴れですが");
  }

  // Auto-commit must emit "今日の天気は" once (never "今日の天気はtんきは")
  // while consuming the exact raw composer char count (8: "きょうのtんきは").
  EXPECT_CALL(*mock_converter, CommitSegments(_, _))
      .WillOnce([](Segments*, absl::Span<const size_t> cand_ids) {
        EXPECT_EQ(cand_ids.size(), 1);
        return true;
      });
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).Times(1);

  size_t consumed_chars = 0;
  ASSERT_TRUE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed_chars));
  EXPECT_EQ(consumed_chars, 8);
  commands::Output ac_output;
  converter.FillOutput(*composer_, &ac_output);
  EXPECT_EQ(ac_output.result().value(), "今日の天気は");
  EXPECT_EQ(ac_output.result().key(), "きょうのてんきは");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  unsetenv("MOZC_TYPO_LIVE_ALERT");
}

TEST_F(EngineConverterTest,
       LiveConversionCommitPreeditWithFrozenMultiSegmentTypoDoesNotDuplicate) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "false", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "12", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyounotnkihaharedesuga", composer_.get());
  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("きょうの");
    converter::Candidate* c0 = s0->add_candidate();
    c0->key = "きょうのてんきは";
    c0->content_key = "きょうの";
    c0->value = "今日の天気は";
    c0->content_value = "今日";
    c0->converted_segment_count = 3;
    c0->attributes = converter::Attribute::TYPING_CORRECTION;

    Segment* s1 = live_segs.add_segment();
    s1->set_key("tん");
    s1->add_candidate()->value = "tん";

    Segment* s2 = live_segs.add_segment();
    s2->set_key("きは");
    s2->add_candidate()->value = "きは";

    Segment* s3 = live_segs.add_segment();
    s3->set_key("はれですが");
    converter::Candidate* c3 = s3->add_candidate();
    c3->key = "はれですが";
    c3->value = "晴れですが";
    c3->content_key = "はれ";
    c3->content_value = "晴れ";
  }

  Segments frozen_segs;
  *frozen_segs.add_segment() = live_segs.conversion_segment(0);
  *frozen_segs.add_segment() = live_segs.conversion_segment(1);
  *frozen_segs.add_segment() = live_segs.conversion_segment(2);

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_segs), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, _, _, _, _))
      .WillOnce(Return(false));
  ASSERT_TRUE(converter.Suggest(*composer_));

  EXPECT_CALL(*mock_converter, CommitSegments(_, _))
      .WillOnce([](Segments*, absl::Span<const size_t> cand_ids) {
        EXPECT_EQ(cand_ids.size(), 1);
        return true;
      });
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, _, _)).WillOnce(Return(true));
  EXPECT_CALL(*mock_converter, FinishConversion(_, _)).Times(1);
  converter.CommitPreedit(*composer_, Context::default_instance());

  commands::Output output;
  converter.FillOutput(*composer_, &output);
  EXPECT_EQ(output.result().value(), "今日の天気は晴れですが");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionTypoCorrectionAlertsImmediatelyAndPausesAutoCommit) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "8", 1);
  setenv("MOZC_TYPO_LIVE_ALERT", "true", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // Part 1: Active live conversion (not yet frozen) highlights typo segment
  // immediately with "補正" / "原文" diff.
  InsertASCIISequence("tnkiha", composer_.get());
  Segments active_live_segs;
  {
    Segment* s0 = active_live_segs.add_segment();
    s0->set_key("tん");
    converter::Candidate* c0 = s0->add_candidate();
    c0->key = "てんきは";
    c0->content_key = "てんき";
    c0->value = "天気は";
    c0->content_value = "天気";
    c0->converted_segment_count = 2;
    c0->attributes = converter::Attribute::TYPING_CORRECTION;

    Segment* s1 = active_live_segs.add_segment();
    s1->set_key("きは");
    s1->add_candidate()->value = "きは";
  }
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(active_live_segs), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.preedit().is_live_alert());
    ASSERT_EQ(output.preedit().segment_size(), 1);
    EXPECT_EQ(output.preedit().segment(0).value(), "天気は");
    EXPECT_EQ(output.preedit().segment(0).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
    ASSERT_EQ(output.preedit().live_alert_diffs_size(), 1);
    EXPECT_EQ(output.preedit().live_alert_diffs(0).zenzai_value(), "天気は");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).gru_value(), "tんきは");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).left_label(), "補正");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).right_label(), "原文");
  }

  // Part 2: When crossing threshold and freezing prefix, CONVERSION_KEY runs
  // with `force_live_typo_mode == true`, flags the frozen typo, and pauses
  // PopPendingAutoCommit.
  InsertASCIISequence("haredesuga", composer_.get());
  Segments live_segs_with_tail;
  *live_segs_with_tail.add_segment() = active_live_segs.conversion_segment(0);
  *live_segs_with_tail.add_segment() = active_live_segs.conversion_segment(1);
  {
    Segment* s2 = live_segs_with_tail.add_segment();
    s2->set_key("はれですが");
    converter::Candidate* c2 = s2->add_candidate();
    c2->key = "はれですが";
    c2->value = "晴れですが";
    c2->content_key = "はれ";
    c2->content_value = "晴れ";
  }
  Segments frozen_typo_segs;
  *frozen_typo_segs.add_segment() = active_live_segs.conversion_segment(0);
  *frozen_typo_segs.add_segment() = active_live_segs.conversion_segment(1);

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs_with_tail), Return(true)))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_TRUE(req.options().force_live_typo_mode);
        *segs = frozen_typo_segs;
        return true;
      });
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, _, _, _, _))
      .WillOnce([](const ConversionRequest& req, size_t, absl::string_view,
                   Segments*, std::vector<bool>*) {
        EXPECT_TRUE(req.options().force_live_typo_mode);
        return false;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 0);

  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    EXPECT_TRUE(output.preedit().is_live_alert());
    ASSERT_GE(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
    ASSERT_EQ(output.preedit().live_alert_diffs_size(), 1);
    EXPECT_EQ(output.preedit().live_alert_diffs(0).left_label(), "補正");
    EXPECT_EQ(output.preedit().live_alert_diffs(0).right_label(), "原文");
  }

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  unsetenv("MOZC_TYPO_LIVE_ALERT");
}

TEST_F(EngineConverterTest,
       SegmentFocusLastAndStepResizeRespectOriginalMultiSpanKeyLength) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("korehatwnki", composer_.get());
  Segments segs;
  {
    Segment* s0 = segs.add_segment();
    s0->set_key("これは");
    converter::Candidate* c0 = s0->add_candidate();
    c0->key = "これは";
    c0->value = "これは";
    c0->content_key = "これは";
    c0->content_value = "これは";

    // Multi-segment typo span covering seg[1..4): original key length is
    // "tw"(2) + "ん"(1) + "き"(1) = 4 chars, whereas corrected reading "たんき"
    // is 3 chars.
    Segment* s1 = segs.add_segment();
    s1->set_key("tw");
    converter::Candidate* c1 = s1->add_candidate();
    c1->key = "たんき";
    c1->value = "短期";
    c1->content_key = "たんき";
    c1->content_value = "短期";
    c1->converted_segment_count = 3;
    c1->attributes = converter::Attribute::TYPING_CORRECTION;

    Segment* s2 = segs.add_segment();
    s2->set_key("ん");
    s2->add_candidate()->value = "ん";

    Segment* s3 = segs.add_segment();
    s3->set_key("き");
    s3->add_candidate()->value = "き";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segs), Return(true)));
  ASSERT_TRUE(converter.Convert(*composer_));

  // Wrapping left from head (seg[0]) calls SegmentFocusLast(): must focus
  // seg[1] (the head of the trailing 3-segment span), NOT covered seg[3].
  EXPECT_CALL(*mock_converter, CommitSegmentValue(_, 0, 0))
      .WillOnce(Return(true));
  converter.SegmentFocusLeft();
  {
    commands::Output output;
    converter.FillOutput(*composer_, &output);
    ASSERT_EQ(output.preedit().segment_size(), 2);
    EXPECT_EQ(output.preedit().segment(0).value(), "これは");
    EXPECT_EQ(output.preedit().segment(1).value(), "短期");
    EXPECT_EQ(output.preedit().segment(1).annotation(),
              commands::Preedit::Segment::HIGHLIGHT);
  }

  // Shrinking seg[1] by 1 step must compute target_len = 4 - 1 = 3 chars
  // (offset_length = 3 - 2 = +1 from seg[1]'s raw key_len=2), and set
  // `is_manual_segment_resize = true`.
  EXPECT_CALL(*mock_converter, ResizeSegment(_, _, 1, 1))
      .WillOnce([](Segments*, const ConversionRequest& req, size_t, int) {
        EXPECT_TRUE(req.options().is_manual_segment_resize);
        return true;
      });
  converter.SegmentWidthShrink(*composer_);
}

TEST_F(EngineConverterTest,
       ConvertFromLiveTypoSnapsInitialFocusToMergedSpanHead) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_TYPO_LIVE_ALERT", "true", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("korehatestodesu", composer_.get());

  // Live conversion had seg[2] ("sとです") typo-flagged at char offset 4.
  Segments live_segs;
  {
    Segment* s0 = live_segs.add_segment();
    s0->set_key("これは");
    s0->add_candidate()->value = "これは";

    Segment* s1 = live_segs.add_segment();
    s1->set_key("て");
    s1->add_candidate()->value = "手";

    Segment* s2 = live_segs.add_segment();
    s2->set_key("sとです");
    converter::Candidate* c2 = s2->add_candidate();
    c2->key = "しょです";
    c2->value = "所です";
    c2->attributes = converter::Attribute::TYPING_CORRECTION;
  }

  // Normal Space conversion merges seg[1..3) into a single span=2 candidate
  // "テストです" anchored at seg[1].
  Segments conv_segs;
  {
    Segment* s0 = conv_segs.add_segment();
    s0->set_key("これは");
    s0->add_candidate()->value = "これは";

    Segment* s1 = conv_segs.add_segment();
    s1->set_key("て");
    converter::Candidate* c1 = s1->add_candidate();
    c1->key = "てすとです";
    c1->value = "テストです";
    c1->converted_segment_count = 2;
    c1->attributes = converter::Attribute::TYPING_CORRECTION;

    Segment* s2 = conv_segs.add_segment();
    s2->set_key("sとです");
    s2->add_candidate()->value = "sとです";
  }

  bool returned_live = false;
  bool returned_conv = false;
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillRepeatedly([&](const ConversionRequest& req, Segments* segs) {
        if (req.options().composer_key_selection ==
            ConversionRequest::PREDICTION_KEY) {
          if (!returned_live) {
            returned_live = true;
            *segs = live_segs;
            return true;
          }
          return false;
        }
        if (!returned_conv) {
          returned_conv = true;
          *segs = conv_segs;
          return true;
        }
        return false;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));
  ASSERT_TRUE(converter.Convert(*composer_));

  // Initial focus must snap to seg[1] (head of span=2), NOT covered seg[2],
  // preventing duplicate "テストですsとです" rendering.
  commands::Output output;
  converter.FillOutput(*composer_, &output);
  ASSERT_EQ(output.preedit().segment_size(), 2);
  EXPECT_EQ(output.preedit().segment(0).value(), "これは");
  EXPECT_EQ(output.preedit().segment(1).value(), "テストです");
  EXPECT_EQ(output.preedit().segment(1).annotation(),
            commands::Preedit::Segment::HIGHLIGHT);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_TYPO_LIVE_ALERT");
}

TEST_F(EngineConverterTest,
       ResizeSegmentWidthShrinksMultiSegmentCandidateToFirstSegmentLength) {
  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("aiue", composer_.get());
  Segments conv_segs;
  {
    Segment* s0 = conv_segs.add_segment();
    s0->set_key("あいう");
    auto* c0 = s0->add_candidate();
    c0->key = "あいうえ";
    c0->value = "相上";
    c0->converted_segment_count = 2;

    Segment* s1 = conv_segs.add_segment();
    s1->set_key("え");
    s1->add_candidate()->value = "絵";
  }

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(conv_segs), Return(true)));
  ASSERT_TRUE(converter.Convert(*composer_));

  // Shrinking span length 4 by -1 gives target_len = 3 == seg[0].key_len()
  // (offset_length = 0). EngineConverter must invoke ResizeSegments({3}).
  EXPECT_CALL(*mock_converter,
              ResizeSegments(_, _, 0, ::testing::ElementsAre(3)))
      .WillOnce(Return(true));
  converter.SegmentWidthShrink(*composer_);
}

TEST_F(EngineConverterTest, PopPendingAutoCommitRejectsStaleEditedPrefix) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "6", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyouhahashiwo", composer_.get());
  Segments segments1;
  {
    Segment* s0 = segments1.add_segment();
    s0->set_key("きょうは");
    auto* c0 = s0->add_candidate();
    c0->value = "今日は";
    c0->key = "きょうは";
    Segment* s1 = segments1.add_segment();
    s1->set_key("はしを");
    auto* c1 = s1->add_candidate();
    c1->value = "橋を";
    c1->key = "はしを";
  }
  Segments frozen_batch;
  *frozen_batch.add_segment() = segments1.conversion_segment(0);
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce(Return(false));
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(segments1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_batch), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Edit composer so it no longer starts with the frozen prefix "きょうは".
  composer_->Reset();
  InsertASCIISequence("betunobun", composer_.get());

  EXPECT_CALL(*mock_converter, CommitSegments(_, _)).Times(0);
  size_t consumed = 99;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 0);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionFreezePrefersPunctuationAndKeepsBackHalfUntouched) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "12", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 17 chars: "きょうは、"(5) + "あしたの"(4) + "てんきが"(4) + "はれです"(4).
  // Half is 8.5 chars; preferred window is [4.25, 12.75].
  // Even though cum=9 ("あしたの") is closer to 8.5, punctuation boundary
  // at cum=5 ("きょうは、") must be preferred.
  InsertASCIISequence("kyouha,ashitanotenkigaharedesu", composer_.get());

  Segments live_segs;
  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view val) {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c = s->add_candidate();
    c->key = std::string(key);
    c->value = std::string(val);
    c->content_key = std::string(key);
    c->content_value = std::string(val);
  };
  add_seg(&live_segs, "きょうは、", "今日は、");
  add_seg(&live_segs, "あしたの", "明日の");
  add_seg(&live_segs, "てんきが", "天気が");
  add_seg(&live_segs, "はれです", "晴れです");

  Segments full_segs;
  add_seg(&full_segs, "きょうは、", "今日は、");
  add_seg(&full_segs, "あしたの", "明日の(full)");
  add_seg(&full_segs, "てんきが", "天気が(full)");
  add_seg(&full_segs, "はれです", "晴れです(full)");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(full_segs), Return(true)));
  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "明日の天気が晴れです", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 1);
        EXPECT_EQ(segs->conversion_segment(0).key(), "きょうは、");
        flagged->assign(1, false);
        return false;
      });

  ASSERT_TRUE(converter.Suggest(*composer_));
  commands::Output out;
  converter.FillOutput(*composer_, &out);
  ASSERT_EQ(out.preedit().segment_size(), 4);
  EXPECT_EQ(out.preedit().segment(0).value(), "今日は、");
  // Back half must keep the live display untouched.
  EXPECT_EQ(out.preedit().segment(1).value(), "明日の");
  EXPECT_EQ(out.preedit().segment(2).value(), "天気が");
  EXPECT_EQ(out.preedit().segment(3).value(), "晴れです");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionFreezeRepairsCrossBoundarySplitAndRebuildsBackHalfLive) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "8", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  // 10 chars: live mis-splits across "きょういく" at char 4 ("きょうき"|"ょういくです"),
  // while full conversion repairs the boundary to char 3 ("きょう"|"きょういくです").
  InsertASCIISequence("kyoukyouikudesu", composer_.get());

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view val) {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c = s->add_candidate();
    c->key = std::string(key);
    c->value = std::string(val);
    c->content_key = std::string(key);
    c->content_value = std::string(val);
  };
  Segments live_segs;
  add_seg(&live_segs, "きょうき", "狂気");
  add_seg(&live_segs, "ょういくです", "養育です");

  Segments full_segs;
  add_seg(&full_segs, "きょう", "今日");
  add_seg(&full_segs, "きょういくです", "教育です(full)");

  Segments rem_live_segs;
  add_seg(&rem_live_segs, "きょういくです", "教育です");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        EXPECT_EQ(req.key(), "きょうきょういくです");
        EXPECT_EQ(req.options().composer_key_selection,
                  ConversionRequest::CONVERSION_KEY);
        *segs = full_segs;
        return true;
      })
      .WillOnce([&](const ConversionRequest& req, Segments* segs) {
        // Because char 3 did not match live's boundary at char 4, the back half
        // is re-run in lightweight live mode for "きょういくです".
        EXPECT_EQ(req.key(), "きょういくです");
        EXPECT_EQ(req.options().composer_key_selection,
                  ConversionRequest::PREDICTION_KEY);
        *segs = rem_live_segs;
        return true;
      });
  EXPECT_CALL(*mock_converter,
              ReviewLiveAutoCommit(_, 0, "教育です", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 1);
        EXPECT_EQ(segs->conversion_segment(0).key(), "きょう");
        EXPECT_EQ(segs->conversion_segment(0).candidate(0).value, "今日");
        flagged->assign(1, false);
        return false;
      });

  ASSERT_TRUE(converter.Suggest(*composer_));
  commands::Output out;
  converter.FillOutput(*composer_, &out);
  ASSERT_EQ(out.preedit().segment_size(), 2);
  EXPECT_EQ(out.preedit().segment(0).value(), "今日");
  EXPECT_EQ(out.preedit().segment(1).value(), "教育です");

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       LiveConversionGruPriorityMultiSegAlertHandsOffZenzaiAltToSpace) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "8", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  InsertASCIISequence("kyoukyouikutenkidesu", composer_.get());

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view val) {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c = s->add_candidate();
    c->key = std::string(key);
    c->value = std::string(val);
    c->content_key = std::string(key);
    c->content_value = std::string(val);
  };
  Segments live_segs;
  add_seg(&live_segs, "きょうき", "狂気");
  add_seg(&live_segs, "ょういく", "養育");
  add_seg(&live_segs, "てんきです", "天気です");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)));
  // Simulate GRU-priority unaligned multi-segment alert: segments stay as
  // {"狂気", "養育"} with only 1 candidate each, while live_alert_diffs carries
  // Zenzai's full-span alternative "今日教育".
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, "天気です", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        EXPECT_EQ(segs->conversion_segments_size(), 2);
        flagged->assign(2, true);
        segs->mutable_live_alert_diffs()->push_back(
            {"きょうきょういく", "今日教育", "狂気養育"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  // User presses Space: StartConversion merges "きょうきょういく" into 1 seg
  // with "狂気養育". Convert() must inject "今日教育" from live_alert_diffs at
  // candidate(1) and focus segment 0.
  Segments space_segs;
  add_seg(&space_segs, "きょうきょういく", "狂気養育");
  add_seg(&space_segs, "てんきです", "天気です");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(space_segs), Return(true)));
  ASSERT_TRUE(converter.Convert(*composer_));

  commands::Output out;
  converter.FillOutput(*composer_, &out);
  ASSERT_TRUE(out.has_candidate_window());
  bool found_zenzai_alt = false;
  for (int i = 0; i < out.candidate_window().candidate_size(); ++i) {
    if (out.candidate_window().candidate(i).value() == "今日教育") {
      found_zenzai_alt = true;
      break;
    }
  }
  EXPECT_TRUE(found_zenzai_alt);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       ToggleLiveReviewCandidatesAlignedBatchAndAutoCommitResume) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "8", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  InsertASCIISequence("hasiwokyootenkihawatarutenki", composer_.get());

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view v0, absl::string_view v1 = "",
                    uint32_t attrs = 0) {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c0 = s->add_candidate();
    c0->key = std::string(key);
    c0->value = std::string(v0);
    c0->content_key = std::string(key);
    c0->content_value = std::string(v0);
    c0->attributes = attrs;
    if (!v1.empty()) {
      auto* c1 = s->add_candidate();
      c1->key = std::string(key);
      c1->value = std::string(v1);
      c1->content_key = std::string(key);
      c1->content_value = std::string(v1);
    }
  };

  Segments live_segs;
  add_seg(&live_segs, "はしを", "橋を", "端を");
  add_seg(&live_segs, "きょお", "今日", "きょお",
          converter::Attribute::TYPING_CORRECTION);
  add_seg(&live_segs, "てんきは", "天気は", "転機は");
  add_seg(&live_segs, "わたるてんき", "渡る天気");

  Segments frozen_segs;
  add_seg(&frozen_segs, "はしを", "橋を", "端を");
  add_seg(&frozen_segs, "きょお", "今日", "きょお",
          converter::Attribute::TYPING_CORRECTION);
  add_seg(&frozen_segs, "てんきは", "天気は", "転機は");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_segs), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, "渡る天気", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(3, true);
        segs->mutable_live_alert_diffs()->push_back({"はしを", "端を", "橋を"});
        segs->mutable_live_alert_diffs()->push_back(
            {"てんきは", "転機は", "天気は"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  commands::Output out;
  converter.FillOutput(*composer_, &out);
  ASSERT_TRUE(out.preedit().is_live_alert());
  ASSERT_GE(out.preedit().live_alert_diffs_size(), 3);
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 2);
  EXPECT_EQ(out.preedit().live_alert_diffs(1).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).active_side(), 2);
  EXPECT_EQ(out.preedit().live_alert_diffs(2).left_label(), "補正");
  EXPECT_EQ(out.preedit().live_alert_diffs(2).active_side(), 0);

  // Auto-commit must stay suppressed before toggling.
  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // First toggle switches both Zenzai diffs together to Zenzai while leaving
  // the typo correction untouched.
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  out.Clear();
  converter.FillOutput(*composer_, &out);
  ASSERT_TRUE(out.preedit().is_live_alert());
  EXPECT_EQ(out.preedit().segment(0).value(), "端を");
  EXPECT_EQ(out.preedit().segment(1).value(), "今日");
  EXPECT_EQ(out.preedit().segment(2).value(), "転機は");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 1);
  EXPECT_EQ(out.preedit().live_alert_diffs(1).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).active_side(), 1);
  EXPECT_EQ(out.preedit().live_alert_diffs(2).left_label(), "補正");
  EXPECT_EQ(out.preedit().live_alert_diffs(2).active_side(), 0);

  // Second toggle switches both back to GRU and keeps auto-commit armed.
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  out.Clear();
  converter.FillOutput(*composer_, &out);
  ASSERT_TRUE(out.preedit().is_live_alert());
  EXPECT_EQ(out.preedit().segment(0).value(), "橋を");
  EXPECT_EQ(out.preedit().segment(1).value(), "今日");
  EXPECT_EQ(out.preedit().segment(2).value(), "天気は");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 2);
  EXPECT_EQ(out.preedit().live_alert_diffs(1).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).active_side(), 2);

  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));
  EXPECT_EQ(out.preedit().segment(0).value() +
                out.preedit().segment(1).value() +
                out.preedit().segment(2).value(),
            "橋を今日天気は");
  EXPECT_EQ(consumed, absl::string_view("はしをきょおてんきは").size() / 3);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       ToggleLiveReviewCandidatesUnalignedAndLatestBatchOnly) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "8", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);
  InsertASCIISequence("kyoukyouikutenkidesu", composer_.get());

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view v0, absl::string_view v1 = "") {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c0 = s->add_candidate();
    c0->key = std::string(key);
    c0->value = std::string(v0);
    c0->content_key = std::string(key);
    c0->content_value = std::string(v0);
    if (!v1.empty()) {
      auto* c1 = s->add_candidate();
      c1->key = std::string(key);
      c1->value = std::string(v1);
      c1->content_key = std::string(key);
      c1->content_value = std::string(v1);
    }
  };

  Segments live_segs1;
  add_seg(&live_segs1, "きょうき", "狂気");
  add_seg(&live_segs1, "ょういく", "養育");
  add_seg(&live_segs1, "てんきです", "天気です");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs1), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, "天気です", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(2, true);
        segs->mutable_live_alert_diffs()->push_back(
            {"きょうきょういく", "今日教育", "狂気養育"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Toggle unaligned 2-segment diff to single synthesized Zenzai candidate.
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  commands::Output out;
  converter.FillOutput(*composer_, &out);
  ASSERT_TRUE(out.preedit().is_live_alert());
  ASSERT_GE(out.preedit().segment_size(), 2);
  EXPECT_EQ(out.preedit().segment(0).value(), "今日教育");
  EXPECT_EQ(out.preedit().segment(1).value(), "天気です");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 1);

  // Toggle back restores both original segments cleanly.
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  out.Clear();
  converter.FillOutput(*composer_, &out);
  EXPECT_EQ(out.preedit().segment(0).value(), "狂気");
  EXPECT_EQ(out.preedit().segment(1).value(), "養育");
  EXPECT_EQ(out.preedit().segment(2).value(), "天気です");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 2);

  // Leave batch 1 on Zenzai ("今日教育"), then freeze batch 2 ("あめが").
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());

  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("amegafuritsuzuku", composer_.get());
  Segments live_segs2;
  add_seg(&live_segs2, "てんきです", "天気です");
  add_seg(&live_segs2, "あめが", "飴が", "雨が");
  add_seg(&live_segs2, "ふりつづく", "降り続く");
  Segments frozen_segs2;
  add_seg(&frozen_segs2, "てんきです", "天気です");
  add_seg(&frozen_segs2, "あめが", "飴が", "雨が");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live_segs2), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen_segs2), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 2, "降り続く", _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(4, false);
        (*flagged)[3] = true;
        segs->mutable_live_alert_diffs()->push_back({"あめが", "雨が", "飴が"});
        return true;
      });
  // Calling Suggest directly replaces the unfrozen tail while keeping batch 1
  // frozen segments intact.
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Now ToggleLiveReviewCandidates must toggle only batch 2 ("あめが"),
  // leaving batch 1 ("今日教育") untouched.
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  out.Clear();
  converter.FillOutput(*composer_, &out);
  ASSERT_GE(out.preedit().live_alert_diffs_size(), 2);
  EXPECT_EQ(out.preedit().segment(0).value(), "今日教育");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(0).active_side(), 1);
  EXPECT_EQ(out.preedit().segment(1).value(), "天気です");
  EXPECT_EQ(out.preedit().segment(2).value(), "雨が");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).left_label(), "Zenz");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).right_label(), "GRU");
  EXPECT_EQ(out.preedit().live_alert_diffs(1).active_side(), 1);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest, ZenzAlertDefersAutoCommitUntilHalfThresholdChars) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "12", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view v0, absl::string_view v1 = "") {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c0 = s->add_candidate();
    c0->key = std::string(key);
    c0->value = std::string(v0);
    c0->content_key = std::string(key);
    c0->content_value = std::string(v0);
    if (!v1.empty()) {
      auto* c1 = s->add_candidate();
      c1->key = std::string(key);
      c1->value = std::string(v1);
      c1->content_key = std::string(key);
      c1->content_value = std::string(v1);
    }
  };

  // Batch 1: 12 chars (25% frozen = 3 chars) triggers a Zenz warning.
  // origin = 12, min_confirm_chars = 6 -> must reach 18 chars.
  InsertASCIISequence("aiueokakikukekosasi", composer_.get());
  Segments live1;
  add_seg(&live1, "あいう", "相う", "愛う");
  add_seg(&live1, "えおかきくけこさし", "えおかきくけこさし");
  Segments frozen1;
  add_seg(&frozen1, "あいう", "相う", "愛う");

  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen1), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(1, true);
        segs->mutable_live_alert_diffs()->push_back({"あいう", "愛う", "相う"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));
  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // Batch 2: +3 chars -> total 15 chars (active 12 chars >= threshold).
  // Freezes cleanly with no warning, but 15 < 18 so commit stays deferred.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("suseso", composer_.get());
  Segments live2;
  add_seg(&live2, "えおかきくけ", "えおかきくけ");
  add_seg(&live2, "こさしすせそ", "こさしすせそ");
  Segments frozen2;
  add_seg(&frozen2, "えおかきくけ", "えおかきくけ");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live2), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen2), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 1, _, _, _))
      .WillOnce(Return(false));
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // +2 chars -> total 17 chars (< 18): still deferred.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("tati", composer_.get());
  Segments live3;
  add_seg(&live3, "こさしすせそたち", "こさしすせそたち");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live3), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // +1 char -> total 18 chars (== 18): arms auto_commit_pending_ = true.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("tu", composer_.get());
  Segments live4;
  add_seg(&live4, "こさしすせそたちつ", "こさしすせそたちつ");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live4), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 9);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       ZenzAlertCooldownExtendsRoundsUpAndAllowsShiftSpaceBypass) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  // threshold = 9 -> min_confirm_chars = ceil(9 / 2) = 5.
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "9", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view v0, absl::string_view v1 = "") {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c0 = s->add_candidate();
    c0->key = std::string(key);
    c0->value = std::string(v0);
    c0->content_key = std::string(key);
    c0->content_value = std::string(v0);
    if (!v1.empty()) {
      auto* c1 = s->add_candidate();
      c1->key = std::string(key);
      c1->value = std::string(v1);
      c1->content_key = std::string(key);
      c1->content_value = std::string(v1);
    }
  };

  // Batch 1 at 9 chars: Zenz warning -> origin = 9, needs 14.
  InsertASCIISequence("aiueokakikuke", composer_.get());
  Segments live1;
  add_seg(&live1, "あいう", "相う", "愛う");
  add_seg(&live1, "えおかきくけ", "えおかきくけ");
  Segments frozen1;
  add_seg(&frozen1, "あいう", "相う", "愛う");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen1), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(1, true);
        segs->mutable_live_alert_diffs()->push_back({"あいう", "愛う", "相う"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Batch 2 at 12 chars (+3): new Zenz warning extends origin to 12, needs 17.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("kosasi", composer_.get());
  Segments live2;
  add_seg(&live2, "えおか", "えおか");
  add_seg(&live2, "きくけこさし", "きくけこさし");
  Segments frozen2;
  add_seg(&frozen2, "えおか", "えおか");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live2), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen2), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 1, _, _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(2, false);
        (*flagged)[1] = true;
        segs->mutable_live_alert_diffs()->push_back(
            {"えおか", "絵丘", "えおか"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));

  // Batch 3 at 15 chars (< 17, though >= 9 + 5 = 14!): stays deferred.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("suseso", composer_.get());
  Segments live3;
  add_seg(&live3, "きくけ", "きくけ");
  add_seg(&live3, "こさしすせそ", "こさしすせそ");
  Segments frozen3;
  add_seg(&frozen3, "きくけ", "きくけ");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live3), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen3), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 2, _, _, _))
      .WillOnce(Return(false));
  ASSERT_TRUE(converter.Suggest(*composer_));
  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // +2 chars -> total 17 chars (== 12 + 5): releases auto-commit.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("tati", composer_.get());
  Segments live4;
  add_seg(&live4, "こさしすせそたち", "こさしすせそたち");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live4), Return(true)));
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 9);

  // Shift+Space bypasses cooldown immediately even at +0 chars.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  composer_->Reset();
  InsertASCIISequence("kosasisusesotatitu", composer_.get());
  Segments live5;
  add_seg(&live5, "こさし", "小差", "濃差");
  add_seg(&live5, "すせそたちつ", "すせそたちつ");
  Segments frozen5;
  add_seg(&frozen5, "こさし", "小差", "濃差");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live5), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen5), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce([](const ConversionRequest&, size_t, absl::string_view,
                   Segments* segs, std::vector<bool>* flagged) {
        flagged->assign(1, true);
        segs->mutable_live_alert_diffs()->push_back({"こさし", "濃差", "小差"});
        return true;
      });
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));
  ASSERT_TRUE(converter.ToggleLiveReviewCandidates());
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
}

TEST_F(EngineConverterTest,
       PureTypoAlertDoesNotTriggerHalfThresholdCooldown) {
  absl::SetFlag(&FLAGS_enable_live_conversion, true);
  setenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION", "false", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING", "true", 1);
  setenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT", "true", 1);
  setenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD", "12", 1);
  setenv("MOZC_TYPO_LIVE_ALERT", "true", 1);

  auto mock_converter = std::make_shared<MockConverter>();
  EngineConverter converter(mock_converter, request_, config_);

  auto add_seg = [](Segments* segs, absl::string_view key,
                    absl::string_view v0, absl::string_view v1 = "",
                    uint32_t attrs = 0) {
    Segment* s = segs->add_segment();
    s->set_key(key);
    auto* c0 = s->add_candidate();
    c0->key = std::string(key);
    c0->value = std::string(v0);
    c0->content_key = std::string(key);
    c0->content_value = std::string(v0);
    c0->attributes = attrs;
    if (!v1.empty()) {
      auto* c1 = s->add_candidate();
      c1->key = std::string(key);
      c1->value = std::string(v1);
      c1->content_key = std::string(key);
      c1->content_value = std::string(v1);
    }
  };

  // Batch 1 at 12 chars: pure typo warning (ReviewLiveAutoCommit returns false).
  InsertASCIISequence("aiueokakikukekosasi", composer_.get());
  Segments live1;
  add_seg(&live1, "あいう", "愛う", "あいう",
          converter::Attribute::TYPING_CORRECTION);
  add_seg(&live1, "えおかきくけこさし", "えおかきくけこさし");
  Segments frozen1;
  add_seg(&frozen1, "あいう", "愛う", "あいう",
          converter::Attribute::TYPING_CORRECTION);
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live1), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen1), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 0, _, _, _))
      .WillOnce(Return(false));
  ASSERT_TRUE(converter.Suggest(*composer_));
  size_t consumed = 0;
  EXPECT_FALSE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));

  // Batch 2 at 15 chars (+3 < 6): clean freeze must NOT be deferred.
  Mock::VerifyAndClearExpectations(mock_converter.get());
  InsertASCIISequence("suseso", composer_.get());
  Segments live2;
  add_seg(&live2, "えおかきくけ", "えおかきくけ");
  add_seg(&live2, "こさしすせそ", "こさしすせそ");
  Segments frozen2;
  add_seg(&frozen2, "えおかきくけ", "えおかきくけ");
  EXPECT_CALL(*mock_converter, StartConversion(_, _))
      .WillOnce(DoAll(SetArgPointee<1>(live2), Return(true)))
      .WillOnce(DoAll(SetArgPointee<1>(frozen2), Return(true)));
  EXPECT_CALL(*mock_converter, ReviewLiveAutoCommit(_, 1, _, _, _))
      .WillOnce(Return(false));
  ASSERT_TRUE(converter.Suggest(*composer_));
  EXPECT_TRUE(converter.PopPendingAutoCommit(
      *composer_, commands::Context::default_instance(), &consumed));
  EXPECT_EQ(consumed, 9);

  absl::SetFlag(&FLAGS_enable_live_conversion, false);
  unsetenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING");
  unsetenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT");
  unsetenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD");
  unsetenv("MOZC_TYPO_LIVE_ALERT");
}

}  // namespace engine
}  // namespace mozc
