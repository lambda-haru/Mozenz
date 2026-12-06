// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include "zenzai/segment_aligner.h"

#include <cstdint>
#include <string>
#include <vector>

#include "converter/candidate.h"
#include "converter/immutable_converter_interface.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "testing/gunit.h"

namespace mozc {
namespace zenzai {
namespace {

void AddSeg(Segments* segments, absl::string_view key,
            const std::vector<std::string>& cands) {
  Segment* seg = segments->add_segment();
  seg->set_key(key);
  for (const auto& c : cands) {
    auto* cand = seg->add_candidate();
    cand->key = std::string(key);
    cand->value = c;
    cand->content_key = std::string(key);
    cand->content_value = c;
  }
}

class StubImmutableConverter : public ImmutableConverterInterface {
 public:
  bool Convert(const ConversionOptions& options,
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

TEST(SegmentAlignerTest, ExactTop1AndCandidateDpMatch) {
  Segments segments;
  AddSeg(&segments, "きょうは", {"今日は", "京は"});
  AddSeg(&segments, "いいてんき", {"良い天気", "いい天気"});

  auto top1 = AlignToExistingSegments(segments, 0, 2, "今日は良い天気");
  ASSERT_TRUE(top1.has_value());
  EXPECT_EQ(*top1, (std::vector<std::string>{"今日は", "良い天気"}));

  auto dp = AlignToExistingSegments(segments, 0, 2, "京はいい天気");
  ASSERT_TRUE(dp.has_value());
  EXPECT_EQ(*dp, (std::vector<std::string>{"京は", "いい天気"}));
}

TEST(SegmentAlignerTest, KanaAnchorAlignmentSplitsNovelKanjiWithKanaBoundary) {
  Segments segments;
  AddSeg(&segments, "わたしの", {"私の"});
  AddSeg(&segments, "なまえは", {"名前は"});

  // Neither novel kanji string is in Mozc candidates, but kana particles anchor.
  auto aligned = AlignToExistingSegments(segments, 0, 2, "わたくしの名前ハ");
  ASSERT_TRUE(aligned.has_value());
  EXPECT_EQ(*aligned, (std::vector<std::string>{"わたくしの", "名前ハ"}));
}

TEST(SegmentAlignerTest, UnalignedCompoundKanjiReturnsNulloptAndProposesResize) {
  Segments segments;
  AddSeg(&segments, "きょうき", {"狂気"});
  AddSeg(&segments, "ょういく", {"養育"});

  EXPECT_FALSE(AlignToExistingSegments(segments, 0, 2, "今日教育").has_value());

  StubImmutableConverter stub;
  auto sizes = ProposeResizeForOutput(segments, 0, 2, "今日教育", &stub);
  ASSERT_TRUE(sizes.has_value());
  EXPECT_EQ(*sizes, (std::vector<uint8_t>{3, 5}));
}

TEST(SegmentAlignerTest, ProposeResizeFallsBackToMergeAndRespectsAtomicSpans) {
  Segments segments;
  AddSeg(&segments, "てす", {"てす"});
  AddSeg(&segments, "とだよ", {"とだよ"});
  // Suppose span [1, 2) inside total key "てすとだよ" is an atomic romaji span
  // ("す" + "と" = "st"?); merging whole [0, 2) does not split it.
  segments.set_atomic_romaji_spans({{1, 2}});

  auto sizes = ProposeResizeForOutput(segments, 0, 2, "テストだよ", nullptr);
  ASSERT_TRUE(sizes.has_value());
  EXPECT_EQ(*sizes, (std::vector<uint8_t>{5}));
}

}  // namespace
}  // namespace zenzai
}  // namespace mozc
