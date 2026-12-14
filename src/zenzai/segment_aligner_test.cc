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

TEST(SegmentAlignerTest, HybridAnchorAlignsMidKanjiAndNovelBetweenAnchors) {
  {
    Segments segments;
    AddSeg(&segments, "きょう", {"今日"});
    AddSeg(&segments, "ずんだ", {"順だ"});
    AddSeg(&segments, "です", {"です"});

    auto aligned = AlignToExistingSegments(segments, 0, 3, "今日ずんだです");
    ASSERT_TRUE(aligned.has_value());
    EXPECT_EQ(*aligned, (std::vector<std::string>{"今日", "ずんだ", "です"}));
  }
  {
    Segments segments;
    AddSeg(&segments, "きょう", {"今日"});
    AddSeg(&segments, "おいしい", {"美味しい"});
    AddSeg(&segments, "ぱん", {"パン"});

    auto aligned = AlignToExistingSegments(segments, 0, 3, "今日旨パン");
    ASSERT_TRUE(aligned.has_value());
    EXPECT_EQ(*aligned, (std::vector<std::string>{"今日", "旨", "パン"}));
  }
}

TEST(SegmentAlignerTest, HybridAnchorRejectsMidKatakanaAndSingleKanaToKanji) {
  {
    Segments segments;
    AddSeg(&segments, "てす", {"手数"});
    AddSeg(&segments, "とだよ", {"とだよ"});
    EXPECT_FALSE(
        AlignToExistingSegments(segments, 0, 2, "テストだよ").has_value());
  }
  {
    Segments segments;
    AddSeg(&segments, "きょう", {"今日", "京"});
    AddSeg(&segments, "と", {"と"});
    EXPECT_FALSE(AlignToExistingSegments(segments, 0, 2, "京都").has_value());
  }
}

TEST(SegmentAlignerTest, ComputeSegmentDiffChunksIsolatesNonAdjacentDiffs) {
  {
    std::vector<std::string> drafts = {"今日", "わ", "天気", "だ", "ね"};
    auto chunks = ComputeSegmentDiffChunks(drafts, "今日は天気ですね");
    ASSERT_EQ(chunks.size(), 2);
    EXPECT_EQ(chunks[0].first_seg, 1);
    EXPECT_EQ(chunks[0].last_seg, 1);
    EXPECT_EQ(chunks[0].zenzai_text, "は");
    EXPECT_EQ(chunks[1].first_seg, 3);
    EXPECT_EQ(chunks[1].last_seg, 3);
    EXPECT_EQ(chunks[1].zenzai_text, "です");
  }
  {
    std::vector<std::string> drafts = {"私", "狂気", "養育", "です"};
    auto chunks = ComputeSegmentDiffChunks(drafts, "私今日教育です");
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks[0].first_seg, 1);
    EXPECT_EQ(chunks[0].last_seg, 2);
    EXPECT_EQ(chunks[0].zenzai_text, "今日教育");
  }
  {
    std::vector<std::string> drafts = {"今日", "は", "晴れ"};
    auto chunks = ComputeSegmentDiffChunks(drafts, "今日晴れ");
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks[0].first_seg, 1);
    EXPECT_EQ(chunks[0].last_seg, 1);
    EXPECT_TRUE(chunks[0].zenzai_text.empty());
  }
}

class HistoryVerifyingImmutableConverter : public ImmutableConverterInterface {
 public:
  bool Convert(const ConversionOptions& options,
               Segments* segments) const override {
    seen_history_count = segments->history_segments_size();
    seen_conv_count = segments->conversion_segments_size();
    seen_atomic_spans = segments->atomic_romaji_spans();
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

  mutable size_t seen_history_count = 0;
  mutable size_t seen_conv_count = 0;
  mutable std::vector<std::pair<size_t, size_t>> seen_atomic_spans;
};

TEST(SegmentAlignerTest, ProposeResizeDetailedUsesHistoryForSpanStartAboveZero) {
  Segments segments;
  Segment* h0 = segments.add_segment();
  h0->set_segment_type(Segment::HISTORY);
  h0->set_key("わたしは");
  h0->add_candidate()->value = "私は";

  Segment* p0 = segments.add_segment();
  p0->set_segment_type(Segment::FREE);
  p0->set_key("いま");
  p0->add_candidate()->value = "今";

  AddSeg(&segments, "きょうき", {"狂気"});
  AddSeg(&segments, "ょういく", {"養育"});
  // Atomic span on conv seg 0 ("いま" at [0, 2)) and inside target [2, 4).
  segments.set_atomic_romaji_spans({{0, 2}, {2, 2}});

  HistoryVerifyingImmutableConverter stub;
  auto proposal = ProposeResizeDetailed(segments, 2, 4, "今日教育", &stub);
  ASSERT_TRUE(proposal.has_value());
  EXPECT_EQ(stub.seen_history_count, 2);
  EXPECT_EQ(stub.seen_conv_count, 1);
  ASSERT_EQ(stub.seen_atomic_spans.size(), 1);
  EXPECT_EQ(stub.seen_atomic_spans[0], (std::pair<size_t, size_t>{0, 2}));
  EXPECT_EQ(proposal->segment_char_sizes, (std::vector<uint8_t>{3, 5}));
  EXPECT_EQ(proposal->segment_values, (std::vector<std::string>{"今日", "教育"}));
}

TEST(SegmentAlignerTest,
     HybridAnchorBlocksMidKatakanaWeakSplitAndOkuriganaMultiKanjiBridge) {
  {
    Segments segments;
    AddSeg(&segments, "ばい", {"バイ", "倍"});
    AddSeg(&segments, "たこうしきとは", {"多項式とは"});
    EXPECT_FALSE(
        AlignToExistingSegments(segments, 0, 2, "バイタ公式とは").has_value());
  }
  {
    Segments segments;
    AddSeg(&segments, "げーるの", {"ゲールの"});
    AddSeg(&segments, "ばいた", {"売女", "ばいた"});
    AddSeg(&segments, "こうしきとは", {"項式とは", "公式とは"});
    EXPECT_FALSE(AlignToExistingSegments(segments, 0, 3, "ゲールの陪多項式とは")
                     .has_value());
  }
}

}  // namespace
}  // namespace zenzai
}  // namespace mozc
