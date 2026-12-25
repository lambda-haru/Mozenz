// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include "zenzai/prompt_builder.h"

#include "testing/gunit.h"

namespace mozc {
namespace zenzai {
namespace {

TEST(PromptBuilderTest, BuildsV3PromptWithAllControls) {
  PromptInput input;
  input.version = PromptVersion::kV3;
  input.profile = "エンジニア";
  input.topic = "プログラミング";
  input.style = "技術文書";
  input.preference = "簡潔";
  input.left_context = "システムを";
  input.right_context = "しました。";
  input.reading_hiragana = "こうちく";

  const std::string prompt = BuildZenzaiPrompt(input);
  EXPECT_EQ(prompt,
            "\uEE03エンジニア\uEE04プログラミング\uEE05技術文書\uEE06簡潔"
            "\uEE02システムを\uEE07しました。\uEE00コウチク\uEE01");
}

TEST(PromptBuilderTest, BuildsV1AndV2Prompts) {
  PromptInput input;
  input.left_context = "今日は";
  input.right_context = "ですね";
  input.profile = "無視される";
  input.reading_hiragana = "いいてんき";

  input.version = PromptVersion::kV1;
  EXPECT_EQ(BuildZenzaiPrompt(input), "\uEE00イイテンキ\uEE01");

  input.version = PromptVersion::kV2;
  EXPECT_EQ(BuildZenzaiPrompt(input), "\uEE02今日は\uEE00イイテンキ\uEE01");
}

TEST(PromptBuilderTest, TruncatesLeftTailAndRightHeadAndStripsControls) {
  PromptInput input;
  input.version = PromptVersion::kV3;
  input.left_context = "あいうえおかきくけこ";
  input.right_context = "さしすせそたちつてと";
  input.reading_hiragana = "てすと\uEE01";
  input.profile = "p\uEE02\nq";
  input.max_left_context_chars = 4;
  input.max_right_context_chars = 3;

  const std::string prompt = BuildZenzaiPrompt(input);
  EXPECT_EQ(prompt,
            "\uEE03p q\uEE02きくけこ\uEE07さしす\uEE00テスト\uEE01");
}

TEST(PromptBuilderTest, ParsesPromptVersions) {
  EXPECT_EQ(ParsePromptVersion("v1"), PromptVersion::kV1);
  EXPECT_EQ(ParsePromptVersion("V2"), PromptVersion::kV2);
  EXPECT_EQ(ParsePromptVersion("v2.5"), PromptVersion::kV2);
  EXPECT_EQ(ParsePromptVersion("v3"), PromptVersion::kV3);
  EXPECT_EQ(ParsePromptVersion("unknown"), PromptVersion::kV3);
}

TEST(PromptBuilderTest, DetectsAndStripsControlTokens) {
  EXPECT_FALSE(ContainsZenzaiControlToken("普通の日本語"));
  EXPECT_TRUE(ContainsZenzaiControlToken("あ\uEE00い"));
  EXPECT_TRUE(ContainsZenzaiControlToken("\uEE07"));
  EXPECT_EQ(StripZenzaiControlTokens("あ\uEE00い\uEE07う"), "あいう");
}

TEST(PromptBuilderTest, BuildsReadingFreeContextPrompt) {
  PromptInput input;
  input.version = PromptVersion::kV3;
  input.topic = "プログラミング・技術";
  input.left_context = "新しい";
  input.right_context = "を作成する";
  input.reading_hiragana = "のて";

  EXPECT_EQ(BuildZenzaiReadingFreePrompt(input),
            "\uEE04プログラミング・技術\uEE02新しい\uEE07を作成する\uEE01");

  input.version = PromptVersion::kV2;
  EXPECT_EQ(BuildZenzaiReadingFreePrompt(input), "\uEE02新しい\uEE01");

  input.version = PromptVersion::kV1;
  EXPECT_EQ(BuildZenzaiReadingFreePrompt(input), "\uEE01");
}

}  // namespace
}  // namespace zenzai
}  // namespace mozc
