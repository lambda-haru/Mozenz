// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include "zenzai/personal_ngram.h"

#include <filesystem>
#include <string>
#include <vector>

#include "testing/gunit.h"
#include "testing/mozctest.h"

namespace mozc {
namespace zenzai {
namespace {

class PersonalNgramTest : public mozc::testing::TestWithTempUserProfile {};

TEST_F(PersonalNgramTest, LearnsAppliesBiasAndRevertsExactly) {
  PersonalNgramModel model;
  model.set_vocab_fingerprint(123456789ULL);

  const uint64_t rhash = PersonalNgramModel::ComputeReadingHash("キョウ");
  const std::vector<int32_t> ctx = {10, 20};
  const std::vector<int32_t> out = {30, 40};

  PersonalNgramModel::TrainConfig cfg;
  cfg.learning_rate = 0.5f;
  cfg.max_weight = 4.0f;
  cfg.decay = 0.98f;
  model.TrainOnTokens(ctx, out, rhash, cfg);
  EXPECT_TRUE(model.has_revert_snapshot());
  EXPECT_GT(model.EntryCount(), 0u);

  std::vector<float> logits(100, 0.0f);
  model.ApplyLogitBias(10, 20, rhash, logits.data(), 100, 1.5f);
  EXPECT_GT(logits[30], 0.0f);
  EXPECT_FLOAT_EQ(logits[31], 0.0f);

  std::vector<float> next_logits(100, 0.0f);
  model.ApplyLogitBias(20, 30, rhash, next_logits.data(), 100, 1.5f);
  EXPECT_GT(next_logits[40], 0.0f);

  ASSERT_TRUE(model.RevertLastTrainStep());
  EXPECT_FALSE(model.has_revert_snapshot());
  EXPECT_EQ(model.EntryCount(), 0u);

  std::vector<float> reverted_logits(100, 0.0f);
  model.ApplyLogitBias(10, 20, rhash, reverted_logits.data(), 100, 1.5f);
  EXPECT_FLOAT_EQ(reverted_logits[30], 0.0f);
}

TEST_F(PersonalNgramTest, InstantModeOverridesPriorPreferenceAndReverts) {
  PersonalNgramModel model;
  const uint64_t rhash = PersonalNgramModel::ComputeReadingHash("ハシ");
  const std::vector<int32_t> ctx = {1, 2};

  PersonalNgramModel::TrainConfig normal_cfg;
  normal_cfg.learning_rate = 0.4f;
  model.TrainOnTokens(ctx, {10}, rhash, normal_cfg);
  model.TrainOnTokens(ctx, {10}, rhash, normal_cfg);

  PersonalNgramModel::TrainConfig instant_cfg;
  instant_cfg.instant_mode = true;
  instant_cfg.instant_boost = 4.0f;
  model.TrainOnTokens(ctx, {20}, rhash, instant_cfg);

  std::vector<float> logits(50, 0.0f);
  model.ApplyLogitBias(1, 2, rhash, logits.data(), 50, 1.0f);
  EXPECT_GT(logits[20], logits[10]);

  ASSERT_TRUE(model.RevertLastTrainStep());
  std::vector<float> after_revert(50, 0.0f);
  model.ApplyLogitBias(1, 2, rhash, after_revert.data(), 50, 1.0f);
  EXPECT_GT(after_revert[10], after_revert[20]);
  EXPECT_FLOAT_EQ(after_revert[20], 0.0f);
}

TEST_F(PersonalNgramTest, SaveLoadAndFingerprintMismatch) {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "mozenz_personal_ngram_test";
  std::filesystem::create_directories(dir);
  const std::string path = (dir / "ngram.bin").string();
  std::filesystem::remove(path);

  const uint64_t rhash = PersonalNgramModel::ComputeReadingHash("テンキ");
  {
    PersonalNgramModel model;
    model.set_vocab_fingerprint(9999ULL);
    PersonalNgramModel::TrainConfig cfg;
    cfg.learning_rate = 0.8f;
    model.TrainOnTokens({5, 6}, {7, 8}, rhash, cfg);
    ASSERT_TRUE(model.Save(path));
  }

  {
    PersonalNgramModel loaded_ok;
    ASSERT_TRUE(loaded_ok.Load(path, 9999ULL));
    std::vector<float> logits(20, 0.0f);
    loaded_ok.ApplyLogitBias(5, 6, rhash, logits.data(), 20, 1.0f);
    EXPECT_GT(logits[7], 0.0f);
  }

  {
    PersonalNgramModel loaded_mismatch;
    EXPECT_FALSE(loaded_mismatch.Load(path, 1111ULL));
    EXPECT_EQ(loaded_mismatch.EntryCount(), 0u);
  }

  std::filesystem::remove_all(dir);
}

TEST_F(PersonalNgramTest,
       ReadingOnlyBiasIgnoresUnscopedCrossReadingBigramsAndTrigrams) {
  PersonalNgramModel model;
  const uint64_t rhash1 = PersonalNgramModel::ComputeReadingHash("スペース");
  const uint64_t rhash2 = PersonalNgramModel::ComputeReadingHash("スベテ");

  PersonalNgramModel::TrainConfig cfg;
  cfg.learning_rate = 1.0f;
  model.TrainOnTokens({1, 2}, {30, 40}, rhash1, cfg);

  // When reading_only=true, another reading gets zero bias even when context
  // tokens {1, 2} or {2, 30} match.
  std::vector<float> other_reading_logits0(100, 0.0f);
  model.ApplyLogitBias(1, 2, rhash2, other_reading_logits0.data(), 100, 2.0f,
                       /*reading_only=*/true);
  EXPECT_FLOAT_EQ(other_reading_logits0[30], 0.0f);

  std::vector<float> other_reading_logits1(100, 0.0f);
  model.ApplyLogitBias(2, 30, rhash2, other_reading_logits1.data(), 100, 2.0f,
                       /*reading_only=*/true);
  EXPECT_FLOAT_EQ(other_reading_logits1[40], 0.0f);

  // Matching reading still receives reading-scoped bias.
  std::vector<float> same_reading_logits0(100, 0.0f);
  model.ApplyLogitBias(1, 2, rhash1, same_reading_logits0.data(), 100, 2.0f,
                       /*reading_only=*/true);
  EXPECT_GT(same_reading_logits0[30], 0.0f);

  std::vector<float> same_reading_logits1(100, 0.0f);
  model.ApplyLogitBias(2, 30, rhash1, same_reading_logits1.data(), 100, 2.0f,
                       /*reading_only=*/true);
  EXPECT_GT(same_reading_logits1[40], 0.0f);
}

TEST_F(PersonalNgramTest, CollectLogitBiasesMatchesApplyLogitBias) {
  PersonalNgramModel model;
  const uint64_t rhash = PersonalNgramModel::ComputeReadingHash("キョウ");
  PersonalNgramModel::TrainConfig cfg;
  cfg.learning_rate = 0.7f;
  model.TrainOnTokens({10, 20}, {30, 40}, rhash, cfg);

  std::vector<float> dense(100, 0.0f);
  model.ApplyLogitBias(10, 20, rhash, dense.data(), 100, 1.5f, false);

  std::vector<std::pair<int32_t, float>> sparse;
  model.CollectLogitBiases(10, 20, rhash, 100, 1.5f, false, &sparse);
  std::vector<float> reconstructed(100, 0.0f);
  for (const auto& [tok, bias] : sparse) {
    reconstructed[tok] += bias;
  }
  for (size_t i = 0; i < dense.size(); ++i) {
    EXPECT_FLOAT_EQ(reconstructed[i], dense[i]);
  }
}

}  // namespace
}  // namespace zenzai
}  // namespace mozc
