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

#include "gui/config_dialog/settings_model.h"

#include <string>
#include <vector>

#include "config/gru_config.h"
#include "protocol/config.pb.h"
#include "testing/gunit.h"

namespace mozc {
namespace gui {
namespace {

TEST(SettingsModelTest, ComputeTierRoundTripAllModelsAvailable) {
  const ComputeTierModelAvailability avail{
      .has_xsmall_zenzai = true,
      .has_small_zenzai = true,
      .has_new_gru = true,
  };

  for (int t = 1; t <= 5; ++t) {
    const ComputeTier tier = static_cast<ComputeTier>(t);
    GruPenaltyConfig root;
    GruPenaltyConfig profile;
    ApplyComputeTier(tier, avail, &root, &profile);
    EXPECT_EQ(DetectComputeTier(root, profile, avail), tier) << "tier=" << t;
  }

  // Verify specific key parameters for each tier.
  GruPenaltyConfig root;
  GruPenaltyConfig profile;

  ApplyComputeTier(ComputeTier::kUltraLight, avail, &root, &profile);
  EXPECT_EQ(profile.neural_engine_mode, "gru");
  EXPECT_EQ(root.gru_model_path, "");
  EXPECT_EQ(root.live_conversion_length_threshold, 12);

  ApplyComputeTier(ComputeTier::kLight, avail, &root, &profile);
  EXPECT_EQ(profile.neural_engine_mode, "auto");
  EXPECT_EQ(root.zenzai_model_path, "zenz-v3.2-xsmall-Q5_K_M.gguf");
  EXPECT_EQ(root.gru_model_path, "");
  EXPECT_EQ(root.live_conversion_length_threshold, 16);

  ApplyComputeTier(ComputeTier::kBalanced, avail, &root, &profile);
  EXPECT_EQ(profile.neural_engine_mode, "auto");
  EXPECT_EQ(root.zenzai_model_path, "");
  EXPECT_EQ(root.gru_model_path, "");
  EXPECT_EQ(root.live_conversion_length_threshold, 20);

  ApplyComputeTier(ComputeTier::kHighQuality, avail, &root, &profile);
  EXPECT_EQ(profile.neural_engine_mode, "auto");
  EXPECT_EQ(root.zenzai_model_path, "");
  EXPECT_EQ(root.gru_model_path, "grumodel_new.bin");
  EXPECT_EQ(root.gru_chardata_path, "chardata_new.bin");
  EXPECT_EQ(root.live_conversion_length_threshold, 24);

  ApplyComputeTier(ComputeTier::kMaxAccuracy, avail, &root, &profile);
  EXPECT_EQ(profile.neural_engine_mode, "zenzai");
  EXPECT_EQ(root.zenzai_model_path, "");
  EXPECT_EQ(root.gru_model_path, "grumodel_new.bin");
  EXPECT_EQ(root.gru_chardata_path, "chardata_new.bin");
  EXPECT_EQ(root.live_conversion_length_threshold, 28);
  EXPECT_EQ(profile.zenzai_max_rerank_candidates, 8);
  EXPECT_EQ(profile.zenzai_max_beam_candidates, 8);
}

TEST(SettingsModelTest, ComputeTierFallbackWhenOptionalModelsMissing) {
  const ComputeTierModelAvailability avail{
      .has_xsmall_zenzai = false,
      .has_small_zenzai = true,
      .has_new_gru = false,
  };

  GruPenaltyConfig root;
  GruPenaltyConfig profile;
  ApplyComputeTier(ComputeTier::kLight, avail, &root, &profile);
  EXPECT_EQ(root.zenzai_model_path, "");
  EXPECT_EQ(DetectComputeTier(root, profile, avail), ComputeTier::kLight);

  ApplyComputeTier(ComputeTier::kHighQuality, avail, &root, &profile);
  EXPECT_EQ(root.gru_model_path, "");
  EXPECT_EQ(root.gru_chardata_path, "");
  EXPECT_EQ(DetectComputeTier(root, profile, avail), ComputeTier::kHighQuality);
}

TEST(SettingsModelTest, ComputeTierFactoryDefaultsAndCustomDetection) {
  const ComputeTierModelAvailability avail{
      .has_xsmall_zenzai = true,
      .has_small_zenzai = true,
      .has_new_gru = true,
  };

  // Untouched factory defaults map to Tier 3 (Balanced) cleanly.
  GruPenaltyConfig factory_root;
  GruPenaltyConfig factory_profile;
  EXPECT_EQ(DetectComputeTier(factory_root, factory_profile, avail),
            ComputeTier::kBalanced);

  // Tweaking individual parameters in Advanced Settings triggers kCustom.
  GruPenaltyConfig custom_root = factory_root;
  custom_root.live_conversion_length_threshold = 32;
  EXPECT_EQ(DetectComputeTier(custom_root, factory_profile, avail),
            ComputeTier::kCustom);

  GruPenaltyConfig disabled_zenzai = factory_root;
  disabled_zenzai.enable_zenzai_rewriter = false;
  EXPECT_EQ(DetectComputeTier(disabled_zenzai, factory_profile, avail),
            ComputeTier::kCustom);
}

TEST(SettingsModelTest, BundledTogglesDetectPartialCustom) {
  config::Config cfg;
  ApplySuggestEnabled(true, &cfg);
  EXPECT_EQ(GetSuggestState(cfg), BundledSettingState::kOn);
  cfg.set_use_realtime_conversion(false);
  EXPECT_EQ(GetSuggestState(cfg), BundledSettingState::kPartialCustom);
  ApplySuggestEnabled(false, &cfg);
  EXPECT_EQ(GetSuggestState(cfg), BundledSettingState::kOff);

  GruPenaltyConfig prof;
  ApplyLearningEnabled(true, &cfg, &prof);
  EXPECT_EQ(GetLearningState(cfg, prof), BundledSettingState::kOn);
  prof.enable_zenzai_personalization = false;
  EXPECT_EQ(GetLearningState(cfg, prof), BundledSettingState::kPartialCustom);
  ApplyLearningEnabled(false, &cfg, &prof);
  EXPECT_EQ(GetLearningState(cfg, prof), BundledSettingState::kOff);
  EXPECT_EQ(cfg.history_learning_level(), config::Config::NO_HISTORY);

  GruPenaltyConfig root;
  ApplyEnglishFallbackEnabled(true, &root, &prof);
  EXPECT_EQ(GetEnglishFallbackState(root, prof), BundledSettingState::kOn);
  root.enable_live_conversion_english_fallback = false;
  EXPECT_EQ(GetEnglishFallbackState(root, prof),
            BundledSettingState::kPartialCustom);
}

TEST(SettingsModelTest, AppProfileMapRoundTrip) {
  const std::vector<AppProfileEntry> parsed = ParseAppProfileMap(
      "code:coding, cursor : coding , , invalid_no_colon, slack:business");
  ASSERT_EQ(parsed.size(), 3);
  EXPECT_EQ(parsed[0].app_name, "code");
  EXPECT_EQ(parsed[0].profile_name, "coding");
  EXPECT_EQ(parsed[1].app_name, "cursor");
  EXPECT_EQ(parsed[1].profile_name, "coding");
  EXPECT_EQ(parsed[2].app_name, "slack");
  EXPECT_EQ(parsed[2].profile_name, "business");

  EXPECT_EQ(SerializeAppProfileMap(parsed),
            "code:coding,cursor:coding,slack:business");

  // Delimiters inside app names are stripped so INI serialization stays valid.
  const std::vector<AppProfileEntry> dirty_entries = {
      {"foo:bar,baz\n", "coding"},
      {":,,\r\n", "business"},
  };
  EXPECT_EQ(SerializeAppProfileMap(dirty_entries), "foobarbaz:coding");
}

TEST(SettingsModelTest, StateProfileLoadAndFinalizePreservesCustomProfile) {
  GruPenaltyConfig root;
  root.current_profile = "coding";
  root.live_conversion_length_threshold = 20;
  GruPenaltyConfig coding_override = root;
  coding_override.neural_engine_mode = "zenzai";
  coding_override.zenzai_max_rerank_candidates = 9;
  root.profiles["coding"] = coding_override;

  ConfigDialogState state;
  LoadGruConfigIntoState(root, &state);
  EXPECT_EQ(state.current_profile, "coding");
  EXPECT_EQ(ActiveProfile(state).neural_engine_mode, "zenzai");
  EXPECT_EQ(ActiveProfile(state).zenzai_max_rerank_candidates, 9);

  // User path should stay unexpanded (empty) on working profile copies.
  EXPECT_EQ(ActiveProfile(state).gru_user_model_path, "");
  EXPECT_EQ(ActiveProfile(state).zenzai_user_ngram_path, "");

  MutableActiveProfile(&state)->enable_instant_mode = true;
  const GruPenaltyConfig finalized = FinalizeRootGruConfig(state);
  EXPECT_EQ(finalized.current_profile, "coding");
  ASSERT_TRUE(finalized.profiles.count("coding") > 0);
  EXPECT_TRUE(finalized.profiles.at("coding").enable_instant_mode);
  EXPECT_EQ(finalized.profiles.at("coding").neural_engine_mode, "zenzai");
}

}  // namespace
}  // namespace gui
}  // namespace mozc
