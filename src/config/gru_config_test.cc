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

#include "config/gru_config.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "base/file_util.h"
#include "protocol/commands.pb.h"
#include "testing/gunit.h"
#include "testing/mozctest.h"

namespace mozc {
namespace config {
namespace {

class GruConfigModeIndicatorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    GruConfigManager::InvalidateConfigCache();
    GruConfigManager::ClearAllWindowProfileOverrides();
    const char* tmp = std::getenv("TEST_TMPDIR");
    if (tmp != nullptr && tmp[0] != '\0') {
      test_dir_ = tmp;
    } else {
      test_dir_ = testing::GetSourcePath({"config", "test_tmp"});
    }
    std::error_code ec;
    std::filesystem::create_directories(test_dir_, ec);
    config_file_ = FileUtil::JoinPath(test_dir_, "test_gru_config.ini");
    std::filesystem::remove(config_file_, ec);
  }

  void TearDown() override {
    GruConfigManager::ClearAllWindowProfileOverrides();
    std::error_code ec;
    std::filesystem::remove(config_file_, ec);
    GruConfigManager::InvalidateConfigCache();
  }

  std::string test_dir_;
  std::string config_file_;
};

TEST_F(GruConfigModeIndicatorTest, FormatModeIndicatorLabel) {
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("あ", false, "coding", true),
      "あ [coding]");
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("あ", false, "default", true),
      "あ [default]");
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("ア", false, "business", true),
      "ア [business]");
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("A", true, "coding", true),
      "A");
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("あ", false, "coding", false),
      "あ");
  EXPECT_EQ(
      GruConfigManager::FormatModeIndicatorLabel("あ", false, "", true),
      "あ");
}

TEST_F(GruConfigModeIndicatorTest, ExtractAppNameFromExecutablePath) {
  EXPECT_EQ(GruConfigManager::ExtractAppNameFromExecutablePath(
                "C:\\Program Files\\Microsoft VS Code\\Code.exe"),
            "Code");
  EXPECT_EQ(
      GruConfigManager::ExtractAppNameFromExecutablePath("D:\\Apps\\Slack.EXE"),
      "Slack");
  EXPECT_EQ(GruConfigManager::ExtractAppNameFromExecutablePath("/usr/bin/code"),
            "code");
  EXPECT_EQ(GruConfigManager::ExtractAppNameFromExecutablePath("  notepad.exe "),
            "notepad");
  EXPECT_EQ(GruConfigManager::ExtractAppNameFromExecutablePath("   "), "");
}

TEST_F(GruConfigModeIndicatorTest, ResolveAndPersistModeIndicatorFlag) {
  GruPenaltyConfig cfg;
  cfg.current_profile = "business";
  cfg.enable_app_profile_switching = true;
  cfg.app_profile_map = "Code:coding,slack:business";
  cfg.show_profile_in_mode_indicator = false;
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));

  GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_FALSE(loaded.show_profile_in_mode_indicator);
  EXPECT_EQ(loaded.current_profile, "business");

  const auto info_default =
      GruConfigManager::ResolveModeIndicatorProfileInfo(nullptr, config_file_);
  EXPECT_EQ(info_default.active_profile, "business");
  EXPECT_FALSE(info_default.show_profile_in_mode_indicator);

  commands::Context code_ctx;
  code_ctx.set_application_name("Code");
  const auto info_code = GruConfigManager::ResolveModeIndicatorProfileInfo(
      &code_ctx, config_file_);
  EXPECT_EQ(info_code.active_profile, "coding");
  EXPECT_FALSE(info_code.show_profile_in_mode_indicator);

  // Simulate an external edit within the same second and test force_mtime_check.
  cfg.current_profile = "default";
  cfg.show_profile_in_mode_indicator = true;
  {
    std::ofstream ofs(config_file_, std::ios::trunc);
    ASSERT_TRUE(ofs.is_open());
    ofs << "current_profile = default\n"
        << "enable_app_profile_switching = true\n"
        << "app_profile_map = Code:coding,slack:business\n"
        << "show_profile_in_mode_indicator = true\n";
  }

  const auto refreshed = GruConfigManager::ResolveModeIndicatorProfileInfo(
      nullptr, config_file_, /*force_mtime_check=*/true);
  EXPECT_EQ(refreshed.active_profile, "default");
  EXPECT_TRUE(refreshed.show_profile_in_mode_indicator);

  const auto refreshed_code = GruConfigManager::ResolveModeIndicatorProfileInfo(
      &code_ctx, config_file_);
  EXPECT_EQ(refreshed_code.active_profile, "coding");
  EXPECT_TRUE(refreshed_code.show_profile_in_mode_indicator);
}

TEST(GruConfigAppNameTest, IdentifiesCompositorsAndPortals) {
  EXPECT_TRUE(GruConfigManager::IsCompositorOrProxyAppName("gnome-shell"));
  EXPECT_TRUE(GruConfigManager::IsCompositorOrProxyAppName(" Xwayland "));
  EXPECT_TRUE(GruConfigManager::IsCompositorOrProxyAppName("ibus-portal"));
  EXPECT_TRUE(
      GruConfigManager::IsCompositorOrProxyAppName("xdg-desktop-portal-gnome"));
  EXPECT_FALSE(GruConfigManager::IsCompositorOrProxyAppName("code"));
  EXPECT_FALSE(GruConfigManager::IsCompositorOrProxyAppName(""));
}

TEST_F(GruConfigModeIndicatorTest, WindowProfileMemoryConfigAndPrecedence) {
  GruPenaltyConfig cfg;
  EXPECT_TRUE(cfg.enable_window_profile_memory);
  cfg.current_profile = "default";
  cfg.enable_app_profile_switching = true;
  cfg.enable_window_profile_memory = false;
  cfg.app_profile_map = "code:coding,slack:business";
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));

  GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_FALSE(loaded.enable_window_profile_memory);

  cfg.enable_window_profile_memory = true;
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_TRUE(loaded.enable_window_profile_memory);

  commands::Context win_code_a;
  win_code_a.set_window_id("gnome:101");
  win_code_a.set_application_name("code");

  commands::Context win_code_b;
  win_code_b.set_window_id("gnome:102");
  win_code_b.set_application_name("code");

  commands::Context win_gedit;
  win_gedit.set_window_id("gnome:103");
  win_gedit.set_application_name("gedit");

  // Unoverridden windows follow app_profile_map > current_profile.
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_a),
      "coding");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_b),
      "coding");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_gedit),
      "default");

  // Override only win_code_a -> win_code_b stays "coding".
  GruConfigManager::SetWindowProfileOverride("gnome:101", "creative");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_a),
      "creative");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_b),
      "coding");

  // Changing global current_profile updates unoverridden windows, not win_code_a.
  loaded.current_profile = "casual";
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_a),
      "creative");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_gedit),
      "casual");

  // Invalid/deleted window override falls back to app_profile_map.
  GruConfigManager::SetWindowProfileOverride("gnome:101", "deleted_profile");
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_a),
      "coding");

  // Feature disabled ignores window override.
  GruConfigManager::SetWindowProfileOverride("gnome:101", "creative");
  loaded.enable_window_profile_memory = false;
  EXPECT_EQ(
      GruConfigManager::ResolveActiveProfileForContext(loaded, &win_code_a),
      "coding");
}

TEST_F(GruConfigModeIndicatorTest, ExecuteInlineCommandCandidatePerWindow) {
  GruPenaltyConfig cfg;
  cfg.current_profile = "default";
  cfg.enable_app_profile_switching = true;
  cfg.enable_window_profile_memory = true;
  cfg.app_profile_map = "code:coding";
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));

  commands::Context win1;
  win1.set_window_id("gnome:201");
  win1.set_application_name("gedit");

  commands::Context win2;
  win2.set_window_id("gnome:202");
  win2.set_application_name("gedit");

  // Switching profile inside win1 stores override in memory without changing disk.
  GruPenaltyConfig out_cfg;
  const InlineCommandResult switch_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "Mozenz: プロファイル切替 [business]", &win1, config_file_, &out_cfg);
  EXPECT_TRUE(switch_res.handled);
  EXPECT_FALSE(switch_res.config_saved);
  EXPECT_EQ(switch_res.active_profile, "business");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("gnome:201"), "business");
  EXPECT_EQ(GruConfigManager::LoadConfig(config_file_).current_profile, "default");

  EXPECT_EQ(GruConfigManager::ResolveModeIndicatorProfileInfo(
                &win1, config_file_, /*force_mtime_check=*/true)
                .active_profile,
            "business");
  EXPECT_EQ(GruConfigManager::ResolveModeIndicatorProfileInfo(
                &win2, config_file_, /*force_mtime_check=*/true)
                .active_profile,
            "default");

  // Resetting window memory returns win1 to default.
  const InlineCommandResult reset_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          kWindowProfileResetCommand, &win1, config_file_, &out_cfg);
  EXPECT_TRUE(reset_res.handled);
  EXPECT_FALSE(reset_res.config_saved);
  EXPECT_EQ(reset_res.active_profile, "default");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("gnome:201"), "");

  // Close notification cleans up window override.
  GruConfigManager::SetWindowProfileOverride("gnome:201", "creative");
  commands::Context close_ctx;
  close_ctx.add_experimental_features("close_window:gnome:201");
  GruConfigManager::ProcessContextNotifications(&close_ctx);
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("gnome:201"), "");

  // App registration updates config on disk and clears active window override.
  commands::Context win_code;
  win_code.set_window_id("gnome:203");
  win_code.set_application_name("code");
  GruConfigManager::SetWindowProfileOverride("gnome:203", "business");
  const InlineCommandResult bind_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "Mozenz: 現在のアプリ (code) を [creative] に登録", &win_code,
          config_file_, &out_cfg);
  EXPECT_TRUE(bind_res.handled);
  EXPECT_TRUE(bind_res.config_saved);
  EXPECT_EQ(bind_res.active_profile, "creative");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("gnome:203"), "");

  // Switch without window_id still writes current_profile to disk.
  const InlineCommandResult global_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "Mozenz: プロファイル切替 [casual]", nullptr, config_file_, &out_cfg);
  EXPECT_TRUE(global_res.handled);
  EXPECT_TRUE(global_res.config_saved);
  EXPECT_EQ(global_res.active_profile, "casual");
  EXPECT_EQ(GruConfigManager::LoadConfig(config_file_).current_profile, "casual");

  // Legacy MoGRU prefix must NOT be accepted when Mozenz is an independent IME.
  const InlineCommandResult legacy_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "MoGRU: プロファイル切替 [coding]", nullptr, config_file_, &out_cfg);
  EXPECT_FALSE(legacy_res.handled);
  EXPECT_EQ(GruConfigManager::LoadConfig(config_file_).current_profile, "casual");
}

TEST_F(GruConfigModeIndicatorTest, WindowProfileOverrideLruEviction) {
  for (int i = 0; i < 1024; ++i) {
    GruConfigManager::SetWindowProfileOverride(
        "w:" + std::to_string(i), "coding");
  }
  // Touch "w:0" so "w:1" becomes least-recently used.
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:0"), "coding");

  GruConfigManager::SetWindowProfileOverride("w:1024", "business");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:0"), "coding");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:1"), "");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:1024"), "business");

  GruConfigManager::ClearWindowProfileOverridesByPrefix("w:");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:0"), "");
  EXPECT_EQ(GruConfigManager::GetWindowProfileOverride("w:1024"), "");
}

TEST_F(GruConfigModeIndicatorTest, ZenzaiConfigRoundTripProfilesAndInlineSwitch) {
  GruPenaltyConfig cfg;
  cfg.neural_engine_mode = "zenzai";
  cfg.live_conversion_auto_commit_priority = "zenzai";
  cfg.zenzai_prompt_version = "v2";
  cfg.zenzai_profile = "開発者";
  cfg.zenzai_live_latency_budget_ms = 42;
  cfg.zenzai_score_weight = 750.0;
  cfg.enable_zenzai_gru_delta = false;
  cfg.zenzai_gru_delta_weight = 450.0;
  cfg.zenzai_max_rerank_candidates = 8;
  cfg.zenzai_max_beam_candidates = 6;
  cfg.zenzai_personalization_scale = 2.25;
  cfg.zenzai_personalization_learning_rate = 1.75;
  cfg.zenzai_instant_boost = 5.5;

  GruPenaltyConfig coding_override = cfg;
  coding_override.current_profile = "coding";
  coding_override.zenzai_topic = "プログラミング・技術";
  coding_override.zenzai_score_weight = 900.0;
  coding_override.zenzai_max_beam_candidates = 4;
  cfg.profiles["coding"] = coding_override;
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));

  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_EQ(loaded.neural_engine_mode, "zenzai");
  EXPECT_EQ(loaded.live_conversion_auto_commit_priority, "zenzai");
  EXPECT_EQ(loaded.zenzai_prompt_version, "v2");
  EXPECT_EQ(loaded.zenzai_profile, "開発者");
  EXPECT_EQ(loaded.zenzai_live_latency_budget_ms, 42);
  EXPECT_DOUBLE_EQ(loaded.zenzai_score_weight, 750.0);
  EXPECT_FALSE(loaded.enable_zenzai_gru_delta);
  EXPECT_DOUBLE_EQ(loaded.zenzai_gru_delta_weight, 450.0);
  EXPECT_EQ(loaded.zenzai_max_rerank_candidates, 8);
  EXPECT_EQ(loaded.zenzai_max_beam_candidates, 6);
  EXPECT_DOUBLE_EQ(loaded.zenzai_personalization_scale, 2.25);
  EXPECT_DOUBLE_EQ(loaded.zenzai_personalization_learning_rate, 1.75);
  EXPECT_DOUBLE_EQ(loaded.zenzai_instant_boost, 5.5);

  const GruPenaltyConfig coding_eff =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "coding");
  EXPECT_EQ(coding_eff.zenzai_topic, "プログラミング・技術");
  EXPECT_DOUBLE_EQ(coding_eff.zenzai_score_weight, 900.0);
  EXPECT_EQ(coding_eff.zenzai_max_beam_candidates, 4);
  EXPECT_FALSE(coding_eff.enable_zenzai_gru_delta);
  EXPECT_NE(coding_eff.zenzai_user_ngram_path.find("zenzai_user_ngram_coding.bin"),
            std::string::npos);

  // Verify clamping on out-of-range rerank/beam bounds and weights (in root section).
  {
    std::ofstream clamp_ofs(config_file_, std::ios::app);
    clamp_ofs << "\n[root]\n"
              << "zenzai_score_weight = -10.0\n"
              << "zenzai_gru_delta_weight = -5.0\n"
              << "zenzai_max_rerank_candidates = 99\n"
              << "zenzai_max_beam_candidates = 1\n";
  }
  const GruPenaltyConfig clamped = GruConfigManager::LoadConfig(config_file_);
  EXPECT_DOUBLE_EQ(clamped.zenzai_score_weight, 0.0);
  EXPECT_DOUBLE_EQ(clamped.zenzai_gru_delta_weight, 0.0);
  EXPECT_EQ(clamped.zenzai_max_rerank_candidates, 10);
  EXPECT_EQ(clamped.zenzai_max_beam_candidates, 2);
  {
    std::ofstream clamp_high_ofs(config_file_, std::ios::app);
    clamp_high_ofs << "\n[root]\nzenzai_max_beam_candidates = 99\n";
  }
  const GruPenaltyConfig clamped_high = GruConfigManager::LoadConfig(config_file_);
  EXPECT_EQ(clamped_high.zenzai_max_beam_candidates, 16);
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));

  // Test inline engine switching command.
  GruPenaltyConfig out_cfg;
  const InlineCommandResult eng_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "Mozenz: エンジン切替 [gru]", nullptr, config_file_, &out_cfg);
  EXPECT_TRUE(eng_res.handled);
  EXPECT_TRUE(eng_res.config_saved);
  EXPECT_EQ(GruConfigManager::LoadConfig(config_file_).neural_engine_mode, "gru");

  const InlineCommandResult legacy_eng_res =
      GruConfigManager::ExecuteInlineCommandCandidate(
          "MoGRU: エンジン切替 [auto]", nullptr, config_file_, &out_cfg);
  EXPECT_FALSE(legacy_eng_res.handled);
  EXPECT_EQ(GruConfigManager::LoadConfig(config_file_).neural_engine_mode, "gru");

  // ResolveZenzaiModelFilePath stays empty in tests when unspecified,
  // and resolves when an explicit file path is provided.
  EXPECT_EQ(GruConfigManager::ResolveZenzaiModelFilePath(""), "");
  const std::string fake_gguf = FileUtil::JoinPath(
      std::filesystem::path(config_file_).parent_path().string(),
      "fake_zenz.gguf");
  {
    std::ofstream ofs(fake_gguf, std::ios::binary);
    ofs << "GGUF";
  }
  EXPECT_EQ(GruConfigManager::ResolveZenzaiModelFilePath(fake_gguf), fake_gguf);
  std::error_code ec;
  std::filesystem::remove(fake_gguf, ec);

  // DeleteProfile with remove_data_files removes zenzai_user_ngram_<prof>.bin.
  GruPenaltyConfig prof_cfg = GruConfigManager::LoadConfig(config_file_);
  ASSERT_TRUE(GruConfigManager::AddProfile(&prof_cfg, "work_tmp"));
  const std::string ngram_path =
      GruConfigManager::ResolveProfileZenzaiNgramFilePath("work_tmp");
  ASSERT_FALSE(ngram_path.empty());
  {
    std::ofstream ofs(ngram_path, std::ios::binary);
    ofs << "MZNG";
  }
  ASSERT_TRUE(std::filesystem::exists(ngram_path));
  ASSERT_TRUE(GruConfigManager::DeleteProfile(&prof_cfg, "work_tmp", true));
  EXPECT_FALSE(std::filesystem::exists(ngram_path));
}

TEST_F(GruConfigModeIndicatorTest, ProfileZenzaiPersonalizationAndRerankRoundTrip) {
  GruPenaltyConfig cfg;
  EXPECT_DOUBLE_EQ(cfg.online_learning_rate, 0.10);
  EXPECT_DOUBLE_EQ(cfg.zenzai_personalization_scale, 2.0);
  EXPECT_DOUBLE_EQ(cfg.zenzai_personalization_learning_rate, 1.0);
  cfg.neural_engine_mode = "auto";
  cfg.enable_zenzai_personalization = true;
  cfg.zenzai_personalization_scale = 1.5;
  cfg.zenzai_personalization_learning_rate = 1.0;
  cfg.zenzai_instant_boost = 4.0;
  cfg.zenzai_score_weight = 600.0;
  cfg.enable_zenzai_gru_delta = true;
  cfg.zenzai_gru_delta_weight = 600.0;
  cfg.zenzai_max_rerank_candidates = 6;
  cfg.zenzai_max_beam_candidates = 5;

  GruPenaltyConfig coding = cfg;
  coding.current_profile = "coding";
  coding.neural_engine_mode = "zenzai";
  coding.enable_zenzai_personalization = false;
  coding.zenzai_personalization_scale = 2.75;
  coding.zenzai_personalization_learning_rate = 2.40;
  coding.zenzai_instant_boost = 7.5;
  coding.zenzai_score_weight = 950.0;
  coding.enable_zenzai_gru_delta = false;
  coding.zenzai_gru_delta_weight = 320.0;
  coding.zenzai_max_rerank_candidates = 9;
  coding.zenzai_max_beam_candidates = 4;
  cfg.profiles["coding"] = coding;

  const std::string ini = GruConfigManager::FormatConfigIni(cfg);
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  const GruPenaltyConfig eff =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "coding");

  EXPECT_EQ(eff.neural_engine_mode, "zenzai");
  EXPECT_FALSE(eff.enable_zenzai_personalization);
  EXPECT_DOUBLE_EQ(eff.zenzai_personalization_scale, 2.75);
  EXPECT_DOUBLE_EQ(eff.zenzai_personalization_learning_rate, 2.40);
  EXPECT_DOUBLE_EQ(eff.zenzai_instant_boost, 7.5);
  EXPECT_DOUBLE_EQ(eff.zenzai_score_weight, 950.0);
  EXPECT_FALSE(eff.enable_zenzai_gru_delta);
  EXPECT_DOUBLE_EQ(eff.zenzai_gru_delta_weight, 320.0);
  EXPECT_EQ(eff.zenzai_max_rerank_candidates, 9);
  EXPECT_EQ(eff.zenzai_max_beam_candidates, 4);
}

TEST_F(GruConfigModeIndicatorTest,
       Phase2GenerationFallbackConfigRoundTripAndClamp) {
  GruPenaltyConfig cfg;
  cfg.enable_zenzai_generation_fallback = true;
  cfg.enable_zenzai_live_generation_fallback = false;
  cfg.zenzai_gen_trigger_log_prob_per_char = -0.85;
  cfg.zenzai_gen_trigger_viterbi_cost = 11500;
  cfg.zenzai_gen_promotion_cost_penalty = 1850.5;

  GruPenaltyConfig coding = cfg;
  coding.current_profile = "coding";
  coding.enable_zenzai_generation_fallback = false;
  coding.enable_zenzai_live_generation_fallback = true;
  coding.zenzai_gen_trigger_log_prob_per_char = -1.25;
  coding.zenzai_gen_trigger_viterbi_cost = 7500;
  coding.zenzai_gen_promotion_cost_penalty = 600.0;
  cfg.profiles["coding"] = coding;

  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_TRUE(loaded.enable_zenzai_generation_fallback);
  EXPECT_FALSE(loaded.enable_zenzai_live_generation_fallback);
  EXPECT_DOUBLE_EQ(loaded.zenzai_gen_trigger_log_prob_per_char, -0.85);
  EXPECT_EQ(loaded.zenzai_gen_trigger_viterbi_cost, 11500);
  EXPECT_DOUBLE_EQ(loaded.zenzai_gen_promotion_cost_penalty, 1850.5);

  const GruPenaltyConfig eff =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "coding");
  EXPECT_FALSE(eff.enable_zenzai_generation_fallback);
  EXPECT_TRUE(eff.enable_zenzai_live_generation_fallback);
  EXPECT_DOUBLE_EQ(eff.zenzai_gen_trigger_log_prob_per_char, -1.25);
  EXPECT_EQ(eff.zenzai_gen_trigger_viterbi_cost, 7500);
  EXPECT_DOUBLE_EQ(eff.zenzai_gen_promotion_cost_penalty, 600.0);

  // Verify clamping on out-of-range Phase 2 values.
  {
    std::ofstream clamp_ofs(config_file_, std::ios::app);
    clamp_ofs << "\n[root]\n"
              << "zenzai_gen_trigger_log_prob_per_char = 1.5\n"
              << "zenzai_gen_trigger_viterbi_cost = -500\n"
              << "zenzai_gen_promotion_cost_penalty = 999999.0\n";
  }
  const GruPenaltyConfig clamped = GruConfigManager::LoadConfig(config_file_);
  EXPECT_DOUBLE_EQ(clamped.zenzai_gen_trigger_log_prob_per_char, 0.0);
  EXPECT_EQ(clamped.zenzai_gen_trigger_viterbi_cost, 0);
  EXPECT_DOUBLE_EQ(clamped.zenzai_gen_promotion_cost_penalty, 50000.0);

  {
    std::ofstream clamp_ofs2(config_file_, std::ios::app);
    clamp_ofs2 << "\n[root]\n"
               << "zenzai_gen_trigger_log_prob_per_char = -42.0\n"
               << "zenzai_gen_trigger_viterbi_cost = 250000\n"
               << "zenzai_gen_promotion_cost_penalty = -50.0\n";
  }
  const GruPenaltyConfig clamped2 = GruConfigManager::LoadConfig(config_file_);
  EXPECT_DOUBLE_EQ(clamped2.zenzai_gen_trigger_log_prob_per_char, -10.0);
  EXPECT_EQ(clamped2.zenzai_gen_trigger_viterbi_cost, 100000);
  EXPECT_DOUBLE_EQ(clamped2.zenzai_gen_promotion_cost_penalty, 0.0);

  GruPenaltyConfig defaults;
  EXPECT_FALSE(defaults.show_gru_score);
  EXPECT_EQ(defaults.zenzai_conversion_timeout_ms, 500);
  EXPECT_DOUBLE_EQ(defaults.user_history_bonus, 1800.0);
  EXPECT_DOUBLE_EQ(defaults.resegment_threshold, 400.0);
  EXPECT_DOUBLE_EQ(defaults.zenzai_score_weight, 1200.0);
  EXPECT_DOUBLE_EQ(defaults.zenzai_gru_delta_weight, 400.0);
  EXPECT_EQ(defaults.zenzai_max_beam_candidates, 6);
  EXPECT_DOUBLE_EQ(defaults.zenzai_gen_promotion_cost_penalty, 1000.0);

  GruPenaltyConfig hist_cfg;
  hist_cfg.user_history_bonus = 750.0;
  GruPenaltyConfig coding_override = hist_cfg;
  coding_override.current_profile = "coding";
  coding_override.user_history_bonus = 300.0;
  hist_cfg.profiles["coding"] = coding_override;
  ASSERT_TRUE(GruConfigManager::SaveConfig(hist_cfg, config_file_));
  const GruPenaltyConfig loaded_hist = GruConfigManager::LoadConfig(config_file_);
  EXPECT_DOUBLE_EQ(loaded_hist.user_history_bonus, 750.0);
  const GruPenaltyConfig eff_coding =
      GruConfigManager::GetEffectiveProfileConfig(loaded_hist, "coding");
  EXPECT_DOUBLE_EQ(eff_coding.user_history_bonus, 300.0);

  const auto builtin_profiles =
      GruConfigManager::GetBuiltinDefaultProfiles(defaults);
  ASSERT_NE(builtin_profiles.find("creative"), builtin_profiles.end());
  EXPECT_DOUBLE_EQ(builtin_profiles.at("creative").resegment_threshold, 300.0);
  EXPECT_LT(builtin_profiles.at("creative").resegment_threshold,
            defaults.resegment_threshold);
  ASSERT_NE(builtin_profiles.find("coding"), builtin_profiles.end());
  EXPECT_FALSE(builtin_profiles.at("coding").enable_typo_context_detection);
  EXPECT_DOUBLE_EQ(builtin_profiles.at("coding").typo_auto_fix_margin, 2400.0);
}

TEST_F(GruConfigModeIndicatorTest, TypoCorrectionConfigRoundTripAndProfiles) {
  const GruPenaltyConfig defaults;
  EXPECT_EQ(defaults.typo_trigger_viterbi_cost, 5000);

  GruPenaltyConfig cfg;
  cfg.enable_typo_correction = true;
  cfg.enable_live_typo_correction = false;
  cfg.enable_typo_context_detection = true;
  cfg.enable_typo_live_alert = false;
  cfg.typo_max_edit_distance = 1;
  cfg.typo_edit_cost_weight = 1234.5;
  cfg.typo_trigger_viterbi_cost = 8500;
  cfg.typo_context_trigger_log_prob_per_char = -1.75;
  cfg.typo_auto_fix_margin = 2100.0;
  cfg.typo_alert_margin = 750.0;
  cfg.typo_suggest_margin = 350.0;
  cfg.typo_live_budget_ms = 8;
  cfg.typo_max_viterbi_candidates_live = 5;
  cfg.typo_max_viterbi_candidates_conv = 12;
  cfg.typo_enable_zenzai_refinement = false;
  cfg.typo_keyboard_layout = "custom";
  cfg.typo_custom_keyboard_rows = "qlu,.fwryp|eiao-ktnsh|zxcv;gdmjb";
  cfg.typo_custom_vowel_keys = "eiaou";
  cfg.typo_custom_yoon_keys = "yh";

  GruPenaltyConfig casual = cfg;
  casual.current_profile = "casual";
  casual.enable_live_typo_correction = true;
  casual.typo_max_edit_distance = 2;
  casual.typo_keyboard_layout = "dvorak";
  casual.typo_custom_vowel_keys = "aoeui";
  cfg.profiles["casual"] = casual;

  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  EXPECT_TRUE(loaded.enable_typo_correction);
  EXPECT_FALSE(loaded.enable_live_typo_correction);
  EXPECT_TRUE(loaded.enable_typo_context_detection);
  EXPECT_FALSE(loaded.enable_typo_live_alert);
  EXPECT_EQ(loaded.typo_max_edit_distance, 1);
  EXPECT_DOUBLE_EQ(loaded.typo_edit_cost_weight, 1234.5);
  EXPECT_EQ(loaded.typo_trigger_viterbi_cost, 8500);
  EXPECT_DOUBLE_EQ(loaded.typo_context_trigger_log_prob_per_char, -1.75);
  EXPECT_DOUBLE_EQ(loaded.typo_auto_fix_margin, 2100.0);
  EXPECT_DOUBLE_EQ(loaded.typo_alert_margin, 750.0);
  EXPECT_DOUBLE_EQ(loaded.typo_suggest_margin, 350.0);
  EXPECT_EQ(loaded.typo_live_budget_ms, 8);
  EXPECT_EQ(loaded.typo_max_viterbi_candidates_live, 5);
  EXPECT_EQ(loaded.typo_max_viterbi_candidates_conv, 12);
  EXPECT_FALSE(loaded.typo_enable_zenzai_refinement);
  EXPECT_EQ(loaded.typo_keyboard_layout, "custom");
  EXPECT_EQ(loaded.typo_custom_keyboard_rows,
            "qlu,.fwryp|eiao-ktnsh|zxcv;gdmjb");
  EXPECT_EQ(loaded.typo_custom_vowel_keys, "eiaou");
  EXPECT_EQ(loaded.typo_custom_yoon_keys, "yh");

  const GruPenaltyConfig eff_casual =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "casual");
  EXPECT_TRUE(eff_casual.enable_live_typo_correction);
  EXPECT_EQ(eff_casual.typo_max_edit_distance, 2);
  EXPECT_EQ(eff_casual.typo_keyboard_layout, "dvorak");
  EXPECT_EQ(eff_casual.typo_custom_vowel_keys, "aoeui");
  EXPECT_EQ(eff_casual.typo_custom_yoon_keys, "yh");
}

TEST_F(GruConfigModeIndicatorTest,
       PerProfileZenzaiRoundTripPartialBuiltinAndNanGuard) {
  GruPenaltyConfig cfg;
  GruPenaltyConfig coding =
      GruConfigManager::GetEffectiveProfileConfig(cfg, "coding");
  coding.live_conversion_auto_commit_priority = "zenzai";
  coding.zenzai_model_path = "/tmp/coding_zenz.gguf";
  coding.zenzai_prompt_version = "v2";
  coding.zenzai_live_latency_budget_ms = 55;
  coding.zenzai_live_timeout_ms = 180;
  coding.zenzai_conversion_timeout_ms = 650;
  coding.zenzai_live_escalation_min_chars = 6;
  coding.zenzai_live_low_confidence_margin = 330.0;
  cfg.profiles["coding"] = coding;

  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);
  const GruPenaltyConfig eff =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "coding");
  EXPECT_EQ(eff.live_conversion_auto_commit_priority, "zenzai");
  EXPECT_EQ(eff.zenzai_model_path, "/tmp/coding_zenz.gguf");
  EXPECT_EQ(eff.zenzai_prompt_version, "v2");
  EXPECT_EQ(eff.zenzai_live_latency_budget_ms, 55);
  EXPECT_EQ(eff.zenzai_live_timeout_ms, 180);
  EXPECT_EQ(eff.zenzai_conversion_timeout_ms, 650);
  EXPECT_EQ(eff.zenzai_live_escalation_min_chars, 6);
  EXPECT_DOUBLE_EQ(eff.zenzai_live_low_confidence_margin, 330.0);

  // Partial [profile.coding] INI must preserve builtin coding defaults and
  // reject non-finite NaN/Inf numeric overrides.
  {
    std::ofstream ofs(config_file_, std::ios::trunc);
    ASSERT_TRUE(ofs.is_open());
    ofs << "gru_score_weight = nan\n"
        << "[profile.coding]\n"
        << "zenzai_live_timeout_ms = 210\n";
  }
  GruConfigManager::InvalidateConfigCache();
  const GruPenaltyConfig partial = GruConfigManager::LoadConfig(config_file_);
  EXPECT_DOUBLE_EQ(partial.gru_score_weight, GruPenaltyConfig().gru_score_weight);
  const GruPenaltyConfig partial_coding =
      GruConfigManager::GetEffectiveProfileConfig(partial, "coding");
  EXPECT_EQ(partial_coding.zenzai_live_timeout_ms, 210);
  EXPECT_DOUBLE_EQ(partial_coding.english_fallback_cost_threshold, 10000.0);
  EXPECT_EQ(partial_coding.zenzai_topic, "プログラミング・技術");

  // Path traversal profile names must be sanitized.
  const std::string resolved =
      GruConfigManager::ResolveProfileUserModelFilePath(
          "../evil", "/tmp/mozenz/grumodel_user.bin");
  EXPECT_EQ(resolved.find(".."), std::string::npos);
}

TEST_F(GruConfigModeIndicatorTest,
       BuiltinProfileCanClearOrMatchRootFieldsAndPreserveHashSemicolon) {
  GruPenaltyConfig cfg;
  cfg.zenzai_topic = "一般";
  cfg.user_english_words = {"kubernetes"};

  GruPenaltyConfig coding =
      GruConfigManager::GetEffectiveProfileConfig(cfg, "coding");
  coding.zenzai_topic = "";  // Explicitly clear built-in "プログラミング・技術".
  coding.zenzai_style = "Rust; Go #strict";
  coding.english_fallback_cost_threshold = cfg.english_fallback_cost_threshold;
  coding.user_english_words.clear();
  cfg.profiles["coding"] = coding;

  GruPenaltyConfig business =
      GruConfigManager::GetEffectiveProfileConfig(cfg, "business");
  business.zenzai_topic = "一般";  // Match non-empty root.
  business.zenzai_style = "";      // Clear built-in "丁寧なビジネス文書".
  cfg.profiles["business"] = business;

  GruPenaltyConfig creative =
      GruConfigManager::GetEffectiveProfileConfig(cfg, "creative");
  creative.zenzai_style = "C#・プログラミング";
  cfg.profiles["creative"] = creative;

  GruPenaltyConfig instant =
      GruConfigManager::GetEffectiveProfileConfig(cfg, "instant");
  instant.enable_instant_mode = false;
  cfg.profiles["instant"] = instant;

  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  GruConfigManager::InvalidateConfigCache();
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);

  const GruPenaltyConfig eff_coding =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "coding");
  EXPECT_EQ(eff_coding.zenzai_topic, "");
  EXPECT_EQ(eff_coding.zenzai_style, "Rust; Go #strict");
  EXPECT_DOUBLE_EQ(eff_coding.english_fallback_cost_threshold, 15000.0);
  EXPECT_TRUE(eff_coding.user_english_words.empty());

  const GruPenaltyConfig eff_business =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "business");
  EXPECT_EQ(eff_business.zenzai_topic, "一般");
  EXPECT_EQ(eff_business.zenzai_style, "");

  const GruPenaltyConfig eff_creative =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "creative");
  EXPECT_EQ(eff_creative.zenzai_style, "C#・プログラミング");

  const GruPenaltyConfig eff_instant =
      GruConfigManager::GetEffectiveProfileConfig(loaded, "instant");
  EXPECT_FALSE(eff_instant.enable_instant_mode);

  // Also verify matching root when root zenzai_topic is empty on coding.
  cfg.zenzai_topic = "";
  cfg.profiles["coding"].zenzai_topic = "";
  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  GruConfigManager::InvalidateConfigCache();
  const GruPenaltyConfig loaded2 = GruConfigManager::LoadConfig(config_file_);
  EXPECT_EQ(
      GruConfigManager::GetEffectiveProfileConfig(loaded2, "coding").zenzai_topic,
      "");
}

TEST_F(GruConfigModeIndicatorTest,
       EnglishFallbackScoringConfigRoundTripAndProfiles) {
  GruPenaltyConfig cfg;
  cfg.enable_english_fallback_scoring = false;
  cfg.english_fallback_context_trigger_zenzai_lp = -1.25;
  cfg.english_fallback_context_trigger_gru_lp = -5.0;
  cfg.english_fallback_promote_margin = 3.25;
  cfg.english_fallback_suggest_margin = 0.75;
  cfg.english_fallback_live_promote_margin = 5.0;
  cfg.english_fallback_low_cost_min_word_length = 5;
  cfg.english_fallback_user_word_bonus = 4.5;

  ASSERT_TRUE(GruConfigManager::SaveConfig(cfg, config_file_));
  GruConfigManager::InvalidateConfigCache();
  const GruPenaltyConfig loaded = GruConfigManager::LoadConfig(config_file_);

  EXPECT_FALSE(loaded.enable_english_fallback_scoring);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_context_trigger_zenzai_lp, -1.25);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_context_trigger_gru_lp, -5.0);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_promote_margin, 3.25);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_suggest_margin, 0.75);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_live_promote_margin, 5.0);
  EXPECT_EQ(loaded.english_fallback_low_cost_min_word_length, 5);
  EXPECT_DOUBLE_EQ(loaded.english_fallback_user_word_bonus, 4.5);

  // Built-in profile presets should give coding lower margins and business higher.
  const GruPenaltyConfig base;
  const GruPenaltyConfig eff_coding =
      GruConfigManager::GetEffectiveProfileConfig(base, "coding");
  const GruPenaltyConfig eff_business =
      GruConfigManager::GetEffectiveProfileConfig(base, "business");
  EXPECT_LT(eff_coding.english_fallback_promote_margin,
            base.english_fallback_promote_margin);
  EXPECT_GT(eff_business.english_fallback_promote_margin,
            base.english_fallback_promote_margin);
  EXPECT_GT(eff_coding.english_fallback_context_trigger_gru_lp,
            base.english_fallback_context_trigger_gru_lp);
  EXPECT_LT(eff_business.english_fallback_context_trigger_gru_lp,
            base.english_fallback_context_trigger_gru_lp);
}

}  // namespace
}  // namespace config
}  // namespace mozc
