// Copyright 2026, Haruhiro Obora.
// All rights reserved.

#include "zenzai/adaptive_router.h"

#include "absl/time/time.h"
#include "testing/gunit.h"

namespace mozc {
namespace zenzai {
namespace {

TEST(AdaptiveRouterTest, RespectsExplicitModesAndAvailability) {
  AdaptiveRouter router;
  RouterConfig cfg;
  const absl::Time t0 = absl::UnixEpoch();

  RouteInput input;
  input.mode = EngineMode::kZenzai;
  input.zenzai_available = false;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kGru);

  input.zenzai_available = true;
  input.mode = EngineMode::kGru;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kGru);

  input.mode = EngineMode::kZenzai;
  input.is_live_conversion = true;
  input.span_char_len = 1;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kZenzai);
  // Default auto mode keeps live conversion on fast GRU regardless of length.
  input.mode = EngineMode::kAuto;
  input.is_live_conversion = true;
  input.span_char_len = 24;
  input.num_segments = 4;
  input.has_left_context = true;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kGru);
  EXPECT_FALSE(router.is_live_session_escalated());
}

TEST(AdaptiveRouterTest, LiveEscalationHysteresisAndCommitReset) {
  AdaptiveRouter router;
  RouterConfig cfg;
  cfg.enable_live_escalation = true;
  cfg.live_escalation_min_chars = 4;
  cfg.live_low_confidence_margin = 200.0;
  const absl::Time t0 = absl::UnixEpoch();

  RouteInput input;
  input.mode = EngineMode::kAuto;
  input.zenzai_available = true;
  input.is_live_conversion = true;
  input.span_char_len = 2;
  input.num_segments = 1;
  input.gru_confidence_margin = 500.0;

  // Short high-confidence live input uses fast GRU.
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kGru);
  EXPECT_FALSE(router.is_live_session_escalated());

  // Low GRU confidence escalates to Zenzai and latches session hysteresis.
  input.gru_confidence_margin = 100.0;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kZenzai);
  EXPECT_TRUE(router.is_live_session_escalated());

  // Even if confidence fluctuates on subsequent keys, hysteresis avoids flicker.
  input.gru_confidence_margin = 900.0;
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kZenzai);

  // Reset on commit clears hysteresis.
  router.ResetLiveSession();
  EXPECT_FALSE(router.is_live_session_escalated());
  EXPECT_EQ(router.SelectEngine(input, cfg, t0), SelectedEngine::kGru);
}

TEST(AdaptiveRouterTest, LatencyBudgetAndTimeoutCooldownFallbackToGru) {
  AdaptiveRouter router;
  RouterConfig cfg;
  cfg.enable_live_escalation = true;
  cfg.live_latency_budget_ms = 35.0;
  cfg.max_consecutive_timeouts = 2;
  cfg.cooldown_seconds = 10;
  const absl::Time t0 = absl::UnixEpoch();

  // Normal conversion uses Zenzai.
  RouteInput live_input;
  live_input.mode = EngineMode::kAuto;
  live_input.zenzai_available = true;
  live_input.is_live_conversion = true;
  live_input.span_char_len = 6;
  EXPECT_EQ(router.SelectEngine(live_input, cfg, t0), SelectedEngine::kZenzai);

  // Slow outcomes raise EMA above budget -> live conversion demotes to GRU.
  router.RecordZenzaiOutcome(60.0, false, cfg, t0);
  EXPECT_EQ(router.SelectEngine(live_input, cfg, t0), SelectedEngine::kGru);

  // Normal Space conversion still prefers Zenzai unless in timeout cooldown.
  RouteInput space_input = live_input;
  space_input.is_live_conversion = false;
  EXPECT_EQ(router.SelectEngine(space_input, cfg, t0), SelectedEngine::kZenzai);

  // Consecutive timeouts trigger cooldown for both live and Space.
  router.RecordZenzaiOutcome(90.0, true, cfg, t0);
  router.RecordZenzaiOutcome(90.0, true, cfg, t0);
  EXPECT_TRUE(router.is_in_cooldown(t0 + absl::Seconds(5)));
  EXPECT_EQ(router.SelectEngine(space_input, cfg, t0 + absl::Seconds(5)),
            SelectedEngine::kGru);

  // After cooldown expires, Space conversion tries Zenzai again.
  EXPECT_FALSE(router.is_in_cooldown(t0 + absl::Seconds(11)));
  EXPECT_EQ(router.SelectEngine(space_input, cfg, t0 + absl::Seconds(11)),
            SelectedEngine::kZenzai);
}

}  // namespace
}  // namespace zenzai
}  // namespace mozc
