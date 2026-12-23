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

#include "zenzai/adaptive_router.h"

#include <algorithm>
#include <string>

#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"

namespace mozc {
namespace zenzai {

EngineMode ParseEngineMode(absl::string_view mode_str) {
  if (absl::EqualsIgnoreCase(mode_str, "zenzai") ||
      absl::EqualsIgnoreCase(mode_str, "zenz")) {
    return EngineMode::kZenzai;
  }
  if (absl::EqualsIgnoreCase(mode_str, "gru")) {
    return EngineMode::kGru;
  }
  return EngineMode::kAuto;
}

absl::string_view EngineModeToString(EngineMode mode) {
  switch (mode) {
    case EngineMode::kAuto:
      return "auto";
    case EngineMode::kZenzai:
      return "zenzai";
    case EngineMode::kGru:
      return "gru";
  }
  return "auto";
}

SelectedEngine AdaptiveRouter::SelectEngine(const RouteInput& input,
                                            const RouterConfig& cfg,
                                            absl::Time now) {
  if (!input.zenzai_available || input.mode == EngineMode::kGru) {
    return SelectedEngine::kGru;
  }
  if (input.mode == EngineMode::kZenzai) {
    return SelectedEngine::kZenzai;
  }

  absl::MutexLock l(mutex_);
  if (now < cooldown_until_) {
    live_session_escalated_ = false;
    return SelectedEngine::kGru;
  }

  // Normal conversion / Focus always prefers Zenzai unless in timeout cooldown.
  if (!input.is_live_conversion) {
    return SelectedEngine::kZenzai;
  }

  // In auto mode, keep live conversion keystrokes on fast GRU unless explicit
  // live escalation is enabled.
  if (!cfg.enable_live_escalation) {
    return SelectedEngine::kGru;
  }

  // Live conversion: check latency budget first.
  if (has_latency_sample_ && cfg.live_latency_budget_ms > 0.0 &&
      latency_ema_ms_ > cfg.live_latency_budget_ms) {
    return SelectedEngine::kGru;
  }

  // Session hysteresis: once escalated in the current composition session,
  // remain on Zenzai to avoid preedit flicker across keystrokes.
  if (live_session_escalated_) {
    return SelectedEngine::kZenzai;
  }

  const bool meets_length =
      input.span_char_len >= cfg.live_escalation_min_chars;
  const bool multi_segment = input.num_segments >= 2;
  const bool context_rich =
      input.has_left_context && input.span_char_len >= 2;
  const bool low_gru_margin =
      input.gru_confidence_margin.has_value() &&
      *input.gru_confidence_margin < cfg.live_low_confidence_margin &&
      input.span_char_len >= 2;

  if (meets_length || multi_segment || context_rich || low_gru_margin) {
    live_session_escalated_ = true;
    return SelectedEngine::kZenzai;
  }

  return SelectedEngine::kGru;
}

void AdaptiveRouter::RecordZenzaiOutcome(double elapsed_ms, bool timed_out,
                                         const RouterConfig& cfg,
                                         absl::Time now,
                                         bool update_latency_ema) {
  absl::MutexLock l(mutex_);
  if (update_latency_ema) {
    constexpr double kEmaAlpha = 0.25;
    const double clamped_ms = std::max(0.0, elapsed_ms);
    if (!has_latency_sample_) {
      latency_ema_ms_ = clamped_ms;
      has_latency_sample_ = true;
    } else {
      latency_ema_ms_ =
          kEmaAlpha * clamped_ms + (1.0 - kEmaAlpha) * latency_ema_ms_;
    }
  }

  if (timed_out) {
    ++consecutive_timeouts_;
    if (cfg.max_consecutive_timeouts > 0 &&
        consecutive_timeouts_ >= cfg.max_consecutive_timeouts) {
      cooldown_until_ = now + absl::Seconds(std::max(1, cfg.cooldown_seconds));
      consecutive_timeouts_ = 0;
      live_session_escalated_ = false;
    }
  } else {
    consecutive_timeouts_ = 0;
  }
}

void AdaptiveRouter::ResetLiveSession() {
  absl::MutexLock l(mutex_);
  live_session_escalated_ = false;
}

}  // namespace zenzai
}  // namespace mozc
