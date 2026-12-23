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

#ifndef MOZC_ZENZAI_ADAPTIVE_ROUTER_H_
#define MOZC_ZENZAI_ADAPTIVE_ROUTER_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "absl/base/thread_annotations.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"

namespace mozc {
namespace zenzai {

enum class EngineMode {
  kAuto,
  kZenzai,
  kGru,
};

enum class SelectedEngine {
  kGru,
  kZenzai,
};

EngineMode ParseEngineMode(absl::string_view mode_str);
absl::string_view EngineModeToString(EngineMode mode);

struct RouteInput {
  EngineMode mode = EngineMode::kAuto;
  bool zenzai_available = false;
  bool is_live_conversion = false;
  size_t span_char_len = 0;
  size_t num_segments = 0;
  bool has_left_context = false;
  std::optional<double> gru_confidence_margin;
};

struct RouterConfig {
  bool enable_live_escalation = false;
  double live_latency_budget_ms = 35.0;
  size_t live_escalation_min_chars = 4;
  double live_low_confidence_margin = 250.0;
  int32_t max_consecutive_timeouts = 2;
  int32_t cooldown_seconds = 10;
};

// Selects between fast GRU and high-accuracy Zenzai using conversion phase,
// observed Zenzai latency EMA, GRU confidence margin / input length, and
// per-composition-session hysteresis to prevent live-conversion flicker.
class AdaptiveRouter {
 public:
  AdaptiveRouter() = default;
  ~AdaptiveRouter() = default;

  SelectedEngine SelectEngine(const RouteInput& input,
                              const RouterConfig& cfg,
                              absl::Time now = absl::Now());

  void RecordZenzaiOutcome(double elapsed_ms, bool timed_out,
                           const RouterConfig& cfg,
                           absl::Time now = absl::Now(),
                           bool update_latency_ema = true);

  void ResetLiveSession();

  double latency_ema_ms() const {
    absl::MutexLock l(mutex_);
    return latency_ema_ms_;
  }

  bool has_latency_sample() const {
    absl::MutexLock l(mutex_);
    return has_latency_sample_;
  }

  bool is_live_session_escalated() const {
    absl::MutexLock l(mutex_);
    return live_session_escalated_;
  }

  bool is_in_cooldown(absl::Time now = absl::Now()) const {
    absl::MutexLock l(mutex_);
    return now < cooldown_until_;
  }

 private:
  mutable absl::Mutex mutex_;
  bool has_latency_sample_ ABSL_GUARDED_BY(mutex_) = false;
  double latency_ema_ms_ ABSL_GUARDED_BY(mutex_) = 0.0;
  bool live_session_escalated_ ABSL_GUARDED_BY(mutex_) = false;
  int32_t consecutive_timeouts_ ABSL_GUARDED_BY(mutex_) = 0;
  absl::Time cooldown_until_ ABSL_GUARDED_BY(mutex_) = absl::InfinitePast();
};

}  // namespace zenzai
}  // namespace mozc

#endif  // MOZC_ZENZAI_ADAPTIVE_ROUTER_H_
