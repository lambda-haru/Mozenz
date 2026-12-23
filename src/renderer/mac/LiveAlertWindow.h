// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

#ifndef MOZC_RENDERER_MAC_LIVE_ALERT_WINDOW_H_
#define MOZC_RENDERER_MAC_LIVE_ALERT_WINDOW_H_

#import <Carbon/Carbon.h>

#include <string>

#include "base/coordinates.h"
#include "renderer/mac/RendererBaseWindow.h"

namespace mozc {
namespace commands {
class Preedit;
}  // namespace commands
namespace renderer {
namespace mac {

// LiveAlertWindow hosts the SwiftUI floating warning card displaying Zenzai
// vs. GRU candidates side by side on macOS.
class LiveAlertWindow : public RendererBaseWindow {
 public:
  LiveAlertWindow();
  LiveAlertWindow(const LiveAlertWindow &) = delete;
  LiveAlertWindow &operator=(const LiveAlertWindow &) = delete;
  ~LiveAlertWindow() override;

  void SetPreedit(const commands::Preedit &preedit);
  Size GetWindowSize() const override;
  void MoveWindow(const NSPoint &point) override;
  void Show() override;

 private:
  void InitWindow() override;
  void ResetView() override;

  NSSize preferred_size_;
  std::string last_serialized_preedit_;
};

}  // namespace mac
}  // namespace renderer
}  // namespace mozc

#endif  // MOZC_RENDERER_MAC_LIVE_ALERT_WINDOW_H_
