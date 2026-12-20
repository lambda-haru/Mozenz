// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

#ifndef MOZC_UNIX_FCITX5_GNOME_APP_TRACKER_H_
#define MOZC_UNIX_FCITX5_GNOME_APP_TRACKER_H_

#include <fcitx-utils/dbus/bus.h>
#include <fcitx-utils/dbus/message.h>
#include <fcitx-utils/dbus/servicewatcher.h>

#include <cstdint>
#include <vector>
#include <functional>
#include <memory>
#include <string>

namespace fcitx {

// Subscribes to the Mozenz GNOME Shell extension over Session D-Bus to track
// the currently focused application name and root window ID on GNOME + Wayland
// without blocking key event handling.
class GnomeAppTracker {
 public:
  static constexpr const char* kBusName =
      "io.github.lambda_haru.Mozenz.AppTracker";
  static constexpr const char* kObjectPath =
      "/io/github/lambda_haru/Mozenz/AppTracker";
  static constexpr const char* kInterface =
      "io.github.lambda_haru.Mozenz.AppTracker";
  static constexpr const char* kMethodGetFocusedAppInfo = "GetFocusedAppInfo";
  static constexpr const char* kMethodSetPreeditOverlay = "SetPreeditOverlay";
  static constexpr const char* kMethodClearPreeditOverlay =
      "ClearPreeditOverlay";
  static constexpr const char* kSignalFocusedAppChanged = "FocusedAppChanged";
  static constexpr const char* kSignalWindowClosed = "WindowClosed";

  static constexpr uint32_t kPreeditFlagUnderline = 1u << 0;
  static constexpr uint32_t kPreeditFlagHighlight = 1u << 1;

  struct PreeditOverlaySegment {
    std::string text;
    uint32_t flags = 0;

    bool operator==(const PreeditOverlaySegment& other) const = default;
  };

  struct LiveAlertDiff {
    std::string reading;
    std::string zenzai_value;
    std::string gru_value;
    std::string left_label;
    std::string right_label;

    bool operator==(const LiveAlertDiff& other) const = default;
  };

  struct PreeditOverlayPayload {
    std::vector<PreeditOverlaySegment> segments;
    std::vector<LiveAlertDiff> alert_diffs;
    int32_t cursor_bytes = -1;
    bool has_candidate_window = false;
    bool is_live_alert = false;
    std::string hint_text;
    int32_t cursor_x = 0;
    int32_t cursor_y = 0;
    int32_t cursor_w = 0;
    int32_t cursor_h = 0;
    bool cursor_relative = false;
    double cursor_scale = 1.0;
    bool use_shell_cursor = false;

    bool operator==(const PreeditOverlayPayload& other) const = default;
  };

  using ChangeCallback =
      std::function<void(const std::string& app_name,
                         const std::string& window_id)>;
  using WindowClosedCallback = std::function<void(const std::string& window_id)>;

  GnomeAppTracker(dbus::Bus* bus,
                  ChangeCallback on_changed,
                  WindowClosedCallback on_window_closed = {});
  ~GnomeAppTracker();

  GnomeAppTracker(const GnomeAppTracker&) = delete;
  GnomeAppTracker& operator=(const GnomeAppTracker&) = delete;

  const std::string& focused_app() const { return focused_app_; }
  const std::string& focused_window_id() const { return focused_window_id_; }
  bool is_service_available() const { return !current_owner_.empty(); }

  // Sends or updates the floating preedit highlight overlay in GNOME Shell
  // asynchronously; no-ops safely when the extension is absent.
  void SetPreeditOverlay(const PreeditOverlayPayload& payload);
  void ClearPreeditOverlay();

 private:
  friend class GnomeAppTrackerTestPeer;

  void HandleServiceOwnerChanged(const std::string& new_owner);
  bool HandleFocusedAppSignal(dbus::Message& msg, uint64_t generation);
  bool HandleWindowClosedSignal(dbus::Message& msg, uint64_t generation);
  bool HandleGetFocusedAppInfoReply(dbus::Message& reply, uint64_t generation);
  void UpdateFocusedState(const std::string& raw_app_name,
                          uint64_t raw_window_id);

  dbus::Bus* bus_ = nullptr;
  ChangeCallback on_changed_;
  WindowClosedCallback on_window_closed_;
  std::unique_ptr<dbus::ServiceWatcher> watcher_;
  std::unique_ptr<dbus::ServiceWatcherEntry> watcher_entry_;
  std::unique_ptr<dbus::Slot> signal_match_slot_;
  std::unique_ptr<dbus::Slot> window_closed_match_slot_;
  std::unique_ptr<dbus::Slot> pending_get_slot_;
  std::unique_ptr<dbus::Slot> pending_overlay_slot_;
  std::string current_owner_;
  std::string focused_app_;
  std::string focused_window_id_;
  uint64_t generation_ = 0;
  bool signal_seen_in_generation_ = false;
  bool overlay_visible_ = false;
  PreeditOverlayPayload last_overlay_payload_;
};

}  // namespace fcitx

#endif  // MOZC_UNIX_FCITX5_GNOME_APP_TRACKER_H_
