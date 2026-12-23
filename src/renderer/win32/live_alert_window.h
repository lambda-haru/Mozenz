// Copyright 2026 Haruhiro Obora
// SPDX-License-Identifier: BSD-3-Clause

#ifndef MOZC_RENDERER_WIN32_LIVE_ALERT_WINDOW_H_
#define MOZC_RENDERER_WIN32_LIVE_ALERT_WINDOW_H_

#include <atlbase.h>
#include <atltypes.h>
#include <atlwin.h>
#include <windows.h>

#include <cstdint>
#include <memory>

#include "protocol/commands.pb.h"

namespace mozc {
namespace renderer {
namespace win32 {

inline constexpr wchar_t kLiveAlertWindowClassName[] = L"MozenzLiveAlertWindow";

using LiveAlertWindowTraits =
    ATL::CWinTraits<WS_POPUP | WS_DISABLED, WS_EX_LAYERED | WS_EX_TOOLWINDOW |
                                                WS_EX_TOPMOST |
                                                WS_EX_NOACTIVATE>;

// A non-activating floating warning card displaying Zenzai vs. GRU candidates
// side by side along with the highlighted live-conversion preedit on Windows.
class LiveAlertWindow
    : public ATL::CWindowImpl<LiveAlertWindow, ATL::CWindow,
                              LiveAlertWindowTraits> {
 public:
  DECLARE_WND_CLASS_EX(kLiveAlertWindowClassName, 0, 0);

  BEGIN_MSG_MAP(LiveAlertWindow)
    MESSAGE_HANDLER(WM_DESTROY, OnDestroy)
    MESSAGE_HANDLER(WM_ERASEBKGND, OnEraseBkgnd)
    MESSAGE_HANDLER(WM_PAINT, OnPaint)
    MESSAGE_HANDLER(WM_SETTINGCHANGE, OnThemeChange)
    MESSAGE_HANDLER(WM_THEMECHANGED, OnThemeChange)
  END_MSG_MAP()

  LiveAlertWindow();
  LiveAlertWindow(const LiveAlertWindow&) = delete;
  LiveAlertWindow& operator=(const LiveAlertWindow&) = delete;
  ~LiveAlertWindow();

  void UpdateLayout(const commands::Preedit& preedit,
                    const POINT& anchor_point,
                    const RECT& exclude_region,
                    const RECT& working_area,
                    bool is_vertical);

 private:
  struct RenderState;

  LRESULT OnDestroy(UINT msg, WPARAM wparam, LPARAM lparam, BOOL& handled);
  LRESULT OnEraseBkgnd(UINT msg, WPARAM wparam, LPARAM lparam, BOOL& handled);
  LRESULT OnPaint(UINT msg, WPARAM wparam, LPARAM lparam, BOOL& handled);
  LRESULT OnThemeChange(UINT msg, WPARAM wparam, LPARAM lparam, BOOL& handled);

  bool EnsureResources();
  bool EnsureTextFormats(uint32_t dpi, float scale);
  bool EnsureBrushes(bool is_dark);
  bool IsDarkThemeCached();

  uint32_t dpi_;
  bool is_dark_theme_ = false;
  bool theme_dirty_ = true;
  std::unique_ptr<RenderState> render_state_;
};

}  // namespace win32
}  // namespace renderer
}  // namespace mozc

#endif  // MOZC_RENDERER_WIN32_LIVE_ALERT_WINDOW_H_
