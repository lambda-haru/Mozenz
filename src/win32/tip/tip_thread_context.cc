// Copyright 2010-2021, Google Inc.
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
//     * Neither the name of Google Inc. nor the names of its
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

#include "win32/tip/tip_thread_context.h"

#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "base/win32/wide_char.h"
#include "base/win32/win_util.h"
#include "protocol/commands.pb.h"
#include "win32/tip/tip_input_mode_manager.h"

namespace mozc {
namespace win32 {
namespace tsf {

namespace {

constexpr size_t kMaxSeenWindows = 64;
constexpr ULONGLONG kLivenessScanIntervalMs = 1000;

struct SeenWindow {
  HWND hwnd = nullptr;
  DWORD pid = 0;
  std::string id;
};

struct SeenWindowsRegistry {
  std::mutex mutex;
  std::vector<SeenWindow> windows;
  ULONGLONG last_scan_tick = 0;
};

SeenWindowsRegistry& GetSeenWindowsRegistry() {
  static absl::NoDestructor<SeenWindowsRegistry> registry;
  return *registry;
}

TipInputModeManager::Config GetConfig() {
  TipInputModeManager::Config config;
  config.use_global_mode = WinUtil::IsPerUserInputSettingsEnabled();
  return config;
}

std::string ExtractAppNameFromExecutablePath(absl::string_view exe_path) {
  absl::string_view trimmed = absl::StripAsciiWhitespace(exe_path);
  if (trimmed.empty()) {
    return "";
  }
  const size_t slash = trimmed.find_last_of("/\\");
  absl::string_view base = (slash == absl::string_view::npos)
                               ? trimmed
                               : trimmed.substr(slash + 1);
  if (absl::EndsWithIgnoreCase(base, ".exe")) {
    base.remove_suffix(4);
  }
  return std::string(base);
}

bool IsWindowOwnedByProcess(HWND hwnd, DWORD expected_pid) {
  if (hwnd == nullptr || !::IsWindow(hwnd)) {
    return false;
  }
  DWORD pid = 0;
  return ::GetWindowThreadProcessId(hwnd, &pid) != 0 && pid == expected_pid;
}

}  // namespace

TipThreadContext::TipThreadContext() : input_mode_manager_(GetConfig()) {}

void TipThreadContext::IncrementFocusRevision() {
  if (focus_revision_ < std::numeric_limits<int32_t>::max()) {
    focus_revision_++;
  } else {
    focus_revision_ = 0;
  }
}

// static
const std::string& TipThreadContext::GetHostApplicationName() {
  static const absl::NoDestructor<std::string> app_name([]() -> std::string {
    wchar_t module_path[4096] = {};
    const DWORD len =
        ::GetModuleFileNameW(nullptr, module_path, std::size(module_path));
    if (len == 0 || len >= std::size(module_path)) {
      return "";
    }
    const std::string utf8_path =
        WideToUtf8(std::wstring_view(module_path, len));
    return ExtractAppNameFromExecutablePath(utf8_path);
  }());
  return *app_name;
}

void TipThreadContext::FillApplicationContext(
    commands::Context* context, uintptr_t window_handle_value,
    std::vector<std::string>* attached_closed_window_ids) {
  if (context == nullptr) {
    return;
  }
  const std::string& app_name = GetHostApplicationName();
  if (!app_name.empty()) {
    context->set_application_name(app_name);
  }

  const DWORD current_pid = ::GetCurrentProcessId();
  HWND hwnd = reinterpret_cast<HWND>(window_handle_value);
  if (!IsWindowOwnedByProcess(hwnd, current_pid)) {
    hwnd = ::GetFocus();
    if (!IsWindowOwnedByProcess(hwnd, current_pid)) {
      hwnd = ::GetForegroundWindow();
      if (!IsWindowOwnedByProcess(hwnd, current_pid)) {
        hwnd = nullptr;
      }
    }
  }

  HWND root_hwnd = nullptr;
  DWORD window_pid = 0;
  std::string current_win_id;
  bool already_registered = false;
  if (hwnd != nullptr) {
    const uintptr_t raw_hwnd_val = reinterpret_cast<uintptr_t>(hwnd);
    if (raw_hwnd_val == cached_window_info_.raw_hwnd &&
        cached_window_info_.root_hwnd != 0 &&
        cached_window_info_.pid == current_pid &&
        IsWindowOwnedByProcess(
            reinterpret_cast<HWND>(cached_window_info_.root_hwnd),
            current_pid)) {
      root_hwnd = reinterpret_cast<HWND>(cached_window_info_.root_hwnd);
      window_pid = cached_window_info_.pid;
      current_win_id = cached_window_info_.window_id;
      already_registered = cached_window_info_.registered_in_seen;
    } else {
      root_hwnd = ::GetAncestor(hwnd, GA_ROOTOWNER);
      if (!IsWindowOwnedByProcess(root_hwnd, current_pid)) {
        root_hwnd = ::GetAncestor(hwnd, GA_ROOT);
      }
      if (!IsWindowOwnedByProcess(root_hwnd, current_pid)) {
        root_hwnd = hwnd;
      }
      window_pid = current_pid;
      current_win_id = absl::StrFormat(
          "win:0x%llx:%lu",
          static_cast<unsigned long long>(
              reinterpret_cast<uintptr_t>(root_hwnd)),
          static_cast<unsigned long>(window_pid));
      cached_window_info_.raw_hwnd = raw_hwnd_val;
      cached_window_info_.root_hwnd = reinterpret_cast<uintptr_t>(root_hwnd);
      cached_window_info_.pid = window_pid;
      cached_window_info_.window_id = current_win_id;
      cached_window_info_.registered_in_seen = false;
    }
    context->set_window_id(current_win_id);
  }

  if (attached_closed_window_ids == nullptr &&
      (root_hwnd == nullptr || already_registered)) {
    return;
  }

  SeenWindowsRegistry& registry = GetSeenWindowsRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);

  if (attached_closed_window_ids != nullptr && !registry.windows.empty()) {
    const ULONGLONG now = ::GetTickCount64();
    if (registry.last_scan_tick == 0 ||
        now - registry.last_scan_tick >= kLivenessScanIntervalMs ||
        registry.windows.size() >= kMaxSeenWindows) {
      registry.last_scan_tick = now;
      for (const SeenWindow& entry : registry.windows) {
        if (!IsWindowOwnedByProcess(entry.hwnd, entry.pid)) {
          context->add_experimental_features("close_window:" + entry.id);
          attached_closed_window_ids->push_back(entry.id);
        }
      }
    }
  }

  if (root_hwnd != nullptr && !current_win_id.empty()) {
    const bool found_current = std::any_of(
        registry.windows.begin(), registry.windows.end(),
        [root_hwnd, window_pid](const SeenWindow& entry) {
          return entry.hwnd == root_hwnd && entry.pid == window_pid;
        });
    if (!found_current) {
      if (registry.windows.size() >= kMaxSeenWindows) {
        registry.windows.erase(registry.windows.begin());
      }
      registry.windows.push_back(
          SeenWindow{root_hwnd, window_pid, current_win_id});
    }
    cached_window_info_.registered_in_seen = true;
  }
}

// static
void TipThreadContext::CommitClosedWindows(
    const std::vector<std::string>& closed_window_ids) {
  if (closed_window_ids.empty()) {
    return;
  }
  SeenWindowsRegistry& registry = GetSeenWindowsRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.windows.erase(
      std::remove_if(registry.windows.begin(), registry.windows.end(),
                     [&closed_window_ids](const SeenWindow& entry) {
                       return std::find(closed_window_ids.begin(),
                                        closed_window_ids.end(),
                                        entry.id) != closed_window_ids.end();
                     }),
      registry.windows.end());
}

}  // namespace tsf
}  // namespace win32
}  // namespace mozc
