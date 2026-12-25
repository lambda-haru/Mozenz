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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <list>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/config_file_stream.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "protocol/commands.pb.h"

namespace mozc {
namespace config {
namespace {

bool IsInTestEnvironment() {
  const char* test_tmpdir = std::getenv("TEST_TMPDIR");
  return test_tmpdir != nullptr && test_tmpdir[0] != '\0';
}

bool PathExists(const std::string& path) {
  if (path.empty()) {
    return false;
  }
  std::error_code ec;
  return std::filesystem::exists(path, ec) && !ec;
}

int64_t GetCurrentProcessId() {
#if defined(_WIN32)
  return static_cast<int64_t>(_getpid());
#else
  return static_cast<int64_t>(getpid());
#endif
}

std::string MakeUniqueTempPath(const std::string& base_path) {
  static std::atomic<uint64_t> seq{0};
  const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
  return absl::StrCat(base_path, ".tmp.", GetCurrentProcessId(), ".", id);
}

absl::Mutex& GetConfigFileMutex() {
  static absl::NoDestructor<absl::Mutex> mutex;
  return *mutex;
}

bool WriteFileAtomicallyLocked(const std::string& path,
                               absl::string_view content) {
  if (path.empty()) {
    return false;
  }
  std::error_code ec;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty() && !PathExists(parent.string())) {
    std::filesystem::create_directories(parent, ec);
  }
  const std::string tmp_path = MakeUniqueTempPath(path);
  {
    std::ofstream ofs(tmp_path, std::ios::trunc);
    if (!ofs.is_open()) {
      return false;
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      return false;
    }
  }
  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return false;
  }
  return true;
}

std::string SanitizeIniSingleLine(absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (char c : input) {
    if (c == '\r' || c == '\n') {
      continue;
    }
    out.push_back(c);
  }
  return out;
}

std::string SanitizeIniKeyboardRows(absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  bool prev_sep = false;
  for (char c : input) {
    if (c == '\r' || c == '\n') {
      if (!prev_sep && !out.empty()) {
        out.push_back('|');
        prev_sep = true;
      }
      continue;
    }
    out.push_back(c);
    prev_sep = (c == '|');
  }
  while (!out.empty() && out.back() == '|') {
    out.pop_back();
  }
  return out;
}

std::string EscapeJsonString(absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          out.append(absl::StrFormat("\\u%04x", static_cast<unsigned int>(c)));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

bool IsBuiltinPresetName(absl::string_view name) {
  return name == "business" || name == "coding" || name == "casual" ||
         name == "creative" || name == "instant";
}

std::string ExpandTilde(const std::string& path) {
  if (!path.empty() && path[0] == '~' &&
      (path.size() == 1 || path[1] == '/' || path[1] == '\\')) {
    if (const char* home = std::getenv("HOME")) {
      return std::string(home) + path.substr(1);
    }
  }
  return path;
}

// Writable user-specific directories for mozenz_config.ini, grumodel_user.bin,
// and zenzai_user_ngram.bin.
std::vector<std::string> GetUserProfileCandidateDirs() {
  std::vector<std::string> dirs;
  auto add_unique = [&dirs](const std::string& d) {
    if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
      dirs.push_back(d);
    }
  };

#ifdef __linux__
  if (const char* xdg_config = std::getenv("XDG_CONFIG_HOME")) {
    if (xdg_config[0] != '\0') {
      add_unique(FileUtil::JoinPath(xdg_config, "mozenz"));
    }
  }
  if (const char* home = std::getenv("HOME")) {
    add_unique(FileUtil::JoinPath(home, ".config/mozenz"));
  }
#else
  if (const char* home = std::getenv("HOME")) {
    add_unique(FileUtil::JoinPath(home, "Library/Application Support/Mozenz"));
    add_unique(FileUtil::JoinPath(home, ".config/mozenz"));
  }
  if (const char* userprofile = std::getenv("USERPROFILE")) {
    add_unique(FileUtil::JoinPath(userprofile, "AppData/LocalLow/Mozenz"));
  }
#endif
  return dirs;
}

// Read-only system/application directories for bundled base models
// (zenz-v3.2-*.gguf, grumodel.bin, chardata.bin).
std::vector<std::string> GetSystemModelCandidateDirs() {
  std::vector<std::string> dirs;
  auto add_unique = [&dirs](const std::string& d) {
    if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
      dirs.push_back(d);
    }
  };

#ifdef __linux__
  if (const char* xdg_data = std::getenv("XDG_DATA_HOME")) {
    if (xdg_data[0] != '\0') {
      add_unique(FileUtil::JoinPath(xdg_data, "mozenz/models"));
      add_unique(FileUtil::JoinPath(xdg_data, "mozenz"));
    }
  }
  if (const char* home = std::getenv("HOME")) {
    add_unique(FileUtil::JoinPath(home, ".local/share/mozenz/models"));
    add_unique(FileUtil::JoinPath(home, ".local/share/mozenz"));
  }
  add_unique("/usr/local/share/mozenz/models");
  add_unique("/usr/share/mozenz/models");
#endif
  const std::string server_dir = SystemUtil::GetServerDirectory();
  if (!server_dir.empty()) {
    add_unique(FileUtil::JoinPath(server_dir, "models"));
    add_unique(server_dir);
  }
  return dirs;
}

// Combined search directories for base models and chardata.
// System model directories are searched first so bundled/updated models take
// precedence over stale copies left by older installer scripts, followed by
// user profile directories for backward compatibility.
std::vector<std::string> GetCandidateModelSearchDirs() {
  std::vector<std::string> dirs = GetSystemModelCandidateDirs();
  for (const auto& d : GetUserProfileCandidateDirs()) {
    if (std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
      dirs.push_back(d);
    }
  }
  return dirs;
}

void MigrateLegacyFilesOnce() {
  if (IsInTestEnvironment()) {
    return;
  }
  static std::once_flag once;
  std::call_once(once, []() {
    const auto user_dirs = GetUserProfileCandidateDirs();
    if (user_dirs.empty()) {
      return;
    }

    std::error_code ec;
    // Mozenz is an independent IME; do not read, copy, or delete any files
    // in legacy Mozc or MoGRU user directories. If Mozenz's own system model
    // directory already provides grumodel.bin, clean up duplicate base model
    // copies inside Mozenz's user profile dirs.
    const auto sys_dirs = GetSystemModelCandidateDirs();
    bool has_system_model = false;
    for (const auto& sdir : sys_dirs) {
      if (std::filesystem::exists(FileUtil::JoinPath(sdir, "grumodel.bin"),
                                  ec)) {
        has_system_model = true;
        break;
      }
    }
    if (has_system_model) {
      for (const auto& udir : user_dirs) {
        if (std::find(sys_dirs.begin(), sys_dirs.end(), udir) !=
            sys_dirs.end()) {
          continue;
        }
        for (const char* fname : {"grumodel.bin", "chardata.bin",
                                  "grumodel_new.bin", "chardata_new.bin"}) {
          std::filesystem::remove(FileUtil::JoinPath(udir, fname), ec);
        }
      }
    }

    // Self-heal any corrupted double-profile GRU user model filenames
    // (e.g. grumodel_user_business_business.bin).
    for (const auto& udir : user_dirs) {
      if (!PathExists(udir)) continue;
      std::error_code dir_ec;
      for (const auto& entry :
           std::filesystem::directory_iterator(udir, dir_ec)) {
        if (dir_ec) break;
        std::error_code op_ec;
        if (!entry.is_regular_file(op_ec) || op_ec) continue;
        const std::string fname = entry.path().filename().string();
        if (!absl::StartsWith(fname, "grumodel_user_")) continue;
        for (const char* kp : {"default", "business", "coding", "casual",
                               "creative", "instant"}) {
          const std::string dbl = std::string("_") + kp + "_" + kp + ".bin";
          if (absl::EndsWith(fname, dbl)) {
            const std::string correct_fname =
                (std::string(kp) == "default")
                    ? "grumodel_user.bin"
                    : ("grumodel_user_" + std::string(kp) + ".bin");
            const std::string correct_path =
                FileUtil::JoinPath(udir, correct_fname);
            if (!PathExists(correct_path)) {
              std::filesystem::rename(entry.path(), correct_path, op_ec);
            } else {
              std::filesystem::remove(entry.path(), op_ec);
            }
            break;
          }
        }
      }
    }
  });
}

}  // namespace

std::string GruConfigManager::GetDefaultDataFilePath(
    const std::string& filename) {
  MigrateLegacyFilesOnce();
  const auto dirs = GetCandidateModelSearchDirs();
  for (const auto& dir : dirs) {
    const std::string p = FileUtil::JoinPath(dir, filename);
    if (PathExists(p)) {
      return p;
    }
  }
  const auto sys_dirs = GetSystemModelCandidateDirs();
  if (!sys_dirs.empty()) {
    return FileUtil::JoinPath(sys_dirs.front(), filename);
  }
  if (!dirs.empty()) {
    return FileUtil::JoinPath(dirs.front(), filename);
  }
  return filename;
}

std::string GruConfigManager::ResolveDataFilePath(
    const std::string& user_specified,
    const std::string& default_filename) {
  MigrateLegacyFilesOnce();
  if (!user_specified.empty()) {
    const std::string expanded = ExpandTilde(user_specified);
    if (PathExists(expanded)) {
      return expanded;
    }
    if (std::filesystem::path(expanded).is_relative()) {
      for (const auto& dir : GetCandidateModelSearchDirs()) {
        const std::string p = FileUtil::JoinPath(dir, expanded);
        if (PathExists(p)) return p;
      }
      for (const auto& dev_prefix :
           {"models", "../models", "gru_scorer", "../gru_scorer"}) {
        const std::string p = FileUtil::JoinPath(dev_prefix, expanded);
        if (PathExists(p)) return p;
      }
    }
    if (const char* test_srcdir = std::getenv("TEST_SRCDIR")) {
      std::string p = FileUtil::JoinPath(test_srcdir, user_specified);
      if (PathExists(p)) return p;
      p = FileUtil::JoinPath(
          test_srcdir, FileUtil::JoinPath("_main", user_specified));
      if (PathExists(p)) return p;
    }
    return "";
  }

  // 1. System model directories and user profile directories
  for (const auto& dir : GetCandidateModelSearchDirs()) {
    const std::string p = FileUtil::JoinPath(dir, default_filename);
    if (PathExists(p)) return p;
  }

  // 2. Known local development paths & runfiles
  std::vector<std::string> filenames = {default_filename};
  if (default_filename == "grumodel.bin") {
    filenames.push_back("dummy_model.bin");
  }

  for (const auto& fname : filenames) {
    const std::vector<std::string> dev_paths = {
        FileUtil::JoinPath("models", fname),
        FileUtil::JoinPath("../models", fname),
        FileUtil::JoinPath("gru_scorer", fname),
        FileUtil::JoinPath("../gru_scorer", fname),
        fname,
    };
    for (const auto& p : dev_paths) {
      if (PathExists(p)) return p;
    }

    if (const char* test_srcdir = std::getenv("TEST_SRCDIR")) {
      std::string p = FileUtil::JoinPath(
          test_srcdir, FileUtil::JoinPath("_main/gru_scorer", fname));
      if (PathExists(p)) return p;
      p = FileUtil::JoinPath(
          test_srcdir, FileUtil::JoinPath("gru_scorer", fname));
      if (PathExists(p)) return p;
    }
  }

  return "";
}

std::string GruConfigManager::ResolveConfigFilePath(
    const std::string& user_specified,
    bool allow_in_test) {
  MigrateLegacyFilesOnce();
  if (!user_specified.empty()) {
    const std::string expanded = ExpandTilde(user_specified);
    if (PathExists(expanded)) {
      return expanded;
    }
    if (const char* test_srcdir = std::getenv("TEST_SRCDIR")) {
      std::string p = FileUtil::JoinPath(test_srcdir, user_specified);
      if (PathExists(p)) return p;
      p = FileUtil::JoinPath(
          test_srcdir, FileUtil::JoinPath("_main", user_specified));
      if (PathExists(p)) return p;
    }
    return expanded;
  }

  if (IsInTestEnvironment()) {
    const std::string test_profile_dir = SystemUtil::GetUserProfileDirectory();
    if (!test_profile_dir.empty()) {
      std::error_code ec;
      bool dir_usable = PathExists(test_profile_dir);
      if (!dir_usable) {
        dir_usable = std::filesystem::create_directories(test_profile_dir, ec);
      }
      if (dir_usable) {
        const std::string test_cfg =
            FileUtil::JoinPath(test_profile_dir, "mozenz_config.ini");
        if (allow_in_test || PathExists(test_cfg)) {
          return test_cfg;
        }
      }
    }
    if (const char* test_tmpdir = std::getenv("TEST_TMPDIR")) {
      if (test_tmpdir[0] != '\0') {
        const std::string test_cfg =
            FileUtil::JoinPath(test_tmpdir, "mozenz_config.ini");
        if (allow_in_test || PathExists(test_cfg)) {
          return test_cfg;
        }
      }
    }
    return "";
  }

  const auto dirs = GetUserProfileCandidateDirs();
  for (const auto& dir : dirs) {
    const std::string p = FileUtil::JoinPath(dir, "mozenz_config.ini");
    if (PathExists(p)) {
      return p;
    }
  }

  if (!dirs.empty()) {
    return FileUtil::JoinPath(dirs.front(), "mozenz_config.ini");
  }
  return "";
}

std::string GruConfigManager::ResolveUserModelFilePath(
    const std::string& user_specified) {
  MigrateLegacyFilesOnce();
  if (!user_specified.empty()) {
    return ExpandTilde(user_specified);
  }
  if (IsInTestEnvironment()) {
    const std::string test_profile_dir = SystemUtil::GetUserProfileDirectory();
    if (!test_profile_dir.empty()) {
      std::error_code ec;
      if (PathExists(test_profile_dir) ||
          std::filesystem::create_directories(test_profile_dir, ec)) {
        return FileUtil::JoinPath(test_profile_dir, "grumodel_user.bin");
      }
    }
    if (const char* test_tmpdir = std::getenv("TEST_TMPDIR")) {
      if (test_tmpdir[0] != '\0') {
        return FileUtil::JoinPath(test_tmpdir, "grumodel_user.bin");
      }
    }
  }
  const auto dirs = GetUserProfileCandidateDirs();
  for (const auto& dir : dirs) {
    const std::string p = FileUtil::JoinPath(dir, "grumodel_user.bin");
    if (PathExists(p)) {
      return p;
    }
  }
  if (!dirs.empty()) {
    return FileUtil::JoinPath(dirs.front(), "grumodel_user.bin");
  }
  return "";
}

namespace {

std::string ResolveProfileBinaryFilePath(const std::string& profile_name,
                                         const std::string& user_specified,
                                         absl::string_view default_stem) {
  const std::string prof = GruConfigManager::SanitizeProfileName(profile_name);
  const std::string default_filename =
      (prof == "default") ? absl::StrCat(default_stem, ".bin")
                          : absl::StrCat(default_stem, "_", prof, ".bin");

  if (user_specified.empty()) {
    if (IsInTestEnvironment()) {
      const std::string test_profile_dir = SystemUtil::GetUserProfileDirectory();
      if (!test_profile_dir.empty()) {
        std::error_code ec;
        if (PathExists(test_profile_dir) ||
            std::filesystem::create_directories(test_profile_dir, ec)) {
          return FileUtil::JoinPath(test_profile_dir, default_filename);
        }
      }
      if (const char* test_tmpdir = std::getenv("TEST_TMPDIR")) {
        if (test_tmpdir[0] != '\0') {
          return FileUtil::JoinPath(test_tmpdir, default_filename);
        }
      }
    }
    const auto dirs = GetUserProfileCandidateDirs();
    for (const auto& dir : dirs) {
      const std::string p = FileUtil::JoinPath(dir, default_filename);
      if (PathExists(p)) {
        return p;
      }
    }
    if (!dirs.empty()) {
      return FileUtil::JoinPath(dirs.front(), default_filename);
    }
    return "";
  }

  std::string path = ExpandTilde(user_specified);
  std::string dir = FileUtil::Dirname(path);
  std::string basename = FileUtil::Basename(path);

  if (absl::StartsWith(basename, default_stem)) {
    if (dir.empty()) {
      return ResolveProfileBinaryFilePath(prof, "", default_stem);
    }
    return FileUtil::JoinPath(dir, default_filename);
  }

  const std::string ext = ".bin";
  std::string stem = basename;
  bool has_bin = false;
  if (absl::EndsWith(stem, ext)) {
    stem = stem.substr(0, stem.size() - ext.size());
    has_bin = true;
  }

  static const char* kKnownProfiles[] = {
      "default", "business", "coding", "casual", "creative", "instant"};
  bool stripped = true;
  while (stripped) {
    stripped = false;
    for (const char* kp : kKnownProfiles) {
      const std::string suffix = std::string("_") + kp;
      if (absl::EndsWith(stem, suffix)) {
        stem = stem.substr(0, stem.size() - suffix.size());
        stripped = true;
        break;
      }
    }
    if (!stripped && !prof.empty()) {
      const std::string custom_suffix = "_" + prof;
      if (absl::EndsWith(stem, custom_suffix)) {
        stem = stem.substr(0, stem.size() - custom_suffix.size());
        stripped = true;
      }
    }
  }

  std::string new_basename;
  if (prof == "default") {
    new_basename = has_bin ? (stem + ext) : stem;
  } else {
    new_basename = stem + "_" + prof + (has_bin ? ext : "");
  }

  if (dir.empty()) {
    return new_basename;
  }
  return FileUtil::JoinPath(dir, new_basename);
}

}  // namespace

std::string GruConfigManager::ResolveZenzaiModelFilePath(
    const std::string& user_specified) {
  MigrateLegacyFilesOnce();
  if (!user_specified.empty()) {
    const std::string expanded = ExpandTilde(user_specified);
    if (PathExists(expanded)) {
      return expanded;
    }
    if (std::filesystem::path(expanded).is_relative()) {
      for (const auto& dir : GetCandidateModelSearchDirs()) {
        const std::string p = FileUtil::JoinPath(dir, expanded);
        if (PathExists(p)) return p;
      }
      for (const auto& dev_prefix : {"models", "../models"}) {
        const std::string p = FileUtil::JoinPath(dev_prefix, expanded);
        if (PathExists(p)) return p;
      }
    }
    if (const char* test_srcdir = std::getenv("TEST_SRCDIR")) {
      std::string p = FileUtil::JoinPath(test_srcdir, user_specified);
      if (PathExists(p)) return p;
      p = FileUtil::JoinPath(
          test_srcdir, FileUtil::JoinPath("_main", user_specified));
      if (PathExists(p)) return p;
    }
    return "";
  }

  // Keep unrelated unit tests isolated from developer/system GGUF files unless
  // zenzai_model_path was explicitly configured.
  if (IsInTestEnvironment()) {
    return "";
  }

  static const char* const kDefaultZenzaiModels[] = {
      "zenz-v3.2-small-Q5_K_M.gguf",
      "zenz-v3.2-xsmall-Q5_K_M.gguf",
  };
  for (const char* fname : kDefaultZenzaiModels) {
    for (const auto& dir : GetCandidateModelSearchDirs()) {
      const std::string p = FileUtil::JoinPath(dir, fname);
      if (PathExists(p)) return p;
    }
    for (const auto& dev_prefix : {"models", "../models"}) {
      const std::string p = FileUtil::JoinPath(dev_prefix, fname);
      if (PathExists(p)) return p;
    }
  }
  return "";
}

std::string GruConfigManager::ResolveProfileZenzaiNgramFilePath(
    const std::string& profile_name,
    const std::string& user_specified) {
  MigrateLegacyFilesOnce();
  return ResolveProfileBinaryFilePath(profile_name, user_specified,
                                      "zenzai_user_ngram");
}

std::string GruConfigManager::ResolveProfileUserModelFilePath(
    const std::string& profile_name,
    const std::string& user_specified) {
  MigrateLegacyFilesOnce();
  return ResolveProfileBinaryFilePath(profile_name, user_specified,
                                      "grumodel_user");
}

namespace {

struct ConfigCacheState {
  absl::Mutex mutex;
  absl::Time last_check_time = absl::InfinitePast();
  int64_t last_mtime = -1;
  std::string last_explicit_arg;
  std::string last_path;
  GruPenaltyConfig cached_root_config;
  absl::flat_hash_set<std::string> ensured_paths;
  absl::flat_hash_set<std::string> explicit_root_keys;
  bool all_keys_explicit = false;
  std::string active_profile = "default";
  std::string parsed_app_map_source;
  std::vector<std::pair<std::string, std::string>> parsed_app_rules;
  bool has_cached = false;
};

ConfigCacheState& GetConfigCacheState() {
  static absl::NoDestructor<ConfigCacheState> state;
  return *state;
}

void RefreshParsedAppRulesLocked(ConfigCacheState& state) {
  if (state.parsed_app_map_source == state.cached_root_config.app_profile_map &&
      !state.parsed_app_rules.empty()) {
    return;
  }
  state.parsed_app_map_source = state.cached_root_config.app_profile_map;
  state.parsed_app_rules.clear();
  for (absl::string_view pair : absl::StrSplit(
           state.parsed_app_map_source, ',', absl::SkipEmpty())) {
    std::pair<absl::string_view, absl::string_view> kv =
        absl::StrSplit(pair, absl::MaxSplits(':', 1));
    const absl::string_view key = absl::StripAsciiWhitespace(kv.first);
    const absl::string_view val = absl::StripAsciiWhitespace(kv.second);
    if (!key.empty() && !val.empty()) {
      state.parsed_app_rules.emplace_back(
          absl::AsciiStrToLower(key),
          GruConfigManager::SanitizeProfileName(val));
    }
  }
}

GruPenaltyConfig ParseConfigFileInternal(
    const std::string& path,
    const GruPenaltyConfig& base_config,
    absl::flat_hash_set<std::string>* out_root_keys);

void EnsureConfigCacheUpdatedLocked(ConfigCacheState& state,
                                    const std::string& explicit_config_path,
                                    bool force_mtime_check) {
  const absl::Time now = absl::Now();
  const bool in_test = IsInTestEnvironment();
  if (!in_test && state.has_cached && !force_mtime_check &&
      explicit_config_path == state.last_explicit_arg &&
      (now - state.last_check_time) < absl::Seconds(1)) {
    return;
  }

  state.last_check_time = now;
  state.last_explicit_arg = explicit_config_path;

  const std::string path =
      GruConfigManager::ResolveConfigFilePath(explicit_config_path,
                                              /*allow_in_test=*/false);
  if (path.empty()) {
    state.last_path.clear();
    state.last_mtime = -1;
    state.cached_root_config = GruPenaltyConfig();
    state.explicit_root_keys.clear();
    state.all_keys_explicit = false;
    GruConfigManager::ApplyEnvOverrides(&state.cached_root_config);
    state.active_profile = GruConfigManager::SanitizeProfileName(
        state.cached_root_config.current_profile);
    RefreshParsedAppRulesLocked(state);
    state.has_cached = true;
    return;
  }

  int64_t mtime = GruConfigManager::GetFileMtime(path);
  const bool need_ensure =
      (mtime == 0) || (state.ensured_paths.find(path) == state.ensured_paths.end()) ||
      (state.has_cached && path == state.last_path && mtime != state.last_mtime);
  if (need_ensure) {
    GruConfigManager::EnsureConfigFileExists(path);
    state.ensured_paths.insert(path);
    mtime = GruConfigManager::GetFileMtime(path);
  }

  if (in_test || !state.has_cached || path != state.last_path ||
      mtime != state.last_mtime) {
    state.last_path = path;
    state.last_mtime = mtime;
    state.explicit_root_keys.clear();
    state.all_keys_explicit = false;
    state.cached_root_config = ParseConfigFileInternal(
        path, GruPenaltyConfig(), &state.explicit_root_keys);
    GruConfigManager::ApplyEnvOverrides(&state.cached_root_config);
    state.active_profile = GruConfigManager::SanitizeProfileName(
        state.cached_root_config.current_profile);
    RefreshParsedAppRulesLocked(state);
    state.has_cached = true;
  }
}

constexpr size_t kMaxWindowProfileEntries = 1024;

struct WindowProfileStoreState {
  absl::Mutex mutex;
  std::list<std::string> lru_order;
  absl::flat_hash_map<std::string,
                      std::pair<std::string, std::list<std::string>::iterator>>
      entries;
};

WindowProfileStoreState& GetWindowProfileStoreState() {
  static absl::NoDestructor<WindowProfileStoreState> state;
  return *state;
}

bool IsProfileAvailableForConfig(const GruPenaltyConfig& root_config,
                                 const std::string& profile_name) {
  if (profile_name.empty()) {
    return false;
  }
  if (profile_name == "default") {
    return true;
  }
  if (root_config.deleted_profiles.count(profile_name) > 0) {
    return false;
  }
  if (root_config.profiles.count(profile_name) > 0) {
    return true;
  }
  return IsBuiltinPresetName(profile_name);
}

void ClearWindowProfileOverridesForProfile(absl::string_view profile_name) {
  const std::string sanitized =
      GruConfigManager::SanitizeProfileName(profile_name);
  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  for (auto it = store.entries.begin(); it != store.entries.end();) {
    if (it->second.first == sanitized) {
      store.lru_order.erase(it->second.second);
      store.entries.erase(it++);
    } else {
      ++it;
    }
  }
}

}  // namespace

std::string GruConfigManager::SanitizeProfileName(
    absl::string_view profile_name) {
  std::string out;
  out.reserve(profile_name.size());
  for (const char c : profile_name) {
    if (absl::ascii_isalnum(static_cast<unsigned char>(c)) || c == '_' ||
        c == '-') {
      out.push_back(c);
    }
  }
  if (out.empty() || out == "default") {
    return "default";
  }
  return out;
}

std::string GruConfigManager::ResolveProfileHistoryFileName(
    absl::string_view base_uri,
    absl::string_view profile_name) {
  const std::string prof = SanitizeProfileName(profile_name);
  if (prof == "default") {
    return ConfigFileStream::GetFileName(base_uri);
  }
  std::string profile_uri;
  if (absl::EndsWith(base_uri, ".db")) {
    profile_uri = absl::StrCat(
        base_uri.substr(0, base_uri.size() - 3), "_", prof, ".db");
  } else {
    profile_uri = absl::StrCat(base_uri, "_", prof);
  }
  return ConfigFileStream::GetFileName(profile_uri);
}

void GruConfigManager::InvalidateConfigCache() {
  auto& state = GetConfigCacheState();
  absl::MutexLock lock(state.mutex);
  state.last_check_time = absl::InfinitePast();
  state.last_mtime = -1;
  state.last_explicit_arg.clear();
  state.ensured_paths.clear();
  state.explicit_root_keys.clear();
  state.all_keys_explicit = false;
  state.parsed_app_map_source.clear();
  state.parsed_app_rules.clear();
  state.has_cached = false;
}

GruPenaltyConfig GruConfigManager::GetCachedRootConfig(
    const std::string& explicit_config_path,
    bool force_mtime_check) {
  auto& state = GetConfigCacheState();
  absl::MutexLock lock(state.mutex);
  EnsureConfigCacheUpdatedLocked(state, explicit_config_path,
                                 force_mtime_check);
  return state.cached_root_config;
}

ModeIndicatorProfileInfo GruConfigManager::ResolveModeIndicatorProfileInfo(
    const commands::Context* context,
    const std::string& explicit_config_path,
    bool force_mtime_check) {
  auto& state = GetConfigCacheState();
  absl::MutexLock lock(state.mutex);
  EnsureConfigCacheUpdatedLocked(state, explicit_config_path,
                                 force_mtime_check);

  const GruPenaltyConfig& root = state.cached_root_config;
  std::string active = SanitizeProfileName(root.current_profile);
  bool resolved_by_window = false;
  if (root.enable_window_profile_memory) {
    const std::string window_id = GetCurrentWindowId(context);
    if (!window_id.empty()) {
      const std::string win_prof = GetWindowProfileOverride(window_id);
      if (!win_prof.empty() && IsProfileAvailableForConfig(root, win_prof)) {
        active = win_prof;
        resolved_by_window = true;
      }
    }
  }
  if (!resolved_by_window && root.enable_app_profile_switching) {
    const std::string app_name = GetCurrentApplicationName(context);
    if (!app_name.empty()) {
      const std::string lower_app = absl::AsciiStrToLower(app_name);
      for (const auto& [lower_key, target_prof] : state.parsed_app_rules) {
        if (root.deleted_profiles.count(target_prof) > 0) {
          continue;
        }
        if (lower_app.find(lower_key) != std::string::npos) {
          active = target_prof;
          break;
        }
      }
    }
  }
  if (active.empty() || root.deleted_profiles.count(active) > 0) {
    active = "default";
  }
  state.active_profile = active;
  return ModeIndicatorProfileInfo{
      state.active_profile,
      root.show_profile_in_mode_indicator,
  };
}

std::string GruConfigManager::ResolveEffectiveActiveProfile(
    const commands::Context* context,
    const std::string& explicit_config_path) {
  return ResolveModeIndicatorProfileInfo(context, explicit_config_path)
      .active_profile;
}

std::string GruConfigManager::FormatModeIndicatorLabel(
    absl::string_view mode_label,
    bool is_direct,
    absl::string_view active_profile,
    bool show_profile_in_indicator) {
  if (is_direct || !show_profile_in_indicator || active_profile.empty()) {
    return std::string(mode_label);
  }
  return absl::StrCat(mode_label, " [", active_profile, "]");
}

std::string GruConfigManager::ExtractAppNameFromExecutablePath(
    absl::string_view exe_path) {
  absl::string_view trimmed = absl::StripAsciiWhitespace(exe_path);
  if (trimmed.empty()) {
    return "";
  }
  const size_t slash = trimmed.find_last_of("/\\");
  absl::string_view base =
      (slash == absl::string_view::npos) ? trimmed : trimmed.substr(slash + 1);
  if (absl::EndsWithIgnoreCase(base, ".exe")) {
    base.remove_suffix(4);
  }
  return std::string(base);
}

std::map<std::string, GruPenaltyConfig> GruConfigManager::GetBuiltinDefaultProfiles(
    const GruPenaltyConfig& base_config) {
  GruPenaltyConfig clean_base = base_config;
  clean_base.profiles.clear();
  clean_base.deleted_profiles.clear();

  std::map<std::string, GruPenaltyConfig> map;

  // 1. Business profile: formal language, no emojis, strict katakana/alphabet, gentle learning
  GruPenaltyConfig business = clean_base;
  business.current_profile = "business";
  business.emoji_penalty = 30000.0;
  business.katakana_multiplier = 1.40;
  business.alphabet_multiplier = 2.00;
  business.english_fallback_context_trigger_gru_lp = -5.2;
  business.english_fallback_promote_margin = 3.5;
  business.english_fallback_suggest_margin = 1.5;
  business.english_fallback_live_promote_margin = 5.5;
  business.online_learning_rate = 0.02000;
  business.online_learning_weight_decay = 0.00500;
  business.resegment_threshold = 800.0;
  business.zenzai_style = "丁寧なビジネス文書";
  map["business"] = std::move(business);

  // 2. Coding profile: programming, identifiers, low alphabet penalty, technical katakana, English fallback
  GruPenaltyConfig coding = clean_base;
  coding.current_profile = "coding";
  coding.alphabet_multiplier = 1.00;
  coding.katakana_multiplier = 1.10;
  coding.english_fallback_cost_threshold = 10000.0;
  coding.english_fallback_context_trigger_gru_lp = -4.0;
  coding.english_fallback_promote_margin = 1.5;
  coding.english_fallback_suggest_margin = 0.0;
  coding.english_fallback_live_promote_margin = 3.5;
  coding.online_learning_rate = 0.08000;
  coding.resegment_threshold = 500.0;
  coding.zenzai_topic = "プログラミング・技術";
  coding.enable_typo_context_detection = false;
  coding.typo_auto_fix_margin = 2400.0;
  map["coding"] = std::move(coding);

  // 3. Casual / SNS profile: relaxed emoji penalty, slangs, colloquial speech
  GruPenaltyConfig casual = clean_base;
  casual.current_profile = "casual";
  casual.emoji_penalty = 0.0;
  casual.katakana_multiplier = 1.00;
  casual.hiragana_multiplier = 1.00;
  casual.online_learning_rate = 0.10000;
  casual.zenzai_style = "カジュアルな日常会話";
  map["casual"] = std::move(casual);

  // 4. Creative profile: literary nuance, higher GRU score weight, responsive resegmentation
  GruPenaltyConfig creative = clean_base;
  creative.current_profile = "creative";
  creative.gru_score_weight = 1200.0;
  creative.resegment_threshold = 300.0;
  creative.katakana_multiplier = 1.20;
  creative.zenzai_style = "小説・文芸";
  map["creative"] = std::move(creative);

  // 5. Instant profile: extreme learning rate for immediate one-shot adaptation
  GruPenaltyConfig instant = clean_base;
  instant.current_profile = "instant";
  instant.enable_instant_mode = true;
  instant.instant_learning_rate = 0.80;
  instant.instant_max_weight_delta = 2.0;
  instant.online_learning_rate = 0.80;
  instant.online_learning_mode = "output_only";
  map["instant"] = std::move(instant);

  return map;
}

std::vector<std::string> GruConfigManager::GetAvailableProfiles(
    const GruPenaltyConfig& config) {
  std::vector<std::string> result;
  std::set<std::string> seen;
  auto add_prof = [&](const std::string& name) {
    if (name.empty()) return;
    if (name != "default" && config.deleted_profiles.count(name) > 0) return;
    if (seen.insert(name).second) {
      result.push_back(name);
    }
  };

  add_prof("default");
  for (const char* preset :
       {"business", "coding", "casual", "creative", "instant"}) {
    add_prof(preset);
  }
  for (const auto& kv : config.profiles) {
    add_prof(kv.first);
  }
  if (!config.current_profile.empty()) {
    add_prof(SanitizeProfileName(config.current_profile));
  }
  return result;
}

bool GruConfigManager::AddProfile(
    GruPenaltyConfig* config,
    absl::string_view profile_name,
    const GruPenaltyConfig* base_profile) {
  if (config == nullptr) return false;
  const std::string prof = SanitizeProfileName(profile_name);
  if (prof.empty() || prof == "default") {
    return false;
  }
  config->deleted_profiles.erase(prof);
  if (base_profile != nullptr) {
    GruPenaltyConfig p = *base_profile;
    p.current_profile = prof;
    p.profiles.clear();
    p.deleted_profiles.clear();
    config->profiles[prof] = p;
  } else {
    const auto builtin = GetBuiltinDefaultProfiles(*config);
    auto it_b = builtin.find(prof);
    if (it_b != builtin.end()) {
      config->profiles[prof] = it_b->second;
    } else if (config->profiles.find(prof) == config->profiles.end()) {
      GruPenaltyConfig p = *config;
      p.current_profile = prof;
      p.profiles.clear();
      p.deleted_profiles.clear();
      config->profiles[prof] = p;
    }
  }
  return true;
}

bool GruConfigManager::DeleteProfile(
    GruPenaltyConfig* config,
    absl::string_view profile_name,
    bool remove_data_files) {
  if (config == nullptr) return false;
  const std::string prof = SanitizeProfileName(profile_name);
  if (prof.empty() || prof == "default") {
    return false;
  }
  config->profiles.erase(prof);
  config->deleted_profiles.insert(prof);
  ClearWindowProfileOverridesForProfile(prof);
  if (SanitizeProfileName(config->current_profile) == prof) {
    config->current_profile = "default";
  }

  if (!config->app_profile_map.empty()) {
    std::vector<absl::string_view> pairs =
        absl::StrSplit(config->app_profile_map, ',', absl::SkipEmpty());
    std::vector<std::string> remaining;
    for (auto pair : pairs) {
      std::pair<absl::string_view, absl::string_view> kv =
          absl::StrSplit(pair, absl::MaxSplits(':', 1));
      std::string key = std::string(absl::StripAsciiWhitespace(kv.first));
      std::string val = std::string(absl::StripAsciiWhitespace(kv.second));
      if (!key.empty() && !val.empty() && SanitizeProfileName(val) != prof) {
        remaining.push_back(absl::StrCat(key, ":", val));
      }
    }
    config->app_profile_map = absl::StrJoin(remaining, ",");
  }

  if (remove_data_files) {
    std::error_code ec;
    const std::string model_path =
        ResolveProfileUserModelFilePath(prof, config->gru_user_model_path);
    if (!model_path.empty()) {
      std::filesystem::remove(model_path, ec);
    }
    const std::string zenzai_ngram_path =
        ResolveProfileZenzaiNgramFilePath(prof, config->zenzai_user_ngram_path);
    if (!zenzai_ngram_path.empty()) {
      std::filesystem::remove(zenzai_ngram_path, ec);
    }
    const std::string alpha_path = ResolveProfileAlphaStateFilePath(prof);
    if (!alpha_path.empty()) {
      std::filesystem::remove(alpha_path, ec);
    }
    for (const char* uri :
         {"user://segment.db", "user://boundary.db", "user://.history.db"}) {
      const std::string db_path = ResolveProfileHistoryFileName(uri, prof);
      if (!db_path.empty()) {
        std::filesystem::remove(db_path, ec);
      }
    }
  }

  return true;
}

GruPenaltyConfig GruConfigManager::GetEffectiveProfileConfig(
    const GruPenaltyConfig& root_config,
    const std::string& profile_name) {
  const std::string prof = SanitizeProfileName(profile_name);
  if (prof == "default" || root_config.deleted_profiles.count(prof) > 0) {
    GruPenaltyConfig eff = root_config;
    eff.profiles.clear();
    eff.deleted_profiles.clear();
    eff.current_profile = "default";
    eff.gru_user_model_path = ResolveProfileUserModelFilePath("default", root_config.gru_user_model_path);
    eff.zenzai_user_ngram_path = ResolveProfileZenzaiNgramFilePath("default", root_config.zenzai_user_ngram_path);
    return eff;
  }

  GruPenaltyConfig eff = root_config;
  eff.profiles.clear();
  eff.deleted_profiles.clear();
  eff.current_profile = prof;

  const auto builtin = GetBuiltinDefaultProfiles(root_config);
  auto it_builtin = builtin.find(prof);
  if (it_builtin != builtin.end()) {
    const auto& p = it_builtin->second;
    eff.gru_score_weight = p.gru_score_weight;
    eff.enable_auto_alpha = p.enable_auto_alpha;
    eff.katakana_multiplier = p.katakana_multiplier;
    eff.hiragana_multiplier = p.hiragana_multiplier;
    eff.hiragana_length_power = p.hiragana_length_power;
    eff.emoji_penalty = p.emoji_penalty;
    eff.alphabet_multiplier = p.alphabet_multiplier;
    eff.user_history_bonus = p.user_history_bonus;
    eff.enable_resegmentation = p.enable_resegmentation;
    eff.resegment_threshold = p.resegment_threshold;
    eff.enable_online_learning = p.enable_online_learning;
    eff.online_learning_mode = p.online_learning_mode;
    eff.online_learning_rate = p.online_learning_rate;
    eff.online_learning_weight_decay = p.online_learning_weight_decay;
    eff.enable_english_fallback = p.enable_english_fallback;
    eff.english_fallback_cost_threshold = p.english_fallback_cost_threshold;
    eff.enable_english_fallback_scoring = p.enable_english_fallback_scoring;
    eff.english_fallback_context_trigger_zenzai_lp =
        p.english_fallback_context_trigger_zenzai_lp;
    eff.english_fallback_context_trigger_gru_lp =
        p.english_fallback_context_trigger_gru_lp;
    eff.english_fallback_promote_margin = p.english_fallback_promote_margin;
    eff.english_fallback_suggest_margin = p.english_fallback_suggest_margin;
    eff.english_fallback_live_promote_margin =
        p.english_fallback_live_promote_margin;
    eff.english_fallback_low_cost_min_word_length =
        p.english_fallback_low_cost_min_word_length;
    eff.english_fallback_user_word_bonus = p.english_fallback_user_word_bonus;
    if (!p.user_english_words.empty()) {
      eff.user_english_words = p.user_english_words;
    }
    eff.enable_instant_mode = p.enable_instant_mode;
    eff.instant_learning_rate = p.instant_learning_rate;
    eff.instant_max_weight_delta = p.instant_max_weight_delta;
    if (!p.zenzai_topic.empty()) eff.zenzai_topic = p.zenzai_topic;
    if (!p.zenzai_style.empty()) eff.zenzai_style = p.zenzai_style;
    if (!p.zenzai_profile.empty()) eff.zenzai_profile = p.zenzai_profile;
    if (!p.zenzai_preference.empty()) eff.zenzai_preference = p.zenzai_preference;
    eff.enable_typo_context_detection = p.enable_typo_context_detection;
    eff.typo_auto_fix_margin = p.typo_auto_fix_margin;
  }

  auto it_custom = root_config.profiles.find(prof);
  if (it_custom != root_config.profiles.end()) {
    const auto& p = it_custom->second;
    eff.gru_score_weight = p.gru_score_weight;
    eff.enable_auto_alpha = p.enable_auto_alpha;
    eff.katakana_multiplier = p.katakana_multiplier;
    eff.hiragana_multiplier = p.hiragana_multiplier;
    eff.hiragana_length_power = p.hiragana_length_power;
    eff.emoji_penalty = p.emoji_penalty;
    eff.alphabet_multiplier = p.alphabet_multiplier;
    eff.user_history_bonus = p.user_history_bonus;
    eff.enable_resegmentation = p.enable_resegmentation;
    eff.resegment_threshold = p.resegment_threshold;
    eff.enable_online_learning = p.enable_online_learning;
    eff.online_learning_mode = p.online_learning_mode;
    eff.online_learning_rate = p.online_learning_rate;
    eff.online_learning_weight_decay = p.online_learning_weight_decay;
    eff.enable_english_fallback = p.enable_english_fallback;
    eff.english_fallback_cost_threshold = p.english_fallback_cost_threshold;
    eff.enable_english_fallback_scoring = p.enable_english_fallback_scoring;
    eff.english_fallback_context_trigger_zenzai_lp =
        p.english_fallback_context_trigger_zenzai_lp;
    eff.english_fallback_context_trigger_gru_lp =
        p.english_fallback_context_trigger_gru_lp;
    eff.english_fallback_promote_margin = p.english_fallback_promote_margin;
    eff.english_fallback_suggest_margin = p.english_fallback_suggest_margin;
    eff.english_fallback_live_promote_margin =
        p.english_fallback_live_promote_margin;
    eff.english_fallback_low_cost_min_word_length =
        p.english_fallback_low_cost_min_word_length;
    eff.english_fallback_user_word_bonus = p.english_fallback_user_word_bonus;
    eff.user_english_words = p.user_english_words;
    eff.enable_instant_mode = p.enable_instant_mode;
    eff.instant_learning_rate = p.instant_learning_rate;
    eff.instant_max_weight_delta = p.instant_max_weight_delta;
    if (!p.neural_engine_mode.empty()) eff.neural_engine_mode = p.neural_engine_mode;
    if (!p.live_conversion_auto_commit_priority.empty()) {
      eff.live_conversion_auto_commit_priority =
          p.live_conversion_auto_commit_priority;
    }
    eff.enable_zenzai_rewriter = p.enable_zenzai_rewriter;
    if (!p.zenzai_model_path.empty()) eff.zenzai_model_path = p.zenzai_model_path;
    if (!p.zenzai_prompt_version.empty()) eff.zenzai_prompt_version = p.zenzai_prompt_version;
    eff.zenzai_profile = p.zenzai_profile;
    eff.zenzai_topic = p.zenzai_topic;
    eff.zenzai_style = p.zenzai_style;
    eff.zenzai_preference = p.zenzai_preference;
    eff.zenzai_live_latency_budget_ms = p.zenzai_live_latency_budget_ms;
    eff.zenzai_live_timeout_ms = p.zenzai_live_timeout_ms;
    eff.zenzai_conversion_timeout_ms = p.zenzai_conversion_timeout_ms;
    eff.zenzai_live_escalation_min_chars = p.zenzai_live_escalation_min_chars;
    eff.zenzai_live_low_confidence_margin = p.zenzai_live_low_confidence_margin;
    eff.zenzai_score_weight = p.zenzai_score_weight;
    eff.enable_zenzai_gru_delta = p.enable_zenzai_gru_delta;
    eff.zenzai_gru_delta_weight = p.zenzai_gru_delta_weight;
    eff.zenzai_max_rerank_candidates = p.zenzai_max_rerank_candidates;
    eff.zenzai_max_beam_candidates = p.zenzai_max_beam_candidates;
    eff.enable_zenzai_generation_fallback = p.enable_zenzai_generation_fallback;
    eff.enable_zenzai_live_generation_fallback =
        p.enable_zenzai_live_generation_fallback;
    eff.zenzai_gen_trigger_log_prob_per_char =
        p.zenzai_gen_trigger_log_prob_per_char;
    eff.zenzai_gen_trigger_viterbi_cost = p.zenzai_gen_trigger_viterbi_cost;
    eff.zenzai_gen_promotion_cost_penalty = p.zenzai_gen_promotion_cost_penalty;
    eff.enable_zenzai_personalization = p.enable_zenzai_personalization;
    eff.zenzai_personalization_scale = p.zenzai_personalization_scale;
    eff.zenzai_personalization_learning_rate =
        p.zenzai_personalization_learning_rate;
    eff.zenzai_instant_boost = p.zenzai_instant_boost;
    eff.enable_typo_correction = p.enable_typo_correction;
    eff.enable_live_typo_correction = p.enable_live_typo_correction;
    eff.enable_typo_context_detection = p.enable_typo_context_detection;
    eff.enable_typo_live_alert = p.enable_typo_live_alert;
    eff.typo_max_edit_distance = p.typo_max_edit_distance;
    eff.typo_edit_cost_weight = p.typo_edit_cost_weight;
    eff.typo_trigger_viterbi_cost = p.typo_trigger_viterbi_cost;
    eff.typo_context_trigger_log_prob_per_char =
        p.typo_context_trigger_log_prob_per_char;
    eff.typo_auto_fix_margin = p.typo_auto_fix_margin;
    eff.typo_alert_margin = p.typo_alert_margin;
    eff.typo_suggest_margin = p.typo_suggest_margin;
    eff.typo_live_budget_ms = p.typo_live_budget_ms;
    eff.typo_max_viterbi_candidates_live = p.typo_max_viterbi_candidates_live;
    eff.typo_max_viterbi_candidates_conv = p.typo_max_viterbi_candidates_conv;
    eff.typo_enable_zenzai_refinement = p.typo_enable_zenzai_refinement;
    eff.typo_keyboard_layout = p.typo_keyboard_layout;
    eff.typo_custom_keyboard_rows = p.typo_custom_keyboard_rows;
    eff.typo_custom_vowel_keys = p.typo_custom_vowel_keys;
    eff.typo_custom_yoon_keys = p.typo_custom_yoon_keys;
  }

  // Ensure explicit environment variable overrides take precedence even over
  // built-in preset defaults when a non-default profile is resolved.
  const std::string resolved_prof = eff.current_profile;
  ApplyEnvOverrides(&eff);
  eff.current_profile = resolved_prof;

  eff.gru_user_model_path = ResolveProfileUserModelFilePath(prof, eff.gru_user_model_path);
  eff.zenzai_user_ngram_path = ResolveProfileZenzaiNgramFilePath(prof, eff.zenzai_user_ngram_path);
  return eff;
}

std::string GruConfigManager::ResolveActiveProfileForContext(
    const GruPenaltyConfig& root_config,
    const commands::Context* context) {
  if (root_config.enable_window_profile_memory) {
    const std::string window_id = GetCurrentWindowId(context);
    if (!window_id.empty()) {
      const std::string win_prof = GetWindowProfileOverride(window_id);
      if (!win_prof.empty() &&
          IsProfileAvailableForConfig(root_config, win_prof)) {
        return win_prof;
      }
    }
  }
  std::string prof = SanitizeProfileName(root_config.current_profile);
  if (root_config.enable_app_profile_switching) {
    const std::string app_name = GetCurrentApplicationName(context);
    if (!app_name.empty()) {
      const std::string target_profile =
          DetectProfileFromApplication(app_name, root_config);
      if (!target_profile.empty()) {
        prof = SanitizeProfileName(target_profile);
      }
    }
  }
  if (prof.empty() || root_config.deleted_profiles.count(prof) > 0) {
    return "default";
  }
  return prof;
}

void GruConfigManager::SetInstantModeEnabled(GruPenaltyConfig* config,
                                             absl::string_view active_profile,
                                             bool enabled) {
  if (config == nullptr) return;
  const std::string prof = SanitizeProfileName(active_profile);
  if (prof.empty() || prof == "default" ||
      config->deleted_profiles.count(prof) > 0) {
    config->enable_instant_mode = enabled;
    return;
  }
  auto it = config->profiles.find(prof);
  if (it == config->profiles.end()) {
    GruPenaltyConfig eff = GetEffectiveProfileConfig(*config, prof);
    eff.current_profile = prof;
    eff.profiles.clear();
    eff.deleted_profiles.clear();
    it = config->profiles.emplace(prof, std::move(eff)).first;
  }
  it->second.enable_instant_mode = enabled;
}

std::string GruConfigManager::DetectProfileFromApplication(
    const std::string& app_name,
    const GruPenaltyConfig& config) {
  if (!config.enable_app_profile_switching || app_name.empty()) {
    return "";
  }
  std::string lower_app = absl::AsciiStrToLower(app_name);
  std::vector<absl::string_view> pairs =
      absl::StrSplit(config.app_profile_map, ',', absl::SkipEmpty());
  for (auto pair : pairs) {
    std::pair<absl::string_view, absl::string_view> kv =
        absl::StrSplit(pair, absl::MaxSplits(':', 1));
    absl::string_view key = absl::StripAsciiWhitespace(kv.first);
    absl::string_view val = absl::StripAsciiWhitespace(kv.second);
    if (!key.empty() && !val.empty()) {
      const std::string prof = SanitizeProfileName(val);
      if (config.deleted_profiles.count(prof) > 0) {
        continue;
      }
      std::string lower_key = absl::AsciiStrToLower(key);
      if (lower_app.find(lower_key) != std::string::npos) {
        return prof;
      }
    }
  }
  return "";
}

bool GruConfigManager::IsCompositorOrProxyAppName(absl::string_view name) {
  std::string lower =
      absl::AsciiStrToLower(absl::StripAsciiWhitespace(name));
  return lower == "gnome-shell" || lower == "kwin_wayland" ||
         lower == "mutter" || lower == "weston" || lower == "xwayland" ||
         lower == "ibus-portal" || lower == "xdg-desktop-portal" ||
         lower == "xdg-desktop-portal-gnome" ||
         lower == "xdg-desktop-portal-gtk";
}

std::string GruConfigManager::GetCurrentApplicationName(
    const commands::Context* context) {
  auto is_usable_app = [](absl::string_view candidate) {
    absl::string_view trimmed = absl::StripAsciiWhitespace(candidate);
    return !trimmed.empty() && !IsCompositorOrProxyAppName(trimmed);
  };
  if (context != nullptr) {
    if (context->has_application_name() &&
        is_usable_app(context->application_name())) {
      return context->application_name();
    }
    for (const auto& feat : context->experimental_features()) {
      if (absl::StartsWith(feat, "app:")) {
        absl::string_view cand = absl::string_view(feat).substr(4);
        if (is_usable_app(cand)) {
          return std::string(cand);
        }
      }
    }
  }
  if (const char* env_app = getenv("MOZENZ_APP_NAME")) {
    if (is_usable_app(env_app)) {
      return env_app;
    }
  }
  if (const char* mozc_app = getenv("MOZC_CURRENT_APP")) {
    if (is_usable_app(mozc_app)) {
      return mozc_app;
    }
  }
  return "";
}

std::string GruConfigManager::GetCurrentWindowId(
    const commands::Context* context) {
  if (context == nullptr) {
    return "";
  }
  if (context->has_window_id() && !context->window_id().empty()) {
    return std::string(absl::StripAsciiWhitespace(context->window_id()));
  }
  for (const auto& feat : context->experimental_features()) {
    if (absl::StartsWith(feat, "win:")) {
      return std::string(
          absl::StripAsciiWhitespace(absl::string_view(feat).substr(4)));
    }
  }
  return "";
}

std::string GruConfigManager::GetWindowProfileOverride(
    absl::string_view window_id) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(window_id);
  if (trimmed.empty()) {
    return "";
  }
  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  auto it = store.entries.find(trimmed);
  if (it == store.entries.end()) {
    return "";
  }
  store.lru_order.splice(store.lru_order.begin(), store.lru_order,
                         it->second.second);
  return it->second.first;
}

void GruConfigManager::SetWindowProfileOverride(
    absl::string_view window_id,
    absl::string_view profile_name) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(window_id);
  if (trimmed.empty()) {
    return;
  }
  const std::string sanitized_prof = SanitizeProfileName(profile_name);

  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  auto it = store.entries.find(trimmed);
  if (it != store.entries.end()) {
    it->second.first = sanitized_prof;
    store.lru_order.splice(store.lru_order.begin(), store.lru_order,
                           it->second.second);
    return;
  }
  while (store.entries.size() >= kMaxWindowProfileEntries &&
         !store.lru_order.empty()) {
    const std::string victim = store.lru_order.back();
    store.lru_order.pop_back();
    store.entries.erase(victim);
  }
  std::string key(trimmed);
  store.lru_order.push_front(key);
  store.entries.emplace(std::move(key),
                        std::make_pair(sanitized_prof, store.lru_order.begin()));
}

bool GruConfigManager::ClearWindowProfileOverride(absl::string_view window_id) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(window_id);
  if (trimmed.empty()) {
    return false;
  }
  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  auto it = store.entries.find(trimmed);
  if (it == store.entries.end()) {
    return false;
  }
  store.lru_order.erase(it->second.second);
  store.entries.erase(it);
  return true;
}

void GruConfigManager::ClearWindowProfileOverridesByPrefix(
    absl::string_view prefix) {
  if (prefix.empty()) {
    return;
  }
  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  for (auto it = store.entries.begin(); it != store.entries.end();) {
    if (absl::StartsWith(it->first, prefix)) {
      store.lru_order.erase(it->second.second);
      store.entries.erase(it++);
    } else {
      ++it;
    }
  }
}

void GruConfigManager::ClearAllWindowProfileOverrides() {
  auto& store = GetWindowProfileStoreState();
  absl::MutexLock lock(store.mutex);
  store.entries.clear();
  store.lru_order.clear();
}

void GruConfigManager::ProcessContextNotifications(
    const commands::Context* context) {
  if (context == nullptr) {
    return;
  }
  constexpr absl::string_view kCloseWinPrefix = "close_window:";
  for (const auto& feat : context->experimental_features()) {
    if (absl::StartsWith(feat, kCloseWinPrefix)) {
      ClearWindowProfileOverride(
          absl::string_view(feat).substr(kCloseWinPrefix.size()));
    }
  }
}

namespace {

bool StripCommandPrefix(absl::string_view candidate_value,
                        absl::string_view command_prefix,
                        absl::string_view* remainder) {
  constexpr absl::string_view kBrandPrefix = "Mozenz: ";
  if (absl::StartsWith(candidate_value, kBrandPrefix)) {
    const absl::string_view after_brand =
        candidate_value.substr(kBrandPrefix.size());
    if (absl::StartsWith(after_brand, command_prefix)) {
      if (remainder != nullptr) {
        *remainder = after_brand.substr(command_prefix.size());
      }
      return true;
    }
  }
  return false;
}

}  // namespace

InlineCommandResult GruConfigManager::ExecuteInlineCommandCandidate(
    absl::string_view candidate_value,
    const commands::Context* context,
    const std::string& explicit_config_path,
    GruPenaltyConfig* out_root_config) {
  InlineCommandResult result;
  const std::string config_path =
      explicit_config_path.empty()
          ? ResolveConfigFilePath("", /*allow_in_test=*/true)
          : explicit_config_path;

  absl::string_view rest;
  if (StripCommandPrefix(candidate_value, "プロファイル切替 [", &rest) &&
      absl::EndsWith(rest, "]")) {
    const std::string new_profile =
        SanitizeProfileName(rest.substr(0, rest.size() - 1));
    GruPenaltyConfig root_config = LoadConfig(config_path);
    const std::string window_id = GetCurrentWindowId(context);
    if (root_config.enable_window_profile_memory && !window_id.empty()) {
      SetWindowProfileOverride(window_id, new_profile);
      result.handled = true;
      result.config_saved = false;
      result.active_profile = new_profile;
    } else {
      root_config.current_profile = new_profile;
      result.config_saved = SaveConfig(root_config, config_path);
      if (result.config_saved) {
        InvalidateConfigCache();
      }
      result.handled = true;
      result.active_profile = new_profile;
    }
    if (out_root_config != nullptr) {
      *out_root_config = root_config;
    }
    return result;
  }

  if (candidate_value == kWindowProfileResetCommand) {
    GruPenaltyConfig root_config = LoadConfig(config_path);
    const std::string window_id = GetCurrentWindowId(context);
    if (!window_id.empty()) {
      ClearWindowProfileOverride(window_id);
    }
    result.handled = true;
    result.config_saved = false;
    result.active_profile =
        ResolveActiveProfileForContext(root_config, context);
    if (out_root_config != nullptr) {
      *out_root_config = root_config;
    }
    return result;
  }

  if (StripCommandPrefix(candidate_value, "現在のアプリ (", &rest)) {
    constexpr absl::string_view kMiddle = ") を [";
    constexpr absl::string_view kSuffix = "] に登録";
    const size_t app_end = rest.find(kMiddle);
    if (app_end != std::string::npos) {
      const std::string app_name(rest.substr(0, app_end));
      const size_t prof_start = app_end + kMiddle.size();
      const size_t prof_end = rest.find(kSuffix, prof_start);
      if (prof_end != std::string::npos) {
        const std::string target_profile = SanitizeProfileName(
            rest.substr(prof_start, prof_end - prof_start));
        GruPenaltyConfig root_config = LoadConfig(config_path);
        AddOrUpdateAppProfileMapping(&root_config, app_name, target_profile);
        root_config.enable_app_profile_switching = true;
        const std::string window_id = GetCurrentWindowId(context);
        if (!window_id.empty()) {
          ClearWindowProfileOverride(window_id);
        }
        result.config_saved = SaveConfig(root_config, config_path);
        if (result.config_saved) {
          InvalidateConfigCache();
        }
        result.handled = true;
        result.active_profile = target_profile;
        if (out_root_config != nullptr) {
          *out_root_config = root_config;
        }
        return result;
      }
    }
  }

  if (StripCommandPrefix(candidate_value, "インスタント速習モード ", &rest) &&
      (rest == "ON" || rest == "OFF")) {
    const bool enable = (rest == "ON");
    GruPenaltyConfig root_config = LoadConfig(config_path);
    const std::string active_prof =
        ResolveActiveProfileForContext(root_config, context);
    SetInstantModeEnabled(&root_config, active_prof, enable);
    result.config_saved = SaveConfig(root_config, config_path);
    if (result.config_saved) {
      InvalidateConfigCache();
    }
    result.handled = true;
    result.active_profile = active_prof;
    if (out_root_config != nullptr) {
      *out_root_config = root_config;
    }
    return result;
  }

  if (StripCommandPrefix(candidate_value, "エンジン切替 [", &rest) &&
      absl::EndsWith(rest, "]")) {
    const std::string mode_str =
        absl::AsciiStrToLower(rest.substr(0, rest.size() - 1));
    if (mode_str == "auto" || mode_str == "zenzai" || mode_str == "gru") {
      GruPenaltyConfig root_config = LoadConfig(config_path);
      root_config.neural_engine_mode = mode_str;
      const std::string active_prof =
          ResolveActiveProfileForContext(root_config, context);
      if (auto it = root_config.profiles.find(active_prof);
          it != root_config.profiles.end()) {
        it->second.neural_engine_mode = mode_str;
      }
      result.config_saved = SaveConfig(root_config, config_path);
      if (result.config_saved) {
        InvalidateConfigCache();
      }
      result.handled = true;
      result.active_profile = active_prof;
      if (out_root_config != nullptr) {
        *out_root_config = root_config;
      }
      return result;
    }
  }

  return result;
}

void GruConfigManager::AddOrUpdateAppProfileMapping(
    GruPenaltyConfig* config,
    absl::string_view app_name,
    absl::string_view profile_name) {
  if (config == nullptr || app_name.empty() || profile_name.empty()) {
    return;
  }
  std::string clean_app;
  clean_app.reserve(app_name.size());
  for (char c : absl::StripAsciiWhitespace(app_name)) {
    if (c != ',' && c != ':' && c != '\r' && c != '\n') {
      clean_app.push_back(c);
    }
  }
  if (clean_app.empty()) {
    return;
  }
  const std::string sanitized_prof = SanitizeProfileName(profile_name);
  std::string lower_app = absl::AsciiStrToLower(clean_app);
  std::vector<absl::string_view> pairs =
      absl::StrSplit(config->app_profile_map, ',', absl::SkipEmpty());
  std::vector<std::string> updated_pairs;
  bool found = false;
  for (auto pair : pairs) {
    std::pair<absl::string_view, absl::string_view> kv =
        absl::StrSplit(pair, absl::MaxSplits(':', 1));
    absl::string_view key = absl::StripAsciiWhitespace(kv.first);
    absl::string_view val = absl::StripAsciiWhitespace(kv.second);
    if (!key.empty()) {
      if (absl::AsciiStrToLower(key) == lower_app) {
        updated_pairs.push_back(absl::StrCat(key, ":", sanitized_prof));
        found = true;
      } else if (!val.empty()) {
        updated_pairs.push_back(absl::StrCat(key, ":", val));
      }
    }
  }
  if (!found) {
    updated_pairs.push_back(absl::StrCat(clean_app, ":", sanitized_prof));
  }
  config->app_profile_map = absl::StrJoin(updated_pairs, ",");
  config->enable_app_profile_switching = true;
}

int64_t GruConfigManager::GetFileMtime(const std::string& path) {
  if (!PathExists(path)) {
    return 0;
  }
  std::error_code ec;
  const auto ftime = std::filesystem::last_write_time(path, ec);
  if (ec) {
    return 0;
  }
  return ftime.time_since_epoch().count();
}

std::string GruConfigManager::FormatConfigIni(const GruPenaltyConfig& config) {
  const std::string base_ini = absl::StrFormat(
      "# ==============================================================================\n"
      "# Mozenz 言語モデル リライター 設定ファイル\n"
      "# ==============================================================================\n"
      "# このファイルの設定値を変更・保存すると、Fcitx5 や Mozenz の再起動なしで\n"
      "# 次の日本語変換から自動的に反映されます（ホットリロードおよびGUI設定画面と双方向同期）。\n"
      "# ==============================================================================\n"
      "\n"
      "# 【GRU ニューラル言語モデルリライターの有効化】 (初期値: true)\n"
      "# - true: 有効, false: 無効（標準の Mozc と同じ変換挙動）\n"
      "enable_gru_rewriter = %s\n"
      "\n"
      "# 【リアルタイム・ライブ変換の有効化】 (初期値: true)\n"
      "# - 入力と同時にインラインで漢字かな交じり文へ自動変換します。\n"
      "# - true: 有効, false: 無効（スペースキーで変換）\n"
      "enable_live_conversion = %s\n"
      "\n"
      "# 【通常変換時（スペースキー等）の文節区切り「/」表示】 (初期値: false)\n"
      "# - true: 変換中のプリエディットに文節区切り「/」を表示, false: 非表示\n"
      "show_segment_separator_in_conversion = %s\n"
      "\n"
      "# 【ライブ変換時の文節区切り「/」表示】 (初期値: false)\n"
      "# - true: ライブ変換中のプリエディットに文節区切り「/」を表示, false: 非表示\n"
      "show_segment_separator_in_live_conversion = %s\n"
      "\n"
      "# 【ライブ変換時の前文節固定（計算量抑制）の有効化】 (初期値: true)\n"
      "# - 指定文字数以上になった際に前半分程度の文節を固定（変換停止）し、計算量を抑制します。\n"
      "# - Zenzai 有効時（auto / zenzai）は文節固定時に Zenzai 検証を行い、不一致箇所をハイライト表示します。\n"
      "# - true: 有効（固定文節とアクティブ文節の境界に「／」を表示）, false: 無効（自動確定ON時は自動有効）\n"
      "enable_live_conversion_prefix_freezing = %s\n"
      "\n"
      "# 【ライブ変換時の自動確定（段階的確定）の有効化】 (初期値: false)\n"
      "# - 前文節が固定された後、次のライブ変換更新タイミング（次のキー入力）で自動確定します。\n"
      "# - 直前の固定時検証で不一致・警告があった場合は確定を一時停止し、ハイライト表示します。\n"
      "# - true: 有効, false: 無効（Enterキーを押すまでPreedit内に保持）\n"
      "enable_live_conversion_auto_commit = %s\n"
      "\n"
      "# 【ライブ変換 前文節固定・自動確定前 Zenzai 検証時の優先方針】 (初期値: gru)\n"
      "# - gru: 原文（GRU/Mozc変換）を保持し、Zenzai と食い違う文節をハイライトで注意喚起\n"
      "# - zenzai: 不一致文節を Zenzai の提案で置換（必要に応じ再分割・最小マージ）し、変更箇所をハイライト表示\n"
      "live_conversion_auto_commit_priority = %s\n"
      "\n"
      "# 【Shift一時英数入力後の即座日本語復帰の有効化】 (初期値: true)\n"
      "# - Shift+大文字入力後にShiftを離した入力（小文字・記号・スペース等）で即座に元の日本語モードへ戻します。\n"
      "# - true: 有効（Mozenz標準）, false: 無効（従来のMozc互換挙動）\n"
      "enable_shift_immediate_japanese_return = %s\n"
      "\n"
      "# 【ライブ変換の文節固定・自動確定トリガー文字数閾値】 (初期値: 24)\n"
      "# - 確定平仮名キーの文字数がこの値以上になった際に前文節を固定します。\n"
      "live_conversion_length_threshold = %d\n"
      "\n"
      "# 【ライブ変換で除外する直近の平仮名文字数】 (初期値: 0)\n"
      "# - 入力途中の末尾アルファベットに加え、直近指定文字数の平仮名をライブ変換の対象から除外（遅延変換）します。\n"
      "# - 0: アルファベットのみ除外（従来通り）, 1以上: 直近N文字の平仮名も除外\n"
      "live_conversion_excluded_hiragana_characters = %d\n"
      "\n"
      "# 【ベース言語モデルファイル (grumodel.bin) のパス】 (初期値: 空欄 = 標準パスを自動検出)\n"
      "gru_model_path = %s\n"
      "\n"
      "# 【文字インデックス辞書 (chardata.bin) のパス】 (初期値: 空欄 = 標準パスを自動検出)\n"
      "gru_chardata_path = %s\n"
      "\n"
      "# 【学習済みユーザーモデル (grumodel_user.bin) の保存先パス】 (初期値: 空欄 = 標準パスを自動検出)\n"
      "gru_user_model_path = %s\n"
      "\n"
      "# 【GRU スコア重み係数 (Alpha)】 (初期値: 800.0)\n"
      "# - Viterbi コストと GRU 対数尤度スコアを結合する重み係数です。\n"
      "gru_score_weight = %.1f\n"
      "\n"
      "# 【GRU スコア重み (Alpha) 自動調整の有効化】 (初期値: true)\n"
      "# - 確定フィードバックから基準 α を学習し、文脈・確信度に応じて文節ごとに動的微調整します。\n"
      "enable_auto_alpha = %s\n"
      "\n"
      "# 【変換候補の説明欄へのニューラルスコア表示】 (初期値: false)\n"
      "# - true: 候補リストにスコア内訳 (GRU:... / ZENZ:...) を表示, false: 非表示\n"
      "show_gru_score = %s\n"
      "\n"
      "# 【カタカナのみの候補に対するスコア乗数】 (初期値: 1.3)\n"
      "# - GRU の対数尤度スコア（負値）に乗算されます。\n"
      "# - 1.0 = 補正なし（素の言語モデルスコア）\n"
      "# - 1.0 より大きい値（例: 1.3, 1.5）: コストが増加し、カタカナ候補が抑制されます。\n"
      "#   確信度が高いカタカナ語（例:「ラーメン」）は抑制が小さく、不自然なカタカナ候補は強く抑制されます。\n"
      "# - 1.0 より小さい値（例: 0.8）: コストが減少し、カタカナ候補が優先（ブースト）されます。\n"
      "katakana_multiplier = %.2f\n"
      "\n"
      "# 【平仮名のみの候補に対するスコア乗数】 (初期値: 1.1)\n"
      "# - 漢字変換できる語で、ひらがなのまま確定するのを防ぎたい場合に有効です。\n"
      "# - 1.0 = 補正なし\n"
      "# - 1.0 より大きい値（例: 1.1, 1.3）: 平仮名候補が抑制されます。\n"
      "# - 1文字の助詞（「は」「が」「を」等）は自動的にペナルティ0倍（補正なし）となります。\n"
      "# - 2文字以上の語には、文字数に応じたスケーリングが適用されます。\n"
      "hiragana_multiplier = %.2f\n"
      "\n"
      "# 【平仮名ペナルティの文字数スケーリング指数】 (初期値: 1.0)\n"
      "# - 文字数 L に応じて倍率をスケーリングする指数 p です。\n"
      "# - 式: effective_multiplier = 1.0 + (hiragana_multiplier - 1.0) * (L - 1)^p\n"
      "# - 1.0: 文字数に比例して線形に増加（2文字: 1.10, 3文字: 1.20, 4文字: 1.30, 6文字: 1.50）\n"
      "# - 1.5 や 2.0: 長い平仮名ほど加速度的にペナルティを強化（4文字以上をより確実に漢字化）\n"
      "# - 0.0: 文字数によらず一律 hiragana_multiplier を適用\n"
      "hiragana_length_power = %.2f\n"
      "\n"
      "# 【絵文字候補に対するペナルティ】 (初期値: 15000.0)\n"
      "# - 文脈予測で絵文字が上位に割り込んでくるのを防ぐための固定加算コストです。\n"
      "emoji_penalty = %.1f\n"
      "\n"
      "# 【英数字・数値候補に対するスコア乗数】 (初期値: 2.0)\n"
      "# - 「とうきょう」に「TOKYO」や「Tokyo」、「に」に「2」「２」が誤って第1候補に昇格するのを防ぎます。\n"
      "# - 英字を含む候補および数字のみの表記（「2」「２」「1,000」「3.14」等）に対し、負の対数尤度スコアを乗算（2.0 = コスト実質2倍加算）します。\n"
      "alphabet_multiplier = %.2f\n"
      "\n"
      "# 【ユーザー文節履歴 (USER_SEGMENT_HISTORY_REWRITER) に対するスコアボーナス】 (初期値: 1800.0)\n"
      "# - 履歴候補の結合コストから、登場回数に応じてスケーリングした値を減算して優遇します（1回=0.50x, 2回=0.67x, 4回=0.83x, 8回以上=1.00x）。\n"
      "# - 0 にすると履歴ボーナスなし（純粋なニューラル・Viterbi スコア順）になります。\n"
      "user_history_bonus = %.1f\n"
      "\n"
      "# 【文節区切り再編成（Resegmentation）の有効化】 (初期値: true)\n"
      "# - GRU 言語モデルの文全体スコアを用いて、より自然な文節区切り位置へ自動変更します。\n"
      "# - true: 有効, false: 無効（従来の Viterbi による固定区切りを使用）\n"
      "enable_resegmentation = %s\n"
      "\n"
      "# 【文節区切りを変更するための最小コスト改善閾値】 (初期値: 400.0)\n"
      "# - 別の文節区切りパターンのスコアが、デフォルトの区切りよりこの値以上改善した場合のみ区切りを変更します。\n"
      "# - 値を小さくする（例: 300）と積極的に区切りを変更し、大きくする（例: 1000）と慎重になります。\n"
      "resegment_threshold = %.1f\n"
      "\n"
      "# 【入力履歴を用いたオンライン継続学習の有効化】 (初期値: true)\n"
      "# - 変換確定時の文字列・文脈を用いて、GRU 言語モデルをリアルタイムに微調整します。\n"
      "enable_online_learning = %s\n"
      "\n"
      "# 【オンライン学習の更新対象モード】 (初期値: output_only)\n"
      "# - output_only: 出力層（w_out / b_out）のみを更新（高速・忘却が起きにくく安定）\n"
      "# - full: Embedding・GRUセル・出力層の全パラメータをBPTTで更新（高い文脈適応力）\n"
      "online_learning_mode = %s\n"
      "\n"
      "# 【オンライン学習の学習率】 (初期値: 0.10)\n"
      "# - output_only モードでは 0.02〜0.10、full モードでは 0.01〜0.05 程度を推奨します。\n"
      "online_learning_rate = %.5f\n"
      "\n"
      "# 【ベースモデルへのL2アンカー正則化係数】 (初期値: 0.001)\n"
      "# - 元の言語モデル（grumodel.bin）から重みが過度に乖離して一般的な日本語を忘却するのを防ぎます。\n"
      "online_learning_weight_decay = %.5f\n"
      "\n"
      "# 【学習済みユーザーモデルの自動保存間隔（確定回数）】 (初期値: 5)\n"
      "# - 指定した確定回数ごと、およびフォーカス移動時（Sync）に grumodel_user.bin へ保存します。\n"
      "online_learning_save_interval = %d\n"
      "\n"
      "# 【高コスト英単語自動フォールバックの有効化】 (初期値: true)\n"
      "# - 通常変換でコストがしきい値を超えたセグメントに対し、英単語の自動検出を行います。\n"
      "enable_english_fallback = %s\n"
      "\n"
      "# 【英単語フォールバックを発動するコストしきい値】 (初期値: 15000.0)\n"
      "english_fallback_cost_threshold = %.1f\n"
      "\n"
      "# 【英単語フォールバック対象の最小単語長】 (初期値: 3)\n"
      "# - 2文字以下の短単語（in, to 等）による誤爆を防ぎます。\n"
      "english_fallback_min_word_length = %d\n"
      "\n"
      "# 【ライブ変換時の英単語自動フォールバックの有効化】 (初期値: true)\n"
      "enable_live_conversion_english_fallback = %s\n"
      "\n"
      "# 【Zenzai/GRUスコアによる英単語フォールバック判定の有効化】 (初期値: true)\n"
      "# - 曖昧な英語フォールバックの誤爆抑制と低コストかな英単語の文脈救済を行います。\n"
      "enable_english_fallback_scoring = %s\n"
      "\n"
      "# 【低コストかな英単語救済のZenzai文脈トリガー (文字あたり対数確率)】 (初期値: -0.85)\n"
      "english_fallback_context_trigger_zenzai_lp = %.2f\n"
      "\n"
      "# 【低コストかな英単語救済のGRU文脈トリガー (文字あたり対数確率)】 (初期値: -4.50)\n"
      "english_fallback_context_trigger_gru_lp = %.2f\n"
      "\n"
      "# 【通常変換・Zenzai検証での英単語Top-1昇格スコア余裕】 (初期値: 2.50)\n"
      "english_fallback_promote_margin = %.2f\n"
      "\n"
      "# 【通常変換での英単語Top-2候補提示スコア余裕】 (初期値: 0.50)\n"
      "english_fallback_suggest_margin = %.2f\n"
      "\n"
      "# 【ライブ変換毎打鍵(GRU)での低コスト英単語Top-1昇格スコア余裕】 (初期値: 4.50)\n"
      "english_fallback_live_promote_margin = %.2f\n"
      "\n"
      "# 【低コストかな英単語救済の最小単語長】 (初期値: 4)\n"
      "english_fallback_low_cost_min_word_length = %d\n"
      "\n"
      "# 【ユーザー追加英単語に対するスコアボーナス】 (初期値: 3.00)\n"
      "english_fallback_user_word_bonus = %.2f\n"
      "\n"
      "# 【ユーザー追加英単語リスト】 (カンマ区切り)\n"
      "# - 英語フォールバック対象として追加登録する英単語（例: kubernetes, terraform, rebase）\n"
      "user_english_words = %s\n"
      "\n"
      "# 【変換正確率統計の記録の有効化】 (初期値: true)\n"
      "# - ライブ変換およびスペースキー変換の正確率を記録して統計ファイルに保存します。\n"
      "enable_conversion_stats = %s\n"
      "\n"
      "# 【変換正確率統計ファイル (JSON) の保存先パス】 (空欄で ~/.config/mozenz/conversion_stats.json)\n"
      "conversion_stats_path = %s\n"
      "\n"
      "# 【確定ごとの詳細履歴ログ (TSV) の記録の有効化】 (初期値: false)\n"
      "# - 有効にすると、確定ごとの詳細を conversion_history.tsv に追記します。\n"
      "enable_conversion_history_log = %s\n"
      "\n"
      "# 【現在有効なプロファイル名】 (初期値: default)\n"
      "# - default, business, coding, casual, creative, instant などから指定\n"
      "current_profile = %s\n"
      "\n"
      "# 【アプリケーション別プロファイル自動切り替えの有効化】 (初期値: true)\n"
      "enable_app_profile_switching = %s\n"
      "\n"
      "# 【ウィンドウごとのプロファイル記憶の有効化】 (初期値: true)\n"
      "enable_window_profile_memory = %s\n"
      "\n"
      "# 【アプリケーション名とプロファイルの紐付け定義】 (app_name:profile_name)\n"
      "app_profile_map = %s\n"
      "\n"
      "# 【モードインジケータへのプロファイル名表示】 (初期値: true)\n"
      "show_profile_in_mode_indicator = %s\n"
      "\n"
      "# 【インスタント速習モードの有効化】 (初期値: false)\n"
      "# - 1回の確定で対象単語を極限まで高速学習し、次回入力時の最上位候補へ昇格させます。\n"
      "enable_instant_mode = %s\n"
      "\n"
      "# 【インスタントモード時の学習率】 (初期値: 0.80)\n"
      "instant_learning_rate = %.5f\n"
      "\n"
      "# 【インスタントモード時の1確定あたりの最大重み変化量】 (初期値: 2.0)\n"
      "instant_max_weight_delta = %.2f\n",
      config.enable_gru_rewriter ? "true" : "false",
      config.enable_live_conversion ? "true" : "false",
      config.show_segment_separator_in_conversion ? "true" : "false",
      config.show_segment_separator_in_live_conversion ? "true" : "false",
      config.enable_live_conversion_prefix_freezing ? "true" : "false",
      config.enable_live_conversion_auto_commit ? "true" : "false",
      (config.live_conversion_auto_commit_priority == "zenzai" ||
       config.live_conversion_auto_commit_priority == "zenz")
          ? "zenzai"
          : "gru",
      config.enable_shift_immediate_japanese_return ? "true" : "false",
      config.live_conversion_length_threshold,
      config.live_conversion_excluded_hiragana_characters,
      SanitizeIniSingleLine(config.gru_model_path),
      SanitizeIniSingleLine(config.gru_chardata_path),
      SanitizeIniSingleLine(config.gru_user_model_path),
      config.gru_score_weight,
      config.enable_auto_alpha ? "true" : "false",
      config.show_gru_score ? "true" : "false",
      config.katakana_multiplier,
      config.hiragana_multiplier,
      config.hiragana_length_power,
      config.emoji_penalty,
      config.alphabet_multiplier,
      config.user_history_bonus,
      config.enable_resegmentation ? "true" : "false",
      config.resegment_threshold,
      config.enable_online_learning ? "true" : "false",
      SanitizeIniSingleLine(config.online_learning_mode),
      config.online_learning_rate,
      config.online_learning_weight_decay,
      config.online_learning_save_interval,
      config.enable_english_fallback ? "true" : "false",
      config.english_fallback_cost_threshold,
      config.english_fallback_min_word_length,
      config.enable_live_conversion_english_fallback ? "true" : "false",
      config.enable_english_fallback_scoring ? "true" : "false",
      config.english_fallback_context_trigger_zenzai_lp,
      config.english_fallback_context_trigger_gru_lp,
      config.english_fallback_promote_margin,
      config.english_fallback_suggest_margin,
      config.english_fallback_live_promote_margin,
      config.english_fallback_low_cost_min_word_length,
      config.english_fallback_user_word_bonus,
      SanitizeIniSingleLine(absl::StrJoin(config.user_english_words, ", ")),
      config.enable_conversion_stats ? "true" : "false",
      SanitizeIniSingleLine(config.conversion_stats_path),
      config.enable_conversion_history_log ? "true" : "false",
      config.current_profile.empty() ? "default"
                                     : SanitizeProfileName(config.current_profile),
      config.enable_app_profile_switching ? "true" : "false",
      config.enable_window_profile_memory ? "true" : "false",
      SanitizeIniSingleLine(config.app_profile_map),
      config.show_profile_in_mode_indicator ? "true" : "false",
      config.enable_instant_mode ? "true" : "false",
      config.instant_learning_rate,
      config.instant_max_weight_delta);

  const std::string zenzai_ini = absl::StrFormat(
      "\n"
      "# ==============================================================================\n"
      "# Zenzai ニューラル変換 & ハイブリッド自動切替 (GRU + Zenzai)\n"
      "# ==============================================================================\n"
      "\n"
      "# 【ニューラルエンジン動作モード】 (初期値: auto)\n"
      "# - auto: ライブ変換は高速なGRU（自動確定直前のみZenzai検証）、通常変換はZenzai優先\n"
      "# - zenzai: Live（再ランキング）/ 通常変換とも常に Zenzai（自動確定前検証あり）\n"
      "# - gru: 常に GRU を使用\n"
      "neural_engine_mode = %s\n"
      "\n"
      "# 【Zenzai リライターの有効化】 (初期値: true)\n"
      "enable_zenzai_rewriter = %s\n"
      "\n"
      "# 【Zenzai GGUF モデルファイルのパス】 (初期値: 空欄 = zenz-v3.2-small-Q5_K_M.gguf を自動検出)\n"
      "zenzai_model_path = %s\n"
      "\n"
      "# 【Zenzai プロンプト形式バージョン】 (初期値: v3)\n"
      "zenzai_prompt_version = %s\n"
      "\n"
      "# 【Zenzai プロファイル/トピック/スタイル/嗜好制御トークン】\n"
      "zenzai_profile = %s\n"
      "zenzai_topic = %s\n"
      "zenzai_style = %s\n"
      "zenzai_preference = %s\n"
      "\n"
      "# 【Zenzai 左右コンテキスト最大文字数】\n"
      "zenzai_max_left_context_chars = %d\n"
      "zenzai_max_right_context_chars = %d\n"
      "\n"
      "# 【Zenzai 推論スレッド数 / GPUオフロード層数】 (0=自動, -1=OS標準自動)\n"
      "zenzai_threads = %d\n"
      "zenzai_gpu_layers = %d\n"
      "\n"
      "# 【Zenzai タイムアウト (ms) & レガシー自動昇格設定（互換維持用）】\n"
      "# - zenzai_live_timeout_ms: neural_engine_mode = zenzai 時のライブ入力推論打切り時間 (ms)\n"
      "# - zenzai_conversion_timeout_ms: 通常変換および自動確定直前 Zenzai 検証の推論打切り時間 (ms)\n"
      "# - zenzai_live_latency_budget_ms / zenzai_live_escalation_min_chars / zenzai_live_low_confidence_margin:\n"
      "#   旧 auto モードライブ昇格用の互換設定（現在の通常動作では未使用）\n"
      "zenzai_live_latency_budget_ms = %d\n"
      "zenzai_live_timeout_ms = %d\n"
      "zenzai_conversion_timeout_ms = %d\n"
      "zenzai_live_escalation_min_chars = %d\n"
      "zenzai_live_low_confidence_margin = %.1f\n"
      "\n"
      "# 【Zenzai 候補リランキング & GRU 学習差分 (Δ_GRU) 融合設定】\n"
      "zenzai_score_weight = %.1f\n"
      "enable_zenzai_gru_delta = %s\n"
      "zenzai_gru_delta_weight = %.1f\n"
      "zenzai_max_rerank_candidates = %d\n"
      "zenzai_max_beam_candidates = %d\n"
      "\n"
      "# 【Zenzai 未知語・条件付き生成フォールバック】\n"
      "enable_zenzai_generation_fallback = %s\n"
      "enable_zenzai_live_generation_fallback = %s\n"
      "zenzai_gen_trigger_log_prob_per_char = %.2f\n"
      "zenzai_gen_trigger_viterbi_cost = %d\n"
      "zenzai_gen_promotion_cost_penalty = %.1f\n"
      "\n"
      "# 【Zenzai 個人 N-gram パーソナライズ学習】\n"
      "enable_zenzai_personalization = %s\n"
      "zenzai_personalization_scale = %.2f\n"
      "zenzai_personalization_learning_rate = %.2f\n"
      "zenzai_instant_boost = %.2f\n"
      "zenzai_user_ngram_path = %s\n"
      "\n"
      "# 【ローマ字打鍵ミス検知・修正設定】\n"
      "enable_typo_correction = %s\n"
      "enable_live_typo_correction = %s\n"
      "enable_typo_context_detection = %s\n"
      "enable_typo_live_alert = %s\n"
      "typo_max_edit_distance = %d\n"
      "typo_edit_cost_weight = %.1f\n"
      "typo_trigger_viterbi_cost = %d\n"
      "typo_context_trigger_log_prob_per_char = %.2f\n"
      "typo_auto_fix_margin = %.1f\n"
      "typo_alert_margin = %.1f\n"
      "typo_suggest_margin = %.1f\n"
      "typo_live_budget_ms = %d\n"
      "typo_max_viterbi_candidates_live = %d\n"
      "typo_max_viterbi_candidates_conv = %d\n"
      "typo_enable_zenzai_refinement = %s\n"
      "typo_keyboard_layout = %s\n"
      "typo_custom_keyboard_rows = %s\n"
      "typo_custom_vowel_keys = %s\n"
      "typo_custom_yoon_keys = %s\n",
      config.neural_engine_mode.empty()
          ? std::string("auto")
          : SanitizeIniSingleLine(config.neural_engine_mode),
      config.enable_zenzai_rewriter ? "true" : "false",
      SanitizeIniSingleLine(config.zenzai_model_path),
      config.zenzai_prompt_version.empty()
          ? std::string("v3")
          : SanitizeIniSingleLine(config.zenzai_prompt_version),
      SanitizeIniSingleLine(config.zenzai_profile),
      SanitizeIniSingleLine(config.zenzai_topic),
      SanitizeIniSingleLine(config.zenzai_style),
      SanitizeIniSingleLine(config.zenzai_preference),
      config.zenzai_max_left_context_chars,
      config.zenzai_max_right_context_chars,
      config.zenzai_threads,
      config.zenzai_gpu_layers,
      config.zenzai_live_latency_budget_ms,
      config.zenzai_live_timeout_ms,
      config.zenzai_conversion_timeout_ms,
      config.zenzai_live_escalation_min_chars,
      config.zenzai_live_low_confidence_margin,
      config.zenzai_score_weight,
      config.enable_zenzai_gru_delta ? "true" : "false",
      config.zenzai_gru_delta_weight,
      config.zenzai_max_rerank_candidates,
      config.zenzai_max_beam_candidates,
      config.enable_zenzai_generation_fallback ? "true" : "false",
      config.enable_zenzai_live_generation_fallback ? "true" : "false",
      config.zenzai_gen_trigger_log_prob_per_char,
      config.zenzai_gen_trigger_viterbi_cost,
      config.zenzai_gen_promotion_cost_penalty,
      config.enable_zenzai_personalization ? "true" : "false",
      config.zenzai_personalization_scale,
      config.zenzai_personalization_learning_rate,
      config.zenzai_instant_boost,
      SanitizeIniSingleLine(config.zenzai_user_ngram_path),
      config.enable_typo_correction ? "true" : "false",
      config.enable_live_typo_correction ? "true" : "false",
      config.enable_typo_context_detection ? "true" : "false",
      config.enable_typo_live_alert ? "true" : "false",
      config.typo_max_edit_distance,
      config.typo_edit_cost_weight,
      config.typo_trigger_viterbi_cost,
      config.typo_context_trigger_log_prob_per_char,
      config.typo_auto_fix_margin,
      config.typo_alert_margin,
      config.typo_suggest_margin,
      config.typo_live_budget_ms,
      config.typo_max_viterbi_candidates_live,
      config.typo_max_viterbi_candidates_conv,
      config.typo_enable_zenzai_refinement ? "true" : "false",
      config.typo_keyboard_layout.empty()
          ? std::string("qwerty")
          : SanitizeIniSingleLine(config.typo_keyboard_layout),
      SanitizeIniKeyboardRows(config.typo_custom_keyboard_rows),
      SanitizeIniSingleLine(config.typo_custom_vowel_keys),
      SanitizeIniSingleLine(config.typo_custom_yoon_keys));

  const auto builtin_defaults = GetBuiltinDefaultProfiles(config);
  std::map<std::string, GruPenaltyConfig> effective_profiles;
  for (const auto& kv : builtin_defaults) {
    if (config.deleted_profiles.count(kv.first) == 0) {
      effective_profiles[kv.first] = kv.second;
    }
  }
  for (const auto& kv : config.profiles) {
    if (kv.first != "default" && config.deleted_profiles.count(kv.first) == 0) {
      effective_profiles[kv.first] = kv.second;
    }
  }

  std::string result = base_ini + zenzai_ini;
  if (!config.deleted_profiles.empty()) {
    result += absl::StrFormat(
        "\n# 【削除された組み込みプロファイル一覧】\n"
        "deleted_profiles = %s\n",
        absl::StrJoin(config.deleted_profiles, ","));
  }
  result +=
      "\n# ==============================================================================\n"
      "# プロファイル別オーバーライド設定\n"
      "# ==============================================================================\n"
      "# 指定したプロファイルが選択された際、上記の全体デフォルトから変更したい項目のみ記述します。\n"
      "# 記述されていない項目は全体デフォルト値が自動的に引き継がれます。\n";

  for (const auto& kv : effective_profiles) {
    const std::string& name = kv.first;
    const GruPenaltyConfig& p = kv.second;
    if (name == "default") continue;

    // For built-in presets, ParseConfigFileInternal seeds the section from
    // builtin_defaults[name] rather than root `config`. Emit a key whenever it
    // differs from either root (for readability) or the built-in baseline (so
    // clearing/matching root does not revert to the preset default on reload).
    const auto it_builtin_base = builtin_defaults.find(name);
    const GruPenaltyConfig& baseline =
        (it_builtin_base != builtin_defaults.end()) ? it_builtin_base->second
                                                    : config;
    auto should_emit = [](const auto& pv, const auto& cv, const auto& bv) {
      return pv != cv || pv != bv;
    };

    result += absl::StrFormat("\n[profile.%s]\n", name);
    if (should_emit(p.gru_score_weight, config.gru_score_weight,
                    baseline.gru_score_weight)) {
      result += absl::StrFormat("gru_score_weight = %.1f\n", p.gru_score_weight);
    }
    if (should_emit(p.enable_auto_alpha, config.enable_auto_alpha,
                    baseline.enable_auto_alpha)) {
      result += absl::StrFormat("enable_auto_alpha = %s\n",
                                p.enable_auto_alpha ? "true" : "false");
    }
    if (should_emit(p.katakana_multiplier, config.katakana_multiplier,
                    baseline.katakana_multiplier)) {
      result += absl::StrFormat("katakana_multiplier = %.2f\n", p.katakana_multiplier);
    }
    if (should_emit(p.hiragana_multiplier, config.hiragana_multiplier,
                    baseline.hiragana_multiplier)) {
      result += absl::StrFormat("hiragana_multiplier = %.2f\n", p.hiragana_multiplier);
    }
    if (should_emit(p.hiragana_length_power, config.hiragana_length_power,
                    baseline.hiragana_length_power)) {
      result += absl::StrFormat("hiragana_length_power = %.2f\n", p.hiragana_length_power);
    }
    if (should_emit(p.emoji_penalty, config.emoji_penalty,
                    baseline.emoji_penalty)) {
      result += absl::StrFormat("emoji_penalty = %.1f\n", p.emoji_penalty);
    }
    if (should_emit(p.alphabet_multiplier, config.alphabet_multiplier,
                    baseline.alphabet_multiplier)) {
      result += absl::StrFormat("alphabet_multiplier = %.2f\n", p.alphabet_multiplier);
    }
    if (should_emit(p.user_history_bonus, config.user_history_bonus,
                    baseline.user_history_bonus)) {
      result += absl::StrFormat("user_history_bonus = %.1f\n", p.user_history_bonus);
    }
    if (should_emit(p.enable_resegmentation, config.enable_resegmentation,
                    baseline.enable_resegmentation)) {
      result += absl::StrFormat("enable_resegmentation = %s\n",
                                p.enable_resegmentation ? "true" : "false");
    }
    if (should_emit(p.resegment_threshold, config.resegment_threshold,
                    baseline.resegment_threshold)) {
      result += absl::StrFormat("resegment_threshold = %.1f\n", p.resegment_threshold);
    }
    if (should_emit(p.enable_online_learning, config.enable_online_learning,
                    baseline.enable_online_learning)) {
      result += absl::StrFormat("enable_online_learning = %s\n",
                                p.enable_online_learning ? "true" : "false");
    }
    if (should_emit(p.online_learning_mode, config.online_learning_mode,
                    baseline.online_learning_mode)) {
      result += absl::StrFormat("online_learning_mode = %s\n",
                                p.online_learning_mode);
    }
    if (should_emit(p.online_learning_rate, config.online_learning_rate,
                    baseline.online_learning_rate)) {
      result += absl::StrFormat("online_learning_rate = %.5f\n", p.online_learning_rate);
    }
    if (should_emit(p.online_learning_weight_decay,
                    config.online_learning_weight_decay,
                    baseline.online_learning_weight_decay)) {
      result += absl::StrFormat("online_learning_weight_decay = %.5f\n", p.online_learning_weight_decay);
    }
    if (should_emit(p.enable_english_fallback, config.enable_english_fallback,
                    baseline.enable_english_fallback)) {
      result += absl::StrFormat("enable_english_fallback = %s\n",
                                p.enable_english_fallback ? "true" : "false");
    }
    if (should_emit(p.english_fallback_cost_threshold,
                    config.english_fallback_cost_threshold,
                    baseline.english_fallback_cost_threshold)) {
      result += absl::StrFormat("english_fallback_cost_threshold = %.1f\n", p.english_fallback_cost_threshold);
    }
    if (should_emit(p.enable_english_fallback_scoring,
                    config.enable_english_fallback_scoring,
                    baseline.enable_english_fallback_scoring)) {
      result += absl::StrFormat("enable_english_fallback_scoring = %s\n",
                                p.enable_english_fallback_scoring ? "true" : "false");
    }
    if (should_emit(p.english_fallback_context_trigger_zenzai_lp,
                    config.english_fallback_context_trigger_zenzai_lp,
                    baseline.english_fallback_context_trigger_zenzai_lp)) {
      result += absl::StrFormat("english_fallback_context_trigger_zenzai_lp = %.2f\n",
                                p.english_fallback_context_trigger_zenzai_lp);
    }
    if (should_emit(p.english_fallback_context_trigger_gru_lp,
                    config.english_fallback_context_trigger_gru_lp,
                    baseline.english_fallback_context_trigger_gru_lp)) {
      result += absl::StrFormat("english_fallback_context_trigger_gru_lp = %.2f\n",
                                p.english_fallback_context_trigger_gru_lp);
    }
    if (should_emit(p.english_fallback_promote_margin,
                    config.english_fallback_promote_margin,
                    baseline.english_fallback_promote_margin)) {
      result += absl::StrFormat("english_fallback_promote_margin = %.2f\n",
                                p.english_fallback_promote_margin);
    }
    if (should_emit(p.english_fallback_suggest_margin,
                    config.english_fallback_suggest_margin,
                    baseline.english_fallback_suggest_margin)) {
      result += absl::StrFormat("english_fallback_suggest_margin = %.2f\n",
                                p.english_fallback_suggest_margin);
    }
    if (should_emit(p.english_fallback_live_promote_margin,
                    config.english_fallback_live_promote_margin,
                    baseline.english_fallback_live_promote_margin)) {
      result += absl::StrFormat("english_fallback_live_promote_margin = %.2f\n",
                                p.english_fallback_live_promote_margin);
    }
    if (should_emit(p.english_fallback_low_cost_min_word_length,
                    config.english_fallback_low_cost_min_word_length,
                    baseline.english_fallback_low_cost_min_word_length)) {
      result += absl::StrFormat("english_fallback_low_cost_min_word_length = %d\n",
                                p.english_fallback_low_cost_min_word_length);
    }
    if (should_emit(p.english_fallback_user_word_bonus,
                    config.english_fallback_user_word_bonus,
                    baseline.english_fallback_user_word_bonus)) {
      result += absl::StrFormat("english_fallback_user_word_bonus = %.2f\n",
                                p.english_fallback_user_word_bonus);
    }
    if (should_emit(p.user_english_words, config.user_english_words,
                    baseline.user_english_words)) {
      result += absl::StrFormat("user_english_words = %s\n",
                                absl::StrJoin(p.user_english_words, ", "));
    }
    if (should_emit(p.enable_instant_mode, config.enable_instant_mode,
                    baseline.enable_instant_mode)) {
      result += absl::StrFormat("enable_instant_mode = %s\n", p.enable_instant_mode ? "true" : "false");
    }
    if (should_emit(p.instant_learning_rate, config.instant_learning_rate,
                    baseline.instant_learning_rate)) {
      result += absl::StrFormat("instant_learning_rate = %.5f\n", p.instant_learning_rate);
    }
    if (should_emit(p.instant_max_weight_delta,
                    config.instant_max_weight_delta,
                    baseline.instant_max_weight_delta)) {
      result += absl::StrFormat("instant_max_weight_delta = %.2f\n", p.instant_max_weight_delta);
    }
    if (should_emit(p.neural_engine_mode, config.neural_engine_mode,
                    baseline.neural_engine_mode)) {
      result += absl::StrFormat("neural_engine_mode = %s\n",
                                SanitizeIniSingleLine(p.neural_engine_mode));
    }
    if (should_emit(p.live_conversion_auto_commit_priority,
                    config.live_conversion_auto_commit_priority,
                    baseline.live_conversion_auto_commit_priority)) {
      result += absl::StrFormat(
          "live_conversion_auto_commit_priority = %s\n",
          SanitizeIniSingleLine(p.live_conversion_auto_commit_priority));
    }
    if (should_emit(p.enable_zenzai_rewriter, config.enable_zenzai_rewriter,
                    baseline.enable_zenzai_rewriter)) {
      result += absl::StrFormat("enable_zenzai_rewriter = %s\n",
                                p.enable_zenzai_rewriter ? "true" : "false");
    }
    if (should_emit(p.zenzai_model_path, config.zenzai_model_path,
                    baseline.zenzai_model_path)) {
      result += absl::StrFormat("zenzai_model_path = %s\n",
                                SanitizeIniSingleLine(p.zenzai_model_path));
    }
    if (should_emit(p.zenzai_prompt_version, config.zenzai_prompt_version,
                    baseline.zenzai_prompt_version)) {
      result += absl::StrFormat("zenzai_prompt_version = %s\n",
                                SanitizeIniSingleLine(p.zenzai_prompt_version));
    }
    if (should_emit(p.zenzai_profile, config.zenzai_profile,
                    baseline.zenzai_profile)) {
      result += absl::StrFormat("zenzai_profile = %s\n",
                                SanitizeIniSingleLine(p.zenzai_profile));
    }
    if (should_emit(p.zenzai_topic, config.zenzai_topic,
                    baseline.zenzai_topic)) {
      result += absl::StrFormat("zenzai_topic = %s\n",
                                SanitizeIniSingleLine(p.zenzai_topic));
    }
    if (should_emit(p.zenzai_style, config.zenzai_style,
                    baseline.zenzai_style)) {
      result += absl::StrFormat("zenzai_style = %s\n",
                                SanitizeIniSingleLine(p.zenzai_style));
    }
    if (should_emit(p.zenzai_preference, config.zenzai_preference,
                    baseline.zenzai_preference)) {
      result += absl::StrFormat("zenzai_preference = %s\n",
                                SanitizeIniSingleLine(p.zenzai_preference));
    }
    if (should_emit(p.zenzai_live_latency_budget_ms,
                    config.zenzai_live_latency_budget_ms,
                    baseline.zenzai_live_latency_budget_ms)) {
      result += absl::StrFormat("zenzai_live_latency_budget_ms = %d\n",
                                p.zenzai_live_latency_budget_ms);
    }
    if (should_emit(p.zenzai_live_timeout_ms, config.zenzai_live_timeout_ms,
                    baseline.zenzai_live_timeout_ms)) {
      result += absl::StrFormat("zenzai_live_timeout_ms = %d\n",
                                p.zenzai_live_timeout_ms);
    }
    if (should_emit(p.zenzai_conversion_timeout_ms,
                    config.zenzai_conversion_timeout_ms,
                    baseline.zenzai_conversion_timeout_ms)) {
      result += absl::StrFormat("zenzai_conversion_timeout_ms = %d\n",
                                p.zenzai_conversion_timeout_ms);
    }
    if (should_emit(p.zenzai_live_escalation_min_chars,
                    config.zenzai_live_escalation_min_chars,
                    baseline.zenzai_live_escalation_min_chars)) {
      result += absl::StrFormat("zenzai_live_escalation_min_chars = %d\n",
                                p.zenzai_live_escalation_min_chars);
    }
    if (should_emit(p.zenzai_live_low_confidence_margin,
                    config.zenzai_live_low_confidence_margin,
                    baseline.zenzai_live_low_confidence_margin)) {
      result += absl::StrFormat("zenzai_live_low_confidence_margin = %.1f\n",
                                p.zenzai_live_low_confidence_margin);
    }
    if (should_emit(p.zenzai_score_weight, config.zenzai_score_weight,
                    baseline.zenzai_score_weight)) {
      result += absl::StrFormat("zenzai_score_weight = %.1f\n", p.zenzai_score_weight);
    }
    if (should_emit(p.enable_zenzai_gru_delta, config.enable_zenzai_gru_delta,
                    baseline.enable_zenzai_gru_delta)) {
      result += absl::StrFormat("enable_zenzai_gru_delta = %s\n",
                                p.enable_zenzai_gru_delta ? "true" : "false");
    }
    if (should_emit(p.zenzai_gru_delta_weight, config.zenzai_gru_delta_weight,
                    baseline.zenzai_gru_delta_weight)) {
      result += absl::StrFormat("zenzai_gru_delta_weight = %.1f\n",
                                p.zenzai_gru_delta_weight);
    }
    if (should_emit(p.zenzai_max_rerank_candidates,
                    config.zenzai_max_rerank_candidates,
                    baseline.zenzai_max_rerank_candidates)) {
      result += absl::StrFormat("zenzai_max_rerank_candidates = %d\n",
                                p.zenzai_max_rerank_candidates);
    }
    if (should_emit(p.zenzai_max_beam_candidates,
                    config.zenzai_max_beam_candidates,
                    baseline.zenzai_max_beam_candidates)) {
      result += absl::StrFormat("zenzai_max_beam_candidates = %d\n",
                                p.zenzai_max_beam_candidates);
    }
    if (should_emit(p.enable_zenzai_generation_fallback,
                    config.enable_zenzai_generation_fallback,
                    baseline.enable_zenzai_generation_fallback)) {
      result += absl::StrFormat(
          "enable_zenzai_generation_fallback = %s\n",
          p.enable_zenzai_generation_fallback ? "true" : "false");
    }
    if (should_emit(p.enable_zenzai_live_generation_fallback,
                    config.enable_zenzai_live_generation_fallback,
                    baseline.enable_zenzai_live_generation_fallback)) {
      result += absl::StrFormat(
          "enable_zenzai_live_generation_fallback = %s\n",
          p.enable_zenzai_live_generation_fallback ? "true" : "false");
    }
    if (should_emit(p.zenzai_gen_trigger_log_prob_per_char,
                    config.zenzai_gen_trigger_log_prob_per_char,
                    baseline.zenzai_gen_trigger_log_prob_per_char)) {
      result += absl::StrFormat("zenzai_gen_trigger_log_prob_per_char = %.2f\n",
                                p.zenzai_gen_trigger_log_prob_per_char);
    }
    if (should_emit(p.zenzai_gen_trigger_viterbi_cost,
                    config.zenzai_gen_trigger_viterbi_cost,
                    baseline.zenzai_gen_trigger_viterbi_cost)) {
      result += absl::StrFormat("zenzai_gen_trigger_viterbi_cost = %d\n",
                                p.zenzai_gen_trigger_viterbi_cost);
    }
    if (should_emit(p.zenzai_gen_promotion_cost_penalty,
                    config.zenzai_gen_promotion_cost_penalty,
                    baseline.zenzai_gen_promotion_cost_penalty)) {
      result += absl::StrFormat("zenzai_gen_promotion_cost_penalty = %.1f\n",
                                p.zenzai_gen_promotion_cost_penalty);
    }
    if (should_emit(p.enable_zenzai_personalization,
                    config.enable_zenzai_personalization,
                    baseline.enable_zenzai_personalization)) {
      result += absl::StrFormat("enable_zenzai_personalization = %s\n",
                                p.enable_zenzai_personalization ? "true" : "false");
    }
    if (should_emit(p.zenzai_personalization_scale,
                    config.zenzai_personalization_scale,
                    baseline.zenzai_personalization_scale)) {
      result += absl::StrFormat("zenzai_personalization_scale = %.2f\n",
                                p.zenzai_personalization_scale);
    }
    if (should_emit(p.zenzai_personalization_learning_rate,
                    config.zenzai_personalization_learning_rate,
                    baseline.zenzai_personalization_learning_rate)) {
      result += absl::StrFormat("zenzai_personalization_learning_rate = %.2f\n",
                                p.zenzai_personalization_learning_rate);
    }
    if (should_emit(p.zenzai_instant_boost, config.zenzai_instant_boost,
                    baseline.zenzai_instant_boost)) {
      result += absl::StrFormat("zenzai_instant_boost = %.2f\n",
                                p.zenzai_instant_boost);
    }
    if (should_emit(p.enable_typo_correction, config.enable_typo_correction,
                    baseline.enable_typo_correction)) {
      result += absl::StrFormat("enable_typo_correction = %s\n",
                                p.enable_typo_correction ? "true" : "false");
    }
    if (should_emit(p.enable_live_typo_correction,
                    config.enable_live_typo_correction,
                    baseline.enable_live_typo_correction)) {
      result += absl::StrFormat(
          "enable_live_typo_correction = %s\n",
          p.enable_live_typo_correction ? "true" : "false");
    }
    if (should_emit(p.enable_typo_context_detection,
                    config.enable_typo_context_detection,
                    baseline.enable_typo_context_detection)) {
      result += absl::StrFormat(
          "enable_typo_context_detection = %s\n",
          p.enable_typo_context_detection ? "true" : "false");
    }
    if (should_emit(p.enable_typo_live_alert, config.enable_typo_live_alert,
                    baseline.enable_typo_live_alert)) {
      result += absl::StrFormat("enable_typo_live_alert = %s\n",
                                p.enable_typo_live_alert ? "true" : "false");
    }
    if (should_emit(p.typo_max_edit_distance, config.typo_max_edit_distance,
                    baseline.typo_max_edit_distance)) {
      result += absl::StrFormat("typo_max_edit_distance = %d\n",
                                p.typo_max_edit_distance);
    }
    if (should_emit(p.typo_edit_cost_weight, config.typo_edit_cost_weight,
                    baseline.typo_edit_cost_weight)) {
      result += absl::StrFormat("typo_edit_cost_weight = %.1f\n",
                                p.typo_edit_cost_weight);
    }
    if (should_emit(p.typo_trigger_viterbi_cost,
                    config.typo_trigger_viterbi_cost,
                    baseline.typo_trigger_viterbi_cost)) {
      result += absl::StrFormat("typo_trigger_viterbi_cost = %d\n",
                                p.typo_trigger_viterbi_cost);
    }
    if (should_emit(p.typo_context_trigger_log_prob_per_char,
                    config.typo_context_trigger_log_prob_per_char,
                    baseline.typo_context_trigger_log_prob_per_char)) {
      result += absl::StrFormat("typo_context_trigger_log_prob_per_char = %.2f\n",
                                p.typo_context_trigger_log_prob_per_char);
    }
    if (should_emit(p.typo_auto_fix_margin, config.typo_auto_fix_margin,
                    baseline.typo_auto_fix_margin)) {
      result += absl::StrFormat("typo_auto_fix_margin = %.1f\n",
                                p.typo_auto_fix_margin);
    }
    if (should_emit(p.typo_alert_margin, config.typo_alert_margin,
                    baseline.typo_alert_margin)) {
      result += absl::StrFormat("typo_alert_margin = %.1f\n",
                                p.typo_alert_margin);
    }
    if (should_emit(p.typo_suggest_margin, config.typo_suggest_margin,
                    baseline.typo_suggest_margin)) {
      result += absl::StrFormat("typo_suggest_margin = %.1f\n",
                                p.typo_suggest_margin);
    }
    if (should_emit(p.typo_live_budget_ms, config.typo_live_budget_ms,
                    baseline.typo_live_budget_ms)) {
      result += absl::StrFormat("typo_live_budget_ms = %d\n",
                                p.typo_live_budget_ms);
    }
    if (should_emit(p.typo_max_viterbi_candidates_live,
                    config.typo_max_viterbi_candidates_live,
                    baseline.typo_max_viterbi_candidates_live)) {
      result += absl::StrFormat("typo_max_viterbi_candidates_live = %d\n",
                                p.typo_max_viterbi_candidates_live);
    }
    if (should_emit(p.typo_max_viterbi_candidates_conv,
                    config.typo_max_viterbi_candidates_conv,
                    baseline.typo_max_viterbi_candidates_conv)) {
      result += absl::StrFormat("typo_max_viterbi_candidates_conv = %d\n",
                                p.typo_max_viterbi_candidates_conv);
    }
    if (should_emit(p.typo_enable_zenzai_refinement,
                    config.typo_enable_zenzai_refinement,
                    baseline.typo_enable_zenzai_refinement)) {
      result += absl::StrFormat(
          "typo_enable_zenzai_refinement = %s\n",
          p.typo_enable_zenzai_refinement ? "true" : "false");
    }
    if (should_emit(p.typo_keyboard_layout, config.typo_keyboard_layout,
                    baseline.typo_keyboard_layout)) {
      result += absl::StrFormat("typo_keyboard_layout = %s\n",
                                SanitizeIniSingleLine(p.typo_keyboard_layout));
    }
    if (should_emit(p.typo_custom_keyboard_rows,
                    config.typo_custom_keyboard_rows,
                    baseline.typo_custom_keyboard_rows)) {
      result += absl::StrFormat(
          "typo_custom_keyboard_rows = %s\n",
          SanitizeIniKeyboardRows(p.typo_custom_keyboard_rows));
    }
    if (should_emit(p.typo_custom_vowel_keys, config.typo_custom_vowel_keys,
                    baseline.typo_custom_vowel_keys)) {
      result += absl::StrFormat(
          "typo_custom_vowel_keys = %s\n",
          SanitizeIniSingleLine(p.typo_custom_vowel_keys));
    }
    if (should_emit(p.typo_custom_yoon_keys, config.typo_custom_yoon_keys,
                    baseline.typo_custom_yoon_keys)) {
      result += absl::StrFormat(
          "typo_custom_yoon_keys = %s\n",
          SanitizeIniSingleLine(p.typo_custom_yoon_keys));
    }
  }

  return result;
}

void GruConfigManager::EnsureConfigFileExists(const std::string& path) {
  if (path.empty()) return;

  absl::MutexLock file_lock(GetConfigFileMutex());
  if (!PathExists(path)) {
    WriteFileAtomicallyLocked(path, FormatConfigIni(GruPenaltyConfig()));
    return;
  }

  std::ifstream ifs(path);
  if (!ifs.is_open()) return;
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  ifs.close();

  const bool has_legacy_keys =
      (content.find("katakana_penalty") != std::string::npos ||
       content.find("hiragana_penalty") != std::string::npos);

  if (has_legacy_keys) {
    std::error_code ec;
    std::filesystem::copy_file(
        path, path + ".bak",
        std::filesystem::copy_options::overwrite_existing, ec);

    const GruPenaltyConfig migrated = ParseConfigFile(path, GruPenaltyConfig());
    if (WriteFileAtomicallyLocked(path, FormatConfigIni(migrated))) {
      LOG(INFO) << "GruConfigManager: Upgraded legacy config file to new format: " << path;
    }
    return;
  }

  if (IsInTestEnvironment()) {
    return;
  }

  std::string append_content;
  if (content.find("enable_gru_rewriter") == std::string::npos) {
    append_content +=
        "\n# 【GRU ニューラル言語モデルリライターの有効化】 (初期値: true)\n"
        "enable_gru_rewriter = true\n";
  }
  if (content.find("enable_live_conversion") == std::string::npos) {
    append_content +=
        "\n# 【リアルタイム・ライブ変換の有効化】 (初期値: true)\n"
        "enable_live_conversion = true\n";
  }
  if (content.find("show_segment_separator_in_conversion") == std::string::npos) {
    append_content +=
        "\n# 【通常変換時（スペースキー等）の文節区切り「/」表示】 (初期値: false)\n"
        "show_segment_separator_in_conversion = false\n";
  }
  if (content.find("show_segment_separator_in_live_conversion") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換時の文節区切り「/」表示】 (初期値: false)\n"
        "show_segment_separator_in_live_conversion = false\n";
  }
  if (content.find("enable_live_conversion_prefix_freezing") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換時の前文節固定（計算量抑制）の有効化】 (初期値: true)\n"
        "enable_live_conversion_prefix_freezing = true\n";
  }
  if (content.find("enable_live_conversion_auto_commit") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換時の自動確定（段階的確定）の有効化】 (初期値: false)\n"
        "enable_live_conversion_auto_commit = false\n";
  }
  if (content.find("live_conversion_auto_commit_priority") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換 前文節固定・自動確定前 Zenzai 検証時の優先方針】 (初期値: gru)\n"
        "live_conversion_auto_commit_priority = gru\n";
  }
  if (content.find("enable_shift_immediate_japanese_return") == std::string::npos) {
    append_content +=
        "\n# 【Shift一時英数入力後の即座日本語復帰の有効化】 (初期値: true)\n"
        "enable_shift_immediate_japanese_return = true\n";
  }
  if (content.find("live_conversion_length_threshold") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換の文節固定・自動確定トリガー文字数閾値】 (初期値: 24)\n"
        "live_conversion_length_threshold = 24\n";
  }
  if (content.find("live_conversion_excluded_hiragana_characters") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換で除外する直近の平仮名文字数】 (初期値: 0)\n"
        "live_conversion_excluded_hiragana_characters = 0\n";
  }
  if (content.find("gru_model_path") == std::string::npos) {
    append_content +=
        "\n# 【ベース言語モデルファイル (grumodel.bin) のパス】 (空欄 = 標準パス)\n"
        "gru_model_path = \n";
  }
  if (content.find("gru_chardata_path") == std::string::npos) {
    append_content +=
        "\n# 【文字インデックス辞書 (chardata.bin) のパス】 (空欄 = 標準パス)\n"
        "gru_chardata_path = \n";
  }
  if (content.find("gru_user_model_path") == std::string::npos) {
    append_content +=
        "\n# 【学習済みユーザーモデル (grumodel_user.bin) の保存先パス】 (空欄 = 標準パス)\n"
        "gru_user_model_path = \n";
  }
  if (content.find("gru_score_weight") == std::string::npos) {
    append_content +=
        "\n# 【GRU スコア重み係数 (Alpha)】 (初期値: 800.0)\n"
        "gru_score_weight = 800.0\n";
  }
  if (content.find("enable_auto_alpha") == std::string::npos) {
    append_content +=
        "\n# 【GRU スコア重み (Alpha) 自動調整の有効化】 (初期値: true)\n"
        "enable_auto_alpha = true\n";
  }
  if (content.find("show_gru_score") == std::string::npos) {
    append_content +=
        "\n# 【変換候補の説明欄へのニューラルスコア表示】 (初期値: false)\n"
        "show_gru_score = false\n";
  }
  if (content.find("katakana_multiplier") == std::string::npos) {
    append_content +=
        "\n# 【カタカナのみの候補に対するスコア乗数】 (初期値: 1.3)\n"
        "katakana_multiplier = 1.30\n";
  }
  if (content.find("hiragana_multiplier") == std::string::npos) {
    append_content +=
        "\n# 【平仮名のみの候補に対するスコア乗数】 (初期値: 1.1)\n"
        "hiragana_multiplier = 1.10\n";
  }
  if (content.find("hiragana_length_power") == std::string::npos) {
    append_content +=
        "\n# 【平仮名ペナルティの文字数スケーリング指数】 (初期値: 1.0)\n"
        "hiragana_length_power = 1.0\n";
  }
  if (content.find("emoji_penalty") == std::string::npos) {
    append_content +=
        "\n# 【絵文字候補に対するペナルティ】 (初期値: 15000.0)\n"
        "emoji_penalty = 15000.0\n";
  }
  if (content.find("alphabet_multiplier") == std::string::npos) {
    append_content +=
        "\n# 【英数字・数値候補に対するスコア乗数】 (初期値: 2.0)\n"
        "alphabet_multiplier = 2.0\n";
  }
  if (content.find("user_history_bonus") == std::string::npos) {
    append_content +=
        "\n# 【ユーザー文節履歴に対するスコアボーナス】 (初期値: 1800.0)\n"
        "user_history_bonus = 1800.0\n";
  }
  if (content.find("enable_resegmentation") == std::string::npos) {
    append_content +=
        "\n# 【文節区切り再編成（Resegmentation）の有効化】 (初期値: true)\n"
        "enable_resegmentation = true\n";
  }
  if (content.find("resegment_threshold") == std::string::npos) {
    append_content +=
        "\n# 【文節区切りを変更するための最小コスト改善閾値】 (初期値: 400.0)\n"
        "resegment_threshold = 400.0\n";
  }
  if (content.find("enable_online_learning") == std::string::npos) {
    append_content +=
        "\n# 【入力履歴を用いたオンライン継続学習の有効化】 (初期値: true)\n"
        "enable_online_learning = true\n";
  }
  if (content.find("online_learning_mode") == std::string::npos) {
    append_content +=
        "\n# 【オンライン学習の更新対象モード】 (初期値: output_only)\n"
        "online_learning_mode = output_only\n";
  }
  if (content.find("online_learning_rate") == std::string::npos) {
    append_content +=
        "\n# 【オンライン学習の学習率】 (初期値: 0.10)\n"
        "online_learning_rate = 0.10\n";
  }
  if (content.find("online_learning_weight_decay") == std::string::npos) {
    append_content +=
        "\n# 【ベースモデルへのL2アンカー正則化係数】 (初期値: 0.001)\n"
        "online_learning_weight_decay = 0.001\n";
  }
  if (content.find("online_learning_save_interval") == std::string::npos) {
    append_content +=
        "\n# 【学習済みユーザーモデルの自動保存間隔（確定回数）】 (初期値: 5)\n"
        "online_learning_save_interval = 5\n";
  }
  if (content.find("enable_english_fallback") == std::string::npos) {
    append_content +=
        "\n# 【高コスト英単語自動フォールバックの有効化】 (初期値: true)\n"
        "enable_english_fallback = true\n";
  }
  if (content.find("english_fallback_cost_threshold") == std::string::npos) {
    append_content +=
        "\n# 【英単語フォールバックを発動するコストしきい値】 (初期値: 15000.0)\n"
        "english_fallback_cost_threshold = 15000.0\n";
  }
  if (content.find("english_fallback_min_word_length") == std::string::npos) {
    append_content +=
        "\n# 【英単語フォールバック対象の最小単語長】 (初期値: 3)\n"
        "english_fallback_min_word_length = 3\n";
  }
  if (content.find("enable_live_conversion_english_fallback") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換時の英単語自動フォールバックの有効化】 (初期値: true)\n"
        "enable_live_conversion_english_fallback = true\n";
  }
  if (content.find("enable_english_fallback_scoring") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai/GRUスコアによる英単語フォールバック判定の有効化】 (初期値: true)\n"
        "enable_english_fallback_scoring = true\n";
  }
  if (content.find("english_fallback_context_trigger_zenzai_lp") == std::string::npos) {
    append_content +=
        "\n# 【低コストかな英単語救済のZenzai文脈トリガー (文字あたり対数確率)】 (初期値: -0.85)\n"
        "english_fallback_context_trigger_zenzai_lp = -0.85\n";
  }
  if (content.find("english_fallback_context_trigger_gru_lp") == std::string::npos) {
    append_content +=
        "\n# 【低コストかな英単語救済のGRU文脈トリガー (文字あたり対数確率)】 (初期値: -4.50)\n"
        "english_fallback_context_trigger_gru_lp = -4.50\n";
  }
  if (content.find("english_fallback_promote_margin") == std::string::npos) {
    append_content +=
        "\n# 【通常変換・Zenzai検証での英単語Top-1昇格スコア余裕】 (初期値: 2.50)\n"
        "english_fallback_promote_margin = 2.50\n";
  }
  if (content.find("english_fallback_suggest_margin") == std::string::npos) {
    append_content +=
        "\n# 【通常変換での英単語Top-2候補提示スコア余裕】 (初期値: 0.50)\n"
        "english_fallback_suggest_margin = 0.50\n";
  }
  if (content.find("english_fallback_live_promote_margin") == std::string::npos) {
    append_content +=
        "\n# 【ライブ変換毎打鍵(GRU)での低コスト英単語Top-1昇格スコア余裕】 (初期値: 4.50)\n"
        "english_fallback_live_promote_margin = 4.50\n";
  }
  if (content.find("english_fallback_low_cost_min_word_length") == std::string::npos) {
    append_content +=
        "\n# 【低コストかな英単語救済の最小単語長】 (初期値: 4)\n"
        "english_fallback_low_cost_min_word_length = 4\n";
  }
  if (content.find("english_fallback_user_word_bonus") == std::string::npos) {
    append_content +=
        "\n# 【ユーザー追加英単語に対するスコアボーナス】 (初期値: 3.00)\n"
        "english_fallback_user_word_bonus = 3.00\n";
  }
  if (content.find("user_english_words") == std::string::npos) {
    append_content +=
        "\n# 【ユーザー追加英単語リスト】 (カンマ区切り)\n"
        "# - 英語フォールバック対象として追加登録する英単語（例: kubernetes, terraform, rebase）\n"
        "user_english_words = \n";
  }
  if (content.find("enable_conversion_stats") == std::string::npos) {
    append_content +=
        "\n# 【変換正確率統計の記録の有効化】 (初期値: true)\n"
        "enable_conversion_stats = true\n";
  }
  if (content.find("conversion_stats_path") == std::string::npos) {
    append_content +=
        "\n# 【変換正確率統計ファイル (JSON) の保存先パス】 (空欄で ~/.config/mozenz/conversion_stats.json)\n"
        "conversion_stats_path = \n";
  }
  if (content.find("enable_conversion_history_log") == std::string::npos) {
    append_content +=
        "\n# 【確定ごとの詳細履歴ログ (TSV) の記録の有効化】 (初期値: false)\n"
        "enable_conversion_history_log = false\n";
  }
  if (content.find("current_profile") == std::string::npos) {
    append_content +=
        "\n# 【現在有効なプロファイル名】 (初期値: default)\n"
        "# - default, business, coding, casual, creative, instant などから指定\n"
        "current_profile = default\n";
  }
  if (content.find("enable_app_profile_switching") == std::string::npos) {
    append_content +=
        "\n# 【アプリケーション別プロファイル自動切り替えの有効化】 (初期値: true)\n"
        "enable_app_profile_switching = true\n";
  }
  if (content.find("enable_window_profile_memory") == std::string::npos) {
    append_content +=
        "\n# 【ウィンドウごとのプロファイル記憶の有効化】 (初期値: true)\n"
        "enable_window_profile_memory = true\n";
  }
  if (content.find("app_profile_map") == std::string::npos) {
    append_content +=
        "\n# 【アプリケーション名とプロファイルの紐付け定義】 (app_name:profile_name)\n"
        "app_profile_map = code:coding,cursor:coding,slack:business,discord:casual\n";
  }
  if (content.find("show_profile_in_mode_indicator") == std::string::npos) {
    append_content +=
        "\n# 【モードインジケータへのプロファイル名表示】 (初期値: true)\n"
        "show_profile_in_mode_indicator = true\n";
  }
  if (content.find("enable_instant_mode") == std::string::npos) {
    append_content +=
        "\n# 【インスタント速習モードの有効化】 (初期値: false)\n"
        "# - 1回の確定で対象単語を極限まで高速学習し、次回入力時の最上位候補へ昇格させます。\n"
        "enable_instant_mode = false\n";
  }
  if (content.find("instant_learning_rate") == std::string::npos) {
    append_content +=
        "\n# 【インスタントモード時の学習率】 (初期値: 0.80)\n"
        "instant_learning_rate = 0.80\n";
  }
  if (content.find("instant_max_weight_delta") == std::string::npos) {
    append_content +=
        "\n# 【インスタントモード時の1確定あたりの最大重み変化量】 (初期値: 2.0)\n"
        "instant_max_weight_delta = 2.0\n";
  }
  if (content.find("neural_engine_mode") == std::string::npos) {
    append_content +=
        "\n# 【ニューラルエンジン動作モード】 (初期値: auto)\n"
        "neural_engine_mode = auto\n";
  }
  if (content.find("enable_zenzai_rewriter") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai リライターの有効化】 (初期値: true)\n"
        "enable_zenzai_rewriter = true\n";
  }
  if (content.find("zenzai_model_path") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai GGUF モデルファイルのパス】 (空欄 = zenz-v3.2-small-Q5_K_M.gguf)\n"
        "zenzai_model_path = \n";
  }
  if (content.find("zenzai_prompt_version") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai プロンプト形式バージョン】 (初期値: v3)\n"
        "zenzai_prompt_version = v3\n";
  }
  if (content.find("zenzai_profile") == std::string::npos) {
    append_content += "zenzai_profile = \n";
  }
  if (content.find("zenzai_topic") == std::string::npos) {
    append_content += "zenzai_topic = \n";
  }
  if (content.find("zenzai_style") == std::string::npos) {
    append_content += "zenzai_style = \n";
  }
  if (content.find("zenzai_preference") == std::string::npos) {
    append_content += "zenzai_preference = \n";
  }
  if (content.find("zenzai_max_left_context_chars") == std::string::npos) {
    append_content += "zenzai_max_left_context_chars = 64\n";
  }
  if (content.find("zenzai_max_right_context_chars") == std::string::npos) {
    append_content += "zenzai_max_right_context_chars = 32\n";
  }
  if (content.find("zenzai_threads") == std::string::npos) {
    append_content += "zenzai_threads = 0\n";
  }
  if (content.find("zenzai_gpu_layers") == std::string::npos) {
    append_content += "zenzai_gpu_layers = -1\n";
  }
  if (content.find("zenzai_live_latency_budget_ms") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai ライブ変換レイテンシ予算 (ms)】 (初期値: 35)\n"
        "zenzai_live_latency_budget_ms = 35\n";
  }
  if (content.find("zenzai_live_timeout_ms") == std::string::npos) {
    append_content += "zenzai_live_timeout_ms = 120\n";
  }
  if (content.find("zenzai_conversion_timeout_ms") == std::string::npos) {
    append_content += "zenzai_conversion_timeout_ms = 500\n";
  }
  if (content.find("zenzai_live_escalation_min_chars") == std::string::npos) {
    append_content += "zenzai_live_escalation_min_chars = 4\n";
  }
  if (content.find("zenzai_live_low_confidence_margin") == std::string::npos) {
    append_content += "zenzai_live_low_confidence_margin = 250.0\n";
  }
  if (content.find("enable_zenzai_personalization") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai 個人 N-gram パーソナライズ学習の有効化】 (初期値: true)\n"
        "enable_zenzai_personalization = true\n";
  }
  if (content.find("zenzai_personalization_scale") == std::string::npos) {
    append_content += "zenzai_personalization_scale = 2.00\n";
  }
  if (content.find("zenzai_personalization_learning_rate") ==
      std::string::npos) {
    append_content += "zenzai_personalization_learning_rate = 1.00\n";
  }
  if (content.find("zenzai_instant_boost") == std::string::npos) {
    append_content += "zenzai_instant_boost = 4.00\n";
  }
  if (content.find("zenzai_user_ngram_path") == std::string::npos) {
    append_content += "zenzai_user_ngram_path = \n";
  }
  if (content.find("zenzai_score_weight") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai 候補リランキング & GRU 学習差分 (Δ_GRU) 融合設定】\n"
        "zenzai_score_weight = 1200.0\n";
  }
  if (content.find("enable_zenzai_gru_delta") == std::string::npos) {
    append_content += "enable_zenzai_gru_delta = true\n";
  }
  if (content.find("zenzai_gru_delta_weight") == std::string::npos) {
    append_content += "zenzai_gru_delta_weight = 400.0\n";
  }
  if (content.find("zenzai_max_rerank_candidates") == std::string::npos) {
    append_content += "zenzai_max_rerank_candidates = 6\n";
  }
  if (content.find("zenzai_max_beam_candidates") == std::string::npos) {
    append_content += "zenzai_max_beam_candidates = 6\n";
  }
  if (content.find("enable_zenzai_generation_fallback") == std::string::npos) {
    append_content +=
        "\n# 【Zenzai 未知語・条件付き生成フォールバック】\n"
        "enable_zenzai_generation_fallback = true\n";
  }
  if (content.find("enable_zenzai_live_generation_fallback") ==
      std::string::npos) {
    append_content += "enable_zenzai_live_generation_fallback = true\n";
  }
  if (content.find("zenzai_gen_trigger_log_prob_per_char") ==
      std::string::npos) {
    append_content += "zenzai_gen_trigger_log_prob_per_char = -0.55\n";
  }
  if (content.find("zenzai_gen_trigger_viterbi_cost") == std::string::npos) {
    append_content += "zenzai_gen_trigger_viterbi_cost = 9000\n";
  }
  if (content.find("zenzai_gen_promotion_cost_penalty") == std::string::npos) {
    append_content += "zenzai_gen_promotion_cost_penalty = 1000.0\n";
  }
  if (content.find("enable_typo_correction") == std::string::npos) {
    append_content +=
        "\n# 【ローマ字打鍵ミス検知・修正設定】\n"
        "enable_typo_correction = true\n";
  }
  if (content.find("enable_live_typo_correction") == std::string::npos) {
    append_content += "enable_live_typo_correction = true\n";
  }
  if (content.find("enable_typo_context_detection") == std::string::npos) {
    append_content += "enable_typo_context_detection = false\n";
  }
  if (content.find("enable_typo_live_alert") == std::string::npos) {
    append_content += "enable_typo_live_alert = true\n";
  }
  if (content.find("typo_max_edit_distance") == std::string::npos) {
    append_content += "typo_max_edit_distance = 2\n";
  }
  if (content.find("typo_edit_cost_weight") == std::string::npos) {
    append_content += "typo_edit_cost_weight = 2400.0\n";
  }
  if (content.find("typo_trigger_viterbi_cost") == std::string::npos) {
    append_content += "typo_trigger_viterbi_cost = 5000\n";
  }
  if (content.find("typo_context_trigger_log_prob_per_char") ==
      std::string::npos) {
    append_content += "typo_context_trigger_log_prob_per_char = -3.40\n";
  }
  if (content.find("typo_auto_fix_margin") == std::string::npos) {
    append_content += "typo_auto_fix_margin = 1800.0\n";
  }
  if (content.find("typo_alert_margin") == std::string::npos) {
    append_content += "typo_alert_margin = 600.0\n";
  }
  if (content.find("typo_suggest_margin") == std::string::npos) {
    append_content += "typo_suggest_margin = 1500.0\n";
  }
  if (content.find("typo_live_budget_ms") == std::string::npos) {
    append_content += "typo_live_budget_ms = 5\n";
  }
  if (content.find("typo_max_viterbi_candidates_live") == std::string::npos) {
    append_content += "typo_max_viterbi_candidates_live = 4\n";
  }
  if (content.find("typo_max_viterbi_candidates_conv") == std::string::npos) {
    append_content += "typo_max_viterbi_candidates_conv = 8\n";
  }
  if (content.find("typo_enable_zenzai_refinement") == std::string::npos) {
    append_content += "typo_enable_zenzai_refinement = true\n";
  }
  if (content.find("typo_keyboard_layout") == std::string::npos) {
    append_content += "typo_keyboard_layout = qwerty\n";
  }
  if (content.find("typo_custom_keyboard_rows") == std::string::npos) {
    append_content += "typo_custom_keyboard_rows = \n";
  }
  if (content.find("typo_custom_vowel_keys") == std::string::npos) {
    append_content += "typo_custom_vowel_keys = \n";
  }
  if (content.find("typo_custom_yoon_keys") == std::string::npos) {
    append_content += "typo_custom_yoon_keys = \n";
  }

  if (!append_content.empty()) {
    std::string updated_content = std::move(content);
    updated_content.append("\n[root]\n");
    updated_content.append(append_content);
    if (WriteFileAtomicallyLocked(path, updated_content)) {
      LOG(INFO) << "GruConfigManager: Appended missing config options to: " << path;
    }
  }
}

namespace {
void ApplyConfigKeyValue(GruPenaltyConfig* config,
                         absl::string_view key,
                         absl::string_view val,
                         bool in_test,
                         bool* has_katakana_mult = nullptr,
                         bool* has_hiragana_mult = nullptr,
                         double* legacy_katakana_penalty = nullptr,
                         bool* has_legacy_katakana_penalty = nullptr,
                         double* legacy_hiragana_penalty = nullptr,
                         bool* has_legacy_hiragana_penalty = nullptr) {
  if (config == nullptr) return;

  if (key == "gru_model_path") {
    if (!val.empty()) {
      config->gru_model_path = std::string(val);
    } else if (!in_test) {
      config->gru_model_path.clear();
    }
    return;
  }
  if (key == "gru_chardata_path") {
    if (!val.empty()) {
      config->gru_chardata_path = std::string(val);
    } else if (!in_test) {
      config->gru_chardata_path.clear();
    }
    return;
  }
  if (key == "gru_user_model_path") {
    if (!val.empty()) {
      config->gru_user_model_path = std::string(val);
    } else if (!in_test) {
      config->gru_user_model_path.clear();
    }
    return;
  }
  if (key == "online_learning_mode") {
    if (val == "full" || val == "full_bptt" || val == "bptt" ||
        val == "output_only") {
      config->online_learning_mode =
          (val == "full_bptt" || val == "bptt") ? "full" : std::string(val);
    }
    return;
  }
  if (key == "enable_gru_rewriter") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_gru_rewriter = b;
    return;
  }
  if (key == "enable_live_conversion") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_live_conversion = b;
    return;
  }
  if (key == "show_segment_separator_in_conversion" ||
      key == "show_segment_separator") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->show_segment_separator_in_conversion = b;
    return;
  }
  if (key == "show_segment_separator_in_live_conversion") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->show_segment_separator_in_live_conversion = b;
    return;
  }
  if (key == "enable_live_conversion_prefix_freezing") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_live_conversion_prefix_freezing = b;
    return;
  }
  if (key == "enable_live_conversion_auto_commit") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->enable_live_conversion_auto_commit = b;
    return;
  }
  if (key == "live_conversion_auto_commit_priority") {
    const std::string lower = absl::AsciiStrToLower(val);
    if (lower == "zenzai" || lower == "zenz") {
      config->live_conversion_auto_commit_priority = "zenzai";
    } else if (lower == "gru") {
      config->live_conversion_auto_commit_priority = "gru";
    }
    return;
  }
  if (key == "enable_shift_immediate_japanese_return") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_shift_immediate_japanese_return = b;
    return;
  }
  if (key == "live_conversion_length_threshold") {
    int32_t val_int = 24;
    if (absl::SimpleAtoi(val, &val_int)) {
      config->live_conversion_length_threshold = std::max<int32_t>(1, val_int);
    }
    return;
  }
  if (key == "live_conversion_excluded_hiragana_characters") {
    int32_t val_int = 0;
    if (absl::SimpleAtoi(val, &val_int)) {
      config->live_conversion_excluded_hiragana_characters = std::max<int32_t>(0, val_int);
    }
    return;
  }
  if (key == "show_gru_score") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->show_gru_score = b;
    return;
  }
  if (key == "enable_auto_alpha") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_auto_alpha = b;
    return;
  }
  if (key == "enable_resegmentation") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_resegmentation = b;
    return;
  }
  if (key == "enable_online_learning") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_online_learning = b;
    return;
  }
  if (key == "online_learning_save_interval") {
    int32_t interval = 5;
    if (absl::SimpleAtoi(val, &interval) && interval >= 1) {
      config->online_learning_save_interval = interval;
    }
    return;
  }
  if (key == "enable_english_fallback") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_english_fallback = b;
    return;
  }
  if (key == "enable_live_conversion_english_fallback") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_live_conversion_english_fallback = b;
    return;
  }
  if (key == "enable_english_fallback_scoring") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_english_fallback_scoring = b;
    return;
  }
  if (key == "english_fallback_low_cost_min_word_length") {
    int32_t min_len = 4;
    if (absl::SimpleAtoi(val, &min_len) && min_len >= 1) {
      config->english_fallback_low_cost_min_word_length = min_len;
    }
    return;
  }
  if (key == "user_english_words") {
    config->user_english_words.clear();
    for (absl::string_view w : absl::StrSplit(val, absl::ByAnyChar(",\r\n;"))) {
      absl::string_view trimmed = absl::StripAsciiWhitespace(w);
      if (!trimmed.empty()) {
        config->user_english_words.push_back(std::string(trimmed));
      }
    }
    return;
  }
  if (key == "enable_conversion_stats") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_conversion_stats = b;
    return;
  }
  if (key == "conversion_stats_path") {
    config->conversion_stats_path = std::string(val);
    return;
  }
  if (key == "enable_conversion_history_log") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->enable_conversion_history_log = b;
    return;
  }
  if (key == "english_fallback_min_word_length") {
    int32_t min_len = 3;
    if (absl::SimpleAtoi(val, &min_len) && min_len >= 1) {
      config->english_fallback_min_word_length = min_len;
    }
    return;
  }

  // Profile and instant mode options
  if (key == "current_profile") {
    config->current_profile = std::string(val);
    return;
  }
  if (key == "enable_app_profile_switching") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_app_profile_switching = b;
    return;
  }
  if (key == "enable_window_profile_memory") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_window_profile_memory = b;
    return;
  }
  if (key == "app_profile_map") {
    config->app_profile_map = std::string(val);
    return;
  }
  if (key == "show_profile_in_mode_indicator") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->show_profile_in_mode_indicator = b;
    return;
  }
  if (key == "deleted_profiles") {
    config->deleted_profiles.clear();
    for (absl::string_view item : absl::StrSplit(val, ',', absl::SkipEmpty())) {
      const std::string prof =
          GruConfigManager::SanitizeProfileName(absl::StripAsciiWhitespace(item));
      if (!prof.empty() && prof != "default") {
        config->deleted_profiles.insert(prof);
        config->profiles.erase(prof);
      }
    }
    return;
  }
  if (key == "enable_instant_mode") {
    bool b = false;
    if (absl::SimpleAtob(val, &b)) config->enable_instant_mode = b;
    return;
  }
  if (key == "neural_engine_mode") {
    const std::string lower = absl::AsciiStrToLower(val);
    if (lower == "auto" || lower == "zenzai" || lower == "gru") {
      config->neural_engine_mode = lower;
    }
    return;
  }
  if (key == "enable_zenzai_rewriter") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_zenzai_rewriter = b;
    return;
  }
  if (key == "zenzai_model_path") {
    config->zenzai_model_path = std::string(val);
    return;
  }
  if (key == "zenzai_prompt_version") {
    const std::string lower = absl::AsciiStrToLower(val);
    if (lower == "v1" || lower == "v2" || lower == "v2.5" || lower == "v3") {
      config->zenzai_prompt_version = lower;
    }
    return;
  }
  if (key == "zenzai_profile") {
    config->zenzai_profile = std::string(val);
    return;
  }
  if (key == "zenzai_topic") {
    config->zenzai_topic = std::string(val);
    return;
  }
  if (key == "zenzai_style") {
    config->zenzai_style = std::string(val);
    return;
  }
  if (key == "zenzai_preference") {
    config->zenzai_preference = std::string(val);
    return;
  }
  if (key == "zenzai_user_ngram_path") {
    config->zenzai_user_ngram_path = std::string(val);
    return;
  }
  if (key == "enable_zenzai_personalization") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_zenzai_personalization = b;
    return;
  }
  if (key == "enable_zenzai_gru_delta") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_zenzai_gru_delta = b;
    return;
  }
  if (key == "enable_zenzai_generation_fallback") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_zenzai_generation_fallback = b;
    return;
  }
  if (key == "enable_zenzai_live_generation_fallback") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) {
      config->enable_zenzai_live_generation_fallback = b;
    }
    return;
  }
  if (key == "zenzai_gen_trigger_viterbi_cost") {
    int32_t v = 9000;
    if (absl::SimpleAtoi(val, &v)) {
      config->zenzai_gen_trigger_viterbi_cost =
          std::clamp<int32_t>(v, 0, 100000);
    }
    return;
  }
  if (key == "zenzai_max_rerank_candidates") {
    int32_t v = 6;
    if (absl::SimpleAtoi(val, &v)) {
      config->zenzai_max_rerank_candidates = std::clamp<int32_t>(v, 2, 10);
    }
    return;
  }
  if (key == "zenzai_max_beam_candidates") {
    int32_t v = 6;
    if (absl::SimpleAtoi(val, &v)) {
      config->zenzai_max_beam_candidates = std::clamp<int32_t>(v, 2, 16);
    }
    return;
  }
  if (key == "zenzai_max_left_context_chars") {
    int32_t v = 64;
    if (absl::SimpleAtoi(val, &v) && v >= 0) config->zenzai_max_left_context_chars = v;
    return;
  }
  if (key == "zenzai_max_right_context_chars") {
    int32_t v = 32;
    if (absl::SimpleAtoi(val, &v) && v >= 0) config->zenzai_max_right_context_chars = v;
    return;
  }
  if (key == "zenzai_threads") {
    int32_t v = 0;
    if (absl::SimpleAtoi(val, &v) && v >= 0) config->zenzai_threads = v;
    return;
  }
  if (key == "zenzai_gpu_layers") {
    int32_t v = -1;
    if (absl::SimpleAtoi(val, &v)) config->zenzai_gpu_layers = v;
    return;
  }
  if (key == "zenzai_live_latency_budget_ms") {
    int32_t v = 35;
    if (absl::SimpleAtoi(val, &v) && v >= 1) config->zenzai_live_latency_budget_ms = v;
    return;
  }
  if (key == "zenzai_live_timeout_ms") {
    int32_t v = 120;
    if (absl::SimpleAtoi(val, &v) && v >= 1) config->zenzai_live_timeout_ms = v;
    return;
  }
  if (key == "zenzai_conversion_timeout_ms") {
    int32_t v = 500;
    if (absl::SimpleAtoi(val, &v) && v >= 1) config->zenzai_conversion_timeout_ms = v;
    return;
  }
  if (key == "zenzai_live_escalation_min_chars") {
    int32_t v = 4;
    if (absl::SimpleAtoi(val, &v) && v >= 1) config->zenzai_live_escalation_min_chars = v;
    return;
  }
  if (key == "enable_typo_correction") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_typo_correction = b;
    return;
  }
  if (key == "enable_live_typo_correction") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_live_typo_correction = b;
    return;
  }
  if (key == "enable_typo_context_detection") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_typo_context_detection = b;
    return;
  }
  if (key == "enable_typo_live_alert") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->enable_typo_live_alert = b;
    return;
  }
  if (key == "typo_enable_zenzai_refinement") {
    bool b = true;
    if (absl::SimpleAtob(val, &b)) config->typo_enable_zenzai_refinement = b;
    return;
  }
  if (key == "typo_keyboard_layout") {
    std::string lower = absl::AsciiStrToLower(val);
    if (lower == "qwerty" || lower == "dvorak" || lower == "colemak" ||
        lower == "onishi" || lower == "custom") {
      config->typo_keyboard_layout = std::move(lower);
    }
    return;
  }
  if (key == "typo_custom_keyboard_rows") {
    config->typo_custom_keyboard_rows = std::string(val);
    return;
  }
  if (key == "typo_custom_vowel_keys") {
    config->typo_custom_vowel_keys = std::string(val);
    return;
  }
  if (key == "typo_custom_yoon_keys") {
    config->typo_custom_yoon_keys = std::string(val);
    return;
  }
  if (key == "typo_max_edit_distance") {
    int32_t v = 2;
    if (absl::SimpleAtoi(val, &v)) {
      config->typo_max_edit_distance = std::clamp<int32_t>(v, 1, 2);
    }
    return;
  }
  if (key == "typo_trigger_viterbi_cost") {
    int32_t v = 10000;
    if (absl::SimpleAtoi(val, &v)) {
      config->typo_trigger_viterbi_cost = std::clamp<int32_t>(v, 0, 100000);
    }
    return;
  }
  if (key == "typo_live_budget_ms") {
    int32_t v = 5;
    if (absl::SimpleAtoi(val, &v)) {
      config->typo_live_budget_ms = std::clamp<int32_t>(v, 1, 100);
    }
    return;
  }
  if (key == "typo_max_viterbi_candidates_live") {
    int32_t v = 6;
    if (absl::SimpleAtoi(val, &v)) {
      config->typo_max_viterbi_candidates_live = std::clamp<int32_t>(v, 1, 16);
    }
    return;
  }
  if (key == "typo_max_viterbi_candidates_conv") {
    int32_t v = 10;
    if (absl::SimpleAtoi(val, &v)) {
      config->typo_max_viterbi_candidates_conv = std::clamp<int32_t>(v, 1, 32);
    }
    return;
  }

  double d = 0.0;
  if (absl::SimpleAtod(val, &d) && std::isfinite(d)) {
    if (key == "instant_learning_rate") {
      config->instant_learning_rate = std::max(0.0, d);
    } else if (key == "instant_max_weight_delta") {
      config->instant_max_weight_delta = std::max(0.0, d);
    } else if (key == "zenzai_live_low_confidence_margin") {
      config->zenzai_live_low_confidence_margin = std::max(0.0, d);
    } else if (key == "zenzai_score_weight") {
      config->zenzai_score_weight = std::max(0.0, d);
    } else if (key == "zenzai_gru_delta_weight") {
      config->zenzai_gru_delta_weight = std::max(0.0, d);
    } else if (key == "zenzai_gen_trigger_log_prob_per_char") {
      config->zenzai_gen_trigger_log_prob_per_char = std::clamp(d, -10.0, 0.0);
    } else if (key == "zenzai_gen_promotion_cost_penalty") {
      config->zenzai_gen_promotion_cost_penalty = std::clamp(d, 0.0, 50000.0);
    } else if (key == "typo_edit_cost_weight") {
      config->typo_edit_cost_weight = std::clamp(d, 0.0, 50000.0);
    } else if (key == "typo_context_trigger_log_prob_per_char") {
      config->typo_context_trigger_log_prob_per_char = std::clamp(d, -10.0, 0.0);
    } else if (key == "typo_auto_fix_margin") {
      config->typo_auto_fix_margin = std::clamp(d, 0.0, 50000.0);
    } else if (key == "typo_alert_margin") {
      config->typo_alert_margin = std::clamp(d, 0.0, 50000.0);
    } else if (key == "typo_suggest_margin") {
      config->typo_suggest_margin = std::clamp(d, 0.0, 50000.0);
    } else if (key == "zenzai_personalization_scale") {
      config->zenzai_personalization_scale = std::clamp(d, 0.0, 10.0);
    } else if (key == "zenzai_personalization_learning_rate") {
      config->zenzai_personalization_learning_rate = std::clamp(d, 0.0, 10.0);
    } else if (key == "zenzai_instant_boost") {
      config->zenzai_instant_boost = std::max(0.0, d);
    } else if (key == "english_fallback_cost_threshold") {
      config->english_fallback_cost_threshold = d;
    } else if (key == "english_fallback_context_trigger_zenzai_lp") {
      config->english_fallback_context_trigger_zenzai_lp =
          std::clamp(d, -20.0, 0.0);
    } else if (key == "english_fallback_context_trigger_gru_lp") {
      config->english_fallback_context_trigger_gru_lp =
          std::clamp(d, -30.0, 0.0);
    } else if (key == "english_fallback_promote_margin") {
      config->english_fallback_promote_margin = std::clamp(d, -20.0, 50.0);
    } else if (key == "english_fallback_suggest_margin") {
      config->english_fallback_suggest_margin = std::clamp(d, -20.0, 50.0);
    } else if (key == "english_fallback_live_promote_margin") {
      config->english_fallback_live_promote_margin = std::clamp(d, -20.0, 50.0);
    } else if (key == "english_fallback_user_word_bonus") {
      config->english_fallback_user_word_bonus = std::clamp(d, 0.0, 50.0);
    } else if (key == "gru_score_weight" || key == "score_weight") {
      config->gru_score_weight = std::max(0.0, d);
    } else if (key == "katakana_multiplier") {
      config->katakana_multiplier = d;
      if (has_katakana_mult) *has_katakana_mult = true;
    } else if (key == "hiragana_multiplier") {
      config->hiragana_multiplier = d;
      if (has_hiragana_mult) *has_hiragana_mult = true;
    } else if (key == "hiragana_length_power") {
      config->hiragana_length_power = d;
    } else if (key == "katakana_penalty") {
      if (legacy_katakana_penalty) *legacy_katakana_penalty = d;
      if (has_legacy_katakana_penalty) *has_legacy_katakana_penalty = true;
    } else if (key == "hiragana_penalty") {
      if (legacy_hiragana_penalty) *legacy_hiragana_penalty = d;
      if (has_legacy_hiragana_penalty) *has_legacy_hiragana_penalty = true;
    } else if (key == "emoji_penalty") {
      config->emoji_penalty = d;
    } else if (key == "alphabet_multiplier") {
      config->alphabet_multiplier = d;
    } else if (key == "user_history_bonus") {
      config->user_history_bonus = std::max(0.0, d);
    } else if (key == "resegment_threshold") {
      config->resegment_threshold = d;
    } else if (key == "online_learning_rate") {
      config->online_learning_rate = std::max(0.0, d);
    } else if (key == "online_learning_weight_decay") {
      config->online_learning_weight_decay = std::max(0.0, d);
    }
  }
}

GruPenaltyConfig ParseConfigFileInternal(
    const std::string& path,
    const GruPenaltyConfig& base_config,
    absl::flat_hash_set<std::string>* out_root_keys) {
  GruPenaltyConfig config = base_config;
  std::ifstream ifs(path);
  if (!ifs.is_open()) return config;

  bool has_katakana_mult = false;
  bool has_hiragana_mult = false;
  double legacy_katakana_penalty = 0.0;
  bool has_legacy_katakana_penalty = false;
  double legacy_hiragana_penalty = 0.0;
  bool has_legacy_hiragana_penalty = false;
  const bool in_test = IsInTestEnvironment();

  std::string active_section = "";
  std::string line;
  while (std::getline(ifs, line)) {
    absl::string_view raw_sv = absl::StripAsciiWhitespace(line);
    if (raw_sv.empty() || raw_sv.front() == '#' || raw_sv.front() == ';') {
      continue;
    }
    // Raw-character typo layout/key fields may legitimately contain ';' or '#'.
    bool preserve_raw_val = false;
    if (const size_t raw_eq = raw_sv.find('=');
        raw_eq != absl::string_view::npos) {
      const absl::string_view raw_key =
          absl::StripAsciiWhitespace(raw_sv.substr(0, raw_eq));
      preserve_raw_val = (raw_key == "typo_custom_keyboard_rows" ||
                          raw_key == "typo_custom_vowel_keys" ||
                          raw_key == "typo_custom_yoon_keys" ||
                          raw_key == "zenzai_profile" ||
                          raw_key == "zenzai_topic" ||
                          raw_key == "zenzai_style" ||
                          raw_key == "zenzai_preference");
    }
    absl::string_view sv = raw_sv;
    if (!preserve_raw_val) {
      const size_t comment_pos = sv.find_first_of("#;");
      if (comment_pos != absl::string_view::npos) {
        sv = absl::StripAsciiWhitespace(sv.substr(0, comment_pos));
      }
    }
    if (sv.empty()) continue;

    if (sv.front() == '[' && sv.back() == ']') {
      std::string sec = std::string(absl::StripAsciiWhitespace(sv.substr(1, sv.size() - 2)));
      if (absl::StartsWith(sec, "profile.")) {
        active_section = GruConfigManager::SanitizeProfileName(sec.substr(8));
      } else if (absl::StartsWith(sec, "profile:")) {
        active_section = GruConfigManager::SanitizeProfileName(sec.substr(8));
      } else if (sec == "default" || sec == "main" || sec == "root") {
        active_section = "";
      } else {
        active_section = GruConfigManager::SanitizeProfileName(sec);
      }
      if (active_section == "default") {
        active_section = "";
      }
      if (!active_section.empty()) {
        config.deleted_profiles.erase(active_section);
        if (config.profiles.find(active_section) == config.profiles.end()) {
          if (IsBuiltinPresetName(active_section)) {
            auto builtins = GruConfigManager::GetBuiltinDefaultProfiles(config);
            auto it_b = builtins.find(active_section);
            if (it_b != builtins.end()) {
              config.profiles[active_section] = std::move(it_b->second);
            }
          }
          if (config.profiles.find(active_section) == config.profiles.end()) {
            GruPenaltyConfig profile_cfg = config;
            profile_cfg.current_profile = active_section;
            profile_cfg.profiles.clear();
            profile_cfg.deleted_profiles.clear();
            config.profiles[active_section] = std::move(profile_cfg);
          }
        }
      }
      continue;
    }

    const size_t eq_pos = sv.find('=');
    if (eq_pos == absl::string_view::npos) continue;

    absl::string_view key = absl::StripAsciiWhitespace(sv.substr(0, eq_pos));
    absl::string_view val = absl::StripAsciiWhitespace(sv.substr(eq_pos + 1));

    if (active_section.empty()) {
      if (out_root_keys != nullptr) {
        out_root_keys->emplace(key);
      }
      ApplyConfigKeyValue(&config, key, val, in_test,
                          &has_katakana_mult, &has_hiragana_mult,
                          &legacy_katakana_penalty, &has_legacy_katakana_penalty,
                          &legacy_hiragana_penalty, &has_legacy_hiragana_penalty);
    } else {
      ApplyConfigKeyValue(&config.profiles[active_section], key, val, in_test);
    }
  }

  if (!has_katakana_mult && has_legacy_katakana_penalty) {
    config.katakana_multiplier = 1.0 + (legacy_katakana_penalty / 1600.0);
  }
  if (!has_hiragana_mult && has_legacy_hiragana_penalty) {
    config.hiragana_multiplier = 1.0 + (legacy_hiragana_penalty / 3000.0);
  }

  return config;
}

void ApplyEnvOverridesToSingleConfig(GruPenaltyConfig* config,
                                     bool apply_profile_name) {
  if (config == nullptr) return;
  if (apply_profile_name) {
    if (const char* e = std::getenv("MOZC_GRU_PROFILE")) {
      if (e[0] != '\0') {
        config->current_profile = GruConfigManager::SanitizeProfileName(e);
      }
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_WINDOW_PROFILE_MEMORY")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) {
      config->enable_window_profile_memory = b;
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_INSTANT_MODE")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) {
      config->enable_instant_mode = b;
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_INSTANT_LEARNING_RATE")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d) && d > 0.0) {
      config->instant_learning_rate = d;
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_REWRITER")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_gru_rewriter = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_live_conversion = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_CONVERSION")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) config->show_segment_separator_in_conversion = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) config->show_segment_separator_in_live_conversion = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_live_conversion_prefix_freezing = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) config->enable_live_conversion_auto_commit = b;
  }
  if (const char* e = std::getenv("MOZC_LIVE_CONVERSION_AUTO_COMMIT_PRIORITY")) {
    const std::string lower = absl::AsciiStrToLower(absl::StripAsciiWhitespace(e));
    if (lower == "zenzai" || lower == "zenz") {
      config->live_conversion_auto_commit_priority = "zenzai";
    } else if (lower == "gru") {
      config->live_conversion_auto_commit_priority = "gru";
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_SHIFT_IMMEDIATE_JAPANESE_RETURN")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_shift_immediate_japanese_return = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD")) {
    int32_t val_int = 24;
    if (absl::SimpleAtoi(e, &val_int)) config->live_conversion_length_threshold = std::max<int32_t>(1, val_int);
  }
  if (const char* e = std::getenv("MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS")) {
    int32_t val_int = 0;
    if (absl::SimpleAtoi(e, &val_int)) config->live_conversion_excluded_hiragana_characters = std::max<int32_t>(0, val_int);
  }
  if (const char* e = std::getenv("MOZC_GRU_MODEL_PATH")) {
    if (e[0] != '\0') config->gru_model_path = e;
  }
  if (const char* e = std::getenv("MOZC_GRU_CHARDATA_PATH")) {
    if (e[0] != '\0') config->gru_chardata_path = e;
  }
  if (const char* e = std::getenv("MOZC_GRU_USER_MODEL_PATH")) {
    if (e[0] != '\0') config->gru_user_model_path = e;
  }
  if (const char* e = std::getenv("MOZC_GRU_SCORE_WEIGHT")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->gru_score_weight = std::max(0.0, d);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_AUTO_ALPHA")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_auto_alpha = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_SHOW_SCORE")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) config->show_gru_score = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_KATAKANA_MULTIPLIER")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->katakana_multiplier = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_HIRAGANA_MULTIPLIER")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->hiragana_multiplier = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_HIRAGANA_LENGTH_POWER")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->hiragana_length_power = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_ALPHABET_MULTIPLIER")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->alphabet_multiplier = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_USER_HISTORY_BONUS")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->user_history_bonus = std::max(0.0, d);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_RESEGMENTATION")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_resegmentation = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_RESEGMENT_THRESHOLD")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->resegment_threshold = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_ONLINE_LEARNING")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_online_learning = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_ONLINE_LEARNING_MODE")) {
    absl::string_view sv = absl::StripAsciiWhitespace(e);
    if (sv == "full" || sv == "full_bptt" || sv == "bptt" ||
        sv == "output_only") {
      config->online_learning_mode =
          (sv == "full_bptt" || sv == "bptt") ? "full" : std::string(sv);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ONLINE_LEARNING_RATE")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->online_learning_rate = std::max(0.0, d);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_ENGLISH_FALLBACK")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_english_fallback = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENGLISH_FALLBACK_COST_THRESHOLD")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) config->english_fallback_cost_threshold = d;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENGLISH_FALLBACK_MIN_WORD_LENGTH")) {
    int32_t val_int = 3;
    if (absl::SimpleAtoi(e, &val_int)) {
      config->english_fallback_min_word_length = std::max<int32_t>(1, val_int);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_ENGLISH_FALLBACK")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_live_conversion_english_fallback = b;
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_SCORING_ENABLE")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_english_fallback_scoring = b;
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_CONTEXT_TRIGGER_ZENZAI_LP")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_context_trigger_zenzai_lp =
          std::clamp(d, -20.0, 0.0);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_CONTEXT_TRIGGER_GRU_LP")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_context_trigger_gru_lp =
          std::clamp(d, -30.0, 0.0);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_PROMOTE_MARGIN")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_promote_margin = std::clamp(d, -20.0, 50.0);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_SUGGEST_MARGIN")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_suggest_margin = std::clamp(d, -20.0, 50.0);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_LIVE_PROMOTE_MARGIN")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_live_promote_margin = std::clamp(d, -20.0, 50.0);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_LOW_COST_MIN_WORD_LENGTH")) {
    int32_t val_int = 4;
    if (absl::SimpleAtoi(e, &val_int)) {
      config->english_fallback_low_cost_min_word_length =
          std::max<int32_t>(1, val_int);
    }
  }
  if (const char* e = std::getenv("MOZC_ENGLISH_FALLBACK_USER_WORD_BONUS")) {
    double d = 0.0;
    if (absl::SimpleAtod(e, &d) && std::isfinite(d)) {
      config->english_fallback_user_word_bonus = std::clamp(d, 0.0, 50.0);
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_USER_ENGLISH_WORDS")) {
    config->user_english_words.clear();
    for (absl::string_view w : absl::StrSplit(e, absl::ByAnyChar(",\r\n;"))) {
      absl::string_view trimmed = absl::StripAsciiWhitespace(w);
      if (!trimmed.empty()) {
        config->user_english_words.push_back(std::string(trimmed));
      }
    }
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_CONVERSION_STATS")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_conversion_stats = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_CONVERSION_STATS_PATH")) {
    config->conversion_stats_path = e;
  }
  if (const char* e = std::getenv("MOZC_GRU_ENABLE_CONVERSION_HISTORY_LOG")) {
    bool b = false;
    if (absl::SimpleAtob(e, &b)) config->enable_conversion_history_log = b;
  }
  if (const char* e = std::getenv("MOZC_GRU_SHOW_PROFILE_IN_MODE_INDICATOR")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->show_profile_in_mode_indicator = b;
  }
  if (const char* e = std::getenv("MOZC_NEURAL_ENGINE_MODE")) {
    const std::string lower = absl::AsciiStrToLower(absl::StripAsciiWhitespace(e));
    if (lower == "auto" || lower == "zenzai" || lower == "gru") {
      config->neural_engine_mode = lower;
    }
  }
  if (const char* e = std::getenv("MOZC_ZENZAI_ENABLE")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_zenzai_rewriter = b;
  }
  if (const char* e = std::getenv("MOZC_ZENZAI_MODEL_PATH")) {
    if (e[0] != '\0') config->zenzai_model_path = e;
  }
  if (const char* e = std::getenv("MOZC_ZENZAI_PROMPT_VERSION")) {
    const std::string lower = absl::AsciiStrToLower(absl::StripAsciiWhitespace(e));
    if (lower == "v1" || lower == "v2" || lower == "v2.5" || lower == "v3") {
      config->zenzai_prompt_version = lower;
    }
  }
  if (const char* e = std::getenv("MOZC_ZENZAI_USER_NGRAM_PATH")) {
    if (e[0] != '\0') config->zenzai_user_ngram_path = e;
  }
  if (const char* e = std::getenv("MOZC_TYPO_ENABLE")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_typo_correction = b;
  }
  if (const char* e = std::getenv("MOZC_TYPO_LIVE_ENABLE")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_live_typo_correction = b;
  }
  if (const char* e = std::getenv("MOZC_TYPO_CONTEXT_ENABLE")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_typo_context_detection = b;
  }
  if (const char* e = std::getenv("MOZC_TYPO_LIVE_ALERT")) {
    bool b = true;
    if (absl::SimpleAtob(e, &b)) config->enable_typo_live_alert = b;
  }
}

}  // namespace

GruPenaltyConfig GruConfigManager::ParseConfigFile(
    const std::string& path,
    const GruPenaltyConfig& base_config) {
  return ParseConfigFileInternal(path, base_config, /*out_root_keys=*/nullptr);
}

void GruConfigManager::ApplyEnvOverrides(GruPenaltyConfig* config) {
  if (config == nullptr) return;
  ApplyEnvOverridesToSingleConfig(config, /*apply_profile_name=*/true);
  for (auto& kv : config->profiles) {
    ApplyEnvOverridesToSingleConfig(&kv.second, /*apply_profile_name=*/false);
  }
}

GruPenaltyConfig GruConfigManager::LoadConfig(
    const std::string& explicit_path,
    const GruPenaltyConfig& base_config) {
  const std::string path =
      ResolveConfigFilePath(explicit_path, /*allow_in_test=*/true);
  if (path.empty()) {
    GruPenaltyConfig cfg = base_config;
    ApplyEnvOverrides(&cfg);
    return cfg;
  }
  EnsureConfigFileExists(path);
  GruPenaltyConfig cfg = ParseConfigFile(path, base_config);
  ApplyEnvOverrides(&cfg);
  return cfg;
}

bool GruConfigManager::SaveConfig(const GruPenaltyConfig& config,
                                  const std::string& explicit_path) {
  const std::string formatted = FormatConfigIni(config);
  std::vector<std::string> targets;

  if (!explicit_path.empty()) {
    targets.push_back(ExpandTilde(explicit_path));
  } else {
    const std::string primary =
        ResolveConfigFilePath("", /*allow_in_test=*/true);
    if (!primary.empty()) {
      targets.push_back(primary);
    }
    if (!IsInTestEnvironment()) {
      for (const auto& dir : GetUserProfileCandidateDirs()) {
        const std::string candidate = FileUtil::JoinPath(dir, "mozenz_config.ini");
        if (PathExists(candidate) &&
            std::find(targets.begin(), targets.end(), candidate) ==
                targets.end()) {
          targets.push_back(candidate);
        }
      }
    }
  }

  if (targets.empty()) {
    return false;
  }

  bool any_saved = false;
  std::string first_saved_path;
  {
    absl::MutexLock file_lock(GetConfigFileMutex());
    for (const auto& path : targets) {
      if (WriteFileAtomicallyLocked(path, formatted)) {
        if (!any_saved) {
          first_saved_path = path;
        }
        any_saved = true;
      }
    }
  }

  if (any_saved) {
    auto& state = GetConfigCacheState();
    absl::MutexLock lock(state.mutex);
    state.cached_root_config = config;
    ApplyEnvOverrides(&state.cached_root_config);
    state.active_profile =
        SanitizeProfileName(state.cached_root_config.current_profile);
    state.last_explicit_arg = explicit_path;
    state.last_path = first_saved_path;
    state.last_mtime = GetFileMtime(first_saved_path);
    state.last_check_time = absl::Now();
    state.ensured_paths.insert(first_saved_path);
    state.explicit_root_keys.clear();
    state.all_keys_explicit = true;
    state.parsed_app_map_source.clear();
    RefreshParsedAppRulesLocked(state);
    state.has_cached = true;
  }

  return any_saved;
}

namespace {

template <typename T, typename Getter, typename EnvOverrideFn>
T QueryCachedRootField(absl::string_view ini_key,
                       T flag_default,
                       const std::string& explicit_config_path,
                       Getter getter,
                       EnvOverrideFn env_override) {
  auto& state = GetConfigCacheState();
  absl::MutexLock lock(state.mutex);
  EnsureConfigCacheUpdatedLocked(state, explicit_config_path,
                                 /*force_mtime_check=*/false);
  const bool key_present_in_file =
      !state.last_path.empty() &&
      (state.all_keys_explicit ||
       state.explicit_root_keys.find(ini_key) != state.explicit_root_keys.end());
  if (key_present_in_file) {
    return getter(state.cached_root_config);
  }
  T value = flag_default;
  env_override(&value);
  return value;
}

}  // namespace

bool GruConfigManager::IsLiveConversionEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_live_conversion", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) { return c.enable_live_conversion; },
      [](bool* v) {
        if (const char* e = std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION")) {
          bool b = true;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsShowSegmentSeparatorInConversionEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "show_segment_separator_in_conversion", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.show_segment_separator_in_conversion;
      },
      [](bool* v) {
        if (const char* e =
                std::getenv("MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_CONVERSION")) {
          bool b = false;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsShowSegmentSeparatorInLiveConversionEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "show_segment_separator_in_live_conversion", flag_default,
      explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.show_segment_separator_in_live_conversion;
      },
      [](bool* v) {
        if (const char* e = std::getenv(
                "MOZC_GRU_SHOW_SEGMENT_SEPARATOR_IN_LIVE_CONVERSION")) {
          bool b = false;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsLiveConversionPrefixFreezingEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_live_conversion_prefix_freezing", flag_default,
      explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.enable_live_conversion_prefix_freezing;
      },
      [](bool* v) {
        if (const char* e = std::getenv(
                "MOZC_GRU_ENABLE_LIVE_CONVERSION_PREFIX_FREEZING")) {
          bool b = true;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsLiveConversionAutoCommitEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_live_conversion_auto_commit", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.enable_live_conversion_auto_commit;
      },
      [](bool* v) {
        if (const char* e =
                std::getenv("MOZC_GRU_ENABLE_LIVE_CONVERSION_AUTO_COMMIT")) {
          bool b = false;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

int32_t GruConfigManager::GetLiveConversionLengthThreshold(
    int32_t flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "live_conversion_length_threshold", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.live_conversion_length_threshold;
      },
      [](int32_t* v) {
        if (const char* e =
                std::getenv("MOZC_GRU_LIVE_CONVERSION_LENGTH_THRESHOLD")) {
          int32_t val_int = 24;
          if (absl::SimpleAtoi(e, &val_int)) {
            *v = std::max<int32_t>(1, val_int);
          }
        }
      });
}

int32_t GruConfigManager::GetLiveConversionExcludedHiraganaCharacters(
    int32_t flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "live_conversion_excluded_hiragana_characters", flag_default,
      explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.live_conversion_excluded_hiragana_characters;
      },
      [](int32_t* v) {
        if (const char* e = std::getenv(
                "MOZC_GRU_LIVE_CONVERSION_EXCLUDED_HIRAGANA_CHARACTERS")) {
          int32_t val_int = 0;
          if (absl::SimpleAtoi(e, &val_int)) {
            *v = std::max<int32_t>(0, val_int);
          }
        }
      });
}

bool GruConfigManager::IsConversionStatsEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_conversion_stats", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) { return c.enable_conversion_stats; },
      [](bool* v) {
        if (const char* e = std::getenv("MOZC_GRU_ENABLE_CONVERSION_STATS")) {
          bool b = true;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsTypoLiveAlertEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_typo_live_alert", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) { return c.enable_typo_live_alert; },
      [](bool* v) {
        if (const char* e = std::getenv("MOZC_TYPO_LIVE_ALERT")) {
          bool b = true;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

std::string GruConfigManager::GetConversionStatsPath(
    const std::string& explicit_config_path) {
  return QueryCachedRootField<std::string>(
      "conversion_stats_path", "", explicit_config_path,
      [](const GruPenaltyConfig& c) { return c.conversion_stats_path; },
      [](std::string* v) {
        if (const char* e = std::getenv("MOZC_GRU_CONVERSION_STATS_PATH")) {
          *v = e;
        }
      });
}

bool GruConfigManager::IsConversionHistoryLogEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_conversion_history_log", flag_default, explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.enable_conversion_history_log;
      },
      [](bool* v) {
        if (const char* e =
                std::getenv("MOZC_GRU_ENABLE_CONVERSION_HISTORY_LOG")) {
          bool b = false;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

bool GruConfigManager::IsShiftImmediateJapaneseReturnEnabled(
    bool flag_default,
    const std::string& explicit_config_path) {
  return QueryCachedRootField(
      "enable_shift_immediate_japanese_return", flag_default,
      explicit_config_path,
      [](const GruPenaltyConfig& c) {
        return c.enable_shift_immediate_japanese_return;
      },
      [](bool* v) {
        if (const char* e = std::getenv(
                "MOZC_GRU_ENABLE_SHIFT_IMMEDIATE_JAPANESE_RETURN")) {
          bool b = true;
          if (absl::SimpleAtob(e, &b)) *v = b;
        }
      });
}

namespace {

absl::Mutex& GetAlphaStateMutex() {
  static absl::NoDestructor<absl::Mutex> mutex;
  return *mutex;
}

std::string GetAlphaTimestampString() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf;
#if defined(_WIN32)
  localtime_s(&tm_buf, &t);
#else
  localtime_r(&t, &tm_buf);
#endif
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
  return oss.str();
}

std::string NormalizeAlphaProfileName(absl::string_view profile_name) {
  const std::string sanitized = GruConfigManager::SanitizeProfileName(profile_name);
  return (sanitized.empty() || sanitized == "default") ? "default" : sanitized;
}

std::string ResolveAlphaTargetPath(const std::string& profile_name,
                                   const std::string& explicit_path) {
  if (!explicit_path.empty()) {
    return ExpandTilde(explicit_path);
  }
  return GruConfigManager::ResolveProfileAlphaStateFilePath(profile_name);
}

bool ParseAlphaStateJson(absl::string_view json, GruAlphaState* out) {
  if (out == nullptr) return false;
  GruAlphaState parsed;
  bool has_alpha_base = false;
  bool has_anchor_alpha = false;

  for (absl::string_view line : absl::StrSplit(json, '\n')) {
    line = absl::StripAsciiWhitespace(line);
    if (line.empty()) continue;
    const size_t colon_pos = line.find(':');
    if (colon_pos == absl::string_view::npos) continue;

    absl::string_view key_part =
        absl::StripAsciiWhitespace(line.substr(0, colon_pos));
    absl::string_view val_part =
        absl::StripAsciiWhitespace(line.substr(colon_pos + 1));
    while (!val_part.empty() &&
           (val_part.back() == ',' || val_part.back() == '}')) {
      val_part.remove_suffix(1);
      val_part = absl::StripAsciiWhitespace(val_part);
    }

    const absl::string_view key =
        absl::StripSuffix(absl::StripPrefix(key_part, "\""), "\"");
    const absl::string_view val_str =
        absl::StripSuffix(absl::StripPrefix(val_part, "\""), "\"");

    if (key == "alpha_base") {
      double d = 0.0;
      if (absl::SimpleAtod(val_str, &d) && std::isfinite(d)) {
        parsed.alpha_base = d;
        has_alpha_base = true;
      }
    } else if (key == "anchor_alpha") {
      double d = 0.0;
      if (absl::SimpleAtod(val_str, &d) && std::isfinite(d)) {
        parsed.anchor_alpha = d;
        has_anchor_alpha = true;
      }
    } else if (key == "update_count") {
      uint64_t u = 0;
      if (absl::SimpleAtoi(val_str, &u)) {
        parsed.update_count = u;
      }
    } else if (key == "last_updated") {
      parsed.last_updated = std::string(val_str);
    }
  }

  if (!has_alpha_base || !has_anchor_alpha) {
    return false;
  }
  *out = parsed;
  return true;
}

}  // namespace

std::string GruConfigManager::ResolveProfileAlphaStateFilePath(
    const std::string& profile_name,
    const std::string& explicit_dir) {
  const std::string prof = NormalizeAlphaProfileName(profile_name);
  const std::string filename =
      (prof == "default") ? "gru_alpha.json" : ("gru_alpha_" + prof + ".json");

  if (!explicit_dir.empty()) {
    return FileUtil::JoinPath(ExpandTilde(explicit_dir), filename);
  }
  if (IsInTestEnvironment()) {
    const std::string test_profile_dir = SystemUtil::GetUserProfileDirectory();
    if (!test_profile_dir.empty()) {
      std::error_code ec;
      if (std::filesystem::exists(test_profile_dir, ec) ||
          std::filesystem::create_directories(test_profile_dir, ec)) {
        return FileUtil::JoinPath(test_profile_dir, filename);
      }
    }
    if (const char* test_tmpdir = std::getenv("TEST_TMPDIR")) {
      if (test_tmpdir[0] != '\0') {
        return FileUtil::JoinPath(test_tmpdir, filename);
      }
    }
    return "";
  }

  MigrateLegacyFilesOnce();
  const auto dirs = GetUserProfileCandidateDirs();
  std::error_code ec;
  for (const auto& dir : dirs) {
    const std::string p = FileUtil::JoinPath(dir, filename);
    if (std::filesystem::exists(p, ec)) {
      return p;
    }
  }
  if (!dirs.empty()) {
    return FileUtil::JoinPath(dirs.front(), filename);
  }
  return "";
}

double GruConfigManager::ClampAutoAlphaBase(double alpha_base,
                                            double anchor_alpha) {
  if (!std::isfinite(anchor_alpha) || anchor_alpha <= 0.0) {
    return 0.0;
  }
  if (!std::isfinite(alpha_base)) {
    return anchor_alpha;
  }
  return std::clamp(alpha_base, 0.25 * anchor_alpha, 2.5 * anchor_alpha);
}

GruAlphaState GruConfigManager::LoadAlphaState(
    const std::string& profile_name,
    double anchor_alpha,
    const std::string& explicit_path) {
  GruAlphaState fallback;
  fallback.alpha_base = anchor_alpha;
  fallback.anchor_alpha = anchor_alpha;
  fallback.update_count = 0;

  if (!std::isfinite(anchor_alpha) || anchor_alpha <= 0.0) {
    return fallback;
  }

  const std::string path = ResolveAlphaTargetPath(profile_name, explicit_path);
  if (path.empty()) {
    return fallback;
  }

  absl::MutexLock lock(GetAlphaStateMutex());
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    return fallback;
  }

  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return fallback;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();

  GruAlphaState parsed;
  if (!ParseAlphaStateJson(ss.str(), &parsed)) {
    return fallback;
  }
  if (parsed.anchor_alpha <= 0.0 ||
      std::abs(parsed.anchor_alpha - anchor_alpha) > 1e-4) {
    return fallback;
  }

  parsed.alpha_base = ClampAutoAlphaBase(parsed.alpha_base, anchor_alpha);
  parsed.anchor_alpha = anchor_alpha;
  return parsed;
}

bool GruConfigManager::SaveAlphaState(const std::string& profile_name,
                                      const GruAlphaState& state,
                                      const std::string& explicit_path) {
  if (!std::isfinite(state.anchor_alpha) || state.anchor_alpha <= 0.0) {
    return false;
  }
  const std::string path = ResolveAlphaTargetPath(profile_name, explicit_path);
  if (path.empty()) {
    return false;
  }

  const std::string prof = NormalizeAlphaProfileName(profile_name);
  const double clamped_base =
      ClampAutoAlphaBase(state.alpha_base, state.anchor_alpha);
  const std::string ts =
      state.last_updated.empty() ? GetAlphaTimestampString() : state.last_updated;
  const std::string json = absl::StrFormat(
      "{\n"
      "  \"version\": 1,\n"
      "  \"profile\": \"%s\",\n"
      "  \"alpha_base\": %.4f,\n"
      "  \"anchor_alpha\": %.4f,\n"
      "  \"update_count\": %u,\n"
      "  \"last_updated\": \"%s\"\n"
      "}\n",
      prof, clamped_base, state.anchor_alpha, state.update_count,
      EscapeJsonString(ts));

  absl::MutexLock lock(GetAlphaStateMutex());
  return WriteFileAtomicallyLocked(path, json);
}

bool GruConfigManager::ResetAlphaState(const std::string& profile_name,
                                       const std::string& explicit_path) {
  const std::string path = ResolveAlphaTargetPath(profile_name, explicit_path);
  if (path.empty()) {
    return true;
  }
  absl::MutexLock lock(GetAlphaStateMutex());
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return !ec;
}

}  // namespace config
}  // namespace mozc
