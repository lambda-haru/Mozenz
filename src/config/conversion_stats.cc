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

#include "config/conversion_stats.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "config/gru_config.h"

namespace mozc {
namespace config {
namespace {

constexpr uint32_t kFlushBatchThreshold = 8;
constexpr absl::Duration kFlushInterval = absl::Seconds(5);

bool IsInTestEnvironment() {
  const char* test_tmpdir = std::getenv("TEST_TMPDIR");
  return test_tmpdir != nullptr && test_tmpdir[0] != '\0';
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
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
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

std::string UnescapeJsonString(absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    if (input[i] == '\\' && i + 1 < input.size()) {
      ++i;
      switch (input[i]) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        default:
          out.push_back(input[i]);
          break;
      }
    } else {
      out.push_back(input[i]);
    }
  }
  return out;
}

std::string SanitizeTsvField(absl::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (char c : input) {
    if (c == '\t' || c == '\r' || c == '\n') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string GetCurrentTimestampString() {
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

std::string GetPrimaryUserProfileDirectory() {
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
#elif defined(__APPLE__)
  if (const char* home = std::getenv("HOME")) {
    add_unique(FileUtil::JoinPath(home, "Library/Application Support/Mozenz"));
    add_unique(FileUtil::JoinPath(home, ".config/mozenz"));
  }
#else
  if (const char* userprofile = std::getenv("USERPROFILE")) {
    add_unique(FileUtil::JoinPath(userprofile, "AppData/LocalLow/Mozenz"));
  }
#endif

  if (!dirs.empty()) {
    return dirs.front();
  }
  return "";
}

struct FileStatInfo {
  bool exists = false;
  int64_t mtime_ticks = -1;
  uintmax_t size = 0;

  bool operator==(const FileStatInfo& o) const {
    return exists == o.exists && mtime_ticks == o.mtime_ticks && size == o.size;
  }
};

FileStatInfo StatFile(const std::string& path) {
  FileStatInfo info;
  if (path.empty()) {
    return info;
  }
  std::error_code ec;
  if (!std::filesystem::exists(path, ec) || ec) {
    return info;
  }
  info.exists = true;
  const auto ftime = std::filesystem::last_write_time(path, ec);
  if (!ec) {
    info.mtime_ticks = static_cast<int64_t>(ftime.time_since_epoch().count());
  }
  const auto sz = std::filesystem::file_size(path, ec);
  if (!ec) {
    info.size = sz;
  }
  return info;
}

struct CachedStatsEntry {
  ConversionStats stats;
  FileStatInfo last_disk_stat;
  absl::Time last_flush_time = absl::InfinitePast();
  uint32_t pending_updates = 0;
  bool dirty = false;
  bool corrupt_on_disk = false;
};

struct StatsRuntimeState {
  absl::Mutex mutex;
  absl::flat_hash_map<std::string, CachedStatsEntry> cache;
  bool atexit_registered = false;
};

StatsRuntimeState& GetStatsState() {
  static absl::NoDestructor<StatsRuntimeState> state;
  return *state;
}

enum class DiskLoadStatus {
  kOk,
  kMissing,
  kReadError,
  kCorrupt,
};

DiskLoadStatus LoadStatsFromDiskUnlocked(const std::string& path,
                                         ConversionStats* out_stats,
                                         FileStatInfo* out_stat) {
  *out_stats = ConversionStats();
  *out_stat = StatFile(path);
  if (!out_stat->exists) {
    return DiskLoadStatus::kMissing;
  }

  std::ifstream ifs(path);
  if (!ifs) {
    return DiskLoadStatus::kReadError;
  }
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string content = ss.str();
  if (absl::StripAsciiWhitespace(content).empty()) {
    return DiskLoadStatus::kMissing;
  }
  if (!ConversionStatsManager::FromJson(content, out_stats)) {
    return DiskLoadStatus::kCorrupt;
  }
  return DiskLoadStatus::kOk;
}

bool WriteStatsToDiskUnlocked(const std::string& path,
                              const ConversionStats& stats,
                              FileStatInfo* out_stat) {
  if (path.empty()) {
    return false;
  }

  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path(), ec);
  }

  const std::string tmp_path = MakeUniqueTempPath(path);
  {
    std::ofstream ofs(tmp_path, std::ios::trunc);
    if (!ofs) {
      return false;
    }
    ofs << ConversionStatsManager::ToJson(stats);
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      std::filesystem::remove(tmp_path, ec);
      return false;
    }
  }

  std::filesystem::rename(tmp_path, path, ec);
  if (ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return false;
  }
  if (out_stat != nullptr) {
    *out_stat = StatFile(path);
  }
  return true;
}

void RegisterAtExitFlushLocked(StatsRuntimeState& state) {
  if (!state.atexit_registered) {
    state.atexit_registered = true;
    std::atexit([]() { ConversionStatsManager::FlushPendingStats(); });
  }
}

CachedStatsEntry& GetOrLoadEntryLocked(StatsRuntimeState& state,
                                       const std::string& path) {
  auto it = state.cache.find(path);
  if (it != state.cache.end()) {
    if (!it->second.dirty) {
      const FileStatInfo cur_stat = StatFile(path);
      if (!(cur_stat == it->second.last_disk_stat)) {
        ConversionStats loaded;
        FileStatInfo loaded_stat;
        const DiskLoadStatus status =
            LoadStatsFromDiskUnlocked(path, &loaded, &loaded_stat);
        it->second.last_disk_stat = loaded_stat;
        if (status == DiskLoadStatus::kOk ||
            status == DiskLoadStatus::kMissing) {
          it->second.stats = std::move(loaded);
          it->second.corrupt_on_disk = false;
        } else {
          it->second.corrupt_on_disk = true;
        }
      }
    }
    return it->second;
  }

  CachedStatsEntry entry;
  const DiskLoadStatus status =
      LoadStatsFromDiskUnlocked(path, &entry.stats, &entry.last_disk_stat);
  entry.corrupt_on_disk =
      (status == DiskLoadStatus::kCorrupt || status == DiskLoadStatus::kReadError);
  auto [ins_it, _] = state.cache.emplace(path, std::move(entry));
  return ins_it->second;
}

void MaybeFlushEntryLocked(StatsRuntimeState& state, const std::string& path,
                           CachedStatsEntry& entry, bool force) {
  if (!entry.dirty || path.empty()) {
    return;
  }
  if (entry.corrupt_on_disk && !force) {
    return;
  }
  const absl::Time now = absl::Now();
  if (!force && entry.pending_updates < kFlushBatchThreshold &&
      entry.last_flush_time != absl::InfinitePast() &&
      (now - entry.last_flush_time) < kFlushInterval) {
    return;
  }
  if (entry.corrupt_on_disk) {
    // Do not overwrite an existing corrupt stats file with partial/zeroed data.
    return;
  }
  FileStatInfo saved_stat;
  if (WriteStatsToDiskUnlocked(path, entry.stats, &saved_stat)) {
    entry.last_disk_stat = saved_stat;
    entry.last_flush_time = now;
    entry.pending_updates = 0;
    entry.dirty = false;
  }
}

void AppendHistoryLogLocked(absl::string_view type, bool is_top1,
                            size_t segment_count, size_t char_count,
                            absl::string_view key, absl::string_view value,
                            const std::string& explicit_path) {
  const std::string history_path = ConversionStatsManager::ResolveHistoryLogFilePath(
      explicit_path.empty() ? "" : explicit_path + ".history.tsv");
  if (history_path.empty()) {
    return;
  }

  std::error_code ec;
  const std::filesystem::path p(history_path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path(), ec);
  }

  const bool file_exists = std::filesystem::exists(history_path, ec) && !ec;
  std::ofstream ofs(history_path, std::ios::app);
  if (!ofs) {
    return;
  }

  if (!file_exists) {
    ofs << "timestamp\ttype\ttop1\tsegments\tcharacters\tkey\tvalue\n";
  }

  ofs << GetCurrentTimestampString() << "\t"
      << SanitizeTsvField(type) << "\t"
      << (is_top1 ? "1" : "0") << "\t"
      << segment_count << "\t"
      << char_count << "\t"
      << SanitizeTsvField(key) << "\t"
      << SanitizeTsvField(value) << "\n";
}

}  // namespace

std::string ConversionStatsManager::ResolveStatsFilePath(
    const std::string& user_specified, bool allow_in_test) {
  if (!user_specified.empty()) {
    return ExpandTilde(user_specified);
  }
  if (IsInTestEnvironment()) {
    if (!allow_in_test) {
      const char* test_tmpdir = std::getenv("TEST_TMPDIR");
      if (test_tmpdir != nullptr && test_tmpdir[0] != '\0') {
        return FileUtil::JoinPath(test_tmpdir, "conversion_stats.json");
      }
      return "";
    }
    const std::string profile_dir = SystemUtil::GetUserProfileDirectory();
    if (!profile_dir.empty()) {
      return FileUtil::JoinPath(profile_dir, "conversion_stats.json");
    }
    const char* test_tmpdir = std::getenv("TEST_TMPDIR");
    if (test_tmpdir != nullptr && test_tmpdir[0] != '\0') {
      return FileUtil::JoinPath(test_tmpdir, "conversion_stats.json");
    }
    return "";
  }
  const std::string dir = GetPrimaryUserProfileDirectory();
  if (dir.empty()) {
    return "";
  }
  return FileUtil::JoinPath(dir, "conversion_stats.json");
}

std::string ConversionStatsManager::ResolveHistoryLogFilePath(
    const std::string& user_specified, bool allow_in_test) {
  if (!user_specified.empty()) {
    return ExpandTilde(user_specified);
  }
  if (IsInTestEnvironment()) {
    if (!allow_in_test) {
      const char* test_tmpdir = std::getenv("TEST_TMPDIR");
      if (test_tmpdir != nullptr && test_tmpdir[0] != '\0') {
        return FileUtil::JoinPath(test_tmpdir, "conversion_history.tsv");
      }
      return "";
    }
    const std::string profile_dir = SystemUtil::GetUserProfileDirectory();
    if (!profile_dir.empty()) {
      return FileUtil::JoinPath(profile_dir, "conversion_history.tsv");
    }
    const char* test_tmpdir = std::getenv("TEST_TMPDIR");
    if (test_tmpdir != nullptr && test_tmpdir[0] != '\0') {
      return FileUtil::JoinPath(test_tmpdir, "conversion_history.tsv");
    }
    return "";
  }
  const std::string dir = GetPrimaryUserProfileDirectory();
  if (dir.empty()) {
    return "";
  }
  return FileUtil::JoinPath(dir, "conversion_history.tsv");
}

std::string ConversionStatsManager::ToJson(const ConversionStats& stats) {
  std::string ts = stats.last_updated;
  if (ts.empty()) {
    ts = GetCurrentTimestampString();
  }
  return absl::StrFormat(
      "{\n"
      "  \"version\": 1,\n"
      "  \"last_updated\": \"%s\",\n"
      "  \"live_conversion\": {\n"
      "    \"commit_count\": %u,\n"
      "    \"fallback_to_space_count\": %u,\n"
      "    \"total_segments\": %u,\n"
      "    \"total_characters\": %u,\n"
      "    \"accuracy_rate\": %.4f\n"
      "  },\n"
      "  \"space_conversion\": {\n"
      "    \"commit_count\": %u,\n"
      "    \"top1_commit_count\": %u,\n"
      "    \"total_segments\": %u,\n"
      "    \"top1_segments\": %u,\n"
      "    \"resized_commit_count\": %u,\n"
      "    \"total_characters\": %u,\n"
      "    \"commit_accuracy_rate\": %.4f,\n"
      "    \"segment_accuracy_rate\": %.4f\n"
      "  },\n"
      "  \"overall\": {\n"
      "    \"total_commits\": %u,\n"
      "    \"total_characters\": %u,\n"
      "    \"overall_accuracy_rate\": %.4f\n"
      "  },\n"
      "  \"neural_routing\": {\n"
      "    \"zenzai_used_count\": %u,\n"
      "    \"gru_used_count\": %u,\n"
      "    \"zenzai_speculative_hit_count\": %u,\n"
      "    \"zenzai_timeout_count\": %u\n"
      "  }\n"
      "}\n",
      EscapeJsonString(ts),
      stats.live.commit_count,
      stats.live.fallback_to_space_count,
      stats.live.total_segments,
      stats.live.total_characters,
      stats.live.AccuracyRate(),
      stats.space.commit_count,
      stats.space.top1_commit_count,
      stats.space.total_segments,
      stats.space.top1_segments,
      stats.space.resized_commit_count,
      stats.space.total_characters,
      stats.space.CommitAccuracyRate(),
      stats.space.SegmentAccuracyRate(),
      stats.TotalCommits(),
      stats.TotalCharacters(),
      stats.OverallAccuracyRate(),
      stats.routing.zenzai_used_count,
      stats.routing.gru_used_count,
      stats.routing.zenzai_speculative_hit_count,
      stats.routing.zenzai_timeout_count);
}

bool ConversionStatsManager::FromJson(absl::string_view json,
                                      ConversionStats* stats) {
  if (stats == nullptr) {
    return false;
  }
  *stats = ConversionStats();

  const absl::string_view trimmed = absl::StripAsciiWhitespace(json);
  if (trimmed.size() < 2 || trimmed.front() != '{' || trimmed.back() != '}') {
    return false;
  }

  // Validate basic brace balance outside quoted strings.
  int brace_depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (char c : trimmed) {
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      ++brace_depth;
    } else if (c == '}') {
      --brace_depth;
      if (brace_depth < 0) {
        return false;
      }
    }
  }
  if (in_string || brace_depth != 0) {
    return false;
  }

  bool recognized_any = false;
  std::string current_section;
  for (absl::string_view line : absl::StrSplit(trimmed, '\n')) {
    line = absl::StripAsciiWhitespace(line);
    if (line.empty()) continue;

    if (line == "}" || line == "},") {
      current_section.clear();
      continue;
    }

    if (line.find("\"live_conversion\"") != absl::string_view::npos) {
      current_section = "live";
      recognized_any = true;
      continue;
    } else if (line.find("\"space_conversion\"") != absl::string_view::npos) {
      current_section = "space";
      recognized_any = true;
      continue;
    } else if (line.find("\"overall\"") != absl::string_view::npos) {
      current_section = "overall";
      recognized_any = true;
      continue;
    } else if (line.find("\"neural_routing\"") != absl::string_view::npos) {
      current_section = "routing";
      recognized_any = true;
      continue;
    }

    const auto colon_pos = line.find(':');
    if (colon_pos == absl::string_view::npos) {
      continue;
    }

    absl::string_view key_part =
        absl::StripAsciiWhitespace(line.substr(0, colon_pos));
    absl::string_view val_part =
        absl::StripAsciiWhitespace(line.substr(colon_pos + 1));
    bool ends_section = false;
    while (!val_part.empty() && (val_part.back() == ',' || val_part.back() == '}')) {
      if (val_part.back() == '}') {
        ends_section = true;
      }
      val_part.remove_suffix(1);
      val_part = absl::StripAsciiWhitespace(val_part);
    }

    const absl::string_view key =
        absl::StripPrefix(absl::StripSuffix(key_part, "\""), "\"");
    const absl::string_view val_str =
        absl::StripPrefix(absl::StripSuffix(val_part, "\""), "\"");

    if (key == "version") {
      recognized_any = true;
    } else if (key == "last_updated") {
      stats->last_updated = UnescapeJsonString(val_str);
      recognized_any = true;
    } else {
      uint64_t val_u64 = 0;
      const bool parsed_u64 = absl::SimpleAtoi(val_str, &val_u64);
      if (parsed_u64) {
        if (current_section == "live") {
          if (key == "commit_count") {
            stats->live.commit_count = val_u64;
            recognized_any = true;
          } else if (key == "fallback_to_space_count") {
            stats->live.fallback_to_space_count = val_u64;
            recognized_any = true;
          } else if (key == "total_segments") {
            stats->live.total_segments = val_u64;
            recognized_any = true;
          } else if (key == "total_characters") {
            stats->live.total_characters = val_u64;
            recognized_any = true;
          }
        } else if (current_section == "space") {
          if (key == "commit_count") {
            stats->space.commit_count = val_u64;
            recognized_any = true;
          } else if (key == "top1_commit_count") {
            stats->space.top1_commit_count = val_u64;
            recognized_any = true;
          } else if (key == "total_segments") {
            stats->space.total_segments = val_u64;
            recognized_any = true;
          } else if (key == "top1_segments") {
            stats->space.top1_segments = val_u64;
            recognized_any = true;
          } else if (key == "resized_commit_count") {
            stats->space.resized_commit_count = val_u64;
            recognized_any = true;
          } else if (key == "total_characters") {
            stats->space.total_characters = val_u64;
            recognized_any = true;
          }
        } else if (current_section == "routing") {
          if (key == "zenzai_used_count") {
            stats->routing.zenzai_used_count = val_u64;
            recognized_any = true;
          } else if (key == "gru_used_count") {
            stats->routing.gru_used_count = val_u64;
            recognized_any = true;
          } else if (key == "zenzai_speculative_hit_count") {
            stats->routing.zenzai_speculative_hit_count = val_u64;
            recognized_any = true;
          } else if (key == "zenzai_timeout_count") {
            stats->routing.zenzai_timeout_count = val_u64;
            recognized_any = true;
          }
        }
      }
    }

    if (ends_section) {
      current_section.clear();
    }
  }

  return recognized_any;
}

ConversionStats ConversionStatsManager::LoadStats(
    const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  if (path.empty()) {
    return ConversionStats();
  }
  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  CachedStatsEntry& entry = GetOrLoadEntryLocked(state, path);
  if (entry.dirty) {
    MaybeFlushEntryLocked(state, path, entry, /*force=*/true);
  }
  return entry.stats;
}

bool ConversionStatsManager::SaveStats(const ConversionStats& stats,
                                       const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  if (path.empty()) {
    return false;
  }
  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  FileStatInfo saved_stat;
  if (!WriteStatsToDiskUnlocked(path, stats, &saved_stat)) {
    return false;
  }
  CachedStatsEntry& entry = state.cache[path];
  entry.stats = stats;
  entry.last_disk_stat = saved_stat;
  entry.last_flush_time = absl::Now();
  entry.pending_updates = 0;
  entry.dirty = false;
  entry.corrupt_on_disk = false;
  return true;
}

bool ConversionStatsManager::ResetStats(const std::string& explicit_path) {
  ConversionStats empty_stats;
  empty_stats.last_updated = GetCurrentTimestampString();
  return SaveStats(empty_stats, explicit_path);
}

void ConversionStatsManager::FlushPendingStats() {
  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  for (auto& [path, entry] : state.cache) {
    MaybeFlushEntryLocked(state, path, entry, /*force=*/true);
  }
}

void ConversionStatsManager::RecordLiveConversionCommit(
    size_t segment_count,
    size_t char_count,
    absl::string_view key,
    absl::string_view value,
    const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  const bool log_history = GruConfigManager::IsConversionHistoryLogEnabled(false);

  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  RegisterAtExitFlushLocked(state);
  if (!path.empty()) {
    CachedStatsEntry& entry = GetOrLoadEntryLocked(state, path);
    entry.stats.live.commit_count += 1;
    entry.stats.live.total_segments += segment_count;
    entry.stats.live.total_characters += char_count;
    entry.stats.last_updated = GetCurrentTimestampString();
    entry.dirty = true;
    ++entry.pending_updates;
    MaybeFlushEntryLocked(state, path, entry, /*force=*/false);
  }

  if (log_history) {
    AppendHistoryLogLocked("LIVE", true, segment_count, char_count, key, value,
                           explicit_path);
  }
}

void ConversionStatsManager::RecordLiveConversionFallbackToSpace(
    size_t char_count,
    absl::string_view key,
    const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  const bool log_history = GruConfigManager::IsConversionHistoryLogEnabled(false);

  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  RegisterAtExitFlushLocked(state);
  if (!path.empty()) {
    CachedStatsEntry& entry = GetOrLoadEntryLocked(state, path);
    entry.stats.live.fallback_to_space_count += 1;
    entry.stats.last_updated = GetCurrentTimestampString();
    entry.dirty = true;
    ++entry.pending_updates;
    MaybeFlushEntryLocked(state, path, entry, /*force=*/false);
  }

  if (log_history) {
    AppendHistoryLogLocked("LIVE_FALLBACK", false, 0, char_count, key, "",
                           explicit_path);
  }
}

void ConversionStatsManager::RecordSpaceConversionCommit(
    size_t segment_count,
    size_t top1_segment_count,
    bool is_top1_commit,
    bool was_resized,
    size_t char_count,
    absl::string_view key,
    absl::string_view value,
    const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  const bool log_history = GruConfigManager::IsConversionHistoryLogEnabled(false);

  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  RegisterAtExitFlushLocked(state);
  if (!path.empty()) {
    CachedStatsEntry& entry = GetOrLoadEntryLocked(state, path);
    entry.stats.space.commit_count += 1;
    if (is_top1_commit) {
      entry.stats.space.top1_commit_count += 1;
    }
    entry.stats.space.total_segments += segment_count;
    entry.stats.space.top1_segments += top1_segment_count;
    if (was_resized) {
      entry.stats.space.resized_commit_count += 1;
    }
    entry.stats.space.total_characters += char_count;
    entry.stats.last_updated = GetCurrentTimestampString();
    entry.dirty = true;
    ++entry.pending_updates;
    MaybeFlushEntryLocked(state, path, entry, /*force=*/false);
  }

  if (log_history) {
    AppendHistoryLogLocked("SPACE", is_top1_commit, segment_count, char_count,
                           key, value, explicit_path);
  }
}

void ConversionStatsManager::RecordNeuralEngineUsage(
    bool used_zenzai,
    bool speculative_hit,
    bool timed_out,
    const std::string& explicit_path) {
  const std::string path = ResolveStatsFilePath(explicit_path);
  if (path.empty()) {
    return;
  }
  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  RegisterAtExitFlushLocked(state);
  CachedStatsEntry& entry = GetOrLoadEntryLocked(state, path);
  if (used_zenzai) {
    entry.stats.routing.zenzai_used_count += 1;
    if (speculative_hit) {
      entry.stats.routing.zenzai_speculative_hit_count += 1;
    }
  } else {
    entry.stats.routing.gru_used_count += 1;
  }
  if (timed_out) {
    entry.stats.routing.zenzai_timeout_count += 1;
  }
  entry.stats.last_updated = GetCurrentTimestampString();
  entry.dirty = true;
  ++entry.pending_updates;
  MaybeFlushEntryLocked(state, path, entry, /*force=*/false);
}

void ConversionStatsManager::AppendHistoryLog(
    absl::string_view type,
    bool is_top1,
    size_t segment_count,
    size_t char_count,
    absl::string_view key,
    absl::string_view value,
    const std::string& explicit_path) {
  StatsRuntimeState& state = GetStatsState();
  absl::MutexLock lock(state.mutex);
  AppendHistoryLogLocked(type, is_top1, segment_count, char_count, key, value,
                         explicit_path);
}

}  // namespace config
}  // namespace mozc
