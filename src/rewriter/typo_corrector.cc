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

#include "rewriter/typo_corrector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "base/japanese_util.h"
#include "base/strings/unicode.h"
#include "base/util.h"
#include "composer/composer.h"
#include "composer/table.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/converter_util.h"
#include "converter/immutable_converter_interface.h"
#include "converter/inner_segment.h"
#include "converter/segments.h"
#include "dictionary/dictionary_interface.h"
#include "dictionary/dictionary_token.h"
#include "dictionary/english_dictionary.h"
#include "gru_scorer/charindex.hh"
#include "gru_scorer/gru_model.hh"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "request/options.h"
#include "rewriter/embedded_english_dictionary_data.inc"

namespace mozc {
namespace {

constexpr size_t kMaxWindowHiraganaChars = 16;
constexpr size_t kMaxWindowRawChars = 32;
constexpr size_t kMaxPrefixContextChars = 32;
constexpr size_t kMaxInsertedCandidatesPerSpan = 4;
constexpr size_t kMaxInsertedCandidatesStructuralConv = 8;
constexpr size_t kMaxReadingsStructuralConv = 5;
constexpr size_t kMaxAltSpanCandidatesConv = 2;
constexpr size_t kMaxSurfaceOptionsPerReading = 6;
constexpr size_t kMaxTokensPerDictKey = 64;
constexpr int32_t kDictTokenBoundaryPenalty = 3500;
constexpr double kMaxNeighborRadius = 1.5;
constexpr double kStage2ContextMinSuggestMargin = 450.0;
constexpr size_t kMaxDictFilterCandidatesConv = 72;
constexpr size_t kMaxDictFilterCandidatesStructuralConv = 96;
constexpr size_t kMaxDictFilterCandidatesStage2 = 160;
constexpr size_t kMaxDictFilterCandidatesLive = 64;
constexpr size_t kMaxMultiWidthCharsConv = 14;
constexpr size_t kMaxMultiWidthCharsLive = 10;
constexpr size_t kMaxSpanCacheEntries = 64;
constexpr double kLiveStage2LogProbCap = -3.40;

struct KeyCoord {
  float x = -1.0f;
  float y = -1.0f;
  bool valid = false;
};

struct KeyNeighbor {
  char key = '\0';
  double dist = 0.0;
};

struct PhysicalKeyboardMap {
  std::array<KeyCoord, 128> coords{};
  std::array<std::vector<KeyNeighbor>, 128> neighbors{};

  double Distance(char a, char b) const {
    const unsigned char ua = static_cast<unsigned char>(
        absl::ascii_tolower(static_cast<unsigned char>(a)));
    const unsigned char ub = static_cast<unsigned char>(
        absl::ascii_tolower(static_cast<unsigned char>(b)));
    if (ua >= 128 || ub >= 128) {
      return 100.0;
    }
    const KeyCoord ca = coords[ua];
    const KeyCoord cb = coords[ub];
    if (!ca.valid || !cb.valid) {
      return 100.0;
    }
    if (ua == ub) {
      return 0.0;
    }
    const double dx = static_cast<double>(ca.x) - static_cast<double>(cb.x);
    const double dy = static_cast<double>(ca.y) - static_cast<double>(cb.y);
    return std::sqrt(dx * dx + dy * dy);
  }
};

std::string NormalizeLayoutName(absl::string_view layout) {
  std::string out = absl::AsciiStrToLower(absl::StripAsciiWhitespace(layout));
  if (out.empty()) {
    return "qwerty";
  }
  return out;
}

PhysicalKeyboardMap BuildPhysicalKeyboardMap(
    absl::string_view keyboard_layout,
    absl::string_view custom_keyboard_rows) {
  PhysicalKeyboardMap map;
  int registered_count = 0;
  auto set = [&](char ch, float x, float y) {
    const unsigned char u = static_cast<unsigned char>(
        absl::ascii_tolower(static_cast<unsigned char>(ch)));
    if (u >= 0x21 && u <= 0x7E) {
      if (!map.coords[u].valid) {
        ++registered_count;
      }
      map.coords[u] = KeyCoord{x, y, true};
    }
  };
  auto set_row = [&](absl::string_view row, float x_offset, float y) {
    for (size_t i = 0; i < row.size(); ++i) {
      if (row[i] == ' ' || row[i] == '\t') {
        continue;  // Allow blank spacing to skip a physical key slot.
      }
      set(row[i], x_offset + static_cast<float>(i), y);
    }
  };

  const std::string layout = NormalizeLayoutName(keyboard_layout);
  if (layout == "dvorak") {
    set_row("',.pyfgcrl/=", 0.0f, 1.0f);
    set_row("aoeuidhtns-", 0.25f, 2.0f);
    set_row(";qjkxbmwvz", 0.75f, 3.0f);
  } else if (layout == "colemak") {
    set_row("qwfpgjluy;[]", 0.0f, 1.0f);
    set_row("arstdhneio'", 0.25f, 2.0f);
    set_row("zxcvbkm,./", 0.75f, 3.0f);
    set('-', 10.5f, 0.0f);
  } else if (layout == "onishi") {
    set_row("qlu,.fwryp", 0.0f, 1.0f);
    set_row("eiao-ktnsh", 0.25f, 2.0f);
    set_row("zxcv;gdmjb/", 0.75f, 3.0f);
  } else if (layout == "custom" && !custom_keyboard_rows.empty()) {
    std::vector<std::string> rows;
    std::string cur;
    for (char ch : custom_keyboard_rows) {
      if (ch == '\r') {
        continue;
      }
      if (ch == '|' || ch == '\n') {
        rows.push_back(std::move(cur));
        cur.clear();
      } else {
        cur.push_back(ch);
      }
    }
    if (!cur.empty()) {
      rows.push_back(std::move(cur));
    }
    while (!rows.empty() && rows.back().empty()) {
      rows.pop_back();
    }
    if (rows.size() >= 4) {
      static constexpr std::array<float, 4> kStaggers = {-0.5f, 0.0f, 0.25f,
                                                         0.75f};
      for (size_t r = 0; r < 4; ++r) {
        set_row(rows[r], kStaggers[r], static_cast<float>(r));
      }
    } else {
      static constexpr std::array<float, 3> kStaggers = {0.0f, 0.25f, 0.75f};
      for (size_t r = 0; r < rows.size() && r < 3; ++r) {
        set_row(rows[r], kStaggers[r], static_cast<float>(r + 1));
      }
    }
  }

  if (registered_count < 5) {
    // Default / fallback: QWERTY.
    map = PhysicalKeyboardMap{};
    set_row("qwertyuiop[]", 0.0f, 1.0f);
    set_row("asdfghjkl;'", 0.25f, 2.0f);
    set_row("zxcvbnm,./", 0.75f, 3.0f);
    set('-', 10.5f, 0.0f);
  }

  for (int i = 0x21; i <= 0x7E; ++i) {
    if (!map.coords[i].valid) continue;
    for (int j = 0x21; j <= 0x7E; ++j) {
      if (i == j || !map.coords[j].valid) continue;
      const double dx =
          static_cast<double>(map.coords[i].x) - static_cast<double>(map.coords[j].x);
      const double dy =
          static_cast<double>(map.coords[i].y) - static_cast<double>(map.coords[j].y);
      const double d = std::sqrt(dx * dx + dy * dy);
      if (d <= kMaxNeighborRadius) {
        map.neighbors[i].push_back({static_cast<char>(j), d});
      }
    }
    std::sort(map.neighbors[i].begin(), map.neighbors[i].end(),
              [](const KeyNeighbor& x, const KeyNeighbor& y) {
                if (x.dist != y.dist) return x.dist < y.dist;
                return x.key < y.key;
              });
    if (map.neighbors[i].size() > 10) {
      map.neighbors[i].resize(10);
    }
  }
  return map;
}

std::shared_ptr<const PhysicalKeyboardMap> GetPhysicalKeyboardMap(
    absl::string_view keyboard_layout,
    absl::string_view custom_keyboard_rows) {
  const std::string norm_layout = NormalizeLayoutName(keyboard_layout);
  if (norm_layout == "qwerty") {
    static const absl::NoDestructor<std::shared_ptr<const PhysicalKeyboardMap>>
        kQwerty(std::make_shared<PhysicalKeyboardMap>(
            BuildPhysicalKeyboardMap("qwerty", "")));
    return *kQwerty;
  }
  const std::string cache_key =
      (norm_layout == "custom")
          ? absl::StrCat("custom\t", custom_keyboard_rows)
          : norm_layout;
  static absl::NoDestructor<absl::Mutex> kCacheMutex;
  static absl::NoDestructor<
      absl::flat_hash_map<std::string, std::shared_ptr<const PhysicalKeyboardMap>>>
      kCache;
  absl::MutexLock lock(*kCacheMutex);
  if (auto it = kCache->find(cache_key); it != kCache->end()) {
    return it->second;
  }
  if (kCache->size() >= 16) {
    kCache->clear();
  }
  auto built = std::make_shared<PhysicalKeyboardMap>(
      BuildPhysicalKeyboardMap(norm_layout, custom_keyboard_rows));
  kCache->emplace(cache_key, built);
  return built;
}

bool IsLowerAsciiAlpha(char ch) {
  return ch >= 'a' && ch <= 'z';
}

bool ProducesHiraganaOrKatakana(absl::string_view text) {
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) ||
        cp == U'ゔ' || cp == U'ヴ') {
      return true;
    }
  }
  return false;
}

struct TableProfile {
  bool case_sensitive = false;
  std::array<bool, 128> kana_input_chars{};
  std::array<bool, 128> symbol_kana_chars{};
  std::array<bool, 128> editable_symbol_kana_chars{};
  std::array<bool, 128> is_vowel_char{};
  std::vector<char> vowel_chars;
  std::array<bool, 128> sokuon_chars{};
  bool has_single_sokuon_rule = false;
  bool is_standard_vowels = false;
  bool has_custom_yoon_override = false;
  std::vector<char> custom_yoon_chars;
  std::array<bool, 128> is_custom_yoon_char{};
  absl::flat_hash_set<std::string> ambiguous_n_pendings;
  absl::flat_hash_map<std::string, std::vector<char>> next_chars_by_pending;
  absl::flat_hash_map<std::string, std::vector<char>>
      terminal_next_chars_by_pending;
  absl::flat_hash_map<std::string, std::vector<char>> yoon_chars_by_pending;
  uint64_t fingerprint = 14695981039346656037ULL;

  char NormalizeChar(char ch) const {
    return case_sensitive ? ch
                          : static_cast<char>(absl::ascii_tolower(
                                static_cast<unsigned char>(ch)));
  }

  bool IsEditableChar(char ch) const {
    const unsigned char u = static_cast<unsigned char>(ch);
    if (u >= 128) return false;
    if (!kana_input_chars[u]) return false;
    return absl::ascii_isalpha(u) || symbol_kana_chars[u] ||
           editable_symbol_kana_chars[u] || is_vowel_char[u] ||
           is_custom_yoon_char[u];
  }
};

TableProfile BuildTableProfile(const composer::Table& table,
                               absl::string_view custom_vowel_keys,
                               absl::string_view custom_yoon_keys) {
  TableProfile profile;
  profile.case_sensitive = table.case_sensitive();
  profile.fingerprint ^= profile.case_sensitive ? 0x9E3779B97F4A7C15ULL : 0ULL;
  profile.fingerprint *= 1099511628211ULL;

  std::vector<const composer::Entry*> entries;
  table.LookUpPredictiveAll("", &entries);
  std::sort(entries.begin(), entries.end(),
            [](const composer::Entry* a, const composer::Entry* b) {
              return a->input() < b->input();
            });

  auto mix_hash = [&](absl::string_view s) {
    for (unsigned char c : s) {
      profile.fingerprint ^= static_cast<uint64_t>(c);
      profile.fingerprint *= 1099511628211ULL;
    }
    profile.fingerprint ^= 0xFFULL;
    profile.fingerprint *= 1099511628211ULL;
  };

  std::array<bool, 128> auto_vowels{};
  absl::flat_hash_map<std::string, std::array<bool, 128>> next_seen;
  absl::flat_hash_map<std::string, std::array<bool, 128>> term_seen;

  for (const composer::Entry* entry : entries) {
    if (entry == nullptr) continue;
    const absl::string_view inp = entry->input();
    const absl::string_view res = entry->result();
    const absl::string_view pend = entry->pending();
    if (inp.empty()) continue;

    mix_hash(inp);
    mix_hash(res);
    mix_hash(pend);

    const bool has_kana = ProducesHiraganaOrKatakana(res);
    const bool has_choon = (res == "ー");
    if (!has_kana && !has_choon) {
      continue;
    }

    bool all_printable_ascii = true;
    std::string norm_inp;
    norm_inp.reserve(inp.size());
    for (unsigned char c : inp) {
      if (c < 0x21 || c > 0x7E) {
        all_printable_ascii = false;
        break;
      }
      norm_inp.push_back(profile.NormalizeChar(static_cast<char>(c)));
    }
    if (!all_printable_ascii) {
      continue;
    }

    for (char c : norm_inp) {
      profile.kana_input_chars[static_cast<unsigned char>(c)] = true;
    }

    if (!has_kana) {
      continue;
    }

    const unsigned char c0 = static_cast<unsigned char>(norm_inp[0]);
    if (!absl::ascii_isalpha(c0)) {
      profile.symbol_kana_chars[c0] = true;
    }
    for (char c : norm_inp) {
      const unsigned char cu = static_cast<unsigned char>(c);
      if (!absl::ascii_isalpha(cu)) {
        profile.editable_symbol_kana_chars[cu] = true;
      }
    }

    if (norm_inp.size() == 1 && pend.empty() &&
        (res == "あ" || res == "い" || res == "う" || res == "え" ||
         res == "お")) {
      auto_vowels[c0] = true;
    }

    if (norm_inp.size() == 2 && norm_inp[0] == norm_inp[1] && res == "っ") {
      profile.sokuon_chars[c0] = true;
    } else if (norm_inp.size() == 1 && pend.empty() && res == "っ") {
      profile.has_single_sokuon_rule = true;
    }

    if (res == "ん" && pend.empty() && table.HasSubRules(inp)) {
      profile.ambiguous_n_pendings.insert(norm_inp);
    }

    for (size_t len = 1; len < norm_inp.size(); ++len) {
      const std::string prefix = norm_inp.substr(0, len);
      const unsigned char next_c = static_cast<unsigned char>(norm_inp[len]);
      auto& seen_arr = next_seen[prefix];
      if (!seen_arr[next_c]) {
        seen_arr[next_c] = true;
        profile.next_chars_by_pending[prefix].push_back(
            static_cast<char>(next_c));
      }
      if (len + 1 == norm_inp.size() && pend.empty()) {
        auto& t_arr = term_seen[prefix];
        if (!t_arr[next_c]) {
          t_arr[next_c] = true;
          profile.terminal_next_chars_by_pending[prefix].push_back(
              static_cast<char>(next_c));
        }
      }
    }
  }

  // Vowels: manual override if provided, otherwise auto-detected from table.
  bool used_custom_vowels = false;
  for (unsigned char c : custom_vowel_keys) {
    if (c < 0x21 || c > 0x7E) continue;
    const char nc = profile.NormalizeChar(static_cast<char>(c));
    const unsigned char u = static_cast<unsigned char>(nc);
    if (!profile.is_vowel_char[u]) {
      profile.is_vowel_char[u] = true;
      profile.vowel_chars.push_back(nc);
      profile.kana_input_chars[u] = true;
      used_custom_vowels = true;
    }
  }
  if (!used_custom_vowels) {
    for (int i = 0x21; i <= 0x7E; ++i) {
      if (auto_vowels[i]) {
        profile.is_vowel_char[i] = true;
        profile.vowel_chars.push_back(static_cast<char>(i));
      }
    }
    if (profile.vowel_chars.empty()) {
      for (char v : {'a', 'e', 'i', 'o', 'u'}) {
        profile.is_vowel_char[static_cast<unsigned char>(v)] = true;
        profile.vowel_chars.push_back(v);
      }
    }
  }

  // Yoon / modifier keys: manual override if provided, otherwise auto-detected
  // per pending prefix from intermediate multi-char rules.
  for (unsigned char c : custom_yoon_keys) {
    if (c < 0x21 || c > 0x7E) continue;
    const char nc = profile.NormalizeChar(static_cast<char>(c));
    const unsigned char u = static_cast<unsigned char>(nc);
    if (!profile.is_custom_yoon_char[u]) {
      profile.is_custom_yoon_char[u] = true;
      profile.custom_yoon_chars.push_back(nc);
      profile.kana_input_chars[u] = true;
      profile.has_custom_yoon_override = true;
    }
  }
  if (!profile.has_custom_yoon_override) {
    for (const auto& [prefix, next_chars] : profile.next_chars_by_pending) {
      std::vector<char> mods;
      for (char c : next_chars) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (profile.is_vowel_char[u]) continue;
        if (prefix.size() == 1 && prefix[0] == c && profile.sokuon_chars[u]) {
          continue;
        }
        const std::string extended = absl::StrCat(prefix, absl::string_view(&c, 1));
        if (profile.next_chars_by_pending.contains(extended)) {
          mods.push_back(c);
        }
      }
      if (!mods.empty()) {
        profile.yoon_chars_by_pending.emplace(prefix, std::move(mods));
      }
    }
  }

  // Standard romaji check (used only to guard HiraganaToRomanji fallback).
  bool any_symbol_kana = false;
  for (bool b : profile.symbol_kana_chars) {
    if (b) {
      any_symbol_kana = true;
      break;
    }
  }
  auto lookup_is = [&](absl::string_view k, absl::string_view expected) {
    const composer::Entry* e = table.LookUp(k);
    return e != nullptr && e->result() == expected && e->pending().empty();
  };
  profile.is_standard_vowels =
      !used_custom_vowels && !any_symbol_kana &&
      profile.vowel_chars.size() == 5 &&
      lookup_is("a", "あ") && lookup_is("i", "い") && lookup_is("u", "う") &&
      lookup_is("e", "え") && lookup_is("o", "お") && lookup_is("ka", "か");

  return profile;
}

struct TableProfileCacheStore {
  struct CachedEntry {
    std::weak_ptr<const composer::Table> table_weak;
    std::string custom_vowel_keys;
    std::string custom_yoon_keys;
    std::shared_ptr<const TableProfile> profile;
  };
  absl::Mutex mutex;
  std::vector<CachedEntry> entries ABSL_GUARDED_BY(mutex);
};

TableProfileCacheStore* GetTableProfileCacheStore() {
  static absl::NoDestructor<TableProfileCacheStore> kStore;
  return kStore.get();
}

void ClearTableProfileCache() {
  TableProfileCacheStore* store = GetTableProfileCacheStore();
  absl::MutexLock lock(store->mutex);
  store->entries.clear();
}

std::shared_ptr<const TableProfile> GetCachedTableProfile(
    const std::shared_ptr<const composer::Table>& table,
    absl::string_view custom_vowel_keys, absl::string_view custom_yoon_keys) {
  if (!table) {
    return std::make_shared<TableProfile>();
  }
  TableProfileCacheStore* store = GetTableProfileCacheStore();

  {
    absl::MutexLock lock(store->mutex);
    for (auto it = store->entries.begin(); it != store->entries.end();) {
      auto locked = it->table_weak.lock();
      if (!locked) {
        it = store->entries.erase(it);
        continue;
      }
      if (locked == table && it->custom_vowel_keys == custom_vowel_keys &&
          it->custom_yoon_keys == custom_yoon_keys) {
        auto prof = it->profile;
        // Promote hit to back (LRU) so hot tables are not evicted by FIFO.
        if (std::next(it) != store->entries.end()) {
          auto entry = std::move(*it);
          store->entries.erase(it);
          store->entries.push_back(std::move(entry));
        }
        return prof;
      }
      ++it;
    }
  }

  auto built = std::make_shared<TableProfile>(
      BuildTableProfile(*table, custom_vowel_keys, custom_yoon_keys));

  {
    absl::MutexLock lock(store->mutex);
    for (auto it = store->entries.begin(); it != store->entries.end();) {
      auto locked = it->table_weak.lock();
      if (!locked) {
        it = store->entries.erase(it);
        continue;
      }
      if (locked == table && it->custom_vowel_keys == custom_vowel_keys &&
          it->custom_yoon_keys == custom_yoon_keys) {
        return it->profile;
      }
      ++it;
    }
    if (store->entries.size() >= 16) {
      store->entries.erase(store->entries.begin());
    }
    store->entries.push_back(TableProfileCacheStore::CachedEntry{
        table, std::string(custom_vowel_keys), std::string(custom_yoon_keys),
        built});
  }
  return built;
}

const dictionary::EnglishDictionary& GetSharedEnglishDictionary() {
  static const absl::NoDestructor<dictionary::EnglishDictionary> kDict([] {
    dictionary::EnglishDictionary dict;
    dict.LoadFromString(kEmbeddedEnglishDictionaryData);
    return dict;
  }());
  return *kDict;
}

bool IsKnownEnglishWord(absl::string_view raw_ascii) {
  if (raw_ascii.size() < 3) {
    return false;
  }
  std::string lower;
  lower.reserve(raw_ascii.size());
  for (unsigned char ch : raw_ascii) {
    if (!absl::ascii_isalpha(ch)) {
      return false;
    }
    lower.push_back(absl::ascii_tolower(ch));
  }
  if (GetSharedEnglishDictionary().HasWord(lower)) {
    return true;
  }
  if (lower.size() >= 6) {
    const auto& dict = GetSharedEnglishDictionary();
    for (size_t k = 3; k + 3 <= lower.size(); ++k) {
      if (k < 4 && lower.size() - k < 4) {
        continue;
      }
      if (dict.HasWord(absl::string_view(lower).substr(0, k)) &&
          dict.HasWord(absl::string_view(lower).substr(k))) {
        return true;
      }
    }
  }
  return false;
}

// Returns true when the full composer raw sequence clearly represents a URL,
// file path, email, code identifier (snake_case / camelCase / ALL_CAPS),
// dotted host/filename (e.g. config.ini, example.com), or alphanumeric token.
// Respects custom Romaji tables that assign '.' or '/' as kana input keys.
bool IsCodeOrUrlSessionRawFromSpans(
    absl::Span<const composer::ChunkSpan> spans, const TableProfile& profile) {
  if (spans.empty()) {
    return false;
  }
  std::string full_raw;
  for (const composer::ChunkSpan& sp : spans) {
    full_raw.append(sp.raw);
  }
  if (full_raw.empty()) {
    return false;
  }
  const bool slash_is_kana =
      profile.kana_input_chars[static_cast<unsigned char>('/')];
  const bool dot_is_kana =
      profile.kana_input_chars[static_cast<unsigned char>('.')];
  if (absl::StrContains(full_raw, "://") ||
      absl::StrContains(full_raw, "::") ||
      (!slash_is_kana && full_raw.find('/') != std::string::npos) ||
      full_raw.find('\\') != std::string::npos ||
      full_raw.find('@') != std::string::npos ||
      full_raw.find('_') != std::string::npos ||
      full_raw.find('~') != std::string::npos) {
    return true;
  }
  // Check contiguous non-whitespace runs for camelCase / ALL_CAPS / digits /
  // dotted identifiers like config.ini or example.com.
  const size_t len = full_raw.size();
  for (size_t i = 0; i < len; ++i) {
    const unsigned char c = static_cast<unsigned char>(full_raw[i]);
    if (absl::ascii_isdigit(c)) {
      const bool prev_alpha =
          (i > 0 && absl::ascii_isalpha(static_cast<unsigned char>(full_raw[i - 1])));
      const bool next_alpha =
          (i + 1 < len &&
           absl::ascii_isalpha(static_cast<unsigned char>(full_raw[i + 1])));
      if (prev_alpha || next_alpha) {
        return true;
      }
    } else if (c == '.' && !dot_is_kana) {
      const bool prev_alnum =
          (i > 0 && absl::ascii_isalnum(static_cast<unsigned char>(full_raw[i - 1])));
      const bool next_alnum =
          (i + 1 < len &&
           absl::ascii_isalnum(static_cast<unsigned char>(full_raw[i + 1])));
      if (prev_alnum && next_alnum) {
        return true;
      }
    } else if (!profile.case_sensitive && absl::ascii_isupper(c)) {
      const bool prev_alpha =
          (i > 0 && absl::ascii_isalpha(static_cast<unsigned char>(full_raw[i - 1])));
      const bool next_upper =
          (i + 1 < len &&
           absl::ascii_isupper(static_cast<unsigned char>(full_raw[i + 1])));
      if (prev_alpha || next_upper) {
        return true;
      }
    }
  }
  return false;
}

struct LongVowelHint {
  absl::string_view kana;
  double cost = 0.90;
};

// Returns the natural long-vowel kana following the last hiragana char.
LongVowelHint GetExpectedLongVowelKana(absl::string_view hiragana) {
  if (hiragana.empty()) {
    return {};
  }
  const size_t chars = Util::CharsLen(hiragana);
  if (chars == 0) {
    return {};
  }
  const absl::string_view last_str = Util::Utf8SubString(hiragana, chars - 1, 1);
  ConstChar32Iterator iter(last_str);
  if (iter.Done()) {
    return {};
  }
  switch (iter.Get()) {
    // o-row -> "う" (とうきょう, ほんとう, べんきょう, ありがとう)
    case U'お': case U'ぉ': case U'こ': case U'ご': case U'そ': case U'ぞ':
    case U'と': case U'ど': case U'の': case U'ほ': case U'ぼ': case U'ぽ':
    case U'も': case U'よ': case U'ょ': case U'ろ': case U'を':
      return {"う", 0.78};
    // e-row -> "い" (せつめい, せんせい, けいさん)
    case U'え': case U'ぇ': case U'け': case U'げ': case U'せ': case U'ぜ':
    case U'て': case U'で': case U'ね': case U'へ': case U'べ': case U'ぺ':
    case U'め': case U'れ':
      return {"い", 0.82};
    // i-row -> "い"
    case U'い': case U'ぃ': case U'き': case U'ぎ': case U'し': case U'じ':
    case U'ち': case U'ぢ': case U'に': case U'ひ': case U'び': case U'ぴ':
    case U'み': case U'り':
      return {"い", 0.88};
    // u-row -> "う"
    case U'う': case U'ぅ': case U'く': case U'ぐ': case U'す': case U'ず':
    case U'つ': case U'づ': case U'ぬ': case U'ふ': case U'ぶ': case U'ぷ':
    case U'む': case U'ゆ': case U'ゅ': case U'る': case U'ゔ':
      return {"う", 0.88};
    // a-row -> "あ"
    case U'あ': case U'ぁ': case U'か': case U'が': case U'さ': case U'ざ':
    case U'た': case U'だ': case U'な': case U'は': case U'ば': case U'ぱ':
    case U'ま': case U'や': case U'ゃ': case U'ら': case U'わ':
      return {"あ", 0.90};
    default:
      return {};
  }
}

bool IsUnconvertedInputCodepoint(char32_t cp, const TableProfile& profile) {
  if ((cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z') ||
      (cp >= U'ａ' && cp <= U'ｚ') || (cp >= U'Ａ' && cp <= U'Ｚ')) {
    return true;
  }
  char ascii = '\0';
  if (cp >= 0x21 && cp <= 0x7E) {
    ascii = static_cast<char>(cp);
  } else if (cp >= 0xFF01 && cp <= 0xFF5E) {
    ascii = static_cast<char>(cp - 0xFEE0);
  }
  if (ascii != '\0') {
    const unsigned char u =
        static_cast<unsigned char>(profile.NormalizeChar(ascii));
    if (u < 128 && profile.symbol_kana_chars[u]) {
      return true;
    }
  }
  return false;
}

bool EndsWithIncompleteRomajiFrontier(absl::string_view text,
                                      const TableProfile& profile) {
  bool saw_input_tail = false;
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (IsUnconvertedInputCodepoint(cp, profile)) {
      saw_input_tail = true;
    } else if (cp == U'ん' || cp == U'っ') {
      // Keep saw_input_tail: e.g. "tん" or "tっ" right before pending kana
      // hasn't closed a syllable yet.
    } else {
      saw_input_tail = false;
    }
  }
  return saw_input_tail;
}

bool ContainsUnconvertedInputKey(absl::string_view text,
                                 const TableProfile& profile) {
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    if (IsUnconvertedInputCodepoint(iter.Get(), profile)) {
      return true;
    }
  }
  return false;
}

bool IsKanaLetterCodepoint(char32_t cp) {
  return (cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA);
}

// Strict Top-1 promotion predicate:
// Requires at least one hiragana/katakana letter in `text` AND at least one
// isolated lowercase Latin run of length 1 (e.g. "てsと", "hれ", "tんき") or
// length 2 with no vowel keys (e.g. "きょうはshれ", "tsくえ", "twんき").
// Rejects any uppercase Latin letter ("C言語", "PR作成", "AI技術", "X投稿"),
// any 3+ consecutive Latin letters ("tokyo", "docker"), pure-ASCII spans with
// no kana ("pr", "cd", "js"), custom-table symbols ("．"), and "っっ".
bool HasObviousIsolatedAlphabetTypoForProfile(absl::string_view text,
                                              const TableProfile& profile) {
  bool has_kana = false;
  bool has_obvious_run = false;
  size_t run_len = 0;
  bool run_has_vowel = false;

  auto flush_run = [&]() -> bool {
    if (run_len == 0) {
      return true;
    }
    if (run_len >= 3) {
      return false;
    }
    if (run_len == 1 || (run_len == 2 && !run_has_vowel)) {
      has_obvious_run = true;
    }
    run_len = 0;
    run_has_vowel = false;
    return true;
  };

  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if ((cp >= U'A' && cp <= U'Z') || (cp >= U'Ａ' && cp <= U'Ｚ')) {
      return false;
    }
    char lower_ascii = '\0';
    if (cp >= U'a' && cp <= U'z') {
      lower_ascii = static_cast<char>(cp);
    } else if (cp >= U'ａ' && cp <= U'ｚ') {
      lower_ascii = static_cast<char>('a' + (cp - U'ａ'));
    }
    if (lower_ascii != '\0') {
      ++run_len;
      if (run_len >= 3) {
        return false;
      }
      const unsigned char u =
          static_cast<unsigned char>(profile.NormalizeChar(lower_ascii));
      if (u < 128 && profile.is_vowel_char[u]) {
        run_has_vowel = true;
      }
      continue;
    }
    if (!flush_run()) {
      return false;
    }
    if (IsKanaLetterCodepoint(cp)) {
      has_kana = true;
    }
  }
  if (!flush_run()) {
    return false;
  }
  return has_kana && has_obvious_run;
}

bool IsPunctuationChar(char32_t cp) {
  switch (cp) {
    case U'、':
    case U'。':
    case U'，':
    case U'．':
    case U'？':
    case U'！':
    case U'・':
    case U'「':
    case U'」':
    case U'（':
    case U'）':
    case U'ー':
      return true;
    default:
      return false;
  }
}

bool IsSymbolOrPunctuationOnlySegment(const Segment& seg) {
  if (seg.key().empty()) return true;
  bool any_kana_or_alpha = false;
  for (ConstChar32Iterator iter(seg.key()); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (!IsPunctuationChar(cp) && !Util::IsScriptType(seg.key(), Util::NUMBER)) {
      any_kana_or_alpha = true;
      break;
    }
  }
  return !any_kana_or_alpha;
}

// Advances a `(pending, hiragana)` composer table state by feeding one byte `ch`.
// Returns false if `pending + ch` cannot form a valid rule or prefix in `table`.
bool AdvanceTableState(const composer::Table& table, absl::string_view pending,
                       char ch, std::string* out_hiragana,
                       std::string* out_next_pending, int depth = 0) {
  if (depth > 4) {
    return false;
  }
  const std::string key = absl::StrCat(pending, absl::string_view(&ch, 1));
  size_t used_len = 0;
  bool fixed = false;
  const composer::Entry* entry = table.LookUpPrefix(key, &used_len, &fixed);

  if (entry == nullptr) {
    if (table.HasSubRules(key)) {
      *out_next_pending = key;
      return true;
    }
    return false;
  }

  if (used_len == key.size() && !fixed) {
    // Ambiguous exact match (e.g. "n" which could become "ん" or "na").
    *out_next_pending = key;
    return true;
  }

  if (used_len < key.size()) {
    out_hiragana->append(entry->result().data(), entry->result().size());
    std::string next_p = std::string(entry->pending());
    const absl::string_view rem = absl::string_view(key).substr(used_len);
    for (char rch : rem) {
      std::string tmp_p;
      if (!AdvanceTableState(table, next_p, rch, out_hiragana, &tmp_p,
                             depth + 1)) {
        return false;
      }
      next_p = std::move(tmp_p);
    }
    *out_next_pending = std::move(next_p);
    return true;
  }
  out_hiragana->append(entry->result().data(), entry->result().size());
  *out_next_pending = std::string(entry->pending());
  return true;
}

bool FinishTableState(const composer::Table& table, absl::string_view pending,
                      std::string* out_hiragana) {
  if (pending.empty()) {
    return true;
  }
  size_t used_len = 0;
  bool fixed = false;
  const composer::Entry* entry = table.LookUpPrefix(pending, &used_len, &fixed);
  if (entry != nullptr && used_len == pending.size() &&
      entry->pending().empty() && !entry->result().empty()) {
    out_hiragana->append(entry->result().data(), entry->result().size());
    return true;
  }
  return false;
}

// Lightweight DictionaryInterface DP check: verifies `reading` can be covered
// by dictionary entries and returns a heuristic minimum cost + boundary penalty.
std::optional<int64_t> ComputeDictionaryReachabilityCost(
    const dictionary::DictionaryInterface& dictionary,
    const ConversionOptions& conv_options, absl::string_view reading) {
  if (reading.empty()) {
    return std::nullopt;
  }
  const size_t n = reading.size();
  constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
  std::vector<int64_t> dp(n + 1, kInf);
  dp[0] = 0;

  class PrefixCostCallback final : public dictionary::DictionaryInterface::Callback {
   public:
    PrefixCostCallback(std::vector<int64_t>* dp, size_t start_pos, size_t n)
        : dp_(dp),
          start_pos_(start_pos),
          max_len_(n - start_pos),
          base_cost_((*dp)[start_pos] +
                     (start_pos == 0 ? 0 : kDictTokenBoundaryPenalty)) {}

    ResultType OnKey(absl::string_view key) override {
      if (key.size() > max_len_) {
        return TRAVERSE_CULL;
      }
      tokens_seen_for_key_ = 0;
      return TRAVERSE_CONTINUE;
    }

    ResultType OnToken(absl::string_view key, absl::string_view /*expanded_key*/,
                       dictionary::Token token_info) override {
      const size_t target = start_pos_ + key.size();
      const int64_t cand = base_cost_ + static_cast<int64_t>(token_info.cost);
      if (cand < (*dp_)[target]) {
        (*dp_)[target] = cand;
      }
      if (++tokens_seen_for_key_ >= kMaxTokensPerDictKey) {
        return TRAVERSE_NEXT_KEY;
      }
      return TRAVERSE_CONTINUE;
    }

   private:
    std::vector<int64_t>* dp_;
    size_t start_pos_ = 0;
    size_t max_len_ = 0;
    int64_t base_cost_ = 0;
    size_t tokens_seen_for_key_ = 0;
  };

  for (size_t i = 0; i < n;) {
    size_t mblen = 0;
    Util::Utf8ToCodepoint(reading.substr(i), &mblen);
    if (mblen == 0) {
      return std::nullopt;
    }
    if (dp[i] < kInf) {
      PrefixCostCallback cb(&dp, i, n);
      dictionary.LookupPrefix(reading.substr(i), conv_options, &cb);
    }
    i += mblen;
  }

  if (dp[n] >= kInf) {
    return std::nullopt;
  }
  return dp[n];
}

double ComputeScriptMultiplier(absl::string_view text,
                               const TypoCorrectionOptions& opts) {
  if (text.empty()) {
    return 1.0;
  }
  if (Util::ContainsScriptType(text, Util::ALPHABET) ||
      Util::IsScriptType(text, Util::NUMBER)) {
    return opts.alphabet_multiplier;
  }
  if (Util::IsScriptType(text, Util::KATAKANA) ||
      Util::ContainsScriptType(text, Util::KATAKANA)) {
    return opts.katakana_multiplier;
  }
  if (Util::IsScriptType(text, Util::HIRAGANA)) {
    const size_t char_len = Util::CharsLen(text);
    if (char_len > 1) {
      const double excess = static_cast<double>(char_len - 1);
      const double scale =
          (opts.hiragana_length_power == 1.0)
              ? excess
              : (opts.hiragana_length_power == 0.0)
                    ? 1.0
                    : std::pow(excess, opts.hiragana_length_power);
      return 1.0 + (opts.hiragana_multiplier - 1.0) * scale;
    }
  }
  return 1.0;
}

bool IsJapaneseCaseParticle(absl::string_view ch) {
  return ch == "が" || ch == "は" || ch == "の" || ch == "に" || ch == "を" ||
         ch == "へ" || ch == "も" || ch == "で" || ch == "と";
}

// Rejects 1-edit valid-hiragana mutations that merely swap/drop grammatical
// case particles (e.g. "へんかんが"->"へんかんは", "おんの"->"おんに",
// "がおんの"->"がんの").
bool IsParticleOnlyOrBoundaryDropEdit(absl::string_view orig_key,
                                      absl::string_view new_reading,
                                      int edits_used) {
  if (orig_key.empty() || new_reading.empty() || edits_used > 1) {
    return false;
  }
  const size_t orig_chars = Util::CharsLen(orig_key);
  const size_t new_chars = Util::CharsLen(new_reading);
  if (orig_chars >= 3 && orig_chars == new_chars) {
    const absl::string_view orig_prefix =
        Util::Utf8SubString(orig_key, 0, orig_chars - 1);
    const absl::string_view new_prefix =
        Util::Utf8SubString(new_reading, 0, new_chars - 1);
    const absl::string_view orig_last =
        Util::Utf8SubString(orig_key, orig_chars - 1, 1);
    const absl::string_view new_last =
        Util::Utf8SubString(new_reading, new_chars - 1, 1);
    if (orig_prefix == new_prefix && IsJapaneseCaseParticle(orig_last) &&
        IsJapaneseCaseParticle(new_last)) {
      return true;
    }
  }
  if (orig_chars >= 4 && new_chars + 1 == orig_chars) {
    const absl::string_view first = Util::Utf8SubString(orig_key, 0, 1);
    if (IsJapaneseCaseParticle(first) &&
        new_reading == absl::StrCat(first, Util::Utf8SubString(
                                               orig_key, 2, orig_chars - 2))) {
      return true;
    }
    const absl::string_view last =
        Util::Utf8SubString(orig_key, orig_chars - 1, 1);
    if (IsJapaneseCaseParticle(last) &&
        new_reading == Util::Utf8SubString(orig_key, 0, orig_chars - 1)) {
      return true;
    }
  }
  return false;
}

int32_t MinLexicalWcost(const Segment& seg) {
  if (seg.candidates_size() == 0) {
    return 20000;
  }
  int32_t min_w = seg.candidate(0).wcost;
  const size_t limit = std::min<size_t>(seg.candidates_size(), 4);
  for (size_t ci = 1; ci < limit; ++ci) {
    min_w = std::min(min_w, seg.candidate(ci).wcost);
  }
  return min_w;
}

std::string TruncateContextTail(std::string text) {
  const size_t chars = Util::CharsLen(text);
  if (chars > kMaxPrefixContextChars) {
    return std::string(
        Util::Utf8SubString(text, chars - kMaxPrefixContextChars,
                            kMaxPrefixContextChars));
  }
  return text;
}

std::string BuildWindowLeftContext(const ConversionRequest* request,
                                   const Segments& segments,
                                   size_t win_start) {
  std::string base;
  if (segments.history_segments_size() > 0) {
    base = segments.history_value();
  } else if (request != nullptr && request->context().has_preceding_text()) {
    base = request->GetSurroundingContext().first;
  } else {
    base = std::string(segments.preceding_text());
  }
  for (size_t i = segments.history_segments_size(); i < win_start;) {
    const Segment& seg = segments.segment(i);
    size_t step = 1;
    if (seg.candidates_size() > 0) {
      base.append(seg.candidate(0).value);
      step = seg.candidate(0).effective_converted_segment_count();
    } else {
      base.append(seg.key());
    }
    i += std::min(std::max<size_t>(1, step), win_start - i);
  }
  return TruncateContextTail(std::move(base));
}

struct WindowSlice {
  std::string orig_key;
  std::string leading_fixed;
  std::string mutable_raw;
  std::string trailing_fixed;
  bool leading_uppercase_fold = false;
};

WindowSlice ExtractWindowSlice(const ConversionRequest& request,
                               const Segments& segments, size_t seg_start,
                               size_t seg_end, const TableProfile& profile,
                               absl::Span<const composer::ChunkSpan> spans) {
  WindowSlice slice;
  for (size_t i = seg_start; i < seg_end; ++i) {
    slice.orig_key.append(segments.segment(i).key());
  }
  const size_t hist_size = segments.history_segments_size();
  const size_t conv_start =
      seg_start >= hist_size ? (seg_start - hist_size) : 0;
  const size_t conv_end = seg_end >= hist_size ? (seg_end - hist_size) : 0;

  size_t win_preedit_start = request.options().base_preedit_offset;
  for (size_t i = 0; i < conv_start; ++i) {
    win_preedit_start += Util::CharsLen(segments.conversion_segment(i).key());
  }
  size_t win_preedit_chars = 0;
  for (size_t i = conv_start; i < conv_end; ++i) {
    win_preedit_chars += Util::CharsLen(segments.conversion_segment(i).key());
  }
  const size_t win_preedit_end = win_preedit_start + win_preedit_chars;

  if (spans.empty()) {
    // Fallback when segments were created directly without Composer history.
    // Only safe when the active Romaji table uses standard vowels/rules.
    if (!profile.is_standard_vowels) {
      return slice;
    }
    std::string normalized =
        japanese_util::FullWidthAsciiToHalfWidthAscii(slice.orig_key);
    std::string romaji = japanese_util::HiraganaToRomanji(normalized);
    if (!romaji.empty()) {
      // Preserve single leading uppercase if any.
      if (absl::ascii_isupper(static_cast<unsigned char>(romaji[0]))) {
        slice.leading_uppercase_fold = true;
      }
      slice.mutable_raw = std::move(romaji);
    }
    return slice;
  }

  // Collect ChunkSpans overlapping [win_preedit_start, win_preedit_end).
  std::vector<const composer::ChunkSpan*> overlapping;
  for (const composer::ChunkSpan& sp : spans) {
    const size_t sp_end = sp.preedit_start + sp.preedit_len;
    if (sp_end <= win_preedit_start || sp.preedit_start >= win_preedit_end) {
      continue;
    }
    overlapping.push_back(&sp);
  }
  if (overlapping.empty()) {
    return slice;
  }

  // Ensure exact alignment with overlapping ChunkSpan boundaries; if a segment
  // boundary splits inside a ChunkSpan, conservatively decline mutation on the
  // sliced prefix/suffix by keeping exact char spans only.
  if (overlapping.front()->preedit_start != win_preedit_start ||
      overlapping.back()->preedit_start + overlapping.back()->preedit_len !=
          win_preedit_end) {
    if (!profile.is_standard_vowels) {
      return slice;
    }
    std::string normalized =
        japanese_util::FullWidthAsciiToHalfWidthAscii(slice.orig_key);
    slice.mutable_raw = japanese_util::HiraganaToRomanji(normalized);
    return slice;
  }

  // Identify contiguous mutable Romaji span in the middle, preserving leading /
  // trailing non-Romaji (e.g., punctuation) as fixed anchors.
  auto is_mutable_chunk = [&](size_t idx) -> bool {
    const composer::ChunkSpan* sp = overlapping[idx];
    if (sp->raw.empty()) return false;
    if (sp->is_romaji) {
      for (char ch : sp->raw) {
        const unsigned char u =
            static_cast<unsigned char>(profile.NormalizeChar(ch));
        const bool unused_lower_ascii =
            !profile.case_sensitive &&
            absl::ascii_islower(static_cast<unsigned char>(ch));
        if (u >= 128 || (!profile.kana_input_chars[u] && !unused_lower_ascii &&
                         ch != '-' && ch != '\'')) {
          return false;
        }
      }
      return true;
    }
    // Allow an accidental single lowercase ASCII keystroke that has no rule in
    // a custom Romaji table (e.g. hitting unused neighbor 'm' instead of ',').
    if (!profile.case_sensitive && sp->raw.size() == 1 &&
        absl::ascii_islower(static_cast<unsigned char>(sp->raw[0]))) {
      return true;
    }
    // Allow a single leading uppercase ASCII chunk (Shift held too long, e.g.
    // "Henkan") when followed by Romaji chunks.
    if (!profile.case_sensitive && idx == 0 && sp->raw.size() == 1 &&
        absl::ascii_isupper(static_cast<unsigned char>(sp->raw[0])) &&
        overlapping.size() > 1 && overlapping[1]->is_romaji) {
      return true;
    }
    return false;
  };

  size_t first_mut = 0;
  while (first_mut < overlapping.size() && !is_mutable_chunk(first_mut)) {
    ++first_mut;
  }
  if (first_mut >= overlapping.size()) {
    return slice;
  }

  size_t last_mut = first_mut;
  while (last_mut + 1 < overlapping.size() && is_mutable_chunk(last_mut + 1)) {
    ++last_mut;
  }
  // Ensure there isn't a second disconnected mutable block; if trailing chunks
  // are non-mutable (e.g. punctuation), append them to trailing_fixed.
  for (size_t k = 0; k < first_mut; ++k) {
    const composer::ChunkSpan* sp = overlapping[k];
    slice.leading_fixed.append(Util::Utf8SubString(
        slice.orig_key, sp->preedit_start - win_preedit_start,
        sp->preedit_len));
  }
  for (size_t k = first_mut; k <= last_mut; ++k) {
    slice.mutable_raw.append(overlapping[k]->raw);
  }
  for (size_t k = last_mut + 1; k < overlapping.size(); ++k) {
    const composer::ChunkSpan* sp = overlapping[k];
    slice.trailing_fixed.append(Util::Utf8SubString(
        slice.orig_key, sp->preedit_start - win_preedit_start,
        sp->preedit_len));
  }

  if (!slice.mutable_raw.empty() &&
      absl::ascii_isupper(
          static_cast<unsigned char>(slice.mutable_raw[0]))) {
    // Only fold leading uppercase if the rest is lowercase.
    bool rest_all_lower = true;
    for (size_t i = 1; i < slice.mutable_raw.size(); ++i) {
      if (absl::ascii_isupper(
              static_cast<unsigned char>(slice.mutable_raw[i]))) {
        rest_all_lower = false;
        break;
      }
    }
    slice.leading_uppercase_fold = rest_all_lower;
  }
  return slice;
}

std::vector<TypoSurfaceOption> ExtractSurfaceOptions(
    const Segments& converted, size_t start_seg_idx,
    const TypoCorrectionOptions& opts, const gruscorer::GruModel* gru_model,
    const charindex::CharIndex* indexer,
    const gruscorer::GruContext& gru_ctx) {
  std::vector<TypoSurfaceOption> out;
  const size_t conv_count = converted.segments_size() > start_seg_idx
                                ? converted.segments_size() - start_seg_idx
                                : 0;
  if (conv_count == 0) {
    return out;
  }

  auto score_option = [&](TypoSurfaceOption* opt) {
    float gru_lp = 0.0f;
    if (gru_model != nullptr && gru_model->is_loaded() && indexer != nullptr) {
      gru_lp = gru_model->ScoreStringWithContext(*indexer, opt->value, gru_ctx,
                                                 /*normalize=*/true);
      const double mult = ComputeScriptMultiplier(opt->value, opts);
      gru_lp = static_cast<float>(static_cast<double>(gru_lp) * mult);
    }
    opt->gru_log_prob = gru_lp;
    opt->total_cost = static_cast<double>(opt->cost) -
                      opts.gru_score_weight * static_cast<double>(gru_lp);
  };

  if (conv_count == 1) {
    const Segment& seg = converted.segment(start_seg_idx);
    const size_t limit =
        std::min<size_t>(seg.candidates_size(), kMaxSurfaceOptionsPerReading);
    absl::flat_hash_set<std::string> seen_values;
    for (size_t i = 0; i < limit; ++i) {
      const converter::Candidate& c = seg.candidate(i);
      if (c.value.empty() || !seen_values.insert(c.value).second) {
        continue;
      }
      TypoSurfaceOption opt;
      opt.key = c.key.empty() ? std::string(seg.key()) : c.key;
      opt.value = c.value;
      opt.content_key = c.content_key.empty() ? opt.key : c.content_key;
      opt.content_value = c.content_value.empty() ? opt.value : c.content_value;
      opt.lid = c.lid;
      opt.rid = c.rid;
      opt.cost = c.cost;
      opt.wcost = c.wcost;
      opt.inner_segment_boundary = c.inner_segment_boundary;
      opt.segment_count = 1;
      score_option(&opt);
      out.push_back(std::move(opt));
    }
  } else {
    // Multi-segment conversion: construct consolidated result (with
    // inner_segment_boundary) directly from `converted` without copying
    // Segment objects.
    auto build_from_converted = [&](size_t override_seg, size_t override_ci)
        -> std::optional<TypoSurfaceOption> {
      converter::InnerSegmentBoundaryBuilder builder;
      TypoSurfaceOption opt;
      for (size_t k = 0; k < conv_count; ++k) {
        const Segment& seg = converted.segment(start_seg_idx + k);
        const size_t ci = (k == override_seg) ? override_ci : 0;
        if (ci >= seg.candidates_size()) return std::nullopt;
        const converter::Candidate& c = seg.candidate(ci);
        const std::string seg_k =
            c.key.empty() ? std::string(seg.key()) : c.key;
        const std::string ck = c.content_key.empty() ? seg_k : c.content_key;
        const std::string cv =
            c.content_value.empty() ? c.value : c.content_value;
        absl::StrAppend(&opt.key, seg_k);
        absl::StrAppend(&opt.value, c.value);
        if (k == 0) {
          opt.lid = c.lid;
          opt.content_key = ck;
          opt.content_value = cv;
        }
        opt.rid = c.rid;
        opt.cost += c.cost;
        opt.wcost += c.wcost;
        builder.Add(seg_k.size(), c.value.size(), ck.size(), cv.size());
      }
      opt.inner_segment_boundary = builder.Build(opt.key, opt.value);
      opt.segment_count = conv_count;
      score_option(&opt);
      return opt;
    };

    absl::flat_hash_set<std::string> seen_values;
    if (auto top_opt = build_from_converted(conv_count, 0);
        top_opt.has_value()) {
      seen_values.insert(top_opt->value);
      out.push_back(std::move(*top_opt));
    }
    // Explore top alternatives on the segment with multiple candidates (first
    // segment with >1 candidate) so homophones in compound phrases are covered.
    for (size_t s = 0; s < conv_count; ++s) {
      const Segment& seg = converted.segment(start_seg_idx + s);
      if (seg.candidates_size() <= 1) continue;
      const size_t alt_limit = std::min<size_t>(seg.candidates_size(), 4);
      for (size_t ci = 1;
           ci < alt_limit && out.size() < kMaxSurfaceOptionsPerReading; ++ci) {
        if (auto alt = build_from_converted(s, ci); alt.has_value()) {
          if (seen_values.insert(alt->value).second) {
            out.push_back(std::move(*alt));
          }
        }
      }
      break;
    }
  }

  std::stable_sort(out.begin(), out.end(),
                   [](const TypoSurfaceOption& a, const TypoSurfaceOption& b) {
                     return a.total_cost < b.total_cost;
                   });
  return out;
}

std::string FormatCorrectionDescription(absl::string_view corrected_reading,
                                        double margin, bool show_score) {
  if (show_score) {
    return absl::StrFormat("補正: %s [Δ:%.0f]", corrected_reading, margin);
  }
  return absl::StrCat("補正: ", corrected_reading);
}

}  // namespace

// ============================================================================
// TypoCorrectionOptions
// ============================================================================

TypoCorrectionOptions TypoCorrectionOptions::FromGruConfig(
    const GruPenaltyConfig& cfg, bool is_live_conversion,
    double effective_alpha) {
  TypoCorrectionOptions opts;
  opts.enable = cfg.enable_typo_correction &&
                (!is_live_conversion || cfg.enable_live_typo_correction);
  opts.enable_context_detection = cfg.enable_typo_context_detection;
  opts.live_mode = is_live_conversion;
  opts.time_bounded = is_live_conversion;
  opts.max_edit_distance =
      is_live_conversion ? 1 : std::clamp<int32_t>(cfg.typo_max_edit_distance, 1, 2);
  opts.edit_cost_weight = cfg.typo_edit_cost_weight;
  opts.trigger_viterbi_cost = cfg.typo_trigger_viterbi_cost;
  opts.context_trigger_log_prob_per_char =
      cfg.typo_context_trigger_log_prob_per_char;
  opts.suggest_margin = cfg.typo_suggest_margin;
  opts.auto_fix_margin = cfg.typo_auto_fix_margin;
  opts.alert_margin = cfg.typo_alert_margin;
  opts.budget_ms = cfg.typo_live_budget_ms;
  opts.max_viterbi_candidates = is_live_conversion
                                    ? cfg.typo_max_viterbi_candidates_live
                                    : cfg.typo_max_viterbi_candidates_conv;
  opts.gru_score_weight = effective_alpha;
  opts.katakana_multiplier = cfg.katakana_multiplier;
  opts.hiragana_multiplier = cfg.hiragana_multiplier;
  opts.hiragana_length_power = cfg.hiragana_length_power;
  opts.alphabet_multiplier = cfg.alphabet_multiplier;
  opts.keyboard_layout = cfg.typo_keyboard_layout;
  opts.custom_keyboard_rows = cfg.typo_custom_keyboard_rows;
  opts.custom_vowel_keys = cfg.typo_custom_vowel_keys;
  opts.custom_yoon_keys = cfg.typo_custom_yoon_keys;
  return opts;
}

// ============================================================================
// TypoSuppressionCache
// ============================================================================

std::string TypoSuppressionCache::MakeCacheKey(
    absl::string_view orig_key, absl::string_view suggested_reading) {
  return absl::StrCat(orig_key, "\t", suggested_reading);
}

void TypoSuppressionCache::Suppress(absl::string_view orig_key,
                                    absl::string_view suggested_reading) {
  if (orig_key.empty() || suggested_reading.empty() || max_entries_ == 0) {
    return;
  }
  const std::string key = MakeCacheKey(orig_key, suggested_reading);
  absl::MutexLock lock(mutex_);
  auto it = entries_.find(key);
  if (it != entries_.end()) {
    lru_order_.splice(lru_order_.begin(), lru_order_, it->second);
    return;
  }
  while (entries_.size() >= max_entries_ && !lru_order_.empty()) {
    const std::string& victim = lru_order_.back();
    entries_.erase(victim);
    lru_order_.pop_back();
  }
  lru_order_.push_front(key);
  entries_.emplace(key, lru_order_.begin());
  ++epoch_;
}

bool TypoSuppressionCache::IsSuppressed(
    absl::string_view orig_key, absl::string_view suggested_reading) const {
  if (orig_key.empty() || suggested_reading.empty()) {
    return false;
  }
  const std::string key = MakeCacheKey(orig_key, suggested_reading);
  absl::MutexLock lock(mutex_);
  return entries_.contains(key);
}

void TypoSuppressionCache::Clear() {
  absl::MutexLock lock(mutex_);
  entries_.clear();
  lru_order_.clear();
  ++epoch_;
}

size_t TypoSuppressionCache::size() const {
  absl::MutexLock lock(mutex_);
  return entries_.size();
}

uint64_t TypoSuppressionCache::epoch() const {
  absl::MutexLock lock(mutex_);
  return epoch_;
}

// ============================================================================
// TypoCorrector
// ============================================================================

TypoCorrector::TypoCorrector(
    const dictionary::DictionaryInterface* dictionary,
    const ImmutableConverterInterface* immutable_converter)
    : dictionary_(dictionary), immutable_converter_(immutable_converter) {}

double TypoCorrector::QwertyDistance(char a, char b) {
  const char la = absl::ascii_tolower(static_cast<unsigned char>(a));
  const char lb = absl::ascii_tolower(static_cast<unsigned char>(b));
  if (!IsLowerAsciiAlpha(la) || !IsLowerAsciiAlpha(lb)) {
    return 100.0;
  }
  return KeyDistance(la, lb, "qwerty");
}

double TypoCorrector::KeyDistance(char a, char b,
                                  absl::string_view keyboard_layout,
                                  absl::string_view custom_keyboard_rows) {
  const auto phys_map =
      GetPhysicalKeyboardMap(keyboard_layout, custom_keyboard_rows);
  return phys_map->Distance(a, b);
}

namespace {

bool IsEligibleInputTextForProfile(absl::string_view key,
                                   absl::string_view raw_romaji,
                                   const TableProfile& profile) {
  if (key.empty() || raw_romaji.empty()) {
    return false;
  }
  // Too short inputs (<= 2 chars) are too ambiguous.
  if (raw_romaji.size() < 3) {
    return false;
  }
  if (raw_romaji.size() > kMaxWindowRawChars ||
      Util::CharsLen(key) > kMaxWindowHiraganaChars) {
    return false;
  }
  const bool slash_is_kana =
      profile.kana_input_chars[static_cast<unsigned char>('/')];
  // Exclude URLs, file paths, emails, snake_case identifiers.
  if (absl::StrContains(raw_romaji, "://") ||
      (!slash_is_kana && absl::StrContains(raw_romaji, "/")) ||
      absl::StrContains(raw_romaji, "@") ||
      absl::StrContains(raw_romaji, "_") ||
      absl::StrContains(raw_romaji, "\\")) {
    return false;
  }
  // Exclude pure digits/symbols. Allow '-', '\'' and table kana input keys.
  bool any_kana_key = false;
  for (char ch : raw_romaji) {
    const unsigned char u = static_cast<unsigned char>(ch);
    const unsigned char nu =
        static_cast<unsigned char>(profile.NormalizeChar(ch));
    if (absl::ascii_isalpha(u) || (nu < 128 && profile.symbol_kana_chars[nu]) ||
        (nu < 128 && profile.is_vowel_char[nu])) {
      any_kana_key = true;
    } else if (!absl::ascii_isdigit(u) && ch != '-' && ch != '\'' &&
               !(nu < 128 && profile.kana_input_chars[nu])) {
      // Unexpected symbol inside mutable romaji.
      return false;
    }
  }
  if (!any_kana_key) {
    return false;
  }
  // Exclude mid-word uppercase (camelCase / ALL_CAPS acronyms like "CPU", "fooBar")
  // unless the active Romaji table itself is case-sensitive.
  if (!profile.case_sensitive) {
    for (size_t i = 1; i < raw_romaji.size(); ++i) {
      if (absl::ascii_isupper(static_cast<unsigned char>(raw_romaji[i]))) {
        return false;
      }
    }
  }
  return true;
}

std::vector<RomajiEditCandidate> GenerateRomajiCandidatesInternal(
    absl::string_view raw_romaji, const composer::Table& table,
    const TableProfile& profile, const PhysicalKeyboardMap& phys_map,
    int max_edits, size_t max_beam, bool allow_leading_uppercase_fold,
    bool allow_vowel_subs, absl::Time deadline = absl::InfiniteFuture(),
    bool* out_timed_out = nullptr) {
  std::vector<RomajiEditCandidate> results;
  if (raw_romaji.empty() || raw_romaji.size() > kMaxWindowRawChars ||
      max_edits < 0 || max_beam == 0) {
    return results;
  }

  std::string raw_norm;
  raw_norm.reserve(raw_romaji.size());
  bool has_leading_upper = false;
  for (size_t i = 0; i < raw_romaji.size(); ++i) {
    const unsigned char uch = static_cast<unsigned char>(raw_romaji[i]);
    if (uch < 0x21 || uch > 0x7E) {
      return results;
    }
    if (!profile.case_sensitive && absl::ascii_isupper(uch)) {
      if (i == 0 && allow_leading_uppercase_fold) {
        has_leading_upper = true;
      } else {
        return results;
      }
      raw_norm.push_back(static_cast<char>(absl::ascii_tolower(uch)));
    } else {
      const char nc = profile.NormalizeChar(static_cast<char>(uch));
      const unsigned char nu = static_cast<unsigned char>(nc);
      const unsigned char phys_u =
          static_cast<unsigned char>(absl::ascii_tolower(nu));
      const bool valid_unused_alpha =
          absl::ascii_isalpha(nu) && phys_u < 128 &&
          phys_map.coords[phys_u].valid;
      if (!profile.kana_input_chars[nu] && !valid_unused_alpha && nc != '-' &&
          nc != '\'') {
        return results;
      }
      raw_norm.push_back(nc);
    }
  }

  const size_t n = raw_norm.size();
  // Prevent 2-edit rewrites on ultra-short 3-4 letter inputs (e.g. "abc",
  // "rust") mid-word; EOI multi-char suffix completion still runs below for n=4.
  const int beam_max_edits = (n <= 4) ? std::min(max_edits, 1) : max_edits;

  struct BeamState {
    std::string hiragana;
    std::string pending;
    double edit_cost = 0.0;
    int edits_used = 0;
  };

  std::vector<std::vector<BeamState>> layers(n + 1);
  layers[0].push_back({"", "", has_leading_upper ? 0.15 : 0.0, 0});

  auto add_state = [&](size_t target_pos, BeamState&& st) {
    if (target_pos <= n) {
      layers[target_pos].push_back(std::move(st));
    }
  };

  auto prune_layer = [&](std::vector<BeamState>& layer) {
    if (layer.empty()) return;
    std::sort(layer.begin(), layer.end(),
              [](const BeamState& a, const BeamState& b) {
                if (a.edit_cost != b.edit_cost) {
                  return a.edit_cost < b.edit_cost;
                }
                return a.edits_used < b.edits_used;
              });
    std::vector<BeamState> deduped;
    deduped.reserve(std::min(layer.size(), max_beam));
    absl::flat_hash_map<std::string, int> best_edits_seen;
    auto is_dominated = [&](const BeamState& st) -> bool {
      const std::string key = absl::StrCat(st.hiragana, "\t", st.pending);
      auto [it, inserted] = best_edits_seen.try_emplace(key, st.edits_used);
      if (!inserted) {
        if (it->second <= st.edits_used) {
          return true;
        }
        it->second = st.edits_used;
      }
      return false;
    };
    if (max_edits <= 1) {
      for (auto& st : layer) {
        if (is_dominated(st)) {
          continue;
        }
        deduped.push_back(std::move(st));
        if (deduped.size() >= max_beam) {
          break;
        }
      }
    } else {
      // Reserve at least 1/3 of beam slots for higher-edit states so that
      // numerous cheap 1-edit expansions don't starve legitimate 2-edit paths
      // (e.g., two nearby adjacent substitutions like "watadgi" -> "わたし").
      const size_t min_tier2_reserve = std::max<size_t>(1, max_beam / 3);
      const size_t max_tier01 = max_beam > min_tier2_reserve
                                    ? (max_beam - min_tier2_reserve)
                                    : max_beam;
      std::vector<BeamState> overflow_tier01;
      size_t count_tier01 = 0;
      for (auto& st : layer) {
        if (is_dominated(st)) {
          continue;
        }
        if (st.edits_used <= 1) {
          if (count_tier01 < max_tier01) {
            deduped.push_back(std::move(st));
            ++count_tier01;
          } else {
            overflow_tier01.push_back(std::move(st));
          }
        } else {
          deduped.push_back(std::move(st));
        }
        if (deduped.size() >= max_beam) {
          break;
        }
      }
      for (auto& st : overflow_tier01) {
        if (deduped.size() >= max_beam) break;
        deduped.push_back(std::move(st));
      }
    }
    layer = std::move(deduped);
  };

  auto get_yoon_chars =
      [&](absl::string_view pending) -> absl::Span<const char> {
    if (profile.has_custom_yoon_override) {
      return profile.custom_yoon_chars;
    }
    auto it = profile.yoon_chars_by_pending.find(pending);
    if (it != profile.yoon_chars_by_pending.end()) {
      return it->second;
    }
    return {};
  };

  auto get_stuck_insert_chars =
      [&](absl::string_view pending) -> std::vector<char> {
    std::vector<char> out;
    std::array<bool, 128> seen{};
    auto push = [&](char c) {
      const unsigned char u = static_cast<unsigned char>(c);
      if (u < 128 && !seen[u]) {
        seen[u] = true;
        out.push_back(c);
      }
    };
    for (char v : profile.vowel_chars) {
      push(v);
    }
    if (!pending.empty()) {
      for (char m : get_yoon_chars(pending)) {
        push(m);
      }
      if (auto it = profile.terminal_next_chars_by_pending.find(pending);
          it != profile.terminal_next_chars_by_pending.end()) {
        for (char t : it->second) {
          if (out.size() >= 12) break;
          push(t);
        }
      }
    }
    return out;
  };

  for (size_t pos = 0; pos < n; ++pos) {
    if (deadline != absl::InfiniteFuture() && absl::Now() >= deadline) {
      if (out_timed_out != nullptr) {
        *out_timed_out = true;
      }
      return results;
    }
    prune_layer(layers[pos]);
    const char ch = raw_norm[pos];
    const unsigned char uch = static_cast<unsigned char>(ch);
    const unsigned char phys_idx =
        static_cast<unsigned char>(absl::ascii_tolower(uch));

    for (const BeamState& st : layers[pos]) {
      // 1. No-edit transition.
      std::string emitted;
      std::string next_p;
      const bool no_edit_ok =
          AdvanceTableState(table, st.pending, ch, &emitted, &next_p);
      if (no_edit_ok) {
        add_state(pos + 1,
                  {absl::StrCat(st.hiragana, emitted), std::move(next_p),
                   st.edit_cost, st.edits_used});
      }

      const bool can_edit_source =
          profile.IsEditableChar(ch) ||
          (absl::ascii_isalpha(uch) && phys_idx < 128 &&
           phys_map.coords[phys_idx].valid);
      if (st.edits_used >= beam_max_edits || !can_edit_source) {
        continue;
      }

      // 2. Adjacent physical-keyboard substitution (and vowel-to-vowel
      // assimilation/hand slip at higher cost for Stage 2 contextual typos).
      {
        std::array<bool, 128> tried{};
        size_t nb_tried = 0;
        if (phys_idx < 128) {
          for (const KeyNeighbor& nb : phys_map.neighbors[phys_idx]) {
            const char sub_c = profile.NormalizeChar(nb.key);
            const unsigned char sub_u = static_cast<unsigned char>(sub_c);
            if (!profile.IsEditableChar(sub_c) || tried[sub_u]) {
              continue;
            }
            tried[sub_u] = true;
            ++nb_tried;
            std::string sub_emitted;
            std::string sub_p;
            if (AdvanceTableState(table, st.pending, sub_c, &sub_emitted,
                                  &sub_p)) {
              const double sub_cost = 0.50 + 0.30 * nb.dist;
              add_state(pos + 1,
                        {absl::StrCat(st.hiragana, sub_emitted),
                         std::move(sub_p), st.edit_cost + sub_cost,
                         st.edits_used + 1});
            }
            if (nb_tried >= 6) {
              break;
            }
          }
        }
        if (allow_vowel_subs && profile.is_vowel_char[uch]) {
          const KeyCoord ca =
              (phys_idx < 128) ? phys_map.coords[phys_idx] : KeyCoord{};
          for (char v : profile.vowel_chars) {
            const unsigned char vu = static_cast<unsigned char>(v);
            if (v == ch || tried[vu]) {
              continue;
            }
            std::string sub_emitted;
            std::string sub_p;
            if (AdvanceTableState(table, st.pending, v, &sub_emitted, &sub_p)) {
              const unsigned char v_phys =
                  static_cast<unsigned char>(absl::ascii_tolower(vu));
              const KeyCoord cb =
                  (v_phys < 128) ? phys_map.coords[v_phys] : KeyCoord{};
              const bool same_hand =
                  ca.valid && cb.valid && ((ca.x < 5.0f) == (cb.x < 5.0f));
              const double v_cost = same_hand ? 1.10 : 1.20;
              add_state(pos + 1,
                        {absl::StrCat(st.hiragana, sub_emitted),
                         std::move(sub_p), st.edit_cost + v_cost,
                         st.edits_used + 1});
            }
          }
        }
      }

      // 3. Adjacent transposition of `raw_norm[pos]` and `raw_norm[pos + 1]`.
      if (pos + 1 < n && raw_norm[pos + 1] != ch &&
          profile.IsEditableChar(raw_norm[pos + 1])) {
        std::string tr_emitted;
        std::string tr_p1;
        if (AdvanceTableState(table, st.pending, raw_norm[pos + 1], &tr_emitted,
                              &tr_p1)) {
          std::string tr_p2;
          if (AdvanceTableState(table, tr_p1, ch, &tr_emitted, &tr_p2)) {
            add_state(pos + 2,
                      {absl::StrCat(st.hiragana, tr_emitted), std::move(tr_p2),
                       st.edit_cost + 0.85, st.edits_used + 1});
          }
        }
      }

      // 4. Deletion (skip `raw_norm[pos]`). Never silently drop an unpaired,
      // non-adjacent keystroke at the very end of the input (e.g. "ぜんz").
      {
        const bool is_triple_dup =
            (pos >= 2 && ch == raw_norm[pos - 1] && ch == raw_norm[pos - 2]);
        const bool is_dup = (pos > 0 && ch == raw_norm[pos - 1]);
        const bool is_adj =
            (pos > 0 && phys_map.Distance(ch, raw_norm[pos - 1]) <=
                            kMaxNeighborRadius) ||
            (pos + 1 < n &&
             phys_map.Distance(ch, raw_norm[pos + 1]) <= kMaxNeighborRadius);
        if (pos + 1 < n || is_dup || is_adj) {
          const double del_cost =
              is_triple_dup ? 0.35 : (is_dup ? 0.70 : (is_adj ? 0.90 : 1.15));
          add_state(pos + 1, {st.hiragana, st.pending, st.edit_cost + del_cost,
                              st.edits_used + 1});
        }
      }

      // 5. Omission recovery (insert before `raw_norm[pos]`):
      // 5a. Stuck consonant or table mismatch -> insert vowel / yoon / table
      // completion.
      const bool pending_is_ambiguous_n =
          !st.pending.empty() && profile.ambiguous_n_pendings.contains(st.pending);
      if (!no_edit_ok || (!st.pending.empty() && !pending_is_ambiguous_n &&
                          !profile.is_vowel_char[uch])) {
        for (char ins : get_stuck_insert_chars(st.pending)) {
          std::string ins_h = st.hiragana;
          std::string ins_p1;
          if (!AdvanceTableState(table, st.pending, ins, &ins_h, &ins_p1)) {
            continue;
          }
          std::string ins_p2;
          if (AdvanceTableState(table, ins_p1, ch, &ins_h, &ins_p2)) {
            add_state(pos + 1, {std::move(ins_h), std::move(ins_p2),
                                st.edit_cost + 0.85, st.edits_used + 1});
          }
        }
      } else if (!st.pending.empty() && profile.is_vowel_char[uch]) {
        // 5b. Omitted yoon/modifier before vowel (e.g. "kou" -> "kyou").
        for (char mod : get_yoon_chars(st.pending)) {
          std::string ins_h = st.hiragana;
          std::string ins_p1;
          if (AdvanceTableState(table, st.pending, mod, &ins_h, &ins_p1)) {
            std::string ins_p2;
            if (AdvanceTableState(table, ins_p1, ch, &ins_h, &ins_p2)) {
              add_state(pos + 1, {std::move(ins_h), std::move(ins_p2),
                                  st.edit_cost + 0.95, st.edits_used + 1});
            }
          }
        }
      } else if (pending_is_ambiguous_n && st.pending.size() == 1 &&
                 ch == st.pending[0]) {
        // Missed third 'n' / apostrophe in "ん" + "な行" (e.g. "konnichiwa" ->
        // "こんにちわ"): resolve pending ambiguous 'n' as "ん" and keep `ch`.
        std::string ins_h = st.hiragana;
        ins_h.append("ん");
        std::string ins_p;
        if (AdvanceTableState(table, "", ch, &ins_h, &ins_p)) {
          add_state(pos + 1, {std::move(ins_h), std::move(ins_p),
                              st.edit_cost + 0.90, st.edits_used + 1});
        }
      } else if (st.pending.empty()) {
        // 5c. Syllable-boundary omissions: "ん", sokuon ("っ"), or long vowel.
        {
          std::string ins_h = st.hiragana;
          ins_h.append("ん");
          std::string ins_p;
          if (AdvanceTableState(table, "", ch, &ins_h, &ins_p)) {
            add_state(pos + 1, {std::move(ins_h), std::move(ins_p),
                                st.edit_cost + 0.90, st.edits_used + 1});
          }
        }
        if (profile.sokuon_chars[uch]) {
          std::string ins_h = st.hiragana;
          std::string ins_p1;
          if (AdvanceTableState(table, "", ch, &ins_h, &ins_p1)) {
            std::string ins_p2;
            if (AdvanceTableState(table, ins_p1, ch, &ins_h, &ins_p2)) {
              add_state(pos + 1, {std::move(ins_h), std::move(ins_p2),
                                  st.edit_cost + 0.90, st.edits_used + 1});
            }
          }
        } else if (profile.has_single_sokuon_rule && !profile.is_vowel_char[uch]) {
          std::string ins_h = st.hiragana;
          ins_h.append("っ");
          std::string ins_p;
          if (AdvanceTableState(table, "", ch, &ins_h, &ins_p)) {
            add_state(pos + 1, {std::move(ins_h), std::move(ins_p),
                                st.edit_cost + 0.90, st.edits_used + 1});
          }
        }
        if (!st.hiragana.empty()) {
          const LongVowelHint lv = GetExpectedLongVowelKana(st.hiragana);
          if (!lv.kana.empty()) {
            std::string ins_h = st.hiragana;
            ins_h.append(lv.kana.data(), lv.kana.size());
            std::string ins_p;
            if (AdvanceTableState(table, "", ch, &ins_h, &ins_p)) {
              add_state(pos + 1, {std::move(ins_h), std::move(ins_p),
                                  st.edit_cost + lv.cost, st.edits_used + 1});
            }
          }
        }
      }
    }
  }

  // Finalize layer[n] (including trailing completions like "kangaer" ->
  // "kangaeru", "setume" -> "せつめい", and "henk" -> "へんかん").
  prune_layer(layers[n]);
  absl::flat_hash_map<std::string, RomajiEditCandidate> best_by_hiragana;

  auto record_final = [&](std::string hira, double cost, int edits) {
    if (hira.empty()) return;
    if (edits >= 2 && Util::CharsLen(hira) <= 2) return;
    auto [it, inserted] = best_by_hiragana.try_emplace(
        hira, RomajiEditCandidate{hira, cost, edits});
    if (!inserted && cost < it->second.edit_cost) {
      it->second.edit_cost = cost;
      it->second.edits_used = edits;
    }
  };

  for (const BeamState& st : layers[n]) {
    {
      std::string final_h = st.hiragana;
      if (FinishTableState(table, st.pending, &final_h)) {
        record_final(std::move(final_h), st.edit_cost, st.edits_used);
      }
    }
    if (st.edits_used < max_edits) {
      if (!st.pending.empty()) {
        std::vector<char> eoi_chars;
        std::array<bool, 128> seen{};
        auto push_eoi = [&](char c) {
          const unsigned char u = static_cast<unsigned char>(c);
          if (u < 128 && !seen[u]) {
            seen[u] = true;
            eoi_chars.push_back(c);
          }
        };
        for (char v : profile.vowel_chars) {
          push_eoi(v);
        }
        if (auto it = profile.terminal_next_chars_by_pending.find(st.pending);
            it != profile.terminal_next_chars_by_pending.end()) {
          for (char t : it->second) {
            if (eoi_chars.size() >= 10) break;
            push_eoi(t);
          }
        }
        const bool skip_rare_std_consonant =
            profile.is_standard_vowels && st.pending.size() == 1 &&
            (st.pending[0] == 'z' || st.pending[0] == 'x' ||
             st.pending[0] == 'q' || st.pending[0] == 'v');
        for (char v : eoi_chars) {
          std::string h = st.hiragana;
          std::string next_p;
          if (AdvanceTableState(table, st.pending, v, &h, &next_p)) {
            if (FinishTableState(table, next_p, &h)) {
              record_final(h, st.edit_cost + 0.85, st.edits_used + 1);
            }
            if (next_p.empty() && n >= 4 && st.pending.size() == 1 &&
                !skip_rare_std_consonant &&
                ((st.edits_used == 0 && max_edits >= 2) ||
                 st.edits_used + 1 < beam_max_edits)) {
              const double comp_cost =
                  (st.edits_used == 0) ? 1.40 : (st.edit_cost + 1.70);
              for (absl::string_view tail_kana : {"ん", "い", "う"}) {
                record_final(absl::StrCat(h, tail_kana), comp_cost,
                             st.edits_used + 2);
              }
            }
          }
        }
      } else {
        record_final(absl::StrCat(st.hiragana, "ん"), st.edit_cost + 0.90,
                     st.edits_used + 1);
        const LongVowelHint lv = GetExpectedLongVowelKana(st.hiragana);
        if (!lv.kana.empty()) {
          record_final(absl::StrCat(st.hiragana, lv.kana),
                       st.edit_cost + lv.cost, st.edits_used + 1);
        }
      }
    }
  }

  results.reserve(best_by_hiragana.size());
  for (auto& [k, cand] : best_by_hiragana) {
    results.push_back(std::move(cand));
  }
  std::sort(results.begin(), results.end(),
            [](const RomajiEditCandidate& a, const RomajiEditCandidate& b) {
              if (a.edit_cost != b.edit_cost) {
                return a.edit_cost < b.edit_cost;
              }
              if (a.edits_used != b.edits_used) {
                return a.edits_used < b.edits_used;
              }
              return a.hiragana < b.hiragana;
            });
  return results;
}

}  // namespace

bool TypoCorrector::IsEligibleInputText(absl::string_view key,
                                        absl::string_view raw_romaji) {
  static const absl::NoDestructor<TableProfile> kDefaultProfile([] {
    TableProfile p;
    for (char c = 'a'; c <= 'z'; ++c) {
      p.kana_input_chars[static_cast<unsigned char>(c)] = true;
    }
    for (char v : {'a', 'e', 'i', 'o', 'u'}) {
      p.is_vowel_char[static_cast<unsigned char>(v)] = true;
      p.vowel_chars.push_back(v);
    }
    p.is_standard_vowels = true;
    return p;
  }());
  return IsEligibleInputTextForProfile(key, raw_romaji, *kDefaultProfile);
}

bool TypoCorrector::HasObviousIsolatedAlphabetTypo(
    absl::string_view text, const composer::Table& table,
    absl::string_view custom_vowel_keys, absl::string_view custom_yoon_keys) {
  const TableProfile profile =
      BuildTableProfile(table, custom_vowel_keys, custom_yoon_keys);
  return HasObviousIsolatedAlphabetTypoForProfile(text, profile);
}

std::vector<RomajiEditCandidate> TypoCorrector::GenerateRomajiCandidates(
    absl::string_view raw_romaji, const composer::Table& table, int max_edits,
    size_t max_beam, bool allow_leading_uppercase_fold, bool allow_vowel_subs,
    absl::string_view keyboard_layout, absl::string_view custom_keyboard_rows,
    absl::string_view custom_vowel_keys, absl::string_view custom_yoon_keys) {
  const TableProfile profile =
      BuildTableProfile(table, custom_vowel_keys, custom_yoon_keys);
  const auto phys_map =
      GetPhysicalKeyboardMap(keyboard_layout, custom_keyboard_rows);
  return GenerateRomajiCandidatesInternal(
      raw_romaji, table, profile, *phys_map, max_edits, max_beam,
      allow_leading_uppercase_fold, allow_vowel_subs);
}

bool IsSubsliceOfKnownEnglishTokenFromSpans(
    const ConversionRequest& request, const Segments& segments,
    size_t seg_start, size_t seg_end,
    absl::Span<const composer::ChunkSpan> spans) {
  if (spans.empty()) {
    return false;
  }
  const size_t hist_size = segments.history_segments_size();
  const size_t conv_start = seg_start >= hist_size ? (seg_start - hist_size) : 0;
  const size_t conv_end = seg_end >= hist_size ? (seg_end - hist_size) : 0;
  size_t win_start = request.options().base_preedit_offset;
  for (size_t i = 0; i < conv_start; ++i) {
    win_start += Util::CharsLen(segments.conversion_segment(i).key());
  }
  size_t win_chars = 0;
  for (size_t i = conv_start; i < conv_end; ++i) {
    win_chars += Util::CharsLen(segments.conversion_segment(i).key());
  }
  const size_t win_end = win_start + win_chars;

  size_t first_idx = spans.size();
  size_t last_idx = 0;
  for (size_t idx = 0; idx < spans.size(); ++idx) {
    const size_t sp_end = spans[idx].preedit_start + spans[idx].preedit_len;
    if (sp_end <= win_start || spans[idx].preedit_start >= win_end) {
      continue;
    }
    first_idx = std::min(first_idx, idx);
    last_idx = std::max(last_idx, idx);
  }
  if (first_idx >= spans.size()) {
    return false;
  }

  auto is_alpha_chunk = [&](size_t idx) -> bool {
    const auto& sp = spans[idx];
    if (sp.raw.empty()) return false;
    for (unsigned char c : sp.raw) {
      if (!absl::ascii_isalpha(c)) return false;
    }
    return sp.is_romaji ||
           (sp.raw.size() == 1 &&
            absl::ascii_isupper(static_cast<unsigned char>(sp.raw[0])));
  };
  for (size_t idx = first_idx; idx <= last_idx; ++idx) {
    if (!is_alpha_chunk(idx)) return false;
  }
  while (first_idx > 0 && is_alpha_chunk(first_idx - 1)) {
    --first_idx;
  }
  while (last_idx + 1 < spans.size() && is_alpha_chunk(last_idx + 1)) {
    ++last_idx;
  }
  const size_t full_start = spans[first_idx].preedit_start;
  const size_t full_end =
      spans[last_idx].preedit_start + spans[last_idx].preedit_len;
  if (full_start >= win_start && full_end <= win_end) {
    return false;  // Not a partial sub-slice.
  }
  std::string token_raw;
  for (size_t idx = first_idx; idx <= last_idx; ++idx) {
    token_raw.append(spans[idx].raw);
  }
  return IsKnownEnglishWord(token_raw);
}

TypoCorrectSpanResult TypoCorrector::CorrectSegmentSpan(
    const ConversionRequest& request, const Segments& segments,
    size_t seg_start, size_t seg_end, const TypoCorrectionOptions& opts,
    absl::string_view active_profile, const gruscorer::GruModel* gru_model,
    const charindex::CharIndex* indexer, bool force_stage2_trigger) const {
  if (!opts.enable || seg_start >= seg_end ||
      seg_end > segments.segments_size()) {
    return {};
  }
  std::shared_ptr<const composer::Table> table = request.composer().table();
  if (!table) {
    table = composer::Table::GetSharedDefaultTable();
  }
  const std::vector<composer::ChunkSpan> spans =
      request.composer().GetChunkSpans();
  const absl::Time deadline =
      (opts.time_bounded && opts.budget_ms > 0)
          ? (absl::Now() + absl::Milliseconds(opts.budget_ms))
          : absl::InfiniteFuture();
  return CorrectSegmentSpanInternal(
      request, segments, seg_start, seg_end, opts, active_profile, gru_model,
      indexer, force_stage2_trigger, spans, *table, deadline,
      /*skip_code_url_check=*/false);
}

TypoCorrectSpanResult TypoCorrector::CorrectSegmentSpanInternal(
    const ConversionRequest& request, const Segments& segments,
    size_t seg_start, size_t seg_end, const TypoCorrectionOptions& opts,
    absl::string_view active_profile, const gruscorer::GruModel* gru_model,
    const charindex::CharIndex* indexer, bool force_stage2_trigger,
    absl::Span<const composer::ChunkSpan> spans,
    const composer::Table& table, absl::Time deadline,
    bool skip_code_url_check) const {
  TypoCorrectSpanResult res;
  if (!opts.enable || seg_start >= seg_end ||
      seg_end > segments.segments_size()) {
    return res;
  }

  std::shared_ptr<const composer::Table> table_ptr = request.composer().table();
  if (!table_ptr) {
    table_ptr = composer::Table::GetSharedDefaultTable();
  }
  const std::shared_ptr<const TableProfile> profile_ptr = GetCachedTableProfile(
      table_ptr, opts.custom_vowel_keys, opts.custom_yoon_keys);
  const TableProfile& profile = *profile_ptr;
  if (!skip_code_url_check && IsCodeOrUrlSessionRawFromSpans(spans, profile)) {
    return res;
  }

  const WindowSlice slice =
      ExtractWindowSlice(request, segments, seg_start, seg_end, profile, spans);
  if (!IsEligibleInputTextForProfile(slice.orig_key, slice.mutable_raw,
                                     profile)) {
    return res;
  }
  const bool is_known_english =
      slice.leading_fixed.empty() && slice.trailing_fixed.empty() &&
      IsKnownEnglishWord(slice.mutable_raw);
  if ((is_known_english && active_profile == "coding") ||
      IsSubsliceOfKnownEnglishTokenFromSpans(request, segments, seg_start,
                                             seg_end, spans)) {
    return res;
  }

  // Compute baseline (original) Viterbi cost on `[seg_start, seg_end)`.
  int32_t orig_viterbi_cost = 0;
  int32_t max_orig_wcost = 0;
  int32_t max_min_seg_wcost = 0;
  std::string orig_top_value;
  bool any_english_fallback = false;
  for (size_t i = seg_start; i < seg_end; ++i) {
    const Segment& seg = segments.segment(i);
    max_min_seg_wcost = std::max(max_min_seg_wcost, MinLexicalWcost(seg));
    if (seg.candidates_size() > 0) {
      const converter::Candidate& c0 = seg.candidate(0);
      orig_viterbi_cost += c0.cost;
      max_orig_wcost = std::max(max_orig_wcost, c0.wcost);
      orig_top_value.append(c0.value);
      if ((c0.attributes & converter::Attribute::ENGLISH) != 0) {
        any_english_fallback = true;
      }
    } else {
      orig_viterbi_cost += 20000;
      max_orig_wcost = std::max(max_orig_wcost, 20000);
      orig_top_value.append(seg.key());
    }
  }

  if (any_english_fallback && active_profile == "coding") {
    return res;
  }

  const bool has_gru = (gru_model != nullptr && gru_model->is_loaded() &&
                        indexer != nullptr);
  const bool has_ascii_in_key =
      ContainsUnconvertedInputKey(slice.orig_key, profile);
  const bool has_double_sokuon = absl::StrContains(slice.orig_key, "っっ");
  const bool has_structural_typo = has_ascii_in_key || has_double_sokuon;
  const bool obvious_alphabet_typo =
      HasObviousIsolatedAlphabetTypoForProfile(slice.orig_key, profile);
  res.has_structural_typo = has_structural_typo;
  res.promote_top1 = obvious_alphabet_typo;
  // In Live Conversion, strictly require an obvious isolated lowercase
  // alphabet typo (single letter or 2-letter consonant cluster mixed with
  // kana); never auto-rewrite pure-hiragana, "っっ", symbols, uppercase
  // abbreviations, or 3+ letter ASCII runs.
  if (opts.live_mode && !obvious_alphabet_typo) {
    return res;
  }
  const bool high_viterbi =
      !opts.live_mode && (max_orig_wcost >= opts.trigger_viterbi_cost);
  res.stage1_triggered = has_structural_typo || high_viterbi;

  const double effective_ctx_threshold =
      opts.live_mode
          ? std::min(opts.context_trigger_log_prob_per_char,
                     kLiveStage2LogProbCap)
          : opts.context_trigger_log_prob_per_char;

  // Fast exit in live mode (or when Stage 2 cannot trigger) BEFORE any GRU
  // forward passes or cache locking.
  if (!res.stage1_triggered &&
      (opts.live_mode ||
       (!force_stage2_trigger && (!opts.enable_context_detection || !has_gru)))) {
    return res;
  }

  const std::string left_context =
      BuildWindowLeftContext(&request, segments, seg_start);
  if (!res.stage1_triggered && !force_stage2_trigger && left_context.empty()) {
    return res;
  }

  // Compute GRU baseline lazily: only upfront when needed to decide Stage 2.
  gruscorer::GruContext gru_ctx;
  float orig_gru_lp = 0.0f;
  bool gru_baseline_computed = false;
  auto ensure_gru_baseline = [&]() {
    if (gru_baseline_computed || !has_gru) {
      return;
    }
    gru_baseline_computed = true;
    if (!left_context.empty()) {
      gru_ctx = gru_model->ComputeContext(*indexer, left_context);
    }
    if (!orig_top_value.empty()) {
      orig_gru_lp = gru_model->ScoreStringWithContext(
          *indexer, orig_top_value, gru_ctx, /*normalize=*/true);
    }
  };

  bool allow_stage2_context = false;
  if (!opts.live_mode) {
    if (force_stage2_trigger) {
      allow_stage2_context = true;
    } else if (!res.stage1_triggered && opts.enable_context_detection &&
               has_gru && !left_context.empty()) {
      ensure_gru_baseline();
      allow_stage2_context =
          (static_cast<double>(orig_gru_lp) <= effective_ctx_threshold);
    }
  }
  res.stage2_triggered = allow_stage2_context;
  if (!res.stage1_triggered && !res.stage2_triggered) {
    return res;
  }
  res.triggered = true;

  std::string cache_key;
  {
    const uint64_t sup_epoch = suppression_cache_.epoch();
    absl::MutexLock cache_lock(span_cache_mutex_);
    cache_key = absl::StrFormat(
        "%d%c%d%c%d%c%d%c%d%c%d%c%d%c%d%c%d%c%zu%c%.2f%c%.2f%c%.2f%c%.2f%c"
        "%.2f%c%.2f%c%.2f%c%.2f%c%.2f%c%.2f%c%llu%c%llu%c%llu%c",
        opts.live_mode ? 1 : 0, '\0', opts.max_edit_distance, '\0',
        opts.max_viterbi_candidates, '\0', opts.trigger_viterbi_cost, '\0',
        opts.enable_context_detection ? 1 : 0, '\0',
        slice.leading_uppercase_fold ? 1 : 0, '\0', has_gru ? 1 : 0, '\0',
        any_english_fallback ? 1 : 0, '\0',
        segments.conversion_segments_size() == 1 ? 1 : 0, '\0',
        opts.max_romaji_beam, '\0', effective_ctx_threshold, '\0',
        opts.edit_cost_weight, '\0', opts.suggest_margin, '\0',
        opts.auto_fix_margin, '\0', opts.gru_score_weight, '\0',
        opts.katakana_multiplier, '\0', opts.hiragana_multiplier, '\0',
        opts.hiragana_length_power, '\0', opts.alphabet_multiplier, '\0',
        opts.english_priority_bonus, '\0',
        static_cast<unsigned long long>(span_cache_epoch_), '\0',
        static_cast<unsigned long long>(sup_epoch), '\0',
        static_cast<unsigned long long>(profile.fingerprint), '\0');
    auto append_lp = [&cache_key](absl::string_view s) {
      absl::StrAppend(&cache_key, s.size(), ":", s, "\0");
    };
    append_lp(opts.keyboard_layout);
    append_lp(opts.custom_keyboard_rows);
    append_lp(opts.custom_vowel_keys);
    append_lp(opts.custom_yoon_keys);
    append_lp(active_profile);
    append_lp(left_context);
    append_lp(slice.orig_key);
    append_lp(slice.leading_fixed);
    append_lp(slice.mutable_raw);
    append_lp(slice.trailing_fixed);
    append_lp(orig_top_value);
    absl::StrAppend(&cache_key, orig_viterbi_cost, "\0", max_orig_wcost, "\0",
                    force_stage2_trigger ? 1 : 0);
    if (auto it = span_cache_map_.find(cache_key);
        it != span_cache_map_.end()) {
      span_cache_lru_.splice(span_cache_lru_.begin(), span_cache_lru_,
                             it->second.second);
      return it->second.first;
    }
  }

  auto store_span_cache = [&](const TypoCorrectSpanResult& to_store) {
    if (to_store.timed_out || cache_key.empty()) {
      return;
    }
    absl::MutexLock cache_lock(span_cache_mutex_);
    auto it = span_cache_map_.find(cache_key);
    if (it != span_cache_map_.end()) {
      span_cache_lru_.splice(span_cache_lru_.begin(), span_cache_lru_,
                             it->second.second);
      it->second.first = to_store;
    } else {
      while (span_cache_map_.size() >= kMaxSpanCacheEntries &&
             !span_cache_lru_.empty()) {
        span_cache_map_.erase(span_cache_lru_.back());
        span_cache_lru_.pop_back();
      }
      span_cache_lru_.push_front(cache_key);
      span_cache_map_.emplace(
          cache_key, std::make_pair(to_store, span_cache_lru_.begin()));
    }
  };

  ensure_gru_baseline();

  const bool is_stage2 = !res.stage1_triggered;
  const bool all_hira_contextual =
      !has_ascii_in_key && !has_double_sokuon && !left_context.empty();
  TypoCorrectionOptions eval_opts = opts;
  if (!opts.live_mode && all_hira_contextual) {
    // Under non-empty left context in Normal Conversion, normalized per-char
    // GRU slightly underweights multi-char content words relative to Viterbi.
    eval_opts.gru_score_weight = opts.gru_score_weight * 1.5;
  }

  const double orig_mult = ComputeScriptMultiplier(orig_top_value, eval_opts);
  const double orig_weighted_gru =
      static_cast<double>(orig_gru_lp) * orig_mult;
  double orig_total_cost =
      static_cast<double>(orig_viterbi_cost) -
      eval_opts.gru_score_weight * orig_weighted_gru;
  if (any_english_fallback) {
    orig_total_cost -= opts.english_priority_bonus;
  }
  res.orig_total_cost = orig_total_cost;

  const dictionary::DictionaryInterface* dict = nullptr;
  const ImmutableConverterInterface* imm = nullptr;
  {
    absl::MutexLock l(deps_mutex_);
    dict = dictionary_;
    imm = immutable_converter_;
  }

  const bool structural_normal = has_structural_typo && !opts.live_mode;
  // Stage A: Trie-guided physical-layout beam generation.
  const size_t beam_limit =
      all_hira_contextual
          ? std::max<size_t>(opts.max_romaji_beam, 128)
          : (structural_normal ? std::max<size_t>(opts.max_romaji_beam, 96)
                               : opts.max_romaji_beam);
  const auto phys_map = GetPhysicalKeyboardMap(opts.keyboard_layout,
                                               opts.custom_keyboard_rows);
  bool beam_timed_out = false;
  std::vector<RomajiEditCandidate> romaji_cands =
      GenerateRomajiCandidatesInternal(
          slice.mutable_raw, table, profile, *phys_map, opts.max_edit_distance,
          beam_limit, slice.leading_uppercase_fold,
          /*allow_vowel_subs=*/all_hira_contextual, deadline, &beam_timed_out);
  if (beam_timed_out) {
    res.timed_out = true;
    return res;
  }
  res.generated_readings = romaji_cands.size();
  if (romaji_cands.empty()) {
    if (imm != nullptr) {
      store_span_cache(res);
    }
    return res;
  }

  struct RankedReading {
    std::string full_reading;
    double edit_cost = 0.0;
    int edits_used = 0;
    double heuristic_cost = 0.0;
  };
  std::vector<RankedReading> filtered_readings;
  filtered_readings.reserve(romaji_cands.size());

  const bool fixed_anchors_are_hiragana =
      (slice.leading_fixed.empty() ||
       Util::IsScriptType(slice.leading_fixed, Util::HIRAGANA)) &&
      (slice.trailing_fixed.empty() ||
       Util::IsScriptType(slice.trailing_fixed, Util::HIRAGANA));

  const size_t max_dict_checks = std::min(
      romaji_cands.size(),
      opts.time_bounded
          ? kMaxDictFilterCandidatesLive
          : (all_hira_contextual
                 ? kMaxDictFilterCandidatesStage2
                 : (structural_normal ? kMaxDictFilterCandidatesStructuralConv
                                      : kMaxDictFilterCandidatesConv)));
  for (size_t ri = 0; ri < max_dict_checks; ++ri) {
    if (opts.time_bounded && absl::Now() >= deadline) {
      res.timed_out = true;
      break;
    }
    const RomajiEditCandidate& rc = romaji_cands[ri];
    std::string full_reading =
        absl::StrCat(slice.leading_fixed, rc.hiragana, slice.trailing_fixed);
    if (full_reading == slice.orig_key) {
      continue;
    }
    if (suppression_cache_.IsSuppressed(slice.orig_key, full_reading)) {
      continue;
    }

    double heuristic =
        (all_hira_contextual
             ? 1200.0
             : (structural_normal
                    ? std::min(std::max(opts.edit_cost_weight, 1600.0), 1800.0)
                    : std::max(opts.edit_cost_weight, 2400.0))) *
        rc.edit_cost;
    if (dict != nullptr) {
      const absl::string_view check_target =
          fixed_anchors_are_hiragana ? absl::string_view(full_reading)
                                     : absl::string_view(rc.hiragana);
      std::optional<int64_t> dp_cost = ComputeDictionaryReachabilityCost(
          *dict, request.options(), check_target);
      if (!dp_cost.has_value()) {
        continue;
      }
      heuristic += static_cast<double>(*dp_cost);
    }
    filtered_readings.push_back(
        {std::move(full_reading), rc.edit_cost, rc.edits_used, heuristic});
  }

  std::stable_sort(filtered_readings.begin(), filtered_readings.end(),
                   [](const RankedReading& a, const RankedReading& b) {
                     return a.heuristic_cost < b.heuristic_cost;
                   });
  res.dict_filtered_readings = filtered_readings.size();

  if (filtered_readings.empty() || imm == nullptr) {
    if (imm != nullptr) {
      store_span_cache(res);
    }
    return res;
  }

  const size_t base_max_viterbi =
      static_cast<size_t>(std::max<int32_t>(1, opts.max_viterbi_candidates));
  const size_t max_viterbi =
      structural_normal ? std::max<size_t>(base_max_viterbi, 12)
                        : base_max_viterbi;
  if (filtered_readings.size() > max_viterbi) {
    filtered_readings.resize(max_viterbi);
  }

  // Stage B2: Budget-bounded local ImmutableConverter::Convert evaluation.
  // Copy only candidate(0) for preceding HISTORY/FIXED_VALUE segments (or
  // synthesize a fallback candidate if empty) to prevent both OOB crashes in
  // ImmutableConverter and deep copying 50-200 candidates per Viterbi trial.
  Segments base_segments;
  const size_t hist_size = segments.history_segments_size();
  for (size_t i = 0; i < seg_start;) {
    const Segment& src = segments.segment(i);
    const size_t span =
        src.candidates_size() > 0
            ? std::max<size_t>(
                  1, src.candidate(0).effective_converted_segment_count())
            : 1;
    if (src.candidates_size() > 0 || !src.key().empty()) {
      Segment* copy_seg = base_segments.add_segment();
      copy_seg->set_segment_type(i < hist_size ? Segment::HISTORY
                                               : Segment::FIXED_VALUE);
      if (src.candidates_size() > 0) {
        const converter::Candidate& c0 = src.candidate(0);
        copy_seg->set_key(span > 1 && !c0.key.empty() ? c0.key : src.key());
        converter::Candidate* dst_c0 = copy_seg->add_candidate();
        *dst_c0 = c0;
        if (span > 1) {
          dst_c0->converted_segment_count = 1;
        }
      } else {
        copy_seg->set_key(src.key());
        converter::Candidate* dummy = copy_seg->add_candidate();
        dummy->key = std::string(src.key());
        dummy->content_key = dummy->key;
        dummy->value = dummy->key;
        dummy->content_value = dummy->key;
      }
    }
    i += std::min(span, seg_start - i);
  }
  base_segments.set_preceding_text(segments.preceding_text());
  const size_t target_seg_idx = base_segments.segments_size();
  Segment* target_seg = base_segments.add_segment();
  target_seg->set_segment_type(Segment::FREE);

  ConversionOptions conv_options = request.options();
  conv_options.request_type = RequestType::CONVERSION;
  conv_options.create_partial_candidates = false;
  conv_options.max_conversion_candidates_size = 8;

  // For pure-hiragana spans, compare against an apples-to-apples conversion of
  // `slice.orig_key` inside the exact same `base_segments` (no right-boundary
  // transition bias from downstream segments).
  double effective_orig_total_cost = orig_total_cost;
  if (!has_structural_typo) {
    Segments orig_tmp = base_segments;
    orig_tmp.mutable_segment(target_seg_idx)->set_key(slice.orig_key);
    if (imm->Convert(conv_options, &orig_tmp)) {
      const std::vector<TypoSurfaceOption> orig_surf = ExtractSurfaceOptions(
          orig_tmp, target_seg_idx, eval_opts, gru_model, indexer, gru_ctx);
      if (!orig_surf.empty() && orig_surf.front().wcost < 15000) {
        effective_orig_total_cost =
            std::min(effective_orig_total_cost, orig_surf.front().total_cost);
      }
    }
  }
  res.orig_total_cost = effective_orig_total_cost;

  for (const RankedReading& rr : filtered_readings) {
    if (!has_structural_typo &&
        IsParticleOnlyOrBoundaryDropEdit(slice.orig_key, rr.full_reading,
                                         rr.edits_used)) {
      continue;
    }
    if (opts.time_bounded &&
        (absl::Now() >= deadline ||
         (res.viterbi_evaluated_readings >= 1 &&
          absl::Now() + absl::Microseconds(700) >= deadline))) {
      res.timed_out = true;
      break;
    }

    Segments tmp_segments = base_segments;
    tmp_segments.mutable_segment(target_seg_idx)->set_key(rr.full_reading);
    if (!imm->Convert(conv_options, &tmp_segments)) {
      continue;
    }
    ++res.viterbi_evaluated_readings;

    std::vector<TypoSurfaceOption> surface_opts = ExtractSurfaceOptions(
        tmp_segments, target_seg_idx, eval_opts, gru_model, indexer, gru_ctx);
    if (surface_opts.empty()) {
      continue;
    }

    const double eff_edit_weight =
        (!opts.live_mode && is_stage2)
            ? std::min(eval_opts.edit_cost_weight, 1500.0)
            : (structural_normal
                   ? std::min(eval_opts.edit_cost_weight, 1900.0)
                   : ((!opts.live_mode && all_hira_contextual)
                          ? std::min(eval_opts.edit_cost_weight, 1900.0)
                          : eval_opts.edit_cost_weight));
    const double total_cost =
        surface_opts.front().total_cost + eff_edit_weight * rr.edit_cost;
    // Output plausibility ceiling: reject incoherent multi-segment gibberish
    // (common on unknown English/tech words like "docker" -> "土かける") even
    // when the broken ASCII baseline has inflated 30k+ unknown word costs.
    const size_t reading_chars = Util::CharsLen(rr.full_reading);
    const size_t orig_key_chars = Util::CharsLen(slice.orig_key);
    if (!left_context.empty() && !has_ascii_in_key && !has_double_sokuon &&
        segments.conversion_segments_size() == 1 &&
        max_orig_wcost < 5000 && reading_chars <= 2 && orig_key_chars >= 3 &&
        surface_opts.front().value == rr.full_reading) {
      continue;
    }
    const size_t multi_seg_slack =
        (res.stage1_triggered && !is_known_english &&
         surface_opts.front().segment_count > 1)
            ? std::min<size_t>(surface_opts.front().segment_count - 1, 2)
            : 0;
    const double max_surface_total_cost =
        (is_stage2 ? 14500.0 : 13200.0) +
        900.0 * static_cast<double>(
                    reading_chars > 5 ? (reading_chars - 5) : 0) +
        2200.0 * static_cast<double>(multi_seg_slack);
    const double unboosted_surface_total = surface_opts.front().total_cost;
    if (unboosted_surface_total > max_surface_total_cost) {
      continue;
    }
    // Known valid English words (e.g. "cache", "parser", "rebase", "tensor")
    // are only overridden by ultra-confident lexical Japanese matches (e.g.
    // "tokyo" -> "東京"), evaluated with unrelaxed edit_cost_weight.
    const double strict_total_cost =
        surface_opts.front().total_cost + opts.edit_cost_weight * rr.edit_cost;
    if (is_known_english &&
        (strict_total_cost > 12000.0 || surface_opts.front().cost > 5000)) {
      continue;
    }
    const bool sokuon_norm =
        has_double_sokuon && !absl::StrContains(rr.full_reading, "っっ") &&
        surface_opts.front().value == orig_top_value &&
        surface_opts.front().cost <= orig_viterbi_cost + 500;
    const double min_suggest_margin =
        opts.live_mode
            ? (has_structural_typo ? opts.auto_fix_margin
                                   : std::max(opts.auto_fix_margin, 3200.0))
            : (structural_normal
                   ? std::min(opts.suggest_margin, 500.0)
                   : (res.stage1_triggered
                          ? opts.suggest_margin
                          : std::max(opts.suggest_margin,
                                     kStage2ContextMinSuggestMargin)));
    const double required_margin =
        sokuon_norm
            ? (-eff_edit_weight * rr.edit_cost - 200.0)
            : min_suggest_margin;
    const double margin = effective_orig_total_cost - total_cost;
    if (margin < required_margin) {
      continue;
    }

    TypoCandidate tc;
    tc.reading = rr.full_reading;
    tc.edit_cost = rr.edit_cost;
    tc.edits_used = rr.edits_used;
    tc.reading_total_cost = total_cost;
    tc.margin_over_orig = margin;
    tc.surface_options = std::move(surface_opts);
    res.candidates.push_back(std::move(tc));
  }

  std::sort(res.candidates.begin(), res.candidates.end(),
            [](const TypoCandidate& a, const TypoCandidate& b) {
              return a.reading_total_cost < b.reading_total_cost;
            });
  if (!res.candidates.empty() && !slice.orig_key.empty()) {
    absl::MutexLock rlock(revert_mutex_);
    if (offered_orig_keys_.size() > 128) {
      offered_orig_keys_.clear();
    }
    for (const TypoCandidate& tc : res.candidates) {
      if (!tc.reading.empty() && tc.reading != slice.orig_key) {
        offered_orig_keys_[tc.reading] = slice.orig_key;
      }
    }
  }
  store_span_cache(res);
  return res;
}

bool TypoCorrector::ApplyNormalConversionCorrections(
    const ConversionRequest& request, const GruPenaltyConfig& config,
    double effective_alpha, absl::string_view active_profile,
    const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
    Segments* segments) {
  return ApplyConversionCorrections(
      request, config, effective_alpha, active_profile, gru_model, indexer,
      /*is_live_conversion=*/false, segments);
}

bool TypoCorrector::ApplyLiveConversionCorrections(
    const ConversionRequest& request, const GruPenaltyConfig& config,
    double effective_alpha, absl::string_view active_profile,
    const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
    Segments* segments) {
  return ApplyConversionCorrections(
      request, config, effective_alpha, active_profile, gru_model, indexer,
      /*is_live_conversion=*/true, segments);
}

bool TypoCorrector::ApplyConversionCorrections(
    const ConversionRequest& request, const GruPenaltyConfig& config,
    double effective_alpha, absl::string_view active_profile,
    const gruscorer::GruModel* gru_model, const charindex::CharIndex* indexer,
    bool is_live_conversion, Segments* segments) {
  if (segments == nullptr || !config.enable_typo_correction ||
      (is_live_conversion && !config.enable_live_typo_correction) ||
      request.config().preedit_method() == config::Config::KANA ||
      request.options().skip_slow_rewriters) {
    return false;
  }

  const TypoCorrectionOptions opts = TypoCorrectionOptions::FromGruConfig(
      config, is_live_conversion, effective_alpha);
  if (!opts.enable) {
    return false;
  }

  std::shared_ptr<const composer::Table> table = request.composer().table();
  if (!table) {
    table = composer::Table::GetSharedDefaultTable();
  }
  const std::shared_ptr<const TableProfile> profile_ptr = GetCachedTableProfile(
      table, opts.custom_vowel_keys, opts.custom_yoon_keys);
  const TableProfile& profile = *profile_ptr;

  const size_t hist_size = segments->history_segments_size();
  const size_t total_segs = segments->segments_size();

  // In live mode, only structural typos (unconverted ASCII / "っっ") can ever
  // trigger. Fast-scan segments before allocating GetChunkSpans().
  if (is_live_conversion) {
    bool any_live_structural = false;
    for (size_t k = hist_size; k < total_segs; ++k) {
      const absl::string_view key = segments->segment(k).key();
      if (ContainsUnconvertedInputKey(key, profile) ||
          absl::StrContains(key, "っっ")) {
        any_live_structural = true;
        break;
      }
    }
    if (!any_live_structural) {
      return false;
    }
  }

  const std::vector<composer::ChunkSpan> spans =
      request.composer().GetChunkSpans();
  if (IsCodeOrUrlSessionRawFromSpans(spans, profile)) {
    return false;
  }

  const auto pass_deadline =
      (opts.time_bounded && opts.budget_ms > 0)
          ? absl::Now() + absl::Milliseconds(opts.budget_ms)
          : absl::InfiniteFuture();
  const absl::Time stage2_deadline =
      (opts.time_bounded && opts.budget_ms > 0)
          ? (pass_deadline - absl::Microseconds(1500))
          : absl::InfiniteFuture();

  const bool has_gru =
      (gru_model != nullptr && gru_model->is_loaded() && indexer != nullptr);
  const bool is_manual_resize = request.options().is_manual_segment_resize;

  bool modified = false;
  // Upper exclusive index of already-committed/covered multi-segment spans
  // (existing or newly inserted). No subsequent left-expansion may cross below
  // `protected_end`, preventing overlapping/intersecting segment spans.
  size_t protected_end = hist_size;
  for (size_t i = hist_size; i < total_segs;) {
    if (opts.time_bounded && absl::Now() >= pass_deadline) {
      break;
    }
    const Segment& seg = segments->segment(i);
    const bool seg_has_ascii = ContainsUnconvertedInputKey(seg.key(), profile);
    const bool seg_double_sokuon = absl::StrContains(seg.key(), "っっ");
    int32_t top_wcost = 20000;
    uint32_t top_attrs = 0;
    std::string top_val(seg.key());
    size_t top_seg_count = 1;
    if (seg.candidates_size() > 0) {
      const converter::Candidate& top_cand = seg.candidate(0);
      top_wcost = top_cand.wcost;
      top_attrs = top_cand.attributes;
      top_val = top_cand.value;
      top_seg_count = std::max<size_t>(
          1, top_cand.effective_converted_segment_count());
    }
    if (seg.segment_type() == Segment::FIXED_VALUE ||
        (seg.candidates_size() == 0 && !seg_has_ascii) ||
        IsSymbolOrPunctuationOnlySegment(seg)) {
      const size_t next_i = std::min(i + top_seg_count, total_segs);
      if (seg.segment_type() == Segment::FIXED_VALUE || top_seg_count > 1) {
        protected_end = std::max(protected_end, next_i);
      }
      i = next_i;
      continue;
    }
    if (top_seg_count > 1 ||
        (top_attrs & (converter::Attribute::COMMAND_CANDIDATE |
                      converter::Attribute::TYPING_CORRECTION |
                      converter::Attribute::USER_DICTIONARY)) != 0) {
      const size_t next_i = std::min(i + top_seg_count, total_segs);
      protected_end = std::max(protected_end, next_i);
      i = next_i;
      continue;
    }
    if ((top_attrs & converter::Attribute::ENGLISH) != 0 &&
        active_profile == "coding") {
      ++i;
      continue;
    }

    // Quick anomaly pre-check on segment `i` before constructing window/GRU ctx.
    const bool prev_seg_has_unfixed_ascii =
        (i > hist_size &&
         ContainsUnconvertedInputKey(segments->segment(i - 1).key(), profile));
    const bool seg_high_cost =
        !is_live_conversion && (top_wcost >= opts.trigger_viterbi_cost);
    bool seg_low_gru = false;
    bool seg_low_gru_pair = false;
    if (!is_live_conversion && !seg_has_ascii && !seg_double_sokuon &&
        !seg_high_cost && !prev_seg_has_unfixed_ascii &&
        opts.enable_context_detection && has_gru && !top_val.empty() &&
        (!opts.time_bounded || absl::Now() < stage2_deadline)) {
      const std::string lctx = BuildWindowLeftContext(&request, *segments, i);
      const double ctx_thresh =
          is_live_conversion
              ? std::min(opts.context_trigger_log_prob_per_char,
                         kLiveStage2LogProbCap)
              : opts.context_trigger_log_prob_per_char;
      if (!lctx.empty()) {
        const gruscorer::GruContext gctx =
            gru_model->ComputeContext(*indexer, lctx);
        const float lp = gru_model->ScoreStringWithContext(
            *indexer, top_val, gctx, /*normalize=*/true);
        seg_low_gru = (static_cast<double>(lp) <= ctx_thresh);
        if (!seg_low_gru && i + 1 < total_segs &&
            Util::CharsLen(seg.key()) <= 2 &&
            Util::CharsLen(segments->segment(i + 1).key()) <= 3) {
          const Segment& next_seg = segments->segment(i + 1);
          if (next_seg.segment_type() == Segment::FREE ||
              next_seg.segment_type() == Segment::FIXED_BOUNDARY) {
            const std::string next_val(
                next_seg.candidates_size() > 0 ? next_seg.candidate(0).value
                                               : next_seg.key());
            const float lp_pair = gru_model->ScoreStringWithContext(
                *indexer, absl::StrCat(top_val, next_val), gctx,
                /*normalize=*/true);
            if (static_cast<double>(lp_pair) <= ctx_thresh) {
              seg_low_gru = true;
              seg_low_gru_pair = true;
            }
          }
        }
      }
    }

    if (!seg_has_ascii && !seg_double_sokuon && !seg_high_cost &&
        !seg_low_gru) {
      ++i;
      continue;
    }

    const bool seg_is_manual_fixed_boundary =
        is_manual_resize && (seg.segment_type() == Segment::FIXED_BOUNDARY);
    const bool allow_fixed_boundary =
        !is_manual_resize &&
        (seg_has_ascii || seg_double_sokuon || seg_high_cost || seg_low_gru);
    // Expand window across adjacent broken/short segments while staying within
    // max lengths. Auto-resized segments in StartConversion receive
    // FIXED_BOUNDARY from Converter, so allow joining FIXED_BOUNDARY on
    // triggered anomaly spans — except during explicit manual segment resizing
    // where user-chosen FIXED_BOUNDARY edges must be respected verbatim.
    size_t win_start = i;
    size_t win_end = i + 1;
    auto seg_can_join = [&](size_t idx) -> bool {
      if (idx < protected_end || idx >= total_segs) return false;
      const Segment& s = segments->segment(idx);
      const bool s_ascii = ContainsUnconvertedInputKey(s.key(), profile);
      if ((s.segment_type() != Segment::FREE &&
           !(allow_fixed_boundary &&
             s.segment_type() == Segment::FIXED_BOUNDARY)) ||
          (s.candidates_size() == 0 && !s_ascii)) {
        return false;
      }
      if (s.candidates_size() > 0) {
        const auto& c0 = s.candidate(0);
        if (c0.effective_converted_segment_count() > 1 ||
            (c0.attributes & (converter::Attribute::COMMAND_CANDIDATE |
                              converter::Attribute::TYPING_CORRECTION |
                              converter::Attribute::USER_DICTIONARY)) != 0 ||
            (!s_ascii &&
             (c0.attributes & converter::Attribute::DISABLE_RESCORING) != 0)) {
          return false;
        }
      }
      return !IsSymbolOrPunctuationOnlySegment(s);
    };

    const size_t trigger_chars = Util::CharsLen(seg.key());
    const bool trigger_is_structural = (seg_has_ascii || seg_double_sokuon);
    size_t window_chars = trigger_chars;
    bool joined_only_codas = true;
    bool prev_tail_structural_or_coda =
        trigger_is_structural || (seg.key() == "ん" || seg.key() == "っ");
    while (!seg_is_manual_fixed_boundary && win_end < total_segs &&
           seg_can_join(win_end)) {
      const Segment& next_seg = segments->segment(win_end);
      const size_t next_chars = Util::CharsLen(next_seg.key());
      const bool next_has_kanji =
          next_seg.candidates_size() > 0 &&
          Util::ContainsScriptType(next_seg.candidate(0).value, Util::KANJI);
      const bool next_is_coda_only =
          (next_seg.key() == "ん" || next_seg.key() == "っ");
      const bool next_has_structural =
          ContainsUnconvertedInputKey(next_seg.key(), profile) ||
          absl::StrContains(next_seg.key(), "っっ");
      const bool next_broken =
          next_has_structural ||
          (next_seg.candidates_size() > 0 &&
           next_seg.candidate(0).wcost >= opts.trigger_viterbi_cost &&
           !(next_chars >= 4 && next_has_kanji)) ||
          ((trigger_is_structural || prev_tail_structural_or_coda) &&
           next_chars <= 2) ||
          (seg_low_gru_pair && win_end == i + 1);
      // Allow joining at most one following normal <=3-char word after
      // broken ASCII / coda-only segments (e.g. "dw|ん|しゃで", "hw|ん|かんを").
      const bool allow_one_normal_after_codas =
          (!next_broken && joined_only_codas && next_chars <= 3);
      const bool allow_one_trailing_completion =
          (trigger_is_structural || seg_high_cost) && (win_end == i + 1);
      if (window_chars + next_chars > kMaxWindowHiraganaChars ||
          (!next_broken && !allow_one_trailing_completion &&
           !allow_one_normal_after_codas)) {
        break;
      }
      window_chars += next_chars;
      ++win_end;
      prev_tail_structural_or_coda =
          next_has_structural || next_is_coda_only;
      if (!next_is_coda_only && !next_has_structural) {
        joined_only_codas = false;
      }
      if (!next_broken && !seg_low_gru_pair) {
        break;
      }
    }

    auto can_merge_left = [&](size_t left_idx, size_t cur_chars) -> bool {
      if (seg_is_manual_fixed_boundary || left_idx < protected_end ||
          !seg_can_join(left_idx)) {
        return false;
      }
      const Segment& prev_seg = segments->segment(left_idx);
      if (prev_seg.candidates_size() > 0 &&
          (prev_seg.candidate(0).attributes &
           converter::Attribute::TYPING_CORRECTION) != 0) {
        return false;
      }
      return cur_chars + Util::CharsLen(prev_seg.key()) <= 9;
    };

    for (int left_steps = 0;
         !seg_is_manual_fixed_boundary && left_steps < 2 &&
         win_start > protected_end &&
         can_merge_left(win_start - 1, window_chars);
         ++left_steps) {
      const Segment& prev_seg = segments->segment(win_start - 1);
      const size_t prev_chars = Util::CharsLen(prev_seg.key());
      const bool prev_ascii =
          ContainsUnconvertedInputKey(prev_seg.key(), profile);
      const int32_t prev_wcost =
          prev_seg.candidates_size() > 0 ? prev_seg.candidate(0).wcost : 20000;
      const bool prev_katakana =
          prev_seg.candidates_size() > 0 &&
          !prev_seg.candidate(0).value.empty() &&
          Util::IsScriptType(prev_seg.candidate(0).value, Util::KATAKANA);
      const bool unstable_prev_katakana =
          prev_katakana &&
          (((seg_has_ascii || seg_double_sokuon) && prev_wcost >= 4500) ||
           prev_wcost >= 7000);
      const bool direct_short_ascii_left =
          (left_steps == 0 && win_start == i &&
           (seg_has_ascii || seg_double_sokuon) && trigger_chars <= 2 &&
           prev_chars <= 2 && window_chars + prev_chars <= 6);
      const bool unstable_left =
          prev_ascii || absl::StrContains(prev_seg.key(), "っっ") ||
          ((seg_has_ascii || seg_double_sokuon || prev_chars <= 1)
               ? (prev_wcost >= 4000)
               : (prev_wcost >= opts.trigger_viterbi_cost)) ||
          unstable_prev_katakana ||
          (window_chars <= 3 && prev_chars <= 2 && prev_wcost >= 3200);
      if (!direct_short_ascii_left && !unstable_left) {
        break;
      }
      --win_start;
      window_chars += prev_chars;
    }

    auto window_blocked_in_live = [&](size_t ws, size_t we) -> bool {
      if (!is_live_conversion || we <= ws) {
        return false;
      }
      // In Live Conversion, strictly require an obvious isolated lowercase
      // alphabet typo across the window. Additionally, on the active typing
      // frontier (reaching the end of live preedit), wait until the final
      // broken syllable has closed into valid kana.
      std::string window_key;
      for (size_t k = ws; k < we; ++k) {
        window_key.append(segments->segment(k).key());
      }
      if (!HasObviousIsolatedAlphabetTypoForProfile(window_key, profile)) {
        return true;
      }
      if (we < total_segs) {
        return false;
      }
      return EndsWithIncompleteRomajiFrontier(segments->segment(we - 1).key(),
                                              profile);
    };

    if (is_live_conversion && window_blocked_in_live(win_start, win_end) &&
        win_end > i + 1) {
      window_chars -= Util::CharsLen(segments->segment(win_end - 1).key());
      --win_end;
    }

    bool any_live_eval_done = false;
    auto evaluate_window = [&](size_t ws, size_t we,
                               bool force_stage2 = false) {
      if (window_blocked_in_live(ws, we)) {
        return TypoCorrectSpanResult{};
      }
      if (opts.time_bounded && opts.budget_ms > 0) {
        const absl::Time now = absl::Now();
        if (now >= pass_deadline ||
            (any_live_eval_done &&
             now + absl::Microseconds(300) >= pass_deadline)) {
          return TypoCorrectSpanResult{};
        }
      }
      any_live_eval_done = true;
      return CorrectSegmentSpanInternal(
          request, *segments, ws, we, opts, active_profile, gru_model, indexer,
          /*force_stage2_trigger=*/seg_low_gru || force_stage2, spans, *table,
          pass_deadline, /*skip_code_url_check=*/true);
    };

    auto try_shrink_right = [&](TypoCorrectSpanResult& cur_res) {
      if (!cur_res.candidates.empty() || win_end <= i + 1) {
        return;
      }
      size_t shrunk_end = win_end;
      size_t shrunk_chars = window_chars;
      while (shrunk_end > i + 1) {
        const Segment& tail_seg = segments->segment(shrunk_end - 1);
        if (ContainsUnconvertedInputKey(tail_seg.key(), profile) ||
            absl::StrContains(tail_seg.key(), "っっ")) {
          break;
        }
        --shrunk_end;
        shrunk_chars -= Util::CharsLen(tail_seg.key());
        TypoCorrectSpanResult shrunk = evaluate_window(win_start, shrunk_end);
        if (!shrunk.candidates.empty()) {
          win_end = shrunk_end;
          window_chars = shrunk_chars;
          cur_res = std::move(shrunk);
          break;
        }
      }
    };

    TypoCorrectSpanResult result;
    struct EvaluatedWindow {
      size_t ws = 0;
      size_t we = 0;
      size_t chars = 0;
      double effective_gain = -1e18;
      TypoCorrectSpanResult res;
    };
    std::vector<EvaluatedWindow> alt_windows;

    if (seg_is_manual_fixed_boundary) {
      // User explicitly set this segment's boundary via manual resize:
      // evaluate typo correction on `[i, i + 1)` verbatim without
      // auto-expanding into neighbors.
      result = evaluate_window(i, i + 1);
    } else if (trigger_is_structural) {
      // Multi-width window search for structural typos (unconverted ASCII /
      // "っっ"): evaluate candidate spans ranging from narrow (broken core)
      // to wider spans absorbing adjacent short segments, then pick the span
      // maximizing common-superspan cost gain (`margin_over_orig`) with a
      // light penalty against pulling in unrelated extra segments.
      const size_t max_chars =
          is_live_conversion ? kMaxMultiWidthCharsLive : kMaxMultiWidthCharsConv;
      const size_t max_left_steps = is_live_conversion ? 1 : 2;
      const size_t max_right_steps = is_live_conversion ? 1 : 2;
      const size_t max_eval_windows = is_live_conversion ? 3 : 5;

      auto is_independent_long_kanji = [&](size_t idx) -> bool {
        const Segment& s = segments->segment(idx);
        if (ContainsUnconvertedInputKey(s.key(), profile) ||
            absl::StrContains(s.key(), "っっ")) {
          return false;
        }
        const size_t s_chars = Util::CharsLen(s.key());
        if (s_chars < 5 || s.candidates_size() == 0) {
          return false;
        }
        const auto& c0 = s.candidate(0);
        return c0.wcost < 5000 &&
               Util::ContainsScriptType(c0.value, Util::KANJI);
      };

      auto span_chars_len = [&](size_t ws, size_t we) -> size_t {
        size_t total = 0;
        for (size_t k = ws; k < we; ++k) {
          total += Util::CharsLen(segments->segment(k).key());
        }
        return total;
      };

      // Collect valid left starts starting from `win_start` (and also `i` if
      // `win_start < i` so narrower spans are fairly compared).
      std::vector<size_t> left_starts;
      auto push_unique = [](std::vector<size_t>& vec, size_t v) {
        if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
          vec.push_back(v);
        }
      };
      push_unique(left_starts, win_start);
      if (win_start < i) {
        push_unique(left_starts, i);
      }
      {
        size_t cur_l = win_start;
        for (size_t step = 0; step < max_left_steps && cur_l > protected_end;
             ++step) {
          const size_t cand_l = cur_l - 1;
          if (!seg_can_join(cand_l) || is_independent_long_kanji(cand_l)) {
            break;
          }
          const Segment& prev_seg = segments->segment(cand_l);
          if (prev_seg.candidates_size() > 0 &&
              (prev_seg.candidate(0).attributes &
               converter::Attribute::TYPING_CORRECTION) != 0) {
            break;
          }
          cur_l = cand_l;
          push_unique(left_starts, cur_l);
        }
      }

      auto boundary_splits_ascii_token = [&](size_t left_idx,
                                             size_t right_idx) -> bool {
        const absl::string_view lk = segments->segment(left_idx).key();
        const absl::string_view rk = segments->segment(right_idx).key();
        if (lk.empty() || rk.empty()) return false;
        const size_t l_chars = Util::CharsLen(lk);
        const absl::string_view l_last =
            Util::Utf8SubString(lk, l_chars - 1, 1);
        const absl::string_view r_first = Util::Utf8SubString(rk, 0, 1);
        if (ContainsUnconvertedInputKey(l_last, profile) &&
            ContainsUnconvertedInputKey(r_first, profile)) {
          return true;
        }
        auto is_all_ascii = [&](absl::string_view s) {
          bool any = false;
          for (ConstChar32Iterator it(s); !it.Done(); it.Next()) {
            if (!IsUnconvertedInputCodepoint(it.Get(), profile)) return false;
            any = true;
          }
          return any;
        };
        return (ContainsUnconvertedInputKey(lk, profile) && is_all_ascii(rk)) ||
               (is_all_ascii(lk) && ContainsUnconvertedInputKey(rk, profile));
      };

      // Collect valid right ends: initial `win_end`, right expansions, and
      // right-shrunk ends (stopping only if shrinking would slice a contiguous
      // ASCII token or drop a double-sokuon tail).
      std::vector<size_t> right_ends;
      push_unique(right_ends, win_end);
      {
        size_t cur_r = win_end;
        for (size_t step = 0; step < max_right_steps && cur_r < total_segs;
             ++step) {
          if (!seg_can_join(cur_r) || is_independent_long_kanji(cur_r)) {
            break;
          }
          ++cur_r;
          push_unique(right_ends, cur_r);
        }
      }
      {
        size_t cur_r = win_end;
        while (cur_r > i + 1) {
          const Segment& tail_seg = segments->segment(cur_r - 1);
          if (boundary_splits_ascii_token(cur_r - 2, cur_r - 1) ||
              absl::StrContains(tail_seg.key(), "っっ")) {
            break;
          }
          --cur_r;
          push_unique(right_ends, cur_r);
        }
      }

      // Order candidate `(ws, we)` pairs by priority so live conversion's
      // 3-window cap evaluates the most impactful spans first:
      // 1) core `(win_start, win_end)`, 2) left+1, 3) right+1, 4) left+1 & right+1,
      // then remaining combinations.
      std::vector<std::pair<size_t, size_t>> cand_pairs;
      auto add_pair = [&](size_t ws, size_t we) {
        if (ws >= we || ws > i || we <= i) return;
        const size_t chars = span_chars_len(ws, we);
        if (chars == 0 || chars > max_chars) return;
        // Avoid slicing the middle of a contiguous ASCII/English token (e.g.,
        // "docker" split into "ど|ck|er" -> don't split right at an ASCII
        // character boundary, while still allowing two separate Japanese typo
        // words like "tん|き" and "てsと" to split cleanly at kana boundaries).
        if (ws > hist_size && boundary_splits_ascii_token(ws - 1, ws)) {
          return;
        }
        if (we < total_segs && boundary_splits_ascii_token(we - 1, we)) {
          return;
        }
        const std::pair<size_t, size_t> p{ws, we};
        if (std::find(cand_pairs.begin(), cand_pairs.end(), p) ==
            cand_pairs.end()) {
          cand_pairs.push_back(p);
        }
      };
      add_pair(win_start, win_end);
      if (left_starts.size() > 1) add_pair(left_starts[1], win_end);
      if (right_ends.size() > 1) add_pair(win_start, right_ends[1]);
      if (left_starts.size() > 1 && right_ends.size() > 1) {
        add_pair(left_starts[1], right_ends[1]);
      }
      for (size_t ws : left_starts) {
        for (size_t we : right_ends) {
          add_pair(ws, we);
        }
      }

      std::vector<EvaluatedWindow> evaluated;
      size_t eval_count = 0;
      for (const auto& [ws, we] : cand_pairs) {
        if (eval_count >= max_eval_windows) {
          break;
        }
        TypoCorrectSpanResult cand_res = evaluate_window(ws, we);
        ++eval_count;
        if (cand_res.candidates.empty()) {
          continue;
        }
        const TypoCandidate& top = cand_res.candidates.front();
        const size_t seg_cnt =
            top.surface_options.empty()
                ? 1
                : std::max<size_t>(1, top.surface_options.front().segment_count);
        // Prefer merging an orphaned short ASCII stem with its preceding kana
        // into a single unified segment (e.g. "て|s|と" -> "テスト" over
        // "て"+"sと"->"手"+"所").
        const double stem_merge_bonus =
            (ws < i && seg_cnt == 1 && (we - ws) >= 2) ? 600.0 : 0.0;
        const double gain =
            top.margin_over_orig + stem_merge_bonus -
            350.0 * static_cast<double>(seg_cnt - 1);
        evaluated.push_back(EvaluatedWindow{
            ws, we, span_chars_len(ws, we), gain, std::move(cand_res)});
      }

      if (!evaluated.empty()) {
        // Pick the best window within 200.0 of max_gain preferring tighter
        // spans (strictly avoiding non-transitive std::sort comparators).
        double max_gain = evaluated[0].effective_gain;
        for (size_t idx = 1; idx < evaluated.size(); ++idx) {
          max_gain = std::max(max_gain, evaluated[idx].effective_gain);
        }
        size_t best_idx = 0;
        bool has_best = false;
        for (size_t idx = 0; idx < evaluated.size(); ++idx) {
          const auto& cur = evaluated[idx];
          if (cur.effective_gain < max_gain - 200.0) {
            continue;
          }
          if (!has_best) {
            best_idx = idx;
            has_best = true;
            continue;
          }
          const auto& best = evaluated[best_idx];
          const size_t cur_span = cur.we - cur.ws;
          const size_t best_span = best.we - best.ws;
          if (cur_span != best_span) {
            if (cur_span < best_span) best_idx = idx;
          } else if (cur.chars != best.chars) {
            if (cur.chars < best.chars) best_idx = idx;
          } else if (cur.effective_gain > best.effective_gain) {
            best_idx = idx;
          }
        }
        if (best_idx != 0) {
          std::swap(evaluated[0], evaluated[best_idx]);
        }
        if (evaluated.size() > 2) {
          std::sort(evaluated.begin() + 1, evaluated.end(),
                    [](const EvaluatedWindow& a, const EvaluatedWindow& b) {
                      if (a.effective_gain != b.effective_gain) {
                        return a.effective_gain > b.effective_gain;
                      }
                      if (a.we - a.ws != b.we - b.ws) {
                        return (a.we - a.ws) < (b.we - b.ws);
                      }
                      if (a.chars != b.chars) {
                        return a.chars < b.chars;
                      }
                      return a.ws < b.ws;
                    });
        }
        win_start = evaluated.front().ws;
        win_end = evaluated.front().we;
        window_chars = evaluated.front().chars;
        const double best_gain = evaluated.front().effective_gain;
        result = std::move(evaluated.front().res);
        if (!is_live_conversion) {
          auto is_safe_alt_extension = [&](size_t alt_we) -> bool {
            if (alt_we <= win_end) {
              return true;
            }
            // Only mix a wider alternative span when the extra trailing
            // segments `[win_end, alt_we)` are healthy free segments (no
            // separate structural typos or multi-segment candidates that could
            // conflict if the user switches between spans).
            for (size_t k = win_end; k < alt_we; ++k) {
              const Segment& extra = segments->segment(k);
              if (ContainsUnconvertedInputKey(extra.key(), profile) ||
                  absl::StrContains(extra.key(), "っっ") ||
                  extra.segment_type() == Segment::FIXED_VALUE ||
                  (is_manual_resize &&
                   extra.segment_type() == Segment::FIXED_BOUNDARY)) {
                return false;
              }
              if (extra.candidates_size() > 0 &&
                  extra.candidate(0).effective_converted_segment_count() > 1) {
                return false;
              }
            }
            return true;
          };
          for (size_t ei = 1; ei < evaluated.size(); ++ei) {
            if (evaluated[ei].ws == win_start && evaluated[ei].we != win_end &&
                (best_gain - evaluated[ei].effective_gain) <= 2500.0 &&
                is_safe_alt_extension(evaluated[ei].we)) {
              alt_windows.push_back(std::move(evaluated[ei]));
            }
          }
        }
      }
    } else {
      result = evaluate_window(win_start, win_end);
      try_shrink_right(result);
      const bool try_bos_1char_override =
          win_start == hist_size + 1 &&
          BuildWindowLeftContext(&request, *segments, hist_size).empty() &&
          Util::CharsLen(segments->segment(hist_size).key()) == 1 &&
          !result.candidates.empty();
      for (int extra_left = 0;
           (result.candidates.empty() ||
            (extra_left == 0 && try_bos_1char_override)) &&
           extra_left < 2 && win_start > protected_end &&
           can_merge_left(win_start - 1, window_chars);
           ++extra_left) {
        const Segment& prev_seg = segments->segment(win_start - 1);
        const size_t prev_chars = Util::CharsLen(prev_seg.key());
        const int32_t prev_wcost =
            prev_seg.candidates_size() > 0 ? prev_seg.candidate(0).wcost : 20000;
        const bool prev_broken =
            ContainsUnconvertedInputKey(prev_seg.key(), profile) ||
            prev_wcost >= opts.trigger_viterbi_cost;
        const bool allow_non_structural_left =
            prev_broken || prev_chars == 1 ||
            (prev_chars == 2 && prev_wcost >= 5500);
        if (!allow_non_structural_left || window_chars + prev_chars > 9) {
          break;
        }
        TypoCorrectSpanResult wider = evaluate_window(
            win_start - 1, win_end,
            extra_left == 0 &&
                (try_bos_1char_override || result.candidates.empty()));
        if (!result.candidates.empty()) {
          if (wider.candidates.empty()) {
            break;
          }
          const int32_t seg0_cost =
              prev_seg.candidates_size() > 0 ? prev_seg.candidate(0).cost : 8000;
          if (wider.candidates.front().reading_total_cost >
              result.candidates.front().reading_total_cost +
                  static_cast<double>(seg0_cost)) {
            break;
          }
        }
        --win_start;
        window_chars += prev_chars;
        result = std::move(wider);
      }
      try_shrink_right(result);
    }

    if (result.candidates.empty()) {
      ++i;
      continue;
    }

    std::string orig_window_key;
    for (size_t wi = win_start; wi < win_end; ++wi) {
      orig_window_key.append(segments->segment(wi).key());
    }

    {
      absl::MutexLock lock(revert_mutex_);
      if (offered_orig_keys_.size() > 128) {
        offered_orig_keys_.clear();
      }
      for (const TypoCandidate& tc : result.candidates) {
        offered_orig_keys_[tc.reading] = orig_window_key;
      }
      for (const EvaluatedWindow& alt : alt_windows) {
        std::string alt_orig_key;
        for (size_t wi = alt.ws; wi < alt.we; ++wi) {
          alt_orig_key.append(segments->segment(wi).key());
        }
        for (const TypoCandidate& tc : alt.res.candidates) {
          offered_orig_keys_.try_emplace(tc.reading, alt_orig_key);
        }
      }
    }

    Segment* head_seg = segments->mutable_segment(win_start);
    if (InjectCandidatesToSegment(result, win_end - win_start,
                                  config.show_gru_score, head_seg,
                                  is_live_conversion)) {
      modified = true;
    }

    size_t max_covered_end = win_end;
    // Also mix in strong alternative-span candidates sharing `win_start` in
    // Normal Conversion so the user can directly pick a narrower/wider
    // segmentation without manually resizing.
    if (!is_live_conversion && !alt_windows.empty() && head_seg != nullptr) {
      size_t insert_pos =
          result.promote_top1
              ? 0
              : std::min<size_t>(1, head_seg->candidates_size());
      while (insert_pos < head_seg->candidates_size() &&
             (head_seg->candidate(insert_pos).attributes &
              converter::Attribute::TYPING_CORRECTION) != 0) {
        ++insert_pos;
      }
      size_t alt_inserted = 0;
      for (const EvaluatedWindow& alt : alt_windows) {
        if (alt_inserted >= kMaxAltSpanCandidatesConv ||
            alt.res.candidates.empty()) {
          break;
        }
        const TypoCandidate& tc = alt.res.candidates.front();
        if (tc.surface_options.empty()) {
          continue;
        }
        const TypoSurfaceOption& opt = tc.surface_options.front();
        const size_t alt_span = alt.we - alt.ws;
        bool dup = false;
        for (size_t ci = 0; ci < head_seg->candidates_size(); ++ci) {
          const auto& c = head_seg->candidate(ci);
          if (c.value == opt.value &&
              c.effective_converted_segment_count() == alt_span) {
            dup = true;
            break;
          }
        }
        if (dup) {
          continue;
        }
        converter::Candidate* new_cand =
            head_seg->insert_candidate(static_cast<int>(insert_pos));
        if (new_cand == nullptr) {
          continue;
        }
        const bool key_matches = (opt.key == tc.reading);
        new_cand->key = tc.reading;
        new_cand->content_key = key_matches ? opt.content_key : tc.reading;
        new_cand->value = opt.value;
        new_cand->content_value = key_matches ? opt.content_value : opt.value;
        new_cand->lid = opt.lid;
        new_cand->rid = opt.rid;
        new_cand->cost = opt.cost;
        new_cand->wcost = opt.wcost;
        new_cand->converted_segment_count = static_cast<uint32_t>(alt_span);
        if (key_matches) {
          new_cand->inner_segment_boundary = opt.inner_segment_boundary;
        } else {
          new_cand->inner_segment_boundary.clear();
        }
        new_cand->attributes =
            converter::Attribute::TYPING_CORRECTION |
            converter::Attribute::NO_HISTORY_LEARNING |
            converter::Attribute::NO_SUGGEST_LEARNING |
            converter::Attribute::NO_VARIANTS_EXPANSION;
        new_cand->description = FormatCorrectionDescription(
            tc.reading, tc.margin_over_orig, config.show_gru_score);
        ++insert_pos;
        ++alt_inserted;
        max_covered_end = std::max(max_covered_end, alt.we);
        modified = true;
      }
    }

    protected_end = std::max(protected_end, max_covered_end);
    i = std::max(win_end, max_covered_end);
  }

  return modified;
}

bool TypoCorrector::InjectCandidatesToSegment(
    const TypoCorrectSpanResult& result, size_t span_count, bool show_score,
    Segment* head_seg, bool is_live_conversion) {
  if (head_seg == nullptr || result.candidates.empty() || span_count == 0) {
    return false;
  }
  const bool promote_top1 = result.promote_top1;
  size_t insert_pos =
      promote_top1 ? 0 : std::min<size_t>(1, head_seg->candidates_size());
  size_t inserted_count = 0;
  bool modified = false;

  auto already_has = [&](absl::string_view key, absl::string_view val) {
    for (size_t ci = 0; ci < head_seg->candidates_size(); ++ci) {
      const auto& c = head_seg->candidate(ci);
      if (c.key == key && c.value == val &&
          c.effective_converted_segment_count() == span_count) {
        return true;
      }
    }
    return false;
  };

  // Structural typos in Normal Conversion promote up to 5 readings / 8
  // candidates from index 0 using reading-first (round-robin) ordering so the
  // top slots immediately show distinct reading alternatives before secondary
  // homophones. Live Conversion keeps up to 3 readings / 4 candidates, and
  // non-structural (pure hiragana) triggers preserve original Top-1 and limit
  // suggestions to top 1 reading / at most 2 candidates starting at Top-2.
  const bool rich_structural_conv = promote_top1 && !is_live_conversion;
  const size_t max_readings_to_insert =
      rich_structural_conv
          ? std::min<size_t>(result.candidates.size(),
                             kMaxReadingsStructuralConv)
          : (promote_top1 ? std::min<size_t>(result.candidates.size(), 3) : 1);
  const size_t max_total_insert =
      rich_structural_conv
          ? kMaxInsertedCandidatesStructuralConv
          : (promote_top1 ? kMaxInsertedCandidatesPerSpan : 2);

  auto insert_one = [&](const TypoCandidate& tc, const TypoSurfaceOption& opt) {
    if (inserted_count >= max_total_insert || already_has(tc.reading, opt.value)) {
      return;
    }
    converter::Candidate* new_cand =
        head_seg->insert_candidate(static_cast<int>(insert_pos));
    if (new_cand == nullptr) {
      return;
    }
    const bool key_matches = (opt.key == tc.reading);
    new_cand->key = tc.reading;
    new_cand->content_key = key_matches ? opt.content_key : tc.reading;
    new_cand->value = opt.value;
    new_cand->content_value = key_matches ? opt.content_value : opt.value;
    new_cand->lid = opt.lid;
    new_cand->rid = opt.rid;
    new_cand->cost = opt.cost;
    new_cand->wcost = opt.wcost;
    new_cand->converted_segment_count = static_cast<uint32_t>(span_count);
    if (key_matches) {
      new_cand->inner_segment_boundary = opt.inner_segment_boundary;
    } else {
      new_cand->inner_segment_boundary.clear();
    }
    new_cand->attributes =
        converter::Attribute::TYPING_CORRECTION |
        converter::Attribute::NO_HISTORY_LEARNING |
        converter::Attribute::NO_SUGGEST_LEARNING |
        converter::Attribute::NO_VARIANTS_EXPANSION;
    new_cand->description = FormatCorrectionDescription(
        tc.reading, tc.margin_over_orig, show_score);
    ++insert_pos;
    ++inserted_count;
    modified = true;
  };

  if (rich_structural_conv) {
    // Pass 1: top surface from each distinct reading (up to 5 readings).
    for (size_t ri = 0;
         ri < max_readings_to_insert && inserted_count < max_total_insert;
         ++ri) {
      const TypoCandidate& tc = result.candidates[ri];
      if (!tc.surface_options.empty()) {
        insert_one(tc, tc.surface_options[0]);
      }
    }
    // Pass 2: secondary homophones for top readings.
    for (size_t ri = 0;
         ri < std::min<size_t>(max_readings_to_insert, 3) &&
         inserted_count < max_total_insert;
         ++ri) {
      const TypoCandidate& tc = result.candidates[ri];
      const size_t max_surf = std::min<size_t>(tc.surface_options.size(),
                                               ri == 0 ? 3 : 2);
      for (size_t si = 1;
           si < max_surf && inserted_count < max_total_insert; ++si) {
        insert_one(tc, tc.surface_options[si]);
      }
    }
  } else {
    for (size_t ri = 0;
         ri < max_readings_to_insert && inserted_count < max_total_insert;
         ++ri) {
      const TypoCandidate& tc = result.candidates[ri];
      const size_t max_surf =
          (ri == 0) ? std::min<size_t>(tc.surface_options.size(), 2) : 1;
      for (size_t si = 0;
           si < max_surf && inserted_count < max_total_insert; ++si) {
        insert_one(tc, tc.surface_options[si]);
      }
    }
  }
  return modified;
}

void TypoCorrector::OnFinish(const Segments& segments) {
  std::vector<AcceptedCorrectionRecord> accepted;
  const size_t start_idx = segments.history_segments_size();
  for (size_t i = start_idx; i < segments.segments_size(); ++i) {
    const Segment& seg = segments.segment(i);
    if (seg.candidates_size() == 0 ||
        seg.segment_type() != Segment::FIXED_VALUE) {
      continue;
    }
    const converter::Candidate& top = seg.candidate(0);
    if ((top.attributes & converter::Attribute::TYPING_CORRECTION) != 0) {
      if (!top.key.empty()) {
        std::string orig_key(seg.key());
        if (orig_key.empty() || orig_key == top.key ||
            top.effective_converted_segment_count() > 1) {
          absl::MutexLock lock(revert_mutex_);
          if (auto it = offered_orig_keys_.find(top.key);
              it != offered_orig_keys_.end()) {
            orig_key = it->second;
          }
        }
        if (!orig_key.empty() && orig_key != top.key) {
          accepted.push_back({std::move(orig_key), top.key});
        }
      }
      continue;
    }
    // If a TYPING_CORRECTION candidate was present but the user selected a
    // non-correction candidate, suppress those offered corrections in session.
    for (size_t ci = 1; ci < seg.candidates_size(); ++ci) {
      const converter::Candidate& cand = seg.candidate(ci);
      if ((cand.attributes & converter::Attribute::TYPING_CORRECTION) != 0 &&
          !cand.key.empty()) {
        std::string orig_key(seg.key());
        if (cand.effective_converted_segment_count() > 1) {
          absl::MutexLock lock(revert_mutex_);
          if (auto it = offered_orig_keys_.find(cand.key);
              it != offered_orig_keys_.end()) {
            orig_key = it->second;
          }
        }
        if (!orig_key.empty()) {
          suppression_cache_.Suppress(orig_key, cand.key);
        }
      }
    }
  }

  absl::MutexLock lock(revert_mutex_);
  last_revert_id_ = segments.revert_id();
  last_accepted_records_ = std::move(accepted);
}

void TypoCorrector::OnRevert(const Segments& segments) {
  std::vector<AcceptedCorrectionRecord> to_suppress;
  {
    absl::MutexLock lock(revert_mutex_);
    if (segments.revert_id() != 0 && segments.revert_id() != last_revert_id_) {
      return;
    }
    to_suppress = std::move(last_accepted_records_);
    last_accepted_records_.clear();
    last_revert_id_ = 0;
  }
  for (const AcceptedCorrectionRecord& rec : to_suppress) {
    suppression_cache_.Suppress(rec.orig_key, rec.corrected_reading);
  }
}

void TypoCorrector::ClearSessionState() {
  suppression_cache_.Clear();
  InvalidateCache();
  absl::MutexLock lock(revert_mutex_);
  last_accepted_records_.clear();
  offered_orig_keys_.clear();
  last_revert_id_ = 0;
}

void TypoCorrector::InvalidateCache() {
  ClearTableProfileCache();
  absl::MutexLock lock(span_cache_mutex_);
  ++span_cache_epoch_;
  span_cache_map_.clear();
  span_cache_lru_.clear();
}

}  // namespace mozc
