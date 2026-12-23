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

#include "dictionary/english_dictionary.h"

#include <cstdint>
#include <fstream>
#include <istream>
#include <string>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"

namespace mozc::dictionary {

EnglishDictionary::EnglishDictionary() {
  nodes_.emplace_back();
}

bool EnglishDictionary::AddWordInternal(absl::string_view word) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(word);
  if (trimmed.empty()) {
    return false;
  }
  for (char c : trimmed) {
    if (CharToSlot(c) < 0) {
      return false;
    }
  }
  if (nodes_.empty()) {
    nodes_.emplace_back();
  }
  int32_t cur = 0;
  for (char c : trimmed) {
    const int slot = CharToSlot(c);
    int32_t next = nodes_[cur].next[slot];
    if (next < 0) {
      next = static_cast<int32_t>(nodes_.size());
      nodes_[cur].next[slot] = next;
      nodes_.emplace_back();
    }
    cur = next;
  }
  if (nodes_[cur].word_idx >= 0) {
    words_[nodes_[cur].word_idx] = std::string(trimmed);
  } else {
    nodes_[cur].word_idx = static_cast<int32_t>(words_.size());
    words_.emplace_back(trimmed);
    ++word_count_;
  }
  return true;
}

void EnglishDictionary::AddWord(absl::string_view word) {
  AddWordInternal(word);
}

void EnglishDictionary::Clear() {
  nodes_.clear();
  nodes_.emplace_back();
  words_.clear();
  word_count_ = 0;
}

bool EnglishDictionary::LoadFromStream(std::istream &is) {
  std::string line;
  size_t added = 0;
  while (std::getline(is, line)) {
    absl::string_view trimmed = absl::StripAsciiWhitespace(line);
    if (!trimmed.empty() && !trimmed.starts_with('#')) {
      if (AddWordInternal(trimmed)) {
        ++added;
      }
    }
  }
  return added > 0;
}

bool EnglishDictionary::LoadFromString(absl::string_view data) {
  size_t added = 0;
  for (absl::string_view line : absl::StrSplit(data, '\n')) {
    absl::string_view trimmed = absl::StripAsciiWhitespace(line);
    if (!trimmed.empty() && !trimmed.starts_with('#')) {
      if (AddWordInternal(trimmed)) {
        ++added;
      }
    }
  }
  return added > 0;
}

bool EnglishDictionary::LoadFromFile(absl::string_view filepath) {
  std::ifstream ifs(std::string(filepath).c_str());
  if (!ifs.is_open()) {
    LOG(ERROR) << "Failed to open English dictionary file: " << filepath;
    return false;
  }
  return LoadFromStream(ifs);
}

bool EnglishDictionary::HasWord(absl::string_view word) const {
  if (word.empty() || nodes_.empty() || word_count_ == 0) {
    return false;
  }
  int32_t cur = 0;
  for (char c : word) {
    const int slot = CharToSlot(c);
    if (slot < 0) {
      return false;
    }
    cur = nodes_[cur].next[slot];
    if (cur < 0) {
      return false;
    }
  }
  return nodes_[cur].word_idx >= 0;
}

size_t EnglishDictionary::LongestPrefixMatch(
    absl::string_view text, size_t min_len,
    std::string* matched_original_word) const {
  if (text.size() < min_len || nodes_.empty() || word_count_ == 0) {
    return 0;
  }
  int32_t cur = 0;
  size_t best_len = 0;
  int32_t best_word_idx = -1;
  for (size_t i = 0; i < text.size(); ++i) {
    const int slot = CharToSlot(text[i]);
    if (slot < 0) {
      break;
    }
    cur = nodes_[cur].next[slot];
    if (cur < 0) {
      break;
    }
    if (nodes_[cur].word_idx >= 0) {
      best_len = i + 1;
      best_word_idx = nodes_[cur].word_idx;
    }
  }
  if (best_len >= min_len && best_word_idx >= 0) {
    if (matched_original_word != nullptr) {
      *matched_original_word = words_[best_word_idx];
    }
    return best_len;
  }
  return 0;
}

void EnglishDictionary::CollectPredictive(
    int32_t node_idx, size_t limit, std::vector<std::string>* out) const {
  if (node_idx < 0 || out->size() >= limit) {
    return;
  }
  const Node& node = nodes_[node_idx];
  if (node.word_idx >= 0) {
    out->push_back(words_[node.word_idx]);
    if (out->size() >= limit) {
      return;
    }
  }
  for (int slot = 0; slot < kAlphabetSize; ++slot) {
    if (node.next[slot] >= 0) {
      CollectPredictive(node.next[slot], limit, out);
      if (out->size() >= limit) {
        return;
      }
    }
  }
}

std::vector<std::string> EnglishDictionary::PredictWords(
    absl::string_view prefix, size_t limit) const {
  std::vector<std::string> results;
  if (limit == 0 || nodes_.empty() || word_count_ == 0) {
    return results;
  }
  int32_t cur = 0;
  for (char c : prefix) {
    const int slot = CharToSlot(c);
    if (slot < 0) {
      return results;
    }
    cur = nodes_[cur].next[slot];
    if (cur < 0) {
      return results;
    }
  }
  results.reserve(limit);
  CollectPredictive(cur, limit, &results);
  return results;
}

}  // namespace mozc::dictionary
