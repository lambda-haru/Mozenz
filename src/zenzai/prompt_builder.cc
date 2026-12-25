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

#include "zenzai/prompt_builder.h"

#include <string>

#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "base/strings/japanese.h"
#include "base/strings/unicode.h"
#include "base/util.h"

namespace mozc {
namespace zenzai {
namespace {

constexpr char32_t kPuaStart = 0xEE00;
constexpr char32_t kPuaEnd = 0xEE07;

std::string TruncateTailChars(absl::string_view text, size_t max_chars) {
  if (max_chars == 0 || text.empty()) {
    return "";
  }
  const size_t total = strings::CharsLen(text);
  if (total <= max_chars) {
    return std::string(text);
  }
  return std::string(Util::Utf8SubString(text, total - max_chars, max_chars));
}

std::string TruncateHeadChars(absl::string_view text, size_t max_chars) {
  if (max_chars == 0 || text.empty()) {
    return "";
  }
  const size_t total = strings::CharsLen(text);
  if (total <= max_chars) {
    return std::string(text);
  }
  return std::string(Util::Utf8SubString(text, 0, max_chars));
}

std::string SanitizeSingleLineField(absl::string_view text) {
  std::string cleaned = StripZenzaiControlTokens(text);
  for (char& ch : cleaned) {
    if (ch == '\r' || ch == '\n') {
      ch = ' ';
    }
  }
  return cleaned;
}

}  // namespace

PromptVersion ParsePromptVersion(absl::string_view version_str) {
  if (absl::EqualsIgnoreCase(version_str, "v1") || version_str == "1") {
    return PromptVersion::kV1;
  }
  if (absl::EqualsIgnoreCase(version_str, "v2") || version_str == "2" ||
      absl::EqualsIgnoreCase(version_str, "v2.5")) {
    return PromptVersion::kV2;
  }
  return PromptVersion::kV3;
}

std::string ReadingToKatakana(absl::string_view reading) {
  const std::string clean = StripZenzaiControlTokens(reading);
  std::string full_kana = japanese::HalfWidthKatakanaToFullWidthKatakana(clean);
  return japanese::HiraganaToKatakana(full_kana);
}

bool ContainsZenzaiControlToken(absl::string_view text) {
  // U+EE00..U+EE07 in UTF-8 are 3-byte sequences: EE B8 80..87.
  if (text.find('\xEE') == absl::string_view::npos) {
    return false;
  }
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (cp >= kPuaStart && cp <= kPuaEnd) {
      return true;
    }
  }
  return false;
}

std::string StripZenzaiControlTokens(absl::string_view text) {
  if (text.find('\xEE') == absl::string_view::npos) {
    return std::string(text);
  }
  std::string out;
  out.reserve(text.size());
  for (ConstChar32Iterator iter(text); !iter.Done(); iter.Next()) {
    const char32_t cp = iter.Get();
    if (cp >= kPuaStart && cp <= kPuaEnd) {
      continue;
    }
    Util::CodepointToUtf8Append(cp, &out);
  }
  return out;
}

std::string BuildZenzaiPrompt(const PromptInput& input) {
  const std::string katakana_reading = ReadingToKatakana(input.reading_hiragana);
  std::string prompt;
  prompt.reserve(katakana_reading.size() + input.left_context.size() +
                 input.right_context.size() + 64);

  if (input.version == PromptVersion::kV3) {
    const std::string profile = SanitizeSingleLineField(input.profile);
    const std::string topic = SanitizeSingleLineField(input.topic);
    const std::string style = SanitizeSingleLineField(input.style);
    const std::string preference = SanitizeSingleLineField(input.preference);

    if (!profile.empty()) {
      absl::StrAppend(&prompt, kTokenProfile, profile);
    }
    if (!topic.empty()) {
      absl::StrAppend(&prompt, kTokenTopic, topic);
    }
    if (!style.empty()) {
      absl::StrAppend(&prompt, kTokenStyle, style);
    }
    if (!preference.empty()) {
      absl::StrAppend(&prompt, kTokenPreference, preference);
    }
  }

  if (input.version == PromptVersion::kV2 ||
      input.version == PromptVersion::kV3) {
    const std::string clean_left = StripZenzaiControlTokens(input.left_context);
    const std::string left =
        TruncateTailChars(clean_left, input.max_left_context_chars);
    if (!left.empty()) {
      absl::StrAppend(&prompt, kTokenLeftContext, left);
    }
  }

  if (input.version == PromptVersion::kV3) {
    const std::string clean_right =
        StripZenzaiControlTokens(input.right_context);
    const std::string right =
        TruncateHeadChars(clean_right, input.max_right_context_chars);
    if (!right.empty()) {
      absl::StrAppend(&prompt, kTokenRightContext, right);
    }
  }

  absl::StrAppend(&prompt, kTokenInput, katakana_reading, kTokenOutput);
  return prompt;
}

std::string BuildZenzaiReadingFreePrompt(const PromptInput& input) {
  std::string prompt;
  prompt.reserve(input.left_context.size() + input.right_context.size() + 64);

  if (input.version == PromptVersion::kV3) {
    const std::string profile = SanitizeSingleLineField(input.profile);
    const std::string topic = SanitizeSingleLineField(input.topic);
    const std::string style = SanitizeSingleLineField(input.style);
    const std::string preference = SanitizeSingleLineField(input.preference);

    if (!profile.empty()) {
      absl::StrAppend(&prompt, kTokenProfile, profile);
    }
    if (!topic.empty()) {
      absl::StrAppend(&prompt, kTokenTopic, topic);
    }
    if (!style.empty()) {
      absl::StrAppend(&prompt, kTokenStyle, style);
    }
    if (!preference.empty()) {
      absl::StrAppend(&prompt, kTokenPreference, preference);
    }
  }

  if (input.version == PromptVersion::kV2 ||
      input.version == PromptVersion::kV3) {
    const std::string clean_left = StripZenzaiControlTokens(input.left_context);
    const std::string left =
        TruncateTailChars(clean_left, input.max_left_context_chars);
    if (!left.empty()) {
      absl::StrAppend(&prompt, kTokenLeftContext, left);
    }
  }

  if (input.version == PromptVersion::kV3) {
    const std::string clean_right =
        StripZenzaiControlTokens(input.right_context);
    const std::string right =
        TruncateHeadChars(clean_right, input.max_right_context_chars);
    if (!right.empty()) {
      absl::StrAppend(&prompt, kTokenRightContext, right);
    }
  }

  absl::StrAppend(&prompt, kTokenOutput);
  return prompt;
}

}  // namespace zenzai
}  // namespace mozc
