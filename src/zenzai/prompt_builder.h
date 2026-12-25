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

#ifndef MOZC_ZENZAI_PROMPT_BUILDER_H_
#define MOZC_ZENZAI_PROMPT_BUILDER_H_

#include <cstddef>
#include <string>

#include "absl/strings/string_view.h"

namespace mozc {
namespace zenzai {

// Private Use Area (PUA) control tokens used by zenz-v1/v2/v3 models.
inline constexpr absl::string_view kTokenInput = "\uEE00";
inline constexpr absl::string_view kTokenOutput = "\uEE01";
inline constexpr absl::string_view kTokenLeftContext = "\uEE02";
inline constexpr absl::string_view kTokenProfile = "\uEE03";
inline constexpr absl::string_view kTokenTopic = "\uEE04";
inline constexpr absl::string_view kTokenStyle = "\uEE05";
inline constexpr absl::string_view kTokenPreference = "\uEE06";
inline constexpr absl::string_view kTokenRightContext = "\uEE07";

enum class PromptVersion {
  kV1,
  kV2,
  kV3,
};

struct PromptInput {
  std::string reading_hiragana;
  std::string left_context;
  std::string right_context;
  std::string profile;
  std::string topic;
  std::string style;
  std::string preference;
  PromptVersion version = PromptVersion::kV3;
  size_t max_left_context_chars = 64;
  size_t max_right_context_chars = 32;
};

// Parses "v1", "v2", "v3" (case-insensitive). Defaults to kV3.
PromptVersion ParsePromptVersion(absl::string_view version_str);

// Converts a Mozc segment reading (typically hiragana) to full-width katakana
// suitable for Zenzai input tokens.
std::string ReadingToKatakana(absl::string_view reading);

// Returns true if |text| contains any Zenzai control token (U+EE00..U+EE07).
bool ContainsZenzaiControlToken(absl::string_view text);

// Strips any Zenzai control tokens (U+EE00..U+EE07) from |text|.
std::string StripZenzaiControlTokens(absl::string_view text);

// Builds a Zenzai prompt ending with kTokenOutput (\uEE01).
std::string BuildZenzaiPrompt(const PromptInput& input);

// Builds a reading-free Zenzai context prompt ([meta]\uEE02left\uEE07right\uEE01)
// omitting \uEE00<reading>, used for comparing Japanese vs English fallback
// candidates purely by contextual fit without kana-reading mismatch bias.
std::string BuildZenzaiReadingFreePrompt(const PromptInput& input);

}  // namespace zenzai
}  // namespace mozc

#endif  // MOZC_ZENZAI_PROMPT_BUILDER_H_
