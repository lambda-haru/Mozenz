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

#ifndef MOZC_ZENZAI_SEGMENT_ALIGNER_H_
#define MOZC_ZENZAI_SEGMENT_ALIGNER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "converter/immutable_converter_interface.h"
#include "converter/segments.h"

namespace mozc {
namespace zenzai {

// Aligns a full-span Zenzai conversion string to existing Mozc segments
// [span_start, span_end). Returns one non-empty value per segment, or
// std::nullopt if boundaries cannot be aligned unambiguously.
std::optional<std::vector<std::string>> AlignToExistingSegments(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text);

// Proposes new segment sizes (in Unicode characters) for [span_start, span_end)
// when AlignToExistingSegments cannot map |output_text| to the current
// segmentation. Respects atomic_romaji_spans and Mozc's 8-segment resize limit.
std::optional<std::vector<uint8_t>> ProposeResizeForOutput(
    const Segments& segments, size_t span_start, size_t span_end,
    absl::string_view output_text,
    const ImmutableConverterInterface* immutable_converter);

}  // namespace zenzai
}  // namespace mozc

#endif  // MOZC_ZENZAI_SEGMENT_ALIGNER_H_
