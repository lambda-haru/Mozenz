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

// Evaluation suite and CPU latency microbenchmark for Romaji typo correction
// using real OssDataManager dictionaries, ImmutableConverter, and GruModel.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/check.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "base/system_util.h"
#include "composer/composer.h"
#include "composer/table.h"
#include "config/gru_config.h"
#include "converter/attribute.h"
#include "converter/converter_interface.h"
#include "converter/immutable_converter.h"
#include "converter/segments.h"
#include "data_manager/oss/oss_data_manager.h"
#include "engine/engine.h"
#include "engine/modules.h"
#include "gru_scorer/charindex.hh"
#include "gru_scorer/gru_model.hh"
#include "protocol/commands.pb.h"
#include "protocol/config.pb.h"
#include "request/conversion_request.h"
#include "request/options.h"
#include "rewriter/typo_corrector.h"

ABSL_DECLARE_FLAG(bool, enable_gru_rewriter);
ABSL_DECLARE_FLAG(bool, enable_zenzai_rewriter);
ABSL_DECLARE_FLAG(std::string, gru_model_path);
ABSL_DECLARE_FLAG(std::string, gru_chardata_path);
ABSL_DECLARE_FLAG(std::string, gru_config_path);

ABSL_FLAG(int32_t, bench_reps, 10,
          "Repetitions per sample for CPU latency microbenchmark.");
ABSL_FLAG(bool, verbose_misses, true,
          "Print missed typo cases and any false positives.");
ABSL_FLAG(bool, trace_samples, false,
          "Print detailed trace for representative missed and FP inputs.");
ABSL_FLAG(std::string, probe_raw, "",
          "If non-empty, trace a single raw ASCII input and exit.");
ABSL_FLAG(std::string, probe_ctx, "",
          "Optional preceding context for --probe_raw.");
ABSL_FLAG(bool, probe_live_steps, false,
          "When --probe_raw is set, also print keystroke-by-keystroke live conversion.");

namespace mozc {
namespace {

using ::mozc::converter::Attribute;

struct TypoCase {
  const char* category;
  const char* raw_ascii;
  const char* expected_reading;
  const char* left_context = "";
};

struct CleanCase {
  const char* category;
  const char* raw_ascii;
  const char* left_context = "";
};

struct LatencyStats {
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

LatencyStats ComputeStats(std::vector<double> samples_ms) {
  LatencyStats s;
  if (samples_ms.empty()) return s;
  std::sort(samples_ms.begin(), samples_ms.end());
  double sum = 0.0;
  for (double v : samples_ms) sum += v;
  s.mean_ms = sum / static_cast<double>(samples_ms.size());
  auto pct = [&](double p) -> double {
    const size_t idx = std::min(
        samples_ms.size() - 1,
        static_cast<size_t>(p * static_cast<double>(samples_ms.size() - 1)));
    return samples_ms[idx];
  };
  s.p50_ms = pct(0.50);
  s.p95_ms = pct(0.95);
  s.p99_ms = pct(0.99);
  s.max_ms = samples_ms.back();
  return s;
}

std::shared_ptr<const composer::Table> CreateDefaultTable() {
  auto table = std::make_shared<composer::Table>();
  commands::Request req;
  config::Config cfg;
  CHECK(table->InitializeWithRequestAndConfig(req, cfg));
  return table;
}

composer::Composer BuildComposer(const std::shared_ptr<const composer::Table>& table,
                                 absl::string_view ascii) {
  commands::Request req;
  config::Config cfg;
  composer::Composer composer(table, req, cfg);
  for (char ch : ascii) {
    commands::KeyEvent key;
    key.set_key_code(static_cast<unsigned char>(ch));
    composer.InsertCharacterKeyEvent(key);
  }
  return composer;
}

ConversionRequest BuildConvRequest(const composer::Composer& composer,
                                   absl::string_view left_context,
                                   commands::Context* ctx_storage,
                                   commands::Request* req_storage,
                                   config::Config* cfg_storage,
                                   bool is_live = false) {
  ctx_storage->Clear();
  if (!left_context.empty()) {
    ctx_storage->set_preceding_text(std::string(left_context));
  }
  ConversionOptions opts;
  opts.request_type = ConversionRequest::CONVERSION;
  if (is_live) {
    opts.composer_key_selection = ConversionRequest::PREDICTION_KEY;
  }
  return ConversionRequestBuilder()
      .SetComposer(composer)
      .SetRequestView(*req_storage)
      .SetContextView(*ctx_storage)
      .SetConfigView(*cfg_storage)
      .SetOptions(std::move(opts))
      .Build();
}

const std::vector<TypoCase>& GetStage1TypoDataset() {
  static const auto* kCases = new std::vector<TypoCase>{
      // Category 1: Unconverted ASCII / omitted trailing or medial vowels (20)
      {"cat1_unconv_vowel", "testo", "てすと"},
      {"cat1_unconv_vowel", "kangaer", "かんがえる"},
      {"cat1_unconv_vowel", "wakar", "わかる"},
      {"cat1_unconv_vowel", "tsukaer", "つかえる"},
      {"cat1_unconv_vowel", "omoimas", "おもいます"},
      {"cat1_unconv_vowel", "tabet", "たべて"},
      {"cat1_unconv_vowel", "arigato", "ありがとう"},
      {"cat1_unconv_vowel", "gomrn", "ごめん"},
      {"cat1_unconv_vowel", "sumimasn", "すみません"},
      {"cat1_unconv_vowel", "onegaishimsu", "おねがいします"},
      {"cat1_unconv_vowel", "shigot", "しごと"},
      {"cat1_unconv_vowel", "benky", "べんきょう"},
      {"cat1_unconv_vowel", "henk", "へんかん"},
      {"cat1_unconv_vowel", "jiksn", "じかん"},
      {"cat1_unconv_vowel", "setume", "せつめい"},
      {"cat1_unconv_vowel", "kudas", "ください"},
      {"cat1_unconv_vowel", "wakarmashita", "わかりました"},
      {"cat1_unconv_vowel", "kakun", "かくにん"},
      {"cat1_unconv_vowel", "keis", "けいさん"},
      {"cat1_unconv_vowel", "mond", "もんだい"},

      // Category 2: QWERTY adjacent-key substitution (25)
      {"cat2_qwerty_sub", "hwnkan", "へんかん"},
      {"cat2_qwerty_sub", "nihin", "にほん"},
      {"cat2_qwerty_sub", "dakura", "さくら"},
      {"cat2_qwerty_sub", "watadgi", "わたし"},
      {"cat2_qwerty_sub", "arigayou", "ありがとう"},
      {"cat2_qwerty_sub", "drnwa", "でんわ"},
      {"cat2_qwerty_sub", "shigoyo", "しごと"},
      {"cat2_qwerty_sub", "swnswi", "せんせい"},
      {"cat2_qwerty_sub", "timodachi", "ともだち"},
      {"cat2_qwerty_sub", "fakkou", "がっこう"},
      {"cat2_qwerty_sub", "hikan", "じかん"},
      {"cat2_qwerty_sub", "nondai", "もんだい"},
      {"cat2_qwerty_sub", "swtsumei", "せつめい"},
      {"cat2_qwerty_sub", "takusoku", "やくそく"},
      {"cat2_qwerty_sub", "sgashin", "しゃしん"},
      {"cat2_qwerty_sub", "tsujau", "つかう"},
      {"cat2_qwerty_sub", "yaberu", "たべる"},
      {"cat2_qwerty_sub", "ywgami", "てがみ"},
      {"cat2_qwerty_sub", "jokoro", "こころ"},
      {"cat2_qwerty_sub", "twnki", "てんき"},
      {"cat2_qwerty_sub", "dwnsha", "でんしゃ"},
      {"cat2_qwerty_sub", "kaiaha", "かいしゃ"},
      {"cat2_qwerty_sub", "kabji", "かんじ"},
      {"cat2_qwerty_sub", "kihonngi", "にほんご"},
      {"cat2_qwerty_sub", "wakarimaswn", "わかりません"},

      // Category 3: Adjacent transposition (20)
      {"cat3_transpose", "ktoo", "こと"},
      {"cat3_transpose", "dseu", "です"},
      {"cat3_transpose", "hsimasu", "します"},
      {"cat3_transpose", "shimaus", "します"},
      {"cat3_transpose", "naata", "あなた"},
      {"cat3_transpose", "wtaashi", "わたし"},
      {"cat3_transpose", "arigtaou", "ありがとう"},
      {"cat3_transpose", "nhion", "にほん"},
      {"cat3_transpose", "tuskau", "つかう"},
      {"cat3_transpose", "shigtoo", "しごと"},
      {"cat3_transpose", "modnai", "もんだい"},
      {"cat3_transpose", "kiesan", "けいさん"},
      {"cat3_transpose", "knakie", "かんけい"},
      {"cat3_transpose", "histuyou", "ひつよう"},
      {"cat3_transpose", "knaousei", "かのうせい"},
      {"cat3_transpose", "taebru", "たべる"},
      {"cat3_transpose", "knagaeru", "かんがえる"},
      {"cat3_transpose", "kaeur", "かえる"},
      {"cat3_transpose", "hnokan", "ほんかん"},
      {"cat3_transpose", "denhsa", "でんしゃ"},

      // Category 4: Omissions of sokuon / yoon / 'n' / long vowel (20)
      {"cat4_omission", "zashi", "ざっし"},
      {"cat4_omission", "keka", "けっか"},
      {"cat4_omission", "gakou", "がっこう"},
      {"cat4_omission", "shupatsu", "しゅっぱつ"},
      {"cat4_omission", "ipai", "いっぱい"},
      {"cat4_omission", "yapari", "やっぱり"},
      {"cat4_omission", "zetai", "ぜったい"},
      {"cat4_omission", "choto", "ちょっと"},
      {"cat4_omission", "yukuri", "ゆっくり"},
      {"cat4_omission", "kochi", "こっち"},
      {"cat4_omission", "konichiwa", "こんにちわ"},
      {"cat4_omission", "konnichiha", "こんにちは"},
      {"cat4_omission", "tokyo", "とうきょう"},
      {"cat4_omission", "benkou", "べんきょう"},
      {"cat4_omission", "keshite", "けっして"},
      {"cat4_omission", "natoku", "なっとく"},
      {"cat4_omission", "hapyou", "はっぴょう"},
      {"cat4_omission", "shikari", "しっかり"},
      {"cat4_omission", "kekou", "けっこう"},
      {"cat4_omission", "ishoni", "いっしょに"},

      // Category 5: Insertion / double-tap / fat-finger + Leading Shift (20)
      {"cat5_insertion_shift", "aarigatou", "ありがとう"},
      {"cat5_insertion_shift", "zassshi", "ざっし"},
      {"cat5_insertion_shift", "hrenkan", "へんかん"},
      {"cat5_insertion_shift", "koorekara", "これから"},
      {"cat5_insertion_shift", "tewsuto", "てすと"},
      {"cat5_insertion_shift", "wataashi", "わたし"},
      {"cat5_insertion_shift", "desuu", "です"},
      {"cat5_insertion_shift", "shimasuu", "します"},
      {"cat5_insertion_shift", "konnbannha", "こんばんは"},
      {"cat5_insertion_shift", "honttou", "ほんとう"},
      {"cat5_insertion_shift", "yapppari", "やっぱり"},
      {"cat5_insertion_shift", "mondaai", "もんだい"},
      {"cat5_insertion_shift", "kaishha", "かいしゃ"},
      {"cat5_insertion_shift", "gakkko", "がっこう"},
      {"cat5_insertion_shift", "nihqon", "にほん"},
      {"cat5_insertion_shift", "Henkan", "へんかん"},
      {"cat5_insertion_shift", "Hwnkan", "へんかん"},
      {"cat5_insertion_shift", "Testo", "てすと"},
      {"cat5_insertion_shift", "Nihin", "にほん"},
      {"cat5_insertion_shift", "Arigatou", "ありがとう"},
  };
  return *kCases;
}

const std::vector<TypoCase>& GetStage2ContextTypoDataset() {
  static const auto* kCases = new std::vector<TypoCase>{
      // Valid hiragana strings that are semantic typos in context (20)
      {"stage2_valid_hira", "honto", "ほんとう", "それは"},
      {"stage2_valid_hira", "henkin", "へんかん", "かな漢字の"},
      {"stage2_valid_hira", "jikin", "じかん", "今の"},
      {"stage2_valid_hira", "tesoto", "てすと", "これは"},
      {"stage2_valid_hira", "nihingo", "にほんご", "これは"},
      {"stage2_valid_hira", "sekae", "せかい", "広い"},
      {"stage2_valid_hira", "ashiyu", "あした", "また"},
      {"stage2_valid_hira", "arigatsuu", "ありがとう", "いつも"},
      {"stage2_valid_hira", "daiguku", "だいがく", "東京の"},
      {"stage2_valid_hira", "posokon", "ぱそこん", "新しい"},
      {"stage2_valid_hira", "kou", "きょう", "天気は"},
      {"stage2_valid_hira", "bunkyou", "べんきょう", "毎日"},
      {"stage2_valid_hira", "shinka", "さんか", "会議に"},
      {"stage2_valid_hira", "okiru", "おくる", "メールを"},
      {"stage2_valid_hira", "tsukao", "つかう", "道具を"},
      {"stage2_valid_hira", "kakuru", "かかる", "時間が"},
      {"stage2_valid_hira", "denwaa", "でんわ", "今すぐ"},
      {"stage2_valid_hira", "kyoshitsu", "きょうしつ", "学校の"},
      {"stage2_valid_hira", "ryoko", "りょこう", "夏休みに"},
      {"stage2_valid_hira", "hontouu", "ほんとう", "それが"},
  };
  return *kCases;
}

const std::vector<CleanCase>& GetCleanNoTypoDataset() {
  static const auto* kCases = new std::vector<CleanCase>{
      // Normal Japanese words & phrases (40)
      {"normal_ja", "henkan"},
      {"normal_ja", "nihongo"},
      {"normal_ja", "kyou"},
      {"normal_ja", "watashinonamae"},
      {"normal_ja", "yoroshikuonegaishimasu"},
      {"normal_ja", "tesuto"},
      {"normal_ja", "arigatou"},
      {"normal_ja", "pasokon"},
      {"normal_ja", "shigoto"},
      {"normal_ja", "jikan"},
      {"normal_ja", "toukyou"},
      {"normal_ja", "oosaka"},
      {"normal_ja", "daijoubu"},
      {"normal_ja", "mondainai"},
      {"normal_ja", "setsumei"},
      {"normal_ja", "kaigi"},
      {"normal_ja", "denwa"},
      {"normal_ja", "shinkansen"},
      {"normal_ja", "gakkou"},
      {"normal_ja", "tomodachi"},
      {"normal_ja", "sensei"},
      {"normal_ja", "densha"},
      {"normal_ja", "kippu"},
      {"normal_ja", "zasshi"},
      {"normal_ja", "kekka"},
      {"normal_ja", "shokudou"},
      {"normal_ja", "ryokou"},
      {"normal_ja", "shukudai"},
      {"normal_ja", "benkyou"},
      {"normal_ja", "keisan"},
      {"normal_ja", "kankei"},
      {"normal_ja", "kanousei"},
      {"normal_ja", "hitsuyou"},
      {"normal_ja", "baai"},
      {"normal_ja", "tsukue"},
      {"normal_ja", "sakura"},
      {"normal_ja", "ame"},
      {"normal_ja", "koto"},
      {"normal_ja", "desu"},
      {"normal_ja", "shimasu"},

      // Proper nouns / brand names / technical katakana terms (25)
      {"proper_tech", "mozenz"},
      {"proper_tech", "zenzai"},
      {"proper_tech", "linux"},
      {"proper_tech", "github"},
      {"proper_tech", "google"},
      {"proper_tech", "ubuntu"},
      {"proper_tech", "debian"},
      {"proper_tech", "python"},
      {"proper_tech", "rust"},
      {"proper_tech", "typescript"},
      {"proper_tech", "bazel"},
      {"proper_tech", "emacs"},
      {"proper_tech", "neovim"},
      {"proper_tech", "qwerty"},
      {"proper_tech", "docker"},
      {"proper_tech", "kubernetes"},
      {"proper_tech", "postgresql"},
      {"proper_tech", "graphql"},
      {"proper_tech", "tensorflow"},
      {"proper_tech", "pytorch"},
      {"proper_tech", "haruhiro"},
      {"proper_tech", "toyota"},
      {"proper_tech", "honda"},
      {"proper_tech", "sony"},
      {"proper_tech", "nintendo"},

      // Code / identifiers / URLs / paths / short inputs (25)
      {"code_ident", "CPU"},
      {"code_ident", "API"},
      {"code_ident", "JSON"},
      {"code_ident", "HTTP"},
      {"code_ident", "fooBar"},
      {"code_ident", "camelCase"},
      {"code_ident", "snake_case"},
      {"code_ident", "/usr/local/bin"},
      {"code_ident", "~/repos/Mozenz"},
      {"code_ident", "https://example.com"},
      {"code_ident", "user@example.com"},
      {"code_ident", "v1.2.3"},
      {"code_ident", "config.ini"},
      {"code_ident", "std::vector"},
      {"code_ident", "absl::Status"},
      {"code_ident", "nullptr"},
      {"code_ident", "uint64_t"},
      {"code_ident", "const_iterator"},
      {"code_ident", "git_diff"},
      {"code_ident", "run_command"},
      {"code_ident", "12345"},
      {"code_ident", "abc"},
      {"code_ident", "ok"},
      {"code_ident", "cd"},
      {"code_ident", "ls"},

      // Common English words (20)
      {"english_word", "merge"},
      {"english_word", "commit"},
      {"english_word", "branch"},
      {"english_word", "rebase"},
      {"english_word", "deploy"},
      {"english_word", "server"},
      {"english_word", "client"},
      {"english_word", "config"},
      {"english_word", "buffer"},
      {"english_word", "cache"},
      {"english_word", "thread"},
      {"english_word", "mutex"},
      {"english_word", "lambda"},
      {"english_word", "tensor"},
      {"english_word", "matrix"},
      {"english_word", "router"},
      {"english_word", "socket"},
      {"english_word", "stream"},
      {"english_word", "parser"},
      {"english_word", "format"},

      // Clean Japanese with left context (tests Stage 2 FP resistance) (15)
      {"clean_ctx", "hontou", "それは"},
      {"clean_ctx", "henkan", "かな漢字の"},
      {"clean_ctx", "jikan", "今の"},
      {"clean_ctx", "tesuto", "これは"},
      {"clean_ctx", "nihongo", "これは"},
      {"clean_ctx", "sekai", "広い"},
      {"clean_ctx", "ashita", "また"},
      {"clean_ctx", "arigatou", "いつも"},
      {"clean_ctx", "daigaku", "東京の"},
      {"clean_ctx", "pasokon", "新しい"},
      {"clean_ctx", "kyou", "天気は"},
      {"clean_ctx", "benkyou", "毎日"},
      {"clean_ctx", "sanka", "会議に"},
      {"clean_ctx", "okuru", "メールを"},
      {"clean_ctx", "keshite", "明かりを"},
  };
  return *kCases;
}

bool CheckTypoMatch(const Segments& segments, absl::string_view expected_reading,
                    bool* out_top1, bool* out_top3,
                    std::string* out_actual_summary) {
  *out_top1 = false;
  *out_top3 = false;
  std::string joined_top1_keys;
  for (size_t si = 0; si < segments.conversion_segments_size();) {
    const Segment& seg = segments.conversion_segment(si);
    size_t step = 1;
    if (seg.candidates_size() > 0) {
      const auto& c0 = seg.candidate(0);
      joined_top1_keys.append(c0.key.empty() ? seg.key() : c0.key);
      step = std::max<size_t>(1, c0.effective_converted_segment_count());
      if (si == 0 && (c0.attributes & Attribute::TYPING_CORRECTION) != 0 &&
          c0.key == expected_reading) {
        *out_top1 = true;
        *out_top3 = true;
      }
      if (out_actual_summary->empty()) {
        *out_actual_summary =
            absl::StrFormat("top=%s[%s]", c0.value, c0.key);
      }
    } else {
      joined_top1_keys.append(seg.key());
    }
    const size_t limit = std::min<size_t>(seg.candidates_size(), 3);
    for (size_t ci = 0; ci < limit; ++ci) {
      const auto& c = seg.candidate(ci);
      if ((c.attributes & Attribute::TYPING_CORRECTION) != 0 &&
          c.key == expected_reading) {
        *out_top3 = true;
      }
    }
    si += step;
  }
  if (!*out_top1 && joined_top1_keys == expected_reading) {
    *out_top1 = true;
    *out_top3 = true;
  }
  return *out_top3;
}

bool HasFalsePositiveTypoSuggestion(const Segments& segments,
                                    std::string* out_desc) {
  for (size_t si = 0; si < segments.conversion_segments_size(); ++si) {
    const Segment& seg = segments.conversion_segment(si);
    const size_t limit = std::min<size_t>(seg.candidates_size(), 4);
    for (size_t ci = 0; ci < limit; ++ci) {
      const auto& c = seg.candidate(ci);
      if ((c.attributes & Attribute::TYPING_CORRECTION) != 0) {
        if (out_desc != nullptr) {
          *out_desc = absl::StrFormat("seg[%zu].cand[%zu]='%s'[%s] (%s)", si,
                                      ci, c.value, c.key, c.description);
        }
        return true;
      }
    }
  }
  return false;
}

void PrintStats(absl::string_view label, const LatencyStats& s) {
  std::cout << absl::StrFormat(
      "  %-38s mean=%6.3f ms  p50=%6.3f ms  p95=%6.3f ms  p99=%6.3f ms  max=%6.3f ms\n",
      label, s.mean_ms, s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms);
}

int RunBenchmark() {
  const std::string temp_dir =
      absl::StrFormat("/tmp/mozenz_typo_bench_%d", static_cast<int>(getpid()));
  std::filesystem::create_directories(temp_dir);
  ::setenv("HOME", temp_dir.c_str(), 1);
  ::setenv("XDG_CONFIG_HOME", temp_dir.c_str(), 1);
  SystemUtil::SetUserProfileDirectory(temp_dir);

  absl::SetFlag(&FLAGS_enable_gru_rewriter, true);
  absl::SetFlag(&FLAGS_enable_zenzai_rewriter, false);

  auto table = CreateDefaultTable();

  const std::string off_cfg_path = temp_dir + "/off_config.ini";
  const std::string on_cfg_path = temp_dir + "/on_config.ini";

  // Save baseline config (typo correction OFF), create baseline engine and
  // trigger one conversion so its internal config path binds to off_cfg_path.
  GruPenaltyConfig off_cfg;
  off_cfg.enable_typo_correction = false;
  CHECK(config::GruConfigManager::SaveConfig(off_cfg, off_cfg_path));
  absl::SetFlag(&FLAGS_gru_config_path, off_cfg_path);
  auto base_engine_or =
      Engine::CreateEngine(std::make_unique<oss::OssDataManager>());
  CHECK(base_engine_or.ok()) << base_engine_or.status();
  std::unique_ptr<Engine> base_engine = std::move(*base_engine_or);
  auto base_converter = base_engine->GetConverter();
  {
    composer::Composer comp = BuildComposer(table, "tesuto");
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionRequest req = BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
    Segments segs;
    CHECK(base_converter->StartConversion(req, &segs));
  }

  // Save active config (typo correction ON), create typo-enabled engine and
  // bind its internal config path to on_cfg_path.
  GruPenaltyConfig on_cfg;
  on_cfg.enable_typo_correction = true;
  on_cfg.enable_typo_context_detection = true;
  CHECK(config::GruConfigManager::SaveConfig(on_cfg, on_cfg_path));
  absl::SetFlag(&FLAGS_gru_config_path, on_cfg_path);
  auto typo_engine_or =
      Engine::CreateEngine(std::make_unique<oss::OssDataManager>());
  CHECK(typo_engine_or.ok()) << typo_engine_or.status();
  std::unique_ptr<Engine> typo_engine = std::move(*typo_engine_or);
  auto typo_converter = typo_engine->GetConverter();
  {
    composer::Composer comp = BuildComposer(table, "tesuto");
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionRequest req = BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
  }

  // Load GruModel & CharIndex for isolated Stage-by-stage timing.
  gruscorer::GruModel gru_model;
  charindex::CharIndex char_index;
  const std::string model_path = absl::GetFlag(FLAGS_gru_model_path);
  const std::string chardata_path = absl::GetFlag(FLAGS_gru_chardata_path);
  const bool has_gru = !model_path.empty() && !chardata_path.empty() &&
                       gru_model.LoadModel(model_path) &&
                       char_index.LoadFile(chardata_path);

  if (!absl::GetFlag(FLAGS_probe_raw).empty()) {
    const std::string p_raw = absl::GetFlag(FLAGS_probe_raw);
    const std::string p_ctx = absl::GetFlag(FLAGS_probe_ctx);
    composer::Composer comp = BuildComposer(table, p_raw);
    std::cout << "Probe raw='" << p_raw << "' ctx='" << p_ctx
              << "' preedit='" << comp.GetStringForPreedit() << "'\n";
    std::cout << "ChunkSpans:\n";
    for (const auto& sp : comp.GetChunkSpans()) {
      std::cout << "  [" << sp.preedit_start << ","
                << (sp.preedit_start + sp.preedit_len) << ") raw='" << sp.raw
                << "' is_romaji=" << sp.is_romaji << "\n";
    }
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionRequest req = BuildConvRequest(comp, p_ctx, &ctx, &req_pb, &cfg_pb);
    ConversionRequest live_req =
        BuildConvRequest(comp, p_ctx, &ctx, &req_pb, &cfg_pb, /*is_live=*/true);
    Segments base_segs, typo_segs, live_segs;
    CHECK(base_converter->StartConversion(req, &base_segs));
    CHECK(typo_converter->StartConversion(req, &typo_segs));
    CHECK(typo_converter->StartConversion(live_req, &live_segs));
    auto dump_segs = [&](absl::string_view label, const Segments& segs) {
      std::cout << label << " (segs=" << segs.conversion_segments_size()
                << ", resized=" << segs.resized() << "):\n";
      for (size_t s = 0; s < segs.conversion_segments_size(); ++s) {
        const Segment& seg = segs.conversion_segment(s);
        std::cout << "  seg[" << s << "] key='" << seg.key()
                  << "' type=" << static_cast<int>(seg.segment_type())
                  << " cands=" << seg.candidates_size();
        for (size_t ci = 0; ci < std::min<size_t>(seg.candidates_size(), 5);
             ++ci) {
          const auto& c = seg.candidate(ci);
          std::cout << " | #" << ci << " " << c.value << "[" << c.key
                    << ",wc=" << c.wcost << ",c=" << c.cost
                    << ",span=" << c.effective_converted_segment_count()
                    << ",attr=0x" << absl::StrFormat("%x", c.attributes) << "]";
        }
        std::cout << "\n";
      }
    };
    dump_segs("BASE", base_segs);
    dump_segs("TYPO(CONV)", typo_segs);
    dump_segs("TYPO(LIVE)", live_segs);
    if (absl::GetFlag(FLAGS_probe_live_steps)) {
      std::cout << "LIVE KEYSTROKE TRACE:\n";
      for (size_t len = 1; len <= p_raw.size(); ++len) {
        const std::string sub = p_raw.substr(0, len);
        composer::Composer sc = BuildComposer(table, sub);
        const std::string pk = sc.GetQueryForPrediction();
        const std::string pre = sc.GetStringForPreedit();
        if (pk.empty() || !Util::ContainsScriptType(pk, Util::HIRAGANA)) {
          std::cout << "  [" << len << "] raw=" << sub << " -> raw_pre='" << pre
                    << "'\n";
          continue;
        }
        ConversionOptions lo;
        lo.request_type = ConversionRequest::CONVERSION;
        lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
        ConversionRequest lreq = ConversionRequestBuilder()
                                     .SetComposer(sc)
                                     .SetRequestView(req_pb)
                                     .SetContextView(ctx)
                                     .SetConfigView(cfg_pb)
                                     .SetOptions(std::move(lo))
                                     .SetKey(pk)
                                     .Build();
        Segments lsegs;
        CHECK(typo_converter->StartConversion(lreq, &lsegs));
        std::string rendered;
        for (size_t si = 0; si < lsegs.conversion_segments_size();) {
          const Segment& seg = lsegs.conversion_segment(si);
          size_t step = 1;
          if (seg.candidates_size() > 0) {
            rendered.append(seg.candidate(0).value);
            step = std::max<size_t>(
                1, seg.candidate(0).effective_converted_segment_count());
          } else {
            rendered.append(seg.key());
          }
          si += step;
        }
        const size_t pk_chars = Util::CharsLen(pk);
        const size_t pre_chars = Util::CharsLen(pre);
        if (pre_chars > pk_chars) {
          rendered.append(Util::Utf8SubString(pre, pk_chars, pre_chars - pk_chars));
        }
        std::cout << "  [" << len << "] raw=" << sub << " -> '" << rendered
                  << "'\n";
      }
    }

    const engine::Modules& modules = typo_engine->GetModulesForTesting();
    ImmutableConverter imm(modules);
    TypoCorrector direct_corr(&modules.GetDictionary(), &imm);
    Segments base_live_segs;
    CHECK(base_converter->StartConversion(live_req, &base_live_segs));
    TypoCorrectionOptions conv_opts =
        TypoCorrectionOptions::FromGruConfig(on_cfg, false, on_cfg.gru_score_weight);
    TypoCorrectionOptions live_opts =
        TypoCorrectionOptions::FromGruConfig(on_cfg, true, on_cfg.gru_score_weight);
    for (size_t s0 = typo_segs.history_segments_size();
         s0 < typo_segs.segments_size(); ++s0) {
      for (size_t s1 = s0 + 1;
           s1 <= std::min(typo_segs.segments_size(), s0 + 4); ++s1) {
        const Segment& head = typo_segs.segment(s0);
        bool has_ascii = false;
        for (size_t sk = s0; sk < s1; ++sk) {
          for (unsigned char ch : typo_segs.segment(sk).key()) {
            if (absl::ascii_isalpha(ch)) {
              has_ascii = true;
              break;
            }
          }
        }
        if (has_ascii || typo_segs.segments_size() <= 4 ||
            absl::StrContains(head.key(), "ｔ") ||
            absl::StrContains(head.key(), "t")) {
          auto r = direct_corr.CorrectSegmentSpan(
              req, base_segs, s0, s1, conv_opts, "default",
              has_gru ? &gru_model : nullptr,
              has_gru ? &char_index : nullptr, false);
          std::cout << "  CONV span[" << s0 << "," << s1 << ") s1=" << r.stage1_triggered
                    << " gen=" << r.generated_readings << " dict=" << r.dict_filtered_readings
                    << " vit=" << r.viterbi_evaluated_readings
                    << " orig_tot=" << r.orig_total_cost
                    << " cands=" << r.candidates.size();
          for (size_t ci = 0; ci < std::min<size_t>(r.candidates.size(), 3); ++ci) {
            std::cout << " #" << ci << " " << r.candidates[ci].reading << "->"
                      << (r.candidates[ci].surface_options.empty() ? "" : r.candidates[ci].surface_options[0].value)
                      << "(e=" << r.candidates[ci].edit_cost
                      << ",m=" << r.candidates[ci].margin_over_orig << ")";
          }
          std::cout << "\n";
          if (s1 <= base_live_segs.segments_size()) {
            auto rl = direct_corr.CorrectSegmentSpan(
                live_req, base_live_segs, s0, s1, live_opts, "default",
                has_gru ? &gru_model : nullptr,
                has_gru ? &char_index : nullptr, false);
            std::cout << "  LIVE span[" << s0 << "," << s1 << ") to=" << rl.timed_out
                      << " gen=" << rl.generated_readings << " dict=" << rl.dict_filtered_readings
                      << " vit=" << rl.viterbi_evaluated_readings
                      << " orig_tot=" << rl.orig_total_cost
                      << " cands=" << rl.candidates.size();
            for (size_t ci = 0; ci < std::min<size_t>(rl.candidates.size(), 3); ++ci) {
              std::cout << " #" << ci << " " << rl.candidates[ci].reading << "->"
                        << (rl.candidates[ci].surface_options.empty() ? "" : rl.candidates[ci].surface_options[0].value)
                        << "(e=" << rl.candidates[ci].edit_cost
                        << ",m=" << rl.candidates[ci].margin_over_orig << ")";
            }
            std::cout << "\n";
          }
        }
      }
    }
    std::filesystem::remove_all(temp_dir);
    return 0;
  }
  std::cout << "GRU model loaded: " << (has_gru ? "YES" : "NO")
            << " (model=" << model_path << ")\n";

  const auto& stage1_cases = GetStage1TypoDataset();
  const auto& stage2_cases = GetStage2ContextTypoDataset();
  const auto& clean_cases = GetCleanNoTypoDataset();

  // ------------------------------------------------------------------------
  // 1. Accuracy evaluation: Stage 1 structural typos
  // ------------------------------------------------------------------------
  int s1_total = 0;
  int s1_top1 = 0;
  int s1_top3 = 0;
  struct CatStats {
    int total = 0;
    int top1 = 0;
    int top3 = 0;
  };
  std::map<std::string, CatStats> s1_by_cat;
  std::cout << "\n=== Stage 1 Structural Typo Evaluation ("
            << stage1_cases.size() << " cases) ===\n";
  for (const TypoCase& tc : stage1_cases) {
    ++s1_total;
    auto& cs = s1_by_cat[tc.category];
    ++cs.total;
    composer::Composer comp = BuildComposer(table, tc.raw_ascii);
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    const ConversionRequest req =
        BuildConvRequest(comp, tc.left_context, &ctx, &req_pb, &cfg_pb);
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
    bool top1 = false, top3 = false;
    std::string summary;
    CheckTypoMatch(segs, tc.expected_reading, &top1, &top3, &summary);
    if (top1) {
      ++s1_top1;
      ++cs.top1;
    }
    if (top3) {
      ++s1_top3;
      ++cs.top3;
    }
    if (!top3 && absl::GetFlag(FLAGS_verbose_misses)) {
      std::cout << "  [MISS S1] " << tc.category << " raw=" << tc.raw_ascii
                << " expected=" << tc.expected_reading << " actual=" << summary
                << "\n";
    }
  }
  for (const auto& [cat, cs] : s1_by_cat) {
    std::cout << absl::StrFormat(
        "  %-22s Top-1 = %2d/%2d (%5.1f%%), Top-3 = %2d/%2d (%5.1f%%)\n",
        cat, cs.top1, cs.total, 100.0 * cs.top1 / cs.total, cs.top3, cs.total,
        100.0 * cs.top3 / cs.total);
  }
  std::cout << absl::StrFormat(
      "Stage 1 Result: Top-1 = %d/%d (%.1f%%), Top-3 = %d/%d (%.1f%%)\n",
      s1_top1, s1_total, 100.0 * s1_top1 / s1_total, s1_top3, s1_total,
      100.0 * s1_top3 / s1_total);

  // ------------------------------------------------------------------------
  // 2. Accuracy evaluation: Stage 2 contextual valid-hiragana typos
  // ------------------------------------------------------------------------
  int s2_total = 0;
  int s2_top1 = 0;
  int s2_top3 = 0;
  std::cout << "\n=== Stage 2 Contextual Valid-Hiragana Typo Evaluation ("
            << stage2_cases.size() << " cases) ===\n";
  for (const TypoCase& tc : stage2_cases) {
    ++s2_total;
    composer::Composer comp = BuildComposer(table, tc.raw_ascii);
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    const ConversionRequest req =
        BuildConvRequest(comp, tc.left_context, &ctx, &req_pb, &cfg_pb);
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
    bool top1 = false, top3 = false;
    std::string summary;
    CheckTypoMatch(segs, tc.expected_reading, &top1, &top3, &summary);
    if (top1) ++s2_top1;
    if (top3) ++s2_top3;
    if (!top3 && absl::GetFlag(FLAGS_verbose_misses)) {
      std::cout << "  [MISS S2] ctx='" << tc.left_context
                << "' raw=" << tc.raw_ascii
                << " expected=" << tc.expected_reading << " actual=" << summary
                << "\n";
    }
  }
  std::cout << absl::StrFormat(
      "Stage 2 Result: Top-1 = %d/%d (%.1f%%), Top-3 = %d/%d (%.1f%%)\n",
      s2_top1, s2_total, 100.0 * s2_top1 / s2_total, s2_top3, s2_total,
      100.0 * s2_top3 / s2_total);

  // ------------------------------------------------------------------------
  // 3. False Positive evaluation: clean Japanese / proper / tech / English
  // ------------------------------------------------------------------------
  int clean_total = 0;
  int fp_any = 0;
  int fp_top1 = 0;
  std::cout << "\n=== False Positive Evaluation (" << clean_cases.size()
            << " clean cases) ===\n";
  for (const CleanCase& cc : clean_cases) {
    ++clean_total;
    composer::Composer comp = BuildComposer(table, cc.raw_ascii);
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    const ConversionRequest req =
        BuildConvRequest(comp, cc.left_context, &ctx, &req_pb, &cfg_pb);
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
    std::string desc;
    if (HasFalsePositiveTypoSuggestion(segs, &desc)) {
      ++fp_any;
      if (segs.conversion_segments_size() > 0 &&
          segs.conversion_segment(0).candidates_size() > 0 &&
          (segs.conversion_segment(0).candidate(0).attributes &
           Attribute::TYPING_CORRECTION) != 0) {
        ++fp_top1;
      }
      if (absl::GetFlag(FLAGS_verbose_misses)) {
        std::cout << "  [FP] " << cc.category << " raw=" << cc.raw_ascii << " "
                  << desc << "\n";
      }
    }
  }
  std::cout << absl::StrFormat(
      "False Positives: Any = %d/%d (%.2f%%), Top-1 = %d/%d (%.2f%%)\n",
      fp_any, clean_total, 100.0 * fp_any / clean_total, fp_top1, clean_total,
      100.0 * fp_top1 / clean_total);

  // ------------------------------------------------------------------------
  // 3b. Live Conversion (PREDICTION_KEY) Stage 1, Stage 2, Clean & Incremental Prefix FP
  // ------------------------------------------------------------------------
  int live_s1_top1 = 0;
  for (const TypoCase& tc : stage1_cases) {
    composer::Composer comp = BuildComposer(table, tc.raw_ascii);
    const std::string pk = comp.GetQueryForPrediction();
    if (pk.empty() || !Util::ContainsScriptType(pk, Util::HIRAGANA)) continue;
    commands::Context ctx;
    if (tc.left_context[0] != '\0') ctx.set_preceding_text(tc.left_context);
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionOptions lo;
    lo.request_type = ConversionRequest::CONVERSION;
    lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    ConversionRequest req = ConversionRequestBuilder()
                                .SetComposer(comp)
                                .SetRequestView(req_pb)
                                .SetContextView(ctx)
                                .SetConfigView(cfg_pb)
                                .SetOptions(std::move(lo))
                                .SetKey(pk)
                                .Build();
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
    bool top1 = false, top3 = false;
    std::string summary;
    CheckTypoMatch(segs, tc.expected_reading, &top1, &top3, &summary);
    if (top1) ++live_s1_top1;
  }
  int live_s2_top1 = 0;
  for (const TypoCase& tc : stage2_cases) {
    composer::Composer comp = BuildComposer(table, tc.raw_ascii);
    const std::string pk = comp.GetQueryForPrediction();
    if (pk.empty() || !Util::ContainsScriptType(pk, Util::HIRAGANA)) continue;
    commands::Context ctx;
    if (tc.left_context[0] != '\0') ctx.set_preceding_text(tc.left_context);
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionOptions lo;
    lo.request_type = ConversionRequest::CONVERSION;
    lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    ConversionRequest req = ConversionRequestBuilder()
                                .SetComposer(comp)
                                .SetRequestView(req_pb)
                                .SetContextView(ctx)
                                .SetConfigView(cfg_pb)
                                .SetOptions(std::move(lo))
                                .SetKey(pk)
                                .Build();
    Segments segs;
    CHECK(typo_converter->StartConversion(req, &segs));
    bool top1 = false, top3 = false;
    std::string summary;
    CheckTypoMatch(segs, tc.expected_reading, &top1, &top3, &summary);
    if (top1) ++live_s2_top1;
  }
  int live_fp = 0;
  int live_prefix_steps = 0;
  int live_prefix_fp = 0;
  for (const CleanCase& cc : clean_cases) {
    const absl::string_view raw(cc.raw_ascii);
    composer::Composer full_comp = BuildComposer(table, raw);
    const std::string full_pk = full_comp.GetQueryForPrediction();
    if (!full_pk.empty() && Util::ContainsScriptType(full_pk, Util::HIRAGANA)) {
      commands::Context ctx;
      if (cc.left_context[0] != '\0') ctx.set_preceding_text(cc.left_context);
      commands::Request req_pb;
      config::Config cfg_pb;
      ConversionOptions lo;
      lo.request_type = ConversionRequest::CONVERSION;
      lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
      ConversionRequest req = ConversionRequestBuilder()
                                  .SetComposer(full_comp)
                                  .SetRequestView(req_pb)
                                  .SetContextView(ctx)
                                  .SetConfigView(cfg_pb)
                                  .SetOptions(std::move(lo))
                                  .SetKey(full_pk)
                                  .Build();
      Segments segs;
      CHECK(typo_converter->StartConversion(req, &segs));
      std::string desc;
      if (HasFalsePositiveTypoSuggestion(segs, &desc)) {
        ++live_fp;
        if (absl::GetFlag(FLAGS_verbose_misses)) {
          std::cout << "  [LIVE FP] " << cc.category << " raw=" << raw << " "
                    << desc << "\n";
        }
      }
    }
    if (absl::string_view(cc.category) == "normal_ja") {
      for (size_t len = 1; len <= raw.size(); ++len) {
        const absl::string_view sub = raw.substr(0, len);
        composer::Composer sc = BuildComposer(table, sub);
        const std::string pk = sc.GetQueryForPrediction();
        if (pk.empty() || !Util::ContainsScriptType(pk, Util::HIRAGANA)) continue;
        ++live_prefix_steps;
        commands::Context ctx;
        if (cc.left_context[0] != '\0') ctx.set_preceding_text(cc.left_context);
        commands::Request req_pb;
        config::Config cfg_pb;
        ConversionOptions lo;
        lo.request_type = ConversionRequest::CONVERSION;
        lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
        ConversionRequest req = ConversionRequestBuilder()
                                    .SetComposer(sc)
                                    .SetRequestView(req_pb)
                                    .SetContextView(ctx)
                                    .SetConfigView(cfg_pb)
                                    .SetOptions(std::move(lo))
                                    .SetKey(pk)
                                    .Build();
        Segments segs;
        CHECK(typo_converter->StartConversion(req, &segs));
        std::string desc;
        if (HasFalsePositiveTypoSuggestion(segs, &desc)) {
          ++live_prefix_fp;
          if (absl::GetFlag(FLAGS_verbose_misses)) {
            std::cout << "  [LIVE PREFIX FP] raw=" << raw << " prefix=" << sub
                      << " " << desc << "\n";
          }
        }
      }
    }
  }
  struct LiveSentCase {
    const char* raw_ascii;
    const char* expected_surface_substr;
  };
  const std::vector<LiveSentCase> live_sent_cases = {
      {"kyounotnkihaharedesuga", "今日の天気は晴れですが"},
      {"korehatestodesu", "これはテストです"},
      {"dwnshadenoru", "電車"},
      {"hwnkanwosuru", "変換"},
      {"mataashitaaou", "会おう"},  // clean control
      {"onegaismasu", "お願いします"},
      {"konpyu-tawotsukau", "コンピュータ"},
      {"nihingowohanasu", "日本語"},
      {"kaishaniiku", "会社"},  // clean control
  };
  int live_sent_ok = 0;
  std::vector<double> live_sent_ms;
  for (const LiveSentCase& lc : live_sent_cases) {
    composer::Composer comp = BuildComposer(table, lc.raw_ascii);
    const std::string pk = comp.GetQueryForPrediction();
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionOptions lo;
    lo.request_type = ConversionRequest::CONVERSION;
    lo.composer_key_selection = ConversionRequest::PREDICTION_KEY;
    ConversionRequest req = ConversionRequestBuilder()
                                .SetComposer(comp)
                                .SetRequestView(req_pb)
                                .SetContextView(ctx)
                                .SetConfigView(cfg_pb)
                                .SetOptions(std::move(lo))
                                .SetKey(pk)
                                .Build();
    Segments segs;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(typo_converter->StartConversion(req, &segs));
    const auto t1 = std::chrono::steady_clock::now();
    live_sent_ms.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    std::string rendered;
    for (size_t si = 0; si < segs.conversion_segments_size();) {
      const Segment& seg = segs.conversion_segment(si);
      size_t step = 1;
      if (seg.candidates_size() > 0) {
        rendered.append(seg.candidate(0).value);
        step = std::max<size_t>(
            1, seg.candidate(0).effective_converted_segment_count());
      } else {
        rendered.append(seg.key());
      }
      si += step;
    }
    const bool ok = absl::StrContains(rendered, lc.expected_surface_substr);
    if (ok) ++live_sent_ok;
    if (!ok && absl::GetFlag(FLAGS_verbose_misses)) {
      std::cout << "  [LIVE SENT MISS] raw=" << lc.raw_ascii
                << " expected=" << lc.expected_surface_substr
                << " actual=" << rendered << "\n";
    }
  }
  const LatencyStats live_sent_lat = ComputeStats(std::move(live_sent_ms));
  std::cout << absl::StrFormat(
      "\n=== Live Conversion Evaluation ===\n"
      "Live Stage 1 Top-1: %d/%d (%.1f%%), Live Stage 2 Top-1: %d/%d (%.1f%%)\n"
      "Live Sentence Match: %d/%zu (%.1f%%, mean=%.3f ms, p95=%.3f ms)\n"
      "Live Clean FP: %d/%d (%.2f%%), Live Incremental Prefix FP: %d/%d (%.2f%%)\n",
      live_s1_top1, s1_total, 100.0 * live_s1_top1 / s1_total,
      live_s2_top1, s2_total, 100.0 * live_s2_top1 / s2_total,
      live_sent_ok, live_sent_cases.size(),
      100.0 * live_sent_ok / live_sent_cases.size(),
      live_sent_lat.mean_ms, live_sent_lat.p95_ms,
      live_fp, clean_total, 100.0 * live_fp / clean_total,
      live_prefix_fp, std::max(1, live_prefix_steps),
      100.0 * live_prefix_fp / std::max(1, live_prefix_steps));

  // ------------------------------------------------------------------------
  // 4. CPU Latency Microbenchmarks (-c opt)
  // ------------------------------------------------------------------------
  const int reps = std::max(1, absl::GetFlag(FLAGS_bench_reps));
  std::cout << "\n=== CPU Latency Microbenchmark (reps=" << reps << ") ===\n";

  // Warm up both engines.
  for (int i = 0; i < 5; ++i) {
    composer::Composer comp = BuildComposer(table, "hwnkan");
    commands::Context ctx;
    commands::Request req_pb;
    config::Config cfg_pb;
    ConversionRequest req = BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
    Segments segs1, segs2;
    (void)base_converter->StartConversion(req, &segs1);
    (void)typo_converter->StartConversion(req, &segs2);
  }

  auto measure_end_to_end = [&](const ConverterInterface& conv,
                                const std::vector<absl::string_view>& inputs) {
    std::vector<double> lat_ms;
    lat_ms.reserve(inputs.size() * reps);
    for (int r = 0; r < reps; ++r) {
      for (absl::string_view ascii : inputs) {
        composer::Composer comp = BuildComposer(table, ascii);
        commands::Context ctx;
        commands::Request req_pb;
        config::Config cfg_pb;
        ConversionRequest req =
            BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
        Segments segs;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(conv.StartConversion(req, &segs));
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        lat_ms.push_back(ms);
      }
    }
    return ComputeStats(std::move(lat_ms));
  };

  std::vector<absl::string_view> normal_inputs;
  for (const CleanCase& cc : clean_cases) {
    if (absl::string_view(cc.category) == "normal_ja") {
      normal_inputs.push_back(cc.raw_ascii);
    }
  }
  std::vector<absl::string_view> triggered_inputs;
  for (size_t i = 0; i < std::min<size_t>(stage1_cases.size(), 40); ++i) {
    triggered_inputs.push_back(stage1_cases[i].raw_ascii);
  }

  const LatencyStats base_norm = measure_end_to_end(*base_converter, normal_inputs);
  const LatencyStats typo_norm = measure_end_to_end(*typo_converter, normal_inputs);
  const LatencyStats base_trig =
      measure_end_to_end(*base_converter, triggered_inputs);
  const LatencyStats typo_trig =
      measure_end_to_end(*typo_converter, triggered_inputs);

  PrintStats("StartConversion Baseline (normal_ja)", base_norm);
  PrintStats("StartConversion TypoON   (normal_ja)", typo_norm);
  std::cout << absl::StrFormat(
      "  -> Normal-path delta: mean=%+.3f ms, p50=%+.3f ms, p95=%+.3f ms\n",
      typo_norm.mean_ms - base_norm.mean_ms, typo_norm.p50_ms - base_norm.p50_ms,
      typo_norm.p95_ms - base_norm.p95_ms);
  PrintStats("StartConversion Baseline (Stage1)", base_trig);
  PrintStats("StartConversion TypoON   (Stage1)", typo_trig);
  std::cout << absl::StrFormat(
      "  -> Stage1-triggered delta: mean=%+.3f ms, p50=%+.3f ms, p95=%+.3f ms\n",
      typo_trig.mean_ms - base_trig.mean_ms, typo_trig.p50_ms - base_trig.p50_ms,
      typo_trig.p95_ms - base_trig.p95_ms);

  // Stage-by-stage breakdown using TypoCorrector directly (live K=6 vs normal K=10).
  const engine::Modules& modules = typo_engine->GetModulesForTesting();
  ImmutableConverter imm(modules);
  TypoCorrector direct_corrector(&modules.GetDictionary(), &imm);

  TypoCorrectionOptions live_opts =
      TypoCorrectionOptions::FromGruConfig(on_cfg, /*is_live_conversion=*/true,
                                           on_cfg.gru_score_weight);
  TypoCorrectionOptions conv_opts =
      TypoCorrectionOptions::FromGruConfig(on_cfg, /*is_live_conversion=*/false,
                                           on_cfg.gru_score_weight);

  std::vector<double> beam_1edit_ms;
  std::vector<double> beam_2edit_ms;
  std::vector<double> span_live_k6_ms;
  std::vector<double> span_conv_k10_ms;

  for (int r = 0; r < reps; ++r) {
    direct_corrector.InvalidateCache();
    for (absl::string_view raw : triggered_inputs) {
      {
        const auto t0 = std::chrono::steady_clock::now();
        auto c = TypoCorrector::GenerateRomajiCandidates(raw, *table, 1, 64, true);
        const auto t1 = std::chrono::steady_clock::now();
        (void)c.size();
        beam_1edit_ms.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      {
        const auto t0 = std::chrono::steady_clock::now();
        auto c = TypoCorrector::GenerateRomajiCandidates(raw, *table, 2, 64, true);
        const auto t1 = std::chrono::steady_clock::now();
        (void)c.size();
        beam_2edit_ms.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
      }

      // Build realistic base Segments using baseline converter (no typo).
      composer::Composer comp = BuildComposer(table, raw);
      commands::Context ctx;
      commands::Request req_pb;
      config::Config cfg_pb;
      ConversionRequest req =
          BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
      Segments segs;
      CHECK(base_converter->StartConversion(req, &segs));
      const size_t seg_start = segs.history_segments_size();
      const size_t seg_end = segs.segments_size();

      if (seg_start < seg_end) {
        {
          const auto t0 = std::chrono::steady_clock::now();
          auto r_live = direct_corrector.CorrectSegmentSpan(
              req, segs, seg_start, seg_end, live_opts, "default",
              has_gru ? &gru_model : nullptr,
              has_gru ? &char_index : nullptr, /*force_stage2_trigger=*/true);
          const auto t1 = std::chrono::steady_clock::now();
          (void)r_live.candidates.size();
          span_live_k6_ms.push_back(
              std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        {
          const auto t0 = std::chrono::steady_clock::now();
          auto r_conv = direct_corrector.CorrectSegmentSpan(
              req, segs, seg_start, seg_end, conv_opts, "default",
              has_gru ? &gru_model : nullptr,
              has_gru ? &char_index : nullptr, /*force_stage2_trigger=*/true);
          const auto t1 = std::chrono::steady_clock::now();
          (void)r_conv.candidates.size();
          span_conv_k10_ms.push_back(
              std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
      }
    }
  }

  std::cout << "\n  --- Isolated Corrector Stage Breakdown ---\n";
  PrintStats("Stage A Beam (1-edit, beam=64)", ComputeStats(std::move(beam_1edit_ms)));
  PrintStats("Stage A Beam (2-edit, beam=64)", ComputeStats(std::move(beam_2edit_ms)));
  PrintStats(absl::StrFormat("CorrectSegmentSpan Live (1-edit, K=%d)",
                             on_cfg.typo_max_viterbi_candidates_live),
             ComputeStats(std::move(span_live_k6_ms)));
  PrintStats(absl::StrFormat("CorrectSegmentSpan Conv (2-edit, K=%d)",
                             on_cfg.typo_max_viterbi_candidates_conv),
             ComputeStats(std::move(span_conv_k10_ms)));

  if (absl::GetFlag(FLAGS_trace_samples)) {
    std::cout << "\n=== Trace Diagnostics for Representative Samples ===\n";
    struct TraceItem {
      const char* raw;
      const char* expected;
    };
    const std::vector<TraceItem> trace_inputs = {
        {"ktoo", "こと"},           {"dwnsha", "でんしゃ"},
        {"nihqon", "にほん"},       {"wakar", "わかる"},
        {"wakarmashita", "わかりました"}, {"henk", "へんかん"},
        {"kudas", "ください"},      {"gakkko", "がっこう"},
        {"zassshi", "ざっし"},      {"yapppari", "やっぱり"},
        {"arigtaou", "ありがとう"}, {"shigtoo", "しごと"},
        {"gakou", "がっこう"},      {"wakarimaswn", "わかりません"},
        {"kaishha", "かいしゃ"},    {"keis", "けいさん"},
        {"nhion", "にほん"},        {"kekou", "けっこう"},
        {"mondaai", "もんだい"},    {"tensor", ""},
        {"tensorflow", ""},         {"neovim", ""},
        {"kubernetes", ""},         {"docker", ""},
    };
    for (const auto& ti : trace_inputs) {
      const char* raw = ti.raw;
      composer::Composer comp = BuildComposer(table, raw);
      commands::Context ctx;
      commands::Request req_pb;
      config::Config cfg_pb;
      ConversionRequest req =
          BuildConvRequest(comp, "", &ctx, &req_pb, &cfg_pb);
      Segments base_segs;
      CHECK(base_converter->StartConversion(req, &base_segs));
      Segments typo_segs;
      CHECK(typo_converter->StartConversion(req, &typo_segs));

      std::cout << "  raw=" << raw << " preedit='" << comp.GetStringForPreedit()
                << "' base_segs=(";
      for (size_t s = 0; s < base_segs.conversion_segments_size(); ++s) {
        const Segment& seg = base_segs.conversion_segment(s);
        if (s > 0) std::cout << " | ";
        const auto& c0 = seg.candidate(0);
        float lp = 0.0f;
        if (has_gru && !c0.value.empty()) {
          gruscorer::GruContext gctx;
          lp = gru_model.ScoreStringWithContext(char_index, c0.value, gctx,
                                                /*normalize=*/true);
        }
        std::cout << seg.key() << "->" << c0.value << "(wc=" << c0.wcost
                  << ",c=" << c0.cost << ",gru=" << absl::StrFormat("%.2f", lp)
                  << ",attr=0x" << absl::StrFormat("%x", c0.attributes) << ")";
      }
      std::cout << ")\n    typo_seg0=[";
      if (typo_segs.conversion_segments_size() > 0) {
        const Segment& tseg = typo_segs.conversion_segment(0);
        for (size_t ci = 0; ci < std::min<size_t>(tseg.candidates_size(), 5);
             ++ci) {
          const auto& c = tseg.candidate(ci);
          if (ci > 0) std::cout << ", ";
          std::cout << c.value << "[" << c.key << ",tc="
                    << ((c.attributes & Attribute::TYPING_CORRECTION) != 0)
                    << "]";
        }
      }
      std::cout << "]";
      if (ti.expected[0] != '\0') {
        const auto beam =
            TypoCorrector::GenerateRomajiCandidates(raw, *table, 2, 64, true);
        int beam_idx = -1;
        double beam_cost = -1.0;
        for (size_t bi = 0; bi < beam.size(); ++bi) {
          if (beam[bi].hiragana == ti.expected) {
            beam_idx = static_cast<int>(bi);
            beam_cost = beam[bi].edit_cost;
            break;
          }
        }
        std::cout << " beam_rank(" << ti.expected << ")=" << beam_idx
                  << "(edit=" << beam_cost << "/" << beam.size() << ")";
      }
      std::cout << "\n";
      const size_t s0 = base_segs.history_segments_size();
      const size_t s1 = base_segs.segments_size();
      if (s0 < s1) {
        auto r = direct_corrector.CorrectSegmentSpan(
            req, base_segs, s0, s1, conv_opts, "default",
            has_gru ? &gru_model : nullptr,
            has_gru ? &char_index : nullptr, false);
        std::cout << "    direct(full): s1=" << r.stage1_triggered
                  << " s2=" << r.stage2_triggered
                  << " orig_tot=" << r.orig_total_cost
                  << " gen=" << r.generated_readings
                  << " dict=" << r.dict_filtered_readings
                  << " vit=" << r.viterbi_evaluated_readings
                  << " cands=" << r.candidates.size();
        for (size_t ci = 0; ci < std::min<size_t>(r.candidates.size(), 5);
             ++ci) {
          const auto& tc = r.candidates[ci];
          std::cout << " | #" << ci << " " << tc.reading << "->"
                    << (tc.surface_options.empty()
                            ? ""
                            : tc.surface_options[0].value)
                    << "(edit=" << tc.edit_cost
                    << ",sc="
                    << (tc.surface_options.empty() ? 0
                                                   : tc.surface_options[0].cost)
                    << ",tot=" << tc.reading_total_cost
                    << ",m=" << tc.margin_over_orig << ")";
        }
        std::cout << "\n";
        Segments apply_copy = base_segs;
        const bool apply_ok = direct_corrector.ApplyNormalConversionCorrections(
            req, on_cfg, on_cfg.gru_score_weight, "default",
            has_gru ? &gru_model : nullptr,
            has_gru ? &char_index : nullptr, &apply_copy);
        std::cout << "    direct_apply_on_base=" << apply_ok << " typo_all_segs=[";
        for (size_t u = 0; u < typo_segs.conversion_segments_size(); ++u) {
          const auto& ts = typo_segs.conversion_segment(u);
          if (u > 0) std::cout << " | ";
          std::cout << ts.key() << "->";
          if (ts.candidates_size() > 0) {
            const auto& c0 = ts.candidate(0);
            std::cout << c0.value << "[" << c0.key << ",tc="
                      << ((c0.attributes & Attribute::TYPING_CORRECTION) != 0)
                      << "]";
          }
        }
        std::cout << "] resized=" << typo_segs.resized() << "\n";
        if (absl::string_view(raw) == "ktoo" ||
            absl::string_view(raw) == "wakar") {
          Segments raw_imm;
          ConversionOptions raw_opts;
          raw_opts.request_type = ConversionRequest::CONVERSION;
          raw_imm.Clear();
          std::vector<uint8_t> sizes;
          for (size_t u = 0; u < base_segs.conversion_segments_size(); ++u) {
            sizes.push_back(static_cast<uint8_t>(
                base_segs.conversion_segment(u).key_len()));
          }
          Segment* rs = raw_imm.add_segment();
          rs->set_key(comp.GetQueryForConversion());
          raw_imm.Resize(0, sizes);
          (void)imm.Convert(raw_opts, &raw_imm);
          std::cout << "    resized_imm_segs=" << raw_imm.conversion_segments_size();
          for (size_t u = 0; u < raw_imm.conversion_segments_size(); ++u) {
            const auto& seg = raw_imm.conversion_segment(u);
            std::cout << " [" << seg.key() << ",cands=" << seg.candidates_size();
            if (seg.candidates_size() > 0) {
              std::cout << ",c0=" << seg.candidate(0).value
                        << ",wc=" << seg.candidate(0).wcost
                        << ",attr=0x"
                        << absl::StrFormat("%x", seg.candidate(0).attributes);
            }
            std::cout << "]";
          }
          std::cout << "\n";
        }
      }
    }

    std::cout << "\n  --- Stage 2 Contextual Traces ---\n";
    for (const TypoCase& sc : stage2_cases) {
      composer::Composer comp = BuildComposer(table, sc.raw_ascii);
      commands::Context ctx;
      commands::Request req_pb;
      config::Config cfg_pb;
      ConversionRequest req =
          BuildConvRequest(comp, sc.left_context, &ctx, &req_pb, &cfg_pb);
      Segments base_segs;
      CHECK(base_converter->StartConversion(req, &base_segs));
      Segments typo_segs;
      CHECK(typo_converter->StartConversion(req, &typo_segs));
      bool top1 = false, top3 = false;
      std::string summary;
      CheckTypoMatch(typo_segs, sc.expected_reading, &top1, &top3, &summary);
      if (top3) continue;
      const size_t s0 = base_segs.history_segments_size();
      const size_t s1 = base_segs.segments_size();
      std::string full_val;
      for (size_t u = s0; u < s1; ++u) {
        if (base_segs.segment(u).candidates_size() > 0) {
          full_val.append(base_segs.segment(u).candidate(0).value);
        }
      }
      float ctx_lp = 0.0f;
      if (has_gru && !full_val.empty()) {
        const auto gctx = gru_model.ComputeContext(char_index, sc.left_context);
        ctx_lp = gru_model.ScoreStringWithContext(char_index, full_val, gctx,
                                                  true);
      }
      std::cout << "  [S2] ctx='" << sc.left_context << "' raw=" << sc.raw_ascii
                << " segs=" << base_segs.conversion_segments_size()
                << " top='" << full_val << "' gru_lp="
                << absl::StrFormat("%.2f", ctx_lp);
      if (s0 < s1) {
        auto r = direct_corrector.CorrectSegmentSpan(
            req, base_segs, s0, s1, conv_opts, "default",
            has_gru ? &gru_model : nullptr,
            has_gru ? &char_index : nullptr, false);
        std::cout << " | direct: s2=" << r.stage2_triggered
                  << " gen=" << r.generated_readings
                  << " dict=" << r.dict_filtered_readings
                  << " vit=" << r.viterbi_evaluated_readings
                  << " orig_tot=" << r.orig_total_cost
                  << " cands=" << r.candidates.size();
        for (size_t ci = 0; ci < std::min<size_t>(r.candidates.size(), 3);
             ++ci) {
          const auto& tc = r.candidates[ci];
          std::cout << " #" << ci << " " << tc.reading << "->"
                    << (tc.surface_options.empty() ? ""
                                                   : tc.surface_options[0].value)
                    << "(e=" << tc.edit_cost << ",tot=" << tc.reading_total_cost
                    << ",m=" << tc.margin_over_orig << ")";
        }
      }
      std::cout << "\n";
    }
  }

  std::filesystem::remove_all(temp_dir);
  return 0;
}

}  // namespace
}  // namespace mozc

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  return mozc::RunBenchmark();
}
